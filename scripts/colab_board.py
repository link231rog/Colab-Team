#!/usr/bin/env python3
"""Colab-Team GPU task board & warm-handoff CLI (stdlib only).

Coordinates teammates and isolated Agent sessions sharing a machine/account via
an atomic, flock-protected JSON file (~/.config/colab-cli/board.json or shared
COLAB_BOARD_FILE). Enforces <owner>-<task> ownership boundaries with optional
cross-member warm GPU handoff.

Exit codes:
  claim  : 0=CLAIMED, 1=NO_OFFER, 2=ERROR
  finish : 0=HANDOFF (supports reap fallback), 4=GRACE_HOLD/RETURN_HOLD (keep VM alive during hold), 3=SAFE_TO_STOP, 2=ERROR
  yield  : 0=YIELDED (handed off, DO NOT STOP), 4=YIELD_OPEN (open for claim, DO NOT STOP), 2=ERROR
  reserve: 0=RESERVED (ready for `colab-sync prestage`), 1=NO_TARGET/BUSY, 2=ERROR/DENIED
  reap   : 0=ALREADY_CLAIMED (DO NOT stop), 5=STILL_HOLDING (DO NOT stop yet), 3=SAFE_TO_STOP, 2=ERROR
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import getpass
import json
import os
import random
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Iterator

TASK_RE = re.compile(r"^[a-z0-9]+-[a-z0-9-]+$")
SHORT_TASK_RE = re.compile(r"^[a-z0-9]+$")
ACCOUNT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,23}$")
RESERVED_ACCOUNT_NAMES = frozenset({"all", "auto"})
SCARCE_GPUS = frozenset({"G4", "A100", "H100"})


def is_banned_a100_80g(gpu: str = "", vram_mib: int = 0, endpoint: str = "", machine_type: str = "") -> bool:
    """Return True if a VM/offer represents a banned A100 80GB (`--high-mem` / GCE ultragpu) allocation."""
    g = re.sub(r"[^A-Z0-9]", "", str(gpu or "").upper())
    ep = str(endpoint or "").lower()
    mt = str(machine_type or "").lower()
    if "gpu-a100-hm" in ep or "a2-ultragpu" in mt or "nvidia-a100-80gb" in mt:
        return True
    if "A10080" in g or (g == "A100" and int(vram_mib or 0) >= 70000):
        return True
    return False
GENERIC_OWNERS = frozenset(
    {"root", "ubuntu", "admin", "administrator", "user", "ec2user", "centos", "debian", "guest", "nobody"}
)
DEFAULT_BOARD = Path.home() / ".config/colab-cli/board.json"
DEFAULT_SESSIONS = Path.home() / ".config/colab-cli/sessions.json"
ACTIVE_MAX_AGE_SEC = 26 * 3600  # Exceeds Colab's 24h hard VM lifetime cap
DEFAULT_WARN_AGE_H = 10.0         # 10h: remind only (check ETA budget; do not grab replacement yet)
DEFAULT_MAX_AGE_H = 11.0          # 11h: reserve/grab replacement cutoff (unless short ETA finishes <12h)
DEFAULT_PREEMPT_AGE_H = 12.0      # 12h: high-risk PayG preemption cliff
DEFAULT_FINISH_IN_PLACE_ETA_MIN = 45.0
DEFAULT_SAFE_FINISH_CEIL_H = 11.85


def assess_vm_rotation(
    vm_age_h: float,
    eta_min: float | None = None,
    *,
    provider: str = "",
    endpoint: str = "",
) -> dict[str, Any]:
    """Classify VM age + remaining ETA into ok | remind | finish_in_place | roll_due | roll_now.

    Policy:
      - GCP / GCE endpoints: no 12h Colab preemption cliff (`gcp_no_cliff`).
      - <10h: healthy (`ok`).
      - 10h..11h: remind only (`remind`) unless remaining ETA finishes safely before 12h (`finish_in_place`).
      - 11h..12h: reserve/grab replacement (`roll_due`), UNLESS remaining ETA is short (<=45m) and finishes
        before ~11.85h (`finish_in_place` — keep running to completion instead of rolling).
      - >=12h: high PayG preemption risk (`roll_now`), unless literally <=15m from completion (`finish_in_place`).
    """
    rem = max(0.0, float(eta_min)) if eta_min is not None else None
    if str(provider or "").strip().lower() in ("gcp", "gce") or is_gcp_endpoint(endpoint):
        return {"state": "gcp_no_cliff", "should_roll": False, "eta_min": rem}
    age = max(0.0, float(vm_age_h or 0.0))
    finish_h = (age + rem / 60.0) if rem is not None else None

    if age < DEFAULT_WARN_AGE_H:
        return {"state": "ok", "should_roll": False, "eta_min": rem}

    if age < DEFAULT_MAX_AGE_H:
        if rem is not None and finish_h is not None and finish_h <= DEFAULT_SAFE_FINISH_CEIL_H:
            return {"state": "finish_in_place", "should_roll": False, "eta_min": rem}
        return {"state": "remind", "should_roll": False, "eta_min": rem}

    if age < DEFAULT_PREEMPT_AGE_H:
        if (
            rem is not None
            and finish_h is not None
            and rem <= DEFAULT_FINISH_IN_PLACE_ETA_MIN
            and finish_h <= DEFAULT_SAFE_FINISH_CEIL_H
        ):
            return {"state": "finish_in_place", "should_roll": False, "eta_min": rem}
        return {"state": "roll_due", "should_roll": True, "eta_min": rem}

    if rem is not None and rem <= 15.0:
        return {"state": "finish_in_place", "should_roll": False, "eta_min": rem}
    return {"state": "roll_now", "should_roll": True, "eta_min": rem}
RECONCILE_GRACE_SEC = 120.0     # Avoid pruning freshly registered active entries
PRIORITY_CREDIT_TTL_SEC = 6 * 3600  # Returning priority credit & VM return pin TTL
RETURN_HOLD_DEFAULT_MIN = 30.0  # Default bounded hold when borrower finishes while lender is still paused
PRESTAGE_TTL_SEC = 2 * 3600     # Default 1-to-1 pre-stage reservation TTL on a target active VM
SYNC_CACHE_TTL_SEC = 48 * 3600  # Retain last known HF sync & post-reclaim snapshots for 48h
SYNC_CACHE_MAX_ENTRIES = 32


def board_path() -> Path:
    env_p = os.environ.get("COLAB_BOARD_FILE", "").strip()
    return Path(env_p).expanduser() if env_p else DEFAULT_BOARD


def accounts_path() -> Path:
    env_p = os.environ.get("COLAB_ACCOUNTS_FILE", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return Path.home() / ".config/colab-cli/accounts.json"


def accounts_dir() -> Path:
    return accounts_path().parent / "accounts"


def _default_sessions_file() -> Path:
    return Path.home() / ".config/colab-cli/sessions.json"


def _normalize_account_doc(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {"version": 1, "default_account": "", "accounts": {}}
    accs_raw = raw.get("accounts")
    if not isinstance(accs_raw, dict):
        return {"version": 1, "default_account": "", "accounts": {}}
    cfg_dir = accounts_path().parent
    out: dict[str, dict[str, Any]] = {}
    for name, item in accs_raw.items():
        if not isinstance(item, dict):
            continue
        nm = str(name).strip().lower()
        if not nm or nm in RESERVED_ACCOUNT_NAMES:
            continue
        adc_raw = str(item.get("adc_file") or "").strip()
        adc_f = str(Path(adc_raw).expanduser()) if adc_raw else ""
        auth = str(item.get("auth") or ("adc" if adc_f else "oauth2")).strip().lower()
        if auth not in ("oauth2", "adc"):
            auth = "adc" if adc_f else "oauth2"
        default_sf = _default_sessions_file() if nm == "default" else (cfg_dir / "accounts" / nm / "sessions.json")
        sf_raw = str(item.get("sessions_file") or "").strip()
        sf = str(Path(sf_raw).expanduser()) if sf_raw else str(default_sf)
        try:
            prio = int(item.get("priority", 0))
        except (TypeError, ValueError):
            prio = 0
        try:
            max_act = max(0, int(item.get("max_active", 2)))
        except (TypeError, ValueError):
            max_act = 2
        out[nm] = {
            "name": nm,
            "auth": auth,
            "adc_file": adc_f,
            "sessions_file": sf,
            "email": str(item.get("email") or "").strip(),
            "max_active": max_act,
            "priority": prio,
            "enabled": bool(item.get("enabled", True)),
        }
    ordered = dict(sorted(out.items(), key=lambda kv: (kv[1]["priority"], kv[0])))
    def_acct = str(raw.get("default_account") or "").strip().lower()
    if def_acct not in ordered or not ordered[def_acct]["enabled"]:
        def_acct = next((n for n, v in ordered.items() if v["enabled"]), next(iter(ordered), ""))
    return {"version": 1, "default_account": def_acct, "accounts": ordered}


def _load_accounts_doc() -> dict[str, Any]:
    ap = accounts_path()
    if not ap.exists():
        return {"version": 1, "default_account": "", "accounts": {}}
    try:
        raw = json.loads(ap.read_text(encoding="utf-8"))
        return _normalize_account_doc(raw)
    except Exception:
        return {"version": 1, "default_account": "", "accounts": {}}


def _save_accounts_doc(doc: dict[str, Any]) -> None:
    ap = accounts_path()
    ap.parent.mkdir(parents=True, exist_ok=True)
    lock_p = Path(f"{ap}.lock")
    with open(lock_p, "a+", encoding="utf-8") as lf:
        with contextlib.suppress(OSError):
            os.chmod(lock_p, 0o600)
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        norm = _normalize_account_doc(doc)
        _atomic_write_json(ap, norm, file_mode=0o600, prefix=".accounts_")


def load_accounts(*, enabled_only: bool = False) -> dict[str, dict[str, Any]]:
    accs = _load_accounts_doc().get("accounts", {})
    if not isinstance(accs, dict):
        return {}
    if enabled_only:
        return {k: v for k, v in accs.items() if v.get("enabled", True)}
    return accs


def get_account_spec(account: str) -> dict[str, Any] | None:
    key = (account or "").strip().lower()
    if not key:
        return None
    return load_accounts().get(key)


def default_account_name() -> str:
    doc = _load_accounts_doc()
    return str(doc.get("default_account") or "")


def ordered_account_names(
    *, enabled_only: bool = True, explicit: list[str] | None = None
) -> list[str]:
    accs = load_accounts(enabled_only=enabled_only)
    if not accs:
        return []
    if explicit:
        out: list[str] = []
        for raw_n in explicit:
            n = raw_n.strip().lower()
            if n in accs and n not in out:
                out.append(n)
        return out
    return list(accs.keys())


_ACCOUNT_ABBR_STEMS = {
    "default": "def",
    "backup": "bak",
    "secondary": "sec",
    "primary": "pri",
    "personal": "per",
    "research": "res",
}


def _raw_account_abbr(name: str, prefix_len: int = 3) -> str:
    n = (name or "").strip().lower()
    if not n or len(n) <= 4:
        return n
    m = re.match(r"^(.*?)(\d+)$", n)
    stem = (m.group(1) if m else n).rstrip("-_")
    digits = m.group(2) if m else ""
    if not stem:
        return n[: max(4, prefix_len)]
    if prefix_len == 3 and stem in _ACCOUNT_ABBR_STEMS:
        return f"{_ACCOUNT_ABBR_STEMS[stem]}{digits}"
    return f"{stem[:prefix_len]}{digits}"


def build_account_abbr_map(names: Iterable[str]) -> dict[str, str]:
    clean: list[str] = []
    for raw in names:
        for tok in str(raw or "").split(","):
            nm = tok.strip().lower()
            if nm and nm not in clean:
                clean.append(nm)
    if not clean:
        return {}
    abbrs = {nm: _raw_account_abbr(nm, 3) for nm in clean}
    plen = 4
    while plen <= 16:
        buckets: dict[str, list[str]] = {}
        for nm, ab in abbrs.items():
            buckets.setdefault(ab, []).append(nm)
        dups = [grp for grp in buckets.values() if len(grp) > 1]
        if not dups:
            break
        changed = False
        for grp in dups:
            for nm in grp:
                nxt = _raw_account_abbr(nm, plen)
                if nxt != abbrs[nm]:
                    abbrs[nm] = nxt
                    changed = True
        if not changed:
            for grp in dups:
                for nm in grp:
                    abbrs[nm] = nm
            break
        plen += 1
    return abbrs


def short_account_label(
    account: str,
    abbr_map: dict[str, str] | None = None,
    all_accounts: Iterable[str] = (),
) -> str:
    raw = str(account or "").strip().lower()
    if not raw:
        return ""
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    if not tokens:
        return ""
    amap = abbr_map if abbr_map is not None else build_account_abbr_map([*all_accounts, *tokens])
    return "+".join(amap.get(t) or _raw_account_abbr(t, 3) for t in tokens)


def sessions_path(account: str = "") -> Path:
    acct = (account or "").strip().lower()
    if acct:
        spec = get_account_spec(acct)
        if spec and spec.get("sessions_file"):
            return Path(spec["sessions_file"]).expanduser()
    env_p = os.environ.get("COLAB_SESSIONS_FILE", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    env_acct = os.environ.get("COLAB_ACCOUNT", "").strip().lower()
    if env_acct:
        spec = get_account_spec(env_acct)
        if spec and spec.get("sessions_file"):
            return Path(spec["sessions_file"]).expanduser()
    return _default_sessions_file() if os.environ.get("HOME") else DEFAULT_SESSIONS


def all_sessions_paths() -> list[tuple[str, Path]]:
    accs = load_accounts()
    if accs:
        return [(nm, Path(sp["sessions_file"]).expanduser()) for nm, sp in accs.items() if sp.get("sessions_file")]
    return [("", sessions_path())]


def lock_dir_and_prefix(account: str = "") -> tuple[Path, bool, str]:
    """Return (lock_dir, shared_flag, lock_filename_prefix) isolated per account."""
    bp = board_path()
    shared = is_shared_board(bp)
    acct = re.sub(r"[^a-z0-9_-]", "", (account or "").strip().lower())
    if not acct or acct == "default":
        return bp.parent, shared, "assign.lock."
    pref = f"assign.{acct}.lock."
    if not shared or os.access(bp.parent, os.W_OK | os.X_OK):
        return bp.parent, shared, pref
    return accounts_dir() / acct, False, "assign.lock."


def sync_cache_path(bp: Path | None = None) -> Path:
    env_p = os.environ.get("COLAB_SYNC_CACHE_FILE", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return (bp or board_path()).parent / "sync_status.json"


def keepalive_dir(bp: Path | None = None) -> Path:
    env_p = os.environ.get("COLAB_KEEPALIVE_DIR", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return (bp or board_path()).parent / "keepalive"


def keepalive_state_path(session: str = "", endpoint: str = "", bp: Path | None = None) -> Path:
    raw = str(endpoint or session or "unknown").strip()
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._-") or "unknown"
    return keepalive_dir(bp) / f"{safe}.json"


def _pid_is_keepalive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    proc_cmd = Path(f"/proc/{pid}/cmdline")
    if proc_cmd.is_file():
        with contextlib.suppress(OSError):
            cmd = proc_cmd.read_bytes().decode("utf-8", errors="ignore").replace("\x00", " ")
            return "keepalive" in cmd
    try:
        r = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, timeout=5)
        return r.returncode == 0 and "keepalive" in (r.stdout or "")
    except Exception:
        return False


def stop_keepalive_daemon(session: str = "", endpoint: str = "", *, bp: Path | None = None) -> bool:
    """Stop any local TFE keep-alive daemon matching `endpoint` or `session` (safe PID identity check)."""
    kdir = keepalive_dir(bp)
    if not kdir.is_dir():
        return False
    stopped = False
    target_ep = str(endpoint or "").strip()
    target_sess = str(session or "").strip()
    for p in list(kdir.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        r_ep = str(rec.get("endpoint") or "").strip()
        r_sess = str(rec.get("session") or "").strip()
        matched = (target_ep and r_ep == target_ep) or (target_sess and r_sess == target_sess)
        if not matched:
            continue
        pid = int(rec.get("pid") or 0)
        if pid > 0 and pid != os.getpid() and _pid_is_keepalive(pid):
            with contextlib.suppress(OSError):
                os.kill(pid, 15)  # SIGTERM
                stopped = True
        with contextlib.suppress(OSError):
            p.unlink(missing_ok=True)
    return stopped


GCP_GPU_CATALOG: dict[str, dict[str, Any]] = {
    "G4": {"gpu": "G4", "machine_type": "g4-standard-48", "accelerator_type": "", "accelerator_count": 0, "vram_mib": 96000, "hourly_usd_spot": 1.60, "hourly_usd_ondemand": 4.00},
    "A100": {"gpu": "A100", "machine_type": "a2-highgpu-1g", "accelerator_type": "", "accelerator_count": 0, "vram_mib": 40960, "hourly_usd_spot": 1.10, "hourly_usd_ondemand": 3.67},
    "L4": {"gpu": "L4", "machine_type": "g2-standard-8", "accelerator_type": "", "accelerator_count": 0, "vram_mib": 23040, "hourly_usd_spot": 0.28, "hourly_usd_ondemand": 0.84},
    "T4": {"gpu": "T4", "machine_type": "n1-standard-8", "accelerator_type": "nvidia-tesla-t4", "accelerator_count": 1, "vram_mib": 15360, "hourly_usd_spot": 0.14, "hourly_usd_ondemand": 0.55},
    "H100": {"gpu": "H100", "machine_type": "a3-highgpu-1g", "accelerator_type": "", "accelerator_count": 0, "vram_mib": 81920, "hourly_usd_spot": 3.50, "hourly_usd_ondemand": 10.50},
}


def is_gcp_endpoint(endpoint: str) -> bool:
    ep = str(endpoint or "").strip().lower()
    return ep.startswith("gce://") or ep.startswith("gcp://")


def parse_gce_uri(raw: str) -> dict[str, str] | None:
    """Parse `gce://[project/]<zone>/<[user@]instance>` into normalized fields."""
    s = str(raw or "").strip()
    low = s.lower()
    if not (low.startswith("gce://") or low.startswith("gcp://")):
        return None
    parts = [p for p in s[6:].strip("/").split("/") if p]
    if len(parts) == 2:
        project, zone, inst_raw = "", parts[0], parts[1]
    elif len(parts) == 3:
        project, zone, inst_raw = parts[0], parts[1], parts[2]
    else:
        return None
    ssh_user, instance = (inst_raw.split("@", 1) if "@" in inst_raw else ("", inst_raw))
    if not zone or not instance:
        return None
    ep = f"gce://{project}/{zone}/{instance}" if project else f"gce://{zone}/{instance}"
    return {"project": project.strip(), "zone": zone.strip(), "instance": instance.strip(), "ssh_user": ssh_user.strip(), "endpoint": ep}


def gcp_path() -> Path:
    env_p = os.environ.get("COLAB_GCP_FILE", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return _default_sessions_file().parent / "gcp.json"


def _load_gcp_doc() -> dict[str, Any]:
    gp = gcp_path()
    if not gp.exists():
        return {"targets": {}}
    try:
        raw = json.loads(gp.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"targets": {}}
        tmap = raw.get("targets") if isinstance(raw.get("targets"), dict) else {}
        return {"targets": {str(k).strip(): v for k, v in tmap.items() if isinstance(v, dict)}}
    except Exception:
        return {"targets": {}}


def _save_gcp_doc(doc: dict[str, Any]) -> None:
    gp = gcp_path()
    gp.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(gp, doc, file_mode=0o600, prefix=".gcp_")


def _normalize_gcp_target(alias: str, raw: dict[str, Any]) -> dict[str, Any]:
    gpu = re.sub(r"[^A-Z0-9]", "", str(raw.get("gpu") or "").upper()) or "G4"
    cat = GCP_GPU_CATALOG.get(gpu, GCP_GPU_CATALOG["G4"])
    spot = bool(raw.get("spot", True))
    proj = str(raw.get("project") or "").strip()
    zone = str(raw.get("zone") or "").strip()
    inst = str(raw.get("instance") or alias).strip()
    ep = str(raw.get("endpoint") or "").strip() or (f"gce://{proj}/{zone}/{inst}" if proj and zone else (f"gce://{zone}/{inst}" if zone else ""))
    default_usd = float(cat["hourly_usd_spot"] if spot else cat["hourly_usd_ondemand"])
    try:
        hourly = float(raw["hourly_usd"]) if raw.get("hourly_usd") is not None else default_usd
    except (TypeError, ValueError):
        hourly = default_usd
    return {
        "alias": str(raw.get("alias") or alias).strip(),
        "provider": "gcp",
        "project": proj,
        "zone": zone,
        "instance": inst,
        "ssh_user": str(raw.get("ssh_user") or "").strip(),
        "iap": bool(raw.get("iap", False)),
        "gpu": gpu,
        "machine_type": str(raw.get("machine_type") or cat["machine_type"]).strip(),
        "vram_mib": int(raw.get("vram_mib") or cat["vram_mib"]),
        "spot": spot,
        "hourly_usd": max(0.0, hourly),
        "remote_dir": str(raw.get("remote_dir") or f"/content/{alias}").strip(),
        "endpoint": ep,
        "enabled": bool(raw.get("enabled", True)),
        "created_at": float(raw.get("created_at") or 0.0),
    }


def load_gcp_targets(*, enabled_only: bool = False) -> dict[str, dict[str, Any]]:
    doc = _load_gcp_doc()
    return {
        alias: norm
        for alias, item in doc.get("targets", {}).items()
        for norm in (_normalize_gcp_target(alias, item),)
        if not enabled_only or norm.get("enabled", True)
    }


def upsert_gcp_target(alias: str, spec: dict[str, Any]) -> dict[str, Any]:
    norm = _normalize_gcp_target(alias, spec)
    if is_banned_a100_80g(norm["gpu"], norm["vram_mib"], norm["endpoint"], norm["machine_type"]):
        raise ValueError(f"A100 80GB is BANNED ({norm['machine_type']} / {norm['vram_mib']} MiB); use G4 or standalone <=40GB A100")
    doc = _load_gcp_doc()
    doc.setdefault("targets", {})[norm["alias"]] = norm
    _save_gcp_doc(doc)
    return norm


def resolve_gcp_target(session: str = "", *, endpoint: str = "", task_id: str = "") -> dict[str, Any] | None:
    """Resolve explicit `gce://...` URI, bound `gcp.json` target, or board GCE endpoint (opt-in only)."""
    targets = load_gcp_targets(enabled_only=False)
    for cand in (endpoint, session):
        parsed = parse_gce_uri(cand)
        if parsed is not None:
            for t in targets.values():
                if t.get("instance") == parsed["instance"] and t.get("zone") == parsed["zone"] and (not parsed["project"] or t.get("project") == parsed["project"]):
                    merged = dict(t)
                    if parsed.get("ssh_user"):
                        merged["ssh_user"] = parsed["ssh_user"]
                    return merged
            return _normalize_gcp_target(parsed["instance"], parsed)
    s_clean = str(session or "").strip()
    if s_clean:
        if s_clean in targets:
            return targets[s_clean]
        for t in targets.values():
            if t.get("instance") == s_clean:
                return t
    raw_b = _read_board_unlocked_raw()
    for bucket in ("active", "offers"):
        m = raw_b.get(bucket)
        if isinstance(m, dict):
            for k, v in m.items():
                if isinstance(v, dict) and ((s_clean and (v.get("session") == s_clean or k == s_clean)) or (task_id and k == task_id)):
                    parsed = parse_gce_uri(str(v.get("endpoint") or ""))
                    if parsed is not None:
                        base = _normalize_gcp_target(s_clean or parsed["instance"], parsed)
                        if v.get("gpu"):
                            base["gpu"] = str(v["gpu"])
                        if v.get("vram_mib"):
                            base["vram_mib"] = int(v["vram_mib"])
                        return base
    return None


def build_gcp_ssh_cmd(target: dict[str, Any], remote_cmd: str = "") -> list[str]:
    """Build non-interactive `gcloud compute ssh` argv for a resolved GCP target."""
    inst = str(target.get("instance") or "").strip()
    zone = str(target.get("zone") or "").strip()
    proj = str(target.get("project") or "").strip()
    user = str(target.get("ssh_user") or "").strip()
    dest = f"{user}@{inst}" if user else inst
    cmd = ["gcloud", "compute", "ssh", dest, "--zone", zone]
    if proj:
        cmd.extend(["--project", proj])
    if target.get("iap"):
        cmd.append("--tunnel-through-iap")
    cmd.append("--quiet")
    if remote_cmd:
        cmd.extend(["--command", remote_cmd])
    return cmd


def _atomic_write_json(target: Path, payload: Any, *, file_mode: int, prefix: str = ".tmp_") -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=prefix, dir=str(target.parent))
    try:
        os.chmod(tmp, file_mode)
        with os.fdopen(fd, "w", encoding="utf-8") as tf:
            json.dump(payload, tf, indent=2, ensure_ascii=False)
            tf.write("\n")
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def is_shared_board(bp: Path | None = None) -> bool:
    bp = bp or board_path()
    if os.environ.get("COLAB_BOARD_FILE", "").strip():
        return True
    try:
        st = bp.parent.stat()
        return bool(st.st_mode & (stat.S_IWGRP | stat.S_ISGID))
    except OSError:
        return False


def normalize_owner(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (raw or "").strip().lower())


def resolve_current_owner(strict: bool = False) -> str:
    raw = (
        os.environ.get("COLAB_OWNER", "").strip()
        or os.environ.get("SUDO_USER", "").strip()
        or os.environ.get("USER", "").strip()
    )
    if not raw:
        try:
            raw = getpass.getuser()
        except Exception:
            raw = ""
    owner = normalize_owner(raw)
    if not owner or owner in GENERIC_OWNERS:
        if strict:
            raise SystemExit(
                f"ERROR: invalid/generic owner {raw!r}; use a personal Linux user or set COLAB_OWNER=<yourname>"
            )
        return ""
    return owner


def parse_owner(task_id: str) -> str:
    if not TASK_RE.match(task_id):
        raise SystemExit(
            f"ERROR: task must match <owner>-<task> (e.g. alice-sft), got: {task_id}"
        )
    owner = task_id.split("-", 1)[0]
    if owner in GENERIC_OWNERS:
        raise SystemExit(
            f"ERROR: generic owner '{owner}' is not allowed; use your Linux username or set COLAB_OWNER"
        )
    return owner


def resolve_task_and_owner(raw_task: str) -> tuple[str, str]:
    """Normalize optional short task name and enforce owner match on shared boards."""
    task_id = raw_task.strip().lower()
    if "-" not in task_id and SHORT_TASK_RE.match(task_id):
        me = resolve_current_owner(strict=True)
        task_id = f"{me}-{task_id}"
    owner = parse_owner(task_id)
    enforce = is_shared_board() or os.environ.get("COLAB_BOARD_ENFORCE_OWNER") == "1"
    if enforce:
        me = resolve_current_owner(strict=True)
        if owner != me:
            raise SystemExit(
                f"ERROR: owner mismatch: current user '{me}' cannot modify '{task_id}' (owner '{owner}')"
            )
    return task_id, owner


def lookup_local_endpoint(session_name: str, *, account: str = "") -> str:
    """Resolve session_name -> Colab endpoint from local sessions.json (0ms, no network)."""
    if not session_name:
        return ""
    paths = [sessions_path(account)] if account else [p for _nm, p in all_sessions_paths()]
    seen: set[Path] = set()
    for sp in paths:
        if sp in seen or not sp.exists():
            continue
        seen.add(sp)
        try:
            raw = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                entry = raw.get(session_name)
                if isinstance(entry, dict):
                    ep = str(entry.get("endpoint") or "")
                    if ep:
                        return ep
        except Exception:
            pass
    return ""


def _read_board_unlocked_raw() -> dict[str, Any]:
    bp = board_path()
    if not bp.exists():
        return {}
    try:
        raw = json.loads(bp.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def resolve_session_account(
    sess: str = "",
    *,
    endpoint: str = "",
    task_id: str = "",
    explicit_account: str = "",
) -> str:
    """Resolve owning Colab account for a session/endpoint/task without overwriting caller creds."""
    exp = (explicit_account or "").strip().lower()
    if exp:
        return exp
    accs = load_accounts()
    if not accs:
        return os.environ.get("COLAB_ACCOUNT", "").strip().lower()

    ep_clean = (endpoint or "").strip()
    sess_clean = (sess or "").strip()
    tid_clean = (task_id or "").strip().lower()
    raw_b = _read_board_unlocked_raw()
    for bucket in ("active", "offers"):
        items = raw_b.get(bucket, {})
        if not isinstance(items, dict):
            continue
        for k, rec in items.items():
            if not isinstance(rec, dict):
                continue
            matched = (
                (tid_clean and str(k).lower() == tid_clean)
                or (sess_clean and str(rec.get("session") or "") == sess_clean)
                or (ep_clean and str(rec.get("endpoint") or "") == ep_clean)
            )
            if matched:
                acct = str(rec.get("account") or "").strip().lower()
                if acct and acct in accs:
                    return acct

    for nm, sp in all_sessions_paths():
        if not nm or not sp.exists():
            continue
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if sess_clean and sess_clean in data:
                return nm
            if ep_clean:
                for entry in data.values():
                    if isinstance(entry, dict) and str(entry.get("endpoint") or "") == ep_clean:
                        return nm
        except Exception:
            continue

    env_acct = os.environ.get("COLAB_ACCOUNT", "").strip().lower()
    if env_acct and env_acct in accs:
        return env_acct
    return default_account_name()


def colab_env(account: str = "", *, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment for `colab` CLI calls scoped to `account`."""
    env = dict(base_env if base_env is not None else os.environ)
    acct = (account or "").strip().lower() or env.get("COLAB_ACCOUNT", "").strip().lower()
    spec = get_account_spec(acct) if acct else None
    if spec is None:
        return env
    env["COLAB_ACCOUNT"] = spec["name"]
    env["COLAB_CLI_AUTH"] = spec["auth"]
    sf = str(spec.get("sessions_file") or "").strip()
    if sf:
        env["COLAB_SESSIONS_FILE"] = sf
    if spec["auth"] == "adc" and spec.get("adc_file"):
        env["GOOGLE_APPLICATION_CREDENTIALS"] = str(spec["adc_file"])
    else:
        gac = env.get("GOOGLE_APPLICATION_CREDENTIALS", "")
        if gac and str(accounts_dir()) in gac:
            env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
    return env


def colab_cmd(*args: str, account: str = "") -> list[str]:
    """Build a `colab` CLI command, honoring account profile, COLAB_CLI_AUTH, and --config."""
    acct = (account or "").strip().lower() or os.environ.get("COLAB_ACCOUNT", "").strip().lower()
    spec = get_account_spec(acct) if acct else None
    has_auth_flag = any(a == "--auth" or a.startswith("--auth=") for a in args)
    has_cfg_flag = any(a == "--config" or a.startswith("--config=") for a in args)
    if spec is not None:
        prefix = ["colab"]
        if not has_auth_flag and spec.get("auth"):
            prefix.extend(["--auth", spec["auth"]])
        sf = str(spec.get("sessions_file") or "").strip()
        def_sf = str(_default_sessions_file())
        if not has_cfg_flag and sf and (sf != def_sf or spec.get("auth") == "adc"):
            prefix.extend(["--config", sf])
        return [*prefix, *args]
    auth = os.environ.get("COLAB_CLI_AUTH", "").strip().lower()
    if not has_auth_flag and auth in ("adc", "oauth2"):
        return ["colab", "--auth", auth, *args]
    return ["colab", *args]


def colab_exec_spec(
    *args: str,
    account: str = "",
    base_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Return (cmd_argv, subprocess_env) routed to `account`."""
    return colab_cmd(*args, account=account), colab_env(account=account, base_env=base_env)


def _live_sessions_for_one(account: str = "") -> tuple[set[str], set[str], dict[str, str], list[dict[str, str]]] | None:
    if os.environ.get("COLAB_BOARD_SKIP_LIVE_CHECK") == "1":
        return None
    cmd, env = colab_exec_spec("sessions", account=account)
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            return None
        names: set[str] = set()
        endpoints: set[str] = set()
        name_to_ep: dict[str, str] = {}
        rows: list[dict[str, str]] = []
        for line in r.stdout.splitlines():
            sline = line.strip()
            if sline.startswith("[colab]"):
                continue
            m = re.match(
                r"^\[([^\]]+)\]\s+(\S+)(?:\s*\|\s*Hardware:\s*([^|]+?)\s*\|\s*Shape:\s*([^|]+?)\s*\|\s*Variant:\s*(\S+))?",
                sline,
            )
            if not m or (m.group(3) is None and len(sline.split()) > 2):
                continue
            nm, ep = m.group(1).strip(), m.group(2).strip()
            endpoints.add(ep)
            if nm != "?":
                names.add(nm)
                name_to_ep[nm] = ep
            rows.append(
                {
                    "name": nm,
                    "endpoint": ep,
                    "hardware": (m.group(3) or "").strip(),
                    "shape": (m.group(4) or "").strip(),
                    "variant": (m.group(5) or "").strip(),
                    "account": account,
                }
            )
        return names, endpoints, name_to_ep, rows
    except Exception:
        return None


def live_sessions_detailed(*, account: str = "") -> tuple[set[str], set[str], dict[str, str], list[dict[str, str]], set[str]] | None:
    """Query one or all enabled accounts and return (names, endpoints, name_to_ep, rows, probed_accounts)."""
    if os.environ.get("COLAB_BOARD_SKIP_LIVE_CHECK") == "1":
        return None
    if account:
        one = _live_sessions_for_one(account)
        if one is None:
            return None
        return one[0], one[1], one[2], one[3], {account}
    accts = ordered_account_names(enabled_only=True)
    if not accts:
        one = _live_sessions_for_one("")
        if one is None:
            return None
        return one[0], one[1], one[2], one[3], {""}

    names: set[str] = set()
    endpoints: set[str] = set()
    name_to_ep: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    probed: set[str] = set()
    with ThreadPoolExecutor(max_workers=min(4, len(accts))) as pool:
        futs = [(acct, pool.submit(_live_sessions_for_one, acct)) for acct in accts]
        for acct, fut in futs:
            res = fut.result()
            if res is None:
                continue
            probed.add(acct)
            names.update(res[0])
            endpoints.update(res[1])
            name_to_ep.update(res[2])
            rows.extend(res[3])
    if not probed:
        return None
    return names, endpoints, name_to_ep, rows, probed


def live_sessions_info(*, account: str = "") -> tuple[set[str], set[str], dict[str, str]] | None:
    """Return (names, endpoints, name_to_endpoint) from `colab sessions`, or None on probe error."""
    det = live_sessions_detailed(account=account)
    if det is None:
        return None
    return det[0], det[1], det[2]


def resolve_endpoint(session_name: str, explicit_ep: str = "", *, account: str = "") -> str:
    ep = explicit_ep.strip()
    if ep:
        return ep
    gt = resolve_gcp_target(session_name)
    if gt is not None and gt.get("endpoint"):
        return str(gt["endpoint"])
    ep = lookup_local_endpoint(session_name, account=account)
    if ep:
        return ep
    live = live_sessions_info(account=account)
    if live is not None:
        return live[2].get(session_name, "")
    return ""


def attach_local_session(
    local_sess: str,
    endpoint: str,
    gpu: str = "",
    *,
    account: str = "",
) -> bool:
    """Inject a valid colab-cli SessionState stub into caller/account sessions.json (0600).

    With token_expires_at=None, colab-cli's State.get_session() automatically refreshes
    the live proxy token & URL from list_assignments() on the next `colab ssh`/`exec`.
    """
    if not local_sess or not endpoint:
        return False
    sp = sessions_path(account=account)
    sp.parent.mkdir(parents=True, exist_ok=True)
    lock_p = Path(f"{sp}.lock")
    acc = re.sub(r"[^A-Z0-9]", "", (gpu or "").upper()) or "NONE"
    if acc == "NONE":
        if "-g4-" in endpoint:
            acc = "G4"
        elif "-a100-" in endpoint:
            acc = "A100"
        elif "-h100-" in endpoint:
            acc = "H100"
        elif "-l4-" in endpoint:
            acc = "L4"
        elif "-t4-" in endpoint:
            acc = "T4"
    variant = "GPU" if acc != "NONE" else "DEFAULT"
    shape = "HIGHMEM" if "-hm-" in endpoint else "STANDARD"
    stub = {
        "name": local_sess,
        "token": "",
        "url": "",
        "endpoint": endpoint,
        "token_expires_at": None,
        "variant": variant,
        "accelerator": acc,
        "machine_shape": shape,
        "kernel_id": None,
        "session_id": None,
        "last_execution": None,
        "running": None,
    }
    with open(lock_p, "a+", encoding="utf-8") as lf:
        with contextlib.suppress(OSError):
            os.chmod(lock_p, 0o600)
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        data: dict[str, Any] = {}
        if sp.exists():
            try:
                raw = json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    data = raw
            except Exception:
                data = {}
        # Keep existing entry if it already points to the same endpoint with a live token
        cur = data.get(local_sess)
        if not (isinstance(cur, dict) and cur.get("endpoint") == endpoint and cur.get("token")):
            data[local_sess] = stub
            _atomic_write_json(sp, data, file_mode=0o600, prefix=".sessions_")
    return True


def team_handoff_enabled(flag: bool, *, self_only: bool = False) -> bool:
    if self_only:
        return False
    return (
        bool(flag)
        or os.environ.get("COLAB_BOARD_TEAM_HANDOFF", "").strip().lower() in ("1", "true", "yes")
        or is_shared_board()
    )


def default_return_hold_min() -> float:
    raw = os.environ.get("COLAB_BOARD_RETURN_HOLD_MIN", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return RETURN_HOLD_DEFAULT_MIN


def vm_pin_key(endpoint: str, sess: str = "") -> str:
    ep = (endpoint or "").strip()
    if ep:
        return ep
    s = (sess or "").strip()
    return f"sess:{s}" if s else ""


def add_vm_return_pin(
    state: dict[str, Any],
    vkey: str,
    *,
    task_id: str,
    owner: str,
    sess: str,
    priority: int,
    reason: str,
    now: float,
) -> None:
    """Pin a yielded task as next-up on its warm home VM (deduping prior entries for task_id)."""
    if not vkey:
        return
    q_map = state.setdefault("vm_return_queue", {})
    entries = [e for e in q_map.get(vkey, []) if isinstance(e, dict) and e.get("task") != task_id]
    entries.append(
        {
            "task": task_id,
            "owner": owner,
            "session": sess,
            "priority": max(1, int(priority)),
            "reason": reason or "",
            "at": now,
            "expires_at": now + PRIORITY_CREDIT_TTL_SEC,
        }
    )
    q_map[vkey] = entries


def remove_from_return_queue(state: dict[str, Any], task_id: str) -> bool:
    """Remove task_id from all VM return queues; returns True if any pin was removed."""
    q_map = state.setdefault("vm_return_queue", {})
    removed = False
    for vk in list(q_map.keys()):
        cur = q_map.get(vk)
        if not isinstance(cur, list):
            q_map.pop(vk, None)
            continue
        nxt = [e for e in cur if isinstance(e, dict) and e.get("task") != task_id]
        if len(nxt) != len(cur):
            removed = True
        if nxt:
            q_map[vk] = nxt
        else:
            q_map.pop(vk, None)
    return removed


def active_vm_return_pins(state: dict[str, Any], vkey: str, exclude_task: str = "") -> list[dict[str, Any]]:
    if not vkey:
        return []
    raw = state.get("vm_return_queue", {}).get(vkey, [])
    if not isinstance(raw, list):
        return []
    return [e for e in raw if isinstance(e, dict) and e.get("task") and e.get("task") != exclude_task]


def pick_ready_return_target(
    state: dict[str, Any],
    pins: list[dict[str, Any]],
    *,
    owner: str,
    endpoint: str,
    vram: int,
) -> tuple[str, bool]:
    """Pick earliest pinned lender on this VM that is ready in waiters (returns (task_id, is_cross_owner))."""
    waiters = state.get("waiters", {})
    for p in pins:
        tid = str(p.get("task") or "")
        w = waiters.get(tid)
        if not isinstance(w, dict):
            continue
        req_vram = int(w.get("min_vram_mib", 0))
        if vram > 0 and req_vram > 0 and vram < req_vram:
            continue
        req_ep = str(w.get("require_endpoint") or "")
        if req_ep and endpoint and req_ep != endpoint:
            continue
        is_cross = str(w.get("owner") or p.get("owner") or "") != owner
        if is_cross and not endpoint:
            continue
        return tid, is_cross
    return "", False


def remove_from_prestage(state: dict[str, Any], task_id: str) -> bool:
    """Release any active pre-stage reservation held by task_id."""
    pmap = state.setdefault("prestage_for", {})
    removed = False
    for vk in list(pmap.keys()):
        rec = pmap.get(vk)
        if not isinstance(rec, dict) or rec.get("task") == task_id:
            pmap.pop(vk, None)
            if isinstance(rec, dict) and rec.get("task") == task_id:
                removed = True
    return removed


def pick_ready_prestage_target(
    state: dict[str, Any],
    vkey: str,
    *,
    owner: str,
    endpoint: str,
    vram: int,
    exclude_task: str = "",
) -> tuple[str, bool]:
    """Return (task_id, is_cross_owner) if this VM has a ready pre-stage reserver in waiters."""
    if not vkey:
        return "", False
    rec = state.get("prestage_for", {}).get(vkey)
    if not isinstance(rec, dict):
        return "", False
    tid = str(rec.get("task") or "")
    if not tid or tid == exclude_task:
        return "", False
    w = state.get("waiters", {}).get(tid)
    if not isinstance(w, dict):
        return "", False
    req_vram = int(w.get("min_vram_mib", 0))
    if vram > 0 and req_vram > 0 and vram < req_vram:
        return "", False
    is_cross = str(w.get("owner") or rec.get("owner") or "") != owner
    if is_cross and not endpoint:
        return "", False
    return tid, is_cross


def team_prestage_allowed(target_rec: dict[str, Any] | None = None) -> bool:
    if os.environ.get("COLAB_BOARD_ALLOW_TEAM_PRESTAGE", "").strip().lower() in ("1", "true", "yes"):
        return True
    return bool(isinstance(target_rec, dict) and target_rec.get("allow_prestage"))


def now_ts() -> float:
    return time.time()


def fmt_ttl(expires_at: float, now: float) -> str:
    rem = int(expires_at - now)
    if rem <= 0:
        return "expired"
    m, s = divmod(rem, 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def fmt_age(ts: float, now: float) -> str:
    age = max(0, int(now - ts))
    m, _ = divmod(age, 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m ago" if h else f"{m}m ago"


def empty_state() -> dict[str, Any]:
    return {
        "version": 1,
        "active": {},
        "waiters": {},
        "offers": {},
        "claimed_ids": {},
        "priority_credits": {},
        "vm_return_queue": {},
        "prestage_for": {},
        "cooldown_until": 0.0,
        "cooldown_reason": "",
        "account_cooldowns": {},
    }


def get_cooldown(account: str = "") -> tuple[float, str]:
    """Return (remaining_sec, reason) if a 412 cooldown is active (per-account or global)."""
    now = now_ts()
    acct = (account or "").strip().lower()
    with locked_board(write=False) as st:
        acds = st.get("account_cooldowns")
        if acct:
            if isinstance(acds, dict) and isinstance(acds.get(acct), dict):
                entry = acds[acct]
                rem_a = float(entry.get("until") or 0.0) - now
                if rem_a > 0:
                    return rem_a, str(entry.get("reason") or "")
            # Fall back to legacy top-level cooldown ONLY when running without per-account registry or for 'default'
            if acct != "default" and load_accounts():
                return 0.0, ""
        until = float(st.get("cooldown_until") or 0.0)
        reason = str(st.get("cooldown_reason") or "")
    rem = until - now
    return (rem, reason) if rem > 0 else (0.0, "")


def set_cooldown(sec: float, reason: str = "412", *, account: str = "") -> float:
    """Record a 412 cooldown timestamp atomically on board.json (per-account + legacy compatible)."""
    now = now_ts()
    target = now + max(0.0, float(sec))
    acct = (account or "").strip().lower()
    with locked_board(write=True) as st:
        if acct:
            acds = st.setdefault("account_cooldowns", {})
            cur = acds.get(acct) if isinstance(acds.get(acct), dict) else {}
            prev_a = float(cur.get("until") or 0.0)
            if target > prev_a:
                acds[acct] = {"until": target, "reason": reason}
            # Preserve top-level cooldown ONLY when single-account / no multi-account registry exists
            if acct == "default" and len(load_accounts()) <= 1:
                prev = float(st.get("cooldown_until") or 0.0)
                if target > prev:
                    st["cooldown_until"] = target
                    st["cooldown_reason"] = reason
            return max(0.0, float((acds.get(acct) or {}).get("until") or 0.0) - now)
        prev = float(st.get("cooldown_until") or 0.0)
        if target > prev:
            st["cooldown_until"] = target
            st["cooldown_reason"] = reason
        return max(0.0, float(st.get("cooldown_until") or 0.0) - now)


def prune_expired(state: dict[str, Any], now: float, *, keep_offer_id: str = "") -> None:
    acds = state.setdefault("account_cooldowns", {})
    if isinstance(acds, dict):
        old_cd = [
            k for k, v in acds.items() if not isinstance(v, dict) or float(v.get("until") or 0.0) <= now
        ]
        for k in old_cd:
            acds.pop(k, None)
    for bucket in ("waiters", "offers"):
        items = state.setdefault(bucket, {})
        expired = [
            k for k, v in items.items()
            if float(v.get("expires_at", 0)) <= now
            and not (bucket == "offers" and keep_offer_id and v.get("offer_id") == keep_offer_id)
        ]
        for k in expired:
            items.pop(k, None)
    active = state.setdefault("active", {})
    if isinstance(active, dict):
        stale_active = [
            k for k, v in active.items()
            if (now - float(v.get("vm_born_at", v.get("started_at", now)))) > ACTIVE_MAX_AGE_SEC
            or (now - float(v.get("updated_at", v.get("started_at", now)))) > ACTIVE_MAX_AGE_SEC
        ]
        for k in stale_active:
            active.pop(k, None)
    claimed = state.setdefault("claimed_ids", {})
    if isinstance(claimed, dict):
        old = [k for k, v in claimed.items() if now - float(v.get("at", 0)) > 86400]
        for k in old:
            claimed.pop(k, None)
    credits = state.setdefault("priority_credits", {})
    if isinstance(credits, dict):
        old_c = [k for k, v in credits.items() if float(v.get("expires_at", 0)) <= now]
        for k in old_c:
            credits.pop(k, None)
    ret_q = state.setdefault("vm_return_queue", {})
    if isinstance(ret_q, dict):
        for vk in list(ret_q.keys()):
            cur = ret_q.get(vk)
            if not isinstance(cur, list):
                ret_q.pop(vk, None)
                continue
            kept = [e for e in cur if isinstance(e, dict) and float(e.get("expires_at", 0)) > now]
            if kept:
                ret_q[vk] = kept
            else:
                ret_q.pop(vk, None)
    pmap = state.setdefault("prestage_for", {})
    if isinstance(pmap, dict):
        old_p = [k for k, v in pmap.items() if not isinstance(v, dict) or float(v.get("expires_at", 0)) <= now]
        for k in old_p:
            pmap.pop(k, None)


def reconcile_live_active(
    state: dict[str, Any],
    live_names: set[str],
    live_eps: set[str],
    now: float,
    current_owner: str = "",
    *,
    probed_accounts: set[str] | None = None,
) -> list[str]:
    """Prune active entries confirmed gone from `colab sessions` (safe across multi-user peers & accounts)."""
    active = state.setdefault("active", {})
    removed: list[str] = []
    for tid, rec in list(active.items()):
        updated = float(rec.get("updated_at", rec.get("started_at", now)))
        if now - updated < RECONCILE_GRACE_SEC:
            continue
        rec_acct = str(rec.get("account") or "").strip().lower()
        if probed_accounts is not None and rec_acct and rec_acct not in probed_accounts:
            continue
        sess = str(rec.get("session") or "")
        ep = str(rec.get("endpoint") or "")
        if is_gcp_endpoint(ep):
            continue
        rec_owner = str(rec.get("owner") or "")
        if ep:
            if ep not in live_eps and (not sess or sess not in live_names):
                active.pop(tid, None)
                removed.append(tid)
                mark_sync_ended(task_id=tid, session=sess, endpoint=ep, clean_stop=False, reason="reclaimed")
        elif current_owner and rec_owner == current_owner and sess and sess not in live_names:
            active.pop(tid, None)
            removed.append(tid)
            mark_sync_ended(task_id=tid, session=sess, endpoint=ep, clean_stop=False, reason="reclaimed")
    return removed


def _prune_sync_entries(entries: dict[str, dict[str, Any]], now: float) -> dict[str, dict[str, Any]]:
    kept: dict[str, dict[str, Any]] = {}
    for k, v in entries.items():
        if not isinstance(v, dict):
            continue
        ts = max(float(v.get("seen_at") or 0.0), float(v.get("lost_at") or 0.0), float(v.get("started_at") or 0.0))
        if ts > 0 and (now - ts) > SYNC_CACHE_TTL_SEC and not v.get("alive"):
            continue
        kept[str(k)] = v
    if len(kept) > SYNC_CACHE_MAX_ENTRIES:
        ordered = sorted(
            kept.items(),
            key=lambda kv: (
                1 if kv[1].get("alive") else 0,
                max(float(kv[1].get("seen_at") or 0.0), float(kv[1].get("lost_at") or 0.0)),
            ),
            reverse=True,
        )
        kept = dict(ordered[:SYNC_CACHE_MAX_ENTRIES])
    return kept


def _reset_sync_for_new_vm(prev_sync: Any, now: float) -> dict[str, Any]:
    """Clear previous VM sync timestamps on endpoint rollover while preserving status_path hint."""
    if not isinstance(prev_sync, dict) or not prev_sync:
        return {}
    hint_path = str(prev_sync.get("status_path") or "").strip()
    if not hint_path:
        return {}
    return {
        "status": "none",
        "rc": 0,
        "cycle": 0,
        "elapsed_sec": 0,
        "last_attempt_at": 0.0,
        "last_attempt_utc": "",
        "last_ok_at": 0.0,
        "last_ok_utc": "",
        "src": "",
        "dst": "",
        "detail": "",
        "status_path": hint_path,
        "every_min": 0.0,
        "final": False,
        "armed_at": 0.0,
    }


def _merge_sync_dicts(prev: dict[str, Any], patch: dict[str, Any], now: float) -> dict[str, Any]:
    merged = dict(prev) if isinstance(prev, dict) else {}
    p = {k: v for k, v in patch.items() if v is not None} if isinstance(patch, dict) else {}
    if not p:
        return merged
    prev_st = str(merged.get("status") or "")
    new_st = str(p.get("status") or "")
    prev_ok = float(merged.get("last_ok_at") or 0.0)
    new_ok = float(p.get("last_ok_at") or 0.0)
    # Preserve recently armed sync dst/metadata until cycle 1 emits last_sync.json
    if new_st == "none" and prev_st == "armed":
        armed_at = float(merged.get("armed_at") or 0.0)
        if armed_at <= 0 or (now - armed_at) <= 1800.0:
            return merged
    if prev_ok > 0:
        if prev_st == "ok" and new_st == "armed" and new_ok <= 0:
            # Same-VM re-arm: keep last known good timestamp until new cycle lands
            p["last_ok_at"] = prev_ok
            p["last_ok_utc"] = merged.get("last_ok_utc") or ""
        if new_st == "ok" and new_ok == prev_ok:
            if not p.get("detail") and merged.get("detail"):
                p["detail"] = merged["detail"]
            if not int(p.get("cycle") or 0) and int(merged.get("cycle") or 0):
                p["cycle"] = merged["cycle"]
            if not int(p.get("elapsed_sec") or 0) and int(merged.get("elapsed_sec") or 0):
                p["elapsed_sec"] = merged["elapsed_sec"]
    # Preserve last known good timestamp across transient sync errors
    if new_st == "err" and new_ok <= 0:
        if prev_ok > 0:
            p["last_ok_at"] = merged["last_ok_at"]
            p["last_ok_utc"] = merged.get("last_ok_utc") or ""
    for fld in ("src", "dst", "status_path"):
        if not p.get(fld) and merged.get(fld):
            p[fld] = merged[fld]
    if not p.get("every_min") and merged.get("every_min"):
        p["every_min"] = merged["every_min"]
    if new_st == "armed" and "armed_at" not in p:
        p["armed_at"] = now
    merged.update(p)
    return merged


@contextlib.contextmanager
def _locked_sync_cache(write: bool = True, cache_path: Path | None = None) -> Iterator[dict[str, Any]]:
    cp = cache_path or sync_cache_path()
    shared = is_shared_board(cp if cp.parent == board_path().parent else board_path())
    file_mode = 0o660 if shared else 0o600
    if write:
        cp.parent.mkdir(parents=True, exist_ok=True)
    lock_p = cp.parent / f"{cp.name}.lock"

    def _read() -> dict[str, Any]:
        out: dict[str, Any] = {"version": 1, "entries": {}}
        if cp.exists():
            try:
                raw = json.loads(cp.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
                    out["entries"] = _prune_sync_entries(raw["entries"], now_ts())
            except Exception:
                pass
        return out

    if not write:
        if lock_p.exists():
            try:
                with open(lock_p, "r", encoding="utf-8") as lf:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
                    yield _read()
                    return
            except OSError:
                pass
        yield _read()
        return

    with open_lockfile(lock_p, shared) as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        data = _read()
        yield data
        data["entries"] = _prune_sync_entries(data.get("entries", {}), now_ts())
        _atomic_write_json(cp, data, file_mode=file_mode, prefix=".sync_")


def read_sync_cache(cache_path: Path | None = None) -> dict[str, dict[str, Any]]:
    with _locked_sync_cache(write=False, cache_path=cache_path) as data:
        return dict(data.get("entries", {}))


def _find_matching_sync_key(
    entries: dict[str, dict[str, Any]],
    *,
    task_id: str = "",
    session: str = "",
    endpoint: str = "",
) -> str:
    if task_id and task_id in entries:
        return task_id
    # Reclaim/handoff reuse: only match session/endpoint when alive or task matches/empty
    for k, rec in entries.items():
        if session and rec.get("session") == session:
            if not task_id or not rec.get("task") or rec.get("task") == task_id:
                return k
    if endpoint:
        for k, rec in entries.items():
            if rec.get("endpoint") == endpoint and rec.get("alive"):
                if not task_id or not rec.get("task") or rec.get("task") == task_id:
                    return k
    if session and session in entries and not entries[session].get("task"):
        return session
    return ""


def upsert_sync_entry(
    *,
    session: str = "",
    task_id: str = "",
    endpoint: str = "",
    owner: str = "",
    gpu: str = "",
    account: str = "",
    vm_born_at: float = 0.0,
    started_at: float = 0.0,
    stage: str | None = None,
    progress_pct: float | None = None,
    alive: bool | None = None,
    sync_patch: dict[str, Any] | None = None,
    cache_path: Path | None = None,
    now: float | None = None,
) -> dict[str, dict[str, Any]]:
    ts = now if now is not None else now_ts()
    with _locked_sync_cache(write=True, cache_path=cache_path) as data:
        entries = data.setdefault("entries", {})
        old_k = _find_matching_sync_key(entries, task_id=task_id, session=session, endpoint=endpoint)
        target_k = task_id or old_k or session or endpoint
        if not target_k:
            return dict(entries)
        rec = dict(entries.pop(old_k, {})) if old_k and old_k != target_k else dict(entries.get(target_k, {}))
        old_ep = str(rec.get("endpoint") or "")
        if old_ep and endpoint and old_ep != endpoint:
            rec["sync"] = _reset_sync_for_new_vm(rec.get("sync"), ts)
            if vm_born_at <= 0:
                rec.pop("vm_born_at", None)
        rec["key"] = target_k
        if session:
            rec["session"] = session
        if task_id:
            rec["task"] = task_id
        if endpoint:
            rec["endpoint"] = endpoint
        if owner:
            rec["owner"] = owner
        if gpu:
            rec["gpu"] = gpu
        if account:
            rec["account"] = account.strip().lower()
        if vm_born_at > 0:
            rec["vm_born_at"] = vm_born_at
        if started_at > 0 and not float(rec.get("started_at") or 0.0):
            rec["started_at"] = started_at
        if stage is not None and stage != "":
            rec["stage"] = stage
        if progress_pct is not None:
            rec["progress_pct"] = float(progress_pct)
        if alive is True:
            rec["alive"] = True
            rec["seen_at"] = ts
            rec["lost_at"] = 0.0
            rec["clean_stop"] = False
            rec["ended_reason"] = ""
        elif alive is False:
            rec["alive"] = False
            if not float(rec.get("lost_at") or 0.0):
                rec["lost_at"] = ts
        if not float(rec.get("seen_at") or 0.0):
            rec["seen_at"] = ts
        if sync_patch:
            rec["sync"] = _merge_sync_dicts(rec.get("sync") or {}, sync_patch, ts)
        entries[target_k] = rec
        return dict(entries)


def mark_sync_ended(
    *,
    task_id: str = "",
    session: str = "",
    endpoint: str = "",
    clean_stop: bool = False,
    reason: str = "",
    cache_path: Path | None = None,
    now: float | None = None,
) -> None:
    ts = now if now is not None else now_ts()
    if reason in ("stopped", "reclaimed"):
        with contextlib.suppress(Exception):
            stop_keepalive_daemon(session=session, endpoint=endpoint)
    try:
        with _locked_sync_cache(write=True, cache_path=cache_path) as data:
            entries = data.setdefault("entries", {})
            k = _find_matching_sync_key(entries, task_id=task_id, session=session, endpoint=endpoint)
            if not k:
                return
            rec = entries[k]
            rec["alive"] = False
            if not float(rec.get("lost_at") or 0.0):
                rec["lost_at"] = ts
            if clean_stop:
                rec["clean_stop"] = True
            if reason:
                rec["ended_reason"] = reason
            elif not rec.get("ended_reason"):
                rec["ended_reason"] = "stopped" if rec.get("clean_stop") else "reclaimed"
    except Exception:
        pass


def reconcile_sync_cache(
    *,
    live_sessions: list[dict[str, Any]],
    active_tasks: dict[str, dict[str, Any]],
    now: float | None = None,
    mark_missing: bool = True,
    cache_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Sync live Colab sessions + board active metadata into sync_status.json and snapshot vanished VMs."""
    ts = now if now is not None else now_ts()
    sess_to_task = {str(r.get("session")): r for r in active_tasks.values() if isinstance(r, dict) and r.get("session")}
    ep_to_task = {str(r.get("endpoint")): r for r in active_tasks.values() if isinstance(r, dict) and r.get("endpoint")}
    live_eps = {str(s.get("endpoint") or "") for s in live_sessions if s.get("endpoint")}
    live_names = {str(s.get("name") or "") for s in live_sessions if s.get("name") and not s.get("is_unknown")}

    with _locked_sync_cache(write=True, cache_path=cache_path) as data:
        entries = data.setdefault("entries", {})
        for s in live_sessions:
            sname = str(s.get("name") or "")
            sep = str(s.get("endpoint") or "")
            is_unk = bool(s.get("is_unknown"))
            arec = sess_to_task.get(sname) or (ep_to_task.get(sep) if sep else None) or {}
            tid = str(arec.get("task") or "")
            if is_unk and not tid and not (sep and _find_matching_sync_key(entries, endpoint=sep)):
                continue
            old_k = _find_matching_sync_key(entries, task_id=tid, session="" if is_unk else sname, endpoint=sep)
            target_k = tid or old_k or ("" if is_unk else sname) or sep
            if not target_k:
                continue
            rec = dict(entries.pop(old_k, {})) if old_k and old_k != target_k else dict(entries.get(target_k, {}))
            old_ep = str(rec.get("endpoint") or "")
            if old_ep and sep and old_ep != sep:
                rec["sync"] = _reset_sync_for_new_vm(rec.get("sync"), ts)
                if not s.get("vm_born_at") and not arec.get("vm_born_at"):
                    rec.pop("vm_born_at", None)
            rec["key"] = target_k
            if not is_unk and sname:
                rec["session"] = sname
            if tid:
                rec["task"] = tid
            if sep:
                rec["endpoint"] = sep
            if s.get("owner") and s.get("owner") != "?":
                rec["owner"] = str(s["owner"])
            elif arec.get("owner"):
                rec["owner"] = str(arec["owner"])
            if s.get("hardware"):
                rec["gpu"] = str(s["hardware"])
            acct_s = str(s.get("account") or arec.get("account") or "").strip().lower()
            if acct_s:
                rec["account"] = acct_s
            if s.get("vm_born_at"):
                rec["vm_born_at"] = float(s["vm_born_at"])
            elif arec.get("vm_born_at"):
                rec["vm_born_at"] = float(arec["vm_born_at"])
            if arec.get("started_at") and not float(rec.get("started_at") or 0.0):
                rec["started_at"] = float(arec["started_at"])
            if arec.get("stage"):
                rec["stage"] = str(arec["stage"])
            if "progress_pct" in arec:
                rec["progress_pct"] = float(arec["progress_pct"])
            rec["alive"] = True
            rec["seen_at"] = ts
            rec["lost_at"] = 0.0
            rec["clean_stop"] = False
            rec["ended_reason"] = ""
            entries[target_k] = rec

        if mark_missing:
            for k, rec in list(entries.items()):
                if not isinstance(rec, dict) or not rec.get("alive"):
                    continue
                ep = str(rec.get("endpoint") or "")
                sess = str(rec.get("session") or "")
                still_live = bool((ep and ep in live_eps) or (sess and sess in live_names))
                if not still_live:
                    rec["alive"] = False
                    if not float(rec.get("lost_at") or 0.0):
                        rec["lost_at"] = ts
                    if not rec.get("ended_reason"):
                        rec["ended_reason"] = "stopped" if rec.get("clean_stop") else "reclaimed"
        return dict(entries)


def open_lockfile(lock_p: Path, shared: bool) -> Any:
    """Open or create a POSIX lockfile with safe permissions even under restrictive umasks."""
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    mode = 0o660 if shared else 0o600
    fd = os.open(str(lock_p), os.O_CREAT | os.O_RDWR, mode)
    try:
        st = os.fstat(fd)
        if st.st_uid == os.getuid() and (st.st_mode & 0o777) != mode:
            with contextlib.suppress(OSError):
                os.fchmod(fd, mode)
    except OSError:
        pass
    return os.fdopen(fd, "r+", encoding="utf-8")


def ascii_bar(pct: float, width: int = 8) -> str:
    pct = max(0.0, min(100.0, float(pct)))
    filled = int(round(pct / 100.0 * width))
    return "█" * filled + "░" * (width - filled)


def fmt_eta_remaining(eta_at: float, now: float) -> str:
    rem = int(eta_at - now)
    if rem <= 0:
        over_m = max(1, (-rem) // 60)
        return f"+{over_m}m"
    m = max(1, (rem + 30) // 60)
    h, m = divmod(m, 60)
    return f"~{h}h{m:02d}m" if h else f"~{m}m"


def default_grace_min(gpu: str, endpoint: str = "") -> float:
    acc = re.sub(r"[^A-Z0-9]", "", (gpu or "").upper())
    if not acc and endpoint:
        for g in ("G4", "A100", "H100", "L4", "T4"):
            if f"-{g.lower()}-" in endpoint.lower():
                acc = g
                break
    if acc in SCARCE_GPUS:
        env_v = os.environ.get("COLAB_BOARD_GRACE_MIN", "").strip()
        if env_v:
            try:
                return max(0.0, float(env_v))
            except ValueError:
                pass
        return 10.0
    return 0.0


@contextlib.contextmanager
def locked_board(write: bool = True, *, keep_offer_id: str = "") -> Iterator[dict[str, Any]]:
    bp = board_path()
    shared = is_shared_board(bp)
    file_mode = 0o660 if shared else 0o600
    if write:
        bp.parent.mkdir(parents=True, exist_ok=True)
    lock_p = bp.parent / f"{bp.name}.lock"

    def _read_state() -> dict[str, Any]:
        state = empty_state()
        if bp.exists():
            try:
                raw = json.loads(bp.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    state.update(raw)
            except Exception:
                pass
        prune_expired(state, now_ts(), keep_offer_id=keep_offer_id)
        return state

    if not write:
        if lock_p.exists():
            try:
                with open(lock_p, "r", encoding="utf-8") as lf:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
                    yield _read_state()
                    return
            except OSError:
                pass
        yield _read_state()
        return

    with open_lockfile(lock_p, shared) as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        state = _read_state()
        yield state
        _atomic_write_json(bp, state, file_mode=file_mode, prefix=".board_")


def waiter_sort_key(
    w: dict[str, Any], wid: str, endpoint: str, now: float
) -> tuple[int, int, float, str]:
    """Order eligible waiters: higher priority first, then warm-VM endpoint affinity, then FIFO."""
    prio = int(w.get("priority", 0))
    pref = 0 if (endpoint and str(w.get("preferred_endpoint") or "") == endpoint) else 1
    return (-prio, pref, float(w.get("created_at", now)), wid)


def retarget_offers_for(state: dict[str, Any], task_id: str, now: float) -> None:
    """If a waiter leaves without claiming an offer aimed at it, open/retarget that warm GPU."""
    for off in state.get("offers", {}).values():
        if off.get("target") != task_id:
            continue
        owner = off.get("owner", "")
        vram = int(off.get("vram_mib", 0))
        allow_team = bool(off.get("allow_team", False))
        ep = str(off.get("endpoint") or "")
        same_owner = []
        team_waiters = []
        for wid, w in state.get("waiters", {}).items():
            if wid == task_id:
                continue
            if vram > 0 and int(w.get("min_vram_mib", 0)) > vram:
                continue
            req_ep = str(w.get("require_endpoint") or "")
            if req_ep and req_ep != ep:
                continue
            item = (waiter_sort_key(w, wid, ep, now), wid)
            if w.get("owner") == owner:
                same_owner.append(item)
            elif allow_team:
                team_waiters.append(item)
        # Prioritize ready pinned lenders, then prestaged reserver on this exact VM, then general waiters
        vkey = vm_pin_key(ep, str(off.get("session") or ""))
        ret_tid, _ = pick_ready_return_target(
            state,
            active_vm_return_pins(state, vkey, exclude_task=task_id),
            owner=owner,
            endpoint=ep,
            vram=vram,
        )
        pre_tid, _ = pick_ready_prestage_target(
            state, vkey, owner=owner, endpoint=ep, vram=vram, exclude_task=task_id
        )
        if ret_tid:
            off["target"] = ret_tid
            off["return_to"] = ret_tid
        elif pre_tid:
            off["target"] = pre_tid
            off["prestage_for"] = pre_tid
        elif same_owner:
            same_owner.sort(key=lambda x: x[0])
            off["target"] = same_owner[0][1]
        elif team_waiters:
            team_waiters.sort(key=lambda x: x[0])
            off["target"] = team_waiters[0][1]
        else:
            off["target"] = ""


def cmd_whoami(args: argparse.Namespace) -> int:
    print(resolve_current_owner(strict=True))
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    task_id, owner = resolve_task_and_owner(args.task)
    now = now_ts()
    with locked_board(write=True) as st:
        prev = st["waiters"].get(task_id, {})
        credit = st.setdefault("priority_credits", {}).get(task_id, {})
        if args.priority is not None:
            prio = max(0, int(args.priority))
        else:
            prio = max(int(prev.get("priority", 0)), int(credit.get("priority", 0)))
        pref_ep = (
            (args.prefer_endpoint or "").strip()
            or str(prev.get("preferred_endpoint") or "")
            or str(credit.get("preferred_endpoint") or "")
        )
        req_ep = pref_ep if getattr(args, "same_vm", False) else str(prev.get("require_endpoint") or "")
        req_acct = getattr(args, "account", None)
        acct_val = (
            str(req_acct).strip().lower()
            if req_acct is not None
            else str(prev.get("account") or "").strip().lower()
        )
        wait_rec: dict[str, Any] = {
            "task": task_id,
            "owner": owner,
            "min_vram_mib": int(args.min_vram),
            "priority": prio,
            "preferred_endpoint": pref_ep,
            "require_endpoint": req_ep,
            "note": args.note or prev.get("note", ""),
            "created_at": float(prev.get("created_at", now)),
            "updated_at": now,
            "expires_at": now + args.ttl_min * 60,
        }
        if acct_val:
            wait_rec["account"] = acct_val
        st["waiters"][task_id] = wait_rec
    prio_s = f" priority=P{prio}" if prio > 0 else ""
    pin_s = f" same_vm={req_ep}" if req_ep else ""
    acct_s = f" acct={acct_val}" if acct_val else ""
    print(f"WAITING {task_id} min_vram={args.min_vram}MiB ttl={args.ttl_min}m{prio_s}{pin_s}{acct_s}")
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    task_id, _ = resolve_task_and_owner(args.task)
    now = now_ts()
    with locked_board(write=True) as st:
        removed = st["waiters"].pop(task_id, None) is not None
        dropped_pre = remove_from_prestage(st, task_id)
        dropped_pin = False
        if getattr(args, "drop_return", False):
            dropped_pin = remove_from_return_queue(st, task_id)
            st.setdefault("priority_credits", {}).pop(task_id, None)
        retarget_offers_for(st, task_id, now)
    extra = []
    if dropped_pre:
        extra.append("released prestage reservation")
    if dropped_pin:
        extra.append("dropped return pin")
    extra_s = f" ({', '.join(extra)})" if extra else ""
    print(f"{'CANCELLED' if (removed or dropped_pin or dropped_pre) else 'NOT_WAITING'} {task_id}{extra_s}")
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    task_id, owner = resolve_task_and_owner(args.task)
    now = now_ts()
    explicit_acct = str(getattr(args, "account", "") or "").strip().lower()
    with locked_board(write=True) as st:
        prev = st["active"].get(task_id, {})
        account = (
            explicit_acct
            or str(prev.get("account") or "").strip().lower()
            or resolve_session_account(args.session, endpoint=args.endpoint or str(prev.get("endpoint") or ""), task_id=task_id)
        )
        endpoint = resolve_endpoint(args.session, args.endpoint or "", account=account)
        st["waiters"].pop(task_id, None)
        st["offers"].pop(args.session, None)
        st.setdefault("priority_credits", {}).pop(task_id, None)
        remove_from_return_queue(st, task_id)
        remove_from_prestage(st, task_id)
        retarget_offers_for(st, task_id, now)
        prev = st["active"].get(task_id, {})
        prev_born = float(prev.get("vm_born_at", prev.get("started_at", now)))
        rec: dict[str, Any] = {
            "task": task_id,
            "owner": owner,
            "session": args.session,
            "endpoint": endpoint or prev.get("endpoint", ""),
            "account": account,
            "gpu": args.gpu or prev.get("gpu", ""),
            "vram_mib": int(args.vram if args.vram is not None else prev.get("vram_mib", 0)),
            "note": args.note if args.note is not None else prev.get("note", ""),
            "allow_prestage": bool(getattr(args, "allow_prestage", False) or prev.get("allow_prestage", False)),
            "vm_born_at": prev_born if prev.get("session") == args.session else now,
            "started_at": float(prev.get("started_at", now)),
            "updated_at": now,
            "phase": args.phase or prev.get("phase", "run"),
            "stage": args.stage if args.stage is not None else prev.get("stage", ""),
        }
        if args.eta_min is not None:
            eta_m = max(0.0, float(args.eta_min))
            rec["est_total_min"] = float(prev.get("est_total_min") or eta_m)
            rec["eta_at"] = now + eta_m * 60.0
            rec["progress_pct"] = float(args.pct) if args.pct is not None else float(prev.get("progress_pct", 0.0))
        elif args.pct is not None:
            rec["progress_pct"] = max(0.0, min(100.0, float(args.pct)))
            if "eta_at" in prev:
                rec["eta_at"] = prev["eta_at"]
            if "est_total_min" in prev:
                rec["est_total_min"] = prev["est_total_min"]
        else:
            for k in ("est_total_min", "eta_at", "progress_pct"):
                if k in prev:
                    rec[k] = prev[k]
        st["active"][task_id] = rec
    eta_s = f" eta={args.eta_min:g}m" if args.eta_min is not None else ""
    acct_s = f" account={account}" if account else ""
    print(f"REGISTERED {task_id} session={args.session} vram={args.vram or 0}MiB{eta_s}{acct_s}")
    return 0


def update_task_health(
    task: str,
    *,
    health: str,
    health_note: str = "",
    session: str = "",
) -> bool:
    """Persist patrol health status (`ok|warn|abort`) & short note onto an active board entry."""
    h = str(health or "").strip().lower()
    if h not in ("ok", "warn", "abort"):
        return False
    task_id, owner = resolve_task_and_owner(task)
    now = now_ts()
    note_clean = re.sub(r"\s+", " ", str(health_note or "")).strip()[:120]
    with locked_board(write=True) as st:
        rec = st["active"].get(task_id)
        if rec is None and session:
            for tid, r in st["active"].items():
                if isinstance(r, dict) and r.get("session") == session:
                    rec = r
                    break
        if rec is None:
            return False
        rec["health"] = h
        rec["health_at"] = now
        if note_clean:
            rec["health_note"] = note_clean
        elif h == "ok":
            rec.pop("health_note", None)
        rec["updated_at"] = now
    return True


def handoff_extra_session(
    *,
    from_task: str,
    owner: str,
    session: str,
    account: str = "",
    gpu: str = "",
    vram_mib: int = 0,
    allow_team: bool = False,
    offer_ttl_min: float = 5.0,
    target_grace_min: float = 2.0,
) -> tuple[str, str, str]:
    """Atomically offer a multi-win extra GPU to the highest-priority eligible waiter.

    Returns ("HANDOFF", target_task, offer_id) if an eligible waiter matched,
    or ("NO_WAITER", "", "") if nobody is waiting (caller should stop the extra GPU immediately).
    Does NOT mutate `active[from_task]`.
    """
    now = now_ts()
    acct_norm = str(account or "").strip().lower()
    endpoint = resolve_endpoint(session, account=acct_norm)
    if is_banned_a100_80g(gpu, vram_mib, endpoint):
        return "NO_WAITER", "", ""
    with locked_board(write=True) as st:
        same_owner_waiters: list[tuple[tuple, str]] = []
        team_waiters: list[tuple[tuple, str]] = []
        for wid, w in st["waiters"].items():
            if wid == from_task:
                continue
            req_vram = int(w.get("min_vram_mib", 0))
            if vram_mib > 0 and req_vram > 0 and vram_mib < req_vram:
                continue
            req_ep = str(w.get("require_endpoint") or "")
            if req_ep and req_ep != endpoint:
                continue
            w_acct = str(w.get("account") or "").strip().lower()
            if w_acct and acct_norm:
                allowed = {x.strip() for x in w_acct.split(",") if x.strip()}
                if allowed and acct_norm not in allowed:
                    continue
            item = (waiter_sort_key(w, wid, endpoint, now), wid)
            if w.get("owner") == owner:
                same_owner_waiters.append(item)
            elif allow_team and endpoint:
                team_waiters.append(item)

        target = ""
        is_team_offer = False
        if same_owner_waiters:
            same_owner_waiters.sort(key=lambda x: x[0])
            _, target = same_owner_waiters[0]
        elif team_waiters:
            team_waiters.sort(key=lambda x: x[0])
            _, target = team_waiters[0]
            is_team_offer = True

        if not target:
            return ("NO_WAITER", "", "")

        oid = uuid.uuid4().hex[:12]
        offer_ttl_m = max(1.0, float(offer_ttl_min))
        target_grace_m = max(0.0, min(float(target_grace_min), offer_ttl_m))
        st["offers"][session] = {
            "offer_id": oid,
            "session": session,
            "endpoint": endpoint,
            "account": acct_norm,
            "owner": owner,
            "from_task": from_task,
            "target": target,
            "target_expires_at": now + target_grace_m * 60.0,
            "allow_team": bool(allow_team or is_team_offer),
            "grace": False,
            "multi_win": True,
            "gpu": gpu,
            "vram_mib": int(vram_mib),
            "vm_born_at": now,
            "offered_at": now,
            "expires_at": now + offer_ttl_m * 60.0,
        }
        return ("HANDOFF", target, oid)


def cmd_progress(args: argparse.Namespace) -> int:
    task_id, owner = resolve_task_and_owner(args.task)
    now = now_ts()
    with locked_board(write=True) as st:
        rec = st["active"].get(task_id)
        if rec is None:
            if not args.session:
                print(
                    f"ERROR: active task '{task_id}' not found; run `register` first or pass --session",
                    file=sys.stderr,
                )
                return 2
            rec = {
                "task": task_id,
                "owner": owner,
                "session": args.session,
                "endpoint": resolve_endpoint(args.session),
                "gpu": "",
                "vram_mib": 0,
                "note": "",
                "vm_born_at": now,
                "started_at": now,
            }
            st["active"][task_id] = rec

        started = float(rec.get("started_at", now))
        elapsed_min = max(0.0, (now - started) / 60.0)
        pct = float(args.pct) if args.pct is not None else None
        eta_min = float(args.eta_min) if args.eta_min is not None else None

        if pct is not None:
            pct = max(0.0, min(100.0, pct))
            rec["progress_pct"] = pct
        if eta_min is not None:
            eta_min = max(0.0, eta_min)
            rec["eta_at"] = now + eta_min * 60.0
            if pct is None and (elapsed_min + eta_min) > 0:
                rec["progress_pct"] = min(99.0, max(0.0, elapsed_min / (elapsed_min + eta_min) * 100.0))
        elif pct is not None and 0.0 < pct < 100.0:
            est_tot = float(rec.get("est_total_min") or 0.0)
            if elapsed_min >= 1.0:
                rem_min = elapsed_min * (100.0 - pct) / pct
                rec["eta_at"] = now + rem_min * 60.0
            elif est_tot > 0:
                rec["eta_at"] = now + est_tot * (100.0 - pct) / 100.0 * 60.0

        if args.phase:
            rec["phase"] = args.phase
        if args.stage is not None:
            rec["stage"] = args.stage
        health_arg = str(getattr(args, "health", "") or "").strip().lower()
        health_note_arg = getattr(args, "health_note", None)
        if health_arg:
            rec["health"] = health_arg
            rec["health_at"] = now
            if health_note_arg is not None:
                rec["health_note"] = re.sub(r"\s+", " ", str(health_note_arg)).strip()[:120]
            elif health_arg == "ok":
                rec.pop("health_note", None)
        elif health_note_arg is not None:
            rec["health_note"] = re.sub(r"\s+", " ", str(health_note_arg)).strip()[:120]
        rec["updated_at"] = now

        cur_pct = float(rec.get("progress_pct", 0.0))
        eta_txt = fmt_eta_remaining(float(rec["eta_at"]), now) if rec.get("eta_at") else "?"
        phase_txt = rec.get("phase", "run")
        stage_txt = f" ({rec['stage']})" if rec.get("stage") else ""
        health_val = str(rec.get("health") or "")
        health_txt = f" HEALTH={health_val.upper()}" if health_val else ""
        if health_val and rec.get("health_note"):
            health_txt += f" [{rec['health_note']}]"
    print(f"PROGRESS {task_id} [{ascii_bar(cur_pct, 10)}] {cur_pct:3.0f}% {phase_txt.upper()} {eta_txt}{stage_txt}{health_txt}")
    return 0


def cmd_claim(args: argparse.Namespace) -> int:
    task_id, owner = resolve_task_and_owner(args.task)
    filter_acct = str(getattr(args, "account", "") or "").strip().lower()
    configured_accounts = load_accounts()
    live_det = live_sessions_detailed(account=filter_acct)
    now = now_ts()
    with locked_board(write=True) as st:
        waiter = st["waiters"].get(task_id, {})
        credit = st.setdefault("priority_credits", {}).get(task_id, {})
        pref_ep = str(waiter.get("preferred_endpoint") or "") or str(credit.get("preferred_endpoint") or "")
        req_ep = str(waiter.get("require_endpoint") or "")
        min_vram = int(
            args.min_vram
            if args.min_vram is not None
            else waiter.get("min_vram_mib", 0)
        )
        # Drop offers & stale active entries confirmed gone from `colab sessions`
        if live_det is not None:
            live_names, live_eps, _, _, probed_accts = live_det
            reconcile_live_active(st, live_names, live_eps, now, owner, probed_accounts=probed_accts)
            stale = []
            for s, off in st["offers"].items():
                off_acct_s = str(off.get("account") or "").strip().lower()
                if off_acct_s and off_acct_s not in probed_accts:
                    continue
                ep = str(off.get("endpoint") or "")
                if s not in live_names and (not ep or ep not in live_eps):
                    stale.append(s)
            for s in stale:
                st["offers"].pop(s, None)

        excl_sess = str(getattr(args, "exclude_session", "") or "").strip()
        candidates = []
        for sess, off in st["offers"].items():
            if excl_sess and sess == excl_sess:
                continue
            off_acct = str(off.get("account") or "").strip().lower()
            if filter_acct and off_acct and off_acct != filter_acct:
                continue
            if off_acct and configured_accounts and off_acct not in configured_accounts:
                continue
            is_same_owner = off.get("owner") == owner
            allow_team = bool(off.get("allow_team", False))
            if not is_same_owner and not allow_team:
                continue
            target = off.get("target", "")
            target_exp = float(off.get("target_expires_at") or 0.0)
            vram = int(off.get("vram_mib", 0))
            if target and target != task_id:
                # Honor exclusive target window; fall open to other eligible waiters after target_expires_at
                if not (target_exp > 0 and now >= target_exp):
                    continue
            if vram > 0 and min_vram > 0 and vram < min_vram:
                continue
            if is_banned_a100_80g(str(off.get("gpu") or ""), vram, str(off.get("endpoint") or "")):
                continue
            # Cross-owner team handoff requires endpoint so caller can attach locally
            ep = str(off.get("endpoint") or "")
            if not is_same_owner and not ep:
                continue
            if req_ep and ep != req_ep:
                continue
            # Prefer explicitly targeted offers, then same-owner, then warm-VM affinity, then highest VRAM, then earliest offered
            priority = (
                0 if target == task_id else 1,
                0 if is_same_owner else 1,
                0 if (pref_ep and ep == pref_ep) else 1,
                -vram,
                float(off.get("offered_at", now)),
            )
            candidates.append((priority, sess, off))

        if not candidates:
            print(f"NO_OFFER {task_id}", file=sys.stderr)
            return 1

        candidates.sort(key=lambda x: x[0])
        _, sess, off = candidates[0]
        off_acct = str(off.get("account") or "").strip().lower()
        claim_acct = off_acct or filter_acct or resolve_session_account(sess, endpoint=str(off.get("endpoint") or ""))
        st["offers"].pop(sess, None)
        st["waiters"].pop(task_id, None)
        st.setdefault("priority_credits", {}).pop(task_id, None)
        remove_from_return_queue(st, task_id)
        remove_from_prestage(st, task_id)
        offer_id = str(off.get("offer_id") or "")
        if offer_id:
            st.setdefault("claimed_ids", {})[offer_id] = {"by": task_id, "at": now}

        is_same_owner = off.get("owner") == owner
        ep = str(off.get("endpoint") or "") or lookup_local_endpoint(sess, account=claim_acct)
        gpu = str(off.get("gpu") or "")
        local_sess = sess
        attached_team = False

        # Cross-owner handoff (or same-owner on a machine/account lacking `sess` locally): bind a local alias via endpoint
        if (not is_same_owner or not lookup_local_endpoint(sess, account=claim_acct)) and ep:
            if not is_same_owner:
                gpu_suf = re.sub(r"[^a-z0-9]", "", gpu.lower()) or "gpu"
                local_sess = task_id if task_id.endswith(f"-{gpu_suf}") else f"{task_id}-{gpu_suf}"
            attached_team = attach_local_session(local_sess, ep, gpu=gpu, account=claim_acct)

        vkey = vm_pin_key(ep, local_sess)
        other_pins = [str(p.get("task") or "") for p in active_vm_return_pins(st, vkey, exclude_task=task_id)]
        st["active"][task_id] = {
            "task": task_id,
            "owner": owner,
            "session": local_sess,
            "endpoint": ep,
            "account": claim_acct,
            "gpu": gpu,
            "vram_mib": int(off.get("vram_mib", 0)),
            "note": waiter.get("note", "") or f"claimed from {off.get('from_task', '?')}",
            "claimed_from": off.get("from_task", ""),
            "claimed_offer_id": offer_id,
            "borrowed_return_to": other_pins[0] if other_pins else "",
            "vm_born_at": float(off.get("vm_born_at", now)),
            "started_at": now,
            "updated_at": now,
            "phase": "run",
            "stage": "",
        }
    acct_tag = f" [account={claim_acct}]" if claim_acct else ""
    print(f"CLAIMED {local_sess} {int(off.get('vram_mib', 0))} {gpu or 'GPU'}")
    if not is_same_owner or other_pins or claim_acct:
        ret_note = f" (next-up lender pinned on this VM: {other_pins[0]})" if other_pins else ""
        print(
            f"NOTE: shared/warm handoff from {off.get('from_task', '?')} (endpoint={ep}{acct_tag}){ret_note}; "
            f"{'attached to local sessions.json — ' if attached_team else ''}"
            f"first `colab ssh -s {local_sess}` refreshes proxy token automatically. "
            f"Isolate project strictly in /content/{task_id} & /content/venvs/{task_id}; "
            f"NEVER delete or modify peer /content/* or /content/venvs/* directories.",
            file=sys.stderr,
        )
    return 0


def _warn_if_unsynced_on_finish(
    *,
    task_id: str,
    sess: str,
    endpoint: str,
    rec: dict[str, Any],
    now: float,
) -> None:
    if rec.get("phase") == "dev":
        return
    try:
        entries = read_sync_cache()
    except Exception:
        return
    k = _find_matching_sync_key(entries, task_id=task_id, session=sess, endpoint=endpoint)
    entry = entries.get(k) if k else None
    sd = entry.get("sync") if isinstance(entry, dict) and isinstance(entry.get("sync"), dict) else None
    if sd:
        st_val = str(sd.get("status") or "none")
        ok_at = float(sd.get("last_ok_at") or 0.0)
        if st_val == "err":
            print(
                f"WARNING: off-machine sync for {task_id} last failed (rc={sd.get('rc', 1)}); "
                f"flush via `colab-sync watch-sync -s {sess} --src /content/{task_id} --dst hf://buckets/... --once` before stopping!",
                file=sys.stderr,
            )
            return
        if st_val == "ok" and ok_at > 0:
            if (now - ok_at) > 25 * 60:
                print(
                    f"WARNING: last off-machine sync for {task_id} was {fmt_age(ok_at, now)}; "
                    f"flush latest outputs via `colab-sync watch-sync -s {sess} --src /content/{task_id} --dst hf://buckets/... --once` before stopping.",
                    file=sys.stderr,
                )
            return
        if st_val == "armed":
            print(
                f"NOTE: off-machine sync for {task_id} was armed but no completed cycle was logged in sync_status.json; "
                f"confirm `last_sync.json` / HF outputs before stopping.",
                file=sys.stderr,
            )
            return
    started_at = float(rec.get("started_at") or now)
    if rec and (now - started_at) >= 120.0:
        print(
            f"NOTE: no off-machine HF/object-store sync recorded for {task_id}; "
            f"confirm outputs are backed up (`colab-sync watch-sync -s {sess} --src /content/{task_id} --dst hf://buckets/... --once`) before stopping.",
            file=sys.stderr,
        )


def _safe_stop_msg(sess: str, endpoint: str, suffix: str = "") -> str:
    """Format SAFE_TO_STOP message with explicit billing-stop reminder for GCE compatibility sessions."""
    gt = resolve_gcp_target(sess, endpoint=endpoint)
    if gt is not None and gt.get("zone") and gt.get("instance"):
        proj_s = f" --project {gt['project']}" if gt.get("project") else ""
        rate_s = f"${gt['hourly_usd']:.2f}/hr" if gt.get("hourly_usd") else "USD/hr"
        return (
            f"SAFE_TO_STOP_GCP {sess} (continuous {rate_s} GCP billing — run "
            f"`gcloud compute instances stop {gt['instance']} --zone {gt['zone']}{proj_s}` "
            f"or `delete`{('; ' + suffix) if suffix else ''})"
        )
    return f"SAFE_TO_STOP {sess}" + (f" ({suffix})" if suffix else "")


def cmd_finish(args: argparse.Namespace) -> int:
    task_id, owner = resolve_task_and_owner(args.task)
    now = now_ts()
    max_age_h = float(args.max_age_h)
    with locked_board(write=True) as st:
        rec = st["active"].pop(task_id, {})
        remove_from_return_queue(st, task_id)
        remove_from_prestage(st, task_id)
        st.setdefault("priority_credits", {}).pop(task_id, None)
        sess = args.session or rec.get("session", "")
        if not sess:
            print(
                f"ERROR: session unknown for {task_id}; pass --session <sess>",
                file=sys.stderr,
            )
            return 2
        account = (
            str(getattr(args, "account", "") or "").strip().lower()
            or str(rec.get("account") or "").strip().lower()
            or resolve_session_account(sess, endpoint=args.endpoint or str(rec.get("endpoint") or ""), task_id=task_id)
        )
        endpoint = resolve_endpoint(sess, args.endpoint or rec.get("endpoint", ""), account=account)
        _warn_if_unsynced_on_finish(task_id=task_id, sess=sess, endpoint=endpoint, rec=rec, now=now)
        gpu = args.gpu or rec.get("gpu", "")
        vram = int(args.vram if args.vram is not None else rec.get("vram_mib", 0))
        vm_born_at = float(rec.get("vm_born_at", rec.get("started_at", now)))
        vm_age_h = max(0.0, (now - vm_born_at) / 3600.0)

        vkey = vm_pin_key(endpoint, sess)
        pins = active_vm_return_pins(st, vkey, exclude_task=task_id)
        has_return_pin = bool(pins)
        vm_expired = max_age_h > 0 and vm_age_h >= max_age_h
        if is_banned_a100_80g(gpu, vram, endpoint):
            print(f"SAFE_TO_STOP {sess} (A100 80GB banned from new handoffs)")
            mark_sync_ended(task_id=task_id, session=sess, endpoint=endpoint, clean_stop=True, reason="stopped", now=now)
            return 3
        # Borrowed VMs with an active return pin always allow returning to the lender even if --allow-team was omitted
        allow_team = team_handoff_enabled(args.allow_team, self_only=getattr(args, "self_only", False)) or has_return_pin

        # Tier 0: Seamless same-VM return to a ready pinned lender (overrides borrower's own new waiters)
        ret_target, ret_is_cross = pick_ready_return_target(
            st, pins, owner=owner, endpoint=endpoint, vram=vram
        )
        if ret_target and (not ret_is_cross or not vm_expired):
            if vm_expired:
                print(
                    f"WARNING: returning VM {sess} (age={vm_age_h:.1f}h >= {max_age_h:.1f}h) to {ret_target}; plan proactive rotation",
                    file=sys.stderr,
                )
            oid = uuid.uuid4().hex[:12]
            offer_ttl_m = max(1.0, float(args.offer_ttl_min))
            target_grace_m = max(0.0, min(float(args.target_grace_min), offer_ttl_m))
            st["offers"][sess] = {
                "offer_id": oid,
                "session": sess,
                "endpoint": endpoint,
                "account": account,
                "owner": owner,
                "from_task": task_id,
                "return_to": ret_target,
                "return_hold": False,
                "target": ret_target,
                "target_expires_at": now + target_grace_m * 60.0,
                "allow_team": True,
                "grace": False,
                "gpu": gpu,
                "vram_mib": vram,
                "vm_born_at": vm_born_at,
                "offered_at": now,
                "expires_at": now + offer_ttl_m * 60.0,
            }
            print(
                f"HANDOFF {sess} -> {ret_target} offer_id={oid} ttl={offer_ttl_m:g}m "
                f"(RETURN-TO-LENDER; DO NOT STOP — keep /content/{ret_target} & /content/venvs/* intact, scrub tokens only; "
                f"safety reap after {offer_ttl_m:g}m: `reap {task_id} --session {sess} --offer-id {oid}`)"
            )
            mark_sync_ended(task_id=task_id, session=sess, endpoint=endpoint, clean_stop=True, reason="handoff", now=now)
            return 0

        # Tier 0.5: Warm pre-staged reserver on this exact VM (skip when VM reached proactive rotation age)
        pre_target, pre_is_cross = pick_ready_prestage_target(
            st, vkey, owner=owner, endpoint=endpoint, vram=vram, exclude_task=task_id
        )
        if pre_target and not vm_expired:
            oid = uuid.uuid4().hex[:12]
            offer_ttl_m = max(1.0, float(args.offer_ttl_min))
            target_grace_m = max(0.0, min(float(args.target_grace_min), offer_ttl_m))
            st["offers"][sess] = {
                "offer_id": oid,
                "session": sess,
                "endpoint": endpoint,
                "account": account,
                "owner": owner,
                "from_task": task_id,
                "prestage_for": pre_target,
                "target": pre_target,
                "target_expires_at": now + target_grace_m * 60.0,
                "allow_team": True if pre_is_cross else bool(allow_team),
                "grace": False,
                "gpu": gpu,
                "vram_mib": vram,
                "vm_born_at": vm_born_at,
                "offered_at": now,
                "expires_at": now + offer_ttl_m * 60.0,
            }
            print(
                f"HANDOFF {sess} -> {pre_target} offer_id={oid} ttl={offer_ttl_m:g}m "
                f"(PRESTAGED; DO NOT STOP — keep /content/{pre_target}, /content/venvs/* & /content/hf_cache intact; "
                f"safety reap after {offer_ttl_m:g}m: `reap {task_id} --session {sess} --offer-id {oid}`)"
            )
            mark_sync_ended(task_id=task_id, session=sess, endpoint=endpoint, clean_stop=True, reason="handoff", now=now)
            return 0

        # Tier 1: Other eligible waiters jump in (do not hand >=max_age_h VMs to unpinned new tasks)
        same_owner_pinned = []
        same_owner_waiters = []
        team_waiters = []
        for wid, w in st["waiters"].items():
            if wid == task_id:
                continue
            req_vram = int(w.get("min_vram_mib", 0))
            if vram > 0 and req_vram > 0 and vram < req_vram:
                continue
            req_ep = str(w.get("require_endpoint") or "")
            if req_ep and req_ep != endpoint:
                continue
            item = (waiter_sort_key(w, wid, endpoint, now), wid)
            if w.get("owner") == owner:
                if req_ep and req_ep == endpoint:
                    same_owner_pinned.append(item)
                else:
                    same_owner_waiters.append(item)
            elif allow_team:
                team_waiters.append(item)

        target = ""
        is_team_offer = False
        if same_owner_pinned:
            same_owner_pinned.sort(key=lambda x: x[0])
            _, target = same_owner_pinned[0]
            if vm_expired:
                print(
                    f"WARNING: handing VM {sess} (age={vm_age_h:.1f}h >= {max_age_h:.1f}h) to --same-vm waiter {target}; plan proactive rotation",
                    file=sys.stderr,
                )
        elif same_owner_waiters:
            if vm_expired:
                print(
                    f"SAFE_TO_STOP {sess} (vm_age={vm_age_h:.1f}h >= {max_age_h:.1f}h; rotate to fresh VM)"
                )
                mark_sync_ended(task_id=task_id, session=sess, endpoint=endpoint, clean_stop=True, reason="stopped", now=now)
                return 3
            same_owner_waiters.sort(key=lambda x: x[0])
            _, target = same_owner_waiters[0]
        elif team_waiters:
            if vm_expired:
                print(
                    f"SAFE_TO_STOP {sess} (vm_age={vm_age_h:.1f}h >= {max_age_h:.1f}h; skip team handoff)"
                )
                mark_sync_ended(task_id=task_id, session=sess, endpoint=endpoint, clean_stop=True, reason="stopped", now=now)
                return 3
            if not endpoint:
                print(
                    f"SAFE_TO_STOP {sess} (endpoint unknown; cannot attach for team handoff)"
                )
                mark_sync_ended(task_id=task_id, session=sess, endpoint=endpoint, clean_stop=True, reason="stopped", now=now)
                return 3
            team_waiters.sort(key=lambda x: x[0])
            _, target = team_waiters[0]
            is_team_offer = True

        if target:
            oid = uuid.uuid4().hex[:12]
            offer_ttl_m = max(1.0, float(args.offer_ttl_min))
            target_grace_m = max(0.0, min(float(args.target_grace_min), offer_ttl_m))
            st["offers"][sess] = {
                "offer_id": oid,
                "session": sess,
                "endpoint": endpoint,
                "account": account,
                "owner": owner,
                "from_task": task_id,
                "target": target,
                "target_expires_at": now + target_grace_m * 60.0,
                "allow_team": bool(allow_team),
                "grace": False,
                "gpu": gpu,
                "vram_mib": vram,
                "vm_born_at": vm_born_at,
                "offered_at": now,
                "expires_at": now + offer_ttl_m * 60.0,
            }
            if is_team_offer:
                print(
                    f"HANDOFF {sess} -> {target} offer_id={oid} ttl={offer_ttl_m:g}m "
                    f"(TEAM; DO NOT STOP — scrub tokens only, preserve peer /content & /content/venvs/*; "
                    f"safety reap after {offer_ttl_m:g}m: `reap {task_id} --session {sess} --offer-id {oid}`)"
                )
            else:
                print(
                    f"HANDOFF {sess} -> {target} offer_id={oid} ttl={offer_ttl_m:g}m "
                    f"(DO NOT STOP; safety reap after {offer_ttl_m:g}m: `reap {task_id} --session {sess} --offer-id {oid}`)"
                )
            mark_sync_ended(task_id=task_id, session=sess, endpoint=endpoint, clean_stop=True, reason="handoff", now=now)
            return 0

        # Tier 2: Nobody waiting yet, but a paused lender is still pinned on this VM -> bounded RETURN_HOLD
        if pins and not vm_expired:
            ret_hold_m = (
                max(0.0, float(args.return_hold_min))
                if getattr(args, "return_hold_min", None) is not None
                else default_return_hold_min()
            )
            if ret_hold_m > 0:
                lender_tid = str(pins[0].get("task") or "")
                oid = uuid.uuid4().hex[:12]
                can_team = bool(allow_team and endpoint)
                st["offers"][sess] = {
                    "offer_id": oid,
                    "session": sess,
                    "endpoint": endpoint,
                    "account": account,
                    "owner": owner,
                    "from_task": task_id,
                    "return_to": lender_tid,
                    "return_hold": True,
                    "target": "",
                    "allow_team": can_team,
                    "grace": True,
                    "gpu": gpu,
                    "vram_mib": vram,
                    "vm_born_at": vm_born_at,
                    "offered_at": now,
                    "expires_at": now + ret_hold_m * 60.0,
                }
                scope = "TEAM" if can_team else "SELF"
                print(
                    f"RETURN_HOLD {sess} offer_id={oid} ttl={ret_hold_m:g}m return_to={lender_tid} scope={scope} "
                    f"(DO NOT STOP YET — {lender_tid} data/env preserved; open for jump-in or lender reclaim; "
                    f"run `reap {task_id} --session {sess} --offer-id {oid}` after {ret_hold_m:g}m)"
                )
                return 4

        # Tier 3: Optional silent grace hold for scarce GPUs when no one is waiting and no lender pin exists
        grace_min = (
            max(0.0, float(args.grace_min))
            if args.grace_min is not None
            else default_grace_min(gpu, endpoint)
        )
        if grace_min > 0 and not vm_expired:
            oid = uuid.uuid4().hex[:12]
            st["offers"][sess] = {
                "offer_id": oid,
                "session": sess,
                "endpoint": endpoint,
                "account": account,
                "owner": owner,
                "from_task": task_id,
                "target": "",
                "allow_team": bool(allow_team and endpoint),
                "grace": True,
                "gpu": gpu,
                "vram_mib": vram,
                "vm_born_at": vm_born_at,
                "offered_at": now,
                "expires_at": now + grace_min * 60.0,
            }
            scope = "TEAM" if (allow_team and endpoint) else "SELF"
            print(
                f"GRACE_HOLD {sess} offer_id={oid} ttl={grace_min:g}m scope={scope} "
                f"(DO NOT STOP YET; run `reap {task_id} --session {sess} --offer-id {oid}` after {grace_min:g}m)"
            )
            return 4

    if vm_expired:
        print(_safe_stop_msg(sess, endpoint, f"vm_age={vm_age_h:.1f}h >= {max_age_h:.1f}h; rotate to fresh VM"))
    else:
        print(_safe_stop_msg(sess, endpoint))
    mark_sync_ended(task_id=task_id, session=sess, endpoint=endpoint, clean_stop=True, reason="stopped", now=now)
    return 3


def cmd_yield(args: argparse.Namespace) -> int:
    """Cooperatively yield a warm GPU during >10m audit/coding/approval pauses without stopping the VM."""
    task_id, owner = resolve_task_and_owner(args.task)
    now = now_ts()
    max_age_h = float(args.max_age_h)
    prio_credit = max(1, int(args.priority))
    with locked_board(write=True) as st:
        rec = st["active"].pop(task_id, {})
        sess = args.session or rec.get("session", "")
        if not sess:
            print(
                f"ERROR: session unknown for {task_id}; pass --session <sess>",
                file=sys.stderr,
            )
            return 2
        account = (
            str(getattr(args, "account", "") or "").strip().lower()
            or str(rec.get("account") or "").strip().lower()
            or resolve_session_account(sess, endpoint=args.endpoint or str(rec.get("endpoint") or ""), task_id=task_id)
        )
        endpoint = resolve_endpoint(sess, args.endpoint or rec.get("endpoint", ""), account=account)
        gpu = args.gpu or rec.get("gpu", "")
        vram = int(args.vram if args.vram is not None else rec.get("vram_mib", 0))
        vm_born_at = float(rec.get("vm_born_at", rec.get("started_at", now)))
        vm_age_h = max(0.0, (now - vm_born_at) / 3600.0)

        vkey = vm_pin_key(endpoint, sess)
        existing_pins = active_vm_return_pins(st, vkey, exclude_task=task_id)
        allow_team = team_handoff_enabled(args.allow_team, self_only=getattr(args, "self_only", False)) or bool(existing_pins)

        # Pin caller as next-up on this warm home VM + grant returning priority credit
        add_vm_return_pin(
            st,
            vkey,
            task_id=task_id,
            owner=owner,
            sess=sess,
            priority=prio_credit,
            reason=args.reason or "",
            now=now,
        )
        st.setdefault("priority_credits", {})[task_id] = {
            "task": task_id,
            "owner": owner,
            "priority": prio_credit,
            "preferred_endpoint": endpoint,
            "from_session": sess,
            "reason": args.reason or "",
            "at": now,
            "expires_at": now + PRIORITY_CREDIT_TTL_SEC,
        }

        # If an earlier pinned lender or pre-staged reserver on this VM is already ready, hand to them first
        ret_target, ret_is_cross = pick_ready_return_target(
            st, existing_pins, owner=owner, endpoint=endpoint, vram=vram
        )
        pre_target, pre_is_cross = pick_ready_prestage_target(
            st, vkey, owner=owner, endpoint=endpoint, vram=vram, exclude_task=task_id
        )
        same_owner_waiters = []
        team_waiters = []
        for wid, w in st["waiters"].items():
            if wid == task_id:
                continue
            req_vram = int(w.get("min_vram_mib", 0))
            if vram > 0 and req_vram > 0 and vram < req_vram:
                continue
            req_ep = str(w.get("require_endpoint") or "")
            if req_ep and req_ep != endpoint:
                continue
            item = (waiter_sort_key(w, wid, endpoint, now), wid)
            if w.get("owner") == owner:
                same_owner_waiters.append(item)
            elif allow_team:
                team_waiters.append(item)

        target = ""
        is_team_offer = False
        is_return_handoff = False
        is_prestage_handoff = False
        if ret_target and (not ret_is_cross or not (max_age_h > 0 and vm_age_h >= max_age_h)):
            target = ret_target
            is_team_offer = ret_is_cross
            is_return_handoff = True
        elif pre_target and (not pre_is_cross or not (max_age_h > 0 and vm_age_h >= max_age_h)):
            target = pre_target
            is_team_offer = pre_is_cross
            is_prestage_handoff = True
        elif same_owner_waiters:
            same_owner_waiters.sort(key=lambda x: x[0])
            _, target = same_owner_waiters[0]
        elif team_waiters and endpoint and not (max_age_h > 0 and vm_age_h >= max_age_h):
            team_waiters.sort(key=lambda x: x[0])
            _, target = team_waiters[0]
            is_team_offer = True

        oid = uuid.uuid4().hex[:12]
        if target:
            offer_ttl_m = max(1.0, float(args.offer_ttl_min))
            target_grace_m = max(0.0, min(float(args.target_grace_min), offer_ttl_m))
            st["offers"][sess] = {
                "offer_id": oid,
                "session": sess,
                "endpoint": endpoint,
                "account": account,
                "owner": owner,
                "from_task": task_id,
                "yield_from": task_id,
                "yield_open": False,
                "return_to": target if is_return_handoff else "",
                "prestage_for": target if is_prestage_handoff else "",
                "reason": args.reason or "",
                "target": target,
                "target_expires_at": now + target_grace_m * 60.0,
                "allow_team": True if (is_return_handoff or is_prestage_handoff) and is_team_offer else bool(allow_team),
                "grace": False,
                "gpu": gpu,
                "vram_mib": vram,
                "vm_born_at": vm_born_at,
                "offered_at": now,
                "expires_at": now + offer_ttl_m * 60.0,
            }
            scope_s = "TEAM; " if is_team_offer else ""
            token_s = "scrub tokens only, keep /content & /content/venvs/* intact; " if is_team_offer else ""
            print(
                f"YIELDED {sess} -> {target} offer_id={oid} ttl={offer_ttl_m:g}m priority_credit=P{prio_credit} "
                f"({scope_s}DO NOT STOP; {token_s}pinned as next-up on {vkey} — run `colab-grab {task_id}` when ready)"
            )
            return 0

        open_ttl_m = max(1.0, float(args.open_ttl_min))
        can_team = bool(allow_team and endpoint and not (max_age_h > 0 and vm_age_h >= max_age_h))
        st["offers"][sess] = {
            "offer_id": oid,
            "session": sess,
            "endpoint": endpoint,
            "account": account,
            "owner": owner,
            "from_task": task_id,
            "yield_from": task_id,
            "yield_open": True,
            "reason": args.reason or "",
            "target": "",
            "allow_team": can_team,
            "grace": True,
            "gpu": gpu,
            "vram_mib": vram,
            "vm_born_at": vm_born_at,
            "offered_at": now,
            "expires_at": now + open_ttl_m * 60.0,
        }
        scope = "TEAM" if can_team else "SELF"
        print(
            f"YIELD_OPEN {sess} offer_id={oid} ttl={open_ttl_m:g}m scope={scope} priority_credit=P{prio_credit} "
            f"(DO NOT STOP; pinned on {vkey} & open for jump-in — run `colab-grab {task_id}` when ready to reclaim)"
        )
        return 4


def cmd_reserve(args: argparse.Namespace) -> int:
    """Reserve a 1-to-1 pre-stage slot on an active GPU VM (same-owner default; cross-owner requires opt-in)."""
    task_id, owner = resolve_task_and_owner(args.task)
    now = now_ts()
    min_vram = int(args.min_vram)
    ttl_min = max(1.0, float(args.ttl_min))
    with locked_board(write=True) as st:
        active_map = st.get("active", {})
        pmap = st.setdefault("prestage_for", {})

        target_rec: dict[str, Any] | None = None
        target_sess = (args.session or "").strip()
        target_ep = (args.endpoint or "").strip()
        target_task = ""

        if target_sess or target_ep:
            for tid, rec in active_map.items():
                if (target_sess and rec.get("session") == target_sess) or (target_ep and rec.get("endpoint") == target_ep):
                    target_rec = rec
                    target_task = tid
                    break
            if target_rec is not None:
                target_sess = str(target_rec.get("session") or target_sess)
                target_ep = str(target_rec.get("endpoint") or target_ep) or resolve_endpoint(target_sess)
                t_owner = str(target_rec.get("owner") or "")
                t_born = float(target_rec.get("vm_born_at") or target_rec.get("started_at") or now)
                t_age_h = max(0.0, (now - t_born) / 3600.0)
                if t_age_h >= DEFAULT_MAX_AGE_H:
                    print(
                        f"WARNING: target VM '{target_sess}' is {t_age_h:.1f}h old (>= {DEFAULT_MAX_AGE_H:g}h rotation cutoff); consider rolling to a fresh VM",
                        file=sys.stderr,
                    )
            else:
                target_ep = resolve_endpoint(target_sess, target_ep)
                t_owner = target_sess.split("-", 1)[0] if "-" in target_sess else owner
            if not target_sess and not target_ep:
                print("ERROR: unable to resolve target session/endpoint", file=sys.stderr)
                return 2
            if t_owner and t_owner != owner:
                if not (args.allow_prestage and team_prestage_allowed(target_rec)):
                    print(
                        f"ERROR: cross-owner prestage denied on '{target_sess or target_ep}' (owner '{t_owner}'); "
                        f"running VMs hold live credentials — target must opt in via `register --allow-prestage` "
                        f"or `COLAB_BOARD_ALLOW_TEAM_PRESTAGE=1` and caller must pass `--allow-prestage`.",
                        file=sys.stderr,
                    )
                    return 2
            vkey = vm_pin_key(target_ep, target_sess)
            cur_pre = pmap.get(vkey)
            if isinstance(cur_pre, dict) and cur_pre.get("task") not in ("", task_id):
                print(
                    f"BUSY_PRESTAGE {target_sess or vkey} already reserved by {cur_pre.get('task')} "
                    f"(ttl {fmt_ttl(float(cur_pre.get('expires_at', now)), now)})",
                    file=sys.stderr,
                )
                return 1
        else:
            candidates: list[tuple[tuple[int, float, str], str, dict[str, Any], str]] = []
            skipped_old = 0
            for tid, rec in active_map.items():
                if tid == task_id or rec.get("phase") == "dev":
                    continue
                t_owner = str(rec.get("owner") or "")
                is_same = t_owner == owner
                if not is_same and not (args.allow_prestage and team_prestage_allowed(rec)):
                    continue
                vram = int(rec.get("vram_mib", 0))
                if vram > 0 and min_vram > 0 and vram < min_vram:
                    continue
                t_ep = str(rec.get("endpoint") or "")
                if is_banned_a100_80g(str(rec.get("gpu") or ""), vram, t_ep):
                    continue
                t_sess = str(rec.get("session") or "")
                if not is_same and not t_ep:
                    continue
                vk = vm_pin_key(t_ep, t_sess)
                if not vk:
                    continue
                cur_pre = pmap.get(vk)
                if isinstance(cur_pre, dict) and cur_pre.get("task") not in ("", task_id):
                    continue
                # Skip VMs already pinned for a different returning lender (Tier 0 would beat Tier 0.5)
                other_pins = active_vm_return_pins(st, vk, exclude_task=task_id)
                if other_pins:
                    continue
                t_born = float(rec.get("vm_born_at") or rec.get("started_at") or now)
                if max(0.0, (now - t_born) / 3600.0) >= DEFAULT_MAX_AGE_H:
                    skipped_old += 1
                    continue
                eta_at = float(rec.get("eta_at") or 0.0)
                sort_eta = eta_at if eta_at > 0 else float("inf")
                candidates.append(((0 if is_same else 1, sort_eta, tid), tid, rec, vk))

            if not candidates:
                old_note = f"; {skipped_old} skipped >={DEFAULT_MAX_AGE_H:g}h rotation cutoff" if skipped_old else ""
                print(
                    f"NO_TARGET {task_id} (no eligible unreserved active VM matching min_vram={min_vram}MiB{old_note})",
                    file=sys.stderr,
                )
                return 1
            candidates.sort(key=lambda x: x[0])
            _, target_task, target_rec, vkey = candidates[0]
            target_sess = str(target_rec.get("session") or "")
            target_ep = str(target_rec.get("endpoint") or "") or resolve_endpoint(target_sess)
            t_owner = str(target_rec.get("owner") or owner)

        # Ensure a waiter holds at most one active prestage reservation
        remove_from_prestage(st, task_id)
        local_sess = target_sess
        if t_owner != owner and target_ep:
            gpu = str((target_rec or {}).get("gpu") or "")
            gpu_suf = re.sub(r"[^a-z0-9]", "", gpu.lower()) or "gpu"
            local_sess = f"{task_id}-pre-{gpu_suf}"
            attach_local_session(local_sess, target_ep, gpu=gpu)

        pmap[vkey] = {
            "task": task_id,
            "owner": owner,
            "target_session": target_sess,
            "local_session": local_sess,
            "target_task": target_task,
            "target_owner": t_owner,
            "endpoint": target_ep,
            "at": now,
            "expires_at": now + ttl_min * 60.0,
        }

        # Register/update waiter entry so Tier 0.5 handoff matches immediately upon finish/yield
        prev_w = st["waiters"].get(task_id, {})
        credit = st.setdefault("priority_credits", {}).get(task_id, {})
        prio = max(int(prev_w.get("priority", 0)), int(credit.get("priority", 0)))
        req_ep = target_ep if args.same_vm else str(prev_w.get("require_endpoint") or "")
        st["waiters"][task_id] = {
            "task": task_id,
            "owner": owner,
            "min_vram_mib": min_vram,
            "priority": prio,
            "preferred_endpoint": target_ep,
            "require_endpoint": req_ep,
            "note": args.note or prev_w.get("note", ""),
            "created_at": float(prev_w.get("created_at", now)),
            "updated_at": now,
            "expires_at": max(float(prev_w.get("expires_at", 0.0)), now + max(ttl_min, 180.0) * 60.0),
        }

        eta_s = (
            fmt_eta_remaining(float(target_rec["eta_at"]), now)
            if isinstance(target_rec, dict) and target_rec.get("eta_at")
            else "?"
        )
    print(
        f"RESERVED {local_sess} endpoint={target_ep or vkey} for={task_id} eta={eta_s} ttl={ttl_min:g}m "
        f"(run `colab-sync prestage -s {local_sess} --task {task_id} <script>`)"
    )
    return 0


def cmd_reap(args: argparse.Namespace) -> int:
    """Atomically verify whether a grace-hold offer was claimed before allowing `colab stop`."""
    task_id, _ = resolve_task_and_owner(args.task)
    sess = args.session
    oid = args.offer_id.strip()

    if args.wait:
        with locked_board(write=False, keep_offer_id=oid) as st:
            off = st["offers"].get(sess)
            if off and off.get("offer_id") == oid:
                rem = float(off.get("expires_at", 0)) - now_ts()
                if rem > 0:
                    tail_jitter = (
                        0.0
                        if (getattr(args, "no_jitter", False) or rem <= 5.0)
                        else random.uniform(0.0, min(45.0, rem * 0.15))
                    )
                    time.sleep(rem + tail_jitter)

    now = now_ts()
    with locked_board(write=True, keep_offer_id=oid) as st:
        claimed_rec = st.get("claimed_ids", {}).get(oid)
        if claimed_rec:
            print(f"ALREADY_CLAIMED {sess} by={claimed_rec.get('by', '?')} (DO NOT STOP)")
            return 0
        for rec in st.get("active", {}).values():
            if oid and rec.get("claimed_offer_id") == oid:
                print(f"ALREADY_CLAIMED {sess} by={rec.get('task', '?')} (DO NOT STOP)")
                return 0

        off = st["offers"].get(sess)
        if off and off.get("offer_id") == oid:
            exp = float(off.get("expires_at", 0))
            if now < exp and not args.force:
                print(f"STILL_HOLDING {sess} remaining={fmt_ttl(exp, now)} (DO NOT STOP YET)")
                return 5
            st["offers"].pop(sess, None)
            vkey = vm_pin_key(str(off.get("endpoint") or ""), sess)
            if vkey:
                st.setdefault("prestage_for", {}).pop(vkey, None)
                if off.get("return_hold"):
                    st.setdefault("vm_return_queue", {}).pop(vkey, None)
            print(_safe_stop_msg(sess, str(off.get("endpoint") or "")))
            mark_sync_ended(
                task_id=str(off.get("from_task") or task_id),
                session=sess,
                endpoint=str(off.get("endpoint") or ""),
                clean_stop=True,
                reason="stopped",
                now=now,
            )
            return 3

        # Defensive check: offer already pruned; verify endpoint isn't actively held by a claimer
        ep = resolve_endpoint(sess)
        if ep:
            for rec in st.get("active", {}).values():
                if rec.get("endpoint") == ep:
                    print(f"ALREADY_CLAIMED {sess} by={rec.get('task', '?')} (DO NOT STOP)")
                    return 0

    print(_safe_stop_msg(sess, ep))
    mark_sync_ended(task_id=task_id, session=sess, endpoint=ep, clean_stop=True, reason="stopped", now=now)
    return 3


def cmd_remove(args: argparse.Namespace) -> int:
    """Remove an abandoned active task entry (owner-enforced on shared boards)."""
    task_id, _ = resolve_task_and_owner(args.task)
    with locked_board(write=True) as st:
        removed = st["active"].pop(task_id, None) is not None
        dropped_pin = remove_from_return_queue(st, task_id)
        dropped_pre = remove_from_prestage(st, task_id)
        st.setdefault("priority_credits", {}).pop(task_id, None)
    print(f"{'REMOVED' if (removed or dropped_pin or dropped_pre) else 'NOT_FOUND'} {task_id}")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    """Reconcile board.json active entries and offers against live `colab sessions`."""
    live = live_sessions_detailed()
    if live is None:
        print("ERROR: unable to query live `colab sessions`", file=sys.stderr)
        return 2
    live_names, live_eps, _, _, probed_accts = live
    now = now_ts()
    me = resolve_current_owner(strict=False)
    has_accts = bool(load_accounts())
    with locked_board(write=True) as st:
        removed_active = reconcile_live_active(
            st, live_names, live_eps, now, me, probed_accounts=probed_accts if has_accts else None
        )
        removed_offers = []
        for s, off in list(st["offers"].items()):
            off_acct = str(off.get("account") or "").strip().lower()
            if off_acct and has_accts and off_acct not in probed_accts:
                continue
            ep = str(off.get("endpoint") or "")
            if s not in live_names and (not ep or ep not in live_eps):
                st["offers"].pop(s, None)
                removed_offers.append(s)
        ret_q = st.setdefault("vm_return_queue", {})
        for vk in list(ret_q.keys()):
            if vk.startswith("sess:"):
                if vk[5:] not in live_names:
                    ret_q.pop(vk, None)
            elif vk not in live_eps:
                ret_q.pop(vk, None)
        pmap = st.setdefault("prestage_for", {})
        for vk in list(pmap.keys()):
            if vk.startswith("sess:"):
                if vk[5:] not in live_names:
                    pmap.pop(vk, None)
            elif vk not in live_eps:
                pmap.pop(vk, None)
    print(
        f"SYNCED removed_active={len(removed_active)} removed_offers={len(removed_offers)}"
        + (f" ({', '.join(removed_active)})" if removed_active else "")
    )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    now = now_ts()
    bp = board_path()
    owner_f = normalize_owner(args.owner) if args.owner else ""
    if args.me and not owner_f:
        owner_f = resolve_current_owner(strict=False)
    with locked_board(write=False) as st:
        active = [v for v in st["active"].values() if not owner_f or v.get("owner") == owner_f]
        offers = [v for v in st["offers"].values() if not owner_f or v.get("owner") == owner_f]
        waiters = [v for v in st["waiters"].values() if not owner_f or v.get("owner") == owner_f]
        vm_ret = st.get("vm_return_queue", {}) if isinstance(st.get("vm_return_queue"), dict) else {}
        pre_map = st.get("prestage_for", {}) if isinstance(st.get("prestage_for"), dict) else {}
        cd_until = float(st.get("cooldown_until") or 0.0)
        cd_reason = str(st.get("cooldown_reason") or "")
        acct_cds = st.get("account_cooldowns", {}) if isinstance(st.get("account_cooldowns"), dict) else {}

    if is_shared_board(bp):
        print(f"Board: {bp} (shared)")
    if cd_until > now:
        print(f"⚠ TEAM 412 COOLDOWN: {fmt_ttl(cd_until, now)} remaining ({cd_reason or '412'})")
    for ac_nm, ac_info in sorted(acct_cds.items()):
        if isinstance(ac_info, dict) and float(ac_info.get("until") or 0.0) > now:
            print(
                f"⚠ ACCOUNT [{ac_nm}] 412 COOLDOWN: {fmt_ttl(float(ac_info['until']), now)} remaining "
                f"({ac_info.get('reason') or '412'})"
            )

    live_names: set[str] | None = None
    live_eps: set[str] | None = None
    probed_accts: set[str] | None = None
    accs = load_accounts(enabled_only=True)
    if not args.no_live:
        print("=== LIVE COLAB ===")
        acct_targets = list(accs.keys()) if accs else [""]
        if accs:
            probed_accts = set()
        for acct in acct_targets:
            if acct and accs:
                sp = accs[acct]
                em = f" ({sp['email']})" if sp.get("email") else ""
                print(f"[{acct}{em} | auth={sp['auth']} prio={sp['priority']} cap={sp['max_active']}]")
            sess_ok = False
            for subcmd in ("usage", "sessions"):
                try:
                    cmd, env = colab_exec_spec(subcmd, account=acct)
                    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)
                    if r.stdout.strip():
                        print(r.stdout.strip())
                    if subcmd == "sessions" and r.returncode == 0:
                        sess_ok = True
                        if live_names is None:
                            live_names, live_eps = set(), set()
                        for line in r.stdout.splitlines():
                            m = re.match(r"^\[([^\]]+)\]\s+(\S+)", line.strip())
                            if m:
                                if m.group(1) != "?":
                                    live_names.add(m.group(1))
                                live_eps.add(m.group(2))
                except Exception as exc:
                    print(f"({subcmd} unavailable: {exc})")
            if sess_ok and probed_accts is not None and acct:
                probed_accts.add(acct)

    gcp_targets = load_gcp_targets(enabled_only=False)
    if gcp_targets:
        print("\n=== GCP COMPAT (OPT-IN ONLY; LAST RESORT) ===")
        for alias, gt in sorted(gcp_targets.items()):
            state = "enabled" if gt.get("enabled", True) else "disabled"
            tier = "spot" if gt.get("spot", True) else "ondemand"
            proj_s = f" proj={gt['project']}" if gt.get("project") else ""
            print(
                f"  [{alias}] {gt['endpoint']}{proj_s} | {gt['gpu']} {gt['vram_mib']}MiB ({tier} ~${gt['hourly_usd']:.2f}/hr) | {state}"
            )

    print("\n=== ACTIVE TASKS ===")
    if not active:
        print("  (none)")
    for a in sorted(active, key=lambda x: x.get("task", "")):
        prog_s = ""
        if "progress_pct" in a or a.get("eta_at"):
            pct = float(a.get("progress_pct", 0.0))
            eta_s = fmt_eta_remaining(float(a["eta_at"]), now) if a.get("eta_at") else "?"
            ph = "SYNC " if a.get("phase") == "sync" else ("DEV " if a.get("phase") == "dev" else "")
            st_s = f" {a['stage']}" if a.get("stage") else ""
            prog_s = f" | [{ascii_bar(pct, 6)}] {pct:3.0f}% {ph}{eta_s}{st_s}"
        elif a.get("phase") == "dev":
            st_s = f" {a['stage']}" if a.get("stage") else ""
            prog_s = f" | [DEV{st_s}]"
        ep = str(a.get("endpoint") or "")
        is_gcp = is_gcp_endpoint(ep)
        stale_s = ""
        a_acct = str(a.get("account") or "").strip().lower()
        if live_names is not None and live_eps is not None and not is_gcp:
            if probed_accts is None or not a_acct or a_acct in probed_accts:
                if ep and ep not in live_eps and a.get("session") not in live_names:
                    stale_s = " [STALE — run `colab-board sync`]"
        vkey = vm_pin_key(ep, str(a.get("session") or ""))
        ret_pins = [str(p.get("task") or "") for p in vm_ret.get(vkey, []) if isinstance(p, dict) and p.get("task") != a.get("task")]
        ret_s = f" [next→{ret_pins[0]}]" if ret_pins else ""
        pre_rec = pre_map.get(vkey)
        pre_s = f" [prestage→{pre_rec['task']}]" if isinstance(pre_rec, dict) and pre_rec.get("task") else ""
        vm_born = float(a.get("vm_born_at") or a.get("started_at") or now)
        vm_age_h = max(0.0, (now - vm_born) / 3600.0)
        up_s = fmt_age(vm_born, now).removesuffix(" ago")
        eta_rem_m = max(0.0, (float(a["eta_at"]) - now) / 60.0) if a.get("eta_at") else None
        rot = assess_vm_rotation(vm_age_h, eta_rem_m, endpoint=ep)
        rstate = rot["state"]
        if rstate == "gcp_no_cliff":
            gt = resolve_gcp_target(str(a.get("session") or ""), endpoint=ep)
            rate_s = f"~${gt['hourly_usd']:.2f}/hr" if gt else "USD/hr"
            roll_s = f" [GCP {rate_s} · no-12h]"
        elif rstate == "roll_now":
            roll_s = f" [ROLL_NOW {vm_age_h:.1f}h>=12h!]"
        elif rstate == "roll_due":
            roll_s = f" [ROLL_DUE {vm_age_h:.1f}h>={DEFAULT_MAX_AGE_H:g}h!]"
        elif rstate == "remind":
            roll_s = f" [AGE_10h {vm_age_h:.1f}h · remind only, roll @{DEFAULT_MAX_AGE_H:g}h]"
        elif rstate == "finish_in_place":
            roll_s = f" [FINISH_IN_PLACE {vm_age_h:.1f}h · ~{int(round(eta_rem_m or 0))}m left, no roll]"
        else:
            roll_s = ""
        h_val = str(a.get("health") or "").lower()
        h_note = str(a.get("health_note") or "").strip()
        health_s = ""
        if h_val in ("warn", "abort"):
            health_s = f" [HEALTH:{h_val.upper()}{(': ' + h_note) if h_note else ''}]"
        acct_s = f" | acct={a_acct}" if a_acct else ""
        print(
            f"  {a['task']:20s} | sess={a['session']:22s}{acct_s} | {a.get('gpu') or '?':6s} "
            f"{a.get('vram_mib', 0):5d}MiB | up={up_s:7s}{prog_s} | {fmt_age(a.get('updated_at', now), now):9s} | {a.get('note', '')}{health_s}{roll_s}{ret_s}{pre_s}{stale_s}"
        )

    print("\n=== HANDOFF OFFERS (WARM GPUS READY TO CLAIM) ===")
    if not offers:
        print("  (none)")
    for o in sorted(offers, key=lambda x: x.get("offered_at", now)):
        if o.get("return_hold"):
            kind = f"[RETURN-HOLD→{o.get('return_to') or '?'}]"
        elif o.get("return_to"):
            kind = "[RETURN]"
        elif o.get("prestage_for"):
            kind = "[PRESTAGED]"
        elif o.get("yield_from") or o.get("yield_open"):
            kind = "[YIELD-OPEN]" if o.get("yield_open") else "[YIELD]"
        else:
            kind = "[HOLD]" if o.get("grace") else "[OFFER]"
        scope = "[TEAM]" if o.get("allow_team") else "[SELF]"
        tgt = o.get("target") or ("(free for team)" if o.get("allow_team") else "(free same-owner)")
        oid = f" id={o['offer_id']}" if o.get("offer_id") else ""
        o_acct = f" acct={o['account']}" if o.get("account") else ""
        print(
            f"  {o['session']:22s} -> {tgt:18s} {kind}{scope}{oid}{o_acct} "
            f"| {o.get('gpu') or '?':6s} {o.get('vram_mib', 0):5d}MiB "
            f"| from={o.get('from_task', '?')} | ttl={fmt_ttl(o.get('expires_at', now), now)}"
        )

    print("\n=== WAITING QUEUE (PRIORITY / FIFO) ===")
    if not waiters:
        print("  (none)")
    for w in sorted(waiters, key=lambda x: (-int(x.get("priority", 0)), float(x.get("created_at", now)))):
        prio_tag = f"[P{int(w.get('priority', 0))}] " if int(w.get("priority", 0)) > 0 else ""
        pin_tag = "[SAME-VM] " if w.get("require_endpoint") else ""
        w_acct = f" | acct={w['account']}" if w.get("account") else ""
        print(
            f"  {prio_tag}{pin_tag}{w['task']:20s}{w_acct} | min_vram={w.get('min_vram_mib', 0):5d}MiB "
            f"| ttl={fmt_ttl(w.get('expires_at', now), now):7s} | {w.get('note', '')}"
        )
    return 0


def _find_real_colab_bin() -> str:
    env_bin = os.environ.get("COLAB_REAL_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    rec_p = accounts_path().parent / "colab_real_bin.txt"
    if rec_p.is_file():
        try:
            cand = rec_p.read_text(encoding="utf-8").strip()
            if cand:
                cp = Path(cand).expanduser()
                if cp.is_file() and os.access(cp, os.X_OK):
                    return str(cp)
        except OSError:
            pass
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        cand = Path(entry) / "colab"
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                head = cand.read_text(encoding="utf-8", errors="ignore")[:512]
                if "colab_shim.py" in head:
                    continue
                return str(Path(os.path.realpath(cand)))
        except OSError:
            continue
    uv_default = Path.home() / ".local/share/uv/tools/google-colab-cli/bin/colab"
    if uv_default.is_file() and os.access(uv_default, os.X_OK):
        return str(uv_default)
    return ""


def _resolve_colab_python() -> str:
    # Prefer current python if it already has google-colab-cli installed
    try:
        r = subprocess.run(
            [sys.executable, "-c", "import colab_cli.auth, google_auth_oauthlib"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            return sys.executable
    except Exception:
        pass
    real_colab = _find_real_colab_bin()
    if real_colab:
        try:
            first_line = Path(real_colab).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            if first_line.startswith("#!"):
                interp = shlex.split(first_line[2:].strip())[0]
                if interp and Path(interp).is_file():
                    return interp
        except Exception:
            pass
    return ""


def _mint_authorized_user_adc(adc_path: Path) -> str:
    """Run google-colab-cli's built-in OAuth flow (no gcloud needed) and write authorized_user JSON (0600)."""
    py = _resolve_colab_python()
    if not py:
        raise SystemExit(
            "ERROR: could not find Python environment with `google-colab-cli` installed; "
            "pass --adc-file <existing_adc.json> or ensure `colab` is installed"
        )
    helper = """
import contextlib, json, os, sys, tempfile, urllib.parse, urllib.request
from importlib import resources
from pathlib import Path
from google_auth_oauthlib.flow import InstalledAppFlow
from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI

cfg_path = os.environ.get("COLAB_CLI_OAUTH_CONFIG") or os.path.expanduser("~/.colab-cli-oauth-config.json")
if os.path.exists(cfg_path):
    with open(cfg_path, encoding="utf-8") as fh:
        client_config = json.load(fh)
else:
    client_config = json.loads(resources.files("colab_cli").joinpath("oauth_config.json").read_text(encoding="utf-8"))

flow = InstalledAppFlow.from_client_config(
    client_config,
    PUBLIC_SCOPES,
    **({"code_verifier": os.environ["COLAB_OAUTH_VERIFIER"].strip()} if os.environ.get("COLAB_OAUTH_VERIFIER", "").strip() else {}),
)
flow.redirect_uri = REMOTE_REDIRECT_URI
code = os.environ.get("COLAB_OAUTH_CODE", "").strip()
if not code:
    auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
    print("\\nTo authorize this Colab account, open this URL in any browser:\\n", flush=True)
    print(f"  {auth_url}\\n", flush=True)
    print("Sign in with the Google account you want to add, approve access, and paste the authorization code below.", flush=True)
    code = input("Authorization code: ").strip()
if not code:
    raise SystemExit("ERROR: empty authorization code")

flow.fetch_token(code=code)
creds = flow.credentials
if not getattr(creds, "refresh_token", None):
    raise SystemExit("ERROR: OAuth response omitted refresh_token; revoke app access or retry with prompt=consent")

email = ""
tok = getattr(creds, "token", "") or ""
if tok:
    try:
        qs = urllib.parse.urlencode({"access_token": tok})
        with urllib.request.urlopen(f"https://oauth2.googleapis.com/tokeninfo?{qs}", timeout=10) as resp:
            info = json.loads(resp.read().decode("utf-8"))
            email = str(info.get("email") or "").strip()
    except Exception:
        email = ""

out_p = Path(os.environ["COLAB_TARGET_ADC_FILE"]).expanduser()
out_p.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "type": "authorized_user",
    "client_id": creds.client_id,
    "client_secret": creds.client_secret,
    "refresh_token": creds.refresh_token,
    "token_uri": creds.token_uri or "https://oauth2.googleapis.com/token",
    "scopes": list(creds.scopes or PUBLIC_SCOPES),
}
fd, tmp = tempfile.mkstemp(prefix=".adc_", dir=str(out_p.parent))
try:
    os.chmod(tmp, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as tf:
        json.dump(payload, tf, indent=2)
        tf.write("\\n")
        tf.flush()
        os.fsync(tf.fileno())
    os.replace(tmp, out_p)
except Exception:
    with contextlib.suppress(OSError):
        os.unlink(tmp)
    raise
print(f"ADC_SAVED {out_p}")
if email:
    print(f"OAUTH_EMAIL {email}")
""".strip()

    adc_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["COLAB_TARGET_ADC_FILE"] = str(adc_path)
    email_out = ""
    # Capture only a sentinel marker via a sidecar temp file so interactive terminal prompt/input works normally
    meta_fd, meta_tmp = tempfile.mkstemp(prefix=".oauth_meta_", dir=str(adc_path.parent))
    os.close(meta_fd)
    try:
        os.chmod(meta_tmp, 0o600)
        wrapper_helper = helper + (
            f"\nPath({meta_tmp!r}).write_text(json.dumps({{'email': email}}), encoding='utf-8')\n"
        )
        r = subprocess.run([py, "-c", wrapper_helper], env=env)
        if r.returncode != 0 or not adc_path.exists():
            raise SystemExit(r.returncode or 1)
        try:
            meta = json.loads(Path(meta_tmp).read_text(encoding="utf-8"))
            email_out = str(meta.get("email") or "").strip()
        except Exception:
            email_out = ""
    finally:
        with contextlib.suppress(OSError):
            Path(meta_tmp).unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(adc_path, 0o600)
    return email_out


def _ensure_default_account_in_doc(doc: dict[str, Any]) -> None:
    accs = doc.setdefault("accounts", {})
    if accs:
        return
    env_auth = os.environ.get("COLAB_CLI_AUTH", "").strip().lower()
    env_adc = os.environ.get("COLAB_ADC_FILE", "").strip()
    def_sf = str(_default_sessions_file())
    if env_auth == "adc" and env_adc:
        accs["default"] = {
            "name": "default",
            "auth": "adc",
            "adc_file": str(Path(env_adc).expanduser()),
            "sessions_file": def_sf,
            "email": "",
            "max_active": 2,
            "priority": 0,
            "enabled": True,
        }
    else:
        accs["default"] = {
            "name": "default",
            "auth": "oauth2",
            "adc_file": "",
            "sessions_file": def_sf,
            "email": "",
            "max_active": 2,
            "priority": 0,
            "enabled": True,
        }
    if not doc.get("default_account"):
        doc["default_account"] = "default"


def _probe_account_status(acct: str) -> tuple[bool, float | None, float, int | None, int, str]:
    cmd_u, env = colab_exec_spec("--logtostderr", "usage", account=acct)
    bal: float | None = None
    rate = 0.0
    act: int | None = None
    sess_cnt = 0
    err = ""
    try:
        ru = subprocess.run(cmd_u, env=env, capture_output=True, text=True, timeout=15)
        if ru.returncode == 0:
            for line in ru.stdout.splitlines():
                if m := re.search(r"Current balance:\s*([0-9.]+)", line):
                    bal = float(m.group(1))
                elif m := re.search(r"Usage rate:\s*([0-9.]+)/hr", line):
                    rate = float(m.group(1))
                elif m := re.search(r"Active assignments:\s*(\d+)", line):
                    act = int(m.group(1))
        else:
            err = (ru.stderr or ru.stdout).strip().splitlines()[-1] if (ru.stderr or ru.stdout).strip() else f"usage rc={ru.returncode}"
            return False, bal, rate, act, sess_cnt, err
    except Exception as exc:
        return False, bal, rate, act, sess_cnt, str(exc)

    cmd_s, _ = colab_exec_spec("sessions", account=acct)
    try:
        rs = subprocess.run(cmd_s, env=env, capture_output=True, text=True, timeout=15)
        if rs.returncode == 0:
            for line in rs.stdout.splitlines():
                sline = line.strip()
                if sline.startswith("[colab]"):
                    continue
                if re.match(r"^\[([^\]]+)\]\s+(\S+)\s*\|\s*Hardware:", sline) or (
                    len(sline.split()) == 2 and re.match(r"^\[([^\]]+)\]\s+\S+$", sline)
                ):
                    sess_cnt += 1
        else:
            err = (rs.stderr or rs.stdout).strip().splitlines()[-1] if (rs.stderr or rs.stdout).strip() else f"sessions rc={rs.returncode}"
            return False, bal, rate, act, sess_cnt, err
    except Exception as exc:
        return False, bal, rate, act, sess_cnt, str(exc)
    return True, bal, rate, act, sess_cnt, ""


def _install_colab_shim(*, bin_dir: Path | None = None, quiet: bool = False) -> int:
    target_dir = bin_dir or Path(os.environ.get("COLAB_TEAM_BIN_DIR") or (Path.home() / ".local/bin")).expanduser()
    shim_py = Path(__file__).resolve().parent / "colab_shim.py"
    if not shim_py.is_file():
        print(f"ERROR: missing shim script: {shim_py}", file=sys.stderr)
        return 2
    real_colab = _find_real_colab_bin()
    if not real_colab:
        print("ERROR: real `colab` binary not found; cannot install shim", file=sys.stderr)
        return 2

    cfg_dir = accounts_path().parent
    cfg_dir.mkdir(parents=True, exist_ok=True)
    real_rec = cfg_dir / "colab_real_bin.txt"
    backup_rec = cfg_dir / "colab_real_backup.json"
    target_bin = target_dir / "colab"

    orig_bak = cfg_dir / "colab_orig_bin.bak"
    if target_bin.exists() or target_bin.is_symlink():
        already_shim = False
        try:
            if target_bin.is_file() and not target_bin.is_symlink():
                already_shim = "colab_shim.py" in target_bin.read_text(encoding="utf-8", errors="ignore")[:512]
        except OSError:
            already_shim = False
        if not already_shim:
            was_link = target_bin.is_symlink()
            orig_copy = ""
            if not was_link and target_bin.is_file():
                with contextlib.suppress(OSError):
                    shutil.copy2(target_bin, orig_bak)
                    os.chmod(orig_bak, 0o755)
                    orig_copy = str(orig_bak)
            backup_payload = {
                "was_symlink": was_link,
                "link_target": os.readlink(target_bin) if was_link else "",
                "real_path": str(Path(os.path.realpath(target_bin))),
                "orig_file_backup": orig_copy,
            }
            _atomic_write_json(backup_rec, backup_payload, file_mode=0o600, prefix=".shim_bak_")
            real_to_save = backup_payload["real_path"] if was_link else real_colab
            real_rec.write_text(real_to_save + "\n", encoding="utf-8")
            with contextlib.suppress(OSError):
                os.chmod(real_rec, 0o600)
            if was_link:
                target_bin.unlink()
    else:
        real_rec.write_text(real_colab + "\n", encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(real_rec, 0o600)

    target_dir.mkdir(parents=True, exist_ok=True)
    wrapper = (
        "#!/usr/bin/env bash\n"
        "ENV_FILE=\"${COLAB_TEAM_ENV_FILE:-/srv/colab-team/env.sh}\"\n"
        "if [[ -r \"$ENV_FILE\" ]]; then source \"$ENV_FILE\"; fi\n"
        f"exec \"{sys.executable}\" \"{shim_py}\" \"$@\"\n"
    )
    fd, tmp = tempfile.mkstemp(prefix=".colab_shim_", dir=str(target_dir))
    try:
        os.chmod(tmp, 0o755)
        with os.fdopen(fd, "w", encoding="utf-8") as tf:
            tf.write(wrapper)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp, target_bin)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    if not quiet:
        print(f"SHIM_INSTALLED {target_bin} -> {shim_py} (real_colab={real_rec.read_text(encoding='utf-8').strip()})")
    return 0


def _uninstall_colab_shim(*, bin_dir: Path | None = None) -> int:
    target_dir = bin_dir or Path(os.environ.get("COLAB_TEAM_BIN_DIR") or (Path.home() / ".local/bin")).expanduser()
    target_bin = target_dir / "colab"
    cfg_dir = accounts_path().parent
    backup_rec = cfg_dir / "colab_real_backup.json"
    if not target_bin.exists() and not target_bin.is_symlink():
        print(f"SHIM_NOT_PRESENT {target_bin}")
        return 0
    if target_bin.is_file() and not target_bin.is_symlink():
        txt = target_bin.read_text(encoding="utf-8", errors="ignore")[:512]
        if "colab_shim.py" not in txt:
            print(f"ERROR: {target_bin} is not a Colab-Team shim; refusing to overwrite", file=sys.stderr)
            return 2
    if backup_rec.is_file():
        bak = json.loads(backup_rec.read_text(encoding="utf-8"))
        if bak.get("was_symlink") and bak.get("link_target"):
            target_bin.unlink(missing_ok=True)
            os.symlink(bak["link_target"], target_bin)
            print(f"SHIM_RESTORED_SYMLINK {target_bin} -> {bak['link_target']}")
            return 0
        bak_file = Path(str(bak.get("orig_file_backup") or ""))
        if bak.get("orig_file_backup") and bak_file.is_file():
            target_bin.unlink(missing_ok=True)
            shutil.copy2(bak_file, target_bin)
            os.chmod(target_bin, 0o755)
            print(f"SHIM_RESTORED_FILE {target_bin}")
            return 0
    print(
        f"SHIM_REMOVAL_NOTE {target_bin} removed; reinstall `uv tool install --force google-colab-cli` if needed",
        file=sys.stderr,
    )
    target_bin.unlink(missing_ok=True)
    return 0


def cmd_account(args: argparse.Namespace) -> int:
    action = str(args.account_cmd or "list")
    if action == "install-shim":
        bd = Path(args.bin_dir).expanduser() if args.bin_dir else None
        return _install_colab_shim(bin_dir=bd)
    if action == "uninstall-shim":
        bd = Path(args.bin_dir).expanduser() if args.bin_dir else None
        return _uninstall_colab_shim(bin_dir=bd)

    if action == "add":
        name = str(args.name).strip().lower()
        if not ACCOUNT_NAME_RE.match(name) or name in RESERVED_ACCOUNT_NAMES:
            raise SystemExit(
                f"ERROR: invalid account name {args.name!r}; use lowercase [a-z0-9_-], 1..24 chars (not 'all'/'auto')"
            )
        doc = _load_accounts_doc()
        auth = str(args.auth or "adc").strip().lower()
        if auth not in ("adc", "oauth2"):
            raise SystemExit(f"ERROR: invalid --auth {auth!r}; choose 'adc' or 'oauth2'")
        if name != "default" and auth != "oauth2":
            _ensure_default_account_in_doc(doc)
        if auth == "oauth2":
            existing_oauth = [k for k, v in doc.get("accounts", {}).items() if k != name and v.get("auth") == "oauth2"]
            if existing_oauth and sys.platform == "darwin":
                print(
                    f"WARNING: macOS Keychain holds only one oauth2 token (currently used by {existing_oauth}); "
                    f"use `--auth adc` for secondary accounts to avoid overwriting tokens.",
                    file=sys.stderr,
                )

        acct_root = accounts_dir() / name
        sf = (
            Path(args.sessions_file).expanduser()
            if args.sessions_file
            else (_default_sessions_file() if name == "default" else acct_root / "sessions.json")
        )
        sf.parent.mkdir(parents=True, exist_ok=True)

        email = str(args.email or "").strip()
        adc_str = ""
        if auth == "adc":
            adc_path = (
                Path(args.adc_file).expanduser()
                if args.adc_file
                else (acct_root / "adc.json")
            )
            if not adc_path.exists():
                email_detected = _mint_authorized_user_adc(adc_path)
                if not email and email_detected:
                    email = email_detected
            else:
                with contextlib.suppress(OSError):
                    os.chmod(adc_path, 0o600)
            adc_str = str(adc_path)

        existing_prios = [int(v.get("priority", 0)) for v in doc.get("accounts", {}).values()]
        default_prio = (max(existing_prios) + 1) if existing_prios else 0
        prio = int(args.priority) if args.priority is not None else default_prio
        max_active = max(0, int(args.max_active))
        doc.setdefault("accounts", {})[name] = {
            "name": name,
            "auth": auth,
            "adc_file": adc_str,
            "sessions_file": str(sf),
            "email": email,
            "max_active": max_active,
            "priority": prio,
            "enabled": True,
        }
        if args.make_default or not doc.get("default_account"):
            doc["default_account"] = name
        _save_accounts_doc(doc)

        if not args.skip_verify:
            ok, bal, rate, act, sess_cnt, err = _probe_account_status(name)
            if not ok:
                print(f"WARNING: saved account '{name}' to {accounts_path()}, but probe failed: {err}", file=sys.stderr)
            else:
                bal_s = f"{bal:.2f}" if bal is not None else "?"
                print(
                    f"ACCOUNT_ADDED {name} auth={auth} email={email or '?'} "
                    f"balance={bal_s}CU rate={rate:.2f}/hr active={act if act is not None else '?'}/{max_active} "
                    f"sessions={sess_cnt} priority={prio}"
                )
        else:
            print(f"ACCOUNT_ADDED {name} auth={auth} email={email or '?'} priority={prio} max_active={max_active}")

        if not args.no_shim:
            bd = Path(args.bin_dir).expanduser() if getattr(args, "bin_dir", "") else None
            rc_shim = _install_colab_shim(bin_dir=bd, quiet=False)
            if rc_shim != 0:
                print(
                    "NOTE: account saved, but failed to install ~/.local/bin/colab shim; "
                    "Colab-Team commands still route automatically via `colab-grab`/`colab-sync`/`colab-top`.",
                    file=sys.stderr,
                )
        return 0

    if action in ("list", "ls"):
        doc = _load_accounts_doc()
        accs = doc.get("accounts", {})
        def_acct = doc.get("default_account", "")
        if not accs:
            print(f"No accounts registered in {accounts_path()} (single-account default mode).")
            return 0
        print(f"Accounts ({accounts_path()}):")
        for nm, sp in accs.items():
            star = "*" if nm == def_acct else " "
            en = "enabled" if sp.get("enabled", True) else "DISABLED"
            em = sp.get("email") or "?"
            live_s = ""
            if not args.no_live and sp.get("enabled", True):
                ok, bal, _rate, act, _sc, err = _probe_account_status(nm)
                if ok:
                    bal_s = f"{bal:,.2f}CU" if bal is not None else "?CU"
                    live_s = f" | live={act if act is not None else '?'}/{sp['max_active']} bal={bal_s}"
                else:
                    live_s = f" | ERR={err[:40]}"
            print(
                f"  {star} {nm:12s} | auth={sp['auth']:6s} | prio={sp['priority']:2d} | cap={sp['max_active']} "
                f"| {en:8s} | email={em}{live_s} | sessions={sp['sessions_file']}"
            )
        return 0

    if action == "set":
        name = str(args.name).strip().lower()
        doc = _load_accounts_doc()
        sp = doc.get("accounts", {}).get(name)
        if not sp:
            print(f"ERROR: account '{name}' not found in {accounts_path()}", file=sys.stderr)
            return 2
        if args.priority is not None:
            sp["priority"] = int(args.priority)
        if args.max_active is not None:
            sp["max_active"] = max(0, int(args.max_active))
        if args.enable and args.disable:
            raise SystemExit("ERROR: cannot combine --enable and --disable")
        if args.enable:
            sp["enabled"] = True
        if args.disable:
            sp["enabled"] = False
        if args.email is not None:
            sp["email"] = args.email.strip()
        if args.make_default:
            doc["default_account"] = name
        _save_accounts_doc(doc)
        print(
            f"ACCOUNT_UPDATED {name} priority={sp['priority']} max_active={sp['max_active']} "
            f"enabled={sp['enabled']} default={doc.get('default_account') == name}"
        )
        return 0

    if action == "remove":
        name = str(args.name).strip().lower()
        doc = _load_accounts_doc()
        accs = doc.get("accounts", {})
        if name not in accs:
            print(f"NOT_FOUND {name}")
            return 1
        with locked_board(write=False) as st:
            in_use = [tid for tid, rec in st.get("active", {}).items() if rec.get("account") == name]
        if in_use and not args.force:
            print(
                f"ERROR: account '{name}' still owns active board task(s) {in_use}; stop/finish them or pass --force",
                file=sys.stderr,
            )
            return 2
        accs.pop(name, None)
        if doc.get("default_account") == name:
            doc["default_account"] = next(iter(accs), "")
        _save_accounts_doc(doc)
        print(f"ACCOUNT_REMOVED {name}")
        return 0

    if action == "test":
        accs = load_accounts(enabled_only=True)
        targets = [str(args.name).strip().lower()] if getattr(args, "name", "") else (list(accs.keys()) if accs else [""])
        rc_all = 0
        for acct in targets:
            if acct and accs and acct not in accs:
                print(f"ERROR: account '{acct}' not found", file=sys.stderr)
                rc_all = 2
                continue
            ok, bal, rate, act, sess_cnt, err = _probe_account_status(acct)
            lbl = acct or "<single>"
            if ok:
                bal_s = f"{bal:.2f}" if bal is not None else "?"
                print(f"OK {lbl} balance={bal_s}CU rate={rate:.2f}/hr active={act} sessions={sess_cnt}")
            else:
                print(f"FAIL {lbl} {err}", file=sys.stderr)
                rc_all = 1
        return rc_all

    raise SystemExit(f"ERROR: unknown account subcommand: {action}")


def cmd_gcp(args: argparse.Namespace) -> int:
    """Manage opt-in GCE direct-billing compatibility targets (never auto-used by default)."""
    action = str(getattr(args, "gcp_cmd", "") or "status")
    if action == "status":
        targets = load_gcp_targets(enabled_only=False)
        print(
            f"GCP_COMPAT mode=opt-in_only auto_overflow=disabled targets={len(targets)} file={gcp_path()} "
            f"(NEVER creates or bills GCP unless explicitly requested via --provider gcp --confirm-gcp or gce://...)"
        )
        return 0
    if action == "bind":
        alias = str(args.alias).strip()
        if not alias or alias.startswith("-"):
            raise SystemExit(f"ERROR: invalid alias {args.alias!r}")
        gpu_key = re.sub(r"[^A-Z0-9]", "", str(args.gpu or "G4").upper())
        if gpu_key == "A10080" or is_banned_a100_80g(args.gpu, int(args.vram or 0), "", args.machine_type or ""):
            raise SystemExit("ERROR: A100 80GB is BANNED; use G4 (96GB) or standalone <=40GB A100")
        zone = str(args.zone).strip()
        inst = str(args.instance or alias).strip()
        proj = str(args.project or "").strip()
        if not zone or not inst:
            raise SystemExit("ERROR: --zone and --instance are required")
        spec: dict[str, Any] = {
            "alias": alias,
            "project": proj,
            "zone": zone,
            "instance": inst,
            "ssh_user": str(args.ssh_user or "").strip(),
            "iap": bool(args.iap),
            "gpu": gpu_key,
            "machine_type": str(args.machine_type or "").strip(),
            "vram_mib": int(args.vram) if args.vram is not None else 0,
            "spot": not bool(args.on_demand),
            "hourly_usd": args.hourly_usd,
            "remote_dir": str(args.remote_dir or f"/content/{alias}").strip(),
            "enabled": not bool(args.disable),
            "created_at": now_ts(),
        }
        try:
            saved = upsert_gcp_target(alias, spec)
        except ValueError as exc:
            raise SystemExit(f"ERROR: {exc}")
        tier = "spot" if saved["spot"] else "ondemand"
        print(
            f"GCP_BOUND {saved['alias']} -> {saved['endpoint']} gpu={saved['gpu']} "
            f"vram={saved['vram_mib']}MiB ({tier} ~${saved['hourly_usd']:.2f}/hr; opt-in only)"
        )
        return 0
    if action in ("list", "ls"):
        targets = load_gcp_targets(enabled_only=False)
        print(f"GCP targets ({gcp_path()}; opt-in only, never used automatically):")
        if not targets:
            print("  (none)")
            return 0
        for alias, gt in sorted(targets.items()):
            live_s = ""
            if getattr(args, "live", False) and gt.get("zone") and gt.get("instance"):
                d_cmd = ["gcloud", "compute", "instances", "describe", gt["instance"], "--zone", gt["zone"], "--format=value(status,machineType.basename())", "--quiet"]
                if gt.get("project"):
                    d_cmd.extend(["--project", gt["project"]])
                try:
                    r = subprocess.run(d_cmd, capture_output=True, text=True, timeout=15)
                    live_s = f" live={r.stdout.strip() or 'unknown'}" if r.returncode == 0 else f" live=err({r.returncode})"
                except Exception as exc:
                    live_s = f" live=err({exc})"
            tier = "spot" if gt.get("spot", True) else "ondemand"
            st_lbl = "enabled" if gt.get("enabled", True) else "disabled"
            print(f"  [{alias}] {gt['endpoint']} | {gt['gpu']} {gt['vram_mib']}MiB ({tier} ~${gt['hourly_usd']:.2f}/hr) | {st_lbl}{live_s}")
        return 0
    if action == "unbind":
        alias = str(args.alias).strip()
        doc = _load_gcp_doc()
        removed = doc.get("targets", {}).pop(alias, None)
        if removed is None:
            raise SystemExit(f"ERROR: unknown GCP alias '{alias}'")
        _save_gcp_doc(doc)
        print(f"GCP_UNBOUND {alias}")
        return 0
    raise SystemExit(f"ERROR: unknown gcp action: {action}")


def cmd_colab(args: argparse.Namespace) -> int:
    """Run raw `colab` CLI command routed cleanly to explicit --account or owning session."""
    raw = list(getattr(args, "colab_args", []) or [])
    if raw and raw[0] == "--":
        raw = raw[1:]
    acct = str(getattr(args, "account", "") or "").strip().lower()
    if not acct:
        for idx, tok in enumerate(raw):
            if tok in ("-s", "--session") and idx + 1 < len(raw):
                acct = resolve_session_account(raw[idx + 1])
                break
            if tok.startswith("--session="):
                acct = resolve_session_account(tok.split("=", 1)[1])
                break
    cmd, env = colab_exec_spec(*raw, account=acct)
    proc = subprocess.run(cmd, env=env)
    return int(proc.returncode)


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab-Team GPU task board & warm-handoff CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_who = sub.add_parser("whoami", help="Print normalized <owner> (COLAB_OWNER > SUDO_USER > USER)")
    p_who.set_defaults(fn=cmd_whoami)

    p_wait = sub.add_parser("wait", help="Register a task waiting for a GPU")
    p_wait.add_argument("task", help="<owner>-<task> (or short <task> auto-prefixed by current owner)")
    p_wait.add_argument("--min-vram", type=int, default=75000)
    p_wait.add_argument("--ttl-min", type=int, default=180)
    p_wait.add_argument("--priority", type=int, default=None, help="Queue priority (0=normal, 1+=priority; auto-inherits yield credit)")
    p_wait.add_argument("--prefer-endpoint", default="", help="Preferred warm VM endpoint for cache/venv affinity")
    p_wait.add_argument("--same-vm", action="store_true", help="Strictly wait for preferred/yielded home VM instead of taking another machine")
    p_wait.add_argument("--account", default=None, help="Pinned Colab account(s) for waiter")
    p_wait.add_argument("--note", default="")
    p_wait.set_defaults(fn=cmd_wait)

    p_cancel = sub.add_parser("cancel", help="Remove a task from the waiting queue")
    p_cancel.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_cancel.add_argument("--drop-return", "--drop-pin", dest="drop_return", action="store_true", help="Also release home-VM return pin & priority credit")
    p_cancel.set_defaults(fn=cmd_cancel)

    p_rem = sub.add_parser("remove", help="Remove an abandoned active task entry from board.json")
    p_rem.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_rem.set_defaults(fn=cmd_remove)

    p_sync = sub.add_parser("sync", help="Reconcile board.json active/offers entries against live `colab sessions`")
    p_sync.set_defaults(fn=cmd_sync)

    p_reg = sub.add_parser("register", help="Register or update an active task/session (with optional initial ETA)")
    p_reg.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_reg.add_argument("--session", required=True)
    p_reg.add_argument("--endpoint", default="")
    p_reg.add_argument("--account", default="", help="Owning Colab account name (auto-resolved if omitted)")
    p_reg.add_argument("--gpu", default="")
    p_reg.add_argument("--vram", type=int, default=None)
    p_reg.add_argument("--eta-min", type=float, default=None, help="Initial estimated total duration in minutes")
    p_reg.add_argument("--pct", type=float, default=None, help="Initial progress percentage (0-100)")
    p_reg.add_argument("--phase", choices=("run", "sync", "dev"), default="run")
    p_reg.add_argument("--stage", default=None, help="Short stage label (e.g. 'step 0/500')")
    p_reg.add_argument("--note", default=None)
    p_reg.add_argument("--allow-prestage", action="store_true", help="Opt in to allow trusted teammates to pre-stage onto this running VM")
    p_reg.set_defaults(fn=cmd_register)

    p_prog = sub.add_parser("progress", help="Advance an active task's progress bar & ETA during 10-min patrol")
    p_prog.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_prog.add_argument("--pct", type=float, default=None, help="Progress percentage (0-100)")
    p_prog.add_argument("--eta-min", type=float, default=None, help="Estimated remaining minutes until release")
    p_prog.add_argument("--phase", choices=("run", "sync", "dev"), default="")
    p_prog.add_argument("--stage", default=None, help="Short stage label (e.g. '425/500' or 'hf sync')")
    p_prog.add_argument("--health", choices=("ok", "warn", "abort"), default="", help="Latest patrol result/data health verdict")
    p_prog.add_argument("--health-note", default=None, help="Short anomaly/health note shown in board & TUI")
    p_prog.add_argument("--session", default="", help="Optional session name if upserting an unregistered task")
    p_prog.set_defaults(fn=cmd_progress)

    p_claim = sub.add_parser("claim", help="Atomically claim a warm handoff session")
    p_claim.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_claim.add_argument("--min-vram", type=int, default=None)
    p_claim.add_argument("--exclude-session", default="", help="Optional session name to skip when claiming replacement GPU")
    p_claim.add_argument("--account", default="", help="Restrict warm claim to a specific Colab account")
    p_claim.set_defaults(fn=cmd_claim)

    p_fin = sub.add_parser("finish", help="Hand off to waiting task, enter 10m grace hold for scarce GPUs, or confirm safe stop")
    p_fin.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_fin.add_argument("--session", default="")
    p_fin.add_argument("--endpoint", default="")
    p_fin.add_argument("--account", default="", help="Override owning Colab account")
    p_fin.add_argument("--gpu", default="")
    p_fin.add_argument("--vram", type=int, default=None)
    p_fin.add_argument("--offer-ttl-min", type=float, default=15.0, help="Total handoff offer TTL in minutes (default: 15)")
    p_fin.add_argument("--target-grace-min", type=float, default=5.0, help="Exclusive minutes for FIFO target before opening to other waiters (default: 5)")
    p_fin.add_argument(
        "--grace-min",
        type=float,
        default=None,
        help="Silent grace hold minutes if nobody is waiting (default: 10 for G4/A100/H100, 0 for L4/T4/CPU)",
    )
    p_fin.add_argument(
        "--return-hold-min",
        type=float,
        default=None,
        help="Bounded hold minutes when a borrowed VM finishes while its lender is still paused (default: $COLAB_BOARD_RETURN_HOLD_MIN or 30)",
    )
    p_fin.add_argument(
        "--allow-team",
        action="store_true",
        help="Allow cross-owner handoff (auto-enabled on shared boards & borrowed VMs; use --self-only to restrict)",
    )
    p_fin.add_argument(
        "--self-only",
        action="store_true",
        help="Restrict handoff/hold to same owner even on a shared board (ignored when returning a borrowed VM to its lender)",
    )
    p_fin.add_argument(
        "--max-age-h",
        type=float,
        default=DEFAULT_MAX_AGE_H,
        help=f"Skip unpinned/team handoff & grace hold if VM age >= hours (default: {DEFAULT_MAX_AGE_H:g}, 0=no limit)",
    )
    p_fin.set_defaults(fn=cmd_finish)

    p_yld = sub.add_parser(
        "yield",
        help="Yield a warm GPU mid-task (>10m audit/coding/approval pause) with same-VM return pin & priority credit",
    )
    p_yld.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_yld.add_argument("--session", default="")
    p_yld.add_argument("--endpoint", default="")
    p_yld.add_argument("--account", default="", help="Override owning Colab account")
    p_yld.add_argument("--gpu", default="")
    p_yld.add_argument("--vram", type=int, default=None)
    p_yld.add_argument("--priority", type=int, default=1, help="Returning queue priority credit (default: 1)")
    p_yld.add_argument("--offer-ttl-min", type=float, default=15.0, help="Targeted handoff TTL in minutes (default: 15)")
    p_yld.add_argument("--target-grace-min", type=float, default=5.0, help="Exclusive minutes for FIFO target before opening to other waiters (default: 5)")
    p_yld.add_argument("--open-ttl-min", type=float, default=60.0, help="Open claim TTL in minutes when no waiter is queued yet (default: 60)")
    p_yld.add_argument("--reason", default="", help="Optional pause reason (e.g. 'audit', 'coding', 'await-approval')")
    p_yld.add_argument(
        "--allow-team",
        action="store_true",
        help="Allow teammates to jump in on the yielded VM (auto-enabled on shared boards; use --self-only to restrict)",
    )
    p_yld.add_argument(
        "--self-only",
        action="store_true",
        help="Restrict yielded VM to same owner even on a shared board",
    )
    p_yld.add_argument(
        "--max-age-h",
        type=float,
        default=DEFAULT_MAX_AGE_H,
        help=f"Skip cross-owner team yield if VM age >= hours (default: {DEFAULT_MAX_AGE_H:g}, 0=no limit)",
    )
    p_yld.set_defaults(fn=cmd_yield)

    p_res = sub.add_parser(
        "reserve",
        help="Reserve a 1-to-1 pre-stage slot on an active VM (auto-picks shortest-ETA own VM; cross-owner requires opt-in)",
    )
    p_res.add_argument("task", help="<owner>-<task> (or short <task>) waiting to pre-stage")
    p_res.add_argument("--session", default="", help="Explicit target active session (auto-picks shortest-ETA VM if omitted)")
    p_res.add_argument("--endpoint", default="", help="Optional target VM endpoint")
    p_res.add_argument("--min-vram", type=int, default=75000, help="Min VRAM MiB for auto-selection (default: 75000)")
    p_res.add_argument("--ttl-min", type=float, default=120.0, help="Pre-stage reservation TTL in minutes (default: 120)")
    p_res.add_argument("--same-vm", action="store_true", help="Also strictly pin waiter to this reserved VM")
    p_res.add_argument(
        "--allow-prestage",
        action="store_true",
        help="Allow reserving a teammate's active VM that opted in via `register --allow-prestage` (or COLAB_BOARD_ALLOW_TEAM_PRESTAGE=1)",
    )
    p_res.add_argument("--note", default="", help="Optional waiter note")
    p_res.set_defaults(fn=cmd_reserve)

    p_reap = sub.add_parser("reap", help="Atomically check after grace hold whether a GPU was claimed (0=keep, 3=safe stop, 5=holding)")
    p_reap.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_reap.add_argument("--session", required=True)
    p_reap.add_argument("--offer-id", required=True)
    p_reap.add_argument("--force", action="store_true", help="Reap immediately even if grace TTL has not expired")
    p_reap.add_argument("--wait", action="store_true", help="Sleep until grace TTL expires (with anti-fingerprint jitter), then atomically check")
    p_reap.add_argument("--no-jitter", action="store_true", default=os.environ.get("COLAB_GRAB_NO_JITTER") == "1", help="Disable reap wait tail jitter")
    p_reap.set_defaults(fn=cmd_reap)

    p_show = sub.add_parser("show", help="Print local/shared board + live Colab status")
    p_show.add_argument("--owner", default="")
    p_show.add_argument("--me", action="store_true")
    p_show.add_argument("--no-live", action="store_true")
    p_show.set_defaults(fn=cmd_show)

    p_acct = sub.add_parser("account", help="Manage multiple Google Colab accounts (add/list/set/remove/test/install-shim)")
    sub_acct = p_acct.add_subparsers(dest="account_cmd", required=True)

    pa_add = sub_acct.add_parser("add", help="Register & authenticate a Colab account (uses built-in OAuth->ADC, no gcloud required)")
    pa_add.add_argument("name", help="Short account label (e.g. 'acct2' or 'default')")
    pa_add.add_argument("--auth", choices=("adc", "oauth2"), default="adc", help="Credential mode (default: adc; use adc for additional accounts)")
    pa_add.add_argument("--adc-file", default="", help="Use an existing authorized_user JSON file instead of interactive OAuth prompt")
    pa_add.add_argument("--sessions-file", default="", help="Custom isolated sessions.json path")
    pa_add.add_argument("--email", default="", help="Optional Google account email tag")
    pa_add.add_argument("--priority", type=int, default=None, help="Scheduling priority (lower = preferred first on ties)")
    pa_add.add_argument("--max-active", type=int, default=2, help="Per-account concurrent VM cap (default: 2)")
    pa_add.add_argument("--make-default", action="store_true", help="Set as default account")
    pa_add.add_argument("--skip-verify", action="store_true", help="Skip immediate `colab usage` verification")
    pa_add.add_argument("--no-shim", action="store_true", help="Skip installing the `~/.local/bin/colab` routing shim")
    pa_add.add_argument("--bin-dir", default="", help="Override shim bin dir (default: ~/.local/bin)")
    pa_add.set_defaults(fn=cmd_account)

    for ls_name in ("list", "ls"):
        pa_ls = sub_acct.add_parser(ls_name, help="List configured Colab accounts")
        pa_ls.add_argument("--no-live", action="store_true", help="Skip live `colab usage` query")
        pa_ls.set_defaults(fn=cmd_account)

    pa_set = sub_acct.add_parser("set", help="Update account priority, concurrency cap, enabled status, or default")
    pa_set.add_argument("name")
    pa_set.add_argument("--priority", type=int, default=None)
    pa_set.add_argument("--max-active", type=int, default=None)
    pa_set.add_argument("--enable", action="store_true")
    pa_set.add_argument("--disable", action="store_true")
    pa_set.add_argument("--email", default=None)
    pa_set.add_argument("--make-default", action="store_true")
    pa_set.set_defaults(fn=cmd_account)

    pa_rm = sub_acct.add_parser("remove", help="Remove an account entry from accounts.json")
    pa_rm.add_argument("name")
    pa_rm.add_argument("--force", action="store_true")
    pa_rm.set_defaults(fn=cmd_account)

    pa_test = sub_acct.add_parser("test", help="Test auth, balance, and active sessions for one or all accounts")
    pa_test.add_argument("name", nargs="?", default="")
    pa_test.set_defaults(fn=cmd_account)

    pa_is = sub_acct.add_parser("install-shim", help="Install transparent multi-account `colab` routing wrapper into bin dir")
    pa_is.add_argument("--bin-dir", default="", help="Target bin directory (default: $COLAB_TEAM_BIN_DIR or ~/.local/bin)")
    pa_is.set_defaults(fn=cmd_account)

    pa_us = sub_acct.add_parser("uninstall-shim", help="Restore original `colab` binary/symlink")
    pa_us.add_argument("--bin-dir", default="", help="Target bin directory (default: $COLAB_TEAM_BIN_DIR or ~/.local/bin)")
    pa_us.set_defaults(fn=cmd_account)

    p_gcp = sub.add_parser("gcp", help="Manage opt-in GCP/GCE direct-billing compatibility targets (last-resort only)")
    sub_gcp = p_gcp.add_subparsers(dest="gcp_cmd", required=True)

    pg_st = sub_gcp.add_parser("status", help="Show opt-in GCP guardrails and target count")
    pg_st.set_defaults(fn=cmd_gcp)

    pg_bind = sub_gcp.add_parser("bind", help="Bind an existing GCE VM alias for `colab-sync`/`colab-top` compatibility")
    pg_bind.add_argument("alias", help="Local session alias (recommended: <owner>-<task>-gce)")
    pg_bind.add_argument("--instance", default="", help="GCE instance name (default: alias)")
    pg_bind.add_argument("--zone", required=True, help="GCE zone (e.g. us-central1-b)")
    pg_bind.add_argument("--project", default="", help="Optional GCP project ID")
    pg_bind.add_argument("--ssh-user", default="", help="Optional SSH username")
    pg_bind.add_argument("--iap", action="store_true", help="Connect via --tunnel-through-iap")
    pg_bind.add_argument("--gpu", default="G4", help="GPU tier label (G4|A100|L4|T4|H100; A100 80G banned)")
    pg_bind.add_argument("--machine-type", default="", help="Optional GCE machine type override")
    pg_bind.add_argument("--vram", type=int, default=None, help="Optional VRAM MiB override")
    pg_bind.add_argument("--hourly-usd", type=float, default=None, help="Optional estimated USD/hr rate")
    pg_bind.add_argument("--on-demand", action="store_true", help="Mark as on-demand billing (default: spot)")
    pg_bind.add_argument("--remote-dir", default="", help="Default remote workdir on VM")
    pg_bind.add_argument("--disable", action="store_true", help="Save disabled without removing")
    pg_bind.set_defaults(fn=cmd_gcp)

    for ls_nm in ("list", "ls"):
        pg_ls = sub_gcp.add_parser(ls_nm, help="List bound GCP compatibility targets")
        pg_ls.add_argument("--live", action="store_true", help="Query `gcloud compute instances describe` for each bound target")
        pg_ls.set_defaults(fn=cmd_gcp)

    pg_un = sub_gcp.add_parser("unbind", help="Unbind a GCP compatibility alias")
    pg_un.add_argument("alias")
    pg_un.set_defaults(fn=cmd_gcp)

    p_clb = sub.add_parser("colab", help="Run a raw `colab` CLI command explicitly routed to an account or owning session")
    p_clb.add_argument("--account", default="", help="Explicit account name")
    p_clb.add_argument("colab_args", nargs=argparse.REMAINDER)
    p_clb.set_defaults(fn=cmd_colab)

    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
