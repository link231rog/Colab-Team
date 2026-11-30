#!/usr/bin/env python3
"""Colab-Team GPU task board & warm-handoff CLI (stdlib only).

Coordinates teammates and isolated Agent sessions sharing a machine/account via
an atomic, flock-protected JSON file (~/.config/colab-cli/board.json or shared
COLAB_BOARD_FILE). Enforces <owner>-<task> ownership boundaries with optional
cross-member warm GPU handoff.

Exit codes:
  claim : 0=CLAIMED, 1=NO_OFFER, 2=ERROR
  finish: 0=HANDOFF (supports reap fallback), 4=GRACE_HOLD (keep VM alive during hold), 3=SAFE_TO_STOP, 2=ERROR
  reap  : 0=ALREADY_CLAIMED (DO NOT stop), 5=STILL_HOLDING (DO NOT stop yet), 3=SAFE_TO_STOP, 2=ERROR
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import getpass
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

TASK_RE = re.compile(r"^[a-z0-9]+-[a-z0-9-]+$")
SHORT_TASK_RE = re.compile(r"^[a-z0-9]+$")
SCARCE_GPUS = frozenset({"G4", "A100", "H100"})
GENERIC_OWNERS = frozenset(
    {"root", "ubuntu", "admin", "administrator", "user", "ec2user", "centos", "debian", "guest", "nobody"}
)
DEFAULT_BOARD = Path.home() / ".config/colab-cli/board.json"
DEFAULT_SESSIONS = Path.home() / ".config/colab-cli/sessions.json"
ACTIVE_MAX_AGE_SEC = 26 * 3600  # Exceeds Colab's 24h hard VM lifetime cap
RECONCILE_GRACE_SEC = 120.0     # Avoid pruning freshly registered active entries


def board_path() -> Path:
    env_p = os.environ.get("COLAB_BOARD_FILE", "").strip()
    return Path(env_p).expanduser() if env_p else DEFAULT_BOARD


def sessions_path() -> Path:
    env_p = os.environ.get("COLAB_SESSIONS_FILE", "").strip()
    return Path(env_p).expanduser() if env_p else DEFAULT_SESSIONS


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


def lookup_local_endpoint(session_name: str) -> str:
    """Resolve session_name -> Colab endpoint from local sessions.json (0ms, no network)."""
    sp = sessions_path()
    if not session_name or not sp.exists():
        return ""
    try:
        raw = json.loads(sp.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            entry = raw.get(session_name)
            if isinstance(entry, dict):
                return str(entry.get("endpoint") or "")
    except Exception:
        pass
    return ""


def colab_cmd(*args: str) -> list[str]:
    """Build a `colab` CLI command, honoring optional COLAB_CLI_AUTH (e.g. 'adc')."""
    auth = os.environ.get("COLAB_CLI_AUTH", "").strip().lower()
    if auth in ("adc", "oauth2"):
        return ["colab", "--auth", auth, *args]
    return ["colab", *args]


def live_sessions_info() -> tuple[set[str], set[str], dict[str, str]] | None:
    """Return (names, endpoints, name_to_endpoint) from `colab sessions`, or None on probe error."""
    if os.environ.get("COLAB_BOARD_SKIP_LIVE_CHECK") == "1":
        return None
    try:
        r = subprocess.run(
            colab_cmd("sessions"), capture_output=True, text=True, timeout=15
        )
        if r.returncode != 0:
            return None
        names: set[str] = set()
        endpoints: set[str] = set()
        name_to_ep: dict[str, str] = {}
        for line in r.stdout.splitlines():
            m = re.match(r"^\[([^\]]+)\]\s+(\S+)", line.strip())
            if not m:
                continue
            nm, ep = m.group(1), m.group(2)
            endpoints.add(ep)
            if nm != "?":
                names.add(nm)
                name_to_ep[nm] = ep
        return names, endpoints, name_to_ep
    except Exception:
        return None


def resolve_endpoint(session_name: str, explicit_ep: str = "") -> str:
    ep = explicit_ep.strip()
    if ep:
        return ep
    ep = lookup_local_endpoint(session_name)
    if ep:
        return ep
    live = live_sessions_info()
    if live is not None:
        return live[2].get(session_name, "")
    return ""


def attach_local_session(
    local_sess: str,
    endpoint: str,
    gpu: str = "",
) -> bool:
    """Inject a valid colab-cli SessionState stub into caller's sessions.json (0600).

    With token_expires_at=None, colab-cli's State.get_session() automatically refreshes
    the live proxy token & URL from list_assignments() on the next `colab ssh`/`exec`.
    """
    if not local_sess or not endpoint:
        return False
    sp = sessions_path()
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
            fd, tmp = tempfile.mkstemp(prefix=".sessions_", dir=str(sp.parent))
            try:
                os.chmod(tmp, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as tf:
                    json.dump(data, tf, indent=2)
                    tf.write("\n")
                    tf.flush()
                    os.fsync(tf.fileno())
                os.replace(tmp, sp)
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
    return True


def team_handoff_enabled(flag: bool) -> bool:
    return bool(flag) or os.environ.get("COLAB_BOARD_TEAM_HANDOFF", "").strip().lower() in ("1", "true", "yes")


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
        "cooldown_until": 0.0,
        "cooldown_reason": "",
    }


def get_cooldown() -> tuple[float, str]:
    """Return (remaining_sec, reason) if a team-wide 412 cooldown is active."""
    now = now_ts()
    with locked_board(write=False) as st:
        until = float(st.get("cooldown_until") or 0.0)
        reason = str(st.get("cooldown_reason") or "")
    rem = until - now
    return (rem, reason) if rem > 0 else (0.0, "")


def set_cooldown(sec: float, reason: str = "412") -> float:
    """Record a team-wide 412 cooldown timestamp atomically on board.json."""
    now = now_ts()
    target = now + max(0.0, float(sec))
    with locked_board(write=True) as st:
        prev = float(st.get("cooldown_until") or 0.0)
        if target > prev:
            st["cooldown_until"] = target
            st["cooldown_reason"] = reason
        return max(0.0, float(st.get("cooldown_until") or 0.0) - now)


def prune_expired(state: dict[str, Any], now: float, *, keep_offer_id: str = "") -> None:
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


def reconcile_live_active(
    state: dict[str, Any],
    live_names: set[str],
    live_eps: set[str],
    now: float,
    current_owner: str = "",
) -> list[str]:
    """Prune active entries confirmed gone from `colab sessions` (safe across multi-user peers)."""
    active = state.setdefault("active", {})
    removed: list[str] = []
    for tid, rec in list(active.items()):
        updated = float(rec.get("updated_at", rec.get("started_at", now)))
        if now - updated < RECONCILE_GRACE_SEC:
            continue
        sess = str(rec.get("session") or "")
        ep = str(rec.get("endpoint") or "")
        rec_owner = str(rec.get("owner") or "")
        if ep:
            if ep not in live_eps and (not sess or sess not in live_names):
                active.pop(tid, None)
                removed.append(tid)
        elif current_owner and rec_owner == current_owner and sess and sess not in live_names:
            active.pop(tid, None)
            removed.append(tid)
    return removed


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
        fd, tmp = tempfile.mkstemp(prefix=".board_", dir=str(bp.parent))
        try:
            os.chmod(tmp, file_mode)
            with os.fdopen(fd, "w", encoding="utf-8") as tf:
                json.dump(state, tf, indent=2, ensure_ascii=False)
                tf.write("\n")
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(tmp, bp)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise


def retarget_offers_for(state: dict[str, Any], task_id: str, now: float) -> None:
    """If a waiter leaves without claiming an offer aimed at it, open/retarget that warm GPU."""
    for off in state.get("offers", {}).values():
        if off.get("target") != task_id:
            continue
        owner = off.get("owner", "")
        vram = int(off.get("vram_mib", 0))
        allow_team = bool(off.get("allow_team", False))
        same_owner = []
        team_waiters = []
        for wid, w in state.get("waiters", {}).items():
            if wid == task_id:
                continue
            if vram > 0 and int(w.get("min_vram_mib", 0)) > vram:
                continue
            item = (float(w.get("created_at", now)), wid)
            if w.get("owner") == owner:
                same_owner.append(item)
            elif allow_team:
                team_waiters.append(item)
        if same_owner:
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
        st["waiters"][task_id] = {
            "task": task_id,
            "owner": owner,
            "min_vram_mib": int(args.min_vram),
            "note": args.note or prev.get("note", ""),
            "created_at": float(prev.get("created_at", now)),
            "updated_at": now,
            "expires_at": now + args.ttl_min * 60,
        }
    print(f"WAITING {task_id} min_vram={args.min_vram}MiB ttl={args.ttl_min}m")
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    task_id, _ = resolve_task_and_owner(args.task)
    now = now_ts()
    with locked_board(write=True) as st:
        removed = st["waiters"].pop(task_id, None) is not None
        retarget_offers_for(st, task_id, now)
    print(f"{'CANCELLED' if removed else 'NOT_WAITING'} {task_id}")
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    task_id, owner = resolve_task_and_owner(args.task)
    now = now_ts()
    endpoint = resolve_endpoint(args.session, args.endpoint or "")
    with locked_board(write=True) as st:
        st["waiters"].pop(task_id, None)
        st["offers"].pop(args.session, None)
        retarget_offers_for(st, task_id, now)
        prev = st["active"].get(task_id, {})
        prev_born = float(prev.get("vm_born_at", prev.get("started_at", now)))
        rec: dict[str, Any] = {
            "task": task_id,
            "owner": owner,
            "session": args.session,
            "endpoint": endpoint or prev.get("endpoint", ""),
            "gpu": args.gpu or prev.get("gpu", ""),
            "vram_mib": int(args.vram if args.vram is not None else prev.get("vram_mib", 0)),
            "note": args.note if args.note is not None else prev.get("note", ""),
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
    print(f"REGISTERED {task_id} session={args.session} vram={args.vram or 0}MiB{eta_s}")
    return 0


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
        rec["updated_at"] = now

        cur_pct = float(rec.get("progress_pct", 0.0))
        eta_txt = fmt_eta_remaining(float(rec["eta_at"]), now) if rec.get("eta_at") else "?"
        phase_txt = rec.get("phase", "run")
        stage_txt = f" ({rec['stage']})" if rec.get("stage") else ""
    print(f"PROGRESS {task_id} [{ascii_bar(cur_pct, 10)}] {cur_pct:3.0f}% {phase_txt.upper()} {eta_txt}{stage_txt}")
    return 0


def cmd_claim(args: argparse.Namespace) -> int:
    task_id, owner = resolve_task_and_owner(args.task)
    live = live_sessions_info()
    now = now_ts()
    with locked_board(write=True) as st:
        waiter = st["waiters"].get(task_id, {})
        min_vram = int(
            args.min_vram
            if args.min_vram is not None
            else waiter.get("min_vram_mib", 0)
        )
        # Drop offers & stale active entries confirmed gone from `colab sessions`
        if live is not None:
            live_names, live_eps, _ = live
            reconcile_live_active(st, live_names, live_eps, now, owner)
            stale = []
            for s, off in st["offers"].items():
                ep = str(off.get("endpoint") or "")
                if s not in live_names and (not ep or ep not in live_eps):
                    stale.append(s)
            for s in stale:
                st["offers"].pop(s, None)

        candidates = []
        for sess, off in st["offers"].items():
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
            # Cross-owner team handoff requires endpoint so caller can attach locally
            ep = str(off.get("endpoint") or "")
            if not is_same_owner and not ep:
                continue
            # Prefer explicitly targeted offers, then same-owner, then highest VRAM, then earliest offered
            priority = (
                0 if target == task_id else 1,
                0 if is_same_owner else 1,
                -vram,
                float(off.get("offered_at", now)),
            )
            candidates.append((priority, sess, off))

        if not candidates:
            print(f"NO_OFFER {task_id}", file=sys.stderr)
            return 1

        candidates.sort(key=lambda x: x[0])
        _, sess, off = candidates[0]
        st["offers"].pop(sess, None)
        st["waiters"].pop(task_id, None)
        offer_id = str(off.get("offer_id") or "")
        if offer_id:
            st.setdefault("claimed_ids", {})[offer_id] = {"by": task_id, "at": now}

        is_same_owner = off.get("owner") == owner
        ep = str(off.get("endpoint") or "") or lookup_local_endpoint(sess)
        gpu = str(off.get("gpu") or "")
        local_sess = sess
        attached_team = False

        # Cross-owner handoff (or same-owner on a machine lacking `sess` locally): bind a local alias via endpoint
        if (not is_same_owner or not lookup_local_endpoint(sess)) and ep:
            if not is_same_owner:
                gpu_suf = re.sub(r"[^a-z0-9]", "", gpu.lower()) or "gpu"
                local_sess = task_id if task_id.endswith(f"-{gpu_suf}") else f"{task_id}-{gpu_suf}"
            attached_team = attach_local_session(local_sess, ep, gpu=gpu)

        st["active"][task_id] = {
            "task": task_id,
            "owner": owner,
            "session": local_sess,
            "endpoint": ep,
            "gpu": gpu,
            "vram_mib": int(off.get("vram_mib", 0)),
            "note": waiter.get("note", "") or f"claimed from {off.get('from_task', '?')}",
            "claimed_from": off.get("from_task", ""),
            "claimed_offer_id": offer_id,
            "vm_born_at": float(off.get("vm_born_at", now)),
            "started_at": now,
            "updated_at": now,
            "phase": "run",
            "stage": "",
        }
    print(f"CLAIMED {local_sess} {int(off.get('vram_mib', 0))} {gpu or 'GPU'}")
    if not is_same_owner:
        print(
            f"NOTE: team handoff from {off.get('from_task', '?')} (endpoint={ep}); "
            f"{'attached to local sessions.json — ' if attached_team else ''}"
            f"first `colab ssh -s {local_sess}` refreshes proxy token automatically. "
            f"Check `nvidia-smi`/`ps` and use /content/{task_id}.",
            file=sys.stderr,
        )
    return 0


def cmd_finish(args: argparse.Namespace) -> int:
    task_id, owner = resolve_task_and_owner(args.task)
    now = now_ts()
    allow_team = team_handoff_enabled(args.allow_team)
    max_age_h = float(args.max_age_h)
    with locked_board(write=True) as st:
        rec = st["active"].pop(task_id, {})
        sess = args.session or rec.get("session", "")
        if not sess:
            print(
                f"ERROR: session unknown for {task_id}; pass --session <sess>",
                file=sys.stderr,
            )
            return 2
        endpoint = resolve_endpoint(sess, args.endpoint or rec.get("endpoint", ""))
        gpu = args.gpu or rec.get("gpu", "")
        vram = int(args.vram if args.vram is not None else rec.get("vram_mib", 0))
        vm_born_at = float(rec.get("vm_born_at", rec.get("started_at", now)))
        vm_age_h = max(0.0, (now - vm_born_at) / 3600.0)

        # Priority 1: earliest eligible same-owner waiter (FIFO)
        same_owner_waiters = []
        team_waiters = []
        for wid, w in st["waiters"].items():
            if wid == task_id:
                continue
            req_vram = int(w.get("min_vram_mib", 0))
            if vram > 0 and req_vram > 0 and vram < req_vram:
                continue
            item = (float(w.get("created_at", now)), wid)
            if w.get("owner") == owner:
                same_owner_waiters.append(item)
            elif allow_team:
                team_waiters.append(item)

        target = ""
        is_team_offer = False
        if same_owner_waiters:
            same_owner_waiters.sort(key=lambda x: x[0])
            _, target = same_owner_waiters[0]
        elif team_waiters:
            if max_age_h > 0 and vm_age_h >= max_age_h:
                print(
                    f"SAFE_TO_STOP {sess} (vm_age={vm_age_h:.1f}h >= {max_age_h:.1f}h; skip team handoff)"
                )
                return 3
            if not endpoint:
                print(
                    f"SAFE_TO_STOP {sess} (endpoint unknown; cannot attach for team handoff)"
                )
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
                    f"(TEAM; DO NOT STOP — clean /content & tokens; safety reap after {offer_ttl_m:g}m: `reap {task_id} --session {sess} --offer-id {oid}`)"
                )
            else:
                print(
                    f"HANDOFF {sess} -> {target} offer_id={oid} ttl={offer_ttl_m:g}m "
                    f"(DO NOT STOP; safety reap after {offer_ttl_m:g}m: `reap {task_id} --session {sess} --offer-id {oid}`)"
                )
            return 0

        # Priority 3: Optional silent grace hold for scarce GPUs when no one is waiting yet
        grace_min = (
            max(0.0, float(args.grace_min))
            if args.grace_min is not None
            else default_grace_min(gpu, endpoint)
        )
        if grace_min > 0 and not (max_age_h > 0 and vm_age_h >= max_age_h):
            oid = uuid.uuid4().hex[:12]
            st["offers"][sess] = {
                "offer_id": oid,
                "session": sess,
                "endpoint": endpoint,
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

    print(f"SAFE_TO_STOP {sess}")
    return 3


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
                    time.sleep(rem)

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
            print(f"SAFE_TO_STOP {sess}")
            return 3

        # Defensive check: offer already pruned; verify endpoint isn't actively held by a claimer
        ep = resolve_endpoint(sess)
        if ep:
            for rec in st.get("active", {}).values():
                if rec.get("endpoint") == ep:
                    print(f"ALREADY_CLAIMED {sess} by={rec.get('task', '?')} (DO NOT STOP)")
                    return 0

    print(f"SAFE_TO_STOP {sess}")
    return 3


def cmd_remove(args: argparse.Namespace) -> int:
    """Remove an abandoned active task entry (owner-enforced on shared boards)."""
    task_id, _ = resolve_task_and_owner(args.task)
    with locked_board(write=True) as st:
        removed = st["active"].pop(task_id, None) is not None
    print(f"{'REMOVED' if removed else 'NOT_FOUND'} {task_id}")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    """Reconcile board.json active entries and offers against live `colab sessions`."""
    live = live_sessions_info()
    if live is None:
        print("ERROR: unable to query live `colab sessions`", file=sys.stderr)
        return 2
    live_names, live_eps, _ = live
    now = now_ts()
    me = resolve_current_owner(strict=False)
    with locked_board(write=True) as st:
        removed_active = reconcile_live_active(st, live_names, live_eps, now, me)
        removed_offers = []
        for s, off in list(st["offers"].items()):
            ep = str(off.get("endpoint") or "")
            if s not in live_names and (not ep or ep not in live_eps):
                st["offers"].pop(s, None)
                removed_offers.append(s)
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
        cd_until = float(st.get("cooldown_until") or 0.0)
        cd_reason = str(st.get("cooldown_reason") or "")

    if is_shared_board(bp):
        print(f"Board: {bp} (shared)")
    if cd_until > now:
        print(f"⚠ TEAM 412 COOLDOWN: {fmt_ttl(cd_until, now)} remaining ({cd_reason or '412'})")

    live_names: set[str] | None = None
    live_eps: set[str] | None = None
    if not args.no_live:
        print("=== LIVE COLAB ===")
        for subcmd in ("usage", "sessions"):
            try:
                r = subprocess.run(colab_cmd(subcmd), capture_output=True, text=True, timeout=15)
                if r.stdout.strip():
                    print(r.stdout.strip())
                if subcmd == "sessions" and r.returncode == 0:
                    live_names, live_eps = set(), set()
                    for line in r.stdout.splitlines():
                        m = re.match(r"^\[([^\]]+)\]\s+(\S+)", line.strip())
                        if m:
                            if m.group(1) != "?":
                                live_names.add(m.group(1))
                            live_eps.add(m.group(2))
            except Exception as exc:
                print(f"({subcmd} unavailable: {exc})")

    print("\n=== ACTIVE TASKS ===")
    if not active:
        print("  (none)")
    for a in sorted(active, key=lambda x: x.get("task", "")):
        prog_s = ""
        if "progress_pct" in a or a.get("eta_at"):
            pct = float(a.get("progress_pct", 0.0))
            eta_s = fmt_eta_remaining(float(a["eta_at"]), now) if a.get("eta_at") else "?"
            ph = "SYNC " if a.get("phase") == "sync" else ""
            st_s = f" {a['stage']}" if a.get("stage") else ""
            prog_s = f" | [{ascii_bar(pct, 6)}] {pct:3.0f}% {ph}{eta_s}{st_s}"
        stale_s = ""
        if live_names is not None and live_eps is not None:
            ep = str(a.get("endpoint") or "")
            if ep and ep not in live_eps and a.get("session") not in live_names:
                stale_s = " [STALE — run `colab-board sync`]"
        print(
            f"  {a['task']:20s} | sess={a['session']:22s} | {a.get('gpu') or '?':6s} "
            f"{a.get('vram_mib', 0):5d}MiB{prog_s} | {fmt_age(a.get('updated_at', now), now):9s} | {a.get('note', '')}{stale_s}"
        )

    print("\n=== HANDOFF OFFERS (WARM GPUS READY TO CLAIM) ===")
    if not offers:
        print("  (none)")
    for o in sorted(offers, key=lambda x: x.get("offered_at", now)):
        kind = "[HOLD]" if o.get("grace") else "[OFFER]"
        scope = "[TEAM]" if o.get("allow_team") else "[SELF]"
        tgt = o.get("target") or ("(free for team)" if o.get("allow_team") else "(free same-owner)")
        oid = f" id={o['offer_id']}" if o.get("offer_id") else ""
        print(
            f"  {o['session']:22s} -> {tgt:18s} {kind}{scope}{oid} "
            f"| {o.get('gpu') or '?':6s} {o.get('vram_mib', 0):5d}MiB "
            f"| from={o.get('from_task', '?')} | ttl={fmt_ttl(o.get('expires_at', now), now)}"
        )

    print("\n=== WAITING QUEUE (FIFO) ===")
    if not waiters:
        print("  (none)")
    for w in sorted(waiters, key=lambda x: x.get("created_at", now)):
        print(
            f"  {w['task']:20s} | min_vram={w.get('min_vram_mib', 0):5d}MiB "
            f"| ttl={fmt_ttl(w.get('expires_at', now), now):7s} | {w.get('note', '')}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab-Team GPU task board & warm-handoff CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_who = sub.add_parser("whoami", help="Print normalized <owner> (COLAB_OWNER > SUDO_USER > USER)")
    p_who.set_defaults(fn=cmd_whoami)

    p_wait = sub.add_parser("wait", help="Register a task waiting for a GPU")
    p_wait.add_argument("task", help="<owner>-<task> (or short <task> auto-prefixed by current owner)")
    p_wait.add_argument("--min-vram", type=int, default=75000)
    p_wait.add_argument("--ttl-min", type=int, default=180)
    p_wait.add_argument("--note", default="")
    p_wait.set_defaults(fn=cmd_wait)

    p_cancel = sub.add_parser("cancel", help="Remove a task from the waiting queue")
    p_cancel.add_argument("task", help="<owner>-<task> (or short <task>)")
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
    p_reg.add_argument("--gpu", default="")
    p_reg.add_argument("--vram", type=int, default=None)
    p_reg.add_argument("--eta-min", type=float, default=None, help="Initial estimated total duration in minutes")
    p_reg.add_argument("--pct", type=float, default=None, help="Initial progress percentage (0-100)")
    p_reg.add_argument("--phase", choices=("run", "sync"), default="run")
    p_reg.add_argument("--stage", default=None, help="Short stage label (e.g. 'step 0/500')")
    p_reg.add_argument("--note", default=None)
    p_reg.set_defaults(fn=cmd_register)

    p_prog = sub.add_parser("progress", help="Advance an active task's progress bar & ETA during 10-min patrol")
    p_prog.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_prog.add_argument("--pct", type=float, default=None, help="Progress percentage (0-100)")
    p_prog.add_argument("--eta-min", type=float, default=None, help="Estimated remaining minutes until release")
    p_prog.add_argument("--phase", choices=("run", "sync"), default="")
    p_prog.add_argument("--stage", default=None, help="Short stage label (e.g. '425/500' or 'hf sync')")
    p_prog.add_argument("--session", default="", help="Optional session name if upserting an unregistered task")
    p_prog.set_defaults(fn=cmd_progress)

    p_claim = sub.add_parser("claim", help="Atomically claim a warm handoff session")
    p_claim.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_claim.add_argument("--min-vram", type=int, default=None)
    p_claim.set_defaults(fn=cmd_claim)

    p_fin = sub.add_parser("finish", help="Hand off to waiting task, enter 10m grace hold for scarce GPUs, or confirm safe stop")
    p_fin.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_fin.add_argument("--session", default="")
    p_fin.add_argument("--endpoint", default="")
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
        "--allow-team",
        action="store_true",
        help="Fallback to teammates on the same Colab account when no same-owner waiter matches (or set COLAB_BOARD_TEAM_HANDOFF=1)",
    )
    p_fin.add_argument(
        "--max-age-h",
        type=float,
        default=18.0,
        help="Skip team handoff / grace hold if VM age >= hours (default: 18.0, 0=no limit)",
    )
    p_fin.set_defaults(fn=cmd_finish)

    p_reap = sub.add_parser("reap", help="Atomically check after grace hold whether a GPU was claimed (0=keep, 3=safe stop, 5=holding)")
    p_reap.add_argument("task", help="<owner>-<task> (or short <task>)")
    p_reap.add_argument("--session", required=True)
    p_reap.add_argument("--offer-id", required=True)
    p_reap.add_argument("--force", action="store_true", help="Reap immediately even if grace TTL has not expired")
    p_reap.add_argument("--wait", action="store_true", help="Sleep until grace TTL expires, then atomically check")
    p_reap.set_defaults(fn=cmd_reap)

    p_show = sub.add_parser("show", help="Print local/shared board + live Colab status")
    p_show.add_argument("--owner", default="")
    p_show.add_argument("--me", action="store_true")
    p_show.add_argument("--no-live", action="store_true")
    p_show.set_defaults(fn=cmd_show)

    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
