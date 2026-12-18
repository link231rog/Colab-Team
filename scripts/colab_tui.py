#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "textual>=1.0.0",
# ]
# ///
"""Colab-Team dashboard: btop-style read-only Textual TUI for Google Colab teams.

Strictly read-only (never calls `colab stop`, `unassign`, or `colab new`).
Combines:
  1. Live account CU balance, burn rate, runway, today's spend & colab.log burn sparkline
  2. Per-owner (<owner>-<task>) grouped sessions & tasks (with --owner / --me binding)
  3. Team Handoff Offers & FIFO Waiting Queue (~/.config/colab-cli/board.json or COLAB_BOARD_FILE)
  4. Bound / selected session live GPU util, VRAM, Host RAM, disk, processes & log tail
     (fast pure-HTTP REST `/api/colab/resources` + `/files` Range tail by default — zero SSH/kernel contention;
      automatic `colab exec` fallback, or `--probe-via exec|auto|ssh`)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import getpass
import gzip
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import DataTable, Footer, RichLog, Sparkline, Static

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_board as cb  # noqa: E402

# Estimated hourly CU rates for per-session breakdown (display only)
EST_RATE_CU: dict[tuple[str, str], float] = {
    ("G4", "Standard"): 11.20,
    ("G4", "High-RAM"): 11.20,
    ("A100", "High-RAM"): 10.99,
    ("A100", "Standard"): 8.16,
    ("L4", "Standard"): 2.33,
    ("L4", "High-RAM"): 2.33,
    ("T4", "Standard"): 1.40,
    ("T4", "High-RAM"): 1.60,
    ("H100", "Standard"): 18.00,
    ("H100", "High-RAM"): 18.00,
    ("CPU", "Standard"): 0.08,
    ("CPU", "High-RAM"): 0.20,
}

SESSION_LINE_RE = re.compile(
    r"^\[([^\]]+)\]\s+(\S+)\s*\|\s*Hardware:\s*([^|]+?)\s*\|\s*Shape:\s*([^|]+?)\s*\|\s*Variant:\s*(\S+)"
)


GENERIC_OWNERS = frozenset(
    {"root", "ubuntu", "admin", "administrator", "user", "ec2user", "centos", "debian", "guest", "nobody"}
)


def colab_cmd(*args: str, account: str = "") -> list[str]:
    """Build a `colab` CLI command, honoring account profile and optional COLAB_CLI_AUTH."""
    return cb.colab_cmd(*args, account=account)


_COLAB_UPDATE_NOISE = (
    "a new version of colab cli is available",
    "run 'colab update' to update",
    "to silence this check, set",
)


def _extract_cli_error(stderr: str, stdout: str = "", default: str = "command failed") -> str:
    """Return the last meaningful CLI error line, ignoring Colab CLI's trailing update notice."""
    for stream in (stderr or "", stdout or ""):
        lines = [
            ln.strip()
            for ln in stream.splitlines()
            if ln.strip() and not any(tok in ln.lower() for tok in _COLAB_UPDATE_NOISE)
        ]
        if lines:
            return lines[-1]
    return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_epoch_or_iso(val: Any) -> float:
    """Parse either Unix epoch seconds or ISO-8601 UTC timestamp strings without raising."""
    if val is None or isinstance(val, bool):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val) if val > 0 else 0.0
    s = str(val).strip()
    if not s:
        return 0.0
    try:
        num = float(s)
        return num if num > 0 else 0.0
    except ValueError:
        return _parse_utc_ts(s)


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


def _collapse_cr_lines(text: str, *, max_lines: int = 12, max_chars: int = 140) -> list[str]:
    """Normalize log tails by keeping the final `\\r`-overwritten frame per physical line and stripping ANSI."""
    if not text:
        return []
    cleaned_raw = _ANSI_RE.sub("", text)
    out: list[str] = []
    for raw_ln in cleaned_raw.split("\n"):
        if "\r" in raw_ln:
            segs = [s for s in raw_ln.split("\r") if s.strip()]
            line = segs[-1] if segs else ""
        else:
            line = raw_ln
        out.append(line)
    # Trim trailing blank artifact from EOF newline while keeping meaningful blanks inside
    while out and out[-1] == "":
        out.pop()
    return [ln[:max_chars] for ln in out[-max_lines:]]


def default_owner() -> str:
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
    cleaned = re.sub(r"[^a-z0-9]", "", raw.lower())
    if not cleaned or cleaned in GENERIC_OWNERS:
        return "me"
    return cleaned


def infer_owner(name: str) -> str:
    if not name or name == "?":
        return "?"
    if "-" in name:
        prefix = name.split("-", 1)[0].lower()
        if re.match(r"^[a-z0-9]+$", prefix):
            return prefix
    return "local"


def est_rate(hw: str, shape: str) -> float:
    return EST_RATE_CU.get((hw.strip(), shape.strip()), EST_RATE_CU.get((hw.strip(), "Standard"), 0.0))


def fmt_ttl(expires_at: float, now: float) -> str:
    rem = int(expires_at - now)
    if rem <= 0:
        return "expired"
    m, s = divmod(rem, 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def fmt_age(ts: float, now: float) -> str:
    if ts <= 0:
        return "-"
    age = max(0, int(now - ts))
    if age < 60:
        return f"{age}s"
    m, _ = divmod(age, 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m"


def _uptime_badge(vm_born: float, now: float) -> Text:
    if vm_born <= 0:
        return Text("—", style="#565f89")
    age_h = max(0.0, (now - vm_born) / 3600.0)
    lbl = fmt_age(vm_born, now)
    if age_h >= 12.0:
        sty = "bold #ff757f"
    elif age_h >= 10.0:
        sty = "bold #ffc777"
    elif age_h >= 8.0:
        sty = "#e0af68"
    else:
        sty = "#7dcfff"
    return Text(lbl, style=sty)


def fmt_gib(mib: float) -> str:
    return f"{mib / 1024:.1f}G"


def fmt_eta_short(eta_at: float, now: float) -> str:
    rem = int(eta_at - now)
    if rem <= 0:
        over_m = max(1, (-rem) // 60)
        return f"+{over_m}m"
    m = max(1, (rem + 30) // 60)
    h, m = divmod(m, 60)
    return f"~{h}h{m:02d}m" if h else f"~{m}m"


def mini_progress_text(rec: dict[str, Any], now: float) -> Text:
    if not rec or ("progress_pct" not in rec and not rec.get("eta_at")):
        return Text("—", style="#565f89")
    pct = max(0.0, min(100.0, float(rec.get("progress_pct", 0.0))))
    filled = int(round(pct / 100.0 * 4))
    phase = str(rec.get("phase") or "run")
    eta_at = float(rec.get("eta_at") or 0.0)
    overdue = eta_at > 0 and now > eta_at
    bar_col = "#ffc777" if (phase == "sync" or overdue) else "#73daca"
    t = Text()
    t.append("█" * filled, style=bar_col)
    t.append("░" * (4 - filled), style="#292e42")
    t.append(f" {pct:2.0f}%", style="bold #c0caf5")
    if eta_at > 0:
        t.append(f" {fmt_eta_short(eta_at, now)}", style="bold #ffc777" if (phase == "sync" or overdue) else "#7aa2f7")
    return t


def compact_task_label(
    owner: str,
    task: str,
    session: str,
    is_unknown: bool,
    endpoint: str,
    *,
    max_len: int = 17,
) -> str:
    if is_unknown:
        return f"[?] {endpoint[:11]}"
    lbl = task or session
    pref = f"{owner}-"
    if owner and owner != "?" and lbl.startswith(pref) and len(lbl) > len(pref):
        lbl = lbl[len(pref):]
    if len(lbl) <= max_len:
        return lbl
    if max_len >= 12:
        head = max(4, max_len - 6)
        return f"{lbl[:head]}…{lbl[-5:]}"
    return lbl[: max_len - 1] + "…"


_ACCOUNT_BADGE_STYLES = (
    "bold #7dcfff",
    "bold #bb9af7",
    "bold #e0af68",
    "bold #73daca",
)


def _known_accounts(sn: BoardSnapshot) -> list[str]:
    ordered: list[str] = []

    def _add(raw: Any) -> None:
        for tok in str(raw or "").split(","):
            nm = tok.strip().lower()
            if nm and nm not in ordered:
                ordered.append(nm)

    for nm in sn.accounts.keys():
        _add(nm)
    for s in sn.sessions:
        _add(s.account)
    for bucket in (sn.active_tasks, sn.offers, sn.waiters, sn.sync_records):
        for rec in bucket.values():
            if isinstance(rec, dict):
                _add(rec.get("account"))
    for nm in sn.account_cooldowns.keys():
        _add(nm)
    return ordered


def _account_badge_style(account: str, ordered_accounts: list[str]) -> str:
    first = next((t.strip().lower() for t in str(account or "").split(",") if t.strip()), "")
    if not first or first not in ordered_accounts:
        return _ACCOUNT_BADGE_STYLES[0]
    idx = ordered_accounts.index(first)
    return _ACCOUNT_BADGE_STYLES[idx % len(_ACCOUNT_BADGE_STYLES)]


def _append_account_prefix(
    txt: Text,
    account: str,
    abbr_map: dict[str, str],
    ordered_accounts: list[str],
    *,
    show: bool,
) -> None:
    raw = str(account or "").strip().lower()
    if not show or not raw:
        return
    abbr = cb.short_account_label(raw, abbr_map=abbr_map, all_accounts=ordered_accounts)
    if abbr:
        txt.append(f"[{abbr}] ", style=_account_badge_style(raw, ordered_accounts))


def bar_text(pct: float, width: int = 18) -> Text:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(pct / 100.0 * width))
    color = "#73daca" if pct < 65 else ("#ffc777" if pct < 88 else "#ff757f")
    t = Text()
    t.append("█" * filled, style=f"bold {color}")
    t.append("░" * (width - filled), style="#3b4261")
    return t


@dataclass
class LiveSession:
    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str
    owner: str
    est_cu_hr: float
    is_unknown: bool = False
    is_local: bool = True
    running_hint: str = ""
    vm_born_at: float = 0.0
    account: str = ""


@dataclass
class BoardSnapshot:
    fetched_at: float = 0.0
    balance: float | None = None
    usage_rate: float = 0.0
    active_count: int = 0
    total_cap: int = 0
    today_spend: float | None = None
    burn_history: list[float] = field(default_factory=list)
    sessions: list[LiveSession] = field(default_factory=list)
    active_tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    offers: dict[str, dict[str, Any]] = field(default_factory=dict)
    waiters: dict[str, dict[str, Any]] = field(default_factory=dict)
    vm_return_queue: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    prestage_for: dict[str, dict[str, Any]] = field(default_factory=dict)
    sync_records: dict[str, dict[str, Any]] = field(default_factory=dict)
    accounts: dict[str, dict[str, Any]] = field(default_factory=dict)
    account_cooldowns: dict[str, dict[str, Any]] = field(default_factory=dict)
    sessions_ok: bool = False
    cooldown_until: float = 0.0
    cooldown_reason: str = ""
    error: str = ""


@dataclass
class SyncTelemetry:
    status: str = "none"  # ok | err | armed | wait_src | none
    rc: int = 0
    cycle: int = 0
    elapsed_sec: int = 0
    last_attempt_at: float = 0.0
    last_attempt_utc: str = ""
    last_ok_at: float = 0.0
    last_ok_utc: str = ""
    src: str = ""
    dst: str = ""
    detail: str = ""
    status_path: str = ""
    every_min: float = 0.0
    final: bool = False


@dataclass
class GpuTelemetry:
    session: str
    probed_at: float = 0.0
    status: str = "idle"  # ok | busy_429 | error | skipped
    via: str = "rest"  # rest | exec | ssh
    message: str = ""
    gpu_name: str = ""
    gpu_util: float = 0.0
    vram_used_mib: float = 0.0
    vram_total_mib: float = 0.0
    temp_c: float = 0.0
    power_w: float = 0.0
    power_cap_w: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_pct: float = 0.0
    disk_used_gb: float = 0.0
    disk_total_gb: float = 0.0
    disk_pct: float = 0.0
    gpu_procs: list[tuple[str, str, str]] = field(default_factory=list)
    log_source: str = ""
    log_tail: list[str] = field(default_factory=list)
    sync: SyncTelemetry | None = None
    vm_born_at: float = 0.0


def read_board_json(board_file: Path) -> dict[str, Any]:
    empty: dict[str, Any] = {"active": {}, "waiters": {}, "offers": {}, "vm_return_queue": {}, "prestage_for": {}}
    if not board_file.exists():
        return empty
    lock_p = board_file.parent / f"{board_file.name}.lock"
    raw = None
    try:
        if lock_p.exists():
            with open(lock_p, "r", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
                raw = json.loads(board_file.read_text(encoding="utf-8"))
        else:
            raw = json.loads(board_file.read_text(encoding="utf-8"))
    except Exception:
        try:
            raw = json.loads(board_file.read_text(encoding="utf-8"))
        except Exception:
            return empty
    if not isinstance(raw, dict):
        return empty
    now = time.time()
    for bucket in ("waiters", "offers"):
        items = raw.get(bucket, {})
        if isinstance(items, dict):
            raw[bucket] = {
                k: v for k, v in items.items() if float(v.get("expires_at", 0)) > now
            }
    ret_q_raw = raw.get("vm_return_queue", {})
    ret_q: dict[str, list[dict[str, Any]]] = {}
    if isinstance(ret_q_raw, dict):
        for vk, entries in ret_q_raw.items():
            if isinstance(entries, list):
                kept = [e for e in entries if isinstance(e, dict) and float(e.get("expires_at", 0)) > now]
                if kept:
                    ret_q[str(vk)] = kept
    pre_raw = raw.get("prestage_for", {})
    pre_map: dict[str, dict[str, Any]] = {}
    if isinstance(pre_raw, dict):
        for vk, rec in pre_raw.items():
            if isinstance(rec, dict) and float(rec.get("expires_at", 0)) > now:
                pre_map[str(vk)] = rec
    return {
        "active": raw.get("active", {}) if isinstance(raw.get("active"), dict) else {},
        "waiters": raw.get("waiters", {}) if isinstance(raw.get("waiters"), dict) else {},
        "offers": raw.get("offers", {}) if isinstance(raw.get("offers"), dict) else {},
        "vm_return_queue": ret_q,
        "prestage_for": pre_map,
        "cooldown_until": float(raw.get("cooldown_until") or 0.0),
        "cooldown_reason": str(raw.get("cooldown_reason") or ""),
        "account_cooldowns": (
            {
                str(k): v
                for k, v in (raw.get("account_cooldowns") or {}).items()
                if isinstance(v, dict) and float(v.get("until") or 0.0) > now
            }
            if isinstance(raw.get("account_cooldowns"), dict)
            else {}
        ),
    }


def read_local_sessions_meta(sessions_file: Path) -> dict[str, dict[str, Any]]:
    if not sessions_file.exists():
        return {}
    try:
        raw = json.loads(sessions_file.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def parse_colab_log_history(log_file: Path, max_bytes: int = 768_000) -> tuple[list[float], float | None]:
    """Read tail of colab.log for burn-rate sparkline and today's CU spend."""
    if not log_file.exists():
        return [], None
    try:
        size = log_file.stat().st_size
        with open(log_file, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            chunk = f.read().decode("utf-8", errors="ignore")
    except Exception:
        return [], None

    today_prefix = datetime.now().strftime("%Y-%m-%d")
    ts_re = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}:\d{2}")
    cur_day = ""
    rates: list[float] = []
    today_balances: list[float] = []
    for line in chunk.splitlines():
        m = ts_re.match(line)
        if m:
            cur_day = m.group(1)
        s = line.strip()
        if s.startswith('{"currentBalance":'):
            try:
                d = json.loads(s)
                rates.append(float(d.get("consumptionRateHourly", 0.0)))
                if cur_day == today_prefix and "currentBalance" in d:
                    today_balances.append(float(d["currentBalance"]))
            except Exception:
                pass

    # Downsample to <= 48 sparkline points while preserving peaks
    if len(rates) > 48:
        step = len(rates) / 48.0
        sampled = [max(rates[int(i * step) : max(int((i + 1) * step), int(i * step) + 1)]) for i in range(48)]
    else:
        sampled = rates
    today_spend = None
    if len(today_balances) >= 2:
        has_acct_jump = any(
            abs(today_balances[i] - today_balances[i - 1]) > 50.0
            for i in range(1, len(today_balances))
        )
        if not has_acct_jump:
            diff = today_balances[0] - today_balances[-1]
            today_spend = max(0.0, diff)
    return sampled, today_spend


def cu_history_path(board_file: Path) -> Path:
    env_p = os.environ.get("COLAB_CU_HISTORY_FILE", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return board_file.parent / "cu_history.json"


def update_cu_history(
    board_file: Path,
    *,
    accounts: dict[str, dict[str, Any]],
    total_rate: float,
    now: float,
    single_balance: float | None = None,
    colab_log: Path | None = None,
    account_filter: str = "",
    persist: bool = True,
) -> tuple[list[float], float | None]:
    """Maintain per-day, per-account CU spend deltas and combined burn-rate samples."""
    day_key = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    hist_p = cu_history_path(board_file)
    log_rates, log_today = parse_colab_log_history(colab_log) if colab_log is not None else ([], None)
    multi_mode = len(accounts) > 1 or bool(account_filter)

    obs: dict[str, float] = {}
    for nm, ainfo in accounts.items():
        if isinstance(ainfo, dict) and isinstance(ainfo.get("balance"), (int, float)):
            obs[str(nm)] = float(ainfo["balance"])
    if not obs and single_balance is not None and not accounts:
        obs[account_filter or "default"] = float(single_balance)

    def _fresh_doc() -> dict[str, Any]:
        return {"version": 1, "day": day_key, "accounts": {}, "burn_samples": []}

    def _read_doc() -> dict[str, Any]:
        if not hist_p.exists():
            return _fresh_doc()
        try:
            raw = json.loads(hist_p.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("day") == day_key:
                if not isinstance(raw.get("accounts"), dict):
                    raw["accounts"] = {}
                if not isinstance(raw.get("burn_samples"), list):
                    raw["burn_samples"] = []
                return raw
        except Exception:
            pass
        return _fresh_doc()

    doc = _fresh_doc()
    if persist and hist_p.parent.exists() and (obs or total_rate >= 0):
        shared = cb.is_shared_board(hist_p if hist_p.parent == cb.board_path().parent else board_file)
        file_mode = 0o660 if shared else 0o600
        lock_p = hist_p.parent / f"{hist_p.name}.lock"
        try:
            with cb.open_lockfile(lock_p, shared) as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                doc = _read_doc()
                accts_rec = doc.setdefault("accounts", {})
                for nm, bal in obs.items():
                    rec = accts_rec.get(nm)
                    if not isinstance(rec, dict) or "last" not in rec:
                        init_spent = 0.0
                        if not multi_mode and log_today is not None and log_today > 0:
                            init_spent = float(log_today)
                        accts_rec[nm] = {
                            "start": bal,
                            "last": bal,
                            "spent": round(init_spent, 4),
                            "first_ts": now,
                            "last_ts": now,
                        }
                    else:
                        prev_bal = float(rec.get("last", bal))
                        delta = prev_bal - bal
                        if delta > 0:
                            rec["spent"] = round(float(rec.get("spent", 0.0)) + delta, 4)
                        rec["last"] = bal
                        rec["last_ts"] = now
                if not account_filter:
                    samples = [
                        list(s)
                        for s in doc.get("burn_samples", [])
                        if isinstance(s, (list, tuple)) and len(s) >= 2
                    ]
                    rate_v = round(max(0.0, float(total_rate)), 3)
                    if (
                        not samples
                        or (now - float(samples[-1][0])) >= 20.0
                        or abs(rate_v - float(samples[-1][1])) > 0.05
                    ):
                        samples.append([round(now, 1), rate_v])
                    doc["burn_samples"] = samples[-48:]
                cb._atomic_write_json(hist_p, doc, file_mode=file_mode, prefix=".cu_hist_")
        except Exception:
            doc = _read_doc()
    else:
        doc = _read_doc()

    burn_hist = [
        float(s[1])
        for s in doc.get("burn_samples", [])
        if isinstance(s, (list, tuple)) and len(s) >= 2
    ][-48:]
    accts_map = doc.get("accounts", {}) if isinstance(doc.get("accounts"), dict) else {}
    if account_filter:
        rec_f = accts_map.get(account_filter)
        today_spend = float(rec_f.get("spent", 0.0)) if isinstance(rec_f, dict) else None
        if not multi_mode and today_spend is None:
            today_spend = log_today
    else:
        spent_vals = [float(r.get("spent", 0.0)) for r in accts_map.values() if isinstance(r, dict)]
        today_spend = sum(spent_vals) if spent_vals else (None if multi_mode else log_today)
        if not multi_mode and log_today is not None and (today_spend is None or (today_spend == 0.0 and log_today > 0)):
            today_spend = log_today
    if not burn_hist and not multi_mode:
        burn_hist = log_rates
    return burn_hist, today_spend


def fetch_snapshot(
    board_file: Path,
    sessions_file: Path,
    colab_log: Path,
    skip_live_cli: bool = False,
    sync_cache_file: Path | None = None,
    known_born: dict[str, float] | None = None,
    account_filter: str = "",
) -> BoardSnapshot:
    snap = BoardSnapshot(fetched_at=time.time())
    board = read_board_json(board_file)
    snap.active_tasks = board["active"]
    snap.offers = board["offers"]
    snap.waiters = board["waiters"]
    snap.vm_return_queue = board.get("vm_return_queue", {})
    snap.prestage_for = board.get("prestage_for", {})
    snap.cooldown_until = float(board.get("cooldown_until") or 0.0)
    snap.cooldown_reason = str(board.get("cooldown_reason") or "")
    snap.account_cooldowns = board.get("account_cooldowns", {})
    cache_p = sync_cache_file or cb.sync_cache_path(board_file)

    if skip_live_cli:
        snap.burn_history, snap.today_spend = update_cu_history(
            board_file,
            accounts={},
            total_rate=0.0,
            now=snap.fetched_at,
            colab_log=colab_log,
            account_filter=(account_filter or "").strip().lower(),
            persist=False,
        )
        snap.sync_records = cb.read_sync_cache(cache_p)
        return snap

    reg_accts = cb.load_accounts(enabled_only=True)
    req_acct = (account_filter or "").strip().lower()
    if req_acct:
        acct_targets = [req_acct]
    elif reg_accts:
        acct_targets = list(reg_accts.keys())
    else:
        acct_targets = [""]

    def _query_one_account(acct_nm: str) -> tuple[
        str,
        subprocess.CompletedProcess[str] | None,
        subprocess.CompletedProcess[str] | None,
        Exception | None,
        Exception | None,
        dict[str, dict[str, Any]],
    ]:
        ru: subprocess.CompletedProcess[str] | None = None
        rs: subprocess.CompletedProcess[str] | None = None
        u_exc: Exception | None = None
        s_exc: Exception | None = None
        cmd_u, env_u = cb.colab_exec_spec("usage", account=acct_nm)
        cmd_s, env_s = cb.colab_exec_spec("sessions", account=acct_nm)
        if not acct_nm and not reg_accts:
            cmd_u = colab_cmd("usage")
            cmd_s = colab_cmd("sessions")
        try:
            ru = subprocess.run(cmd_u, env=env_u, capture_output=True, text=True, timeout=15)
        except Exception as exc:
            u_exc = exc
        try:
            rs = subprocess.run(cmd_s, env=env_s, capture_output=True, text=True, timeout=15)
        except Exception as exc:
            s_exc = exc
        acct_sf = cb.sessions_path(account=acct_nm) if acct_nm else sessions_file
        local_meta_one = read_local_sessions_meta(acct_sf)
        return acct_nm, ru, rs, u_exc, s_exc, local_meta_one

    if len(acct_targets) == 1:
        raw_results = [_query_one_account(acct_targets[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(acct_targets))) as pool:
            raw_results = list(pool.map(_query_one_account, acct_targets))

    born_cache = dict(known_born or {})

    # Index shared board records by endpoint to resolve peer `[?]` sessions into real names
    endpoint_map: dict[str, tuple[str, str]] = {}
    for rec in snap.active_tasks.values():
        ep = str(rec.get("endpoint") or "").strip()
        if ep and rec.get("session") and rec.get("owner"):
            endpoint_map[ep] = (str(rec["session"]), str(rec["owner"]))
    for off in snap.offers.values():
        ep = str(off.get("endpoint") or "").strip()
        if ep and off.get("session") and off.get("owner"):
            endpoint_map.setdefault(ep, (str(off["session"]), str(off["owner"])))

    need_born_lookup: list[tuple[LiveSession, str, str]] = []
    errors: list[str] = []
    any_bal = False
    sum_bal = 0.0
    sum_rate = 0.0
    sum_act = 0
    sum_cap = 0

    for acct_nm, ru, rs, usage_exc, sess_exc, local_meta in raw_results:
        acct_spec = reg_accts.get(acct_nm, {}) if acct_nm else {}
        acct_cap = int(acct_spec.get("max_active", 2)) if acct_spec else 0
        sum_cap += acct_cap
        acct_info: dict[str, Any] = {
            "name": acct_nm,
            "email": str(acct_spec.get("email") or ""),
            "balance": None,
            "usage_rate": 0.0,
            "active_count": 0,
            "max_active": acct_cap or 2,
            "error": "",
        }
        # 1. colab usage
        if usage_exc is not None:
            acct_info["error"] = f"usage: {usage_exc}"
            errors.append(f"{acct_nm or 'colab'} usage: {usage_exc}")
        elif ru is not None and ru.returncode == 0:
            for line in ru.stdout.splitlines():
                if m := re.search(r"Current balance:\s*([0-9.]+)", line):
                    bval = float(m.group(1))
                    acct_info["balance"] = bval
                    sum_bal += bval
                    any_bal = True
                elif m := re.search(r"Usage rate:\s*([0-9.]+)/hr", line):
                    rval = float(m.group(1))
                    acct_info["usage_rate"] = rval
                    sum_rate += rval
                elif m := re.search(r"Active assignments:\s*(\d+)", line):
                    aval = int(m.group(1))
                    acct_info["active_count"] = aval
                    sum_act += aval
        elif ru is not None:
            e_msg = _extract_cli_error(ru.stderr, ru.stdout, "colab usage failed")
            acct_info["error"] = e_msg
            errors.append(f"{acct_nm + ': ' if acct_nm else ''}{e_msg}")

        # 2. colab sessions
        if sess_exc is not None:
            if not acct_info["error"]:
                acct_info["error"] = f"sessions: {sess_exc}"
            errors.append(f"{acct_nm or 'colab'} sessions: {sess_exc}")
        elif rs is not None and rs.returncode != 0:
            e_msg = _extract_cli_error(rs.stderr, rs.stdout, "colab sessions failed")
            if not acct_info["error"]:
                acct_info["error"] = e_msg
            errors.append(f"{acct_nm + ': ' if acct_nm else ''}{e_msg}")
        elif rs is not None:
            snap.sessions_ok = True
            for line in rs.stdout.splitlines():
                m = SESSION_LINE_RE.match(line.strip())
                if not m:
                    continue
                name, endpoint, hw, shape, variant = (g.strip() for g in m.groups())
                orig_local_name = name if name != "?" else ""
                is_local = bool(orig_local_name)
                is_unk = not is_local
                owner = infer_owner(name)
                if endpoint and endpoint in endpoint_map:
                    mapped_sess, mapped_owner = endpoint_map[endpoint]
                    if not is_local:
                        name, owner, is_unk = mapped_sess, mapped_owner, False
                    elif mapped_owner != owner:
                        # Endpoint was handed off to a teammate; show new owner as PEER (non-probeable for old owner)
                        name, owner, is_local, is_unk = mapped_sess, mapped_owner, False, False
                # Prefer explicit owner from board.json if session is tracked there
                for rec in snap.active_tasks.values():
                    if (rec.get("session") == name or (endpoint and rec.get("endpoint") == endpoint)) and rec.get("owner"):
                        owner = rec["owner"]
                        break
                for off in snap.offers.values():
                    if (off.get("session") == name or (endpoint and off.get("endpoint") == endpoint)) and off.get("owner"):
                        owner = off["owner"]
                        break
                meta = local_meta.get(name, {}) if is_local else {}
                hint = str(meta.get("running") or "")
                born_ts = float(
                    (born_cache.get(endpoint) if endpoint else 0.0)
                    or (0.0 if endpoint else born_cache.get(name, 0.0))
                    or 0.0
                )
                ls_obj = LiveSession(
                    name=name if not is_unk else endpoint,
                    endpoint=endpoint,
                    hardware=hw,
                    shape=shape,
                    variant=variant,
                    owner=owner,
                    est_cu_hr=est_rate(hw, shape),
                    is_unknown=is_unk,
                    is_local=is_local,
                    running_hint=hint,
                    vm_born_at=born_ts,
                    account=acct_nm,
                )
                snap.sessions.append(ls_obj)
                if born_ts <= 0 and is_local and isinstance(meta, dict):
                    p_url = str(meta.get("url") or "").strip()
                    p_tok = str(meta.get("token") or "").strip()
                    if p_url and p_tok:
                        need_born_lookup.append((ls_obj, p_url, p_tok))
        if acct_nm:
            snap.accounts[acct_nm] = acct_info

    if not req_acct:
        for alias, gt in sorted(cb.load_gcp_targets(enabled_only=True).items()):
            ep = str(gt.get("endpoint") or "")
            owner_nm = infer_owner(alias)
            for rec in snap.active_tasks.values():
                if (rec.get("session") == alias or (ep and rec.get("endpoint") == ep)) and rec.get("owner"):
                    owner_nm = str(rec["owner"])
                    break
            snap.sessions.append(
                LiveSession(
                    name=alias,
                    endpoint=ep,
                    hardware=str(gt.get("gpu") or "G4"),
                    shape="GCP-SPOT" if gt.get("spot", True) else "GCP-ONDEMAND",
                    variant="GCP",
                    owner=owner_nm,
                    est_cu_hr=0.0,
                    is_unknown=False,
                    is_local=True,
                    running_hint=f"~${float(gt.get('hourly_usd') or 0.0):.2f}/hr",
                    vm_born_at=float(gt.get("created_at") or 0.0),
                    account=f"gcp:${float(gt.get('hourly_usd') or 0.0):.2f}",
                )
            )

    if any_bal:
        snap.balance = sum_bal
    snap.usage_rate = sum_rate
    snap.active_count = sum_act
    snap.total_cap = sum_cap
    if errors:
        snap.error = errors[0] if len(errors) == 1 else " | ".join(errors[:2])

    snap.burn_history, snap.today_spend = update_cu_history(
        board_file,
        accounts=snap.accounts,
        total_rate=snap.usage_rate,
        now=snap.fetched_at,
        single_balance=snap.balance,
        colab_log=colab_log,
        account_filter=req_acct,
        persist=bool(any_bal or snap.sessions_ok),
    )

    if need_born_lookup:
        with ThreadPoolExecutor(max_workers=min(4, len(need_born_lookup))) as pool:
            futs = [
                (ls_obj, pool.submit(_rest_fetch_vm_started, p_url, p_tok, timeout_sec=3.5))
                for ls_obj, p_url, p_tok in need_born_lookup
            ]
            for ls_obj, fut in futs:
                try:
                    ts_val = fut.result()
                    if ts_val > 0:
                        ls_obj.vm_born_at = ts_val
                except Exception:
                    pass

    try:
        if snap.sessions_ok:
            live_list = [
                {
                    "name": s.name,
                    "endpoint": s.endpoint,
                    "owner": s.owner,
                    "hardware": s.hardware,
                    "account": s.account,
                    "vm_born_at": s.vm_born_at,
                    "is_unknown": s.is_unknown,
                }
                for s in snap.sessions
            ]
            snap.sync_records = cb.reconcile_sync_cache(
                live_sessions=live_list,
                active_tasks=snap.active_tasks,
                now=snap.fetched_at,
                mark_missing=True,
                cache_path=cache_p,
            )
        else:
            snap.sync_records = cb.read_sync_cache(cache_p)
    except Exception:
        snap.sync_records = cb.read_sync_cache(cache_p)

    if snap.burn_history and snap.usage_rate >= 0:
        snap.burn_history = (snap.burn_history + [snap.usage_rate])[-48:]
    elif snap.usage_rate > 0:
        snap.burn_history = [snap.usage_rate]

    return snap


def read_local_log_tail(session_name: str, task_name: str = "", lines: int = 12) -> tuple[str, list[str]]:
    runs_dir = Path.home() / "colab-runs"
    for cand in [
        runs_dir / f"{session_name}.log",
        runs_dir / f"{task_name}.log" if task_name else None,
    ]:
        if cand and cand.is_file():
            try:
                content = cand.read_text(encoding="utf-8", errors="ignore").splitlines()
                return str(cand), content[-lines:]
            except Exception:
                pass
    return "", []


def _spark_series(vals: list[float]) -> list[float]:
    """Return Sparkline data where empty or all-zero series render as a flat baseline."""
    if not vals or max(vals) <= 0.0:
        return []
    # Anchor flat positive histories at 0.0 so steady 100% GPU/VRAM renders as a full bar rather than flat min
    if min(vals) == max(vals):
        return [0.0] + list(vals)
    return list(vals)


def _build_probe_sh(remote_log: str = "/content/run.log", session: str = "", task_name: str = "") -> str:
    pref_dirs: list[str] = []
    for cand in (session, task_name):
        c = (cand or "").strip()
        if c and "/" not in c and c not in (".", "..") and c not in pref_dirs:
            pref_dirs.append(c)
    pref_globs = " ".join(f"{shlex.quote(f'/content/{d}')}/*.log {shlex.quote(f'/content/{d}')}/logs/*.log" for d in pref_dirs)
    pref_block = (
        f"if [ ! -f \"$LF\" ]; then\n"
        f"  LF=$(ls -t {pref_globs} 2>/dev/null | grep -Ev '/(sglang_|vllm_|launcher_|watch_sync|.*_sync\\.log)' | head -n 1 || true)\n"
        f"fi\n"
        if pref_globs
        else ""
    )
    sync_cands = " ".join(
        f"{shlex.quote(f'/content/{d}/last_sync.json')} {shlex.quote(f'/content/{d}/logs/last_sync.json')}"
        for d in pref_dirs
    )
    synclog_globs = " ".join(
        f"{shlex.quote(f'/content/{d}/logs/watch_sync_last.log')} {shlex.quote(f'/content/{d}/logs/watch_sync.log')} "
        f"{shlex.quote(f'/content/{d}/watch_sync.log')} {shlex.quote(f'/content/{d}/*_sync.log')}"
        for d in pref_dirs
    )
    return f"""
echo "===GPU==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit --format=csv,noheader,nounits 2>/dev/null | head -n 1 || echo "NO_GPU"
echo "===PROCS==="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null | head -n 6 || true
echo "===DISK==="
df -B1 /content 2>/dev/null | tail -n 1 || true
echo "===LOGFILE==="
LF={shlex.quote(remote_log)}
{pref_block}if [ -z "${{LF:-}}" ] || [ ! -f "$LF" ]; then
  LF=$(ls -t /content/*.log /content/*/*.log 2>/dev/null | grep -Ev '/(sglang_|vllm_|launcher_|watch_sync|.*_sync\\.log)' | head -n 1 || true)
fi
if [ -z "${{LF:-}}" ] || [ ! -f "$LF" ]; then
  LF=$(find /content -maxdepth 3 -not -path '*/.*' -not -path '*/__pycache__/*' -name '*.log' -type f -printf '%T@ %p\\n' 2>/dev/null | sort -rn | head -n 1 | cut -d' ' -f2- || true)
fi
echo "${{LF:-NONE}}"
echo "===LOGTAIL==="
[ -n "${{LF:-}}" ] && [ -f "$LF" ] && tail -n 12 "$LF" 2>/dev/null || true
echo "===SYNCJSON==="
SJ=$(ls -t {sync_cands} /content/last_sync.json /content/*/last_sync.json /content/*/logs/last_sync.json 2>/dev/null | head -n 1 || true)
echo "PATH:${{SJ:-NONE}}"
[ -n "${{SJ:-}}" ] && [ -f "$SJ" ] && head -c 4096 "$SJ" 2>/dev/null || true
echo ""
echo "===SYNCLOG==="
SL=$(ls -t {synclog_globs} /content/*_sync.log /content/*/watch_sync.log /content/*/logs/watch_sync_last.log 2>/dev/null | head -n 1 || true)
[ -n "${{SL:-}}" ] && [ -f "$SL" ] && tail -c 4096 "$SL" 2>/dev/null || true
"""


def _run_cmd_pg(
    cmd: list[str],
    timeout_sec: float,
    *,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, bool]:
    """Run subprocess in its own process group and kill the entire group on timeout."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_sec)
        return proc.returncode or 0, out or "", err or "", False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=1.5)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                pass
        return 124, "", "", True


def _resolve_probe_exec(
    *args: str,
    session: str,
    account: str = "",
) -> tuple[list[str], dict[str, str] | None]:
    gt = cb.resolve_gcp_target(session)
    if gt is not None and len(args) >= 4 and args[0] == "ssh" and args[3] == "--":
        remote_cmd = " ".join(shlex.quote(a) for a in args[4:])
        return cb.build_gcp_ssh_cmd(gt, remote_cmd), os.environ.copy()
    acct = (account or "").strip().lower()
    if not acct and cb.load_accounts():
        acct = cb.resolve_session_account(session)
    if acct:
        return cb.colab_exec_spec(*args, account=acct)
    return colab_cmd(*args), None


def _run_exec_probe(
    session: str,
    probe_sh: str,
    timeout_sec: float = 22.0,
    *,
    account: str = "",
) -> tuple[int, str, str]:
    """Fallback telemetry probe over Jupyter kernel (`colab exec`) with process-group hard timeout."""
    py_body = (
        "import subprocess, sys\n"
        f"r = subprocess.run(['bash', '-lc', {probe_sh!r}], capture_output=True, text=True)\n"
        "if r.stdout:\n"
        "    _ = sys.stdout.write(r.stdout)\n"
        "if r.stderr:\n"
        "    _ = sys.stderr.write(r.stderr)\n"
        "sys.stdout.flush()\n"
    )
    tmp_file: Path | None = None
    try:
        tf = tempfile.NamedTemporaryFile("w", suffix=".py", prefix="colab-tui-probe-", delete=False, encoding="utf-8")
        tf.write(py_body)
        tf.flush()
        tf.close()
        tmp_file = Path(tf.name)
        cmd, env = _resolve_probe_exec(
            "exec", "-s", session, "--timeout", str(int(timeout_sec)), "-f", str(tmp_file),
            session=session,
            account=account,
        )
        rc, out, err, timed_out = (
            _run_cmd_pg(cmd, timeout_sec=timeout_sec + 5.0, env=env)
            if env is not None
            else _run_cmd_pg(cmd, timeout_sec=timeout_sec + 5.0)
        )
        if timed_out:
            return 124, "", f"exec fallback timeout ({int(timeout_sec)}s)"
        return rc, out, err
    except Exception as exc:
        return 1, "", str(exc)
    finally:
        if tmp_file is not None:
            try:
                tmp_file.unlink(missing_ok=True)
            except OSError:
                pass


def _parse_probe_stdout(tel: GpuTelemetry, stdout: str) -> bool:
    sections: dict[str, list[str]] = {}
    cur = ""
    for raw_line in stdout.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if line.startswith("===") and line.endswith("==="):
            cur = line.strip("=")
            sections[cur] = []
        elif cur:
            sections[cur].append(line)

    if "GPU" not in sections:
        return False

    gpu_lines = sections.get("GPU", [])
    if gpu_lines and gpu_lines[0].strip() != "NO_GPU":
        parts = [p.strip() for p in gpu_lines[0].split(",")]
        if len(parts) >= 7:
            tel.gpu_name = parts[0]
            tel.gpu_util = _safe_float(parts[1])
            tel.vram_used_mib = _safe_float(parts[2])
            tel.vram_total_mib = _safe_float(parts[3])
            tel.temp_c = _safe_float(parts[4])
            tel.power_w = _safe_float(parts[5])
            tel.power_cap_w = _safe_float(parts[6])

    for pl in sections.get("PROCS", []):
        parts = [p.strip() for p in pl.split(",")]
        if len(parts) >= 3:
            tel.gpu_procs.append((parts[0], Path(parts[1]).name, f"{parts[2]} MiB"))

    disk_lines = sections.get("DISK", [])
    if disk_lines:
        cols = disk_lines[0].split()
        if len(cols) >= 5:
            try:
                total_b = float(cols[1])
                used_b = float(cols[2])
                tel.disk_total_gb = total_b / (1024**3)
                tel.disk_used_gb = used_b / (1024**3)
                tel.disk_pct = (used_b / total_b * 100.0) if total_b > 0 else 0.0
            except ValueError:
                pass

    lf_lines = sections.get("LOGFILE", [])
    if lf_lines and lf_lines[0].strip() not in ("", "NONE"):
        tel.log_source = lf_lines[0].strip()
    tel.log_tail = _collapse_cr_lines("\n".join(sections.get("LOGTAIL", [])), max_lines=12, max_chars=140)
    sj_lines = sections.get("SYNCJSON", [])
    sl_lines = sections.get("SYNCLOG", [])
    sj_path = ""
    sj_body = ""
    if sj_lines:
        if sj_lines[0].startswith("PATH:"):
            p = sj_lines[0][5:].strip()
            sj_path = "" if p in ("", "NONE") else p
            sj_body = "\n".join(sj_lines[1:]).strip()
        else:
            sj_body = "\n".join(sj_lines).strip()
    sl_body = "\n".join(sl_lines).strip()
    try:
        tel.sync = _build_sync_telemetry(sj_body, sl_body, status_path=sj_path, checked_vm=True)
    except Exception as exc:
        tel.sync = SyncTelemetry(status="err", rc=1, detail=str(exc)[:100], status_path=sj_path)
    tel.status = "ok"
    return True


def _probe_via_ssh(
    tel: GpuTelemetry,
    session: str,
    probe_sh: str,
    *,
    allow_exec_fallback: bool,
    account: str = "",
) -> GpuTelemetry:
    try:
        cmd, env = _resolve_probe_exec(
            "ssh", "-s", session, "--", "bash", "-lc", probe_sh,
            session=session,
            account=account,
        )
        rc, stdout, stderr, timed_out = (
            _run_cmd_pg(cmd, timeout_sec=20.0, env=env)
            if env is not None
            else _run_cmd_pg(cmd, timeout_sec=20.0)
        )
    except Exception as exc:
        tel.status = "error"
        tel.message = str(exc)
        return tel

    if timed_out:
        tel.status = "error"
        tel.message = "SSH probe timeout (20s)"
        return tel

    combined = (stderr or "") + "\n" + (stdout or "")
    if rc != 0:
        if "429" in combined or "already-active-session" in combined:
            if allow_exec_fallback:
                rc_ex, out_ex, err_ex = _run_exec_probe(session, probe_sh, account=account)
                if rc_ex == 0 and _parse_probe_stdout(tel, out_ex):
                    tel.via = "exec"
                    tel.message = "SSH busy (429) — via Jupyter exec"
                    tel.probed_at = time.time()
                    return tel
                reason = _extract_cli_error(err_ex, out_ex, f"exit {rc_ex}")
                tel.status = "busy_429"
                tel.message = f"SSH busy (429); exec fallback failed ({reason[:60]})"
                return tel
            tel.status = "busy_429"
            tel.message = "SSH tunnel busy (429) — skipped safely"
        else:
            last = _extract_cli_error(stderr, stdout, f"exit {rc}")
            tel.status = "error"
            tel.message = last[:120]
        return tel

    if not _parse_probe_stdout(tel, stdout):
        tel.status = "error"
        tel.message = "Malformed SSH probe output"
    else:
        tel.via = "ssh"
    return tel


def _strip_xssi(raw: str) -> str:
    s = raw.lstrip()
    if s.startswith(")]}'"):
        nl = s.find("\n")
        return s[nl + 1 :] if nl >= 0 else s[4:]
    return s


_REST_POOL_LOCK = threading.Lock()
_REST_POOL: dict[tuple[int, str, str], tuple[http.client.HTTPConnection, float]] = {}
_REST_POOL_TTL_SEC = 45.0
_REST_POOL_MAX = 24


def _rest_get(
    proxy_url: str,
    proxy_token: str,
    path: str,
    *,
    timeout_sec: float = 8.0,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    headers = {
        "X-Colab-Runtime-Proxy-Token": proxy_token,
        "X-Colab-Client-Agent": "colab-cli",
        "Connection": "keep-alive",
    }
    if extra_headers:
        headers.update(extra_headers)
    parsed = urllib.parse.urlparse(proxy_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        req = urllib.request.Request(f"{proxy_url.rstrip('/')}{path}", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")

    rel_path = path if path.startswith("/") else f"/{path}"
    full_path = f"{parsed.path.rstrip('/')}{rel_path}" or "/"
    key = (threading.get_ident(), parsed.scheme, parsed.netloc)

    for attempt in range(2):
        conn: http.client.HTTPConnection | None = None
        reused = False
        now_m = time.monotonic()
        with _REST_POOL_LOCK:
            # Prune expired entries opportunistically
            expired = [k for k, (_c, ts) in _REST_POOL.items() if now_m - ts > _REST_POOL_TTL_SEC]
            for ek in expired:
                old_c, _ = _REST_POOL.pop(ek)
                try:
                    old_c.close()
                except Exception:
                    pass
            entry = _REST_POOL.pop(key, None)
            if entry is not None:
                conn, _ = entry
                reused = True

        if conn is None:
            cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
            conn = cls(parsed.netloc, timeout=timeout_sec)
        else:
            conn.timeout = timeout_sec
            if conn.sock is not None:
                try:
                    conn.sock.settimeout(timeout_sec)
                except OSError:
                    pass

        try:
            conn.request("GET", full_path, headers=headers)
            resp = conn.getresponse()
            raw_bytes = resp.read()
            status = int(resp.status)
            enc = (resp.getheader("Content-Encoding") or "").lower()
            will_close = resp.will_close or (resp.getheader("Connection") or "").lower() == "close"
        except (http.client.HTTPException, OSError, TimeoutError, ValueError):
            try:
                conn.close()
            except Exception:
                pass
            if reused and attempt == 0:
                continue
            raise

        if will_close:
            try:
                conn.close()
            except Exception:
                pass
        else:
            with _REST_POOL_LOCK:
                if len(_REST_POOL) >= _REST_POOL_MAX:
                    oldest_k = min(_REST_POOL, key=lambda k: _REST_POOL[k][1])
                    old_c, _ = _REST_POOL.pop(oldest_k)
                    try:
                        old_c.close()
                    except Exception:
                        pass
                _REST_POOL[key] = (conn, time.monotonic())

        if enc == "gzip":
            try:
                raw_bytes = gzip.decompress(raw_bytes)
            except OSError:
                pass
        return status, raw_bytes.decode("utf-8", errors="replace")

    raise RuntimeError("REST request failed after keep-alive reconnect")


def _safe_rest_get(
    proxy_url: str,
    proxy_token: str,
    path: str,
    *,
    timeout_sec: float = 8.0,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    try:
        return _rest_get(proxy_url, proxy_token, path, timeout_sec=timeout_sec, extra_headers=extra_headers)
    except Exception:
        return 0, ""


def _parse_utc_ts(raw: str) -> float:
    s = (raw or "").strip()
    if not s:
        return 0.0
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return 0.0


def _fmt_utc_iso(ts: float) -> str:
    if ts <= 0:
        return ""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rest_fetch_vm_started(proxy_url: str, proxy_token: str, *, timeout_sec: float = 2.5) -> float:
    """Query Jupyter `/api/status` (`started` field) for exact VM container uptime."""
    if not proxy_url or not proxy_token:
        return 0.0
    try:
        st, body = _rest_get(proxy_url, proxy_token, "/api/status", timeout_sec=timeout_sec)
        if st != 200 or not body:
            return 0.0
        data = json.loads(_strip_xssi(body))
        if isinstance(data, dict) and data.get("started"):
            return _parse_utc_ts(str(data["started"]))
    except Exception:
        pass
    return 0.0


def _pick_best_log(logs: list[tuple[str, str]]) -> str:
    """Pick newest primary job log (preferring non-server/non-sync logs when fresh within 2h of newest)."""
    if not logs:
        return ""
    ordered = sorted(logs, key=lambda x: x[0], reverse=True)
    newest_mt, newest_path = ordered[0]
    aux_prefixes = ("sglang_", "vllm_", "launcher_", "watch_sync")

    def _is_aux(path: str) -> bool:
        base = path.rsplit("/", 1)[-1].lower()
        return base.startswith(aux_prefixes) or base.endswith("_sync.log")

    if not _is_aux(newest_path):
        return newest_path

    newest_ts = _parse_utc_ts(newest_mt)
    for mt, path in ordered[1:]:
        if _is_aux(path):
            continue
        p_ts = _parse_utc_ts(mt)
        if newest_ts <= 0 or p_ts <= 0 or (newest_ts - p_ts) <= 7200.0:
            return path
    return newest_path


def _is_sync_log_name(name: str) -> bool:
    low = name.lower()
    return low in ("watch_sync.log", "watch_sync_last.log") or low.endswith("_sync.log")


def _extract_sync_log_info(text: str) -> dict[str, Any]:
    """Extract dst URI, fallback timestamp/rc, and transfer/error detail from watch_sync log output."""
    info: dict[str, Any] = {}
    if not text:
        return info
    clean_lines = [ln.strip() for ln in text.replace("\r", "\n").splitlines() if ln.strip()]
    if not clean_lines:
        return info

    # Extract cloud destination URI if present in log lines
    for ln in reversed(clean_lines):
        m_uri = re.search(r"((?:hf://buckets/|gs://|s3://)\S+)", ln)
        if m_uri:
            info["dst"] = m_uri.group(1).rstrip(".,;)]\"'")
            break

    # Extract fallback status/timestamp lines from either `[WATCH] <utc> sync rc=0` or `SYNC_OK` / `SYNC_ERR`
    for ln in reversed(clean_lines):
        if m := re.search(r"\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\]\s+SYNC_(OK|ERR)\b(.*)$", ln):
            ts_u, kind, rest = m.group(1), m.group(2), m.group(3)
            ts_ep = _parse_utc_ts(ts_u)
            info["last_attempt_utc"] = ts_u
            info["last_attempt_at"] = ts_ep
            info["ok"] = kind == "OK"
            if m_c := re.search(r"cycle=(\d+)", rest):
                info["cycle"] = _safe_int(m_c.group(1))
            if m_e := re.search(r"elapsed=(\d+)s", rest):
                info["elapsed_sec"] = _safe_int(m_e.group(1))
            if m_r := re.search(r"rc=(\d+)", rest):
                info["rc"] = _safe_int(m_r.group(1))
            if kind == "OK":
                info["last_ok_utc"] = ts_u
                info["last_ok_at"] = ts_ep
            break
        if m := re.search(r"\[WATCH\]\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+sync\s+rc=(\d+)", ln):
            ts_u, rc_i = m.group(1), _safe_int(m.group(2))
            ts_ep = _parse_utc_ts(ts_u)
            info["last_attempt_utc"] = ts_u
            info["last_attempt_at"] = ts_ep
            info["rc"] = rc_i
            info["ok"] = rc_i == 0
            if rc_i == 0:
                info["last_ok_utc"] = ts_u
                info["last_ok_at"] = ts_ep
            break

    # Extract human-readable last transfer summary (files/bytes/completion or error line)
    err_pick = ""
    size_pick = ""
    comp_pick = ""
    for ln in reversed(clean_lines):
        if not err_pick and re.search(r"(SYNC_ERR|error|failed|401|403|denied|traceback|exception|not found)", ln, re.I):
            err_pick = ln
        if re.match(r"^\[?\s*\d+%\s*\|?", ln) or ln.startswith("[WATCH] "):
            continue
        if not size_pick and re.search(r"(\[\+\s*\d+\s*files?\]|\d+(?:\.\d+)?\s*(?:[KMGT]i?B|files?)|uploaded|copied)", ln, re.I):
            size_pick = ln
        if not comp_pick and "sync completed" in ln.lower():
            comp_pick = ln
    if info.get("ok") is False and err_pick:
        info["detail"] = re.sub(r"\s+", " ", err_pick)[:120]
    else:
        chosen = size_pick or comp_pick or err_pick
        if chosen:
            info["detail"] = re.sub(r"\s+", " ", chosen)[:120]
    return info


def _build_sync_telemetry(
    json_body: str,
    log_body: str = "",
    *,
    status_path: str = "",
    checked_vm: bool = False,
) -> SyncTelemetry | None:
    """Normalize colab-sync watch-sync JSON and custom last_sync.json formats into SyncTelemetry."""
    d: dict[str, Any] = {}
    if json_body and json_body.strip():
        try:
            parsed = json.loads(_strip_xssi(json_body))
            if isinstance(parsed, dict):
                d = parsed
        except Exception:
            d = {}

    log_info = _extract_sync_log_info(log_body)
    if not d and not log_info:
        return SyncTelemetry(status="none", status_path=status_path) if checked_vm else None

    if d:
        ok_raw = d.get("ok")
        rc = _safe_int(d.get("rc"), 0 if ok_raw else 1) if d.get("rc") is not None else (0 if ok_raw else 1)
        ok_flag = bool(ok_raw) if "ok" in d else (rc == 0)
        attempt_utc = str(d.get("last_attempt_utc") or d.get("utc") or d.get("timestamp") or "").strip()
        raw_ts = d.get("ts")
        ts_epoch = _parse_epoch_or_iso(raw_ts)
        attempt_at = _parse_utc_ts(attempt_utc) or ts_epoch
        if not attempt_utc:
            if isinstance(raw_ts, str) and _parse_utc_ts(raw_ts) > 0:
                attempt_utc = raw_ts.strip()
            elif attempt_at > 0:
                attempt_utc = _fmt_utc_iso(attempt_at)

        ok_at = _parse_epoch_or_iso(d.get("last_ok_epoch"))
        ok_utc = str(d.get("last_ok_utc") or "").strip()
        if ok_at <= 0 and ok_utc:
            ok_at = _parse_utc_ts(ok_utc)
        if ok_flag and ok_at <= 0:
            ok_at = ts_epoch or attempt_at
            ok_utc = ok_utc or str(d.get("utc") or "").strip() or attempt_utc or _fmt_utc_iso(ok_at)
        if not ok_utc and ok_at > 0:
            ok_utc = _fmt_utc_iso(ok_at)

        if ok_flag:
            st_name = "ok"
        elif rc == 0 and ok_at <= 0:
            st_name = "wait_src"
        else:
            st_name = "err"

        stage_s = str(d.get("stage") or "").strip()
        detail = (
            str(d.get("detail") or "").strip()
            or str(log_info.get("detail") or "").strip()
            or (f"stage={stage_s}" if stage_s else "")
        )
        return SyncTelemetry(
            status=st_name,
            rc=rc,
            cycle=_safe_int(d.get("cycle"), _safe_int(log_info.get("cycle"))),
            elapsed_sec=_safe_int(d.get("elapsed_sec"), _safe_int(log_info.get("elapsed_sec"))),
            last_attempt_at=attempt_at,
            last_attempt_utc=attempt_utc,
            last_ok_at=ok_at,
            last_ok_utc=ok_utc,
            src=str(d.get("src") or ""),
            dst=str(d.get("dst") or "") or str(log_info.get("dst") or ""),
            detail=detail[:120],
            status_path=status_path,
            every_min=_safe_float(d.get("every_min"), 0.0),
            final=bool(d.get("final", False)),
        )

    ok_flag = bool(log_info.get("ok"))
    rc_fallback = _safe_int(log_info.get("rc"), 0)
    return SyncTelemetry(
        status="ok" if ok_flag else ("err" if rc_fallback != 0 else "armed"),
        rc=rc_fallback,
        cycle=_safe_int(log_info.get("cycle"), 0),
        elapsed_sec=_safe_int(log_info.get("elapsed_sec"), 0),
        last_attempt_at=_safe_float(log_info.get("last_attempt_at"), 0.0),
        last_attempt_utc=str(log_info.get("last_attempt_utc") or ""),
        last_ok_at=_safe_float(log_info.get("last_ok_at"), 0.0),
        last_ok_utc=str(log_info.get("last_ok_utc") or ""),
        dst=str(log_info.get("dst") or ""),
        detail=str(log_info.get("detail") or "")[:120],
        status_path=status_path,
    )


def _rest_fetch_log_and_sync(
    proxy_url: str,
    proxy_token: str,
    remote_log: str,
    session: str,
    task_name: str,
    *,
    lines: int = 12,
    timeout_sec: float = 8.0,
    fetch_log: bool = True,
) -> tuple[str, list[str], SyncTelemetry | None]:
    """Single-pass REST scan discovering primary job log AND HF sync status (`last_sync.json` / `watch_sync*.log`)."""
    chosen_rel = ""
    clean_remote = (remote_log or "").strip() if fetch_log else ""
    if clean_remote and clean_remote != "/content/run.log":
        rel = clean_remote.lstrip("/")
        st, body = _safe_rest_get(
            proxy_url, proxy_token, f"/api/contents/{urllib.parse.quote(rel, safe='/')}?content=0", timeout_sec=timeout_sec
        )
        if st == 200:
            try:
                if json.loads(_strip_xssi(body)).get("type") == "file":
                    chosen_rel = rel
            except Exception:
                pass

    checked_dirs: set[str] = set()
    dir_listed = False
    pref_logs: list[tuple[str, str]] = []
    sync_jsons: list[tuple[str, str]] = []
    sync_logs: list[tuple[str, str]] = []

    def _collect_item(it: dict[str, Any]) -> None:
        if it.get("type") != "file":
            return
        nm = str(it.get("name") or "")
        pth = str(it.get("path") or "")
        mt = str(it.get("last_modified") or "")
        if not pth:
            return
        if nm == "last_sync.json":
            sync_jsons.append((mt, pth))
        elif nm.endswith(".log"):
            pref_logs.append((mt, pth))
            if _is_sync_log_name(nm):
                sync_logs.append((mt, pth))

    for cand in (session, task_name):
        c = (cand or "").strip()
        if not c or "/" in c or c in (".", "..") or c in checked_dirs:
            continue
        checked_dirs.add(c)
        qp = urllib.parse.quote(f"content/{c}", safe="/")
        st, body = _safe_rest_get(proxy_url, proxy_token, f"/api/contents/{qp}?content=1", timeout_sec=timeout_sec)
        if st != 200:
            continue
        dir_listed = True
        try:
            entries = json.loads(_strip_xssi(body)).get("content") or []
        except Exception:
            continue
        for it in entries:
            if not isinstance(it, dict):
                continue
            _collect_item(it)
            if it.get("type") == "directory" and str(it.get("name", "")) == "logs":
                qp_logs = urllib.parse.quote(f"content/{c}/logs", safe="/")
                st_l, body_l = _safe_rest_get(
                    proxy_url, proxy_token, f"/api/contents/{qp_logs}?content=1", timeout_sec=timeout_sec
                )
                if st_l == 200:
                    try:
                        for lit in json.loads(_strip_xssi(body_l)).get("content") or []:
                            if isinstance(lit, dict):
                                _collect_item(lit)
                    except Exception:
                        pass

    if fetch_log and not chosen_rel and pref_logs:
        chosen_rel = _pick_best_log(pref_logs)

    if (fetch_log and not chosen_rel) or (not sync_jsons and not sync_logs):
        st, body = _safe_rest_get(proxy_url, proxy_token, "/api/contents/content?content=1", timeout_sec=timeout_sec)
        if st == 200:
            dir_listed = True
            try:
                entries = json.loads(_strip_xssi(body)).get("content") or []
            except Exception:
                entries = []
            for it in entries:
                if not isinstance(it, dict):
                    continue
                nm = str(it.get("name") or "")
                pth = str(it.get("path") or "")
                mt = str(it.get("last_modified") or "")
                if it.get("type") == "file" and nm == "last_sync.json":
                    sync_jsons.append((mt, pth))
                elif fetch_log and not chosen_rel and it.get("type") == "file" and pth == "content/run.log":
                    chosen_rel = "content/run.log"

            if (fetch_log and not chosen_rel) or (not sync_jsons and not sync_logs):
                all_logs: list[tuple[str, str]] = []
                subdirs: list[tuple[str, str]] = []
                for it in entries:
                    if not isinstance(it, dict):
                        continue
                    name = str(it.get("name") or "")
                    path = str(it.get("path") or "")
                    mtime = str(it.get("last_modified") or "")
                    if it.get("type") == "file" and name.endswith(".log"):
                        all_logs.append((mtime, path))
                        if _is_sync_log_name(name):
                            sync_logs.append((mtime, path))
                    elif (
                        it.get("type") == "directory"
                        and name
                        and not name.startswith(".")
                        and name not in ("sample_data", "__pycache__")
                        and name not in checked_dirs
                    ):
                        subdirs.append((mtime, path))
                subdirs.sort(key=lambda x: x[0], reverse=True)
                for _mt, spath in subdirs[:6]:
                    qp = urllib.parse.quote(spath, safe="/")
                    st2, b2 = _safe_rest_get(proxy_url, proxy_token, f"/api/contents/{qp}?content=1", timeout_sec=timeout_sec)
                    if st2 != 200:
                        continue
                    try:
                        sub_items = json.loads(_strip_xssi(b2)).get("content") or []
                    except Exception:
                        continue
                    for sit in sub_items:
                        if not isinstance(sit, dict):
                            continue
                        snm = str(sit.get("name") or "")
                        spth = str(sit.get("path") or "")
                        smt = str(sit.get("last_modified") or "")
                        if sit.get("type") == "file" and snm.endswith(".log"):
                            all_logs.append((smt, spth))
                            if _is_sync_log_name(snm):
                                sync_logs.append((smt, spth))
                        elif sit.get("type") == "file" and snm == "last_sync.json":
                            sync_jsons.append((smt, spth))
                if fetch_log and not chosen_rel and all_logs:
                    chosen_rel = _pick_best_log(all_logs)

    src_abs, tail_lines = "", []
    if fetch_log and chosen_rel:
        qp = urllib.parse.quote(chosen_rel.lstrip("/"), safe="/")
        st, text = _safe_rest_get(
            proxy_url,
            proxy_token,
            f"/files/{qp}",
            timeout_sec=timeout_sec,
            extra_headers={"Range": "bytes=-8192"},
        )
        cand_abs = "/" + chosen_rel.lstrip("/")
        if st == 416:
            src_abs = cand_abs
        elif st in (200, 206):
            src_abs = cand_abs
            if st == 206 and "\n" in text and text.count("\n") > lines:
                text = text.split("\n", 1)[1]
            tail_lines = _collapse_cr_lines(text, max_lines=lines, max_chars=140)

    sync_json_body = ""
    sync_status_path = ""
    if sync_jsons:
        sync_jsons.sort(key=lambda x: x[0], reverse=True)
        sj_rel = sync_jsons[0][1]
        sync_status_path = "/" + sj_rel.lstrip("/")
        qp_sj = urllib.parse.quote(sj_rel.lstrip("/"), safe="/")
        st_sj, txt_sj = _safe_rest_get(proxy_url, proxy_token, f"/files/{qp_sj}", timeout_sec=timeout_sec)
        if st_sj in (200, 206):
            sync_json_body = txt_sj

    sync_log_body = ""
    if sync_logs:
        # Read both watch_sync_last.log (transfer bytes detail) and watch_sync.log (timestamps/dst) if present
        ordered_sl = sorted(
            sync_logs,
            key=lambda x: (1 if "last.log" in x[1].lower() else 0, x[0]),
            reverse=True,
        )
        chunks: list[str] = []
        for _mt, sl_rel in ordered_sl[:2]:
            qp_sl = urllib.parse.quote(sl_rel.lstrip("/"), safe="/")
            st_sl, txt_sl = _safe_rest_get(
                proxy_url,
                proxy_token,
                f"/files/{qp_sl}",
                timeout_sec=timeout_sec,
                extra_headers={"Range": "bytes=-4096"},
            )
            if st_sl in (200, 206) and txt_sl.strip():
                chunks.append(txt_sl)
        sync_log_body = "\n".join(chunks)

    sync_tel: SyncTelemetry | None = None
    try:
        sync_tel = _build_sync_telemetry(
            sync_json_body,
            sync_log_body,
            status_path=sync_status_path,
            checked_vm=dir_listed,
        )
    except Exception as exc:
        sync_tel = SyncTelemetry(status="err", rc=1, detail=str(exc)[:100], status_path=sync_status_path)
    return src_abs, tail_lines, sync_tel


def probe_session_sync_rest(
    session: str,
    *,
    task_name: str = "",
    known_status_path: str = "",
    sessions_file: Path | None = None,
    account: str = "",
    timeout_sec: float = 5.0,
) -> SyncTelemetry | None:
    """Lightweight pure-HTTP HF sync probe for one live session (1 GET fast path, dir-scan fallback)."""
    acct = (account or "").strip().lower()
    if sessions_file is None and not acct and cb.load_accounts():
        acct = cb.resolve_session_account(session)
    if sessions_file is not None:
        sf = sessions_file
    elif acct:
        sf = cb.sessions_path(account=acct)
    else:
        sf = Path(
            os.environ.get("COLAB_SESSIONS_FILE", str(Path.home() / ".config/colab-cli/sessions.json"))
        ).expanduser()
    meta = read_local_sessions_meta(sf).get(session)
    if not isinstance(meta, dict):
        return None
    proxy_url = str(meta.get("url") or "").strip()
    proxy_token = str(meta.get("token") or "").strip()
    if not proxy_url or not proxy_token:
        return None

    fast_cands: list[str] = []
    if known_status_path and known_status_path.strip().startswith("/"):
        fast_cands.append(known_status_path.strip())
    for seg in (task_name, session):
        c = (seg or "").strip()
        if c and "/" not in c and c not in (".", ".."):
            p = f"/content/{c}/last_sync.json"
            if p not in fast_cands:
                fast_cands.append(p)

    for cand_abs in fast_cands:
        rel = cand_abs.lstrip("/")
        qp = urllib.parse.quote(rel, safe="/")
        st, txt = _safe_rest_get(proxy_url, proxy_token, f"/files/{qp}", timeout_sec=timeout_sec)
        if st in (0, 401, 403):
            return None
        if st in (200, 206) and txt.strip():
            tel = _build_sync_telemetry(txt, "", status_path="/" + rel, checked_vm=True)
            if tel is not None and tel.status != "none":
                return tel

    _src, _tail, sync_tel = _rest_fetch_log_and_sync(
        proxy_url,
        proxy_token,
        "",
        session,
        task_name,
        lines=1,
        timeout_sec=timeout_sec,
        fetch_log=False,
    )
    return sync_tel


def _probe_via_rest(
    tel: GpuTelemetry,
    session: str,
    *,
    sessions_file: Path | None = None,
    remote_log: str = "/content/run.log",
    task_name: str = "",
    timeout_sec: float = 10.0,
    account: str = "",
) -> tuple[bool, str]:
    """Fast pure-HTTP telemetry probe using Colab `/api/colab/resources` + `/files` Range tail."""
    acct = (account or "").strip().lower()
    if sessions_file is None and not acct and cb.load_accounts():
        acct = cb.resolve_session_account(session)
    if sessions_file is not None:
        sf = sessions_file
    elif acct:
        sf = cb.sessions_path(account=acct)
    else:
        sf = Path(
            os.environ.get("COLAB_SESSIONS_FILE", str(Path.home() / ".config/colab-cli/sessions.json"))
        ).expanduser()
    meta = read_local_sessions_meta(sf).get(session)
    if not isinstance(meta, dict):
        return False, "session not in sessions.json"
    proxy_url = str(meta.get("url") or "").strip()
    proxy_token = str(meta.get("token") or "").strip()
    if not proxy_url or not proxy_token:
        return False, "missing runtime proxy token"

    try:
        st, body = _rest_get(proxy_url, proxy_token, "/api/colab/resources", timeout_sec=timeout_sec)
    except Exception as exc:
        return False, str(exc)
    if st != 200:
        return False, f"REST HTTP {st}"

    try:
        data = json.loads(_strip_xssi(body))
    except Exception as exc:
        return False, f"invalid resources JSON ({exc})"
    if not isinstance(data, dict):
        return False, "unexpected resources payload"

    gpus = data.get("gpus") or []
    if isinstance(gpus, list) and gpus and isinstance(gpus[0], dict):
        g = gpus[0]
        tel.gpu_name = str(g.get("name") or "").strip()
        try:
            mem_used = float(g.get("memoryUsedBytes") or 0.0)
            mem_total = float(g.get("memoryTotalBytes") or 0.0)
            tel.vram_used_mib = mem_used / (1024**2)
            tel.vram_total_mib = mem_total / (1024**2)
        except (TypeError, ValueError):
            pass
        raw_util = g.get("gpuUtilization")
        if raw_util is not None:
            try:
                u = float(raw_util)
                tel.gpu_util = max(0.0, min(100.0, u * 100.0 if u <= 1.0 else u))
            except (TypeError, ValueError):
                pass

    mem = data.get("memory") or {}
    if isinstance(mem, dict):
        try:
            total_b = float(mem.get("totalBytes") or 0.0)
            free_b = float(mem.get("freeBytes") or 0.0)
            if total_b > 0:
                used_b = max(0.0, total_b - free_b)
                tel.ram_total_gb = total_b / (1024**3)
                tel.ram_used_gb = used_b / (1024**3)
                tel.ram_pct = used_b / total_b * 100.0
        except (TypeError, ValueError):
            pass

    disks = data.get("disks") or []
    if isinstance(disks, list):
        chosen_fs: dict[str, Any] | None = None
        for d in disks:
            fs = d.get("filesystem") if isinstance(d, dict) else None
            if isinstance(fs, dict) and float(fs.get("totalBytes") or 0.0) > 0:
                if fs.get("label") == "kernel":
                    chosen_fs = fs
                    break
                if chosen_fs is None:
                    chosen_fs = fs
        if chosen_fs is not None:
            try:
                total_b = float(chosen_fs.get("totalBytes") or 0.0)
                used_b = float(chosen_fs.get("usedBytes") or 0.0)
                if total_b > 0:
                    tel.disk_total_gb = total_b / (1024**3)
                    tel.disk_used_gb = used_b / (1024**3)
                    tel.disk_pct = used_b / total_b * 100.0
            except (TypeError, ValueError):
                pass

    try:
        tel.vm_born_at = _rest_fetch_vm_started(proxy_url, proxy_token, timeout_sec=min(timeout_sec, 4.5))
    except Exception:
        pass

    try:
        src, tail, sync_tel = _rest_fetch_log_and_sync(
            proxy_url,
            proxy_token,
            remote_log,
            session,
            task_name,
            timeout_sec=min(timeout_sec, 8.0),
        )
        if src:
            tel.log_source = src
            tel.log_tail = tail
        if sync_tel is not None:
            tel.sync = sync_tel
    except Exception:
        pass

    tel.status = "ok"
    tel.via = "rest"
    tel.probed_at = time.time()
    return True, ""


def probe_session_gpu(
    session: str,
    remote_log: str = "/content/run.log",
    *,
    task_name: str = "",
    probe_via: str = "rest",
    allow_exec_fallback: bool = True,
    sessions_file: Path | None = None,
    account: str = "",
) -> GpuTelemetry:
    """Single lightweight read-only GPU/VRAM/RAM/disk/log probe.

    Modes:
      - rest (default): pure-HTTP `/api/colab/resources` + `/files` Range tail (~1-2s, zero SSH/kernel);
                        automatically falls back to `colab exec` (still zero SSH) if REST fails.
      - exec: Jupyter kernel channel (`colab exec`) only; includes compute PIDs, temp & power, zero SSH.
      - auto: try REST -> `colab exec` -> `colab ssh`.
      - ssh: try `colab ssh` first; fall back to `colab exec` on SSH 429 (when allow_exec_fallback=True).
    """
    tel = GpuTelemetry(session=session, probed_at=time.time())
    probe_sh = _build_probe_sh(remote_log=remote_log, session=session, task_name=task_name)
    if cb.resolve_gcp_target(session) is not None:
        res = _probe_via_ssh(tel, session, probe_sh, allow_exec_fallback=False, account=account)
        if res.via == "ssh":
            res.via = "gcp-ssh"
        return res

    mode = probe_via if probe_via in ("rest", "exec", "auto", "ssh") else "rest"

    acct = (account or "").strip().lower()
    if not acct and sessions_file is None and cb.load_accounts():
        acct = cb.resolve_session_account(session)

    if mode in ("rest", "auto"):
        ok_rest, _rest_err = _probe_via_rest(
            tel,
            session,
            sessions_file=sessions_file,
            remote_log=remote_log,
            task_name=task_name,
            account=acct,
        )
        if ok_rest:
            return tel

    if mode in ("rest", "exec", "auto"):
        rc_ex, out_ex, err_ex = _run_exec_probe(session, probe_sh, account=acct)
        if rc_ex == 0 and _parse_probe_stdout(tel, out_ex):
            tel.via = "exec"
            tel.probed_at = time.time()
            return tel
        if mode == "auto":
            return _probe_via_ssh(tel, session, probe_sh, allow_exec_fallback=False, account=acct)
        reason = _extract_cli_error(err_ex, out_ex, f"exit {rc_ex}")
        tel.status = "error"
        tel.via = "exec"
        tel.message = f"Probe failed ({reason[:80]})"
        return tel

    return _probe_via_ssh(tel, session, probe_sh, allow_exec_fallback=allow_exec_fallback, account=acct)


class SnapshotLoaded(Message):
    def __init__(self, snapshot: BoardSnapshot) -> None:
        super().__init__()
        self.snapshot = snapshot


class TelemetryLoaded(Message):
    def __init__(self, telemetry: GpuTelemetry) -> None:
        super().__init__()
        self.telemetry = telemetry


class SyncSweepLoaded(Message):
    def __init__(self, results: list[tuple[str, SyncTelemetry]]) -> None:
        super().__init__()
        self.results = results


class ColabTopApp(App[None]):
    """btop-style read-only Textual TUI for Colab-Team."""

    TITLE = "Colab-Team dashboard"
    CSS = """
    Screen {
        background: #0f111a;
        color: #c0caf5;
        layout: vertical;
    }

    #top-bar {
        height: auto;
        min-height: 5;
        max-height: 6;
        border: round #4fd6be;
        background: #141724;
        padding: 0 1;
        margin: 0 1;
        border-title-color: #4fd6be;
        border-title-style: bold;
    }

    #top-row {
        height: 2;
        width: 100%;
    }

    #top-metrics {
        width: 1fr;
        height: auto;
        min-height: 3;
    }

    #top-spark-wrap {
        width: 44;
        height: 3;
        padding-left: 1;
    }

    #burn-spark-label {
        height: 1;
        color: #7aa2f7;
    }

    #burn-spark {
        height: 2;
        width: 100%;
    }

    #burn-spark > .sparkline--max-color {
        color: #ff757f;
    }

    #burn-spark > .sparkline--min-color {
        color: #4fd6be;
    }

    #slot-bar {
        height: 1;
        width: 100%;
    }

    #main-split {
        height: 1fr;
        margin: 0 1;
    }

    #left-col {
        width: 56%;
        height: 1fr;
        margin-right: 1;
    }

    #right-col {
        width: 44%;
        height: 1fr;
    }

    #users-box {
        height: 58%;
        border: round #7aa2f7;
        background: #141724;
        padding: 0 1;
        border-title-color: #7aa2f7;
        border-title-style: bold;
    }

    #owner-pills {
        height: 1;
        margin-bottom: 1;
    }

    #sessions-table {
        height: 1fr;
        background: #141724;
    }

    #handoff-box {
        height: 42%;
        border: round #ffc777;
        background: #141724;
        padding: 0 1;
        border-title-color: #ffc777;
        border-title-style: bold;
    }

    #handoff-content {
        height: 1fr;
        overflow-y: auto;
    }

    #telemetry-box {
        height: 1fr;
        border: round #bb9af7;
        background: #141724;
        padding: 0 1;
        border-title-color: #bb9af7;
        border-title-style: bold;
    }

    #tel-header {
        height: auto;
        min-height: 3;
        max-height: 5;
    }

    #tel-sync {
        height: auto;
        min-height: 2;
        max-height: 4;
        border-top: solid #292e42;
    }

    #tel-bars {
        height: 6;
    }

    #tel-spark-row {
        height: 2;
        margin-bottom: 1;
    }

    #vram-spark-col {
        width: 1fr;
        padding-right: 1;
    }

    #gpu-spark-col {
        width: 1fr;
    }

    .mini-label {
        height: 1;
        color: #7dcfff;
    }

    #vram-spark, #gpu-spark {
        height: 1;
    }

    #vram-spark > .sparkline--max-color, #gpu-spark > .sparkline--max-color {
        color: #ff757f;
    }

    #vram-spark > .sparkline--min-color, #gpu-spark > .sparkline--min-color {
        color: #73daca;
    }

    #tel-procs {
        height: auto;
        max-height: 6;
        border-top: solid #292e42;
        padding-top: 0;
    }

    #tel-log-title {
        height: 2;
        color: #7aa2f7;
        border-top: solid #292e42;
    }

    #tel-log {
        height: 1fr;
        background: #0f111a;
        padding: 0 1;
    }

    DataTable > .datatable--header {
        background: #1f2335;
        color: #7aa2f7;
        text-style: bold;
    }

    DataTable > .datatable--cursor {
        background: #283457;
        color: #ffffff;
        text-style: bold;
    }

    Footer {
        background: #1a1b26;
    }
    """

    BINDINGS = [
        Binding("r", "refresh_now", "Refresh"),
        Binding("g", "probe_gpu_now", "Probe GPU"),
        Binding("a", "toggle_auto_gpu", "Auto-GPU"),
        Binding("o", "cycle_owner", "Owner"),
        Binding("m", "toggle_me_only", "Me Only"),
        Binding("b", "toggle_bind", "Pin/Unpin"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        *,
        me_owner: str,
        initial_session: str = "",
        me_only: bool = False,
        refresh_sec: int = 10,
        gpu_interval_sec: int = 60,
        sync_interval_sec: int = 30,
        idle_alert_min: float = 10.0,
        probe_via: str = "rest",
        remote_log: str = "/content/run.log",
        board_file: Path | None = None,
        sessions_file: Path | None = None,
        colab_log: Path | None = None,
        sync_cache_file: Path | None = None,
        initial_snapshot: BoardSnapshot | None = None,
        mock_probe_fn: Any = None,
        mock_sync_probe_fn: Any = None,
        account_filter: str = "",
    ) -> None:
        super().__init__()
        self.me_owner = me_owner
        self.pinned_session = initial_session
        self.selected_session = initial_session
        self.owner_filter: str = me_owner if me_only else "ALL"
        self.account_filter: str = (account_filter or "").strip().lower()
        self.refresh_sec = max(3, refresh_sec)
        self.gpu_interval_sec = max(0, gpu_interval_sec)
        self.sync_interval_sec = max(0, int(sync_interval_sec))
        self.idle_alert_sec = max(0.0, float(idle_alert_min) * 60.0)
        self.auto_gpu = gpu_interval_sec > 0
        self.probe_via = probe_via if probe_via in ("rest", "exec", "auto", "ssh") else "rest"
        self.remote_log = remote_log
        self.board_file = board_file or Path(
            os.environ.get("COLAB_BOARD_FILE", str(Path.home() / ".config/colab-cli/board.json"))
        ).expanduser()
        self.sessions_file = sessions_file or Path(
            os.environ.get("COLAB_SESSIONS_FILE", str(Path.home() / ".config/colab-cli/sessions.json"))
        ).expanduser()
        self.colab_log = colab_log or (Path.home() / ".config/colab-cli/colab.log")
        self.snapshot = initial_snapshot or BoardSnapshot()
        self._skip_live = initial_snapshot is not None
        env_sc = os.environ.get("COLAB_SYNC_CACHE_FILE", "").strip()
        if sync_cache_file is not None:
            self.sync_cache_file: Path | None = sync_cache_file
        elif env_sc:
            self.sync_cache_file = Path(env_sc).expanduser()
        elif board_file is not None or not self._skip_live:
            self.sync_cache_file = cb.sync_cache_path(self.board_file)
        else:
            self.sync_cache_file = None
        if self.sync_cache_file is not None and self._skip_live and not self.snapshot.sync_records:
            self.snapshot.sync_records = cb.read_sync_cache(self.sync_cache_file)
        self._mock_probe_fn = mock_probe_fn
        self._mock_sync_probe_fn = mock_sync_probe_fn

        self.row_session_map: list[tuple[str, str, str]] = []  # (session_name, owner, task_name)
        self.telemetry_cache: dict[str, GpuTelemetry] = {}
        self.gpu_hist: dict[str, deque[float]] = {}
        self.vram_hist: dict[str, deque[float]] = {}
        self.idle_since: dict[str, float] = {}
        self.server_born_cache: dict[str, float] = {}
        self._last_gpu_probe: float = 0.0
        self._last_sync_sweep: float = 0.0
        self._swept_endpoints: dict[str, str] = {}
        self._hover_probe_timer: Any = None
        self._rebuilding_table: bool = False

    def _idle_seconds(self, session: str, now: float | None = None) -> float:
        since = self.idle_since.get(session)
        if since is None:
            return 0.0
        return max(0.0, (now if now is not None else time.time()) - since)

    def compose(self) -> ComposeResult:
        with Horizontal(id="top-bar") as top:
            top.border_title = f"⚡ Colab-Team dashboard  ·  owner: {self.me_owner}  ·  READ-ONLY"
            with Vertical(id="top-metrics"):
                yield Static("Loading Colab account usage...", id="top-stats")
                yield Static("", id="slot-bar")
            with Vertical(id="top-spark-wrap"):
                yield Static("Burn Trend (CU/hr)", id="burn-spark-label")
                yield Sparkline([], id="burn-spark")

        with Horizontal(id="main-split"):
            with Vertical(id="left-col"):
                with Vertical(id="users-box") as ub:
                    ub.border_title = "1 · USERS & SESSIONS  [↑↓ select · o filter · b pin]"
                    yield Static("", id="owner-pills")
                    yield DataTable(id="sessions-table", cursor_type="row", zebra_stripes=True)

                with Vertical(id="handoff-box") as hb:
                    hb.border_title = "2 · HANDOFF OFFERS & WAITING QUEUE  (board.json)"
                    yield Static("", id="handoff-content")

            with Vertical(id="right-col"):
                with Vertical(id="telemetry-box") as tb:
                    tb.border_title = "3 · BOUND SESSION TELEMETRY  [g probe · a auto]"
                    yield Static("", id="tel-header")
                    yield Static("", id="tel-sync")
                    yield Static("", id="tel-bars")
                    with Horizontal(id="tel-spark-row"):
                        with Vertical(id="vram-spark-col"):
                            yield Static("VRAM % history", classes="mini-label")
                            yield Sparkline([], id="vram-spark")
                        with Vertical(id="gpu-spark-col"):
                            yield Static("GPU % history", classes="mini-label")
                            yield Sparkline([], id="gpu-spark")
                    yield Static("", id="tel-procs")
                    yield Static("Recent Log", id="tel-log-title")
                    yield RichLog(id="tel-log", wrap=True, highlight=False, markup=False)

        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#sessions-table", DataTable)
        table.add_columns("Owner", "Task", "GPU", "State", "Up", "Progress", "Sync", "CU/h")
        if self._skip_live:
            self._render_all()
            if self.selected_session or self._pick_default_target():
                self._trigger_gpu_probe(force=True)
            if self._mock_sync_probe_fn is not None and self.sync_interval_sec > 0:
                self._trigger_sync_sweep(force=True)
        else:
            self._refresh_snapshot_worker()
            self.set_interval(self.refresh_sec, self._refresh_snapshot_worker)
            if self.gpu_interval_sec > 0:
                self.set_interval(10, self._maybe_auto_gpu_probe)
            if self.sync_interval_sec > 0:
                self.set_interval(min(10, max(3, self.sync_interval_sec)), self._maybe_auto_sync_sweep)

    def on_unmount(self) -> None:
        self._cancel_hover_probe_timer()

    # ---------- Workers ----------

    @work(exclusive=True, thread=True, group="snapshot")
    def _refresh_snapshot_worker(self) -> None:
        snap = fetch_snapshot(
            self.board_file,
            self.sessions_file,
            self.colab_log,
            skip_live_cli=self._skip_live,
            sync_cache_file=self.sync_cache_file,
            known_born=dict(self.server_born_cache),
            account_filter=self.account_filter,
        )
        self.post_message(SnapshotLoaded(snap))

    @work(exclusive=True, thread=True, group="gpu")
    def _probe_gpu_worker(self, session: str, task_name: str = "", account: str = "") -> None:
        if self._mock_probe_fn is not None:
            tel = self._mock_probe_fn(session)
        else:
            tel = probe_session_gpu(
                session,
                remote_log=self.remote_log,
                task_name=task_name,
                probe_via=self.probe_via,
                sessions_file=self.sessions_file if not account else None,
                account=account,
            )
        self.post_message(TelemetryLoaded(tel))

    @work(exclusive=True, thread=True, group="sync_sweep")
    def _sync_sweep_worker(self, targets: list[tuple[str, str, str, str]]) -> None:
        if not targets:
            return

        def _one(item: tuple[str, str, str, str]) -> tuple[str, SyncTelemetry | None]:
            sess, tname, acct, known_path = item
            try:
                if self._mock_sync_probe_fn is not None:
                    return sess, self._mock_sync_probe_fn(sess, tname, acct, known_path)
                return sess, probe_session_sync_rest(
                    sess,
                    task_name=tname,
                    known_status_path=known_path,
                    sessions_file=self.sessions_file if not acct else None,
                    account=acct,
                )
            except Exception:
                return sess, None

        results: list[tuple[str, SyncTelemetry]] = []
        with ThreadPoolExecutor(max_workers=min(6, len(targets))) as pool:
            for sess, sync_tel in pool.map(_one, targets):
                if sync_tel is not None:
                    results.append((sess, sync_tel))
        if results:
            self.post_message(SyncSweepLoaded(results))

    def _maybe_auto_sync_sweep(self) -> None:
        if self.sync_interval_sec <= 0:
            return
        if time.time() - self._last_sync_sweep >= self.sync_interval_sec:
            self._trigger_sync_sweep(force=False)

    def _trigger_sync_sweep(self, *, force: bool = False) -> None:
        if self.sync_interval_sec <= 0 and not force:
            return
        targets: list[tuple[str, str, str, str]] = []
        for s in self.snapshot.sessions:
            if not s.is_local or s.is_unknown:
                continue
            active_rec = self._active_rec_for(s.name, s.endpoint)
            tname = str(active_rec.get("task", "")) if active_rec else ""
            cached = self._lookup_sync_rec(s.name, s.endpoint, tname)
            known_path = str(((cached or {}).get("sync") or {}).get("status_path") or "")
            targets.append((s.name, tname, s.account, known_path))
            self._swept_endpoints[s.name] = s.endpoint
        if not targets:
            return
        self._last_sync_sweep = time.time()
        self._sync_sweep_worker(targets)

    def _maybe_auto_gpu_probe(self) -> None:
        if not self.auto_gpu or self.gpu_interval_sec <= 0:
            return
        if time.time() - self._last_gpu_probe >= self.gpu_interval_sec:
            self._trigger_gpu_probe(force=False)

    def _sorted_sessions(self) -> list[LiveSession]:
        return sorted(
            self.snapshot.sessions,
            key=lambda s: (0 if s.owner == self.me_owner else (2 if s.is_unknown else 1), s.owner, s.name),
        )

    def _pick_default_target(self) -> str:
        if self.pinned_session and self._is_probeable(self.pinned_session):
            return self.pinned_session
        if self.selected_session and self._is_probeable(self.selected_session):
            return self.selected_session
        ordered = self._sorted_sessions()
        visible = [s for s in ordered if self.owner_filter == "ALL" or s.owner == self.owner_filter]
        # Prefer first visible local GPU matching table display order (me_owner first, then peers)
        for pool in (visible, ordered):
            for s in pool:
                if s.is_local and not s.is_unknown and s.owner == self.me_owner:
                    return s.name
            for s in pool:
                if s.is_local and not s.is_unknown:
                    return s.name
        return ""

    def _is_probeable(self, sess_name: str) -> bool:
        return any((s.is_local and not s.is_unknown and s.name == sess_name) for s in self.snapshot.sessions)

    def _cancel_hover_probe_timer(self) -> None:
        if self._hover_probe_timer is not None:
            try:
                self._hover_probe_timer.stop()
            except Exception:
                pass
            self._hover_probe_timer = None

    def _schedule_hover_probe(self, sess_name: str, delay_sec: float = 0.4) -> None:
        self._cancel_hover_probe_timer()
        self._hover_probe_timer = self.set_timer(delay_sec, lambda: self._run_debounced_probe(sess_name))

    def _run_debounced_probe(self, sess_name: str) -> None:
        self._hover_probe_timer = None
        if not self.auto_gpu or self.pinned_session:
            return
        if self.selected_session != sess_name or sess_name in self.telemetry_cache:
            return
        if not self._is_probeable(sess_name):
            return
        self._probe_session_target(sess_name, force=True)

    def _probe_session_target(self, target: str, *, force: bool) -> None:
        # On automatic ticks, only auto-probe my own sessions or explicitly pinned session
        s_obj = next((s for s in self.snapshot.sessions if s.name == target), None)
        if not force and target != self.pinned_session:
            if s_obj and s_obj.owner != self.me_owner:
                return
        self.selected_session = target
        self._last_gpu_probe = time.time()
        active_rec = self._active_rec_for(target, s_obj.endpoint if s_obj else "")
        task_name = str(active_rec.get("task", "")) if active_rec else ""
        acct = s_obj.account if s_obj else ""
        self._probe_gpu_worker(target, task_name=task_name, account=acct)

    def _trigger_gpu_probe(self, *, force: bool) -> None:
        target = self._pick_default_target()
        if not target:
            self._render_telemetry()
            return
        self._probe_session_target(target, force=force)

    # ---------- Sync Ledger Helpers ----------

    def _active_rec_for(self, session: str, endpoint: str = "") -> dict[str, Any] | None:
        return next(
            (
                r
                for r in self.snapshot.active_tasks.values()
                if r.get("session") == session or (endpoint and r.get("endpoint") == endpoint)
            ),
            None,
        )

    def _lookup_sync_rec(self, session: str, endpoint: str = "", task_name: str = "") -> dict[str, Any] | None:
        recs = self.snapshot.sync_records or {}
        if task_name and task_name in recs:
            return recs[task_name]
        for r in recs.values():
            if task_name and r.get("task") == task_name:
                return r
        for r in recs.values():
            if session and r.get("session") == session and (not task_name or not r.get("task") or r.get("task") == task_name):
                return r
        if endpoint:
            for r in recs.values():
                if r.get("endpoint") == endpoint and r.get("alive"):
                    return r
        return None

    def _resolve_vm_born(
        self,
        s_obj: LiveSession | None,
        active_rec: dict[str, Any] | None = None,
        sync_entry: dict[str, Any] | None = None,
        tel: GpuTelemetry | None = None,
    ) -> float:
        if s_obj and s_obj.vm_born_at > 0:
            return float(s_obj.vm_born_at)
        if tel and tel.vm_born_at > 0:
            return float(tel.vm_born_at)
        ep = (s_obj.endpoint if s_obj else "") or str((active_rec or {}).get("endpoint") or "")
        if ep and self.server_born_cache.get(ep, 0.0) > 0:
            return float(self.server_born_cache[ep])
        if not ep:
            sname = (s_obj.name if s_obj else "") or (tel.session if tel else "")
            if sname and self.server_born_cache.get(sname, 0.0) > 0:
                return float(self.server_born_cache[sname])
        for cand in (
            (active_rec or {}).get("vm_born_at"),
            (sync_entry or {}).get("vm_born_at"),
            (active_rec or {}).get("started_at"),
        ):
            val = float(cand or 0.0)
            if val > 0:
                return val
        return 0.0

    def _record_sync_telemetry(
        self,
        session: str,
        sync_tel: SyncTelemetry,
        *,
        tel: GpuTelemetry | None = None,
    ) -> None:
        s_obj = next((s for s in self.snapshot.sessions if s.name == session), None)
        ep = s_obj.endpoint if s_obj else ""
        active_rec = self._active_rec_for(session, ep) or {}
        tid = str(active_rec.get("task") or "")
        owner = (s_obj.owner if s_obj and s_obj.owner != "?" else "") or str(active_rec.get("owner") or "")
        gpu = (s_obj.hardware if s_obj else "") or str(active_rec.get("gpu") or "")
        account = (s_obj.account if s_obj else "") or str(active_rec.get("account") or "")
        vm_born = self._resolve_vm_born(s_obj, active_rec, None, tel)
        started = float(active_rec.get("started_at") or 0.0)
        stage = str(active_rec.get("stage") or "")
        pct = float(active_rec["progress_pct"]) if "progress_pct" in active_rec else None
        patch = asdict(sync_tel)
        now = time.time()

        if self.sync_cache_file is not None:
            try:
                self.snapshot.sync_records = cb.upsert_sync_entry(
                    session=session,
                    task_id=tid,
                    endpoint=ep,
                    owner=owner,
                    gpu=gpu,
                    account=account,
                    vm_born_at=vm_born,
                    started_at=started,
                    stage=stage,
                    progress_pct=pct,
                    alive=True,
                    sync_patch=patch,
                    cache_path=self.sync_cache_file,
                    now=now,
                )
                return
            except Exception:
                pass

        # In-memory fallback (used in mocked headless tests without persistent sync_cache_file)
        recs = dict(self.snapshot.sync_records)
        old_k = cb._find_matching_sync_key(recs, task_id=tid, session=session, endpoint=ep)
        target_k = tid or old_k or session or ep
        if not target_k:
            return
        rec = dict(recs.pop(old_k, {})) if old_k and old_k != target_k else dict(recs.get(target_k, {}))
        old_ep = str(rec.get("endpoint") or "")
        if old_ep and ep and old_ep != ep:
            rec["sync"] = cb._reset_sync_for_new_vm(rec.get("sync"), now)
        rec.update(
            {
                "key": target_k,
                "session": session,
                "task": tid or str(rec.get("task") or ""),
                "endpoint": ep or str(rec.get("endpoint") or ""),
                "owner": owner or str(rec.get("owner") or ""),
                "gpu": gpu or str(rec.get("gpu") or ""),
                "account": account or str(rec.get("account") or ""),
                "alive": True,
                "seen_at": now,
                "lost_at": 0.0,
                "clean_stop": False,
                "ended_reason": "",
            }
        )
        if vm_born > 0:
            rec["vm_born_at"] = vm_born
        if started > 0 and not float(rec.get("started_at") or 0.0):
            rec["started_at"] = started
        if stage:
            rec["stage"] = stage
        if pct is not None:
            rec["progress_pct"] = pct
        rec["sync"] = cb._merge_sync_dicts(rec.get("sync") or {}, patch, now)
        recs[target_k] = rec
        self.snapshot.sync_records = recs

    def _record_live_sync(self, tel: GpuTelemetry) -> None:
        if tel.sync is None:
            return
        self._record_sync_telemetry(tel.session, tel.sync, tel=tel)

    def _recent_ended_records(self, limit: int = 3) -> list[dict[str, Any]]:
        now = time.time()
        live_eps = {s.endpoint for s in self.snapshot.sessions if s.endpoint}
        live_names = {s.name for s in self.snapshot.sessions if s.name and not s.is_unknown}
        ended: list[dict[str, Any]] = []
        for rec in (self.snapshot.sync_records or {}).values():
            if not isinstance(rec, dict) or rec.get("alive"):
                continue
            ep = str(rec.get("endpoint") or "")
            sess = str(rec.get("session") or "")
            if (ep and ep in live_eps) or (sess and sess in live_names):
                continue
            ow = str(rec.get("owner") or "?")
            if self.owner_filter != "ALL" and ow != self.owner_filter:
                continue
            lost_at = float(rec.get("lost_at") or rec.get("seen_at") or 0.0)
            if lost_at > 0 and (now - lost_at) > 48 * 3600:
                continue
            is_reclaimed = not rec.get("clean_stop") and rec.get("ended_reason") != "stopped"
            has_sync = bool((rec.get("sync") or {}).get("status") not in (None, "", "none"))
            # Show reclaimed/vanished machines (or any ended job that actually synced to HF)
            if not is_reclaimed and not has_sync:
                continue
            ended.append(rec)
        ended.sort(
            key=lambda r: (
                1 if (not r.get("clean_stop") and r.get("ended_reason") != "stopped") else 0,
                float(r.get("lost_at") or r.get("seen_at") or 0.0),
            ),
            reverse=True,
        )
        return ended[:limit]

    # ---------- Message handlers ----------

    @on(SnapshotLoaded)
    def handle_snapshot(self, msg: SnapshotLoaded) -> None:
        new_snap = msg.snapshot
        prev_recs = dict(self.snapshot.sync_records)
        if self.sync_cache_file is not None and not new_snap.sync_records:
            try:
                live_list = [
                    {
                        "name": s.name,
                        "endpoint": s.endpoint,
                        "owner": s.owner,
                        "hardware": s.hardware,
                        "account": s.account,
                        "vm_born_at": s.vm_born_at,
                        "is_unknown": s.is_unknown,
                    }
                    for s in new_snap.sessions
                ]
                new_snap.sync_records = cb.reconcile_sync_cache(
                    live_sessions=live_list,
                    active_tasks=new_snap.active_tasks,
                    now=new_snap.fetched_at or time.time(),
                    mark_missing=bool(new_snap.sessions_ok),
                    cache_path=self.sync_cache_file,
                )
            except Exception:
                pass
        elif not new_snap.sync_records and prev_recs:
            now = new_snap.fetched_at or time.time()
            live_eps = {s.endpoint for s in new_snap.sessions if s.endpoint}
            live_names = {s.name for s in new_snap.sessions if s.name and not s.is_unknown}
            for k, rec in prev_recs.items():
                r = dict(rec)
                if r.get("alive") and new_snap.sessions_ok:
                    ep = str(r.get("endpoint") or "")
                    sess = str(r.get("session") or "")
                    if not ((ep and ep in live_eps) or (sess and sess in live_names)):
                        r["alive"] = False
                        if not r.get("lost_at"):
                            r["lost_at"] = now
                        if not r.get("ended_reason"):
                            r["ended_reason"] = "stopped" if r.get("clean_stop") else "reclaimed"
                prev_recs[k] = r
            new_snap.sync_records = prev_recs
        elif new_snap.sync_records and prev_recs and self.sync_cache_file is None:
            for k, rec in prev_recs.items():
                new_snap.sync_records.setdefault(k, rec)
        self.snapshot = new_snap
        for s in new_snap.sessions:
            if s.vm_born_at > 0:
                self.server_born_cache[s.endpoint or s.name] = float(s.vm_born_at)
        if not self.selected_session or not self._is_probeable(self.selected_session):
            self.selected_session = self._pick_default_target()
        self._render_all()
        if self._last_gpu_probe == 0.0 and self.selected_session:
            self._trigger_gpu_probe(force=False)
        if self.sync_interval_sec > 0 and (not self._skip_live or self._mock_sync_probe_fn is not None):
            need_sweep = any(
                (s.is_local and not s.is_unknown and self._swept_endpoints.get(s.name) != s.endpoint)
                for s in new_snap.sessions
            )
            if need_sweep:
                self._trigger_sync_sweep(force=True)

    @on(SyncSweepLoaded)
    def handle_sync_sweep(self, msg: SyncSweepLoaded) -> None:
        for sess_name, sync_tel in msg.results:
            self._record_sync_telemetry(sess_name, sync_tel)
            cached_tel = self.telemetry_cache.get(sess_name)
            if cached_tel is not None:
                prev_ok = float(cached_tel.sync.last_ok_at) if cached_tel.sync else 0.0
                if cached_tel.sync is None or sync_tel.last_ok_at >= prev_ok:
                    cached_tel.sync = sync_tel
        self._render_users_and_sessions()
        self._render_handoff()
        self._render_telemetry()

    @on(TelemetryLoaded)
    def handle_telemetry(self, msg: TelemetryLoaded) -> None:
        tel = msg.telemetry
        prev = self.telemetry_cache.get(tel.session)
        # On transient 429 or probe error (including consecutive retries), preserve previous GPU metrics while updating status badge
        has_prev_data = bool(
            prev and (prev.status == "ok" or prev.vram_total_mib > 0 or prev.disk_total_gb > 0 or prev.log_tail)
        )
        if tel.status in ("busy_429", "error") and has_prev_data:
            assert prev is not None
            prev.status = tel.status
            prev.message = tel.message
            prev.probed_at = tel.probed_at
        else:
            self.telemetry_cache[tel.session] = tel
            if tel.vm_born_at > 0:
                s_match = next((s for s in self.snapshot.sessions if s.name == tel.session), None)
                born_key = (s_match.endpoint if s_match and s_match.endpoint else tel.session)
                self.server_born_cache[born_key] = float(tel.vm_born_at)
            if tel.status == "ok":
                if tel.vram_total_mib > 0:
                    vram_pct = tel.vram_used_mib / tel.vram_total_mib * 100.0
                    self.gpu_hist.setdefault(tel.session, deque(maxlen=40)).append(tel.gpu_util)
                    self.vram_hist.setdefault(tel.session, deque(maxlen=40)).append(vram_pct)
                    if tel.gpu_util < 5.0:
                        self.idle_since.setdefault(tel.session, tel.probed_at or time.time())
                    else:
                        self.idle_since.pop(tel.session, None)
                if tel.sync is not None:
                    self._record_live_sync(tel)
        self._render_users_and_sessions()
        self._render_handoff()
        self._render_telemetry()

    @on(DataTable.RowHighlighted)
    def handle_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if self._rebuilding_table:
            return
        idx = event.cursor_row
        if 0 <= idx < len(self.row_session_map):
            sess_name, _owner, _task = self.row_session_map[idx]
            if sess_name and not self.pinned_session:
                changed = sess_name != self.selected_session
                self.selected_session = sess_name
                self._render_telemetry()
                if changed and self.auto_gpu and sess_name not in self.telemetry_cache and self._is_probeable(sess_name):
                    self._schedule_hover_probe(sess_name)
                return
        self._cancel_hover_probe_timer()

    @on(DataTable.RowSelected)
    def handle_row_selected(self, event: DataTable.RowSelected) -> None:
        idx = event.cursor_row
        if 0 <= idx < len(self.row_session_map):
            sess_name, _owner, _task = self.row_session_map[idx]
            if sess_name and self._is_probeable(sess_name):
                self.selected_session = sess_name
                self._trigger_gpu_probe(force=True)

    # ---------- Keybinding actions ----------

    def action_refresh_now(self) -> None:
        self._refresh_snapshot_worker()
        if not self._skip_live or self._mock_sync_probe_fn is not None:
            self._trigger_sync_sweep(force=True)

    def action_probe_gpu_now(self) -> None:
        self._trigger_gpu_probe(force=True)
        local_cnt = sum(1 for s in self.snapshot.sessions if s.is_local and not s.is_unknown)
        if local_cnt > 1 and (not self._skip_live or self._mock_sync_probe_fn is not None):
            self._trigger_sync_sweep(force=True)

    def action_toggle_auto_gpu(self) -> None:
        self.auto_gpu = not self.auto_gpu
        self._render_telemetry()

    def action_toggle_me_only(self) -> None:
        self.owner_filter = "ALL" if self.owner_filter == self.me_owner else self.me_owner
        self._render_users_and_sessions()
        self._render_handoff()
        self._render_telemetry()

    def action_cycle_owner(self) -> None:
        owners = ["ALL"] + self._all_owners()
        cur = owners.index(self.owner_filter) if self.owner_filter in owners else 0
        self.owner_filter = owners[(cur + 1) % len(owners)]
        self._render_users_and_sessions()
        self._render_handoff()
        self._render_telemetry()

    def action_toggle_bind(self) -> None:
        if self.pinned_session:
            self.pinned_session = ""
        elif self.selected_session and self._is_probeable(self.selected_session):
            self.pinned_session = self.selected_session
        self._render_telemetry()

    # ---------- Rendering ----------

    def _all_owners(self) -> list[str]:
        found: set[str] = {self.me_owner}
        for s in self.snapshot.sessions:
            found.add(s.owner)
        for d in (self.snapshot.active_tasks, self.snapshot.waiters, self.snapshot.offers):
            for v in d.values():
                if v.get("owner"):
                    found.add(str(v["owner"]))
        ordered = [self.me_owner] + sorted(o for o in found if o not in (self.me_owner, "?"))
        if "?" in found:
            ordered.append("?")
        return ordered

    def _render_all(self) -> None:
        self._render_top()
        self._render_users_and_sessions()
        self._render_handoff()
        self._render_telemetry()

    def _render_top(self) -> None:
        sn = self.snapshot
        ordered_accts = _known_accounts(sn)
        abbr_map = cb.build_account_abbr_map(ordered_accts)
        bal_s = f"{sn.balance:,.2f} CU" if sn.balance is not None else "—"
        usd_hr = sn.usage_rate * 0.10

        def _fmt_hrs(hrs: float) -> str:
            return f"{hrs / 24:.1f}d" if hrs >= 48 else f"{hrs:.1f}h"

        runway_s = "∞"
        if sn.balance is not None and sn.usage_rate > 0:
            pool_hrs = sn.balance / sn.usage_rate
            runway_s = _fmt_hrs(pool_hrs)
            if len(sn.accounts) > 1:
                acct_hrs = [
                    float(ai["balance"]) / float(ai["usage_rate"])
                    for ai in sn.accounts.values()
                    if isinstance(ai.get("balance"), (int, float)) and float(ai.get("usage_rate") or 0.0) > 0
                ]
                if acct_hrs:
                    min_hrs = min(acct_hrs)
                    if min_hrs < pool_hrs * 0.85:
                        runway_s = f"{_fmt_hrs(min_hrs)} ({_fmt_hrs(pool_hrs)} pool)"
        today_s = f"~{sn.today_spend:.1f} CU" if sn.today_spend is not None else "—"
        ts_s = datetime.fromtimestamp(sn.fetched_at).strftime("%H:%M") if sn.fetched_at else "--:--"

        t = Text()
        t.append("Bal ", style="#565f89")
        t.append(bal_s, style="bold #73daca")
        t.append("  Burn ", style="#565f89")
        burn_col = "#73daca" if sn.usage_rate < 5 else ("#ffc777" if sn.usage_rate < 15 else "#ff757f")
        t.append(f"{sn.usage_rate:.2f}/h", style=f"bold {burn_col}")
        t.append(f" (~${usd_hr:.2f})", style="#7aa2f7")
        t.append("  Runway ", style="#565f89")
        t.append(runway_s, style="bold #c0caf5")
        t.append("  Today ", style="#565f89")
        t.append(today_s, style="#ffc777")
        t.append(f" @{ts_s}", style="#565f89")
        if sn.error:
            t.append(f"  [ERR: {sn.error[:36]}]", style="bold #ff757f")
        self.query_one("#top-stats", Static).update(t)

        slot_t = Text()
        slot_t.append("Active ", style="#565f89")
        cnt_style = "#565f89" if sn.active_count == 0 else "bold #73daca"
        if sn.total_cap > 0:
            slot_lbl = f"{sn.active_count}/{sn.total_cap} session{'s' if sn.active_count != 1 else ''}"
        else:
            slot_lbl = f"{sn.active_count} session{'s' if sn.active_count != 1 else ''}"
        slot_t.append(slot_lbl, style=cnt_style)
        if sn.sessions:
            hw_counts: dict[str, int] = {}
            for s in sn.sessions:
                hw = s.hardware or "CPU"
                hw_counts[hw] = hw_counts.get(hw, 0) + 1
            hw_summary = " ".join(f"{k}×{v}" for k, v in hw_counts.items())
            slot_t.append(f" ({hw_summary})", style="#7aa2f7")
        now_t = time.time()
        if len(sn.accounts) > 1 or (sn.accounts and self.account_filter):
            for aname, ainfo in sn.accounts.items():
                bal = ainfo.get("balance")
                act_a = int(ainfo.get("active_count", 0))
                cap_a = int(ainfo.get("max_active", 2))
                bal_txt = f"{bal:.0f}CU" if isinstance(bal, (int, float)) else "—CU"
                cd_rec = sn.account_cooldowns.get(aname)
                cd_rem = float(cd_rec.get("until", 0)) - now_t if isinstance(cd_rec, dict) else 0.0
                abbr = cb.short_account_label(aname, abbr_map=abbr_map, all_accounts=ordered_accts)
                slot_t.append(f"  [{abbr}:{act_a}/{cap_a} {bal_txt}", style=_account_badge_style(aname, ordered_accts))
                if cd_rem > 0:
                    slot_t.append(f" 412:{fmt_ttl(float(cd_rec['until']), now_t)}", style="bold #ff757f")
                elif ainfo.get("error"):
                    slot_t.append(" ERR", style="bold #ff757f")
                slot_t.append("]", style=_account_badge_style(aname, ordered_accts))
        if sn.offers:
            slot_t.append(f"   🟢 {len(sn.offers)} warm offer(s)", style="bold #73daca")
        if sn.waiters:
            slot_t.append(f"   ⏳ {len(sn.waiters)} waiting", style="bold #ffc777")
        if sn.cooldown_until > now_t:
            slot_t.append(f"   🛑 412 COOLDOWN {fmt_ttl(sn.cooldown_until, now_t)}", style="bold #ff757f")
        elif sn.account_cooldowns and len(sn.accounts) <= 1 and not self.account_filter:
            for aname, cd_rec in sn.account_cooldowns.items():
                if isinstance(cd_rec, dict) and float(cd_rec.get("until", 0)) > now_t:
                    slot_t.append(f"   🛑 {aname} 412 {fmt_ttl(float(cd_rec['until']), now_t)}", style="bold #ff757f")
        self.query_one("#slot-bar", Static).update(slot_t)

        spark = self.query_one("#burn-spark", Sparkline)
        spark.data = _spark_series(sn.burn_history)

    def _render_users_and_sessions(self) -> None:
        owners = self._all_owners()
        counts: dict[str, int] = {o: 0 for o in owners}
        for s in self.snapshot.sessions:
            counts[s.owner] = counts.get(s.owner, 0) + 1
        for w in self.snapshot.waiters.values():
            ow = str(w.get("owner", "?"))
            counts[ow] = counts.get(ow, 0) + 1

        pills = Text()
        all_cnt = sum(counts.values())
        pills.append(
            f" ALL({all_cnt}) ",
            style="bold #0f111a on #7aa2f7" if self.owner_filter == "ALL" else "#7aa2f7 on #1f2335",
        )
        pills.append(" ")
        for ow in owners:
            label = f" ★{ow}({counts.get(ow, 0)}) " if ow == self.me_owner else f" {ow}({counts.get(ow, 0)}) "
            if self.owner_filter == ow:
                pills.append(label, style="bold #0f111a on #4fd6be")
            else:
                pills.append(label, style="#c0caf5 on #1f2335")
            pills.append(" ")
        self.query_one("#owner-pills", Static).update(pills)

        table = self.query_one("#sessions-table", DataTable)
        prev_cursor = table.cursor_row
        target_sess = self.pinned_session or self.selected_session

        # Index active board tasks by session name and endpoint
        sess_to_task: dict[str, dict[str, Any]] = {}
        ep_to_task: dict[str, dict[str, Any]] = {}
        for tid, rec in self.snapshot.active_tasks.items():
            if rec.get("session"):
                sess_to_task[str(rec["session"])] = rec
            if rec.get("endpoint"):
                ep_to_task[str(rec["endpoint"])] = rec

        now = time.time()
        ordered_accts = _known_accounts(self.snapshot)
        abbr_map = cb.build_account_abbr_map(ordered_accts)
        multi_acct = len(self.snapshot.accounts) > 1 or bool(self.account_filter) or len(ordered_accts) > 1
        # 1) Live sessions (sorted: me first, then known peers, then unknown)
        live_sorted = self._sorted_sessions()
        self._rebuilding_table = True
        try:
            with table.prevent(DataTable.RowHighlighted):
                table.clear()
                self.row_session_map = []
                for s in live_sorted:
                    if self.owner_filter != "ALL" and s.owner != self.owner_filter:
                        continue
                    rec = sess_to_task.get(s.name) or ep_to_task.get(s.endpoint) or {}
                    off = self.snapshot.offers.get(s.name) or next(
                        (o for o in self.snapshot.offers.values() if s.endpoint and o.get("endpoint") == s.endpoint),
                        None,
                    )
                    ow_txt = Text(f"★{s.owner}" if s.owner == self.me_owner else s.owner, style="bold #4fd6be" if s.owner == self.me_owner else "#565f89")
                    display_name = compact_task_label(s.owner, str(rec.get("task", "")), s.name, s.is_unknown, s.endpoint)
                    task_cell = Text()
                    _append_account_prefix(
                        task_cell,
                        s.account or str(rec.get("account") or ""),
                        abbr_map,
                        ordered_accts,
                        show=multi_acct,
                    )
                    task_cell.append(display_name)
                    idle_sec = self._idle_seconds(s.name, now)
                    is_idle_alert = bool(
                        self.idle_alert_sec > 0
                        and idle_sec >= self.idle_alert_sec
                        and not off
                        and not s.is_unknown
                        and s.is_local
                        and rec.get("phase") != "dev"
                    )
                    hw_lbl = f"{s.hardware}{'-HM' if s.shape == 'High-RAM' else ''}"
                    sync_entry = self._lookup_sync_rec(s.name, s.endpoint, str(rec.get("task", "")))
                    tel = self.telemetry_cache.get(s.name)
                    vm_born = self._resolve_vm_born(s, rec, sync_entry, tel)
                    if vm_born <= 0 and off and off.get("vm_born_at"):
                        vm_born = float(off["vm_born_at"])
                    vm_age_h = max(0.0, (now - vm_born) / 3600.0) if vm_born > 0 else 0.0
                    eta_rem_m = (
                        max(0.0, (float(rec["eta_at"]) - now) / 60.0)
                        if isinstance(rec, dict) and rec.get("eta_at")
                        else None
                    )
                    rot = cb.assess_vm_rotation(vm_age_h, eta_rem_m)
                    rstate = rot["state"]
                    if off and (off.get("return_hold") or off.get("return_to")):
                        state_txt = Text("RETURN", style="bold #73daca")
                        if off.get("return_hold"):
                            prog_txt = Text(f"HOLD {fmt_ttl(float(off.get('expires_at', now)), now)}", style="bold #73daca")
                        else:
                            prog_txt = Text(f"→ {off.get('return_to') or off.get('target')}", style="#73daca")
                    elif off and (off.get("yield_from") or off.get("yield_open")):
                        state_txt = Text("YIELD", style="bold #73daca")
                        if off.get("yield_open"):
                            prog_txt = Text(f"OPEN {fmt_ttl(float(off.get('expires_at', now)), now)}", style="bold #73daca")
                        else:
                            prog_txt = Text(f"→ {off.get('target') or 'free'}", style="#73daca")
                    elif off and off.get("grace"):
                        state_txt = Text("HOLD", style="bold #73daca")
                        prog_txt = Text(f"FREE {fmt_ttl(float(off.get('expires_at', now)), now)}", style="bold #73daca")
                    elif off:
                        state_txt = Text("OFFER", style="bold #73daca")
                        prog_txt = Text(f"→ {off.get('target') or 'free'}", style="#73daca")
                    elif s.is_unknown:
                        state_txt = Text("OTHER", style="#565f89")
                        prog_txt = Text("—", style="#565f89")
                    elif str(rec.get("health") or "").lower() == "abort":
                        state_txt = Text("ABORT", style="bold #ff757f")
                        h_note = str(rec.get("health_note") or "").strip()
                        prog_txt = Text(h_note[:18] if h_note else "check inspect!", style="bold #ff757f")
                    elif is_idle_alert:
                        has_waiter = bool(self.snapshot.waiters)
                        idle_m = int(idle_sec // 60)
                        st_col = "bold #ff757f" if has_waiter else "bold #ffc777"
                        state_txt = Text("IDLE", style=st_col)
                        prog_txt = Text(f"idle {idle_m}m{' · yield!' if has_waiter else ''}", style=st_col)
                    elif rstate == "roll_now":
                        state_txt = Text("ROLL12h", style="bold #ff757f")
                        prog_txt = mini_progress_text(rec, now)
                    elif rstate == "roll_due":
                        state_txt = Text("ROLL11h", style="bold #ff9e64")
                        prog_txt = mini_progress_text(rec, now)
                    elif rstate == "remind":
                        state_txt = Text("AGE10h", style="bold #ffc777")
                        prog_txt = mini_progress_text(rec, now)
                    elif str(rec.get("health") or "").lower() == "warn":
                        state_txt = Text("WARN", style="bold #ffc777")
                        prog_txt = mini_progress_text(rec, now)
                    elif rec.get("phase") == "sync":
                        state_txt = Text("SYNC", style="bold #ffc777")
                        prog_txt = mini_progress_text(rec, now)
                    elif rec.get("phase") == "dev":
                        state_txt = Text("DEV", style="bold #7dcfff")
                        prog_txt = mini_progress_text(rec, now)
                        if prog_txt.plain == "—":
                            dev_lbl = str(rec.get("stage") or rec.get("note") or "env debug")
                            prog_txt = Text(dev_lbl[:18], style="#7dcfff")
                    elif not s.is_local:
                        state_txt = Text("PEER", style="#7aa2f7")
                        prog_txt = mini_progress_text(rec, now)
                    else:
                        state_txt = Text("RUN", style="bold #7aa2f7")
                        prog_txt = mini_progress_text(rec, now)
                    up_cell = _uptime_badge(vm_born, now)
                    sync_cell = self._sync_badge_for_row(sync_entry, now, vm_age_h=vm_age_h)
                    table.add_row(ow_txt, task_cell, hw_lbl, state_txt, up_cell, prog_txt, sync_cell, f"{s.est_cu_hr:.2f}")
                    self.row_session_map.append((s.name if (s.is_local and not s.is_unknown) else "", s.owner, str(rec.get("task", ""))))

                # 2) Waiting tasks from board.json (priority first, then FIFO)
                for wid, w in sorted(
                    self.snapshot.waiters.items(),
                    key=lambda kv: (-int(kv[1].get("priority", 0)), float(kv[1].get("created_at", 0))),
                ):
                    ow = str(w.get("owner", "?"))
                    if self.owner_filter != "ALL" and ow != self.owner_filter:
                        continue
                    ow_txt = Text(f"★{ow}" if ow == self.me_owner else ow, style="bold #ffc777" if ow == self.me_owner else "#565f89")
                    req_g = int(w.get("min_vram_mib", 0)) // 1024
                    prio = int(w.get("priority", 0))
                    wait_s = Text(f"wait {fmt_age(float(w.get('created_at', now)), now)}", style="#ffc777")
                    w_lbl = compact_task_label(ow, wid, wid, False, "")
                    w_cell = Text()
                    _append_account_prefix(
                        w_cell,
                        str(w.get("account") or ""),
                        abbr_map,
                        ordered_accts,
                        show=multi_acct,
                    )
                    w_cell.append(w_lbl)
                    wait_badge = Text(f"WAIT P{prio}", style="bold #bb9af7") if prio > 0 else Text("WAIT", style="bold #ffc777")
                    table.add_row(ow_txt, w_cell, f"≥{req_g}G", wait_badge, Text("—", style="#565f89"), wait_s, Text("—", style="#565f89"), "0.00")
                    self.row_session_map.append(("", ow, wid))

                if not self.row_session_map:
                    table.add_row("-", "(no sessions or tasks in filter)", "-", "-", "-", "-", "-", "-")

                if self.row_session_map:
                    restored_row = next(
                        (i for i, (sn, _ow, _tk) in enumerate(self.row_session_map) if target_sess and sn == target_sess),
                        prev_cursor if 0 <= prev_cursor < len(self.row_session_map) else 0,
                    )
                    table.move_cursor(row=restored_row)
        finally:
            self._rebuilding_table = False

    def _sync_badge_for_row(self, entry: dict[str, Any] | None, now: float, *, vm_age_h: float = 0.0) -> Text:
        if not entry or not isinstance(entry.get("sync"), dict):
            return Text("—", style="#565f89")
        sd = entry["sync"]
        st = str(sd.get("status") or "none")
        ok_at = float(sd.get("last_ok_at") or 0.0)
        if st == "ok":
            if ok_at > 0:
                age = max(0.0, now - ok_at)
                age_s = fmt_age(ok_at, now)
                if age <= 20 * 60:
                    return Text(f"✓ {age_s}", style="bold #73daca")
                if age <= 35 * 60:
                    return Text(f"⚠ {age_s}", style="bold #ffc777")
                return Text(f"⚠ {age_s}", style="bold #ff757f")
            return Text("✓ ok", style="bold #73daca")
        if st == "err":
            return Text(f"✖ {fmt_age(ok_at, now) if ok_at > 0 else 'ERR'}", style="bold #ff757f")
        if st in ("armed", "wait_src"):
            return Text("⏳ init", style="#7dcfff")
        if vm_age_h >= 0.5:
            return Text("NONE!", style="bold #ff757f")
        return Text("none", style="#565f89")

    def _render_handoff(self) -> None:
        now = time.time()
        ordered_accts = _known_accounts(self.snapshot)
        abbr_map = cb.build_account_abbr_map(ordered_accts)
        multi_acct = len(self.snapshot.accounts) > 1 or bool(self.account_filter) or len(ordered_accts) > 1
        t = Text()
        offers = [
            o for o in self.snapshot.offers.values()
            if self.owner_filter == "ALL"
            or o.get("owner") == self.owner_filter
            or o.get("allow_team")
            or str(o.get("target") or "").startswith(f"{self.owner_filter}-")
        ]
        waiters = [
            w for w in self.snapshot.waiters.values()
            if self.owner_filter == "ALL" or w.get("owner") == self.owner_filter
        ]

        t.append("🟢 HANDOFF OFFERS ", style="bold #73daca")
        t.append(f"({len(offers)})\n", style="#565f89")
        if not offers:
            t.append("   No warm GPUs queued for handoff.\n", style="#565f89")
        for o in sorted(offers, key=lambda x: float(x.get("offered_at", now))):
            t.append("   ")
            _append_account_prefix(t, str(o.get("account") or ""), abbr_map, ordered_accts, show=multi_acct)
            t.append(f"{o['session']}", style="bold #73daca")
            t.append(" → ", style="#c0caf5")
            if o.get("grace"):
                fallback_lbl = "FREE" if o.get("allow_team") else "SELF-HOLD"
            else:
                fallback_lbl = "(any team)" if o.get("allow_team") else "(same-owner)"
            t.append(f"{o.get('target') or fallback_lbl}", style="bold #ffc777")
            if o.get("return_hold"):
                t.append(f" [RETURN-HOLD→{o.get('return_to') or '?'}]", style="bold #73daca")
            elif o.get("return_to"):
                t.append(f" [RETURN→{o.get('return_to')}]", style="bold #73daca")
            elif o.get("prestage_for"):
                t.append(f" [PRESTAGED→{o.get('prestage_for')}]", style="bold #7dcfff")
            elif o.get("yield_from") or o.get("yield_open"):
                t.append(" [YIELD]", style="bold #73daca")
            elif o.get("grace"):
                t.append(" [HOLD]", style="bold #73daca")
            if o.get("allow_team"):
                t.append(" [TEAM]", style="bold #bb9af7")
            vram = int(o.get("vram_mib", 0))
            vram_s = fmt_gib(vram) if vram > 0 else "?"
            t.append(
                f" [{o.get('gpu') or '?'} {vram_s}] ttl {fmt_ttl(float(o.get('expires_at', now)), now)}\n",
                style="#a9b1d6",
            )

        t.append("\n⏳ WAITING QUEUE (PRIORITY / FIFO) ", style="bold #ffc777")
        t.append(f"({len(waiters)})\n", style="#565f89")
        if not waiters:
            t.append("   Queue empty — tasks finish cleanly to SAFE_TO_STOP.\n", style="#565f89")
        for idx, w in enumerate(
            sorted(waiters, key=lambda x: (-int(x.get("priority", 0)), float(x.get("created_at", now)))), 1
        ):
            prio = int(w.get("priority", 0))
            if prio > 0:
                t.append(f"   #{idx} [P{prio}] ", style="bold #bb9af7")
            else:
                t.append(f"   #{idx} ", style="bold #c0caf5")
            _append_account_prefix(t, str(w.get("account") or ""), abbr_map, ordered_accts, show=multi_acct)
            t.append(f"{w['task']}", style="bold #c0caf5")
            if w.get("require_endpoint"):
                t.append(" [SAME-VM]", style="bold #7dcfff")
            req_g = int(w.get("min_vram_mib", 0)) / 1024.0
            t.append(
                f"  min≥{req_g:.0f}G  waited {fmt_age(float(w.get('created_at', now)), now)}"
                f"  ttl {fmt_ttl(float(w.get('expires_at', now)), now)}",
                style="#a9b1d6",
            )
            if w.get("note"):
                t.append(f"  · {w['note']}", style="#565f89")
            t.append("\n")

        ended = self._recent_ended_records(limit=3)
        if ended:
            t.append("\n☁ RECENT / RECLAIMED HF SYNC ", style="bold #7dcfff")
            t.append(f"({len(ended)})\n", style="#565f89")
            for rec in ended:
                is_recl = not rec.get("clean_stop") and rec.get("ended_reason") != "stopped"
                tag = "[RECLAIMED]" if is_recl else f"[{(rec.get('ended_reason') or 'STOPPED').upper()}]"
                tag_col = "bold #ff757f" if is_recl else "#565f89"
                t.append(f"   {tag} ", style=tag_col)
                _append_account_prefix(t, str(rec.get("account") or ""), abbr_map, ordered_accts, show=multi_acct)
                name_lbl = str(rec.get("task") or rec.get("session") or "?")
                t.append(name_lbl, style="bold #c0caf5")
                lost_at = float(rec.get("lost_at") or rec.get("seen_at") or 0.0)
                if lost_at > 0:
                    t.append(f"  lost {fmt_age(lost_at, now)} ago", style="#a9b1d6")
                born = float(rec.get("vm_born_at") or rec.get("started_at") or 0.0)
                if born > 0 and lost_at > born:
                    dur_h = (lost_at - born) / 3600.0
                    t.append(f" (ran {dur_h:.1f}h)" if dur_h >= 1.0 else f" (ran {int((lost_at - born)//60)}m)", style="#565f89")
                sd = rec.get("sync") or {}
                st = str(sd.get("status") or "none")
                ok_at = float(sd.get("last_ok_at") or 0.0)
                t.append(" · HF ", style="#565f89")
                if st == "ok" and ok_at > 0:
                    gap_base = lost_at if lost_at > 0 else now
                    gap_s = fmt_age(ok_at, gap_base) if gap_base >= ok_at else "0s"
                    t.append(f"✓ {gap_s} pre-loss", style="bold #73daca")
                elif st == "err":
                    gap_base = lost_at if lost_at > 0 else now
                    pre_s = f" (ok {fmt_age(ok_at, gap_base)} pre-loss)" if ok_at > 0 and gap_base >= ok_at else ""
                    t.append(f"✖ ERR rc={sd.get('rc', 1)}{pre_s}", style="bold #ff757f")
                elif st == "armed":
                    t.append("⏳ armed (no completed cycle logged)", style="#7dcfff")
                else:
                    t.append("NONE", style="#ffc777" if is_recl else "#565f89")
                if rec.get("stage"):
                    t.append(f" · {rec['stage']}", style="#a9b1d6")
                if sd.get("dst"):
                    t.append(f" → {sd['dst']}", style="#7aa2f7")
                t.append("\n")

        self.query_one("#handoff-content", Static).update(t)

    def _render_tel_sync(
        self,
        target: str,
        s_obj: LiveSession | None,
        tel: GpuTelemetry | None,
        active_rec: dict[str, Any] | None,
        now: float,
    ) -> None:
        st_w = self.query_one("#tel-sync", Static)
        out = Text()
        if not target:
            ended = self._recent_ended_records(limit=1)
            if ended:
                rec = ended[0]
                is_recl = not rec.get("clean_stop") and rec.get("ended_reason") != "stopped"
                lost_at = float(rec.get("lost_at") or rec.get("seen_at") or 0.0)
                lost_clk = datetime.fromtimestamp(lost_at).strftime("%H:%M") if lost_at > 0 else "--:--"
                out.append("Last Session ", style="#7aa2f7")
                out.append("(RECLAIMED)" if is_recl else f"({(rec.get('ended_reason') or 'ENDED').upper()})", style="bold #ff757f" if is_recl else "#565f89")
                out.append("  ")
                ordered_accts = _known_accounts(self.snapshot)
                abbr_map = cb.build_account_abbr_map(ordered_accts)
                multi_acct = len(self.snapshot.accounts) > 1 or bool(self.account_filter) or len(ordered_accts) > 1
                _append_account_prefix(out, str(rec.get("account") or ""), abbr_map, ordered_accts, show=multi_acct)
                out.append(f"{rec.get('session') or rec.get('task') or '?'}", style="bold #ffffff")
                if lost_at > 0:
                    out.append(f"  lost {fmt_age(lost_at, now)} ago ({lost_clk})", style="#a9b1d6")
                out.append("\n")
                sd = rec.get("sync") or {}
                st = str(sd.get("status") or "none")
                ok_at = float(sd.get("last_ok_at") or 0.0)
                out.append("  Last HF Sync: ", style="#7aa2f7")
                if st == "ok" and ok_at > 0:
                    gap_base = lost_at if lost_at > 0 else now
                    gap_s = fmt_age(ok_at, gap_base) if gap_base >= ok_at else "0s"
                    ok_clk = datetime.fromtimestamp(ok_at).strftime("%H:%M")
                    out.append(f"✔ OK {gap_s} before loss ({ok_clk})", style="bold #73daca")
                elif st == "err":
                    out.append(f"✖ ERR rc={sd.get('rc', 1)}", style="bold #ff757f")
                else:
                    out.append("⚠ NO SYNC RECORDED", style="bold #ffc777")
                if rec.get("stage"):
                    out.append(f" · {rec['stage']}", style="#c0caf5")
                if sd.get("dst"):
                    out.append(f" → {sd['dst']}", style="#7dcfff")
                if sd.get("detail"):
                    out.append(f" · {sd['detail']}", style="#565f89")
            else:
                out.append("HF Sync   ", style="#565f89")
                out.append("(select an active session to inspect last_sync.json / RPO)", style="#565f89")
            st_w.update(out)
            return

        ep = s_obj.endpoint if s_obj else ""
        tname = str(active_rec.get("task", "")) if active_rec else ""
        cached_rec = self._lookup_sync_rec(target, ep, tname)
        sd: dict[str, Any] = dict((cached_rec or {}).get("sync") or {})
        if tel and tel.sync is not None:
            cached_ok = float(sd.get("last_ok_at") or 0.0)
            tel_ok = float(tel.sync.last_ok_at or 0.0)
            # Don't let an older in-memory telemetry_cache snapshot override a fresher disk sync_status.json update
            if not (cached_ok > 0 and tel.sync.status == "ok" and 0 < tel_ok < cached_ok):
                sd = cb._merge_sync_dicts(sd, asdict(tel.sync), now)

        vm_born = self._resolve_vm_born(s_obj, active_rec, cached_rec, tel)
        vm_age_h = max(0.0, (now - vm_born) / 3600.0) if vm_born > 0 else 0.0

        out.append("HF Sync   ", style="bold #7aa2f7")
        if not sd:
            out.append("Not probed yet — press [g] to inspect last_sync.json", style="#565f89")
        else:
            st = str(sd.get("status") or "none")
            ok_at = float(sd.get("last_ok_at") or 0.0)
            att_at = float(sd.get("last_attempt_at") or 0.0)
            cyc = int(sd.get("cycle") or 0)
            el = int(sd.get("elapsed_sec") or 0)
            if st == "ok":
                if ok_at > 0:
                    age = max(0.0, now - ok_at)
                    age_s = fmt_age(ok_at, now)
                    clk_s = datetime.fromtimestamp(ok_at).strftime("%H:%M")
                    if age > 20 * 60:
                        out.append(f"⚠ STALE {age_s} ago ({clk_s}) · RPO >20m", style="bold #ffc777")
                    else:
                        out.append(f"✔ OK {age_s} ago ({clk_s})", style="bold #73daca")
                else:
                    out.append("✔ OK", style="bold #73daca")
            elif st == "err":
                err_clk = datetime.fromtimestamp(att_at).strftime("%H:%M") if att_at > 0 else "--:--"
                ok_part = f" · last OK {fmt_age(ok_at, now)} ago" if ok_at > 0 else " · no prior OK"
                out.append(f"✖ ERR rc={sd.get('rc', 1)} ({err_clk}){ok_part}", style="bold #ff757f")
            elif st == "armed":
                out.append("⏳ ARMED (waiting for first cycle)", style="#7dcfff")
            elif st == "wait_src":
                out.append("⏳ WAIT_SRC (source dir missing)", style="#ffc777")
            else:
                if vm_age_h >= 0.5:
                    out.append("⚠ NO WATCH-SYNC FOUND (>30m VM!)", style="bold #ff757f")
                else:
                    out.append("none (no last_sync.json)", style="#565f89")

            if cyc > 0:
                out.append(f" · #{cyc}", style="#a9b1d6")
            if el > 0:
                out.append(f" · {el}s", style="#565f89")
            if sd.get("final"):
                out.append(" · FINAL", style="bold #7dcfff")

        if vm_age_h > 0:
            eta_rem_m = (
                max(0.0, (float(active_rec["eta_at"]) - now) / 60.0)
                if isinstance(active_rec, dict) and active_rec.get("eta_at")
                else None
            )
            rot = cb.assess_vm_rotation(vm_age_h, eta_rem_m)
            rstate = rot["state"]
            if rstate == "roll_now":
                out.append(f"  [⚠ VM {vm_age_h:.1f}h ≥12h PayG! ROLL NOW!]", style="bold #ff757f")
            elif rstate == "roll_due":
                out.append(f"  [⚠ VM {vm_age_h:.1f}h ≥11h · ROLL_DUE!]", style="bold #ff9e64")
            elif rstate == "remind":
                out.append(f"  [VM {vm_age_h:.1f}h ≥10h · remind only, roll @11h]", style="#ffc777")
            elif rstate == "finish_in_place":
                out.append(f"  [VM {vm_age_h:.1f}h · ~{int(round(eta_rem_m or 0))}m left, finish in place]", style="#9ece6a")
            else:
                out.append(f"  [VM {vm_age_h:.1f}h/11h]", style="#565f89")

        line2_parts: list[tuple[str, str]] = []
        dst = str(sd.get("dst") or "").strip() if sd else ""
        detail = str(sd.get("detail") or "").strip() if sd else ""
        spath = str(sd.get("status_path") or "").strip() if sd else ""
        if dst:
            line2_parts.append((f"  → {dst}", "#7dcfff"))
        if detail:
            line2_parts.append((f"  ·  {detail}" if dst else f"  {detail}", "bold #ff757f" if sd.get("status") == "err" else "#a9b1d6"))
        elif spath and not dst:
            line2_parts.append((f"  ({spath})", "#565f89"))
        if line2_parts:
            out.append("\n")
            for txt_p, sty_p in line2_parts:
                out.append(txt_p, style=sty_p)

        st_w.update(out)

    def _render_telemetry(self) -> None:
        raw_target = self.pinned_session or self.selected_session
        s_obj = next((s for s in self.snapshot.sessions if s.name == raw_target), None) if raw_target else None
        target = raw_target if s_obj is not None else ""
        now = time.time()

        hdr = Text()
        if not target:
            if self.pinned_session:
                hdr.append(f"📌 PINNED session '{self.pinned_session}' is offline (ended or reclaimed).\n", style="bold #ffc777")
                hdr.append("Press [b] to unpin, or wait for a new session with the same name.", style="#565f89")
            else:
                hdr.append("No owned local session selected.\n", style="#565f89")
                hdr.append("Tip: run `colab new -s <owner>-<task>` or press ↑/↓ on a named session.", style="#565f89")
            self.query_one("#tel-header", Static).update(hdr)
            self._render_tel_sync("", None, None, None, now)
            self.query_one("#tel-bars", Static).update(Text("  Waiting for an owned session to monitor...", style="#565f89"))
            self.query_one("#tel-procs", Static).update("")
            self.query_one("#vram-spark", Sparkline).data = []
            self.query_one("#gpu-spark", Sparkline).data = []
            return

        tel = self.telemetry_cache.get(target)
        active_rec = next(
            (r for r in self.snapshot.active_tasks.values() if r.get("session") == target or (s_obj and s_obj.endpoint and r.get("endpoint") == s_obj.endpoint)),
            None,
        )
        pin_badge = "📌 PINNED" if self.pinned_session == target else "🎯 SELECTED"
        auto_badge = f"auto:{self.gpu_interval_sec}s" if self.auto_gpu else "auto:OFF"

        hdr.append(f"{pin_badge} ", style="bold #bb9af7")
        hdr.append(target, style="bold #ffffff")
        if s_obj:
            if s_obj.account:
                hdr.append(f"@{s_obj.account}", style="bold #7dcfff")
            hw_s = f"{s_obj.hardware}-HM" if s_obj.shape == "High-RAM" else s_obj.hardware
            hdr.append(f"  [{hw_s} · ~{s_obj.est_cu_hr:.2f}/h]", style="#7aa2f7")
            vkey = s_obj.endpoint or f"sess:{s_obj.name}"
            cur_tid = str(active_rec.get("task", "")) if active_rec else ""
            sync_rec = self._lookup_sync_rec(target, s_obj.endpoint, cur_tid)
            vm_born = self._resolve_vm_born(s_obj, active_rec, sync_rec, tel)
            if vm_born > 0:
                boot_clk = datetime.fromtimestamp(vm_born).strftime("%H:%M")
                up_badge = _uptime_badge(vm_born, now)
                hdr.append("  [Up ", style="#565f89")
                hdr.append(up_badge.plain, style=up_badge.style)
                hdr.append(f" · boot {boot_clk}]", style="#565f89")
            ret_pins = [
                str(p.get("task") or "")
                for p in self.snapshot.vm_return_queue.get(vkey, [])
                if isinstance(p, dict) and p.get("task") and p.get("task") != cur_tid
            ]
            if ret_pins:
                hdr.append(f"  [next→{ret_pins[0]}]", style="bold #73daca")
            pre_rec = self.snapshot.prestage_for.get(vkey)
            if isinstance(pre_rec, dict) and pre_rec.get("task") and pre_rec.get("task") != cur_tid:
                hdr.append(f"  [prestage→{pre_rec['task']}]", style="bold #7dcfff")
        hdr.append("\n")
        if tel:
            age_s = fmt_age(tel.probed_at, now)
            if tel.status == "ok":
                hdr.append(f"GPU: {tel.gpu_name or 'CPU-only'}", style="#73daca")
                hdr.append("\n")
                if active_rec and ("progress_pct" in active_rec or active_rec.get("stage")):
                    st_lbl = f" {active_rec['stage']}" if active_rec.get("stage") else ""
                    pct_s = f"{float(active_rec.get('progress_pct', 0)):.0f}%"
                    eta_s = f" {fmt_eta_short(float(active_rec['eta_at']), now)}" if active_rec.get("eta_at") else ""
                    hdr.append(f"{pct_s}{eta_s}{st_lbl}", style="bold #ffc777" if active_rec.get("phase") == "sync" else "bold #73daca")
                    hdr.append("  ·  ", style="#565f89")
                elif active_rec and active_rec.get("phase") == "dev":
                    dev_lbl = str(active_rec.get("note") or "companion env debug")
                    hdr.append(f"[DEV] {dev_lbl}", style="bold #7dcfff")
                    hdr.append("  ·  ", style="#565f89")
                hdr.append(f"probed {age_s} ago", style="#565f89")
                if tel.via == "rest":
                    hdr.append(" · via REST", style="#73daca")
                elif tel.via == "exec":
                    if "429" in tel.message:
                        hdr.append(" · via exec (SSH 429)", style="#ffc777")
                    else:
                        hdr.append(" · via exec", style="#7dcfff")
                else:
                    hdr.append(" · via ssh", style="#565f89")
                hdr.append(f" · {auto_badge}", style="#565f89")
                is_dev_task = bool(active_rec and active_rec.get("phase") == "dev")
                idle_sec = self._idle_seconds(target, now)
                if (
                    self.idle_alert_sec > 0
                    and not is_dev_task
                    and tel.vram_total_mib > 0
                    and tel.gpu_util < 5.0
                    and idle_sec >= self.idle_alert_sec
                ):
                    idle_m = int(idle_sec // 60)
                    wait_cnt = len(self.snapshot.waiters)
                    if wait_cnt > 0:
                        hdr.append(
                            f"\n⚠ IDLE {idle_m}m (GPU <5%) · {wait_cnt} waiter(s) queued — run `colab-board yield`",
                            style="bold #ff757f",
                        )
                    else:
                        hdr.append(
                            f"\n⚠ IDLE {idle_m}m (GPU <5%) — run `colab-board yield` if pausing >10m",
                            style="bold #ffc777",
                        )
            elif tel.status == "busy_429":
                hdr.append(f"⚠ {tel.message}", style="bold #ffc777")
                hdr.append(f" ({age_s} ago · {auto_badge})", style="#565f89")
            else:
                hdr.append(f"⚠ {tel.message}", style="#ff757f")
                hdr.append(f" · press [g] to retry ({auto_badge})", style="#565f89")
        else:
            hdr.append(f"Not probed yet · press [g] to query resources ({auto_badge})", style="#565f89")
        if active_rec and active_rec.get("health"):
            h_val = str(active_rec.get("health") or "").lower()
            h_note = str(active_rec.get("health_note") or "").strip()
            h_age = f" ({fmt_age(float(active_rec['health_at']), now)} ago)" if active_rec.get("health_at") else ""
            if h_val == "abort":
                hdr.append(
                    f"\n🚨 HEALTH ABORT{h_age}: {h_note or 'run colab-sync inspect — stop & diagnose'}",
                    style="bold #ff757f",
                )
            elif h_val == "warn":
                hdr.append(
                    f"\n⚠ HEALTH WARN{h_age}: {h_note or 'check outputs & metrics via colab-sync inspect'}",
                    style="bold #ffc777",
                )
            elif h_val == "ok":
                hdr.append(
                    f"\n✓ HEALTH OK{h_age}{(': ' + h_note) if h_note else ''}",
                    style="#73daca",
                )
        self.query_one("#tel-header", Static).update(hdr)
        self._render_tel_sync(target, s_obj, tel, active_rec, now)

        # Bars
        bars = Text()
        if tel and tel.vram_total_mib > 0:
            vram_pct = tel.vram_used_mib / tel.vram_total_mib * 100.0
            pwr_pct = (tel.power_w / tel.power_cap_w * 100.0) if tel.power_cap_w > 0 else 0.0
            bars.append("GPU Util  ", style="#7aa2f7")
            bars.append_text(bar_text(tel.gpu_util, 20))
            temp_s = f"   {tel.temp_c:.0f}°C" if tel.temp_c > 0 else ""
            bars.append(f"  {tel.gpu_util:5.1f}%{temp_s}\n", style="bold #c0caf5")

            bars.append("VRAM      ", style="#7aa2f7")
            bars.append_text(bar_text(vram_pct, 20))
            bars.append(
                f"  {fmt_gib(tel.vram_used_mib):>5s}/{fmt_gib(tel.vram_total_mib)} ({vram_pct:4.1f}%)\n",
                style="bold #c0caf5",
            )

            if tel.power_cap_w > 0:
                bars.append("Power     ", style="#7aa2f7")
                bars.append_text(bar_text(pwr_pct, 20))
                bars.append(f"  {tel.power_w:5.0f}/{tel.power_cap_w:.0f}W\n", style="#c0caf5")
            elif tel.ram_total_gb > 0:
                bars.append("Host RAM  ", style="#7aa2f7")
                bars.append_text(bar_text(tel.ram_pct, 20))
                bars.append(f"  {tel.ram_used_gb:4.1f}/{tel.ram_total_gb:.0f}G ({tel.ram_pct:4.1f}%)\n", style="#c0caf5")
            else:
                bars.append("Power     ", style="#565f89"); bars.append_text(bar_text(0, 20)); bars.append("   --\n", style="#565f89")

            bars.append("/content  ", style="#7aa2f7")
            bars.append_text(bar_text(tel.disk_pct, 20))
            bars.append(f"  {tel.disk_used_gb:4.1f}/{tel.disk_total_gb:.0f}G ({tel.disk_pct:4.1f}%)\n", style="#c0caf5")
        elif tel and tel.status == "ok":
            bars.append("No NVIDIA GPU reported on this runtime (CPU instance).\n", style="#565f89")
            if tel.ram_total_gb > 0:
                bars.append("Host RAM  ", style="#7aa2f7")
                bars.append_text(bar_text(tel.ram_pct, 20))
                bars.append(f"  {tel.ram_used_gb:4.1f}/{tel.ram_total_gb:.0f}G ({tel.ram_pct:4.1f}%)\n", style="#c0caf5")
            if tel.disk_total_gb > 0:
                bars.append("/content  ", style="#7aa2f7")
                bars.append_text(bar_text(tel.disk_pct, 20))
                bars.append(f"  {tel.disk_used_gb:4.1f}/{tel.disk_total_gb:.0f}G ({tel.disk_pct:4.1f}%)\n", style="#c0caf5")
        else:
            bars.append("GPU Util  ", style="#565f89"); bars.append_text(bar_text(0, 20)); bars.append("   --\n", style="#565f89")
            bars.append("VRAM      ", style="#565f89"); bars.append_text(bar_text(0, 20)); bars.append("   --\n", style="#565f89")
            bars.append("Host RAM  ", style="#565f89"); bars.append_text(bar_text(0, 20)); bars.append("   --\n", style="#565f89")
            bars.append("/content  ", style="#565f89"); bars.append_text(bar_text(0, 20)); bars.append("   --\n", style="#565f89")
        self.query_one("#tel-bars", Static).update(bars)

        vh = list(self.vram_hist.get(target, []))
        gh = list(self.gpu_hist.get(target, []))
        self.query_one("#vram-spark", Sparkline).data = _spark_series(vh)
        self.query_one("#gpu-spark", Sparkline).data = _spark_series(gh)

        # GPU Processes
        procs = Text()
        procs.append("GPU Compute Processes\n", style="bold #7aa2f7")
        if tel and tel.gpu_procs:
            for pid, pname, mem in tel.gpu_procs[:4]:
                procs.append(f"  pid={pid:<7s} {mem:>10s}  {pname}\n", style="#c0caf5")
        elif tel and tel.via == "rest" and tel.status == "ok":
            procs.append("  (REST fast probe — zero SSH/kernel; --probe-via exec for PIDs)\n", style="#565f89")
        else:
            procs.append("  (idle or not probed)\n", style="#565f89")
        self.query_one("#tel-procs", Static).update(procs)

        # Log tail (prefer remote probe tail; fallback to ~/colab-runs/<session>.log)
        log_title = self.query_one("#tel-log-title", Static)
        log_view = self.query_one("#tel-log", RichLog)
        log_view.clear()
        if tel and tel.log_tail:
            log_title.update(Text(f"Recent Log ({tel.log_source or self.remote_log})"))
            for ln in tel.log_tail:
                log_view.write(ln)
        else:
            task_name = str(active_rec.get("task", "")) if active_rec else ""
            src, tail = read_local_log_tail(target, task_name=task_name)
            if tail:
                log_title.update(Text(f"Local Log ({src})"))
                for ln in tail:
                    log_view.write(ln)
            else:
                log_title.update(Text(f"Recent Log ({self.remote_log} · press [g] to pull)"))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab-Team dashboard: btop-style read-only Textual TUI for Google Colab teams")
    ap.add_argument("--owner", default=default_owner(), help="Your <owner> prefix (default: $COLAB_OWNER > $SUDO_USER > $USER)")
    ap.add_argument("--session", "-s", default="", help="Pin telemetry panel to a specific session name")
    ap.add_argument("--me", action="store_true", help="Start filtered to your own <owner> tasks & sessions")
    ap.add_argument("--interval", type=int, default=10, help="Account/board refresh interval in seconds (default: 10)")
    ap.add_argument("--gpu-interval", type=int, default=60, help="Auto GPU telemetry probe interval in seconds, 0=manual (default: 60)")
    ap.add_argument("--sync-interval", type=int, default=30, help="Auto all-session REST HF sync sweep interval in seconds, 0=disabled (default: 30)")
    ap.add_argument("--idle-alert-min", type=float, default=10.0, help="Warn when GPU util stays <5%% for >=N minutes (default: 10, 0=disabled)")
    ap.add_argument(
        "--probe-via",
        choices=("rest", "exec", "auto", "ssh"),
        default="rest",
        help="Telemetry transport: rest (HTTP /api/colab/resources + /files tail, zero SSH/kernel, exec fallback; default), exec, auto, or ssh",
    )
    ap.add_argument("--remote-log", default="/content/run.log", help="Remote log path to tail on GPU probe")
    ap.add_argument("--board-file", default="", help="Path to shared/local board.json (default: $COLAB_BOARD_FILE)")
    ap.add_argument("--account", default="", help="Filter dashboard to a specific configured Colab account profile")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    app = ColabTopApp(
        me_owner=re.sub(r"[^a-z0-9]", "", args.owner.lower()) or default_owner(),
        initial_session=args.session,
        me_only=args.me,
        refresh_sec=args.interval,
        gpu_interval_sec=args.gpu_interval,
        sync_interval_sec=args.sync_interval,
        idle_alert_min=args.idle_alert_min,
        probe_via=args.probe_via,
        remote_log=args.remote_log,
        board_file=Path(args.board_file).expanduser() if args.board_file else None,
        account_filter=args.account,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
