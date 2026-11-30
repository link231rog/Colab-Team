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
  4. Bound / selected session live GPU util, VRAM, power, temp, disk, processes & log tail
     (throttled `colab ssh` probe with graceful 429 skip)
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from typing import Any

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import DataTable, Footer, RichLog, Sparkline, Static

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


def colab_cmd(*args: str) -> list[str]:
    """Build a `colab` CLI command, honoring optional COLAB_CLI_AUTH (e.g. 'adc')."""
    auth = os.environ.get("COLAB_CLI_AUTH", "").strip().lower()
    if auth in ("adc", "oauth2"):
        return ["colab", "--auth", auth, *args]
    return ["colab", *args]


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
    filled = int(round(pct / 100.0 * 5))
    phase = str(rec.get("phase") or "run")
    eta_at = float(rec.get("eta_at") or 0.0)
    overdue = eta_at > 0 and now > eta_at
    bar_col = "#ffc777" if (phase == "sync" or overdue) else "#73daca"
    t = Text()
    t.append("█" * filled, style=bar_col)
    t.append("░" * (5 - filled), style="#292e42")
    t.append(f" {pct:2.0f}%", style="bold #c0caf5")
    if eta_at > 0:
        t.append(f" {fmt_eta_short(eta_at, now)}", style="bold #ffc777" if (phase == "sync" or overdue) else "#7aa2f7")
    return t


def compact_task_label(owner: str, task: str, session: str, is_unknown: bool, endpoint: str) -> str:
    if is_unknown:
        return f"[?] {endpoint[:13]}"
    lbl = task or session
    pref = f"{owner}-"
    if owner and owner != "?" and lbl.startswith(pref) and len(lbl) > len(pref):
        lbl = lbl[len(pref):]
    return lbl if len(lbl) <= 15 else (lbl[:14] + "…")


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


@dataclass
class BoardSnapshot:
    fetched_at: float = 0.0
    balance: float | None = None
    usage_rate: float = 0.0
    active_count: int = 0
    today_spend: float | None = None
    burn_history: list[float] = field(default_factory=list)
    sessions: list[LiveSession] = field(default_factory=list)
    active_tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    offers: dict[str, dict[str, Any]] = field(default_factory=dict)
    waiters: dict[str, dict[str, Any]] = field(default_factory=dict)
    cooldown_until: float = 0.0
    cooldown_reason: str = ""
    error: str = ""


@dataclass
class GpuTelemetry:
    session: str
    probed_at: float = 0.0
    status: str = "idle"  # ok | busy_429 | error | skipped
    message: str = ""
    gpu_name: str = ""
    gpu_util: float = 0.0
    vram_used_mib: float = 0.0
    vram_total_mib: float = 0.0
    temp_c: float = 0.0
    power_w: float = 0.0
    power_cap_w: float = 0.0
    disk_used_gb: float = 0.0
    disk_total_gb: float = 0.0
    disk_pct: float = 0.0
    gpu_procs: list[tuple[str, str, str]] = field(default_factory=list)
    log_source: str = ""
    log_tail: list[str] = field(default_factory=list)


def read_board_json(board_file: Path) -> dict[str, Any]:
    empty: dict[str, Any] = {"active": {}, "waiters": {}, "offers": {}}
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
    return {
        "active": raw.get("active", {}) if isinstance(raw.get("active"), dict) else {},
        "waiters": raw.get("waiters", {}) if isinstance(raw.get("waiters"), dict) else {},
        "offers": raw.get("offers", {}) if isinstance(raw.get("offers"), dict) else {},
        "cooldown_until": float(raw.get("cooldown_until") or 0.0),
        "cooldown_reason": str(raw.get("cooldown_reason") or ""),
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
        diff = today_balances[0] - today_balances[-1]
        today_spend = max(0.0, diff)
    return sampled, today_spend


def fetch_snapshot(
    board_file: Path,
    sessions_file: Path,
    colab_log: Path,
    skip_live_cli: bool = False,
) -> BoardSnapshot:
    snap = BoardSnapshot(fetched_at=time.time())
    board = read_board_json(board_file)
    snap.active_tasks = board["active"]
    snap.offers = board["offers"]
    snap.waiters = board["waiters"]
    snap.cooldown_until = float(board.get("cooldown_until") or 0.0)
    snap.cooldown_reason = str(board.get("cooldown_reason") or "")
    snap.burn_history, snap.today_spend = parse_colab_log_history(colab_log)

    if skip_live_cli:
        return snap

    local_meta = read_local_sessions_meta(sessions_file)
    # 1. colab usage
    try:
        ru = subprocess.run(colab_cmd("usage"), capture_output=True, text=True, timeout=15)
        if ru.returncode == 0:
            for line in ru.stdout.splitlines():
                if m := re.search(r"Current balance:\s*([0-9.]+)", line):
                    snap.balance = float(m.group(1))
                elif m := re.search(r"Usage rate:\s*([0-9.]+)/hr", line):
                    snap.usage_rate = float(m.group(1))
                elif m := re.search(r"Active assignments:\s*(\d+)", line):
                    snap.active_count = int(m.group(1))
        else:
            snap.error = (ru.stderr or ru.stdout).strip().splitlines()[-1] if (ru.stderr or ru.stdout).strip() else "colab usage failed"
    except Exception as exc:
        snap.error = f"colab usage: {exc}"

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

    # 2. colab sessions
    try:
        rs = subprocess.run(colab_cmd("sessions"), capture_output=True, text=True, timeout=15)
        if rs.returncode == 0:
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
                snap.sessions.append(
                    LiveSession(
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
                    )
                )
    except Exception as exc:
        if not snap.error:
            snap.error = f"colab sessions: {exc}"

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


def probe_session_gpu(session: str, remote_log: str = "/content/run.log") -> GpuTelemetry:
    """Single lightweight read-only `colab ssh` probe for GPU/VRAM/disk/log tail."""
    tel = GpuTelemetry(session=session, probed_at=time.time())
    probe_sh = f"""
echo "===GPU==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit --format=csv,noheader,nounits 2>/dev/null | head -n 1 || echo "NO_GPU"
echo "===PROCS==="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null | head -n 6 || true
echo "===DISK==="
df -B1 /content 2>/dev/null | tail -n 1 || true
echo "===LOGFILE==="
LF={shlex.quote(remote_log)}
if [ ! -f "$LF" ]; then
  LF=$(ls -t /content/*.log 2>/dev/null | head -n 1 || true)
fi
echo "${{LF:-NONE}}"
echo "===LOGTAIL==="
[ -n "${{LF:-}}" ] && [ -f "$LF" ] && tail -n 12 "$LF" 2>/dev/null || true
"""
    try:
        r = subprocess.run(
            colab_cmd("ssh", "-s", session, "--", "bash", "-lc", probe_sh),
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        tel.status = "error"
        tel.message = "SSH probe timeout (15s)"
        return tel
    except Exception as exc:
        tel.status = "error"
        tel.message = str(exc)
        return tel

    combined = (r.stderr or "") + "\n" + (r.stdout or "")
    if r.returncode != 0:
        if "429" in combined or "already-active-session" in combined:
            tel.status = "busy_429"
            tel.message = "SSH tunnel busy (429) — skipped safely"
        else:
            last = next((ln.strip() for ln in reversed(combined.splitlines()) if ln.strip()), f"exit {r.returncode}")
            tel.status = "error"
            tel.message = last[:120]
        return tel

    sections: dict[str, list[str]] = {}
    cur = ""
    for line in r.stdout.splitlines():
        if line.startswith("===") and line.endswith("==="):
            cur = line.strip("=")
            sections[cur] = []
        elif cur:
            sections[cur].append(line)

    gpu_lines = sections.get("GPU", [])
    if gpu_lines and gpu_lines[0].strip() != "NO_GPU":
        parts = [p.strip() for p in gpu_lines[0].split(",")]
        if len(parts) >= 7:
            tel.gpu_name = parts[0]
            def _flt(s: str) -> float:
                try:
                    return float(s)
                except ValueError:
                    return 0.0
            tel.gpu_util = _flt(parts[1])
            tel.vram_used_mib = _flt(parts[2])
            tel.vram_total_mib = _flt(parts[3])
            tel.temp_c = _flt(parts[4])
            tel.power_w = _flt(parts[5])
            tel.power_cap_w = _flt(parts[6])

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
    tel.log_tail = [ln[:140] for ln in sections.get("LOGTAIL", [])]
    tel.status = "ok"
    return tel


class SnapshotLoaded(Message):
    def __init__(self, snapshot: BoardSnapshot) -> None:
        super().__init__()
        self.snapshot = snapshot


class TelemetryLoaded(Message):
    def __init__(self, telemetry: GpuTelemetry) -> None:
        super().__init__()
        self.telemetry = telemetry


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
        height: 5;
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
        height: 3;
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
        width: 54%;
        height: 1fr;
        margin-right: 1;
    }

    #right-col {
        width: 46%;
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
        height: 3;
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
        height: 6;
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
        remote_log: str = "/content/run.log",
        board_file: Path | None = None,
        sessions_file: Path | None = None,
        colab_log: Path | None = None,
        initial_snapshot: BoardSnapshot | None = None,
        mock_probe_fn: Any = None,
    ) -> None:
        super().__init__()
        self.me_owner = me_owner
        self.pinned_session = initial_session
        self.selected_session = initial_session
        self.owner_filter: str = me_owner if me_only else "ALL"
        self.refresh_sec = max(3, refresh_sec)
        self.gpu_interval_sec = max(0, gpu_interval_sec)
        self.auto_gpu = gpu_interval_sec > 0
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
        self._mock_probe_fn = mock_probe_fn

        self.row_session_map: list[tuple[str, str, str]] = []  # (session_name, owner, task_name)
        self.telemetry_cache: dict[str, GpuTelemetry] = {}
        self.gpu_hist: dict[str, deque[float]] = {}
        self.vram_hist: dict[str, deque[float]] = {}
        self._last_gpu_probe: float = 0.0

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
        table.add_columns("Owner", "Task", "GPU", "State", "Progress", "CU/h")
        if self._skip_live:
            self._render_all()
            if self.selected_session or self._pick_default_target():
                self._trigger_gpu_probe(force=True)
        else:
            self._refresh_snapshot_worker()
            self.set_interval(self.refresh_sec, self._refresh_snapshot_worker)
            if self.gpu_interval_sec > 0:
                self.set_interval(10, self._maybe_auto_gpu_probe)

    # ---------- Workers ----------

    @work(exclusive=True, thread=True, group="snapshot")
    def _refresh_snapshot_worker(self) -> None:
        snap = fetch_snapshot(
            self.board_file,
            self.sessions_file,
            self.colab_log,
            skip_live_cli=self._skip_live,
        )
        self.post_message(SnapshotLoaded(snap))

    @work(exclusive=True, thread=True, group="gpu")
    def _probe_gpu_worker(self, session: str) -> None:
        if self._mock_probe_fn is not None:
            tel = self._mock_probe_fn(session)
        else:
            tel = probe_session_gpu(session, remote_log=self.remote_log)
        self.post_message(TelemetryLoaded(tel))

    def _maybe_auto_gpu_probe(self) -> None:
        if not self.auto_gpu or self.gpu_interval_sec <= 0:
            return
        if time.time() - self._last_gpu_probe >= self.gpu_interval_sec:
            self._trigger_gpu_probe(force=False)

    def _pick_default_target(self) -> str:
        if self.pinned_session and self._is_probeable(self.pinned_session):
            return self.pinned_session
        if self.selected_session and self._is_probeable(self.selected_session):
            return self.selected_session
        # Prefer active local GPU belonging to me_owner
        for s in self.snapshot.sessions:
            if s.is_local and not s.is_unknown and s.owner == self.me_owner:
                return s.name
        # Fallback to any locally named session
        for s in self.snapshot.sessions:
            if s.is_local and not s.is_unknown:
                return s.name
        return ""

    def _is_probeable(self, sess_name: str) -> bool:
        return any((s.is_local and not s.is_unknown and s.name == sess_name) for s in self.snapshot.sessions)

    def _trigger_gpu_probe(self, *, force: bool) -> None:
        target = self._pick_default_target()
        if not target:
            self._render_telemetry()
            return
        # On automatic ticks, only auto-probe my own sessions or explicitly pinned session
        if not force and target != self.pinned_session:
            s_obj = next((s for s in self.snapshot.sessions if s.name == target), None)
            if s_obj and s_obj.owner != self.me_owner:
                return
        self.selected_session = target
        self._last_gpu_probe = time.time()
        self._probe_gpu_worker(target)

    # ---------- Message handlers ----------

    @on(SnapshotLoaded)
    def handle_snapshot(self, msg: SnapshotLoaded) -> None:
        self.snapshot = msg.snapshot
        if not self.selected_session or not self._is_probeable(self.selected_session):
            self.selected_session = self._pick_default_target()
        self._render_all()
        if self._last_gpu_probe == 0.0 and self.selected_session:
            self._trigger_gpu_probe(force=False)

    @on(TelemetryLoaded)
    def handle_telemetry(self, msg: TelemetryLoaded) -> None:
        tel = msg.telemetry
        prev = self.telemetry_cache.get(tel.session)
        # On transient 429, preserve previous GPU metrics while updating status badge
        if tel.status == "busy_429" and prev and prev.status == "ok":
            prev.status = "busy_429"
            prev.message = tel.message
            prev.probed_at = tel.probed_at
        else:
            self.telemetry_cache[tel.session] = tel
            if tel.status == "ok" and tel.vram_total_mib > 0:
                vram_pct = tel.vram_used_mib / tel.vram_total_mib * 100.0
                self.gpu_hist.setdefault(tel.session, deque(maxlen=40)).append(tel.gpu_util)
                self.vram_hist.setdefault(tel.session, deque(maxlen=40)).append(vram_pct)
        self._render_telemetry()

    @on(DataTable.RowHighlighted)
    def handle_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        idx = event.cursor_row
        if 0 <= idx < len(self.row_session_map):
            sess_name, _owner, _task = self.row_session_map[idx]
            if sess_name and not self.pinned_session:
                self.selected_session = sess_name
                self._render_telemetry()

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

    def action_probe_gpu_now(self) -> None:
        self._trigger_gpu_probe(force=True)

    def action_toggle_auto_gpu(self) -> None:
        self.auto_gpu = not self.auto_gpu
        self._render_telemetry()

    def action_toggle_me_only(self) -> None:
        self.owner_filter = "ALL" if self.owner_filter == self.me_owner else self.me_owner
        self._render_users_and_sessions()
        self._render_handoff()

    def action_cycle_owner(self) -> None:
        owners = ["ALL"] + self._all_owners()
        cur = owners.index(self.owner_filter) if self.owner_filter in owners else 0
        self.owner_filter = owners[(cur + 1) % len(owners)]
        self._render_users_and_sessions()
        self._render_handoff()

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
        bal_s = f"{sn.balance:,.2f} CU" if sn.balance is not None else "—"
        usd_hr = sn.usage_rate * 0.10
        runway_s = "∞"
        if sn.balance is not None and sn.usage_rate > 0:
            hrs = sn.balance / sn.usage_rate
            runway_s = f"{hrs / 24:.1f}d" if hrs >= 48 else f"{hrs:.1f}h"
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
        slot_t.append(
            f"{sn.active_count} session{'s' if sn.active_count != 1 else ''}",
            style=cnt_style,
        )
        if sn.sessions:
            hw_counts: dict[str, int] = {}
            for s in sn.sessions:
                hw = s.hardware or "CPU"
                hw_counts[hw] = hw_counts.get(hw, 0) + 1
            hw_summary = " ".join(f"{k}×{v}" for k, v in hw_counts.items())
            slot_t.append(f" ({hw_summary})", style="#7aa2f7")
        if sn.offers:
            slot_t.append(f"   🟢 {len(sn.offers)} warm offer(s)", style="bold #73daca")
        if sn.waiters:
            slot_t.append(f"   ⏳ {len(sn.waiters)} waiting", style="bold #ffc777")
        now_t = time.time()
        if sn.cooldown_until > now_t:
            slot_t.append(f"   🛑 412 COOLDOWN {fmt_ttl(sn.cooldown_until, now_t)}", style="bold #ff757f")
        self.query_one("#slot-bar", Static).update(slot_t)

        spark = self.query_one("#burn-spark", Sparkline)
        spark.data = sn.burn_history if sn.burn_history else [0.0]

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
        table.clear()
        self.row_session_map = []

        # Index active board tasks by session name and endpoint
        sess_to_task: dict[str, dict[str, Any]] = {}
        ep_to_task: dict[str, dict[str, Any]] = {}
        for tid, rec in self.snapshot.active_tasks.items():
            if rec.get("session"):
                sess_to_task[str(rec["session"])] = rec
            if rec.get("endpoint"):
                ep_to_task[str(rec["endpoint"])] = rec

        now = time.time()
        # 1) Live sessions (sorted: me first, then known peers, then unknown)
        live_sorted = sorted(
            self.snapshot.sessions,
            key=lambda s: (0 if s.owner == self.me_owner else (2 if s.is_unknown else 1), s.owner, s.name),
        )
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
            if off and off.get("grace"):
                state_txt = Text("HOLD", style="bold #73daca")
                prog_txt = Text(f"FREE {fmt_ttl(float(off.get('expires_at', now)), now)}", style="bold #73daca")
            elif off:
                state_txt = Text("OFFER", style="bold #73daca")
                prog_txt = Text(f"→ {off.get('target') or 'free'}", style="#73daca")
            elif s.is_unknown:
                state_txt = Text("OTHER", style="#565f89")
                prog_txt = Text("—", style="#565f89")
            elif rec.get("phase") == "sync":
                state_txt = Text("SYNC", style="bold #ffc777")
                prog_txt = mini_progress_text(rec, now)
            elif not s.is_local:
                state_txt = Text("PEER", style="#7aa2f7")
                prog_txt = mini_progress_text(rec, now)
            else:
                state_txt = Text("RUN", style="bold #7aa2f7")
                prog_txt = mini_progress_text(rec, now)
            hw_lbl = f"{s.hardware}{'-HM' if s.shape == 'High-RAM' else ''}"
            table.add_row(ow_txt, display_name, hw_lbl, state_txt, prog_txt, f"{s.est_cu_hr:.2f}")
            self.row_session_map.append((s.name if (s.is_local and not s.is_unknown) else "", s.owner, str(rec.get("task", ""))))

        # 2) Waiting tasks from board.json
        for wid, w in sorted(self.snapshot.waiters.items(), key=lambda kv: float(kv[1].get("created_at", 0))):
            ow = str(w.get("owner", "?"))
            if self.owner_filter != "ALL" and ow != self.owner_filter:
                continue
            ow_txt = Text(f"★{ow}" if ow == self.me_owner else ow, style="bold #ffc777" if ow == self.me_owner else "#565f89")
            req_g = int(w.get("min_vram_mib", 0)) // 1024
            wait_s = Text(f"wait {fmt_age(float(w.get('created_at', now)), now)}", style="#ffc777")
            w_lbl = compact_task_label(ow, wid, wid, False, "")
            table.add_row(ow_txt, w_lbl, f"≥{req_g}G", Text("WAIT", style="bold #ffc777"), wait_s, "0.00")
            self.row_session_map.append(("", ow, wid))

        if not self.row_session_map:
            table.add_row("-", "(no sessions or tasks in filter)", "-", "-", "-", "-")

        if self.row_session_map and 0 <= prev_cursor < len(self.row_session_map):
            table.move_cursor(row=prev_cursor)

    def _render_handoff(self) -> None:
        now = time.time()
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
            t.append(f"   {o['session']}", style="bold #73daca")
            t.append(" → ", style="#c0caf5")
            if o.get("grace"):
                fallback_lbl = "FREE" if o.get("allow_team") else "SELF-HOLD"
            else:
                fallback_lbl = "(any team)" if o.get("allow_team") else "(same-owner)"
            t.append(f"{o.get('target') or fallback_lbl}", style="bold #ffc777")
            if o.get("grace"):
                t.append(" [HOLD]", style="bold #73daca")
            if o.get("allow_team"):
                t.append(" [TEAM]", style="bold #bb9af7")
            vram = int(o.get("vram_mib", 0))
            vram_s = fmt_gib(vram) if vram > 0 else "?"
            t.append(
                f" [{o.get('gpu') or '?'} {vram_s}] ttl {fmt_ttl(float(o.get('expires_at', now)), now)}\n",
                style="#a9b1d6",
            )

        t.append("\n⏳ WAITING QUEUE (FIFO) ", style="bold #ffc777")
        t.append(f"({len(waiters)})\n", style="#565f89")
        if not waiters:
            t.append("   Queue empty — tasks finish cleanly to SAFE_TO_STOP.\n", style="#565f89")
        for idx, w in enumerate(sorted(waiters, key=lambda x: float(x.get("created_at", now))), 1):
            t.append(f"   #{idx} {w['task']}", style="bold #c0caf5")
            req_g = int(w.get("min_vram_mib", 0)) / 1024.0
            t.append(
                f"  min≥{req_g:.0f}G  waited {fmt_age(float(w.get('created_at', now)), now)}"
                f"  ttl {fmt_ttl(float(w.get('expires_at', now)), now)}",
                style="#a9b1d6",
            )
            if w.get("note"):
                t.append(f"  · {w['note']}", style="#565f89")
            t.append("\n")

        self.query_one("#handoff-content", Static).update(t)

    def _render_telemetry(self) -> None:
        target = self.pinned_session or self.selected_session
        now = time.time()

        hdr = Text()
        if not target:
            hdr.append("No owned local session selected.\n", style="#565f89")
            hdr.append("Tip: run `colab new -s <owner>-<task>` or press ↑/↓ on a named session.", style="#565f89")
            self.query_one("#tel-header", Static).update(hdr)
            self.query_one("#tel-bars", Static).update(Text("  Waiting for an owned session to monitor...", style="#565f89"))
            self.query_one("#tel-procs", Static).update("")
            self.query_one("#vram-spark", Sparkline).data = [0.0]
            self.query_one("#gpu-spark", Sparkline).data = [0.0]
            return

        s_obj = next((s for s in self.snapshot.sessions if s.name == target), None)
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
            hw_s = f"{s_obj.hardware}-HM" if s_obj.shape == "High-RAM" else s_obj.hardware
            hdr.append(f"  [{hw_s} · ~{s_obj.est_cu_hr:.2f}/h]", style="#7aa2f7")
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
                hdr.append(f"probed {age_s} ago · {auto_badge}", style="#565f89")
            elif tel.status == "busy_429":
                hdr.append(f"⚠ {tel.message}", style="bold #ffc777")
                hdr.append(f" ({age_s} ago · {auto_badge})", style="#565f89")
            else:
                hdr.append(f"⚠ {tel.message}", style="#ff757f")
                hdr.append(f" · press [g] to retry ({auto_badge})", style="#565f89")
        else:
            hdr.append(f"Not probed yet · press [g] to query nvidia-smi ({auto_badge})", style="#565f89")
        self.query_one("#tel-header", Static).update(hdr)

        # Bars
        bars = Text()
        if tel and tel.vram_total_mib > 0:
            vram_pct = tel.vram_used_mib / tel.vram_total_mib * 100.0
            pwr_pct = (tel.power_w / tel.power_cap_w * 100.0) if tel.power_cap_w > 0 else 0.0
            bars.append("GPU Util  ", style="#7aa2f7")
            bars.append_text(bar_text(tel.gpu_util, 20))
            bars.append(f"  {tel.gpu_util:5.1f}%   {tel.temp_c:.0f}°C\n", style="bold #c0caf5")

            bars.append("VRAM      ", style="#7aa2f7")
            bars.append_text(bar_text(vram_pct, 20))
            bars.append(
                f"  {fmt_gib(tel.vram_used_mib):>5s}/{fmt_gib(tel.vram_total_mib)} ({vram_pct:4.1f}%)\n",
                style="bold #c0caf5",
            )

            bars.append("Power     ", style="#7aa2f7")
            bars.append_text(bar_text(pwr_pct, 20))
            bars.append(f"  {tel.power_w:5.0f}/{tel.power_cap_w:.0f}W\n", style="#c0caf5")

            bars.append("/content  ", style="#7aa2f7")
            bars.append_text(bar_text(tel.disk_pct, 20))
            bars.append(f"  {tel.disk_used_gb:4.1f}/{tel.disk_total_gb:.0f}G ({tel.disk_pct:4.1f}%)\n", style="#c0caf5")
        elif tel and tel.status == "ok":
            bars.append("No NVIDIA GPU reported on this runtime (CPU instance).\n", style="#565f89")
            if tel.disk_total_gb > 0:
                bars.append("/content  ", style="#7aa2f7")
                bars.append_text(bar_text(tel.disk_pct, 20))
                bars.append(f"  {tel.disk_used_gb:4.1f}/{tel.disk_total_gb:.0f}G ({tel.disk_pct:4.1f}%)\n", style="#c0caf5")
        else:
            bars.append("GPU Util  ", style="#565f89"); bars.append_text(bar_text(0, 20)); bars.append("   --\n", style="#565f89")
            bars.append("VRAM      ", style="#565f89"); bars.append_text(bar_text(0, 20)); bars.append("   --\n", style="#565f89")
            bars.append("Power     ", style="#565f89"); bars.append_text(bar_text(0, 20)); bars.append("   --\n", style="#565f89")
            bars.append("/content  ", style="#565f89"); bars.append_text(bar_text(0, 20)); bars.append("   --\n", style="#565f89")
        self.query_one("#tel-bars", Static).update(bars)

        vh = list(self.vram_hist.get(target, []))
        gh = list(self.gpu_hist.get(target, []))
        # Anchor flat non-zero histories at 0.0 so a steady 100% GPU/VRAM does not render as an empty baseline
        v_data = ([0.0] + vh) if (vh and min(vh) == max(vh) and vh[0] > 0) else (vh or [0.0])
        g_data = ([0.0] + gh) if (gh and min(gh) == max(gh) and gh[0] > 0) else (gh or [0.0])
        self.query_one("#vram-spark", Sparkline).data = v_data
        self.query_one("#gpu-spark", Sparkline).data = g_data

        # GPU Processes
        procs = Text()
        procs.append("GPU Compute Processes\n", style="bold #7aa2f7")
        if tel and tel.gpu_procs:
            for pid, pname, mem in tel.gpu_procs[:4]:
                procs.append(f"  pid={pid:<7s} {mem:>10s}  {pname}\n", style="#c0caf5")
        else:
            procs.append("  (idle or not probed)\n", style="#565f89")
        self.query_one("#tel-procs", Static).update(procs)

        # Log tail (prefer remote probe tail; fallback to ~/colab-runs/<session>.log)
        log_title = self.query_one("#tel-log-title", Static)
        log_view = self.query_one("#tel-log", RichLog)
        log_view.clear()
        if tel and tel.log_tail:
            log_title.update(f"Recent Log ({tel.log_source or self.remote_log})")
            for ln in tel.log_tail:
                log_view.write(ln)
        else:
            src, tail = read_local_log_tail(target)
            if tail:
                log_title.update(f"Local Log ({src})")
                for ln in tail:
                    log_view.write(ln)
            else:
                log_title.update(f"Recent Log ({self.remote_log} · press [g] to pull)")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab-Team dashboard: btop-style read-only Textual TUI for Google Colab teams")
    ap.add_argument("--owner", default=default_owner(), help="Your <owner> prefix (default: $COLAB_OWNER > $SUDO_USER > $USER)")
    ap.add_argument("--session", "-s", default="", help="Pin telemetry panel to a specific session name")
    ap.add_argument("--me", action="store_true", help="Start filtered to your own <owner> tasks & sessions")
    ap.add_argument("--interval", type=int, default=10, help="Account/board refresh interval in seconds (default: 10)")
    ap.add_argument("--gpu-interval", type=int, default=60, help="Auto GPU SSH probe interval in seconds, 0=manual (default: 60)")
    ap.add_argument("--remote-log", default="/content/run.log", help="Remote log path to tail on GPU probe")
    ap.add_argument("--board-file", default="", help="Path to shared/local board.json (default: $COLAB_BOARD_FILE)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    app = ColabTopApp(
        me_owner=re.sub(r"[^a-z0-9]", "", args.owner.lower()) or default_owner(),
        initial_session=args.session,
        me_only=args.me,
        refresh_sec=args.interval,
        gpu_interval_sec=args.gpu_interval,
        remote_log=args.remote_log,
        board_file=Path(args.board_file).expanduser() if args.board_file else None,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
