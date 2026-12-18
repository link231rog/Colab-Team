#!/usr/bin/env python3
"""Colab-Team high-tier GPU grabber & warm-handoff interceptor (stdlib only).

Defaults strictly to `G4` (96GB, min_vram=75000 MiB) with NO fallback to A100:
  - `A100 80GB` (`a100-hm` / `--high-mem`) is banned
  - `A100 40GB` (`--pools a100`, min_vram=38000 MiB) is strictly for standalone small experiments (<=40GB), never as a G4 fallback
  - Checks existing local session & instant `colab-board claim` first (0s reuse)
  - Pre-checks `eligibleGpus` once via `colab --logtostderr usage` to drop ineligible tiers
  - Probes pools in staggered fashion under a shared N-slot semaphore (`assign.lock.0..N-1`, 0660)
  - Full 30s server wait per miss (zero orphaned `[?]` VMs) with jittered backoff (12-25s, then 28-60s)
  - Polls `colab-board claim` with jitter (~5s) during backoff/cooldown to intercept warm handoffs
  - Anti-false-kill `nvidia-smi` verification (3 retries; keeps session on empty SSH return)
  - Trips exponential jittered team-wide cooldown on HTTP 412 + hard circuit breaker (--max-412 3)
  - Zero-token background wait with Webhook & Agent wakeup hooks (`codex`, `claude`, etc.)

Exit codes:
  0 = GRABBED or CLAIMED qualifying GPU
  1 = Reached --max-min / --max-rounds without acquiring (or interrupted by SIGINT/SIGTERM)
  2 = Triggered 412 / invalid args / ineligible pools / explicit --max-active cap
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
from dataclasses import dataclass, field
import fcntl
import json
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_board as cb  # noqa: E402

_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True

# pool_key -> (session_suffix, colab_new_flags, gpu_tag)
# NOTE: `a100-hm` (A100 80GB) is intentionally banned/removed (same ~11 CU/hr as G4 without native FP8 or 96GB/48vCPU).
POOL_SPECS: dict[str, tuple[str, list[str], str]] = {
    "g4": ("g4", ["--gpu", "G4"], "G4"),
    "a100": ("a100-40g", ["--gpu", "A100"], "A100"),
    "l4": ("l4", ["--gpu", "L4"], "L4"),
    "t4": ("t4", ["--gpu", "T4"], "T4"),
    "h100": ("h100", ["--gpu", "H100"], "H100"),
}

BANNED_A100_HM_POOLS = frozenset({"a100-hm", "a100_hm", "a100-80g", "a100_80g", "a100-80gb", "a100_80gb"})


def board_cli_path() -> Path:
    env_p = os.environ.get("COLAB_BOARD_CLI", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return Path(cb.__file__).resolve()


def lock_dir_path(account: str = "") -> tuple[Path, bool, str]:
    return cb.lock_dir_and_prefix(account=account)


def redact_url(url: str) -> str:
    """Strip secret path tokens, query params, and userinfo from webhook URLs before logging."""
    try:
        p = urllib.parse.urlparse(url)
        host = p.hostname or ""
        port = f":{p.port}" if p.port else ""
        if p.scheme and host:
            return f"{p.scheme}://{host}{port}/***"
    except Exception:
        pass
    return "<redacted-webhook-url>"


def default_lock_slots() -> int:
    raw = os.environ.get("COLAB_LOCK_SLOTS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 3


def default_cooldown_sec() -> float:
    raw = os.environ.get("COLAB_412_COOLDOWN_SEC", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return 180.0


def default_max_active() -> int:
    raw = os.environ.get("COLAB_MAX_ACTIVE", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return 2


def default_max_412() -> int:
    raw = os.environ.get("COLAB_MAX_CONSECUTIVE_412", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return 3


def _jittered_interval(base_sec: float, *, low_ratio: float = 0.75, high_ratio: float = 1.40, no_jitter: bool = False) -> float:
    if base_sec <= 0:
        return 0.0
    if no_jitter:
        return float(base_sec)
    return random.uniform(base_sec * low_ratio, base_sec * high_ratio)


def _compute_412_cooldown_sec(base_sec: float, consecutive_412: int, *, no_jitter: bool = False) -> float:
    """Exponential backoff with jitter on consecutive HTTP 412 responses."""
    if base_sec <= 0:
        return 0.0
    mult = min(4.0, 2.0 ** max(0, consecutive_412 - 1))
    factor = 1.0 if no_jitter else random.uniform(0.90, 1.40)
    return base_sec * mult * factor


def _compute_watch_deadline(start_t: float, max_min: float, *, single_shot: bool, no_jitter: bool = False) -> float:
    """Add random early convergence to watch deadline to avoid fixed-minute exit signatures."""
    if max_min <= 0:
        return 0.0
    raw_sec = max_min * 60.0
    if single_shot or no_jitter or raw_sec <= 5.0:
        return start_t + raw_sec
    lo = max(raw_sec * 0.85, raw_sec - 180.0)
    return start_t + random.uniform(lo, raw_sec)


def run_board(args: list[str]) -> subprocess.CompletedProcess[str]:
    cli = board_cli_path()
    if not cli.exists():
        return subprocess.CompletedProcess(args, 1, "", "board cli missing")
    return subprocess.run(
        [sys.executable, str(cli)] + args,
        capture_output=True,
        text=True,
        timeout=20,
    )


def try_claim_handoff(
    task_id: str, min_vram: int, *, exclude_session: str = "", account: str = ""
) -> tuple[str, int, str] | None:
    cmd = ["claim", task_id, "--min-vram", str(min_vram)]
    if exclude_session:
        cmd += ["--exclude-session", exclude_session]
    if account:
        cmd += ["--account", account]
    r = run_board(cmd)
    if r.returncode != 0:
        return None
    parts = r.stdout.strip().split()
    sess = parts[1] if len(parts) >= 2 else ""
    vram = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 0
    gpu = parts[3] if len(parts) >= 4 else "GPU"
    if r.stderr.strip():
        print(r.stderr.strip(), file=sys.stderr)
    return (sess, vram, gpu) if sess else None


def list_live_session_map(*, accounts: list[str] | None = None) -> tuple[set[str], dict[str, str]]:
    names: set[str] = set()
    by_acct: dict[str, str] = {}
    targets = accounts if accounts is not None else (cb.ordered_account_names(enabled_only=True) or [""])
    if len(targets) <= 1:
        acct = targets[0] if targets else ""
        try:
            cmd, env = cb.colab_exec_spec("sessions", account=acct)
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    m = re.match(r"^\[([^\]]+)\]\s+\S+", line.strip())
                    if m and m.group(1) != "?":
                        names.add(m.group(1))
                        if acct:
                            by_acct[m.group(1)] = acct
        except Exception:
            pass
        return names, by_acct

    def _query(acct: str) -> tuple[str, set[str]]:
        out: set[str] = set()
        try:
            cmd, env = cb.colab_exec_spec("sessions", account=acct)
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    m = re.match(r"^\[([^\]]+)\]\s+\S+", line.strip())
                    if m and m.group(1) != "?":
                        out.add(m.group(1))
        except Exception:
            pass
        return acct, out

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
        for acct, nms in pool.map(_query, targets):
            names.update(nms)
            for nm in nms:
                by_acct.setdefault(nm, acct)
    return names, by_acct


def list_live_session_names(*, account: str = "") -> set[str]:
    names, _ = list_live_session_map(accounts=[account] if account else None)
    return names


def check_existing_sessions(sess_names: list[str], live_names: set[str] | None = None) -> str | None:
    live = live_names if live_names is not None else list_live_session_names()
    for s in sess_names:
        if s in live:
            return s
    return None


def _resolve_roll_target(
    task_id: str,
    pools: list[str],
    live_names: set[str],
    *,
    roll_from: str,
) -> tuple[str, str, str]:
    """Resolve replacement task prefix and old active task when --roll-from is active."""
    old_task = ""
    base_busy = False
    try:
        with cb.locked_board(write=False) as st:
            for tid, rec in st.get("active", {}).items():
                if rec.get("session") == roll_from:
                    old_task = tid
                    break
            base_busy = task_id in st.get("active", {}) and st["active"][task_id].get("session") == roll_from
    except Exception:
        pass

    candidate_prefix = task_id
    for idx in range(2, 100):
        cand_names = [f"{candidate_prefix}-{POOL_SPECS[p][0]}" for p in pools]
        if roll_from not in cand_names and not any(n in live_names for n in cand_names):
            break
        candidate_prefix = f"{task_id}-r{idx}"

    board_task_id = candidate_prefix if base_busy else task_id
    return candidate_prefix, board_task_id, old_task


def session_reuse_status(sess: str, task_id: str) -> tuple[str, str]:
    """Check board.json before reusing a local session to avoid stealing a yielded/handed-off GPU."""
    ep = cb.lookup_local_endpoint(sess)
    try:
        with cb.locked_board(write=False) as st:
            for tid, rec in st.get("active", {}).items():
                if tid == task_id:
                    continue
                rec_sess = str(rec.get("session") or "")
                rec_ep = str(rec.get("endpoint") or "")
                if rec_sess == sess or (ep and rec_ep and rec_ep == ep):
                    return "active_other", tid
            for osess, off in st.get("offers", {}).items():
                off_ep = str(off.get("endpoint") or "")
                if osess == sess or (ep and off_ep and off_ep == ep):
                    return "offered", str(off.get("from_task") or "")
    except Exception:
        pass
    return "ok", ""


def preflight_usage(*, account: str = "") -> tuple[int | None, set[str]]:
    """Run one `colab --logtostderr usage` to get active count & ineligible GPU set."""
    active_cnt: int | None = None
    ineligible: set[str] = set()
    try:
        cmd, env = cb.colab_exec_spec("--logtostderr", "usage", account=account)
        r = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        m_act = re.search(r"Active assignments:\s*(\d+)", r.stdout)
        if m_act:
            active_cnt = int(m_act.group(1))
        combined = r.stderr + "\n" + r.stdout
        for line in combined.splitlines():
            s = line.strip()
            if '"ineligibleGpus"' in s and s.startswith("{"):
                try:
                    d = json.loads(s)
                    for g in d.get("ineligibleGpus") or []:
                        ineligible.add(str(g).upper())
                except Exception:
                    pass
    except Exception:
        pass
    return active_cnt, ineligible


@contextlib.contextmanager
def acquire_assign_slot(
    lock_dir: Path,
    shared: bool,
    slots: int,
    stagger_sec: float = 4.0,
    deadline: float = 0.0,
    *,
    lock_prefix: str = "assign.lock.",
    account: str = "",
    no_jitter: bool = False,
) -> Any:
    """Acquire 1 of N POSIX flock semaphore slots (`assign.lock.0..N-1` per account).

    Yields slot index (0..N-1), or None if deadline expired or an account 412 cooldown tripped.
    Applies startup jitter even on slot 0 and staggers higher slots to prevent burst signatures.
    """
    lock_dir.mkdir(parents=True, exist_ok=True)
    n_slots = max(1, slots)
    lf = None
    slot_idx: int | None = None
    try:
        while not _STOP_REQUESTED:
            rem_cd, _ = cb.get_cooldown(account=account)
            if rem_cd > 0:
                break
            openable = 0
            for idx in range(n_slots):
                lp = lock_dir / f"{lock_prefix}{idx}"
                try:
                    f = cb.open_lockfile(lp, shared)
                except PermissionError:
                    continue
                openable += 1
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    lf = f
                    slot_idx = idx
                    break
                except BlockingIOError:
                    f.close()
            if slot_idx is not None:
                break
            if openable == 0:
                print(
                    f">>> WARNING: no writable {lock_prefix}* slots in {lock_dir}; check group permissions (chmod 2770)",
                    file=sys.stderr,
                )
                break
            if deadline > 0 and time.time() >= deadline:
                break
            time.sleep(0.25)

        if slot_idx is not None and stagger_sec > 0 and not _STOP_REQUESTED and not no_jitter:
            if slot_idx == 0:
                delay = random.uniform(0.0, min(3.0, stagger_sec * 0.75))
            else:
                delay = random.uniform(stagger_sec * 0.7, stagger_sec * 1.3) * slot_idx + random.uniform(0.0, 1.5)
            if deadline > 0:
                delay = min(delay, max(0.0, deadline - time.time()))
            end_stagger = time.time() + max(0.0, delay)
            while not _STOP_REQUESTED and time.time() < end_stagger:
                time.sleep(min(0.25, max(0.0, end_stagger - time.time())))
        yield None if _STOP_REQUESTED else slot_idx
    finally:
        if lf is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            lf.close()


def probe_pools_locked(
    lock_dir: Path,
    shared: bool,
    slots: int,
    stagger_sec: float,
    deadline: float,
    tasks: list[tuple[str, str, list[str], str]],
    *,
    pool_stagger_sec: float = 2.5,
    lock_prefix: str = "assign.lock.",
    account: str = "",
    no_jitter: bool = False,
) -> tuple[list[tuple[str, str, str]], bool, bool]:
    """Run staggered cross-pool `colab new` under an N-slot account-wide semaphore.

    Staggers secondary pools by `pool_stagger_sec` and skips them if the preferred pool
    wins quickly or hits 412, preventing millisecond bursts & dual-win quick stops.
    Never kills an in-flight POST /tun/m/assign early to prevent orphaned `[?]` VMs.
    """
    base_env = os.environ.copy()
    base_env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    base_env["COLAB_CLI_RETRY_BACKOFF"] = "5"
    first_won_evt = threading.Event()
    stop_secondary_evt = threading.Event()

    def _is_412_text(out: str) -> bool:
        low = out.lower()
        return any(k in low for k in ("too many active sessions", "allocation refused", "precondition failed", "412"))

    def run_one(idx_item: tuple[int, tuple[str, str, list[str], str]]) -> tuple[str, str, str, int, str, bool]:
        idx, (pkey, sess, flags, gpu_tag) = idx_item
        if idx > 0 and pool_stagger_sec > 0 and not no_jitter:
            delay = random.uniform(pool_stagger_sec * 0.8, pool_stagger_sec * 1.8) * idx
            if deadline > 0:
                delay = min(delay, max(0.0, deadline - time.time()))
            end_wait = time.time() + max(0.0, delay)
            while not _STOP_REQUESTED and time.time() < end_wait:
                if first_won_evt.is_set() or stop_secondary_evt.is_set():
                    return pkey, sess, gpu_tag, -1, "skipped (sibling settled)", True
                time.sleep(min(0.2, max(0.0, end_wait - time.time())))
            if first_won_evt.is_set() or stop_secondary_evt.is_set() or _STOP_REQUESTED or cb.get_cooldown(account=account)[0] > 0:
                return pkey, sess, gpu_tag, -1, "skipped (sibling settled)", True
        cmd, cmd_env = cb.colab_exec_spec("new", "-s", sess, *flags, account=account, base_env=base_env)
        r = subprocess.run(cmd, env=cmd_env, capture_output=True, text=True)
        out = (r.stdout + "\n" + r.stderr).strip()
        if r.returncode == 0:
            first_won_evt.set()
        elif _is_412_text(out):
            stop_secondary_evt.set()
        return pkey, sess, gpu_tag, r.returncode, out, False

    with acquire_assign_slot(
        lock_dir,
        shared,
        slots,
        stagger_sec=stagger_sec,
        deadline=deadline,
        lock_prefix=lock_prefix,
        account=account,
        no_jitter=no_jitter,
    ) as slot_idx:
        if slot_idx is None:
            return [], False, True
        rem_cd, _ = cb.get_cooldown(account=account)
        if rem_cd > 0:
            return [], False, True
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(tasks))) as pool:
            results = list(pool.map(run_one, list(enumerate(tasks))))

    won: list[tuple[str, str, str]] = []
    hit_412 = False
    acct_prefix = f"{account}:" if account else ""
    for pkey, sess, gpu_tag, rc, out, skipped in results:
        if skipped:
            print(f"  [slot {acct_prefix}{slot_idx} | {pkey}] {out}", file=sys.stderr)
            continue
        last_line = out.splitlines()[-1] if out else ""
        print(f"  [slot {acct_prefix}{slot_idx} | {pkey}] rc={rc} | {last_line}", file=sys.stderr)
        if rc == 0:
            won.append((pkey, sess, gpu_tag))
        elif _is_412_text(out):
            hit_412 = True
    return won, hit_412, False


def _probe_vram_via_rest(
    sess: str,
    *,
    sessions_file: Path | None = None,
    account: str = "",
    retries: int = 3,
    retry_delay: float = 1.2,
    timeout_sec: float = 8.0,
) -> tuple[str, int]:
    """Fast (~1s) zero-SSH VRAM verification via Colab runtime proxy `/api/colab/resources`."""
    sf = sessions_file or cb.sessions_path(account=account)
    if not sf.exists():
        return "", 0
    try:
        meta_all = json.loads(sf.read_text(encoding="utf-8"))
        meta = meta_all.get(sess) if isinstance(meta_all, dict) else None
    except Exception:
        return "", 0
    if not isinstance(meta, dict):
        return "", 0
    proxy_url = str(meta.get("url") or "").strip().rstrip("/")
    proxy_token = str(meta.get("token") or "").strip()
    if not proxy_url or not proxy_token:
        return "", 0

    headers = {
        "X-Colab-Runtime-Proxy-Token": proxy_token,
        "X-Colab-Client-Agent": "colab-cli",
    }
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(f"{proxy_url}/api/colab/resources", headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace").lstrip()
            if raw.startswith(")]}'"):
                nl = raw.find("\n")
                raw = raw[nl + 1 :] if nl >= 0 else raw[4:]
            data = json.loads(raw)
            gpus = data.get("gpus") if isinstance(data, dict) else None
            if isinstance(gpus, list) and gpus and isinstance(gpus[0], dict):
                g = gpus[0]
                name = str(g.get("name") or "").strip()
                total_b = float(g.get("memoryTotalBytes") or 0.0)
                vram_mib = int(round(total_b / (1024**2))) if total_b > 0 else 0
                if vram_mib > 0:
                    return f"{name}, {vram_mib} (REST)", vram_mib
        except Exception:
            pass
        if attempt + 1 < retries and retry_delay > 0:
            time.sleep(retry_delay)
    return "", 0


def verify_vram_safe(
    sess: str,
    min_vram: int,
    retry_delay: float = 5.0,
    *,
    account: str = "",
    ban_a100_80g: bool = True,
) -> tuple[bool, int]:
    """Verify allocated GPU VRAM (fast REST `/api/colab/resources` first, SSH `nvidia-smi` fallback)."""
    info, vram = _probe_vram_via_rest(sess, account=account, retry_delay=min(retry_delay, 1.2))
    if vram <= 0:
        for attempt in range(3):
            try:
                cmd, env = cb.colab_exec_spec(
                    "ssh", "-s", sess, "--",
                    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits",
                    account=account,
                )
                r = subprocess.run(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                first = next((ln.strip() for ln in r.stdout.splitlines() if ln.strip()), "")
                if first:
                    info = first
                    parts = first.split(",")
                    if len(parts) >= 2:
                        digits = re.sub(r"[^0-9]", "", parts[1])
                        if digits and int(digits) > 0:
                            vram = int(digits)
                            break
            except Exception:
                pass
            if attempt < 2 and retry_delay > 0:
                time.sleep(retry_delay)

    print(f">>> [{sess}] Allocated: {info or 'unknown'} (VRAM={vram or 'unknown'} MiB)", file=sys.stderr)
    if vram <= 0:
        print(f">>> [{sess}] VRAM probe returned empty; keeping session to prevent false kill", file=sys.stderr)
        return True, 0
    if ban_a100_80g and "A100" in str(info or "").upper() and vram >= 70000:
        print(f">>> [{sess}] Allocated banned A100 80GB ({vram} MiB); stopping session", file=sys.stderr)
        stop_cmd, stop_env = cb.colab_exec_spec("stop", "-s", sess, account=account)
        subprocess.run(stop_cmd, env=stop_env, capture_output=True, text=True, timeout=20)
        return False, vram
    if min_vram <= 0 or vram >= min_vram:
        return True, vram
    print(f">>> [{sess}] Confirmed VRAM ({vram} MiB) below min ({min_vram} MiB); releasing session", file=sys.stderr)
    stop_cmd, stop_env = cb.colab_exec_spec("stop", "-s", sess, account=account)
    subprocess.run(stop_cmd, env=stop_env, capture_output=True, text=True, timeout=20)
    return False, vram


def sleep_with_handoff_watch(
    wait_sec: float,
    poll_sec: float,
    task_id: str,
    min_vram: int,
    deadline: float,
    *,
    exclude_session: str = "",
    account: str = "",
    no_jitter: bool = False,
) -> tuple[str, int, str] | None:
    """Sleep adaptively while checking `colab-board claim` with jittered polling."""
    end_t = min(time.time() + wait_sec, deadline) if deadline > 0 else (time.time() + wait_sec)
    while not _STOP_REQUESTED:
        claimed = try_claim_handoff(task_id, min_vram, exclude_session=exclude_session, account=account)
        if claimed is not None:
            return claimed
        rem = end_t - time.time()
        if rem <= 0:
            return None
        step = poll_sec if (no_jitter or poll_sec <= 0.5) else random.uniform(poll_sec * 0.85, poll_sec * 1.25)
        step_end = time.time() + min(step, rem)
        while not _STOP_REQUESTED and time.time() < step_end:
            time.sleep(min(0.5, max(0.0, step_end - time.time())))
    return None


def send_webhook(
    url: str,
    *,
    mode: str,
    task_id: str,
    owner: str,
    sess: str,
    gpu: str,
    vram_mib: int,
) -> bool:
    """POST structured GPU-ready event to a generic / Feishu / DingTalk / Slack webhook."""
    summary = (
        f"[colab-grab] GPU READY ({mode}) | task={task_id} | session={sess} "
        f"| gpu={gpu or '?'} | vram={vram_mib}MiB"
    )
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if "dingtalk.com" in host:
        payload: dict[str, Any] = {
            "msgtype": "text",
            "text": {"content": summary},
            "event": "gpu_ready",
            "mode": mode,
            "task": task_id,
            "owner": owner,
            "session": sess,
            "gpu": gpu,
            "vram_mib": vram_mib,
            "timestamp": int(time.time()),
        }
    else:
        payload = {
            "event": "gpu_ready",
            "mode": mode,
            "task": task_id,
            "owner": owner,
            "session": sess,
            "gpu": gpu,
            "vram_mib": vram_mib,
            "timestamp": int(time.time()),
            "msg_type": "text",
            "content": {"text": summary},
            "text": summary,
        }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    safe_url = redact_url(url)
    for attempt in range(2):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if 200 <= getattr(resp, "status", 200) < 300:
                    print(f">>> Webhook delivered ({resp.status}): {safe_url}", file=sys.stderr)
                    return True
        except Exception as exc:
            err_s = str(exc).replace(url, safe_url)
            print(f">>> Webhook failed (attempt {attempt+1}/2, {safe_url}): {err_s}", file=sys.stderr)
        if attempt == 0:
            time.sleep(1.5)
    return False


def run_wake_cmd(
    cmd_tpl: str,
    *,
    mode: str,
    task_id: str,
    owner: str,
    sess: str,
    gpu: str,
    vram_mib: int,
    account: str = "",
) -> bool:
    """Run caller-supplied wakeup command under caller's own OS user."""
    rendered = cmd_tpl
    for k, v in (
        ("{task}", task_id),
        ("{owner}", owner),
        ("{session}", sess),
        ("{gpu}", gpu or "GPU"),
        ("{vram}", str(vram_mib)),
        ("{mode}", mode),
        ("{account}", account),
    ):
        rendered = rendered.replace(k, shlex.quote(v))
    env = os.environ.copy()
    env.update(
        {
            "COLAB_GRAB_MODE": mode,
            "COLAB_GRAB_TASK": task_id,
            "COLAB_GRAB_OWNER": owner,
            "COLAB_GRAB_SESSION": sess,
            "COLAB_GRAB_GPU": gpu,
            "COLAB_GRAB_VRAM": str(vram_mib),
            "COLAB_GRAB_ACCOUNT": account,
        }
    )
    if account:
        env["COLAB_ACCOUNT"] = account
    try:
        r = subprocess.run(["bash", "-lc", rendered], env=env, capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            print(">>> Wake command succeeded (rc=0)", file=sys.stderr)
            return True
        err = (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else f"rc={r.returncode}"
        print(f">>> Wake command failed (rc={r.returncode}): {err}", file=sys.stderr)
    except Exception as exc:
        print(f">>> Wake command error: {exc}", file=sys.stderr)
    return False


def build_wake_prompt(
    args: argparse.Namespace,
    *,
    mode: str,
    task_id: str,
    sess: str,
    gpu: str,
    vram_mib: int,
    workdir: str,
    extra_note: str = "",
    account: str = "",
) -> str:
    """Build structured GPU-ready handoff prompt for woken coding agents."""
    user_prompt = (args.wake_prompt or "").strip()
    if args.wake_prompt_file:
        pf = Path(args.wake_prompt_file).expanduser()
        if pf.is_file():
            file_txt = pf.read_text(encoding="utf-8", errors="ignore").strip()
            user_prompt = f"{user_prompt}\n\n{file_txt}".strip() if user_prompt else file_txt
    lines = [
        f"[Colab-Team GPU READY ({mode})]",
        f"- task: {task_id}",
        f"- session: {sess}",
        *([f"- account: {account}"] if account else []),
        f"- gpu: {gpu or '?'} (VRAM={vram_mib} MiB)",
        f"- workdir: {workdir}",
        f"- protocol: Follow Colab-Team rules — verify `nvidia-smi`, strictly isolate project files/logs/tmp/venv inside `/content/{task_id}` and `/content/venvs/{task_id}` (shared `/content/hf_cache` OK; NEVER delete/modify peer workspaces or venvs), define pre-flight sanity/abort thresholds (`patrol_spec.json`), anchor on task completion (no per-task CU cap), run T+5m squeeze & active 10m patrols via `colab-sync inspect -s {sess} --update-board` auditing both outputs/data quality and metric trends (early-stop & fix/yield on data corruption or collapse), update `colab-board progress --health ok|warn|abort`, free VRAM (scrub tokens if shared) and run `colab-board yield` before >10m pauses, and release via `colab-board finish` only after off-machine HF sync is verified.",
        f"- off_machine_sync: Check HF buckets (`hf auth whoami && hf buckets list`) and inject token via stdin (`hf auth token | colab ssh -s {sess} -- 'mkdir -p ~/.cache/huggingface && umask 077 && cat > ~/.cache/huggingface/token'`) before private pulls/uploads; for >30m runs use `colab-sync launch -s {sess} <script> --remote-dir /content/{task_id} --sync-every 15 --sync-src /content/{task_id}/runs --sync-dst hf://buckets/<user>/<bucket>/{task_id}/runs`; for <=30m runs or before `yield`/`finish` flush outputs via `colab-sync watch-sync -s {sess} --src /content/{task_id}/outputs --dst hf://buckets/<user>/<bucket>/{task_id}/outputs --once`, verify `last_sync.json` `ok: true`, then pull locally at 0 CU (`hf buckets sync ...`).",
    ]
    if extra_note:
        lines.append(f"- companion_dev_l4: {extra_note}")
    if user_prompt:
        lines.append(f"- instructions:\n{user_prompt}")
    else:
        lines.append("- instructions: Take over this GPU session and continue the experiment.")
    return "\n".join(lines)


def run_wake_agent(
    args: argparse.Namespace,
    *,
    mode: str,
    task_id: str,
    owner: str,
    sess: str,
    gpu: str,
    vram_mib: int,
    extra_note: str = "",
    account: str = "",
) -> bool:
    """Painlessly wake Codex / Claude Code / Agy / T3 Code with structured GPU context.

    - `codex-queue` & `t3`: quick synchronous message delivery (verifies rc==0).
    - `codex`, `claude`, `agy`: detached background launch logging to ~/colab-runs/wake-<task>.log
      so long agent turns & 10-min patrols are never killed by a short timeout.
    """
    agent = (args.wake_agent or "").strip().lower()
    if not agent:
        return False

    workdir = str(Path(args.wake_workdir).expanduser().resolve()) if args.wake_workdir else os.getcwd()
    session_ref = (args.wake_session or "").strip()
    extra = shlex.split(args.wake_agent_args) if args.wake_agent_args else []
    prompt = build_wake_prompt(
        args,
        mode=mode,
        task_id=task_id,
        sess=sess,
        gpu=gpu,
        vram_mib=vram_mib,
        workdir=workdir,
        extra_note=extra_note,
        account=account,
    )

    if agent == "t3":
        tid = session_ref or (args.wake_t3 or "").strip()
        if not tid:
            print(">>> --wake-agent t3 failed: pass threadId via --wake-session or --wake-t3", file=sys.stderr)
            return False
        return run_wake_t3(tid, mode=mode, task_id=task_id, sess=sess, gpu=gpu, vram_mib=vram_mib, prompt_override=prompt)

    detached = True
    cmd: list[str]
    if agent == "codex-queue":
        detached = False
        if not session_ref:
            print(">>> --wake-agent codex-queue failed: requires --wake-session <thread_uuid_or_name>", file=sys.stderr)
            return False
        cmd = ["codex", "queue", "--thread", session_ref, "--message", prompt]
        if args.wake_workdir:
            cmd += ["-C", workdir]
        cmd += extra
    elif agent == "codex":
        if session_ref:
            if session_ref in ("last", "--last"):
                cmd = ["codex", "exec", "resume", "--last"] + extra + [prompt]
            else:
                cmd = ["codex", "exec", "resume", session_ref] + extra + [prompt]
        else:
            cmd = ["codex", "exec", "-C", workdir] + extra + [prompt]
    elif agent == "claude":
        if session_ref:
            if session_ref in ("last", "--continue", "-c"):
                cmd = ["claude", "-c", "-p"] + extra + [prompt]
            else:
                cmd = ["claude", "-r", session_ref, "-p"] + extra + [prompt]
        else:
            cmd = ["claude", "-p"] + extra + [prompt]
    elif agent == "agy":
        if session_ref:
            if session_ref in ("last", "--continue", "-c"):
                cmd = ["agy", "-c", "-p"] + extra + [prompt]
            else:
                cmd = ["agy", "-r", session_ref, "-p"] + extra + [prompt]
        else:
            cmd = ["agy", "-p"] + extra + [prompt]
    else:
        print(f">>> Unsupported --wake-agent: {agent}", file=sys.stderr)
        return False

    if not shutil.which(cmd[0]):
        print(f">>> --wake-agent {agent} failed: `{cmd[0]}` not found in PATH", file=sys.stderr)
        return False

    env = os.environ.copy()
    env.update(
        {
            "COLAB_GRAB_MODE": mode,
            "COLAB_GRAB_TASK": task_id,
            "COLAB_GRAB_OWNER": owner,
            "COLAB_GRAB_SESSION": sess,
            "COLAB_GRAB_GPU": gpu,
            "COLAB_GRAB_VRAM": str(vram_mib),
            "COLAB_GRAB_ACCOUNT": account,
        }
    )
    if account:
        env["COLAB_ACCOUNT"] = account

    if not detached:
        try:
            r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=25)
            if r.returncode == 0:
                print(f">>> Woke {agent} successfully (session={session_ref})", file=sys.stderr)
                return True
            err = (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else f"rc={r.returncode}"
            print(f">>> Failed to wake {agent} (rc={r.returncode}): {err}", file=sys.stderr)
        except Exception as exc:
            print(f">>> Error waking {agent}: {exc}", file=sys.stderr)
        return False

    # Detached background launch with dedicated 0600 log file
    log_path = (
        Path(args.wake_log).expanduser()
        if args.wake_log
        else (Path.home() / "colab-runs" / f"wake-{task_id}.log")
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lf = open(log_path, "a", encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(log_path, 0o600)
        lf.write(f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] wake-agent={agent} session={sess} workdir={workdir} ===\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=workdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        lf.close()
        # Brief 0.6s liveness check catches instant CLI-flag or startup failures
        time.sleep(0.6)
        rc = proc.poll()
        if rc is not None and rc != 0:
            tail = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-3:]
            print(f">>> {agent} exited immediately on startup (rc={rc}): {' | '.join(tail)}", file=sys.stderr)
            return False
        print(f">>> Woke {agent} in background (pid={proc.pid}, log={log_path})", file=sys.stderr)
        return True
    except Exception as exc:
        print(f">>> Failed to launch {agent}: {exc}", file=sys.stderr)
        return False


def run_wake_t3(
    thread_id: str,
    *,
    mode: str,
    task_id: str,
    sess: str,
    gpu: str,
    vram_mib: int,
    prompt_override: str = "",
) -> bool:
    """Wake an idle T3 Code thread via `acp-mcp-call t3_thread_send`."""
    node_bin = os.environ.get("T3_ACP_MCP_NODE", "").strip()
    entry = os.environ.get("T3_ACP_MCP_ENTRYPOINT", "").strip()
    if not node_bin:
        print(">>> --wake-t3 failed: T3_ACP_MCP_NODE env var is not set", file=sys.stderr)
        return False
    msg = prompt_override or (
        f"[Colab-Team] GPU READY ({mode}): task={task_id}, session={sess}, "
        f"gpu={gpu or '?'}, vram={vram_mib}MiB. Verify nvidia-smi, inject HF token & wire `colab-sync launch --sync-every 15 --sync-dst hf://buckets/...` (or `watch-sync --once` before finish), start periodic patrols using `colab-sync inspect -s {sess} --update-board` (audit data/output sanity & early-stop on corruption/collapse), and verify `last_sync.json` before `colab-board finish`."
    )
    payload = json.dumps({"threadId": thread_id, "message": msg, "mode": "auto"}, ensure_ascii=False)
    cmd = [node_bin] + ([entry] if entry else []) + ["acp-mcp-call", "t3_thread_send", payload]
    env = os.environ.copy()
    env["ELECTRON_RUN_AS_NODE"] = "1"
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
        if r.returncode == 0:
            print(f">>> Woke T3 thread: {thread_id}", file=sys.stderr)
            return True
        err = (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else f"rc={r.returncode}"
        print(f">>> Failed to wake T3 thread (rc={r.returncode}): {err}", file=sys.stderr)
    except Exception as exc:
        print(f">>> Error waking T3 thread: {exc}", file=sys.stderr)
    return False


def dispatch_wakeups(
    args: argparse.Namespace,
    *,
    mode: str,
    task_id: str,
    owner: str,
    sess: str,
    gpu: str,
    vram_mib: int,
    extra_note: str = "",
    account: str = "",
) -> bool:
    """Run configured wakeup hooks; returns True if no hooks configured or >=1 succeeded."""
    hooks_configured = bool(args.wake_agent or args.wake_webhook or args.wake_cmd or args.wake_t3)
    if not hooks_configured:
        return True
    any_ok = False
    if args.wake_agent:
        any_ok = run_wake_agent(
            args,
            mode=mode,
            task_id=task_id,
            owner=owner,
            sess=sess,
            gpu=gpu,
            vram_mib=vram_mib,
            extra_note=extra_note,
            account=account,
        ) or any_ok
    if args.wake_webhook:
        any_ok = send_webhook(
            args.wake_webhook,
            mode=mode,
            task_id=task_id,
            owner=owner,
            sess=sess,
            gpu=gpu,
            vram_mib=vram_mib,
        ) or any_ok
    if args.wake_t3 and (args.wake_agent or "").strip().lower() != "t3":
        acct_note = f"account={account}, " if account else ""
        any_ok = run_wake_t3(
            args.wake_t3,
            mode=mode,
            task_id=task_id,
            sess=sess,
            gpu=gpu,
            vram_mib=vram_mib,
            prompt_override=(
                f"[Colab-Team] GPU READY ({mode}): task={task_id}, session={sess}, {acct_note}gpu={gpu or '?'}, vram={vram_mib}MiB. {extra_note}".strip()
                if (extra_note or account)
                else ""
            ),
        ) or any_ok
    if args.wake_cmd:
        any_ok = run_wake_cmd(
            args.wake_cmd,
            mode=mode,
            task_id=task_id,
            owner=owner,
            sess=sess,
            gpu=gpu,
            vram_mib=vram_mib,
            account=account,
        ) or any_ok

    if not any_ok and args.on_wake_fail == "hold":
        grace_m = max(0.0, float(args.wake_fail_grace_min))
        print(
            f">>> All wake hooks failed with --on-wake-fail hold; entering {grace_m:g}m grace hold before auto-stop",
            file=sys.stderr,
        )
        fin_cmd = ["finish", task_id, "--session", sess, "--gpu", gpu, "--vram", str(vram_mib), "--grace-min", str(grace_m)]
        if account:
            fin_cmd += ["--account", account]
        if cb.is_shared_board() or cb.team_handoff_enabled(getattr(args, "allow_team", False)):
            fin_cmd.append("--allow-team")
        fin = run_board(fin_cmd)
        if fin.returncode in (0, 4):
            m_oid = re.search(r"offer_id=([a-f0-9]+)", fin.stdout)
            if m_oid:
                rp = run_board(["reap", task_id, "--session", sess, "--offer-id", m_oid.group(1), "--wait"])
                if rp.returncode == 3:
                    print(f">>> Grace hold expired unclaimed; safely stopping {sess}", file=sys.stderr)
                    stop_cmd, stop_env = cb.colab_exec_spec("stop", "-s", sess, account=account)
                    subprocess.run(stop_cmd, env=stop_env, capture_output=True, text=True, timeout=20)
        elif fin.returncode == 3:
            print(f">>> No waiters and zero grace hold; safely stopping {sess}", file=sys.stderr)
            stop_cmd, stop_env = cb.colab_exec_spec("stop", "-s", sess, account=account)
            subprocess.run(stop_cmd, env=stop_env, capture_output=True, text=True, timeout=20)
    elif not any_ok:
        print(
            f">>> WARNING: wake hook(s) failed; keeping live GPU [{sess}] (use --on-wake-fail hold for unattended runs)",
            file=sys.stderr,
        )
    return any_ok


def parse_pools(raw: str) -> list[str]:
    pools = []
    for tok in raw.split(","):
        k = tok.strip().lower()
        if not k:
            continue
        if k in BANNED_A100_HM_POOLS:
            raise SystemExit(
                f"ERROR: pool '{k}' (A100 80GB) is banned; use 'g4' (default, 96GB) "
                "or explicit '--pools a100' strictly for standalone small experiments (<=40GB)"
            )
        if k not in POOL_SPECS:
            raise SystemExit(f"ERROR: unknown pool '{k}'; choose from {', '.join(POOL_SPECS)}")
        if k not in pools:
            pools.append(k)
    if not pools:
        raise SystemExit("ERROR: --pools cannot be empty")
    return pools


def _grab_via_gcp(
    args: argparse.Namespace,
    *,
    task_id: str,
    owner: str,
    pools: list[str],
) -> int:
    """Explicit opt-in GCE VM launcher (`--provider gcp --confirm-gcp`, never auto-triggered)."""
    if not bool(getattr(args, "confirm_gcp", False)) and os.environ.get("COLAB_TEAM_ALLOW_GCP") != "1":
        raise SystemExit(
            "ERROR: `--provider gcp` incurs direct GCP USD billing and is disabled by default; "
            "pass `--confirm-gcp` (or set COLAB_TEAM_ALLOW_GCP=1) only when Colab CU cannot acquire GPUs."
        )
    if "h100" in pools and not bool(getattr(args, "allow_h100", False)):
        raise SystemExit("ERROR: `--pools h100` on GCP requires explicit `--allow-h100`")
    if not shutil.which("gcloud"):
        raise SystemExit("ERROR: `gcloud` CLI not found in PATH")

    tier_key = {"g4": "G4", "a100": "A100", "l4": "L4", "t4": "T4", "h100": "H100"}[pools[0]]
    cat = cb.GCP_GPU_CATALOG[tier_key]
    proj = str(getattr(args, "gcp_project", "") or "").strip()
    if not proj:
        r_proj = subprocess.run(["gcloud", "config", "get-value", "project"], capture_output=True, text=True, timeout=10)
        proj = (r_proj.stdout or "").strip()
    if not proj or proj == "(unset)":
        raise SystemExit("ERROR: no GCP project configured; pass `--gcp-project <id>` or run `gcloud config set project`")

    zones = [z.strip() for z in str(getattr(args, "gcp_zone", "") or "us-central1-b,us-central1-c,us-central1-a").split(",") if z.strip()]
    spot = not bool(getattr(args, "gcp_on_demand", False))
    disk_gb = max(30, int(getattr(args, "gcp_disk_gb", 200) or 200))
    img_fam = str(getattr(args, "gcp_image_family", "") or "common-cu124-ubuntu-2204").strip()
    img_proj = str(getattr(args, "gcp_image_project", "") or "deeplearning-platform-release").strip()
    inst = re.sub(r"[^a-z0-9-]+", "-", f"{task_id}-{pools[0]}").strip("-")[:62] or f"{task_id}-gcp"

    last_err = ""
    chosen_zone = ""
    for z in zones:
        c_cmd = [
            "gcloud", "compute", "instances", "create", inst,
            "--project", proj,
            "--zone", z,
            "--machine-type", cat["machine_type"],
            "--boot-disk-size", f"{disk_gb}GB",
            "--boot-disk-type", "pd-balanced",
            "--image-family", img_fam,
            "--image-project", img_proj,
            "--maintenance-policy", "TERMINATE",
            "--labels", f"colab-team-owner={owner},colab-team-task={task_id}",
            "--quiet",
        ]
        if cat["accelerator_type"]:
            c_cmd.extend(["--accelerator", f"type={cat['accelerator_type']},count={cat['accelerator_count']}"])
        if spot:
            c_cmd.extend(["--provisioning-model=SPOT", "--instance-termination-action=STOP"])
        rate_s = cat["hourly_usd_spot"] if spot else cat["hourly_usd_ondemand"]
        print(
            f">>> [GCP OPT-IN] Creating {inst} in {proj}/{z} ({cat['machine_type']}, {'spot' if spot else 'ondemand'} ~${rate_s:.2f}/hr)...",
            file=sys.stderr,
        )
        r_cr = subprocess.run(c_cmd, capture_output=True, text=True, timeout=180)
        if r_cr.returncode == 0:
            chosen_zone = z
            break
        err_txt = (r_cr.stderr or r_cr.stdout or "").strip()
        last_err = err_txt
        low_e = err_txt.lower()
        if "quota" in low_e or "gpus_all_regions" in low_e:
            print(f"ERROR: GCP quota exhausted in {proj}/{z}: {err_txt}", file=sys.stderr)
            return 2
        print(f">>> [GCP OPT-IN] Zone {z} unavailable ({err_txt.splitlines()[-1] if err_txt else r_cr.returncode})", file=sys.stderr)

    if not chosen_zone:
        print(f"ERROR: GCP instance creation failed across {zones}: {last_err}", file=sys.stderr)
        return 1

    vram_mib = int(cat["vram_mib"])
    gpu_info = tier_key
    target_meta = cb.upsert_gcp_target(
        inst,
        {
            "alias": inst,
            "project": proj,
            "zone": chosen_zone,
            "instance": inst,
            "gpu": tier_key,
            "machine_type": cat["machine_type"],
            "vram_mib": vram_mib,
            "spot": spot,
            "remote_dir": f"/content/{task_id}",
            "created_at": time.time(),
        },
    )
    probe_cmd = cb.build_gcp_ssh_cmd(target_meta, "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits")
    for _ in range(6):
        if _STOP_REQUESTED:
            break
        rp = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=25)
        first = next((ln.strip() for ln in (rp.stdout or "").splitlines() if ln.strip()), "")
        if rp.returncode == 0 and first:
            parts = first.split(",")
            gpu_info = parts[0].strip() or tier_key
            if len(parts) >= 2:
                dig = re.sub(r"[^0-9]", "", parts[1])
                if dig:
                    vram_mib = int(dig)
            break
        time.sleep(5)

    reg_args = [
        "register", task_id,
        "--session", inst,
        "--endpoint", target_meta["endpoint"],
        "--gpu", tier_key,
        "--vram", str(vram_mib),
        "--note", (args.note or f"GCP {cat['machine_type']} (~${target_meta['hourly_usd']:.2f}/hr)").strip(),
    ]
    if args.eta_min is not None:
        reg_args.extend(["--eta-min", str(args.eta_min)])
    run_board(reg_args)
    dispatch_wakeups(
        args,
        mode="GCP",
        task_id=task_id,
        owner=owner,
        sess=inst,
        gpu=tier_key,
        vram_mib=vram_mib,
        extra_note=f"endpoint={target_meta['endpoint']} rate=~${target_meta['hourly_usd']:.2f}/hr",
        account=f"gcp:{proj}",
    )
    print(f"GRABBED_GCP {inst} endpoint={target_meta['endpoint']} gpu={gpu_info} vram={vram_mib}MiB rate=~${target_meta['hourly_usd']:.2f}/hr")
    return 0


@dataclass
class _AccountState:
    name: str
    max_active: int
    priority: int
    pool_tasks: list[tuple[str, str, list[str], str]]
    lock_dir: Path
    shared_lock: bool
    lock_prefix: str
    active_cnt: int | None = None
    ineligible: set[str] = field(default_factory=set)
    consecutive_412: int = 0
    next_usage_round: int = 3
    last_probed_round: int = 0

    def effective_cap(self) -> int:
        return self.max_active if self.max_active > 0 else default_max_active()

    def free_slots(self) -> int:
        if self.active_cnt is None:
            return 99
        cap = self.effective_cap()
        return max(0, cap - self.active_cnt) if cap > 0 else 99

    def is_full(self) -> bool:
        return bool(self.max_active > 0 and self.active_cnt is not None and self.active_cnt >= self.max_active)


def _refresh_account_usage(st_a: _AccountState) -> None:
    act, inelig = preflight_usage(account=st_a.name)
    if act is not None:
        st_a.active_cnt = act
    if inelig:
        st_a.ineligible.update(inelig)
        st_a.pool_tasks = [t for t in st_a.pool_tasks if t[3].upper() not in st_a.ineligible]


class _DevL4Manager:
    """Lifecycle manager for an optional companion L4 env-debugging VM (`--dev-l4`)."""

    def __init__(
        self,
        *,
        enabled: bool,
        keep: bool,
        parent_task: str,
        sess_prefix: str,
        vram_retry_sec: float,
        required_free_slots: int = 2,
    ) -> None:
        self.enabled = bool(enabled)
        self.keep = bool(keep)
        self.parent_task = parent_task
        self.task_id = f"{parent_task}-dev"
        self.sess = f"{sess_prefix}-dev"
        self.vram_retry_sec = vram_retry_sec
        self.required_free_slots = max(2, int(required_free_slots))
        self.state = "pending" if self.enabled else "disabled"
        self.account = ""
        self.last_attempt_account = ""
        self.vram_mib = 0
        self.attempts = 0
        self.next_try_round = 1
        self.deferred_logged = False
        self.full_slot_warned = False
        self.cleaned = False

    def _register(self) -> None:
        cmd = [
            "register",
            self.task_id,
            "--session",
            self.sess,
            "--gpu",
            "L4",
            "--vram",
            str(self.vram_mib),
            "--phase",
            "dev",
            "--note",
            f"dev L4 while waiting for {self.parent_task}",
        ]
        if self.account:
            cmd += ["--account", self.account]
        run_board(cmd)

    def _adopt(self, msg_prefix: str) -> bool:
        r_status, r_holder = session_reuse_status(self.sess, self.task_id)
        if r_status == "active_other":
            print(
                f">>> [--dev-l4] Existing [{self.sess}] is active under [{r_holder}]; skipping companion L4",
                file=sys.stderr,
            )
            self.state = "done"
            return False
        if r_status == "offered":
            print(
                f">>> [--dev-l4] Existing [{self.sess}] has an active offer; skipping companion L4",
                file=sys.stderr,
            )
            self.state = "done"
            return False
        _, self.vram_mib = verify_vram_safe(
            self.sess, min_vram=0, retry_delay=min(self.vram_retry_sec, 2.0), account=self.account
        )
        self._register()
        self.state = "active"
        self.cleaned = False
        acct_s = f", acct={self.account}" if self.account else ""
        print(
            f">>> [--dev-l4] {msg_prefix} [{self.sess}] (L4, VRAM={self.vram_mib} MiB{acct_s}; isolate in /content/{self.task_id})",
            file=sys.stderr,
        )
        return True

    def adopt_if_live(self, live_names: set[str], live_by_acct: dict[str, str] | None = None) -> bool:
        if self.state != "pending" or self.sess not in live_names:
            return False
        if live_by_acct and self.sess in live_by_acct:
            self.account = live_by_acct[self.sess]
        elif not self.account:
            self.account = cb.resolve_session_account(self.sess, task_id=self.task_id)
        return self._adopt("Reusing existing companion L4")

    def refresh_live(self) -> bool:
        if self.state != "active":
            return False
        live_info = cb.live_sessions_info(account=self.account)
        if live_info is not None and self.sess not in live_info[0]:
            self.state = "done"
            self.cleaned = True
            run_board(["remove", self.task_id])
            print(
                f">>> [--dev-l4] Companion L4 [{self.sess}] stopped externally; removed board entry",
                file=sys.stderr,
            )
            return False
        return True

    def maybe_launch(
        self,
        *,
        round_idx: int,
        max_active: int,
        active_cnt: int | None,
        ineligible: set[str],
        lock_dir: Path,
        shared_lock: bool,
        lock_slots: int,
        stagger_sec: float,
        deadline: float,
        no_jitter: bool,
        task_id: str,
        min_vram: int,
        roll_from: str,
        acct_states: list[_AccountState] | None = None,
        lock_prefix: str = "assign.lock.",
        pinned_account: str = "",
    ) -> tuple[bool, int | None, bool, tuple[str, int, str] | None]:
        self.last_attempt_account = ""
        if self.state != "pending" or _STOP_REQUESTED or round_idx < self.next_try_round:
            return False, active_cnt, False, None
        if deadline > 0 and time.time() >= deadline:
            return False, active_cnt, False, None

        if acct_states is None:
            if "L4" in ineligible:
                print(">>> [--dev-l4] L4 is ineligible on this account; disabling companion L4", file=sys.stderr)
                self.state = "done"
                return False, active_cnt, False, None
            if cb.get_cooldown(account=pinned_account)[0] > 0:
                return False, active_cnt, False, None

        claimed = try_claim_handoff(task_id, min_vram, exclude_session=roll_from, account=pinned_account)
        if claimed is not None:
            return False, active_cnt, False, claimed

        if acct_states is None:
            fresh_active, fresh_ineligible = preflight_usage(account=pinned_account)
            if fresh_active is not None:
                active_cnt = fresh_active
            ineligible.update(fresh_ineligible)
            if "L4" in ineligible:
                print(">>> [--dev-l4] L4 is ineligible on this account; disabling companion L4", file=sys.stderr)
                self.state = "done"
                return False, active_cnt, False, None

            live_names = list_live_session_names(account=pinned_account)
            if self.sess in live_names:
                self.account = pinned_account
                self._adopt("Adopted live companion L4")
                return False, active_cnt, False, None

            cap = max_active if max_active > 0 else default_max_active()
            if active_cnt is None:
                if not self.deferred_logged:
                    print(
                        ">>> [--dev-l4] Active assignment count unknown; deferring companion L4 to protect primary grab",
                        file=sys.stderr,
                    )
                    self.deferred_logged = True
                return False, active_cnt, False, None
            free_slots = max(0, cap - active_cnt)
            if free_slots < self.required_free_slots:
                if not self.deferred_logged:
                    print(
                        f">>> [--dev-l4] Only {free_slots}/{cap} free slot(s) (active={active_cnt}); "
                        f"deferring companion L4 until >={self.required_free_slots} slots free",
                        file=sys.stderr,
                    )
                    self.deferred_logged = True
                return False, active_cnt, False, None
            dev_acct = pinned_account
            dev_lock_dir, dev_shared, dev_prefix = lock_dir, shared_lock, lock_prefix
            dev_cap = cap
            dev_act_cnt = active_cnt
            dev_state_obj: _AccountState | None = None
        else:
            for a_st in acct_states:
                _refresh_account_usage(a_st)
            live_names, live_by_acct = list_live_session_map(accounts=[a.name for a in acct_states])
            if self.sess in live_names:
                self.account = live_by_acct.get(self.sess, "")
                self._adopt("Adopted live companion L4")
                return False, active_cnt, False, None

            eligible_l4 = [
                a for a in acct_states
                if "L4" not in a.ineligible
                and cb.get_cooldown(account=a.name)[0] <= 0
                and a.active_cnt is not None
                and a.free_slots() >= 1
            ]
            if not eligible_l4:
                if all("L4" in a.ineligible for a in acct_states):
                    print(">>> [--dev-l4] L4 is ineligible across candidate accounts; disabling companion L4", file=sys.stderr)
                    self.state = "done"
                return False, active_cnt, False, None

            total_free = sum(a.free_slots() for a in acct_states if a.active_cnt is not None and a.pool_tasks and cb.get_cooldown(account=a.name)[0] <= 0)
            chosen_dev: _AccountState | None = None
            # Prefer an account that has >= required_free_slots by itself; otherwise if multi-account pool retains primary free slots, allow free>=1
            for a in sorted(eligible_l4, key=lambda x: (-x.free_slots(), x.priority, x.name)):
                if a.free_slots() >= self.required_free_slots:
                    chosen_dev = a
                    break
            if chosen_dev is None and len(acct_states) > 1 and total_free >= self.required_free_slots:
                for a in sorted(eligible_l4, key=lambda x: (-x.free_slots(), -x.priority, x.name)):
                    other_free = sum(
                        o.free_slots() for o in acct_states
                        if o.name != a.name and o.active_cnt is not None and o.pool_tasks and cb.get_cooldown(account=o.name)[0] <= 0
                    )
                    if other_free >= max(1, self.required_free_slots - 1):
                        chosen_dev = a
                        break

            if chosen_dev is None:
                if not self.deferred_logged:
                    min_a = eligible_l4[0]
                    print(
                        f">>> [--dev-l4] Only {total_free} pool free slot(s) (sample {min_a.name or 'default'} active={min_a.active_cnt}/{min_a.effective_cap()}); "
                        f"deferring companion L4 until >={self.required_free_slots} slots free",
                        file=sys.stderr,
                    )
                    self.deferred_logged = True
                return False, active_cnt, False, None

            dev_state_obj = chosen_dev
            dev_acct = chosen_dev.name
            dev_lock_dir, dev_shared, dev_prefix = chosen_dev.lock_dir, chosen_dev.shared_lock, chosen_dev.lock_prefix
            dev_cap = chosen_dev.effective_cap()
            dev_act_cnt = int(chosen_dev.active_cnt or 0)

        self.last_attempt_account = dev_acct
        acct_msg = f" on [{dev_acct}]" if dev_acct else ""
        print(
            f">>> [--dev-l4] Opening companion L4 [{self.sess}]{acct_msg} for env debug "
            f"(active={dev_act_cnt}/{dev_cap}, leaving >=1 slot for primary grab)...",
            file=sys.stderr,
        )
        won, hit_412, aborted = probe_pools_locked(
            dev_lock_dir,
            dev_shared,
            lock_slots,
            stagger_sec,
            deadline,
            [("l4", self.sess, ["--gpu", "L4"], "L4")],
            pool_stagger_sec=0.0,
            lock_prefix=dev_prefix,
            account=dev_acct,
            no_jitter=no_jitter,
        )
        if aborted:
            return False, (dev_act_cnt if acct_states is None else active_cnt), False, None
        if won:
            self.account = dev_acct
            _, self.vram_mib = verify_vram_safe(
                self.sess, min_vram=0, retry_delay=min(self.vram_retry_sec, 2.0), account=self.account
            )
            self._register()
            self.state = "active"
            self.cleaned = False
            if dev_state_obj is not None and dev_state_obj.active_cnt is not None:
                dev_state_obj.active_cnt += 1
            new_cnt = dev_act_cnt + 1
            print(
                f">>> [--dev-l4] Companion L4 ready: {self.sess} (L4, VRAM={self.vram_mib} MiB{', acct=' + self.account if self.account else ''})\n"
                f">>> [--dev-l4] Debug env in /content/{self.task_id} (venv: /content/venvs/{self.task_id}); "
                f"persist setup scripts locally before primary GPU arrives!",
                file=sys.stderr,
            )
            return True, new_cnt, False, None
        if hit_412:
            self.next_try_round = round_idx + 1
            return False, (dev_act_cnt if acct_states is None else active_cnt), True, None

        self.attempts += 1
        if self.attempts >= 3:
            print(
                f">>> [--dev-l4] L4 unavailable after {self.attempts} attempts; continuing primary grab only",
                file=sys.stderr,
            )
            self.state = "done"
        else:
            self.next_try_round = round_idx + 3
            print(
                f">>> [--dev-l4] L4 out of capacity (attempt {self.attempts}/3); retrying round {self.next_try_round}",
                file=sys.stderr,
            )
        return False, (dev_act_cnt if acct_states is None else active_cnt), False, None

    def cleanup(self, *, acquired_sess: str = "", reason: str = "") -> str:
        if self.cleaned or self.state != "active":
            return ""
        self.cleaned = True
        if self.keep:
            if acquired_sess:
                print(
                    f">>> [--dev-l4] Kept companion L4 [{self.sess}] (--keep-dev-l4); sync files via "
                    f"`colab-sync sync-vm -s {acquired_sess} --from {self.sess} --src /content/{self.task_id}`, "
                    f"then stop with `colab stop -s {self.sess} && colab-board remove {self.task_id}`",
                    file=sys.stderr,
                )
                return (
                    f"{self.sess} kept live (--keep-dev-l4); sync unique files via `colab-sync sync-vm` "
                    f"and stop with `colab stop -s {self.sess} && colab-board remove {self.task_id}`"
                )
            print(
                f">>> [--dev-l4] Kept companion L4 [{self.sess}] (--keep-dev-l4; {reason or 'exiting'}); "
                f"stop manually with `colab stop -s {self.sess} && colab-board remove {self.task_id}`",
                file=sys.stderr,
            )
            return ""

        stopped = False
        err = ""
        try:
            stop_cmd, stop_env = cb.colab_exec_spec("stop", "-s", self.sess, account=self.account)
            r = subprocess.run(stop_cmd, env=stop_env, capture_output=True, text=True, timeout=20)
            stopped = r.returncode == 0
            if not stopped:
                err = (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else f"rc={r.returncode}"
        except Exception as exc:
            err = str(exc)
        if not stopped:
            live_info = cb.live_sessions_info(account=self.account)
            if live_info is not None and self.sess not in live_info[0]:
                stopped = True
        if stopped:
            run_board(["remove", self.task_id])
            self.state = "done"
            why = f"primary GPU [{acquired_sess}] acquired" if acquired_sess else (reason or "grab exited")
            print(
                f">>> [--dev-l4] Auto-stopped companion L4 [{self.sess}] ({why}); "
                f"replay saved setup scripts on primary GPU (pass --keep-dev-l4 next time to keep L4 open)",
                file=sys.stderr,
            )
            return ""

        print(
            f">>> WARNING: failed to stop companion L4 [{self.sess}] ({err}); kept [{self.task_id}] on board — "
            f"stop manually with `colab stop -s {self.sess} && colab-board remove {self.task_id}`",
            file=sys.stderr,
        )
        return f"WARNING: companion L4 [{self.sess}] failed to auto-stop; run `colab stop -s {self.sess}`"


def _handle_412_hit(
    args: argparse.Namespace,
    *,
    task_id: str,
    consecutive_412: int,
    round_idx: int,
    max_rounds: int,
    deadline: float,
    no_jitter: bool,
    cleanup_wait_if_needed: Any,
    account: str = "",
    has_failover: bool = False,
) -> int | None:
    """Record 412 cooldown and either trigger failover, wait cooldown, or trip circuit breaker (return 2)."""
    cd_sec = _compute_412_cooldown_sec(args.cooldown_sec, consecutive_412, no_jitter=no_jitter)
    if cd_sec > 0:
        cb.set_cooldown(cd_sec, reason=f"412 x{consecutive_412} by {task_id}", account=account)
    acct_lbl = f" on account [{account}]" if account else ""
    if has_failover and round_idx < max_rounds and (deadline <= 0 or time.time() < deadline) and not _STOP_REQUESTED:
        cap_s = f"/{args.max_412}" if args.max_412 > 0 else ""
        print(
            f">>> Hit HTTP 412{acct_lbl} (#{consecutive_412}{cap_s}); tripped {cd_sec:.0f}s cooldown and failing over to another eligible account",
            file=sys.stderr,
        )
        return None
    if args.max_412 > 0 and consecutive_412 >= args.max_412:
        cleanup_wait_if_needed(
            f"Circuit breaker{acct_lbl}: {consecutive_412} consecutive HTTP 412 responses "
            f"(cooldown {cd_sec:.0f}s); stopping to prevent anti-abuse lock"
        )
        return 2
    can_wait_cd = (
        cd_sec > 0
        and round_idx < max_rounds
        and (deadline <= 0 or time.time() < deadline)
        and not _STOP_REQUESTED
    )
    if can_wait_cd:
        cap_s = f"/{args.max_412}" if args.max_412 > 0 else ""
        print(
            f">>> Hit HTTP 412{acct_lbl} (#{consecutive_412}{cap_s}); tripped {cd_sec:.0f}s jittered backoff cooldown "
            f"and switching to handoff watch",
            file=sys.stderr,
        )
        return None
    cleanup_wait_if_needed(
        f"Hit HTTP 412{acct_lbl} (platform concurrency cap/rate limit; tripped {cd_sec:.0f}s cooldown)"
    )
    return 2


def _finalize_claimed(
    args: argparse.Namespace,
    *,
    task_id: str,
    owner: str,
    claimed: tuple[str, int, str],
    context_msg: str,
    dev_mgr: _DevL4Manager | None = None,
    account: str = "",
) -> int:
    sess, vram, gpu = claimed
    claim_acct = account or cb.resolve_session_account(sess, task_id=task_id)
    acct_s = f", acct={claim_acct}" if claim_acct else ""
    print(f">>> {context_msg}: {sess} ({gpu}, VRAM={vram} MiB{acct_s}; use /content/{task_id})", file=sys.stderr)
    if args.eta_min is not None:
        run_board(["progress", task_id, "--pct", "0", "--eta-min", str(args.eta_min)])
    dev_note = dev_mgr.cleanup(acquired_sess=sess) if dev_mgr is not None else ""
    dispatch_wakeups(
        args,
        mode="CLAIMED",
        task_id=task_id,
        owner=owner,
        sess=sess,
        gpu=gpu,
        vram_mib=vram,
        extra_note=dev_note,
        account=claim_acct,
    )
    print(f"CLAIMED {sess} {vram} {gpu}")
    return 0


def _stop_session_with_retry(sess: str, *, account: str = "", no_jitter: bool = False) -> bool:
    """Stop an unneeded Colab session with one retry to avoid leaving orphan sessions."""
    stop_cmd, stop_env = cb.colab_exec_spec("stop", "-s", sess, account=account)
    for attempt in range(2):
        try:
            r = subprocess.run(stop_cmd, env=stop_env, capture_output=True, text=True, timeout=20)
            if r.returncode == 0:
                return True
        except Exception:
            pass
        if attempt == 0 and not no_jitter:
            time.sleep(1.0)
    acct_lbl = f" (acct={account})" if account else ""
    print(
        f">>> WARNING: failed to stop extra session [{sess}]{acct_lbl}; run `colab stop -s {sess}` manually",
        file=sys.stderr,
    )
    return False


def _build_account_pool_tasks(
    pools: list[str],
    sess_prefix: str,
    *,
    acct_abbr: str = "",
    roll_from: str = "",
) -> list[tuple[str, str, list[str], str]]:
    """Build per-pool (pkey, session_name, cli_flags, gpu_tag) tuples for an account."""
    clean_abbr = re.sub(r"[^a-z0-9]+", "", str(acct_abbr or "").lower())
    tasks: list[tuple[str, str, list[str], str]] = []
    for pkey in pools:
        suf, flags, gpu_tag = POOL_SPECS[pkey]
        sess = f"{sess_prefix}-{clean_abbr}-{suf}" if clean_abbr else f"{sess_prefix}-{suf}"
        if roll_from and sess == roll_from:
            sess = f"{sess}-r2"
        tasks.append((pkey, sess, flags, gpu_tag))
    return tasks


def _pick_ready_account(
    ready_accts: list[_AccountState], policy: str
) -> _AccountState:
    if policy == "order":
        ordered = sorted(ready_accts, key=lambda a: (a.priority, a.name))
        return ordered[0]
    ordered = sorted(
        ready_accts,
        key=lambda a: (-a.free_slots(), a.consecutive_412, a.last_probed_round, a.priority, a.name),
    )
    return ordered[0]


def main() -> int:
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    ap = argparse.ArgumentParser(
        description="Colab-Team orphan-free GPU grabber & warm-handoff interceptor"
    )
    ap.add_argument("task", help="<owner>-<task> (or short <task> auto-prefixed by current owner)")
    ap.add_argument(
        "--min-vram",
        type=int,
        default=None,
        help="Min VRAM MiB (default: 75000 for G4/H100, 38000 for a100, 20000 for l4, 14000 for t4)",
    )
    ap.add_argument(
        "--pools",
        default="g4",
        help="Comma-separated pools (default: g4; use '--pools a100' strictly for standalone small <=40GB jobs; A100 80GB banned)",
    )
    ap.add_argument("--prefer", default="g4", help="Preferred pool to probe first & keep on multi-win (default: g4)")
    ap.add_argument("--keep", type=int, default=1, help="Number of GPUs to keep on multi-win (default: 1)")
    ap.add_argument("--max-min", type=float, default=20.0, help="Max watch duration in minutes (default: 20, 0=single round)")
    ap.add_argument("--max-rounds", type=int, default=0, help="Optional hard round cap (default: 0=bounded by --max-min)")
    ap.add_argument(
        "--max-active",
        type=int,
        default=None,
        help="Per-account full-slot stop-loss cap (default: $COLAB_MAX_ACTIVE, account config, or 2; skips silent-503 probes; 0=disabled)",
    )
    ap.add_argument(
        "--account",
        default=os.environ.get("COLAB_ACCOUNT", "").strip(),
        help="Pin grabbing & claims to a specific account (default: unified pool across all enabled accounts)",
    )
    ap.add_argument(
        "--accounts",
        default="",
        help="Comma-separated candidate account names/order (default: all enabled accounts in accounts.json)",
    )
    ap.add_argument(
        "--account-policy",
        choices=("parallel", "balanced", "order"),
        default="parallel",
        help="Unified pool account picker: parallel=probe all ready accounts concurrently per round & hand off extra wins (default), balanced=most free slots + round-robin, order=strict account priority",
    )
    ap.add_argument(
        "--full-slot-poll-sec",
        type=float,
        default=30.0,
        help="How often to re-check active VM count while paused by --max-active (default: 30)",
    )
    ap.add_argument("--ttl-min", type=int, default=180, help="Board wait queue TTL in minutes (default: 180)")
    ap.add_argument("--priority", type=int, default=None, help="Queue priority (0=normal, 1+=priority; default auto-inherits yield credit)")
    ap.add_argument("--same-vm", action="store_true", help="Wait strictly for your yielded home VM (preserve warm env/data) instead of grabbing a cold VM")
    ap.add_argument("--roll-from", default="", help="Old session name to proactively replace (skips reusing it & avoids session-name collision)")
    ap.add_argument("--no-reuse", action="store_true", help="Skip reusing an existing local session and acquire a fresh replacement GPU")
    ap.add_argument("--dev-l4", action="store_true", help="Open a companion L4 (<task>-dev) for env debugging while waiting when >=2 concurrency slots are free; auto-stops on primary grab/exit")
    ap.add_argument("--keep-dev-l4", action="store_true", help="Keep the companion --dev-l4 session running after primary GPU acquisition or exit")
    ap.add_argument("--keep-wait", action="store_true", help="Keep waiting-queue entry on board.json when interrupted or timed out")
    ap.add_argument("--allow-team", action="store_true", help="Allow team handoff when --on-wake-fail hold releases an unclaimed GPU")
    ap.add_argument("--eta-min", type=float, default=None, help="Initial estimated runtime in minutes for board progress bar")
    ap.add_argument("--note", default="", help="Optional task note recorded on board.json")
    ap.add_argument("--backoff-min", type=float, default=12.0, help="Initial round backoff min seconds (default: 12)")
    ap.add_argument("--backoff-max", type=float, default=25.0, help="Initial round backoff max seconds (default: 25)")
    ap.add_argument("--claim-poll-sec", type=float, default=5.0, help="Warm-handoff poll interval during backoff (default: 5)")
    ap.add_argument("--vram-retry-sec", type=float, default=5.0, help="Delay between nvidia-smi retries (default: 5)")
    ap.add_argument("--lock-slots", type=int, default=default_lock_slots(), help="Shared semaphore slots (default: $COLAB_LOCK_SLOTS or 3)")
    ap.add_argument("--stagger-sec", type=float, default=4.0, help="Startup & per-slot stagger delay in seconds (default: 4, 0=none)")
    ap.add_argument("--pool-stagger-sec", type=float, default=2.5, help="Delay seconds before probing secondary GPU pools (default: 2.5, 0=simultaneous)")
    ap.add_argument("--cooldown-sec", type=float, default=default_cooldown_sec(), help="Base cooldown seconds on HTTP 412 with exponential backoff (default: $COLAB_412_COOLDOWN_SEC or 180)")
    ap.add_argument("--max-412", type=int, default=default_max_412(), help="Circuit-breaker max consecutive HTTP 412 hits before stopping cleanly (default: $COLAB_MAX_CONSECUTIVE_412 or 3, 0=unlimited)")
    ap.add_argument("--no-jitter", action="store_true", default=os.environ.get("COLAB_GRAB_NO_JITTER") == "1", help="Disable anti-bot timing jitter (for deterministic testing only)")
    ap.add_argument("--wake-agent", choices=("codex", "codex-queue", "claude", "agy", "t3"), default="", help="Painlessly wake a coding agent when GPU is ready")
    ap.add_argument("--wake-session", default="", help="Existing session/thread ID (or 'last') to resume/queue with --wake-agent")
    ap.add_argument("--wake-workdir", default="", help="Project working directory for --wake-agent (default: current dir)")
    ap.add_argument("--wake-prompt", default="", help="Instructions injected into the woken agent alongside GPU session context")
    ap.add_argument("--wake-prompt-file", default="", help="Optional file containing longer instructions for --wake-agent")
    ap.add_argument("--wake-agent-args", default="", help="Optional extra CLI flags forwarded verbatim to --wake-agent (e.g. '--model ...')")
    ap.add_argument("--wake-log", default="", help="Log path for detached --wake-agent output (default: ~/colab-runs/wake-<task>.log)")
    ap.add_argument("--wake-webhook", default=os.environ.get("COLAB_WAKE_WEBHOOK", "").strip(), help="HTTP(S) webhook URL (generic/Feishu/DingTalk/Slack) POSTed when GPU is ready (default: $COLAB_WAKE_WEBHOOK)")
    ap.add_argument("--wake-cmd", default="", help="Optional local wakeup shell command run under caller's own user (supports {session},{task},{gpu},{vram},{account})")
    ap.add_argument("--wake-t3", default="", help="Optional T3 Code threadId to wake via acp-mcp-call t3_thread_send")
    ap.add_argument("--on-wake-fail", choices=("keep", "hold"), default="keep", help="If all wake hooks fail: keep=preserve GPU (default, anti-false-kill); hold=10m grace hold then auto-stop if unclaimed")
    ap.add_argument("--wake-fail-grace-min", type=float, default=10.0, help="Grace hold minutes used with --on-wake-fail hold (default: 10)")
    ap.add_argument("--provider", choices=("colab", "gcp"), default="colab", help="Compute backend (default: colab CU ONLY; gcp is strictly opt-in last resort)")
    ap.add_argument("--confirm-gcp", action="store_true", help="Required confirmation flag to incur direct GCP USD billing when --provider gcp")
    ap.add_argument("--allow-h100", action="store_true", help="Explicit approval flag required for --pools h100 on GCP")
    ap.add_argument("--gcp-project", default="", help="Target GCP project ID for --provider gcp (default: active gcloud config project)")
    ap.add_argument("--gcp-zone", default="us-central1-b,us-central1-c,us-central1-a", help="Comma-separated GCE zone(s) to try for --provider gcp")
    ap.add_argument("--gcp-on-demand", action="store_true", help="Use on-demand GCE VM instead of default Spot VM when --provider gcp")
    ap.add_argument("--gcp-disk-gb", type=int, default=200, help="Boot disk size GB for --provider gcp (default: 200)")
    ap.add_argument("--gcp-image-family", default="common-cu124-ubuntu-2204", help="GCE Deep Learning VM image family")
    ap.add_argument("--gcp-image-project", default="deeplearning-platform-release", help="GCE Deep Learning VM image project")
    args = ap.parse_args()

    # Validate wake-agent config up front before spending time grabbing
    if args.wake_agent:
        if args.wake_agent == "codex-queue" and not args.wake_session.strip():
            raise SystemExit("ERROR: --wake-agent codex-queue requires --wake-session <thread_uuid_or_name>")
        if args.wake_agent == "t3" and not (args.wake_session.strip() or args.wake_t3.strip()):
            raise SystemExit("ERROR: --wake-agent t3 requires --wake-session or --wake-t3 <thread_id>")
        bin_map = {"codex": "codex", "codex-queue": "codex", "claude": "claude", "agy": "agy"}
        req_bin = bin_map.get(args.wake_agent)
        if req_bin and not shutil.which(req_bin):
            raise SystemExit(f"ERROR: --wake-agent {args.wake_agent} requires `{req_bin}` in PATH")
    if args.wake_workdir and not Path(args.wake_workdir).expanduser().is_dir():
        raise SystemExit(f"ERROR: --wake-workdir does not exist: {args.wake_workdir}")
    if args.wake_prompt_file and not Path(args.wake_prompt_file).expanduser().is_file():
        raise SystemExit(f"ERROR: --wake-prompt-file does not exist: {args.wake_prompt_file}")

    task_id, owner = cb.resolve_task_and_owner(args.task)
    pools = parse_pools(args.pools)
    if "g4" in pools and "a100" in pools:
        raise SystemExit(
            "ERROR: mixing 'g4' and 'a100' (40GB) fallback is disabled; "
            "use '--pools g4' (default, 96GB) or explicit '--pools a100' strictly for standalone small experiments (<=40GB)"
        )
    if args.provider == "gcp":
        return _grab_via_gcp(args, task_id=task_id, owner=owner, pools=pools)
    prefer = args.prefer.strip().lower()
    if args.min_vram is not None:
        args.min_vram = int(args.min_vram)
    elif "a100" in pools:
        args.min_vram = 38000
    elif "t4" in pools:
        args.min_vram = 14000
    elif "l4" in pools:
        args.min_vram = 20000
    else:
        args.min_vram = 75000
    keep_count = max(1, args.keep)

    # Order pools with preferred pool first
    pools.sort(key=lambda p: (0 if p == prefer else 1))

    all_reg_accts = cb.load_accounts()
    pinned_acct = str(args.account or "").strip().lower()
    explicit_accts = [a.strip().lower() for a in str(args.accounts or "").split(",") if a.strip()]
    if pinned_acct and explicit_accts and pinned_acct not in explicit_accts:
        raise SystemExit(f"ERROR: --account '{pinned_acct}' conflicts with --accounts {args.accounts!r}")

    if all_reg_accts:
        if pinned_acct:
            if pinned_acct not in all_reg_accts:
                raise SystemExit(f"ERROR: unknown account '{pinned_acct}' in {cb.accounts_path()}")
            cand_accts = [pinned_acct]
        elif explicit_accts:
            unknown = [a for a in explicit_accts if a not in all_reg_accts]
            if unknown:
                raise SystemExit(f"ERROR: unknown account(s) {unknown} in {cb.accounts_path()}")
            cand_accts = list(dict.fromkeys(explicit_accts))
        else:
            cand_accts = cb.ordered_account_names(enabled_only=True)
            if not cand_accts:
                raise SystemExit(f"ERROR: no enabled accounts found in {cb.accounts_path()}")
    else:
        cand_accts = [pinned_acct]

    roll_from = str(args.roll_from or "").strip()
    live_names, live_by_acct = list_live_session_map(accounts=cand_accts)
    sess_prefix = task_id
    board_task_id = task_id
    roll_old_task = ""
    if roll_from:
        sess_prefix, board_task_id, roll_old_task = _resolve_roll_target(
            task_id, pools, live_names, roll_from=roll_from
        )
        if args.same_vm:
            raise SystemExit("ERROR: --roll-from cannot be combined with --same-vm")
        if board_task_id != task_id:
            print(
                f">>> Rolling from active [{roll_from}] -> registering replacement under [{board_task_id}]",
                file=sys.stderr,
            )

    # Build per-pool session names (parallel multi-account adds short account suffix to prevent cross-account name collisions)
    parallel_multi = args.account_policy == "parallel" and len(cand_accts) > 1
    acct_abbr_map = cb.build_account_abbr_map(cand_accts) if parallel_multi else {}
    base_pool_tasks = _build_account_pool_tasks(pools, sess_prefix, roll_from=roll_from)
    reuse_candidates = [t[1] for t in base_pool_tasks]
    if parallel_multi:
        for a_name in cand_accts:
            for t in _build_account_pool_tasks(pools, sess_prefix, acct_abbr=acct_abbr_map.get(a_name, ""), roll_from=roll_from):
                if t[1] not in reuse_candidates:
                    reuse_candidates.append(t[1])

    # 1. Reuse existing local session if already present (disabled on --roll-from / --no-reuse)
    existing = None if (roll_from or args.no_reuse) else check_existing_sessions(reuse_candidates, live_names=live_names)
    if existing:
        r_status, r_holder = session_reuse_status(existing, board_task_id)
        if r_status == "active_other":
            print(
                f">>> Local session [{existing}] is currently active under [{r_holder}]; "
                f"skipping direct reuse and joining priority/handoff watch",
                file=sys.stderr,
            )
            existing = None
        elif r_status == "offered":
            print(
                f">>> Local session [{existing}] has an active warm offer; claiming atomically via board",
                file=sys.stderr,
            )
            existing = None
    if existing:
        ex_acct = live_by_acct.get(existing, "") or cb.resolve_session_account(existing, task_id=board_task_id, explicit_account=pinned_acct)
        ex_gpu = next((POOL_SPECS[p][2] for p in pools if existing.endswith(f"-{POOL_SPECS[p][0]}")), "GPU")
        _, ex_vram = verify_vram_safe(existing, min_vram=0, retry_delay=min(args.vram_retry_sec, 2.0), account=ex_acct)
        reg_cmd = ["register", board_task_id, "--session", existing, "--gpu", ex_gpu, "--vram", str(ex_vram)]
        if ex_acct:
            reg_cmd += ["--account", ex_acct]
        if args.eta_min is not None:
            reg_cmd += ["--eta-min", str(args.eta_min)]
        if args.note:
            reg_cmd += ["--note", args.note]
        run_board(reg_cmd)
        acct_note = f", acct={ex_acct}" if ex_acct else ""
        print(f">>> Reusing existing local session [{existing}] ({ex_gpu}, VRAM={ex_vram} MiB{acct_note})", file=sys.stderr)
        dispatch_wakeups(args, mode="EXISTING", task_id=board_task_id, owner=owner, sess=existing, gpu=ex_gpu, vram_mib=ex_vram, account=ex_acct)
        print(f"GRABBED {existing} {ex_gpu} {ex_vram}")
        return 0

    task_id = board_task_id
    # 2. Register wait & attempt 0-second warm handoff claim
    wait_note = args.note or (f"roll from {roll_from}" if roll_from else "")
    wait_acct = pinned_acct or (",".join(explicit_accts) if explicit_accts else "")
    wait_cmd = ["wait", task_id, "--min-vram", str(args.min_vram), "--ttl-min", str(args.ttl_min), "--account", wait_acct]
    if args.priority is not None:
        wait_cmd += ["--priority", str(args.priority)]
    if args.same_vm:
        wait_cmd.append("--same-vm")
    if wait_note:
        wait_cmd += ["--note", wait_note]
    run_board(wait_cmd)

    def cleanup_wait_if_needed(reason: str) -> None:
        if not args.keep_wait:
            run_board(["cancel", task_id])
            print(f">>> {reason}; cancelled wait entry for {task_id} (pass --keep-wait to preserve)", file=sys.stderr)
        else:
            print(f">>> {reason}; wait entry preserved for {task_id} (--keep-wait)", file=sys.stderr)

    claimed = try_claim_handoff(task_id, args.min_vram, exclude_session=roll_from, account=pinned_acct)
    if claimed is not None:
        return _finalize_claimed(args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Claimed warm handoff (0s)", account=pinned_acct)

    # 3. Pre-flight usage check across all candidate accounts
    start_t = time.time()
    max_rounds = args.max_rounds if args.max_rounds > 0 else (1 if args.max_min <= 0 else 10_000)
    single_shot = args.max_min <= 0 or args.max_rounds == 1
    deadline = _compute_watch_deadline(start_t, args.max_min, single_shot=single_shot, no_jitter=args.no_jitter)
    no_jitter = bool(args.no_jitter)
    pool_stagger_sec = 0.0 if (args.stagger_sec <= 0 or no_jitter) else float(args.pool_stagger_sec)
    env_max_active = os.environ.get("COLAB_MAX_ACTIVE", "").strip()

    acct_states: list[_AccountState] = []
    for idx_a, a_name in enumerate(cand_accts):
        spec = all_reg_accts.get(a_name, {}) if a_name else {}
        if args.max_active is not None:
            cap_val = max(0, int(args.max_active))
        elif env_max_active:
            cap_val = default_max_active()
        else:
            cap_val = int(spec.get("max_active", default_max_active()))
        prio_val = int(spec.get("priority", idx_a))
        l_dir, s_lock, l_pref = lock_dir_path(account=a_name)
        acct_pool_tasks = (
            _build_account_pool_tasks(pools, sess_prefix, acct_abbr=acct_abbr_map.get(a_name, ""), roll_from=roll_from)
            if parallel_multi
            else list(base_pool_tasks)
        )
        acct_states.append(
            _AccountState(
                name=a_name,
                max_active=cap_val,
                priority=prio_val,
                pool_tasks=acct_pool_tasks,
                lock_dir=l_dir,
                shared_lock=s_lock,
                lock_prefix=l_pref,
                next_usage_round=(3 if no_jitter else random.randint(2, 4)),
            )
        )

    if len(acct_states) == 1:
        _refresh_account_usage(acct_states[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(acct_states))) as pool:
            list(pool.map(_refresh_account_usage, acct_states))

    for a_st in acct_states:
        if a_st.ineligible:
            dropped = [t[0] for t in base_pool_tasks if t[3].upper() in a_st.ineligible]
            if dropped:
                tag = f"[{a_st.name}] " if a_st.name else ""
                print(f">>> {tag}Pre-flight dropped ineligible pools: {', '.join(dropped)}", file=sys.stderr)

    if not any(a.pool_tasks for a in acct_states):
        all_inel = sorted({g for a in acct_states for g in a.ineligible})
        cleanup_wait_if_needed(f"All requested pools are ineligible ({', '.join(all_inel)})")
        return 2

    if len(acct_states) > 1:
        pool_summary = ", ".join(
            f"{a.name}: {a.active_cnt if a.active_cnt is not None else '?'}/{a.effective_cap()}"
            for a in acct_states
        )
        print(f">>> Unified multi-account pool active (policy={args.account_policy}): {pool_summary}", file=sys.stderr)

    dev_l4_enabled = bool(args.dev_l4)
    if dev_l4_enabled and "l4" in pools:
        print(">>> [--dev-l4] 'l4' is already in primary --pools; skipping separate companion L4", file=sys.stderr)
        dev_l4_enabled = False
    if dev_l4_enabled and single_shot:
        print(">>> [--dev-l4] Skipping companion L4 in single-shot mode (--max-min 0 or --max-rounds 1)", file=sys.stderr)
        dev_l4_enabled = False
    dev_mgr = _DevL4Manager(
        enabled=dev_l4_enabled,
        keep=bool(args.keep_dev_l4),
        parent_task=task_id,
        sess_prefix=sess_prefix,
        vram_retry_sec=args.vram_retry_sec,
        required_free_slots=keep_count + 1,
    )

    # Check if --same-vm strictly pins a home VM endpoint (avoid spawning a cold VM while home VM is still alive)
    same_vm_ep = ""
    if args.same_vm:
        try:
            with cb.locked_board(write=False) as st:
                same_vm_ep = str(st.get("waiters", {}).get(task_id, {}).get("require_endpoint") or "")
        except Exception:
            same_vm_ep = ""

    cleanup_reason = "grab exited"
    try:
        dev_mgr.adopt_if_live(live_names, live_by_acct)

        round_idx = 0
        while round_idx < max_rounds and not _STOP_REQUESTED:
            if round_idx > 0 and deadline > 0 and time.time() >= deadline:
                break

            # Strict --same-vm wait: poll warm handoffs for home VM without launching a cold VM (falls back if home VM dies)
            if same_vm_ep:
                live_info = cb.live_sessions_info(account=pinned_acct)
                if live_info is not None and same_vm_ep not in live_info[1]:
                    print(
                        f">>> Home VM endpoint [{same_vm_ep}] is no longer live; clearing --same-vm pin and falling back to normal grab",
                        file=sys.stderr,
                    )
                    same_vm_ep = ""
                    with cb.locked_board(write=True) as st:
                        if task_id in st.get("waiters", {}):
                            st["waiters"][task_id]["require_endpoint"] = ""
                else:
                    if single_shot or (deadline > 0 and time.time() >= deadline):
                        cleanup_reason = "same-vm watch timed out"
                        cleanup_wait_if_needed(f"Waiting strictly for home VM [{same_vm_ep}] (--same-vm)")
                        return 1
                    print(
                        f">>> Waiting for warm home VM [{same_vm_ep}] to return (--same-vm; polling every ~{args.claim_poll_sec:g}s)...",
                        file=sys.stderr,
                    )
                    claimed = sleep_with_handoff_watch(
                        _jittered_interval(max(1.0, args.full_slot_poll_sec), no_jitter=no_jitter),
                        args.claim_poll_sec,
                        task_id,
                        args.min_vram,
                        deadline,
                        account=pinned_acct,
                        no_jitter=no_jitter,
                    )
                    if claimed is not None:
                        return _finalize_claimed(
                            args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Reclaimed warm home VM", dev_mgr=dev_mgr
                        )
                    if _STOP_REQUESTED or (deadline > 0 and time.time() >= deadline):
                        break
                    continue

            viable_accts = [a for a in acct_states if a.pool_tasks]
            if not viable_accts:
                cleanup_reason = "all pools ineligible"
                cleanup_wait_if_needed("All requested GPU pools are ineligible across candidate accounts")
                return 2

            # Full-slot stop-loss: only pause when ALL viable accounts are at active >= max_active
            non_full_accts = [a for a in viable_accts if not a.is_full()]
            if not non_full_accts:
                summary_s = ", ".join(
                    f"{a.name or 'default'}:{a.active_cnt}/{a.max_active}" for a in viable_accts
                )
                first_a = viable_accts[0]
                if single_shot or (deadline > 0 and time.time() >= deadline):
                    cleanup_reason = "full-slot guard"
                    if len(viable_accts) == 1:
                        cleanup_wait_if_needed(
                            f"Full-slot guard: active assignments ({first_a.active_cnt}) >= --max-active ({first_a.max_active}); skipped silent-503 probes"
                        )
                    else:
                        cleanup_wait_if_needed(f"Full-slot guard: all accounts full ({summary_s}); skipped silent-503 probes")
                    return 2
                if len(viable_accts) == 1:
                    print(
                        f">>> Full-slot guard: active assignments ({first_a.active_cnt}) >= --max-active ({first_a.max_active}); "
                        f"pausing probes to avoid 30s silent 503s, watching warm handoffs every ~{args.claim_poll_sec:g}s "
                        f"(pass --max-active 0 to disable)...",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f">>> Full-slot guard: all accounts full ({summary_s}); "
                        f"pausing probes to avoid silent 503s, watching warm handoffs every ~{args.claim_poll_sec:g}s...",
                        file=sys.stderr,
                    )
                if dev_mgr.state == "active" and not dev_mgr.full_slot_warned:
                    dev_mgr.full_slot_warned = True
                    print(
                        f">>> [--dev-l4] Companion L4 [{dev_mgr.sess}] is occupying 1 slot while account pool is full; "
                        f"run `colab stop -s {dev_mgr.sess}` if you want to free a probe slot immediately",
                        file=sys.stderr,
                    )
                claimed = sleep_with_handoff_watch(
                    _jittered_interval(max(1.0, args.full_slot_poll_sec), no_jitter=no_jitter),
                    args.claim_poll_sec,
                    task_id,
                    args.min_vram,
                    deadline,
                    exclude_session=roll_from,
                    account=pinned_acct,
                    no_jitter=no_jitter,
                )
                if claimed is not None:
                    return _finalize_claimed(
                        args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Claimed warm handoff during full-slot wait", dev_mgr=dev_mgr
                    )
                if _STOP_REQUESTED:
                    break
                if deadline > 0 and time.time() >= deadline:
                    cleanup_reason = "full-slot watch budget expired"
                    cleanup_wait_if_needed(f"Watch budget expired while pool remained full ({summary_s})")
                    return 2
                for a_st in viable_accts:
                    _refresh_account_usage(a_st)
                dev_mgr.refresh_live()
                continue

            # Check per-account 412 cooldowns & circuit breakers
            ready_accts: list[_AccountState] = []
            cooling_accts: list[tuple[_AccountState, float, str]] = []
            for a_st in non_full_accts:
                if args.max_412 > 0 and a_st.consecutive_412 >= args.max_412:
                    continue
                rem_cd, cd_reason = cb.get_cooldown(account=a_st.name)
                if rem_cd > 0:
                    cooling_accts.append((a_st, rem_cd, cd_reason))
                else:
                    ready_accts.append(a_st)

            if not ready_accts:
                if not cooling_accts:
                    cleanup_reason = "412 circuit breaker"
                    cleanup_wait_if_needed("All available accounts hit 412 circuit breaker")
                    return 2
                cooling_accts.sort(key=lambda x: x[1])
                cool_a, min_cd, cd_reason = cooling_accts[0]
                acct_lbl = f" [{cool_a.name}]" if cool_a.name else ""
                print(
                    f">>> 412 cooldown active{acct_lbl} ({min_cd:.0f}s left, {cd_reason or '412'}); pausing probes, polling handoffs every ~{args.claim_poll_sec:g}s...",
                    file=sys.stderr,
                )
                claimed = sleep_with_handoff_watch(
                    min_cd,
                    args.claim_poll_sec,
                    task_id,
                    args.min_vram,
                    deadline,
                    exclude_session=roll_from,
                    account=pinned_acct,
                    no_jitter=no_jitter,
                )
                if claimed is not None:
                    return _finalize_claimed(
                        args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Claimed warm handoff during cooldown", dev_mgr=dev_mgr
                    )
                if _STOP_REQUESTED:
                    break
                if deadline > 0 and time.time() >= deadline:
                    cleanup_reason = "412 cooldown watch expired"
                    cleanup_wait_if_needed("Watch budget expired during 412 cooldown")
                    return 2
                continue

            if args.account_policy == "parallel" and len(ready_accts) > 1:
                probe_targets = sorted(ready_accts, key=lambda a: (a.priority, -a.free_slots(), a.name))
            else:
                probe_targets = [_pick_ready_account(ready_accts, args.account_policy)]

            round_idx += 1
            for a_t in probe_targets:
                a_t.last_probed_round = round_idx

            # Refresh wait & check warm handoff right before probing
            if round_idx > 1 and round_idx % 5 == 1:
                run_board(wait_cmd)
            claimed = try_claim_handoff(task_id, args.min_vram, exclude_session=roll_from, account=pinned_acct)
            if claimed is not None:
                return _finalize_claimed(
                    args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Claimed warm handoff", dev_mgr=dev_mgr
                )

            elapsed_m = (time.time() - start_t) / 60.0
            if len(probe_targets) > 1:
                acct_list_s = ",".join(a.name or "default" for a in probe_targets)
                names_str = " || ".join(
                    f"[{a.name}] " + " + ".join(f"{t[0]}({t[1]})" for t in a.pool_tasks)
                    for a in probe_targets
                )
                print(
                    f"=== Grab round {round_idx} ({elapsed_m:.1f}m, parallel accts={acct_list_s}, slots={args.lock_slots}) | {names_str} ===",
                    file=sys.stderr,
                )
                def _run_one_acct(a_obj: _AccountState) -> tuple[_AccountState, list[tuple[str, str, str]], bool, bool]:
                    w, h412, ab = probe_pools_locked(
                        a_obj.lock_dir,
                        a_obj.shared_lock,
                        args.lock_slots,
                        args.stagger_sec,
                        deadline,
                        a_obj.pool_tasks,
                        pool_stagger_sec=pool_stagger_sec,
                        lock_prefix=a_obj.lock_prefix,
                        account=a_obj.name,
                        no_jitter=no_jitter,
                    )
                    return (a_obj, w, h412, ab)

                with concurrent.futures.ThreadPoolExecutor(max_workers=len(probe_targets)) as acct_pool:
                    probe_results = list(acct_pool.map(_run_one_acct, probe_targets))
            else:
                chosen = probe_targets[0]
                names_str = " + ".join(f"{t[0]}({t[1]})" for t in chosen.pool_tasks)
                acct_tag = f"acct={chosen.name} " if chosen.name else ""
                print(
                    f"=== Grab round {round_idx} ({elapsed_m:.1f}m, {acct_tag}slots={args.lock_slots}) | {names_str} ===",
                    file=sys.stderr,
                )
                w, h412, ab = probe_pools_locked(
                    chosen.lock_dir,
                    chosen.shared_lock,
                    args.lock_slots,
                    args.stagger_sec,
                    deadline,
                    chosen.pool_tasks,
                    pool_stagger_sec=pool_stagger_sec,
                    lock_prefix=chosen.lock_prefix,
                    account=chosen.name,
                    no_jitter=no_jitter,
                )
                probe_results = [(chosen, w, h412, ab)]

            all_wins: list[tuple[_AccountState, str, str, str]] = []
            for a_obj, w_list, _, _ in probe_results:
                for pkey, sess, gpu_tag in w_list:
                    all_wins.append((a_obj, pkey, sess, gpu_tag))

            if not all_wins and all(ab for _, _, _, ab in probe_results):
                if _STOP_REQUESTED:
                    break
                if any(cb.get_cooldown(account=a_obj.name)[0] > 0 for a_obj, _, _, _ in probe_results):
                    round_idx -= 1
                    continue
                break

            if all_wins:
                # Record independent 412 cooldown on any sibling account that hit 412 in the same parallel round
                for a_obj, w_list, h412, _ in probe_results:
                    if h412 and not w_list:
                        a_obj.consecutive_412 += 1
                        cd_sec = _compute_412_cooldown_sec(args.cooldown_sec, a_obj.consecutive_412, no_jitter=no_jitter)
                        if cd_sec > 0:
                            cb.set_cooldown(cd_sec, reason=f"412 x{a_obj.consecutive_412} by {task_id}", account=a_obj.name)
                # Prefer requested pool first, then higher-priority account, then more free slots
                all_wins.sort(key=lambda w: (0 if w[1] == prefer else 1, w[0].priority, -w[0].free_slots(), w[0].name))
                kept_all: list[tuple[_AccountState, str, str, str, int]] = []
                for a_obj, pkey, sess, gpu_tag in all_wins:
                    ok, vram = verify_vram_safe(sess, args.min_vram, retry_delay=args.vram_retry_sec, account=a_obj.name)
                    if ok:
                        kept_all.append((a_obj, pkey, sess, gpu_tag, vram))
                if kept_all:
                    primary_kept = kept_all[:keep_count]
                    extra_kept = kept_all[keep_count:]
                    win_acct, _, win_sess, win_gpu, win_vram = primary_kept[0]
                    reg_cmd = ["register", task_id, "--session", win_sess, "--gpu", win_gpu, "--vram", str(win_vram)]
                    if win_acct.name:
                        reg_cmd += ["--account", win_acct.name]
                    if args.eta_min is not None:
                        reg_cmd += ["--eta-min", str(args.eta_min)]
                    if wait_note:
                        reg_cmd += ["--note", wait_note]
                    run_board(reg_cmd)

                    if extra_kept:
                        if not no_jitter and args.vram_retry_sec > 0:
                            time.sleep(random.uniform(0.5, 1.5))
                        for ex_acct, _, ex_sess, ex_gpu, ex_vram in extra_kept:
                            ho_status, ho_target, ho_oid = cb.handoff_extra_session(
                                from_task=task_id,
                                owner=owner,
                                session=ex_sess,
                                account=ex_acct.name,
                                gpu=ex_gpu,
                                vram_mib=ex_vram,
                                allow_team=bool(args.allow_team),
                                offer_ttl_min=5.0,
                                target_grace_min=2.0,
                            )
                            ex_acct_s = f" (acct={ex_acct.name})" if ex_acct.name else ""
                            if ho_status == "HANDOFF":
                                print(
                                    f">>> Multi-win extra GPU [{ex_sess}]{ex_acct_s} ({ex_gpu}, {ex_vram} MiB) "
                                    f"handed off warm to waiting task [{ho_target}] (offer={ho_oid}, ttl=5m)",
                                    file=sys.stderr,
                                )
                            else:
                                print(
                                    f">>> Multi-win; keeping preferred {win_sess}, stopping extra {ex_sess}{ex_acct_s} (no eligible waiter)",
                                    file=sys.stderr,
                                )
                                _stop_session_with_retry(ex_sess, account=ex_acct.name, no_jitter=no_jitter)

                    acct_done = f" [account={win_acct.name}]" if win_acct.name else ""
                    print(f">>> GPU acquired{acct_done}; keeping: {' '.join(k[2] for k in primary_kept)}", file=sys.stderr)
                    if roll_from:
                        old_src = f"/content/{roll_old_task}" if roll_old_task else f"/content/{roll_from.rsplit('-', 1)[0]}"
                        print(
                            f">>> Pre-warm from [{roll_from}]: `colab-sync sync-vm -s {win_sess} --from {roll_from} --src {old_src}`",
                            file=sys.stderr,
                        )
                    dev_note = dev_mgr.cleanup(acquired_sess=win_sess)
                    dispatch_wakeups(
                        args,
                        mode="GRABBED",
                        task_id=task_id,
                        owner=owner,
                        sess=win_sess,
                        gpu=win_gpu,
                        vram_mib=win_vram,
                        extra_note=dev_note,
                        account=win_acct.name,
                    )
                    print(f"GRABBED {win_sess} {win_gpu} {win_vram}")
                    return 0

            # No winning GPU this round: update per-account 412 state & cooldowns independently
            any_412 = False
            probed_names = {a_obj.name for a_obj, _, _, _ in probe_results}
            for a_obj, _, h412, ab in probe_results:
                if h412:
                    any_412 = True
                    a_obj.consecutive_412 += 1
                    backup_ready = any(
                        a.name != a_obj.name
                        and not a.is_full()
                        and bool(a.pool_tasks)
                        and cb.get_cooldown(account=a.name)[0] <= 0
                        and (args.max_412 <= 0 or a.consecutive_412 < args.max_412)
                        for a in acct_states
                    )
                    rc_412 = _handle_412_hit(
                        args,
                        task_id=task_id,
                        consecutive_412=a_obj.consecutive_412,
                        round_idx=round_idx,
                        max_rounds=max_rounds,
                        deadline=deadline,
                        no_jitter=no_jitter,
                        cleanup_wait_if_needed=cleanup_wait_if_needed,
                        account=a_obj.name,
                        has_failover=backup_ready,
                    )
                    if rc_412 is not None:
                        cleanup_reason = "412 circuit breaker"
                        return rc_412
                elif not ab:
                    a_obj.consecutive_412 = 0

            if any_412:
                # If an unprobed healthy backup account exists (single-account policy), fail over immediately;
                # if all ready accounts are now cooling/tripped, loop top handles cooldown wait / breaker.
                unprobed_ready = any(
                    a.name not in probed_names
                    and not a.is_full()
                    and bool(a.pool_tasks)
                    and cb.get_cooldown(account=a.name)[0] <= 0
                    and (args.max_412 <= 0 or a.consecutive_412 < args.max_412)
                    for a in acct_states
                )
                any_still_ready = any(
                    not a.is_full()
                    and bool(a.pool_tasks)
                    and cb.get_cooldown(account=a.name)[0] <= 0
                    and (args.max_412 <= 0 or a.consecutive_412 < args.max_412)
                    for a in acct_states
                )
                if unprobed_ready:
                    if not no_jitter:
                        time.sleep(random.uniform(0.3, 1.0))
                    continue
                if not any_still_ready:
                    continue

            if _STOP_REQUESTED or round_idx >= max_rounds or (deadline > 0 and time.time() >= deadline):
                break

            # Open companion L4 for env debugging after first primary miss if >=2 slots are free
            dev_t0 = time.time()
            first_st = acct_states[0]
            dev_launched, dev_new_cnt, dev_hit_412, dev_claimed = dev_mgr.maybe_launch(
                round_idx=round_idx,
                max_active=first_st.max_active,
                active_cnt=first_st.active_cnt,
                ineligible=first_st.ineligible,
                lock_dir=first_st.lock_dir,
                shared_lock=first_st.shared_lock,
                lock_slots=args.lock_slots,
                stagger_sec=args.stagger_sec,
                deadline=deadline,
                no_jitter=no_jitter,
                task_id=task_id,
                min_vram=args.min_vram,
                roll_from=roll_from,
                acct_states=(acct_states if len(acct_states) > 1 else None),
                lock_prefix=first_st.lock_prefix,
                pinned_account=first_st.name,
            )
            if len(acct_states) == 1:
                first_st.active_cnt = dev_new_cnt
            if dev_claimed is not None:
                return _finalize_claimed(
                    args, task_id=task_id, owner=owner, claimed=dev_claimed, context_msg="Claimed warm handoff", dev_mgr=dev_mgr
                )
            if dev_hit_412:
                dev_acct_obj = next((a for a in acct_states if a.name == dev_mgr.last_attempt_account), first_st)
                dev_acct_obj.consecutive_412 += 1
                backup_ready = any(
                    a.name != dev_acct_obj.name
                    and not a.is_full()
                    and bool(a.pool_tasks)
                    and cb.get_cooldown(account=a.name)[0] <= 0
                    and (args.max_412 <= 0 or a.consecutive_412 < args.max_412)
                    for a in acct_states
                )
                rc_412 = _handle_412_hit(
                    args,
                    task_id=task_id,
                    consecutive_412=dev_acct_obj.consecutive_412,
                    round_idx=round_idx,
                    max_rounds=max_rounds,
                    deadline=deadline,
                    no_jitter=no_jitter,
                    cleanup_wait_if_needed=cleanup_wait_if_needed,
                    account=dev_acct_obj.name,
                    has_failover=backup_ready,
                )
                if rc_412 is not None:
                    cleanup_reason = "412 circuit breaker"
                    return rc_412
                continue

            # Periodically re-check active count on jittered round intervals across probed accounts
            to_refresh = [
                a_t for a_t in probe_targets
                if a_t.max_active > 0 and round_idx >= a_t.next_usage_round
            ]
            if to_refresh:
                for a_t in to_refresh:
                    a_t.next_usage_round = round_idx + (3 if no_jitter else random.randint(2, 5))
                if len(to_refresh) == 1:
                    _refresh_account_usage(to_refresh[0])
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(to_refresh))) as upool:
                        list(upool.map(_refresh_account_usage, to_refresh))
                dev_mgr.refresh_live()
                if all(a_t.is_full() for a_t in probe_targets):
                    continue

            # Adaptive jittered backoff: 12-25s for rounds 1-10, 28-60s for rounds 11+ (with occasional longer pause)
            if round_idx <= 10:
                lo, hi = args.backoff_min, max(args.backoff_min, args.backoff_max)
            else:
                lo, hi = max(args.backoff_max, 28.0), max(args.backoff_max + 20.0, 60.0)
            wait_sec = lo if no_jitter else random.uniform(lo, hi)
            if not no_jitter and round_idx >= 5 and args.backoff_min >= 5.0 and random.random() < 0.15:
                wait_sec *= random.uniform(1.20, 1.70)
            if dev_launched:
                wait_sec = max(2.0 if not no_jitter else 0.2, wait_sec - (time.time() - dev_t0))
            print(f">>> No capacity this round; backing off {wait_sec:.1f}s (polling handoffs every ~{args.claim_poll_sec:g}s)...", file=sys.stderr)
            claimed = sleep_with_handoff_watch(
                wait_sec,
                args.claim_poll_sec,
                task_id,
                args.min_vram,
                deadline,
                exclude_session=roll_from,
                account=pinned_acct,
                no_jitter=no_jitter,
            )
            if claimed is not None:
                return _finalize_claimed(
                    args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Claimed warm handoff during backoff", dev_mgr=dev_mgr
                )

        if _STOP_REQUESTED:
            cleanup_reason = "interrupted by signal"
            cleanup_wait_if_needed("Interrupted by signal")
            return 130

        cleanup_reason = "watch budget exhausted"
        cleanup_wait_if_needed(f"Watch budget exhausted ({round_idx} rounds / {(time.time()-start_t)/60.0:.1f}m)")
        return 1
    finally:
        dev_mgr.cleanup(reason=cleanup_reason)


if __name__ == "__main__":
    raise SystemExit(main())
