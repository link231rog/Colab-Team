#!/usr/bin/env python3
"""Colab-Team high-tier GPU grabber & warm-handoff interceptor (stdlib only).

Defaults to unified 80G+ pools (`G4` 96GB + `A100 --high-mem` 80GB, min_vram=75000 MiB):
  - Checks existing local session & instant `colab-board claim` first (0s reuse)
  - Pre-checks `eligibleGpus` once via `colab --logtostderr usage` to drop ineligible tiers
  - Probes pools in parallel under a shared N-slot semaphore (`assign.lock.0..N-1`, 0660)
  - Full 30s server wait per miss (zero orphaned `[?]` VMs) with adaptive short backoff (8-15s)
  - Polls `colab-board claim` every 5s during backoff/cooldown to intercept warm handoffs
  - Anti-false-kill `nvidia-smi` verification (3 retries; keeps session on empty SSH return)
  - Trips a shared team-wide cooldown on HTTP 412 (`TooManyAssignmentsError`)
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
POOL_SPECS: dict[str, tuple[str, list[str], str]] = {
    "g4": ("g4", ["--gpu", "G4"], "G4"),
    "a100-hm": ("a100", ["--gpu", "A100", "--high-mem"], "A100"),
    "a100": ("a100-40g", ["--gpu", "A100"], "A100"),
    "l4": ("l4", ["--gpu", "L4"], "L4"),
    "t4": ("t4", ["--gpu", "T4"], "T4"),
    "h100": ("h100", ["--gpu", "H100"], "H100"),
}


def board_cli_path() -> Path:
    env_p = os.environ.get("COLAB_BOARD_CLI", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return Path(cb.__file__).resolve()


def lock_dir_path() -> tuple[Path, bool]:
    bp = cb.board_path()
    return bp.parent, cb.is_shared_board(bp)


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


def try_claim_handoff(task_id: str, min_vram: int) -> tuple[str, int, str] | None:
    r = run_board(["claim", task_id, "--min-vram", str(min_vram)])
    if r.returncode != 0:
        return None
    parts = r.stdout.strip().split()
    sess = parts[1] if len(parts) >= 2 else ""
    vram = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 0
    gpu = parts[3] if len(parts) >= 4 else "GPU"
    if r.stderr.strip():
        print(r.stderr.strip(), file=sys.stderr)
    return (sess, vram, gpu) if sess else None


def check_existing_sessions(sess_names: list[str]) -> str | None:
    try:
        r = subprocess.run(cb.colab_cmd("sessions"), capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            return None
        for s in sess_names:
            if f"[{s}]" in r.stdout:
                return s
    except Exception:
        pass
    return None


def preflight_usage() -> tuple[int | None, set[str]]:
    """Run one `colab --logtostderr usage` to get active count & ineligible GPU set."""
    active_cnt: int | None = None
    ineligible: set[str] = set()
    try:
        r = subprocess.run(
            cb.colab_cmd("--logtostderr", "usage"),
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
) -> Any:
    """Acquire 1 of N POSIX flock semaphore slots (`assign.lock.0..N-1`).

    Yields slot index (0..N-1), or None if deadline expired or a team 412 cooldown tripped.
    Staggers higher slots so concurrent teammates spread probes across the 30s window.
    """
    lock_dir.mkdir(parents=True, exist_ok=True)
    n_slots = max(1, slots)
    lf = None
    slot_idx: int | None = None
    try:
        while not _STOP_REQUESTED:
            rem_cd, _ = cb.get_cooldown()
            if rem_cd > 0:
                break
            openable = 0
            for idx in range(n_slots):
                lp = lock_dir / f"assign.lock.{idx}"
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
                    f">>> WARNING: no writable assign.lock slots in {lock_dir}; check group permissions (chmod 2770)",
                    file=sys.stderr,
                )
                break
            if deadline > 0 and time.time() >= deadline:
                break
            time.sleep(0.25)

        if slot_idx is not None and slot_idx > 0 and stagger_sec > 0 and not _STOP_REQUESTED:
            delay = random.uniform(stagger_sec * 0.7, stagger_sec * 1.3) * slot_idx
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
) -> tuple[list[tuple[str, str, str]], bool, bool]:
    """Run cross-pool parallel `colab new` under an N-slot account-wide semaphore.

    Returns (won_list[(pool_key, sess, gpu_tag)], hit_412, aborted_by_cooldown_or_deadline).
    Never kills an in-flight POST /tun/m/assign early to prevent orphaned `[?]` VMs.
    """
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_RETRY_BACKOFF"] = "5"

    def run_one(item: tuple[str, str, list[str], str]) -> tuple[str, str, str, int, str]:
        pkey, sess, flags, gpu_tag = item
        cmd = cb.colab_cmd("new", "-s", sess, *flags)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        out = (r.stdout + "\n" + r.stderr).strip()
        return pkey, sess, gpu_tag, r.returncode, out

    with acquire_assign_slot(lock_dir, shared, slots, stagger_sec=stagger_sec, deadline=deadline) as slot_idx:
        if slot_idx is None:
            return [], False, True
        rem_cd, _ = cb.get_cooldown()
        if rem_cd > 0:
            return [], False, True
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(tasks))) as pool:
            results = list(pool.map(run_one, tasks))

    won: list[tuple[str, str, str]] = []
    hit_412 = False
    for pkey, sess, gpu_tag, rc, out in results:
        last_line = out.splitlines()[-1] if out else ""
        print(f"  [slot {slot_idx} | {pkey}] rc={rc} | {last_line}", file=sys.stderr)
        if rc == 0:
            won.append((pkey, sess, gpu_tag))
        elif any(k in out.lower() for k in ("too many active sessions", "allocation refused", "precondition failed", "412")):
            hit_412 = True
    return won, hit_412, False


def verify_vram_safe(sess: str, min_vram: int, retry_delay: float = 5.0) -> tuple[bool, int]:
    """Verify allocated GPU VRAM via `nvidia-smi` (3 retries; keeps VM on empty return)."""
    info = ""
    vram = 0
    for attempt in range(3):
        try:
            r = subprocess.run(
                cb.colab_cmd(
                    "ssh", "-s", sess, "--",
                    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits",
                ),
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
        print(f">>> [{sess}] nvidia-smi returned empty; keeping session to prevent false kill", file=sys.stderr)
        return True, 0
    if min_vram <= 0 or vram >= min_vram:
        return True, vram
    print(f">>> [{sess}] Confirmed VRAM ({vram} MiB) below min ({min_vram} MiB); releasing session", file=sys.stderr)
    subprocess.run(cb.colab_cmd("stop", "-s", sess), capture_output=True, text=True, timeout=20)
    return False, vram


def sleep_with_handoff_watch(
    wait_sec: float,
    poll_sec: float,
    task_id: str,
    min_vram: int,
    deadline: float,
) -> tuple[str, int, str] | None:
    """Sleep adaptively while checking `colab-board claim` every `poll_sec` seconds."""
    end_t = min(time.time() + wait_sec, deadline) if deadline > 0 else (time.time() + wait_sec)
    while not _STOP_REQUESTED:
        claimed = try_claim_handoff(task_id, min_vram)
        if claimed is not None:
            return claimed
        rem = end_t - time.time()
        if rem <= 0:
            return None
        step_end = time.time() + min(poll_sec, rem)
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
        }
    )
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
        f"- gpu: {gpu or '?'} (VRAM={vram_mib} MiB)",
        f"- workdir: {workdir}",
        f"- protocol: Follow Colab-Team rules — verify `nvidia-smi`, work isolated in `/content/{task_id}`, anchor on task completion (no per-task CU cap), run a T+5m throughput/VRAM squeeze check to calibrate stage ETA, run active 10m patrols diagnosing speed/stage bottlenecks/metrics (hot-tuning from ckpt when needed) while updating `colab-board progress`, and release via `colab-board finish` after verifying off-machine artifacts.",
    ]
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
        args, mode=mode, task_id=task_id, sess=sess, gpu=gpu, vram_mib=vram_mib, workdir=workdir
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
        }
    )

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
        f"gpu={gpu or '?'}, vram={vram_mib}MiB. Verify nvidia-smi, launch experiment, and start periodic patrols."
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
        any_ok = run_wake_t3(
            args.wake_t3,
            mode=mode,
            task_id=task_id,
            sess=sess,
            gpu=gpu,
            vram_mib=vram_mib,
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
        ) or any_ok

    if not any_ok and args.on_wake_fail == "hold":
        grace_m = max(0.0, float(args.wake_fail_grace_min))
        print(
            f">>> All wake hooks failed with --on-wake-fail hold; entering {grace_m:g}m grace hold before auto-stop",
            file=sys.stderr,
        )
        fin_cmd = ["finish", task_id, "--session", sess, "--gpu", gpu, "--vram", str(vram_mib), "--grace-min", str(grace_m)]
        if cb.is_shared_board() or cb.team_handoff_enabled(getattr(args, "allow_team", False)):
            fin_cmd.append("--allow-team")
        fin = run_board(fin_cmd)
        if fin.returncode in (0, 4):
            m_oid = re.search(r"offer_id=([a-f0-9]+)", fin.stdout)
            if m_oid:
                rp = run_board(["reap", task_id, "--session", sess, "--offer-id", m_oid.group(1), "--wait"])
                if rp.returncode == 3:
                    print(f">>> Grace hold expired unclaimed; safely stopping {sess}", file=sys.stderr)
                    subprocess.run(cb.colab_cmd("stop", "-s", sess), capture_output=True, text=True, timeout=20)
        elif fin.returncode == 3:
            print(f">>> No waiters and zero grace hold; safely stopping {sess}", file=sys.stderr)
            subprocess.run(cb.colab_cmd("stop", "-s", sess), capture_output=True, text=True, timeout=20)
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
        if k not in POOL_SPECS:
            raise SystemExit(f"ERROR: unknown pool '{k}'; choose from {', '.join(POOL_SPECS)}")
        if k not in pools:
            pools.append(k)
    if not pools:
        raise SystemExit("ERROR: --pools cannot be empty")
    return pools


def _finalize_claimed(
    args: argparse.Namespace,
    *,
    task_id: str,
    owner: str,
    claimed: tuple[str, int, str],
    context_msg: str,
) -> int:
    sess, vram, gpu = claimed
    print(f">>> {context_msg}: {sess} ({gpu}, VRAM={vram} MiB; use /content/{task_id})", file=sys.stderr)
    if args.eta_min is not None:
        run_board(["progress", task_id, "--pct", "0", "--eta-min", str(args.eta_min)])
    dispatch_wakeups(args, mode="CLAIMED", task_id=task_id, owner=owner, sess=sess, gpu=gpu, vram_mib=vram)
    print(f"CLAIMED {sess} {vram} {gpu}")
    return 0


def main() -> int:
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    ap = argparse.ArgumentParser(
        description="Colab-Team orphan-free GPU grabber & warm-handoff interceptor"
    )
    ap.add_argument("task", help="<owner>-<task> (or short <task> auto-prefixed by current owner)")
    ap.add_argument("--min-vram", type=int, default=75000, help="Min VRAM MiB (default: 75000 for unified 80G+ G4/A100-HM)")
    ap.add_argument("--pools", default="g4,a100-hm", help="Comma-separated pools (default: g4,a100-hm)")
    ap.add_argument("--prefer", default="g4", help="Preferred pool to keep on multi-win (default: g4)")
    ap.add_argument("--keep", type=int, default=1, help="Number of GPUs to keep on multi-win (default: 1)")
    ap.add_argument("--max-min", type=float, default=20.0, help="Max watch duration in minutes (default: 20, 0=single round)")
    ap.add_argument("--max-rounds", type=int, default=0, help="Optional hard round cap (default: 0=bounded by --max-min)")
    ap.add_argument("--max-active", type=int, default=0, help="Optional active-VM cap (default: 0=disabled, trust real 412)")
    ap.add_argument("--ttl-min", type=int, default=180, help="Board wait queue TTL in minutes (default: 180)")
    ap.add_argument("--keep-wait", action="store_true", help="Keep waiting-queue entry on board.json when interrupted or timed out")
    ap.add_argument("--allow-team", action="store_true", help="Allow team handoff when --on-wake-fail hold releases an unclaimed GPU")
    ap.add_argument("--eta-min", type=float, default=None, help="Initial estimated runtime in minutes for board progress bar")
    ap.add_argument("--note", default="", help="Optional task note recorded on board.json")
    ap.add_argument("--backoff-min", type=float, default=8.0, help="Initial round backoff min seconds (default: 8)")
    ap.add_argument("--backoff-max", type=float, default=15.0, help="Initial round backoff max seconds (default: 15)")
    ap.add_argument("--claim-poll-sec", type=float, default=5.0, help="Warm-handoff poll interval during backoff (default: 5)")
    ap.add_argument("--vram-retry-sec", type=float, default=5.0, help="Delay between nvidia-smi retries (default: 5)")
    ap.add_argument("--lock-slots", type=int, default=default_lock_slots(), help="Shared semaphore slots (default: $COLAB_LOCK_SLOTS or 3 => up to 6 in-flight)")
    ap.add_argument("--stagger-sec", type=float, default=4.0, help="Per-slot stagger delay in seconds to spread probes (default: 4)")
    ap.add_argument("--cooldown-sec", type=float, default=default_cooldown_sec(), help="Team-wide cooldown seconds on HTTP 412 (default: $COLAB_412_COOLDOWN_SEC or 180)")
    ap.add_argument("--wake-agent", choices=("codex", "codex-queue", "claude", "agy", "t3"), default="", help="Painlessly wake a coding agent when GPU is ready")
    ap.add_argument("--wake-session", default="", help="Existing session/thread ID (or 'last') to resume/queue with --wake-agent")
    ap.add_argument("--wake-workdir", default="", help="Project working directory for --wake-agent (default: current dir)")
    ap.add_argument("--wake-prompt", default="", help="Instructions injected into the woken agent alongside GPU session context")
    ap.add_argument("--wake-prompt-file", default="", help="Optional file containing longer instructions for --wake-agent")
    ap.add_argument("--wake-agent-args", default="", help="Optional extra CLI flags forwarded verbatim to --wake-agent (e.g. '--model ...')")
    ap.add_argument("--wake-log", default="", help="Log path for detached --wake-agent output (default: ~/colab-runs/wake-<task>.log)")
    ap.add_argument("--wake-webhook", default=os.environ.get("COLAB_WAKE_WEBHOOK", "").strip(), help="HTTP(S) webhook URL (generic/Feishu/DingTalk/Slack) POSTed when GPU is ready (default: $COLAB_WAKE_WEBHOOK)")
    ap.add_argument("--wake-cmd", default="", help="Optional local wakeup shell command run under caller's own user (supports {session},{task},{gpu},{vram})")
    ap.add_argument("--wake-t3", default="", help="Optional T3 Code threadId to wake via acp-mcp-call t3_thread_send")
    ap.add_argument("--on-wake-fail", choices=("keep", "hold"), default="keep", help="If all wake hooks fail: keep=preserve GPU (default, anti-false-kill); hold=10m grace hold then auto-stop if unclaimed")
    ap.add_argument("--wake-fail-grace-min", type=float, default=10.0, help="Grace hold minutes used with --on-wake-fail hold (default: 10)")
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
    prefer = args.prefer.strip().lower()
    keep_count = max(1, args.keep)

    # Order pools with preferred pool first
    pools.sort(key=lambda p: (0 if p == prefer else 1))

    # Build per-pool session names
    pool_tasks: list[tuple[str, str, list[str], str]] = []
    for pkey in pools:
        suf, flags, gpu_tag = POOL_SPECS[pkey]
        sess = f"{task_id}-{suf}"
        pool_tasks.append((pkey, sess, flags, gpu_tag))

    # 1. Reuse existing local session if already present (also register & fire wakeups!)
    existing = check_existing_sessions([t[1] for t in pool_tasks])
    if existing:
        ex_gpu = next((t[3] for t in pool_tasks if t[1] == existing), "GPU")
        _, ex_vram = verify_vram_safe(existing, min_vram=0, retry_delay=min(args.vram_retry_sec, 2.0))
        reg_cmd = ["register", task_id, "--session", existing, "--gpu", ex_gpu, "--vram", str(ex_vram)]
        if args.eta_min is not None:
            reg_cmd += ["--eta-min", str(args.eta_min)]
        if args.note:
            reg_cmd += ["--note", args.note]
        run_board(reg_cmd)
        print(f">>> Reusing existing local session [{existing}] ({ex_gpu}, VRAM={ex_vram} MiB)", file=sys.stderr)
        dispatch_wakeups(args, mode="EXISTING", task_id=task_id, owner=owner, sess=existing, gpu=ex_gpu, vram_mib=ex_vram)
        print(f"GRABBED {existing} {ex_gpu} {ex_vram}")
        return 0

    # 2. Register wait & attempt 0-second warm handoff claim
    wait_cmd = ["wait", task_id, "--min-vram", str(args.min_vram), "--ttl-min", str(args.ttl_min)]
    if args.note:
        wait_cmd += ["--note", args.note]
    run_board(wait_cmd)

    def cleanup_wait_if_needed(reason: str) -> None:
        if not args.keep_wait:
            run_board(["cancel", task_id])
            print(f">>> {reason}; cancelled wait entry for {task_id} (pass --keep-wait to preserve)", file=sys.stderr)
        else:
            print(f">>> {reason}; wait entry preserved for {task_id} (--keep-wait)", file=sys.stderr)

    claimed = try_claim_handoff(task_id, args.min_vram)
    if claimed is not None:
        return _finalize_claimed(args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Claimed warm handoff (0s)")

    # 3. Pre-flight check: eligibleGpus + optional --max-active
    active_cnt, ineligible = preflight_usage()
    if args.max_active > 0 and active_cnt is not None and active_cnt >= args.max_active:
        print(
            f">>> Active assignments ({active_cnt}) reached custom --max-active cap ({args.max_active})",
            file=sys.stderr,
        )
        return 2

    if ineligible:
        filtered = [t for t in pool_tasks if t[3].upper() not in ineligible]
        dropped = [t[0] for t in pool_tasks if t[3].upper() in ineligible]
        if dropped:
            print(f">>> Pre-flight dropped ineligible pools: {', '.join(dropped)}", file=sys.stderr)
        if not filtered:
            cleanup_wait_if_needed(f"All requested pools are ineligible ({', '.join(sorted(ineligible))})")
            return 2
        pool_tasks = filtered

    lock_dir, shared_lock = lock_dir_path()
    start_t = time.time()
    deadline = (start_t + args.max_min * 60.0) if args.max_min > 0 else 0.0
    max_rounds = args.max_rounds if args.max_rounds > 0 else (1 if args.max_min <= 0 else 10_000)

    round_idx = 0
    while round_idx < max_rounds and not _STOP_REQUESTED:
        if round_idx > 0 and deadline > 0 and time.time() >= deadline:
            break

        # Respect team-wide 412 cooldown circuit breaker (still polls warm handoffs every 5s!)
        rem_cd, cd_reason = cb.get_cooldown()
        if rem_cd > 0:
            print(
                f">>> Team 412 cooldown active ({rem_cd:.0f}s left, {cd_reason or '412'}); pausing probes, polling handoffs every {args.claim_poll_sec:g}s...",
                file=sys.stderr,
            )
            claimed = sleep_with_handoff_watch(rem_cd, args.claim_poll_sec, task_id, args.min_vram, deadline)
            if claimed is not None:
                return _finalize_claimed(args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Claimed warm handoff during cooldown")
            if _STOP_REQUESTED:
                break
            if deadline > 0 and time.time() >= deadline:
                cleanup_wait_if_needed("Watch budget expired during team 412 cooldown")
                return 2
            continue

        round_idx += 1

        # Refresh wait & check warm handoff right before probing
        if round_idx > 1 and round_idx % 5 == 1:
            run_board(wait_cmd)
        claimed = try_claim_handoff(task_id, args.min_vram)
        if claimed is not None:
            return _finalize_claimed(args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Claimed warm handoff")

        names_str = " + ".join(f"{t[0]}({t[1]})" for t in pool_tasks)
        elapsed_m = (time.time() - start_t) / 60.0
        print(f"=== Grab round {round_idx} ({elapsed_m:.1f}m, slots={args.lock_slots}) | {names_str} ===", file=sys.stderr)
        won, hit_412, aborted = probe_pools_locked(
            lock_dir, shared_lock, args.lock_slots, args.stagger_sec, deadline, pool_tasks
        )
        if aborted:
            if _STOP_REQUESTED:
                break
            rem_cd, _ = cb.get_cooldown()
            if rem_cd > 0:
                round_idx -= 1
                continue
            break

        if won:
            # Sort winners with preferred pool first
            won.sort(key=lambda w: (0 if w[0] == prefer else 1))
            kept: list[tuple[str, str, str, int]] = []
            for pkey, sess, gpu_tag in won:
                ok, vram = verify_vram_safe(sess, args.min_vram, retry_delay=args.vram_retry_sec)
                if ok:
                    kept.append((pkey, sess, gpu_tag, vram))
            if len(kept) > keep_count:
                for _, extra_sess, _, _ in kept[keep_count:]:
                    print(f">>> Multi-win; keeping preferred {kept[0][1]}, stopping extra {extra_sess}", file=sys.stderr)
                    subprocess.run(cb.colab_cmd("stop", "-s", extra_sess), capture_output=True, text=True, timeout=20)
                kept = kept[:keep_count]
            if kept:
                _, win_sess, win_gpu, win_vram = kept[0]
                reg_cmd = ["register", task_id, "--session", win_sess, "--gpu", win_gpu, "--vram", str(win_vram)]
                if args.eta_min is not None:
                    reg_cmd += ["--eta-min", str(args.eta_min)]
                if args.note:
                    reg_cmd += ["--note", args.note]
                run_board(reg_cmd)
                print(f">>> GPU acquired; keeping: {' '.join(k[1] for k in kept)}", file=sys.stderr)
                dispatch_wakeups(args, mode="GRABBED", task_id=task_id, owner=owner, sess=win_sess, gpu=win_gpu, vram_mib=win_vram)
                print(f"GRABBED {win_sess} {win_gpu} {win_vram}")
                return 0

        if hit_412:
            if args.cooldown_sec > 0:
                cb.set_cooldown(args.cooldown_sec, reason=f"412 by {task_id}")
            can_wait_cd = (
                args.cooldown_sec > 0
                and round_idx < max_rounds
                and (deadline <= 0 or time.time() < deadline)
                and not _STOP_REQUESTED
            )
            if can_wait_cd:
                print(
                    f">>> Hit HTTP 412 (platform concurrency cap/rate limit); tripped {args.cooldown_sec:g}s team cooldown and switching to handoff watch",
                    file=sys.stderr,
                )
                continue
            cleanup_wait_if_needed(
                f"Hit HTTP 412 (platform concurrency cap/rate limit; tripped {args.cooldown_sec:g}s team cooldown)"
            )
            return 2

        if _STOP_REQUESTED or round_idx >= max_rounds or (deadline > 0 and time.time() >= deadline):
            break

        # Adaptive backoff: 8-15s for rounds 1-10, 20-35s for rounds 11+ (with 5s handoff polling!)
        if round_idx <= 10:
            lo, hi = args.backoff_min, max(args.backoff_min, args.backoff_max)
        else:
            lo, hi = max(args.backoff_max, 20.0), max(args.backoff_max + 15.0, 35.0)
        wait_sec = random.uniform(lo, hi)
        print(f">>> No capacity this round; backing off {wait_sec:.1f}s (polling handoffs every {args.claim_poll_sec:g}s)...", file=sys.stderr)
        claimed = sleep_with_handoff_watch(wait_sec, args.claim_poll_sec, task_id, args.min_vram, deadline)
        if claimed is not None:
            return _finalize_claimed(args, task_id=task_id, owner=owner, claimed=claimed, context_msg="Claimed warm handoff during backoff")

    if _STOP_REQUESTED:
        cleanup_wait_if_needed("Interrupted by signal")
        return 130

    cleanup_wait_if_needed(f"Watch budget exhausted ({round_idx} rounds / {(time.time()-start_t)/60.0:.1f}m)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
