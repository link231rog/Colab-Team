#!/usr/bin/env python3
"""Colab-Team safe code sync, 2-step detached launcher, bounded exec, and JIT cache CLI (stdlib only).

Prevents the highest-frequency Colab environment & transfer pitfalls:
  - `push`    : Streams clean source tarballs via stdlib `tarfile` (zero macOS xattr
                warnings), excluding `data/`, logs, runs, checkpoints, and large
                binary formats by default, with a hard payload size cap (default 20 MiB).
  - `launch`  : Uploads a local script in step 1 with exact remote byte-count check
                (eliminating 0-byte scripts from `cat && nohup ... &` precedence bugs),
                then starts detached via `setsid` in step 2 with liveness + log check
                (optionally paired with a `--sync-every 15` off-machine checkpoint daemon).
  - `watch-sync`: Runs a zero-GPU, low-I/O (`nice -n 19 ionice -c 3`, `flock`-guarded)
                periodic incremental sync daemon pushing checkpoints/caches to HF Buckets,
                GCS, S3, or rclone every N minutes, writing `last_sync.json` for RPO checks,
                and performing a final sync when the watched job PID exits.
  - `exec`    : Wraps `colab exec` in an OS-level process-group timeout so upstream
                init-cell WebSocket stalls cannot hang indefinitely.
  - `jit-key` / `jit-save` / `jit-load`: Persists and restores architecture-keyed
                (`sm<CC>-cu<ver>-py<xy>-<pkg><ver>`) Triton/FlashInfer/TVM-FFI/Torch
                JIT caches via cloud object storage to skip 5-7m cold `nvcc` stalls.
  - `inspect` : Single-SSH patrol probe capturing GPU/disk/RPO, parsed training/RL/eval
                metric trajectories, artifact data-quality stats (parse/empty/duplicate/
                degenerate-repeat rates + live sample previews), and optional
                `patrol_spec.json` early-stop threshold evaluation (`ok|warn|abort`).
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import datetime
import email.utils
import fnmatch
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_board as cb  # noqa: E402

DEFAULT_EXCLUDE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        ".tox",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".ipynb_checkpoints",
        "logs",
        "runs",
        "outputs",
        "checkpoints",
        "wandb",
        "mlruns",
        "hf_cache",
        "data",
        "dist",
        "build",
    }
)

DEFAULT_EXCLUDE_GLOBS = (
    "*.pt",
    "*.pth",
    "*.bin",
    "*.safetensors",
    "*.ckpt",
    "*.parquet",
    "*.jsonl",
    "*.sqlite",
    "*.sqlite3",
    "*.db",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.zip",
    "*.gguf",
    "*.h5",
    "*.hdf5",
    "*.npz",
    "*.npy",
    "*.pkl",
    "*.pickle",
    "*.pyc",
    "*.pyo",
    "*.egg-info",
    ".DS_Store",
    "._*",
)


def _check_session_owner(session: str, *, allow_team: bool = False, account: str = "") -> str:
    del account  # reserved for callers passing explicit resolved account context
    sess = session.strip()
    if not sess or sess.startswith("-"):
        raise SystemExit(f"ERROR: invalid session name: {session!r}")
    enforce = (cb.is_shared_board() or os.environ.get("COLAB_BOARD_ENFORCE_OWNER") == "1") and not allow_team
    if enforce:
        gt = cb.resolve_gcp_target(sess)
        owner_target = str((gt.get("alias") or gt.get("instance")) if gt else sess)
        owner = cb.parse_owner(owner_target)
        me = cb.resolve_current_owner(strict=True)
        if owner != me:
            raise SystemExit(
                f"ERROR: owner mismatch: current user '{me}' cannot access session '{sess}' (owner '{owner}')"
            )
    return sess


def _norm_rel(path_str: str) -> str:
    cleaned = path_str.strip().replace("\\", "/").strip("/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _is_included(rel_posix: str, includes: set[str]) -> bool:
    for inc in includes:
        if rel_posix == inc or rel_posix.startswith(inc + "/"):
            return True
    return False


def _is_include_ancestor(rel_dir: str, includes: set[str]) -> bool:
    prefix = rel_dir + "/"
    for inc in includes:
        if inc == rel_dir or inc.startswith(prefix):
            return True
    return False


def _matches_any_glob(name: str, rel_posix: str, patterns: tuple[str, ...]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
            return True
    return False


def collect_source_files(
    root: Path,
    *,
    extra_excludes: list[str] | None = None,
    includes: list[str] | None = None,
) -> tuple[list[tuple[Path, str, int]], int]:
    """Collect regular source files under `root`, honoring default exclusions and explicit includes."""
    root = root.resolve()
    inc_set = {_norm_rel(p) for p in (includes or []) if _norm_rel(p)}
    extra_globs = tuple(extra_excludes or [])
    all_globs = DEFAULT_EXCLUDE_GLOBS + extra_globs

    selected: list[tuple[Path, str, int]] = []
    excluded_count = 0

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur = Path(dirpath)
        rel_cur = "" if cur == root else cur.relative_to(root).as_posix()

        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            rel_d = f"{rel_cur}/{d}" if rel_cur else d
            if _is_included(rel_d, inc_set) or _is_include_ancestor(rel_d, inc_set):
                kept_dirs.append(d)
                continue
            if d in DEFAULT_EXCLUDE_DIRS or _matches_any_glob(d, rel_d, all_globs):
                excluded_count += 1
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            rel_f = f"{rel_cur}/{fn}" if rel_cur else fn
            abs_f = cur / fn
            if abs_f.is_symlink() or not abs_f.is_file():
                continue
            if not _is_included(rel_f, inc_set) and _matches_any_glob(fn, rel_f, all_globs):
                excluded_count += 1
                continue
            try:
                sz = abs_f.stat().st_size
            except OSError:
                continue
            selected.append((abs_f, rel_f, sz))

    return selected, excluded_count


def build_clean_tar_gz(files: list[tuple[Path, str, int]]) -> bytes:
    """Build a gzipped tar stream with zero macOS xattr / AppleDouble PAX headers."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tf:
        for abs_f, rel_f, sz in files:
            st = abs_f.stat()
            ti = tarfile.TarInfo(name=rel_f)
            ti.size = sz
            ti.mode = st.st_mode & 0o777
            ti.mtime = int(st.st_mtime)
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            with abs_f.open("rb") as fh:
                tf.addfile(ti, fh)
    return buf.getvalue()


def _is_ssh_429(proc: subprocess.CompletedProcess[bytes] | subprocess.CompletedProcess[str]) -> bool:
    err = proc.stderr.decode("utf-8", errors="ignore") if isinstance(proc.stderr, bytes) else (proc.stderr or "")
    out = proc.stdout.decode("utf-8", errors="ignore") if isinstance(proc.stdout, bytes) else (proc.stdout or "")
    text = f"{out}\n{err}".lower()
    return "429" in text or "already-active ssh session" in text


def _resolve_sess_acct(sess: str, *, account: str = "", task_id: str = "") -> str:
    return cb.resolve_session_account(sess, task_id=task_id, explicit_account=account)


def _ssh_run_with_429_retry(
    sess: str,
    cmd_str: str,
    *,
    account: str = "",
    input_bytes: bytes | None = None,
    timeout: float = 60.0,
    retry_delay: float = 5.0,
) -> subprocess.CompletedProcess[bytes] | subprocess.CompletedProcess[str]:
    """Run one remote SSH command routed either to opt-in GCE target or Colab account SSH (with 429 retry)."""
    gcp_tgt = cb.resolve_gcp_target(sess)
    if gcp_tgt is not None:
        cmd = cb.build_gcp_ssh_cmd(gcp_tgt, cmd_str)
        env = os.environ.copy()
        if input_bytes is not None:
            return subprocess.run(cmd, env=env, input=input_bytes, capture_output=True, timeout=timeout)
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)

    acct = _resolve_sess_acct(sess, account=account)
    cmd, env = cb.colab_exec_spec("ssh", "-s", sess, "--", cmd_str, account=acct)
    if input_bytes is not None:
        r = subprocess.run(cmd, env=env, input=input_bytes, capture_output=True, timeout=timeout)
        if r.returncode != 0 and _is_ssh_429(r) and retry_delay > 0:
            time.sleep(retry_delay)
            r = subprocess.run(cmd, env=env, input=input_bytes, capture_output=True, timeout=timeout)
        return r
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 and _is_ssh_429(r) and retry_delay > 0:
        time.sleep(retry_delay)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    return r


def _decode_output(val: bytes | str | None) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore")
    return str(val or "")


def _read_local_hf_token() -> str:
    """Read local HuggingFace token without ever echoing or passing it in CLI arguments."""
    for env_k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = (os.environ.get(env_k) or "").strip()
        if val:
            return val
    cands: list[Path] = []
    if os.environ.get("HF_TOKEN_PATH"):
        cands.append(Path(os.environ["HF_TOKEN_PATH"]).expanduser())
    if os.environ.get("HF_HOME"):
        cands.append(Path(os.environ["HF_HOME"]).expanduser() / "token")
    cands.append(Path.home() / ".cache/huggingface/token")
    cands.append(Path.home() / ".huggingface/token")
    for p in cands:
        try:
            if p.is_file():
                val = p.read_text(encoding="utf-8", errors="ignore").strip()
                if val:
                    return val
        except OSError:
            continue
    return ""


def _hf_auth_stdin_wrap(cmd_str: str, *, allow_hf_auth: bool = True) -> tuple[str, bytes | None]:
    """Prepend zero-extra-SSH stdin HF token injection (0600) when local token exists."""
    if not allow_hf_auth or os.environ.get("COLAB_SYNC_NO_HF_AUTH") == "1":
        return cmd_str, None
    tok = _read_local_hf_token()
    if not tok:
        return cmd_str, None
    prefix = (
        'if [ ! -s "$HOME/.cache/huggingface/token" ]; then '
        'mkdir -p "$HOME/.cache/huggingface" && umask 077 && '
        'cat > "$HOME/.cache/huggingface/token" && chmod 600 "$HOME/.cache/huggingface/token"; '
        'else cat >/dev/null; fi && '
    )
    return prefix + cmd_str, (tok + "\n").encode("utf-8")


def _ensure_remote_hf_token(
    sess: str,
    *,
    account: str = "",
    force: bool = False,
    retry_delay: float = 5.0,
    timeout: float = 30.0,
) -> tuple[str, str]:
    """Inject local HF token onto remote VM ~/.cache/huggingface/token (0600) via stdin."""
    tok = _read_local_hf_token()
    if not tok:
        return "skipped_no_local", "no local HF token found (run `hf auth login` or set HF_TOKEN)"
    if force:
        remote_cmd = (
            'mkdir -p "$HOME/.cache/huggingface" && umask 077 && '
            'cat > "$HOME/.cache/huggingface/token" && chmod 600 "$HOME/.cache/huggingface/token" && '
            'echo "COLAB_HF_AUTH INJECTED"'
        )
    else:
        remote_cmd = (
            'if [ -s "$HOME/.cache/huggingface/token" ]; then '
            'cat >/dev/null && echo "COLAB_HF_AUTH EXISTS"; '
            'else mkdir -p "$HOME/.cache/huggingface" && umask 077 && '
            'cat > "$HOME/.cache/huggingface/token" && chmod 600 "$HOME/.cache/huggingface/token" && '
            'echo "COLAB_HF_AUTH INJECTED"; fi'
        )
    r = _ssh_run_with_429_retry(
        sess,
        remote_cmd,
        account=account,
        input_bytes=(tok + "\n").encode("utf-8"),
        timeout=timeout,
        retry_delay=retry_delay,
    )
    out = _decode_output(r.stdout)
    err = _decode_output(r.stderr).strip()
    if r.returncode != 0:
        return "error", f"rc={r.returncode}: {err or out.strip()}"
    if "COLAB_HF_AUTH EXISTS" in out:
        return "exists", "~/.cache/huggingface/token already present"
    return "injected", "~/.cache/huggingface/token written (0600)"


def cmd_auth_hf(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
    status, detail = _ensure_remote_hf_token(
        sess,
        account=acct,
        force=bool(getattr(args, "force", False)),
        retry_delay=float(getattr(args, "retry_delay", 5.0)),
        timeout=float(getattr(args, "timeout", 30.0)),
    )
    if status == "skipped_no_local":
        print(f"ERROR: {detail}", file=sys.stderr)
        return 2
    if status == "error":
        print(f"ERROR: auth-hf failed on {sess}: {detail}", file=sys.stderr)
        return 1
    print(f"HF_AUTH session={sess} status={status} detail={detail}")
    return 0


_KEEPALIVE_TOK_MARKER = "COLAB_KA_TOK_JSON:"
_KEEPALIVE_BASE_URL = "https://colab.research.google.com"
_KEEPALIVE_LOG_MAX_BYTES = 512 * 1024
_KEEPALIVE_STOP = False


def _handle_keepalive_signal(_signum: int, _frame: Any) -> None:
    global _KEEPALIVE_STOP
    _KEEPALIVE_STOP = True


def _fetch_account_access_token(account: str = "") -> tuple[str, float]:
    """Fetch a fresh Gaia access token (and expiry ts) via google-colab-cli auth without printing secrets."""
    acct = (account or "").strip().lower()
    py = cb._resolve_colab_python()
    if not py:
        raise RuntimeError("google-colab-cli python runtime not found")
    spec = cb.get_account_spec(acct) if acct else None
    auth_mode = str((spec or {}).get("auth") or os.environ.get("COLAB_CLI_AUTH") or "oauth2").strip().lower()
    env = cb.colab_env(account=acct)
    code = (
        "import datetime, json, warnings\n"
        "from unittest.mock import patch\n"
        "warnings.filterwarnings('ignore')\n"
        "from google.auth import _cloud_sdk\n"
        "from google.auth.transport.requests import Request\n"
        "from colab_cli.auth import AuthProvider, get_credentials\n"
        f"prov = AuthProvider.ADC if {auth_mode!r} == 'adc' else AuthProvider.OAUTH2\n"
        "with patch.object(_cloud_sdk, 'get_project_id', return_value='colab-cli'):\n"
        "    s = get_credentials(provider=prov)\n"
        "c = s.credentials\n"
        "if not c.token or not c.valid:\n"
        "    c.refresh(Request())\n"
        "exp = 0.0\n"
        "if getattr(c, 'expiry', None) is not None:\n"
        "    dt = c.expiry if c.expiry.tzinfo is not None else c.expiry.replace(tzinfo=datetime.timezone.utc)\n"
        "    exp = float(dt.timestamp())\n"
        f"print({_KEEPALIVE_TOK_MARKER!r} + json.dumps({{'token': c.token, 'exp': exp}}))\n"
    )
    r = subprocess.run([py, "-c", code], env=env, capture_output=True, text=True, timeout=40)
    if r.returncode != 0:
        raise RuntimeError(f"token fetch failed (rc={r.returncode}): {(r.stderr or r.stdout).strip()[:200]}")
    for ln in reversed((r.stdout or "").splitlines()):
        if ln.startswith(_KEEPALIVE_TOK_MARKER):
            obj = json.loads(ln[len(_KEEPALIVE_TOK_MARKER):])
            tok = str(obj.get("token") or "").strip()
            if tok:
                return tok, float(obj.get("exp") or 0.0)
    raise RuntimeError("token fetch returned empty token")


def _colab_ping_keepalive_http(endpoint: str, token: str, timeout: float = 10.0) -> tuple[bool, int | str, str]:
    """Send official Colab Tunnel Frontend keep-alive ping (GET /tun/m/<ep>/keep-alive/)."""
    url = f"{_KEEPALIVE_BASE_URL}/tun/m/{urllib.parse.quote(endpoint, safe='')}/keep-alive/?authuser=0"
    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
            "X-Colab-Tunnel": "Google",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = int(getattr(resp, "status", 200) or 200)
            return (200 <= code < 300), code, "ok"
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="ignore")[:180].strip()
        except Exception:
            pass
        return False, int(exc.code), body or str(exc.reason)
    except TimeoutError:
        # Upstream Colab TFE records activity on arrival; read timeouts still count as success.
        return True, "read_timeout", "tfe_accepted_timeout"
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            return True, "read_timeout", "tfe_accepted_timeout"
        return False, "net_err", str(exc.reason)[:160]
    except Exception as exc:
        return False, "err", str(exc)[:160]


def _check_endpoint_in_assignments(endpoint: str, token: str, timeout: float = 10.0) -> bool | None:
    """Return True if endpoint exists, False if confirmed gone (200 valid list), None on transient error."""
    url = f"{_KEEPALIVE_BASE_URL}/tun/m/assignments?authuser=0"
    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").lstrip()
    except Exception:
        return None
    if raw.startswith(")]}'"):
        nl = raw.find("\n")
        raw = raw[nl + 1:] if nl >= 0 else raw[4:]
    try:
        data = json.loads(raw)
        items = data.get("assignments")
        if not isinstance(items, list):
            return None
        return any(str(a.get("endpoint") or "").strip() == endpoint for a in items if isinstance(a, dict))
    except Exception:
        return None


def _ka_log(log_path: Path, msg: str) -> None:
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists() and log_path.stat().st_size > _KEEPALIVE_LOG_MAX_BYTES:
            tail = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-50:]
            log_path.write_text("\n".join(tail) + "\n", encoding="utf-8")
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{ts} {msg}\n")
    except OSError:
        pass


def _resolve_keepalive_target(sess: str, endpoint: str = "", account: str = "") -> tuple[str, str, str]:
    s = str(sess or "").strip()
    ep = str(endpoint or "").strip()
    acct = _resolve_sess_acct(s, account=account) if s else str(account or "").strip().lower()
    if not ep and s:
        ep = cb.resolve_endpoint(s, account=acct)
    return s, ep, acct


def _start_keepalive_daemon(
    sess: str,
    *,
    endpoint: str = "",
    account: str = "",
    interval_sec: float = 60.0,
    wait_sec: float = 10.0,
) -> tuple[int, str]:
    s, ep, acct = _resolve_keepalive_target(sess, endpoint=endpoint, account=account)
    if cb.is_gcp_endpoint(ep) or (s and cb.resolve_gcp_target(s) is not None):
        return 0, f"KEEPALIVE_SKIPPED {s or ep} (GCP target has no 90m Colab idle timeout)"
    if not ep:
        return 2, f"ERROR: cannot resolve Colab endpoint for '{s}'; run `colab sessions` first or pass --endpoint"
    st_path = cb.keepalive_state_path(session=s, endpoint=ep)
    if st_path.is_file():
        try:
            cur = json.loads(st_path.read_text(encoding="utf-8"))
            cur_pid = int(cur.get("pid") or 0)
            if cur_pid > 0 and cb._pid_is_keepalive(cur_pid):
                return 0, f"KEEPALIVE_ALREADY_RUNNING pid={cur_pid} sess={s or '?'} ep={ep} status={cur.get('last_status', '?')}"
        except Exception:
            pass
    st_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = st_path.with_suffix(".log")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "keepalive",
        "run",
        "--endpoint",
        ep,
        "--interval",
        f"{max(15.0, float(interval_sec)):g}",
    ]
    if s:
        cmd.extend(["-s", s])
    if acct:
        cmd.extend(["--account", acct])
    if log_path.exists() and log_path.stat().st_size > _KEEPALIVE_LOG_MAX_BYTES:
        log_path.write_text("", encoding="utf-8")
    with open(log_path, "ab") as lf:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True)
    if wait_sec <= 0:
        return 0, f"KEEPALIVE_STARTED pid={proc.pid} sess={s or '?'} ep={ep} log={log_path}"
    deadline = time.time() + wait_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-1:] if log_path.exists() else []
            return proc.returncode or 1, f"ERROR: keepalive exited early (rc={proc.returncode}): {''.join(tail)}"
        if st_path.is_file():
            try:
                cur = json.loads(st_path.read_text(encoding="utf-8"))
                if int(cur.get("pid") or 0) == proc.pid and (int(cur.get("pings_ok") or 0) > 0 or int(cur.get("pings_err") or 0) > 0):
                    return 0, f"KEEPALIVE_STARTED pid={proc.pid} sess={s or '?'} ep={ep} first={cur.get('last_status')} log={log_path}"
            except Exception:
                pass
        time.sleep(0.25)
    return 0, f"KEEPALIVE_STARTED pid={proc.pid} sess={s or '?'} ep={ep} first=pending log={log_path}"


def _run_keepalive_loop(
    sess: str,
    endpoint: str,
    *,
    account: str = "",
    interval_sec: float = 60.0,
    max_pings: int = 0,
) -> int:
    global _KEEPALIVE_STOP
    _KEEPALIVE_STOP = False
    signal.signal(signal.SIGTERM, _handle_keepalive_signal)
    signal.signal(signal.SIGINT, _handle_keepalive_signal)
    st_path = cb.keepalive_state_path(session=sess, endpoint=endpoint)
    log_path = st_path.with_suffix(".log")
    interval = max(15.0, float(interval_sec))
    tok, tok_exp = "", 0.0
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "session": sess,
        "endpoint": endpoint,
        "account": account,
        "interval_sec": interval,
        "started_at": time.time(),
        "last_ok_at": 0.0,
        "last_ping_at": 0.0,
        "last_status": "starting",
        "last_error": "",
        "pings_ok": 0,
        "pings_err": 0,
    }
    cb._atomic_write_json(st_path, state, file_mode=0o600, prefix=".ka_")
    _ka_log(log_path, f"START sess={sess or '?'} ep={endpoint} acct={account or 'default'} interval={interval:g}s")

    def _save() -> None:
        cb._atomic_write_json(st_path, state, file_mode=0o600, prefix=".ka_")

    def _owned() -> bool:
        try:
            cur = json.loads(st_path.read_text(encoding="utf-8"))
            return int(cur.get("pid") or 0) == os.getpid()
        except Exception:
            return False

    ping_num = 0
    consec_err = 0
    while not _KEEPALIVE_STOP:
        if ping_num > 0 and not _owned():
            _ka_log(log_path, f"STOP_REPLACED ep={endpoint}")
            return 0
        now = time.time()
        if not tok or (tok_exp > 0 and tok_exp - now < 300.0):
            try:
                tok, tok_exp = _fetch_account_access_token(account=account)
            except Exception as exc:
                consec_err += 1
                state.update(last_ping_at=now, last_status="auth_err", last_error=str(exc)[:180], pings_err=int(state["pings_err"]) + 1)
                _save()
                _ka_log(log_path, f"AUTH_ERR ep={endpoint} err={state['last_error']}")
                if max_pings > 0 and ping_num + 1 >= max_pings:
                    return 1
                ping_num += 1
                end_w = time.time() + min(interval, 30.0)
                while not _KEEPALIVE_STOP and time.time() < end_w:
                    time.sleep(0.5)
                continue

        ok, code, detail = _colab_ping_keepalive_http(endpoint, tok)
        if not ok and code == 401:
            try:
                tok, tok_exp = _fetch_account_access_token(account=account)
                ok, code, detail = _colab_ping_keepalive_http(endpoint, tok)
            except Exception as exc:
                detail = f"refresh failed: {exc}"[:180]

        ping_num += 1
        now = time.time()
        state["last_ping_at"] = now
        if ok:
            consec_err = 0
            state.update(last_ok_at=now, last_status=f"ok:{code}", last_error="", pings_ok=int(state["pings_ok"]) + 1)
            if ping_num == 1 or ping_num % 30 == 0:
                _ka_log(log_path, f"PING_OK n={ping_num} code={code} ep={endpoint}")
        else:
            consec_err += 1
            state.update(last_status=f"err:{code}", last_error=detail[:180], pings_err=int(state["pings_err"]) + 1)
            _ka_log(log_path, f"PING_ERR n={ping_num} code={code} ep={endpoint} detail={state['last_error']}")
            if code == 403:
                state["last_status"] = "fatal_403"
                _save()
                return 2
            if code in (404, 410):
                state["last_status"] = "stopped_gone"
                _save()
                with contextlib_suppress_subprocess():
                    st_path.unlink(missing_ok=True)
                return 0

        if (ping_num % 10 == 0 or consec_err >= 3) and tok:
            present = _check_endpoint_in_assignments(endpoint, tok)
            if present is False:
                _ka_log(log_path, f"STOP_GONE ep={endpoint} (absent from assignments)")
                state["last_status"] = "stopped_gone"
                _save()
                with contextlib_suppress_subprocess():
                    st_path.unlink(missing_ok=True)
                return 0

        _save()
        if max_pings > 0 and ping_num >= max_pings:
            return 0 if ok else 1
        end_wait = time.time() + interval
        while not _KEEPALIVE_STOP and time.time() < end_wait:
            time.sleep(min(0.5, max(0.05, end_wait - time.time())))

    state["last_status"] = "stopped"
    _save()
    _ka_log(log_path, f"STOP_SIGNAL ep={endpoint}")
    return 0


def cmd_keepalive(args: argparse.Namespace) -> int:
    action = str(getattr(args, "ka_cmd", "status") or "status")
    sess = str(getattr(args, "session", "") or "").strip()
    ep = str(getattr(args, "endpoint", "") or "").strip()
    acct = str(getattr(args, "account", "") or "").strip().lower()
    if sess and action != "status":
        sess = _check_session_owner(sess, allow_team=bool(getattr(args, "allow_team", False)), account=acct)

    if action == "once":
        s, ep, acct = _resolve_keepalive_target(sess, endpoint=ep, account=acct)
        if cb.is_gcp_endpoint(ep) or (s and cb.resolve_gcp_target(s) is not None):
            print(f"KEEPALIVE_SKIPPED {s or ep} (GCP target)")
            return 0
        if not ep:
            print(f"ERROR: cannot resolve endpoint for '{s}'; run `colab sessions` or pass --endpoint", file=sys.stderr)
            return 2
        tok, _ = _fetch_account_access_token(account=acct)
        ok, code, detail = _colab_ping_keepalive_http(ep, tok)
        if not ok:
            print(f"KEEPALIVE_ERR sess={s or '?'} ep={ep} code={code} detail={detail}", file=sys.stderr)
            return 2 if code == 403 else 1
        print(f"KEEPALIVE_OK sess={s or '?'} ep={ep} acct={acct or 'default'} code={code}")
        return 0

    if action == "start":
        wait_s = 0.0 if getattr(args, "no_wait", False) else float(getattr(args, "wait_sec", 10.0))
        rc, msg = _start_keepalive_daemon(sess, endpoint=ep, account=acct, interval_sec=float(args.interval), wait_sec=wait_s)
        print(msg, file=(sys.stderr if rc != 0 else sys.stdout))
        return rc

    if action == "run":
        s, ep, acct = _resolve_keepalive_target(sess, endpoint=ep, account=acct)
        if not ep:
            print("ERROR: keepalive run requires --endpoint or resolvable -s <session>", file=sys.stderr)
            return 2
        return _run_keepalive_loop(s, ep, account=acct, interval_sec=float(args.interval), max_pings=int(getattr(args, "max_pings", 0) or 0))

    if action == "stop":
        if getattr(args, "all", False):
            kdir = cb.keepalive_dir()
            cnt = 0
            if kdir.is_dir():
                for p in list(kdir.glob("*.json")):
                    try:
                        rec = json.loads(p.read_text(encoding="utf-8"))
                        if cb.stop_keepalive_daemon(session=str(rec.get("session") or ""), endpoint=str(rec.get("endpoint") or "")):
                            cnt += 1
                    except Exception:
                        pass
            print(f"KEEPALIVE_STOPPED count={cnt}")
            return 0
        stopped = cb.stop_keepalive_daemon(session=sess, endpoint=ep)
        print(f"KEEPALIVE_STOPPED target={sess or ep} stopped={stopped}")
        return 0

    # status
    kdir = cb.keepalive_dir()
    rows: list[dict[str, Any]] = []
    now = time.time()
    if kdir.is_dir():
        for p in sorted(kdir.glob("*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            if sess and rec.get("session") != sess:
                continue
            if ep and rec.get("endpoint") != ep:
                continue
            pid = int(rec.get("pid") or 0)
            alive = cb._pid_is_keepalive(pid)
            last_ok = float(rec.get("last_ok_at") or 0.0)
            rows.append({**rec, "alive": alive, "last_ok_age_s": round(now - last_ok, 1) if last_ok > 0 else None})
    if getattr(args, "json", False):
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print("KEEPALIVE (none)")
        return 0
    for r in rows:
        age_s = f"{r['last_ok_age_s']:.0f}s ago" if r.get("last_ok_age_s") is not None else "never"
        err_s = f" err={r['last_error']}" if r.get("last_error") else ""
        print(
            f"  {'ALIVE' if r['alive'] else 'DEAD ':5s} pid={r.get('pid', 0):<6} sess={r.get('session') or '?':24s} "
            f"acct={r.get('account') or 'default':8s} ep={r.get('endpoint') or '?'} | "
            f"status={r.get('last_status', '?')} ok={r.get('pings_ok', 0)} fail={r.get('pings_err', 0)} last_ok={age_s}{err_s}"
        )
    return 0


def _load_session_meta(sess: str, *, sessions_file: Path | None = None, account: str = "") -> dict[str, str]:
    """Return {url, token, token_expires_at, endpoint} from owning account sessions.json for `sess`."""
    acct = _resolve_sess_acct(sess, account=account)
    sf = sessions_file or cb.sessions_path(account=acct)
    if not sf.exists():
        return {}
    try:
        meta_all = json.loads(sf.read_text(encoding="utf-8"))
        meta = meta_all.get(sess) if isinstance(meta_all, dict) else None
    except Exception:
        return {}
    if not isinstance(meta, dict):
        return {}
    return {
        "url": str(meta.get("url") or "").strip().rstrip("/"),
        "token": str(meta.get("token") or "").strip(),
        "token_expires_at": str(meta.get("token_expires_at") or "").strip(),
        "endpoint": str(meta.get("endpoint") or "").strip(),
    }


def _rest_proxy_get_bytes(
    proxy_url: str,
    proxy_token: str,
    rel_path: str,
    *,
    timeout_sec: float = 10.0,
) -> tuple[int, bytes]:
    """GET raw bytes from a Colab runtime proxy using token auth."""
    headers = {
        "X-Colab-Runtime-Proxy-Token": proxy_token,
        "X-Colab-Client-Agent": "colab-cli",
    }
    req = urllib.request.Request(f"{proxy_url.rstrip('/')}/{rel_path.lstrip('/')}", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return int(getattr(resp, "status", 200)), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), b""


def _rest_proxy_get(
    proxy_url: str,
    proxy_token: str,
    rel_path: str,
    *,
    timeout_sec: float = 10.0,
) -> tuple[int, str]:
    """GET a relative path from a Colab runtime proxy using token auth."""
    code, raw_bytes = _rest_proxy_get_bytes(proxy_url, proxy_token, rel_path, timeout_sec=timeout_sec)
    if not raw_bytes:
        return code, ""
    raw = raw_bytes.decode("utf-8", errors="replace").lstrip()
    if raw.startswith(")]}'"):
        nl = raw.find("\n")
        raw = raw[nl + 1 :] if nl >= 0 else raw[4:]
    return code, raw


def _probe_free_disk_gb_rest(
    sess: str, *, sessions_file: Path | None = None, account: str = "", timeout_sec: float = 8.0
) -> tuple[float | None, str]:
    """Zero-SSH free disk check via Colab runtime proxy `/api/colab/resources`."""
    meta = _load_session_meta(sess, sessions_file=sessions_file, account=account)
    proxy_url, proxy_token = meta.get("url", ""), meta.get("token", "")
    if not proxy_url or not proxy_token:
        return None, ""
    try:
        status, raw = _rest_proxy_get(proxy_url, proxy_token, "api/colab/resources", timeout_sec=timeout_sec)
        if status != 200 or not raw:
            return None, ""
        data = json.loads(raw)
        disks = data.get("disks") if isinstance(data, dict) else None
        if not isinstance(disks, list):
            return None, ""
        chosen_tot = 0.0
        chosen_used = 0.0
        for d in disks:
            if not isinstance(d, dict):
                continue
            fs = d.get("filesystem") if isinstance(d.get("filesystem"), dict) else {}
            tot = float(fs.get("totalBytes") or d.get("totalBytes") or 0.0)
            used = float(fs.get("usedBytes") or d.get("usedBytes") or 0.0)
            if tot <= 0:
                continue
            if fs.get("label") == "kernel":
                chosen_tot, chosen_used = tot, used
                break
            if tot > chosen_tot:
                chosen_tot, chosen_used = tot, used
        if chosen_tot > 0:
            return max(0.0, (chosen_tot - chosen_used) / (1024**3)), "rest"
    except Exception:
        pass
    return None, ""


def _probe_free_disk_gb_ssh(sess: str, *, account: str = "", retry_delay: float = 5.0) -> tuple[float | None, str]:
    """Fallback free disk check on /content via a short `df -B1` SSH call."""
    try:
        r = _ssh_run_with_429_retry(
            sess,
            "df -B1 /content 2>/dev/null | tail -n 1",
            account=account,
            timeout=20.0,
            retry_delay=max(0.0, retry_delay),
        )
        if r.returncode != 0:
            return None, ""
        parts = str(r.stdout).strip().split()
        if len(parts) >= 4 and parts[3].isdigit():
            return int(parts[3]) / (1024**3), "ssh"
    except Exception:
        pass
    return None, ""


def _check_prestage_permission(sess: str, task_id: str, owner: str) -> None:
    """Enforce 1-to-1 prestage lock and same-owner-by-default security boundary."""
    ep = cb.lookup_local_endpoint(sess)
    vkey = cb.vm_pin_key(ep, sess)
    has_own_reservation = False
    with cb.locked_board(write=False) as st:
        pmap = st.get("prestage_for", {})
        if isinstance(pmap, dict):
            for vk, rec in pmap.items():
                if not isinstance(rec, dict):
                    continue
                matches_vm = (
                    (vkey and vk == vkey)
                    or rec.get("target_session") == sess
                    or rec.get("local_session") == sess
                    or (ep and rec.get("endpoint") == ep)
                )
                if not matches_vm:
                    continue
                holder = str(rec.get("task") or "")
                if holder == task_id:
                    has_own_reservation = True
                elif holder:
                    raise SystemExit(
                        f"ERROR: VM '{sess}' is already reserved for pre-staging by '{holder}'; "
                        f"aborting to prevent concurrent disk exhaustion"
                    )

    sess_owner = cb.parse_owner(sess) if "-" in sess else owner
    if sess_owner != owner and not has_own_reservation:
        raise SystemExit(
            f"ERROR: cross-owner prestage on '{sess}' (owner '{sess_owner}') requires an active "
            f"`colab-board reserve {task_id} --session {sess} --allow-prestage` reservation"
        )


def cmd_prestage(args: argparse.Namespace) -> int:
    """Safely pre-stage code, venv, and weights onto a reserved active VM (zero-GPU, low I/O, disk-guarded)."""
    sess = args.session.strip()
    if not sess or sess.startswith("-"):
        raise SystemExit(f"ERROR: invalid session name: {args.session!r}")
    task_id, me = cb.resolve_task_and_owner(args.task)
    acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""), task_id=task_id)
    _check_prestage_permission(sess, task_id, me)

    if not args.local_dir and not args.script and not args.dry_run:
        print("ERROR: pass --local-dir and/or --script (or --dry-run) to prestage", file=sys.stderr)
        return 2

    min_free_gb = max(0.0, float(args.min_free_gb))
    free_gb, free_src = _probe_free_disk_gb_rest(sess, account=acct)
    if free_gb is None and min_free_gb > 0:
        free_gb, free_src = _probe_free_disk_gb_ssh(sess, account=acct, retry_delay=args.retry_delay)
    if min_free_gb > 0:
        if free_gb is None:
            print(
                f"ERROR: unable to verify free disk on '{sess}'; refusing prestage to protect running job "
                f"(pass --min-free-gb 0 to override)",
                file=sys.stderr,
            )
            return 2
        if free_gb < min_free_gb:
            print(
                f"ERROR: target VM '{sess}' has only {free_gb:.1f} GiB free (< --min-free-gb {min_free_gb:g} GiB); "
                f"aborting prestage to protect running job",
                file=sys.stderr,
            )
            return 2

    remote_dir = (args.remote_dir or f"/content/{task_id}").rstrip("/")
    tmp_dir = f"{remote_dir}/tmp"
    hf_cache = (args.hf_cache or "/content/hf_cache").rstrip("/")
    jit_cache = "/content/jit_cache"
    free_s = f"{free_gb:.1f}GiB({free_src})" if free_gb is not None else "skipped"

    if args.dry_run:
        print(
            f"DRY_RUN_PRESTAGE task={task_id} on={sess} free_disk={free_s} "
            f"dest={remote_dir} hf_cache={hf_cache} max_workers={args.max_workers}"
        )
        return 0

    # Optional step A: stream clean source code into isolated /content/<waiter-task>
    if args.local_dir:
        src = Path(args.local_dir).expanduser().resolve()
        if not src.is_dir():
            print(f"ERROR: local directory not found: {src}", file=sys.stderr)
            return 2
        files, excluded_cnt = collect_source_files(src, extra_excludes=args.exclude, includes=args.include)
        if not files:
            print(f"ERROR: no files matched under {src} (excluded={excluded_cnt})", file=sys.stderr)
            return 2
        raw_bytes = sum(sz for _, _, sz in files)
        max_bytes = int(args.max_mb * 1024 * 1024)
        if not args.allow_large and raw_bytes > max_bytes:
            print(
                f"ERROR: prestage source payload {raw_bytes / (1024 * 1024):.2f} MiB exceeds --max-mb {args.max_mb:g} MiB",
                file=sys.stderr,
            )
            return 2
        archive = build_clean_tar_gz(files)
        push_cmd_str = (
            f"mkdir -p {shlex.quote(remote_dir)} {shlex.quote(tmp_dir)} "
            f"{shlex.quote(hf_cache)} {shlex.quote(jit_cache)} && "
            f"tar --warning=no-unknown-keyword -xzf - -C {shlex.quote(remote_dir)}"
        )
        r_push = _ssh_run_with_429_retry(
            sess,
            push_cmd_str,
            account=acct,
            input_bytes=archive,
            timeout=args.timeout,
            retry_delay=args.retry_delay,
        )
        if r_push.returncode != 0:
            err = r_push.stderr.decode("utf-8", errors="ignore").strip()
            print(f"ERROR: prestage code sync failed (rc={r_push.returncode}): {err}", file=sys.stderr)
            return r_push.returncode or 1
        print(
            f"PRESTAGE_SYNCED {len(files)} files ({raw_bytes / (1024 * 1024):.2f} MiB) -> {sess}:{remote_dir}",
            file=sys.stderr,
        )

    if not args.script:
        print(f"PRESTAGED task={task_id} on={sess} free_disk={free_s} dest={remote_dir} (code-only)")
        return 0

    local_script = Path(args.script).expanduser().resolve()
    if not local_script.is_file():
        print(f"ERROR: script not found: {local_script}", file=sys.stderr)
        return 2
    script_bytes = local_script.read_bytes()
    if not script_bytes.strip():
        print(f"ERROR: refusing to launch empty script: {local_script}", file=sys.stderr)
        return 2

    remote_script = f"{remote_dir}/{local_script.name}"
    log_path = args.log or f"{remote_dir}/prestage.log"
    pid_file = args.pid_file or f"{remote_dir}/prestage.pid"

    # Step 1: Upload prestage script with exact byte-count check
    up_cmd_str = (
        f"mkdir -p {shlex.quote(remote_dir)} {shlex.quote(tmp_dir)} "
        f"{shlex.quote(hf_cache)} {shlex.quote(jit_cache)} && "
        f"cat > {shlex.quote(remote_script)} && "
        f"chmod +x {shlex.quote(remote_script)} && "
        f"wc -c < {shlex.quote(remote_script)}"
    )
    r_up = _ssh_run_with_429_retry(
        sess, up_cmd_str, account=acct, input_bytes=script_bytes, timeout=60, retry_delay=args.retry_delay
    )
    if r_up.returncode != 0:
        err = r_up.stderr.decode("utf-8", errors="ignore").strip()
        print(f"ERROR: prestage script upload failed (rc={r_up.returncode}): {err}", file=sys.stderr)
        return r_up.returncode or 1
    out_lines = [ln.strip() for ln in r_up.stdout.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    remote_bytes = int(out_lines[-1]) if out_lines and out_lines[-1].isdigit() else -1
    if remote_bytes != len(script_bytes):
        print(
            f"ERROR: uploaded prestage script byte mismatch (expected {len(script_bytes)}, remote {remote_bytes})",
            file=sys.stderr,
        )
        return 1

    # Step 2: Launch detached with strict zero-GPU & lowest CPU/IO priority isolation
    runner = args.runner or ("python3 -u" if local_script.suffix == ".py" else "bash")
    script_args = list(args.script_args or [])
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]
    quoted_args = " ".join(shlex.quote(a) for a in script_args)
    workers = max(1, int(args.max_workers))
    env_prefix = (
        f"env CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 "
        f"HF_HOME={shlex.quote(hf_cache)} "
        f'HF_TOKEN_PATH="${{HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}}" '
        f"TMPDIR={shlex.quote(tmp_dir)} "
        f"HF_HUB_MAX_WORKERS={workers} "
        f"UV_CONCURRENT_DOWNLOADS={workers} "
        f"OMP_NUM_THREADS={workers}"
    )
    run_line = f"{env_prefix} nice -n 19 {runner} {shlex.quote(remote_script)}"
    if quoted_args:
        run_line += f" {quoted_args}"

    launch_cmd_str = (
        f"cd {shlex.quote(remote_dir)} && "
        f"IONICE=$(command -v ionice >/dev/null 2>&1 && echo 'ionice -c 3' || true) && "
        f"setsid $IONICE {run_line} > {shlex.quote(log_path)} 2>&1 </dev/null & "
        f"pid=$!; echo \"$pid\" > {shlex.quote(pid_file)}; "
        f"sleep {args.verify_sec:g}; "
        f"if kill -0 \"$pid\" 2>/dev/null; then echo \"COLAB_SYNC_STATE ALIVE $pid\"; "
        f"else echo \"COLAB_SYNC_STATE EXITED $pid\"; fi; "
        f"head -n 15 {shlex.quote(log_path)} 2>/dev/null || true"
    )
    launch_cmd_str, hf_stdin = _hf_auth_stdin_wrap(
        launch_cmd_str, allow_hf_auth=not bool(getattr(args, "no_hf_auth", False))
    )
    r_ln = _ssh_run_with_429_retry(
        sess,
        launch_cmd_str,
        account=acct,
        input_bytes=hf_stdin,
        timeout=max(30, int(args.verify_sec) + 30),
        retry_delay=args.retry_delay,
    )
    if r_ln.returncode != 0:
        print(f"ERROR: prestage detached launch failed (rc={r_ln.returncode}): {_decode_output(r_ln.stderr).strip()}", file=sys.stderr)
        return r_ln.returncode or 1

    state = "UNKNOWN"
    pid = "?"
    preview: list[str] = []
    for ln in _decode_output(r_ln.stdout).splitlines():
        if ln.startswith("COLAB_SYNC_STATE "):
            parts = ln.split()
            if len(parts) >= 3:
                state, pid = parts[1], parts[2]
        else:
            preview.append(ln)

    print(
        f"PRESTAGED task={task_id} on={sess} free_disk={free_s} pid={pid} state={state} "
        f"bytes={remote_bytes} log={log_path}"
    )
    if preview:
        print("\n".join(preview[:15]))
    return 0


def cmd_push(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
    src = Path(args.local_dir).expanduser().resolve()
    if not src.is_dir():
        print(f"ERROR: local directory not found: {src}", file=sys.stderr)
        return 2

    files, excluded_cnt = collect_source_files(
        src,
        extra_excludes=args.exclude,
        includes=args.include,
    )
    if not files:
        print(f"ERROR: no files matched under {src} (excluded={excluded_cnt})", file=sys.stderr)
        return 2

    raw_bytes = sum(sz for _, _, sz in files)
    max_bytes = int(args.max_mb * 1024 * 1024)
    if not args.allow_large and raw_bytes > max_bytes:
        top5 = sorted(files, key=lambda x: x[2], reverse=True)[:5]
        print(
            f"ERROR: payload {raw_bytes / (1024 * 1024):.2f} MiB exceeds --max-mb {args.max_mb:g} MiB limit.\n"
            "Stage datasets/weights in cloud object storage (HF Buckets / GCS / R2) instead of SSH tar,\n"
            "exclude large files via --exclude, or override with --allow-large.\n"
            "Largest files:",
            file=sys.stderr,
        )
        for _, rel_f, sz in top5:
            print(f"  {sz / (1024 * 1024):7.2f} MiB  {rel_f}", file=sys.stderr)
        return 2

    archive = build_clean_tar_gz(files)
    dest = args.dest or f"/content/{sess}"
    if args.dry_run:
        print(
            f"DRY_RUN {len(files)} files (raw={raw_bytes / (1024 * 1024):.2f} MiB, "
            f"gz={len(archive) / (1024 * 1024):.2f} MiB, excluded={excluded_cnt}) -> {sess}:{dest}"
        )
        return 0

    remote_cmd = f"mkdir -p {shlex.quote(dest)} && tar --warning=no-unknown-keyword -xzf - -C {shlex.quote(dest)}"
    cmd, env = cb.colab_exec_spec("ssh", "-s", sess, "--", remote_cmd, account=acct)
    r = subprocess.run(cmd, env=env, input=archive, capture_output=True, timeout=args.timeout)
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", errors="ignore").strip()
        out = r.stdout.decode("utf-8", errors="ignore").strip()
        print(f"ERROR: colab-sync push failed (rc={r.returncode}): {err or out}", file=sys.stderr)
        return r.returncode or 1

    print(
        f"SYNCED {len(files)} files (raw={raw_bytes / (1024 * 1024):.2f} MiB, "
        f"gz={len(archive) / (1024 * 1024):.2f} MiB) -> {sess}:{dest}"
    )
    return 0


DEFAULT_WATCH_SYNC_EXCLUDES = (
    "*.tmp",
    "*.part",
    "*.partial",
    "*.lock",
    "*.sqlite-wal",
    "*.sqlite-shm",
    "*.sqlite-journal",
    "*.db-wal",
    "*.db-shm",
    "*.pyc",
    "**/__pycache__/*",
    "tmp/*",
    "**/tmp/*",
    "*.pid",
    ".colab_*",
)


def _parse_hf_repo_uri(uri: str) -> tuple[str, str, str] | None:
    """Parse `hf://datasets/<ns>/<repo>(/<path>)` or `hf://models/<ns>/<repo>(/<path>)`."""
    clean = uri.strip().rstrip("/")
    for prefix, repo_type in (("hf://datasets/", "dataset"), ("hf://models/", "model")):
        if clean.startswith(prefix):
            parts = [p for p in clean[len(prefix) :].split("/") if p]
            if len(parts) < 2:
                return None
            repo_id = f"{parts[0]}/{parts[1]}"
            subpath = "/".join(parts[2:]) or "."
            return repo_type, repo_id, subpath
    return None


def _build_watch_sync_script(
    *,
    src: str,
    dst: str,
    every_sec: int,
    status_file: str,
    lock_file: str,
    watch_pid_file: str = "",
    excludes: list[str] | None = None,
    once: bool = False,
) -> str:
    """Generate a self-contained, flock-guarded, zero-GPU incremental sync daemon script."""
    all_excludes = list(DEFAULT_WATCH_SYNC_EXCLUDES) + [e.strip() for e in (excludes or []) if e.strip()]
    q_src = shlex.quote(src)
    q_dst = shlex.quote(dst)
    q_status = shlex.quote(status_file)
    q_lock = shlex.quote(lock_file)
    q_wpid = shlex.quote(watch_pid_file)

    if dst.startswith("hf://buckets/"):
        ex_flags = " ".join(f"--exclude {shlex.quote(p)}" for p in all_excludes)
        sync_body = (
            "  if ! command -v hf >/dev/null 2>&1; then\n"
            "    uv pip install --system -q huggingface_hub >/dev/null 2>&1 || true\n"
            "  fi\n"
            "  if hf buckets sync --help >/dev/null 2>&1; then\n"
            f"    hf buckets sync \"$SRC\" \"$DST\" --no-delete {ex_flags}\n"
            "  else\n"
            f"    hf sync \"$SRC\" \"$DST\" {ex_flags}\n"
            "  fi"
        )
    elif (hf_repo := _parse_hf_repo_uri(dst)) is not None:
        repo_type, repo_id, subpath = hf_repo
        q_repo = shlex.quote(repo_id)
        q_sub = shlex.quote(subpath)
        ex_flags = " ".join(f"--exclude {shlex.quote(p)}" for p in all_excludes)
        sync_body = (
            "  if ! command -v hf >/dev/null 2>&1; then\n"
            "    uv pip install --system -q huggingface_hub >/dev/null 2>&1 || true\n"
            "  fi\n"
            "  if [ -d \"$SRC\" ]; then\n"
            f"    hf upload {q_repo} \"$SRC\" {q_sub} --repo-type {repo_type} --private {ex_flags}\n"
            "  else\n"
            f"    _repo_path={q_sub}\n"
            "    [ \"$_repo_path\" = \".\" ] && _repo_path=\"$(basename \"$SRC\")\"\n"
            f"    hf upload {q_repo} \"$SRC\" \"$_repo_path\" --repo-type {repo_type} --private\n"
            "  fi"
        )
    elif dst.startswith("gs://"):
        # gcloud storage rsync uses a single Python regex for --exclude
        ex_regex = "|".join(re.escape(p).replace(r"\*\*", ".*").replace(r"\*", "[^/]*") for p in all_excludes)
        sync_body = f"  gcloud storage rsync -r --exclude={shlex.quote(f'({ex_regex})$')} \"$SRC\" \"$DST\""
    elif dst.startswith("s3://"):
        rc_ex = " ".join(f"--exclude {shlex.quote(p)}" for p in all_excludes)
        aws_ex = " ".join(f"--exclude {shlex.quote(p)}" for p in all_excludes)
        sync_body = (
            f"  if command -v rclone >/dev/null 2>&1; then\n"
            f"    rclone copy \"$SRC\" \"$DST\" {rc_ex}\n"
            f"  else\n"
            f"    aws s3 sync \"$SRC\" \"$DST\" {aws_ex}\n"
            f"  fi"
        )
    else:
        rc_ex = " ".join(f"--exclude {shlex.quote(p)}" for p in all_excludes)
        sync_body = f"  rclone copy \"$SRC\" \"$DST\" {rc_ex}"

    return f"""#!/usr/bin/env bash
set -u
export CUDA_VISIBLE_DEVICES=""
export PYTHONUNBUFFERED=1

SRC={q_src}
DST={q_dst}
INTERVAL_SEC={max(1, int(every_sec))}
STATUS_FILE={q_status}
LOCK_FILE={q_lock}
WATCH_PID_FILE={q_wpid}
ONCE={1 if once else 0}

mkdir -p "$(dirname "$STATUS_FILE")" "$(dirname "$LOCK_FILE")"
exec 9>"$LOCK_FILE"
acquire_lock() {{
  if command -v flock >/dev/null 2>&1; then
    flock -n 9
  else
    python3 -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)' 2>/dev/null
  fi
}}
if ! acquire_lock; then
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] WATCH_SYNC_ALREADY_RUNNING lock=$LOCK_FILE"
  exit 0
fi

LAST_OK_UTC=""
LAST_OK_EPOCH=0
CYCLE=0

write_status() {{
  local ok="$1" rc="$2" elapsed="$3" is_final="$4" rlog="${{5:-}}"
  local now_utc now_ep
  now_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
  now_ep=$(date -u '+%s')
  if [ "$ok" = "true" ]; then
    LAST_OK_UTC="$now_utc"
    LAST_OK_EPOCH="$now_ep"
  fi
  local tmp="${{STATUS_FILE}}.tmp.$$"
  python3 - "$tmp" "$STATUS_FILE" "$ok" "$rc" "$CYCLE" "$elapsed" "$now_utc" "$LAST_OK_UTC" "$LAST_OK_EPOCH" "$SRC" "$DST" "$WATCH_PID_FILE" "$is_final" "$rlog" <<'PYEOF'
import json, os, re, sys
tmp, dst_f, ok, rc, cyc, el, now_u, ok_u, ok_ep, src, dst, wpid, fin, rlog = sys.argv[1:15]
ok_ep_i = int(ok_ep)
if ok != "true" and ok_ep_i == 0 and os.path.isfile(dst_f):
    try:
        with open(dst_f, "r", encoding="utf-8") as prev_fh:
            prev = json.load(prev_fh)
        if isinstance(prev, dict) and int(prev.get("last_ok_epoch") or 0) > 0:
            ok_u = str(prev.get("last_ok_utc") or "")
            ok_ep_i = int(prev.get("last_ok_epoch") or 0)
    except Exception:
        pass
detail = ""
if rlog and os.path.isfile(rlog):
    try:
        with open(rlog, "rb") as lfh:
            raw_txt = lfh.read()[-16384:].decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in raw_txt.replace("\\r", "\\n").splitlines() if ln.strip()]
        if ok == "true":
            useful = [ln for ln in lines if not re.match(r"^\\[?\\s*\\d+%\\s*\\|?", ln)]
            size_ln = next((ln for ln in reversed(useful) if re.search(r"(\\d+\\s*(files|file|B|KB|MB|GB|KiB|MiB|GiB)|uploaded|copied)", ln, re.I)), "")
            comp_ln = next((ln for ln in reversed(useful) if "sync completed" in ln.lower()), "")
            detail = size_ln or comp_ln or (useful[-1] if useful else (lines[-1] if lines else ""))
        else:
            err_ln = next((ln for ln in reversed(lines) if re.search(r"(error|fail|401|403|denied|traceback|exception|not found)", ln, re.I)), "")
            detail = err_ln or (lines[-1] if lines else "")
    except Exception:
        pass
detail = re.sub(r"\\s+", " ", detail).strip()[:140]
rec = {{
    "ok": ok == "true",
    "rc": int(rc),
    "cycle": int(cyc),
    "elapsed_sec": int(el),
    "last_attempt_utc": now_u,
    "last_ok_utc": ok_u,
    "last_ok_epoch": ok_ep_i,
    "src": src,
    "dst": dst,
    "detail": detail,
    "watch_pid_file": wpid,
    "final": fin == "true",
}}
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(rec, fh, indent=2)
    fh.write("\\n")
    fh.flush()
    os.fsync(fh.fileno())
os.replace(tmp, dst_f)
PYEOF
}}

run_one_sync() {{
  local is_final="$1"
  CYCLE=$((CYCLE + 1))
  local t0 t1 rc
  local run_log="${{STATUS_FILE}}.run.$$"
  t0=$(date -u '+%s')
  if [ ! -e "$SRC" ]; then
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] WAIT_SRC cycle=$CYCLE missing=$SRC"
    write_status "false" "0" "0" "$is_final" ""
    return 0
  fi
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] SYNC_START cycle=$CYCLE final=$is_final src=$SRC dst=$DST"
  (
{sync_body}
  ) 2>&1 | tee "$run_log"
  rc=${{PIPESTATUS[0]}}
  t1=$(date -u '+%s')
  local elapsed=$((t1 - t0))
  if [ "$rc" -eq 0 ]; then
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] SYNC_OK cycle=$CYCLE final=$is_final elapsed=${{elapsed}}s"
    write_status "true" "0" "$elapsed" "$is_final" "$run_log"
  else
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] SYNC_ERR cycle=$CYCLE final=$is_final rc=$rc elapsed=${{elapsed}}s"
    write_status "false" "$rc" "$elapsed" "$is_final" "$run_log"
  fi
  rm -f "$run_log"
  return "$rc"
}}

STOP_REQ=0
trap 'STOP_REQ=1' TERM INT

watched_pid_alive() {{
  if [ -z "$WATCH_PID_FILE" ]; then
    return 0
  fi
  if [ ! -s "$WATCH_PID_FILE" ]; then
    return 1
  fi
  local wpid
  wpid=$(tr -dc '0-9' < "$WATCH_PID_FILE")
  [ -n "$wpid" ] && kill -0 "$wpid" 2>/dev/null
}}

if [ "$ONCE" -eq 1 ]; then
  run_one_sync "true"
  exit $?
fi

while [ "$STOP_REQ" -eq 0 ]; do
  run_one_sync "false" || true
  if [ -n "$WATCH_PID_FILE" ] && ! watched_pid_alive; then
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] WATCHED_PID_EXITED running final sync"
    run_one_sync "true" || true
    exit 0
  fi
  slept=0
  while [ "$slept" -lt "$INTERVAL_SEC" ] && [ "$STOP_REQ" -eq 0 ]; do
    chunk=15
    rem=$((INTERVAL_SEC - slept))
    [ "$rem" -lt "$chunk" ] && chunk="$rem"
    sleep "$chunk"
    slept=$((slept + chunk))
    if [ -n "$WATCH_PID_FILE" ] && ! watched_pid_alive; then
      echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] WATCHED_PID_EXITED running final sync"
      run_one_sync "true" || true
      exit 0
    fi
  done
done

echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] SIGNAL_STOP running final sync"
run_one_sync "true" || true
exit 0
"""


def _start_watch_sync(
    *,
    sess: str,
    src: str,
    dst: str,
    every_min: float,
    remote_dir: str,
    name: str = "watch_sync",
    watch_pid_file: str = "",
    excludes: list[str] | None = None,
    log_path: str = "",
    pid_file: str = "",
    status_file: str = "",
    once: bool = False,
    verify_sec: float = 1.5,
    retry_delay: float = 5.0,
    account: str = "",
    allow_hf_auth: bool = True,
) -> tuple[int, str]:
    """Upload and detach a periodic off-machine incremental sync daemon on `sess`."""
    acct = _resolve_sess_acct(sess, account=account)
    clean_dst = _validate_remote_uri(dst)
    clean_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()) or "watch_sync"
    rdir = remote_dir.rstrip("/")
    remote_script = f"{rdir}/.colab_{clean_name}.sh"
    lock_file = f"{rdir}/.colab_{clean_name}.lock"
    lpath = log_path or f"{rdir}/{clean_name}.log"
    pfile = pid_file or f"{rdir}/{clean_name}.pid"
    sfile = status_file or f"{rdir}/last_sync.json"
    every_sec = max(5, int(round(max(0.1, float(every_min)) * 60.0)))

    script_text = _build_watch_sync_script(
        src=src,
        dst=clean_dst,
        every_sec=every_sec,
        status_file=sfile,
        lock_file=lock_file,
        watch_pid_file=watch_pid_file,
        excludes=excludes,
        once=once,
    )
    script_bytes = script_text.encode("utf-8")

    # Step 1: Upload daemon script + verify exact byte count (with SSH 429 retry)
    up_cmd_str = (
        f"mkdir -p {shlex.quote(rdir)} && "
        f"cat > {shlex.quote(remote_script)} && "
        f"chmod +x {shlex.quote(remote_script)} && "
        f"wc -c < {shlex.quote(remote_script)}"
    )
    r_up = _ssh_run_with_429_retry(
        sess, up_cmd_str, account=acct, input_bytes=script_bytes, timeout=60, retry_delay=retry_delay
    )
    if r_up.returncode != 0:
        err = r_up.stderr.decode("utf-8", errors="ignore").strip()
        return r_up.returncode or 1, f"ERROR: watch-sync step-1 upload failed (rc={r_up.returncode}): {err}"
    out_lines = [ln.strip() for ln in r_up.stdout.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    remote_bytes = int(out_lines[-1]) if out_lines and out_lines[-1].isdigit() else -1
    if remote_bytes != len(script_bytes):
        return 1, f"ERROR: watch-sync script byte mismatch (expected {len(script_bytes)}, remote {remote_bytes})"

    # Step 2: Launch detached under zero-GPU + lowest CPU/IO priority
    launch_cmd_str = (
        f"cd {shlex.quote(rdir)} && "
        f"IONICE=$(command -v ionice >/dev/null 2>&1 && echo 'ionice -c 3' || true) && "
        f'setsid $IONICE env CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 '
        f'HF_TOKEN_PATH="${{HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}}" '
        f"nice -n 19 bash {shlex.quote(remote_script)} "
        f"> {shlex.quote(lpath)} 2>&1 </dev/null & "
        f"pid=$!; echo \"$pid\" > {shlex.quote(pfile)}; "
        f"sleep {verify_sec:g}; "
        f"if kill -0 \"$pid\" 2>/dev/null; then echo \"COLAB_SYNC_STATE ALIVE $pid\"; "
        f"else echo \"COLAB_SYNC_STATE EXITED $pid\"; fi; "
        f"head -n 10 {shlex.quote(lpath)} 2>/dev/null || true"
    )
    launch_cmd_str, hf_stdin = _hf_auth_stdin_wrap(launch_cmd_str, allow_hf_auth=allow_hf_auth)
    r_ln = _ssh_run_with_429_retry(
        sess,
        launch_cmd_str,
        account=acct,
        input_bytes=hf_stdin,
        timeout=max(30, int(verify_sec) + 30),
        retry_delay=retry_delay,
    )
    if r_ln.returncode != 0:
        return r_ln.returncode or 1, f"ERROR: watch-sync step-2 launch failed (rc={r_ln.returncode}): {_decode_output(r_ln.stderr).strip()}"

    state, pid = "UNKNOWN", "?"
    preview: list[str] = []
    for ln in _decode_output(r_ln.stdout).splitlines():
        if ln.startswith("COLAB_SYNC_STATE "):
            parts = ln.split()
            if len(parts) >= 3:
                state, pid = parts[1], parts[2]
        else:
            preview.append(ln)
    summary = (
        f"WATCH_SYNC pid={pid} state={state} every={every_min:g}m src={src} dst={clean_dst} "
        f"status={sfile} log={lpath}"
    )
    if preview:
        summary += "\n" + "\n".join(preview[:10])
    try:
        saw_ok = any("SYNC_OK " in ln for ln in preview)
        now_t = cb.now_ts()
        task_id = _resolve_task_for_session(sess)
        sync_patch = {
            "status": "ok" if saw_ok else "armed",
            "src": src,
            "dst": clean_dst,
            "status_path": sfile,
            "every_min": float(every_min),
            "armed_at": now_t,
            "final": bool(once),
        }
        if saw_ok:
            sync_patch["last_ok_at"] = now_t
            sync_patch["last_ok_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_t))
        cb.upsert_sync_entry(
            session=sess,
            task_id=task_id,
            endpoint=cb.lookup_local_endpoint(sess, account=acct),
            account=acct,
            alive=True,
            sync_patch=sync_patch,
        )
    except Exception:
        pass
    return 0, summary


def cmd_watch_sync(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
    remote_dir = args.remote_dir or f"/content/{sess}"
    rc, msg = _start_watch_sync(
        sess=sess,
        src=args.src,
        dst=args.dst,
        every_min=args.every_min,
        remote_dir=remote_dir,
        name=args.name,
        watch_pid_file=args.watch_pid_file or "",
        excludes=args.exclude,
        log_path=args.log or "",
        pid_file=args.pid_file or "",
        status_file=args.status_file or "",
        once=args.once,
        verify_sec=args.verify_sec,
        retry_delay=args.retry_delay,
        account=acct,
        allow_hf_auth=not bool(getattr(args, "no_hf_auth", False)),
    )
    if rc != 0:
        print(msg, file=sys.stderr)
        return rc
    print(msg)
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
    sync_dst = (getattr(args, "sync_dst", None) or "").strip()
    sync_every = getattr(args, "sync_every", None)
    if sync_every is not None and not sync_dst:
        print("ERROR: --sync-every requires --sync-dst <hf://buckets/...|gs://...|s3://...|rclone:path>", file=sys.stderr)
        return 2
    if sync_dst:
        _validate_remote_uri(sync_dst)
        if sync_every is None:
            sync_every = 15.0
    local_script = Path(args.script).expanduser().resolve()
    if not local_script.is_file():
        print(f"ERROR: script not found: {local_script}", file=sys.stderr)
        return 2
    audit_file = (getattr(args, "audit_file", None) or "").strip()
    if audit_file:
        ap_path = Path(audit_file).expanduser().resolve()
        if not ap_path.is_file():
            print(f"ERROR: --audit-file not found: {ap_path}", file=sys.stderr)
            return 2
        try:
            audit_obj = json.loads(ap_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"ERROR: invalid --audit-file JSON ({ap_path}): {exc}", file=sys.stderr)
            return 2
        verdict = str(
            (audit_obj.get("evaluation") or {}).get("verdict")
            if isinstance(audit_obj.get("evaluation"), dict)
            else audit_obj.get("verdict") or ""
        ).lower()
        summary = str(
            (audit_obj.get("evaluation") or {}).get("summary")
            if isinstance(audit_obj.get("evaluation"), dict)
            else audit_obj.get("summary") or ""
        )
        if verdict == "fail":
            print(f"ERROR: refusing to launch — data audit FAILED ({ap_path}): {summary}", file=sys.stderr)
            return 2
        if verdict not in ("pass", "warn"):
            print(f"ERROR: --audit-file missing valid verdict ('pass'|'warn'|'fail'): {ap_path}", file=sys.stderr)
            return 2
    script_bytes = local_script.read_bytes()
    if not script_bytes.strip():
        print(f"ERROR: refusing to launch empty script: {local_script}", file=sys.stderr)
        return 2

    remote_dir = args.remote_dir or f"/content/{sess}"
    remote_script = args.remote_script or f"{remote_dir.rstrip('/')}/{local_script.name}"
    stem = local_script.stem
    log_path = args.log or f"{remote_dir.rstrip('/')}/{stem}.log"
    pid_file = args.pid_file or f"{remote_dir.rstrip('/')}/{stem}.pid"

    # Step 1: Foreground upload + exact byte-count check (never mix `cat >` with `&`)
    upload_cmd_str = (
        f"mkdir -p {shlex.quote(remote_dir)} && "
        f"cat > {shlex.quote(remote_script)} && "
        f"chmod +x {shlex.quote(remote_script)} && "
        f"wc -c < {shlex.quote(remote_script)}"
    )
    up_cmd, env = cb.colab_exec_spec("ssh", "-s", sess, "--", upload_cmd_str, account=acct)
    r_up = subprocess.run(up_cmd, env=env, input=script_bytes, capture_output=True, timeout=60)
    if r_up.returncode != 0:
        err = r_up.stderr.decode("utf-8", errors="ignore").strip()
        print(f"ERROR: step-1 upload failed (rc={r_up.returncode}): {err}", file=sys.stderr)
        return r_up.returncode or 1

    out_lines = [ln.strip() for ln in r_up.stdout.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    remote_bytes = int(out_lines[-1]) if out_lines and out_lines[-1].isdigit() else -1
    if remote_bytes != len(script_bytes):
        print(
            f"ERROR: uploaded script byte mismatch (expected {len(script_bytes)}, remote {remote_bytes}); aborting launch",
            file=sys.stderr,
        )
        return 1

    # Step 2: Clean detached `setsid` start + liveness and log-head check
    runner = args.runner
    if not runner:
        runner = "python3 -u" if local_script.suffix == ".py" else "bash"
    script_args = list(args.script_args or [])
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]
    quoted_args = " ".join(shlex.quote(a) for a in script_args)
    run_line = f'env PYTHONUNBUFFERED=1 HF_TOKEN_PATH="${{HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}}" {runner} {shlex.quote(remote_script)}'
    if quoted_args:
        run_line += f" {quoted_args}"

    launch_cmd_str = (
        f"cd {shlex.quote(remote_dir)} && "
        f"setsid {run_line} > {shlex.quote(log_path)} 2>&1 </dev/null & "
        f"pid=$!; echo \"$pid\" > {shlex.quote(pid_file)}; "
        f"sleep {args.verify_sec:g}; "
        f"if kill -0 \"$pid\" 2>/dev/null; then echo \"COLAB_SYNC_STATE ALIVE $pid\"; "
        f"else echo \"COLAB_SYNC_STATE EXITED $pid\"; fi; "
        f"head -n 15 {shlex.quote(log_path)} 2>/dev/null || true"
    )
    launch_cmd_str, hf_stdin = _hf_auth_stdin_wrap(
        launch_cmd_str, allow_hf_auth=not bool(getattr(args, "no_hf_auth", False))
    )
    r_ln = _ssh_run_with_429_retry(
        sess,
        launch_cmd_str,
        account=acct,
        input_bytes=hf_stdin,
        timeout=max(30, int(args.verify_sec) + 30),
        retry_delay=args.retry_delay,
    )
    if r_ln.returncode != 0:
        print(f"ERROR: step-2 detached launch failed (rc={r_ln.returncode}): {_decode_output(r_ln.stderr).strip()}", file=sys.stderr)
        return r_ln.returncode or 1

    state = "UNKNOWN"
    pid = "?"
    preview: list[str] = []
    for ln in _decode_output(r_ln.stdout).splitlines():
        if ln.startswith("COLAB_SYNC_STATE "):
            parts = ln.split()
            if len(parts) >= 3:
                state, pid = parts[1], parts[2]
        else:
            preview.append(ln)

    print(f"LAUNCHED pid={pid} state={state} bytes={remote_bytes} remote={remote_script} log={log_path}")
    if preview:
        print("\n".join(preview[:15]))

    if sync_dst and float(sync_every or 0.0) > 0:
        sync_src = (getattr(args, "sync_src", None) or "").strip() or remote_dir
        ws_rc, ws_msg = _start_watch_sync(
            sess=sess,
            src=sync_src,
            dst=sync_dst,
            every_min=float(sync_every),
            remote_dir=remote_dir,
            name=f"{stem}_sync",
            watch_pid_file=pid_file,
            excludes=getattr(args, "sync_exclude", None) or [],
            verify_sec=min(float(args.verify_sec), 1.5),
            retry_delay=float(args.retry_delay),
            account=acct,
            allow_hf_auth=not bool(getattr(args, "no_hf_auth", False)),
        )
        if ws_rc != 0:
            print(f"WARNING: main job launched, but companion watch-sync failed: {ws_msg}", file=sys.stderr)
            return ws_rc
        print(ws_msg)
    elif not sync_dst:
        print(
            f">>> NOTE: `{local_script.name}` launched without --sync-dst (no automatic off-machine backup). "
            f"For >30m runs pass `--sync-every 15 --sync-dst hf://buckets/<ns>/<bucket>/{sess}/runs`; "
            f"for <=30m runs flush outputs via `colab-sync watch-sync -s {sess} --src {remote_dir} --dst hf://buckets/<ns>/<bucket>/{sess} --once` before stopping.",
            file=sys.stderr,
        )
    if (
        not bool(getattr(args, "no_keepalive", False))
        and os.environ.get("COLAB_TEAM_NO_KEEPALIVE") != "1"
        and os.environ.get("COLAB_BOARD_SKIP_LIVE_CHECK") != "1"
        and cb.resolve_gcp_target(sess) is None
    ):
        local_ep = cb.lookup_local_endpoint(sess, account=acct)
        if local_ep:
            ka_rc, ka_msg = _start_keepalive_daemon(sess, endpoint=local_ep, account=acct, wait_sec=0.0)
            if ka_rc == 0:
                print(ka_msg)
            else:
                print(f"WARNING: keepalive auto-start failed: {ka_msg}", file=sys.stderr)
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
    if bool(args.file) == bool(args.code):
        print("ERROR: pass exactly one of -f/--file or -c/--code", file=sys.stderr)
        return 2

    tmp_file: Path | None = None
    try:
        if args.code:
            tf = tempfile.NamedTemporaryFile("w", suffix=".py", prefix="colab-sync-exec-", delete=False, encoding="utf-8")
            tf.write(args.code)
            tf.flush()
            tf.close()
            tmp_file = Path(tf.name)
            target = str(tmp_file)
        else:
            p = Path(args.file).expanduser().resolve()
            if not p.is_file():
                print(f"ERROR: file not found: {p}", file=sys.stderr)
                return 2
            target = str(p)

        gcp_tgt = cb.resolve_gcp_target(sess)
        hard_limit = max(1.0, float(args.timeout) + float(args.grace))
        if gcp_tgt is not None:
            cmd = cb.build_gcp_ssh_cmd(gcp_tgt, "python3 -")
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, start_new_session=True)
            stdin_data = Path(target).read_bytes()
        else:
            cmd, env = cb.colab_exec_spec("exec", "-s", sess, "--timeout", str(args.timeout), "-f", target, account=acct)
            proc = subprocess.Popen(cmd, env=env, start_new_session=True)
            stdin_data = None
        try:
            if stdin_data is not None and proc.stdin is not None:
                try:
                    proc.stdin.write(stdin_data)
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
            return proc.wait(timeout=hard_limit)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            print(
                f"ERROR: colab exec exceeded hard timeout ({hard_limit:g}s) on '{sess}'; killed hung process group",
                file=sys.stderr,
            )
            return 124
    finally:
        if tmp_file is not None:
            try:
                tmp_file.unlink(missing_ok=True)
            except OSError:
                pass


DEFAULT_JIT_CACHE_DIRS = (
    "/root/.triton/cache",
    "/root/.cache/flashinfer",
    "/root/.cache/tvm_ffi",
    "/root/.cache/torch_extensions",
    "/root/.cache/sglang",
    "/root/.cache/vllm",
    "/tmp/torchinductor_root",
)

JIT_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _sanitize_key_part(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "", raw.strip()).strip("._-") or "unknown"


def _probe_remote_jit_key(
    sess: str, *, remote_python: str = "python3", pkg: str = "torch", tag: str = "", account: str = ""
) -> str:
    """Query GPU SM arch, CUDA, Python, and target package version inside the VM."""
    py_probe = (
        "import importlib.metadata as m, re, subprocess, sys; "
        "cc = 'cpu'; "
        "try:\n"
        "  out = subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'], text=True).strip().splitlines()[0].strip()\n"
        "  cc = 'sm' + out.replace('.', '') if out else 'cpu'\n"
        "except Exception: pass\n"
        "cu = 'nocuda'\n"
        "try:\n"
        "  import torch\n"
        "  if getattr(torch.version, 'cuda', None): cu = 'cu' + str(torch.version.cuda).replace('.', '')\n"
        "except Exception: pass\n"
        "if cu == 'nocuda':\n"
        "  try:\n"
        "    nv = subprocess.check_output(['nvcc','--version'], text=True)\n"
        "    mm = re.search(r'release\\s+(\\d+)\\.(\\d+)', nv)\n"
        "    if mm: cu = f'cu{mm.group(1)}{mm.group(2)}'\n"
        "  except Exception: pass\n"
        f"pkg = {pkg!r}\n"
        "ver = 'none'\n"
        "try: ver = m.version(pkg)\n"
        "except Exception: pass\n"
        "pyv = f'py{sys.version_info.major}{sys.version_info.minor}'\n"
        "print('COLAB_JIT_KEY', f'{cc}-{cu}-{pyv}-{pkg}{ver}')\n"
    )
    remote_cmd = f"{shlex.quote(remote_python)} -c {shlex.quote(py_probe)}"
    acct = _resolve_sess_acct(sess, account=account)
    cmd, env = cb.colab_exec_spec("ssh", "-s", sess, "--", remote_cmd, account=acct)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise SystemExit(f"ERROR: failed to probe remote JIT key (rc={r.returncode}): {r.stderr.strip()}")
    key = ""
    for ln in r.stdout.splitlines():
        if ln.startswith("COLAB_JIT_KEY "):
            key = _sanitize_key_part(ln.split(" ", 1)[1])
    if not key:
        raise SystemExit(f"ERROR: could not parse remote JIT key from output: {r.stdout.strip()!r}")
    if tag:
        key = f"{key}-{_sanitize_key_part(tag)}"
    return key


def _resolve_jit_key(args: argparse.Namespace, sess: str, *, account: str = "") -> str:
    if getattr(args, "key", None):
        key = args.key.strip()
        if not JIT_KEY_RE.fullmatch(key):
            raise SystemExit(f"ERROR: invalid --key {key!r} (allowed: [A-Za-z0-9._-]+)")
        return key
    return _probe_remote_jit_key(sess, remote_python=args.python, pkg=args.pkg, tag=args.tag or "", account=account)


def _validate_remote_uri(uri: str, *, allow_hf_repo: bool = True) -> str:
    clean = uri.strip().rstrip("/")
    if clean.startswith("hf://"):
        if clean.startswith("hf://buckets/"):
            parts = [p for p in clean[len("hf://buckets/") :].split("/") if p]
            if len(parts) >= 2:
                return clean
            raise SystemExit(
                f"ERROR: invalid HF bucket URI {uri!r}. Expected hf://buckets/<namespace>/<bucket>(/<prefix>)"
            )
        if allow_hf_repo and _parse_hf_repo_uri(clean) is not None:
            return clean
        exp = (
            "hf://buckets/<ns>/<bucket>(/<prefix>), hf://datasets/<ns>/<repo>(/<path>), hf://models/<ns>/<repo>(/<path>)"
            if allow_hf_repo
            else "hf://buckets/<ns>/<bucket>(/<prefix>)"
        )
        raise SystemExit(
            f"ERROR: unsupported hf:// URI {uri!r}. Expected {exp}, gs://..., s3://..., or rclone remote:path"
        )
    if clean.startswith(("gs://", "s3://")):
        if clean.split("://", 1)[1].strip("/"):
            return clean
        raise SystemExit(f"ERROR: invalid remote bucket URI {uri!r}")
    if "://" in clean:
        raise SystemExit(
            f"ERROR: unsupported URI scheme {uri!r}. Expected hf://buckets/..., "
            + ("hf://datasets/..., hf://models/..., " if allow_hf_repo else "")
            + "gs://..., s3://..., or rclone remote:path"
        )
    if ":" in clean and not clean.startswith(":") and not clean.endswith(":"):
        return clean
    raise SystemExit(
        f"ERROR: unsupported remote URI {uri!r}. Expected hf://buckets/..., "
        + ("hf://datasets/..., hf://models/..., " if allow_hf_repo else "")
        + "gs://..., s3://..., or rclone remote:path"
    )


def _build_remote_store_cmds(remote_uri: str, key: str, tar_path: str) -> tuple[str, str]:
    """Return (upload_shell_cmd, download_shell_cmd) to execute inside the Colab VM."""
    target_prefix = f"{remote_uri}/{key}"
    target_obj = f"{target_prefix}/jit_cache.tar.gz"
    q_tar = shlex.quote(tar_path)
    q_prefix = shlex.quote(target_prefix)
    q_obj = shlex.quote(target_obj)
    stage_dir = f"/tmp/colab_jit_stage_{key}"
    q_stage = shlex.quote(stage_dir)
    q_stage_file = shlex.quote(f"{stage_dir}/jit_cache.tar.gz")

    if remote_uri.startswith("hf://buckets/"):
        up = (
            f"rm -rf {q_stage} && mkdir -p {q_stage} && mv {q_tar} {q_stage_file} && "
            f"(command -v hf >/dev/null || uv pip install --system -q huggingface_hub) && "
            f"hf sync {q_stage} {q_prefix} && rm -rf {q_stage}"
        )
        dn = (
            f"rm -rf {q_stage} && mkdir -p {q_stage} && "
            f"(command -v hf >/dev/null || uv pip install --system -q huggingface_hub) && "
            f"hf sync {q_prefix} {q_stage} && [ -s {q_stage_file} ] && mv {q_stage_file} {q_tar}; "
            f"rm -rf {q_stage}"
        )
        return up, dn
    if remote_uri.startswith("gs://"):
        return f"gcloud storage cp {q_tar} {q_obj}", f"gcloud storage cp {q_obj} {q_tar} && [ -s {q_tar} ]"
    if remote_uri.startswith("s3://"):
        up = f"(command -v rclone >/dev/null && rclone copyto {q_tar} {q_obj}) || aws s3 cp {q_tar} {q_obj}"
        dn = f"((command -v rclone >/dev/null && rclone copyto {q_obj} {q_tar}) || aws s3 cp {q_obj} {q_tar}) && [ -s {q_tar} ]"
        return up, dn
    # Generic rclone remote (e.g. r2:my-bucket/jit-cache)
    return f"rclone copyto {q_tar} {q_obj}", f"rclone copyto {q_obj} {q_tar} && [ -s {q_tar} ]"


def cmd_jit_key(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
    print(_probe_remote_jit_key(sess, remote_python=args.python, pkg=args.pkg, tag=args.tag or "", account=acct))
    return 0


def cmd_jit_save(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
    remote_uri = _validate_remote_uri(args.remote, allow_hf_repo=False)
    key = _resolve_jit_key(args, sess, account=acct)
    dirs = list(DEFAULT_JIT_CACHE_DIRS) + [d.strip() for d in (args.extra_dir or []) if d.strip()]
    tar_path = f"/tmp/colab_jit_{key}.tar.gz"
    up_cmd, _ = _build_remote_store_cmds(remote_uri, key, tar_path)

    q_dirs = " ".join(shlex.quote(d) for d in dirs)
    q_tar = shlex.quote(tar_path)
    remote_script = (
        f"set -e; EXISTING=(); "
        f"for d in {q_dirs}; do if [ -d \"$d\" ] && [ -n \"$(ls -A \"$d\" 2>/dev/null)\" ]; then EXISTING+=(\"${{d#/}}\"); fi; done; "
        f"if [ ${{#EXISTING[@]}} -eq 0 ]; then echo 'COLAB_JIT_EMPTY'; exit 0; fi; "
        f"tar --ignore-failed-read -czf {q_tar} -C / \"${{EXISTING[@]}}\"; "
        f"BYTES=$(wc -c < {q_tar}); "
        f"{up_cmd}; rm -f {q_tar}; "
        f"echo \"COLAB_JIT_SAVED $BYTES ${{#EXISTING[@]}}\""
    )
    cmd, env = cb.colab_exec_spec("ssh", "-s", sess, "--", f"bash -lc {shlex.quote(remote_script)}", account=acct)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout)
    if r.returncode != 0:
        print(f"ERROR: jit-save failed (rc={r.returncode}): {r.stderr.strip() or r.stdout.strip()}", file=sys.stderr)
        return r.returncode or 1

    for ln in r.stdout.splitlines():
        if ln.strip() == "COLAB_JIT_EMPTY":
            print(f"JIT_EMPTY key={key} (no populated JIT cache dirs found)", file=sys.stderr)
            return 1
        if ln.startswith("COLAB_JIT_SAVED "):
            parts = ln.split()
            sz_mib = int(parts[1]) / (1024 * 1024) if len(parts) >= 2 and parts[1].isdigit() else 0.0
            n_dirs = parts[2] if len(parts) >= 3 else "?"
            print(f"JIT_SAVED key={key} dirs={n_dirs} size={sz_mib:.2f}MiB remote={remote_uri}/{key}")
            return 0
    print(f"JIT_SAVED key={key} remote={remote_uri}/{key}")
    return 0


def cmd_jit_load(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
    remote_uri = _validate_remote_uri(args.remote, allow_hf_repo=False)
    key = _resolve_jit_key(args, sess, account=acct)
    tar_path = f"/tmp/colab_jit_{key}.tar.gz"
    _, dn_cmd = _build_remote_store_cmds(remote_uri, key, tar_path)

    q_tar = shlex.quote(tar_path)
    remote_script = (
        f"rm -f {q_tar}; "
        f"if ({dn_cmd}) >/dev/null 2>&1 && [ -s {q_tar} ]; then "
        f"  BYTES=$(wc -c < {q_tar}); "
        f"  tar --warning=no-unknown-keyword -xzf {q_tar} -C / && rm -f {q_tar} && "
        f"  echo \"COLAB_JIT_LOADED $BYTES\"; "
        f"else "
        f"  rm -f {q_tar}; echo 'COLAB_JIT_MISS'; "
        f"fi"
    )
    cmd, env = cb.colab_exec_spec("ssh", "-s", sess, "--", f"bash -lc {shlex.quote(remote_script)}", account=acct)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout)
    if r.returncode != 0:
        print(f"ERROR: jit-load failed (rc={r.returncode}): {r.stderr.strip() or r.stdout.strip()}", file=sys.stderr)
        return r.returncode or 1

    for ln in r.stdout.splitlines():
        if ln.startswith("COLAB_JIT_LOADED "):
            parts = ln.split()
            sz_mib = int(parts[1]) / (1024 * 1024) if len(parts) >= 2 and parts[1].isdigit() else 0.0
            print(f"JIT_LOADED key={key} size={sz_mib:.2f}MiB remote={remote_uri}/{key}")
            return 0
        if ln.strip() == "COLAB_JIT_MISS":
            print(f"JIT_CACHE_MISS key={key} remote={remote_uri}/{key}")
            return 0
    print(f"JIT_CACHE_MISS key={key} remote={remote_uri}/{key}")
    return 0


DEFAULT_SYNC_VM_EXCLUDES = (
    ".hf_token",
    ".netrc",
    "token",
    ".env",
    "*.pem",
    "*.key",
    ".git",
    ".git/*",
    "__pycache__",
    "__pycache__/*",
    "*.pyc",
    "*.pyo",
    "*.pid",
    "watch_sync.*",
    "sync_vm.*",
    "*_sync.*",
    ".colab_*",
    "*.tmp",
    "*.part",
    "*.partial",
    "*.lock",
    "*.sqlite-wal",
    "*.sqlite-shm",
    "*.sqlite-journal",
    "*.db-wal",
    "*.db-shm",
)

_UNPACKED_SYMLINK_PREFIXES = ("/content/hf_cache", "/content/venvs")


def _norm_remote_posix(raw: str) -> str:
    cleaned = "/" + "/".join(p for p in raw.strip().replace("\\", "/").split("/") if p and p != ".")
    if "/../" in cleaned or cleaned.endswith("/..") or cleaned == "/":
        raise SystemExit(f"ERROR: invalid remote path: {raw!r}")
    return cleaned


def _check_source_vm_access(old_sess: str, me: str, *, allow_team: bool) -> None:
    """Enforce owner isolation when pulling data from a source VM."""
    clean = old_sess.strip()
    if not clean or clean.startswith("-"):
        raise SystemExit(f"ERROR: invalid source session name: {old_sess!r}")
    enforce = cb.is_shared_board() or os.environ.get("COLAB_BOARD_ENFORCE_OWNER") == "1"
    if not enforce:
        return
    src_owner = cb.parse_owner(clean) if "-" in clean else me
    if src_owner == me:
        return
    ep = cb.lookup_local_endpoint(clean)
    opted_in = False
    with cb.locked_board(write=False) as st:
        for rec in st.get("active", {}).values():
            if rec.get("session") == clean or (ep and rec.get("endpoint") == ep):
                opted_in = cb.team_prestage_allowed(rec)
                src_owner = str(rec.get("owner") or src_owner)
                break
    if src_owner == me:
        return
    if not (allow_team and (opted_in or cb.team_prestage_allowed(None))):
        raise SystemExit(
            f"ERROR: cross-owner sync-vm from '{clean}' (owner '{src_owner}') requires --allow-team "
            f"and target opt-in (register --allow-prestage or COLAB_BOARD_ALLOW_TEAM_PRESTAGE=1)"
        )


def _parse_proxy_expiry(meta: dict[str, str]) -> float:
    raw_exp = meta.get("token_expires_at", "").strip()
    if raw_exp:
        try:
            from datetime import datetime, timezone

            norm = raw_exp[:-1] + "+00:00" if raw_exp.endswith("Z") else raw_exp
            dt = datetime.fromisoformat(norm)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            pass
    tok = meta.get("token", "").strip()
    parts = tok.split(".")
    if len(parts) >= 2:
        try:
            pad = parts[1] + "=" * (-len(parts[1]) % 4)
            payload = json.loads(base64.urlsafe_b64decode(pad).decode("utf-8"))
            if isinstance(payload, dict) and payload.get("exp"):
                return float(payload["exp"])
        except Exception:
            pass
    return 0.0


def _load_fresh_proxy_meta(sess: str, *, account: str = "", min_ttl_sec: float = 2400.0) -> tuple[str, str, float]:
    """Load runtime proxy URL + fresh token from owning account sessions.json (refreshes via `colab sessions` if near expiry)."""
    acct = _resolve_sess_acct(sess, account=account)
    meta = _load_session_meta(sess, account=acct)
    exp = _parse_proxy_expiry(meta)
    now = time.time()
    needs_refresh = not meta.get("url") or not meta.get("token") or (exp > 0 and (exp - now) < min_ttl_sec)
    if needs_refresh and os.environ.get("COLAB_SYNC_SKIP_TOKEN_REFRESH") != "1":
        with contextlib_suppress_subprocess():
            cmd, env = cb.colab_exec_spec("sessions", account=acct)
            subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)
        meta = _load_session_meta(sess, account=acct)
        exp = _parse_proxy_expiry(meta)
    url = meta.get("url", "").strip().rstrip("/")
    tok = meta.get("token", "").strip()
    if not url or not tok:
        raise SystemExit(
            f"ERROR: missing proxy url/token for '{sess}' in {cb.sessions_path(account=acct)}; run `colab sessions` first"
        )
    return url, tok, exp


class contextlib_suppress_subprocess:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> bool:
        return True


def _resolve_vm_sync_pairs(
    srcs: list[str],
    dest: str | None,
    *,
    allow_unpacked_symlinks: bool = False,
) -> list[tuple[str, str]]:
    """Map --src list + optional --dest into deterministic (old_abs, new_abs) pairs."""
    norm_srcs = [_norm_remote_posix(s) for s in srcs]
    if not allow_unpacked_symlinks:
        for s in norm_srcs:
            for pref in _UNPACKED_SYMLINK_PREFIXES:
                if s == pref or s.startswith(pref + "/"):
                    raise SystemExit(
                        f"ERROR: '{s}' contains symlinks (hf_cache/venvs); HTTP /files dereferences symlinks and "
                        f"doubles storage. Re-pull weights with `hf` or rebuild venvs on the new VM "
                        f"(pass --allow-unpacked-symlinks to force)."
                    )
    if not dest:
        return [(s, s) for s in norm_srcs]
    norm_dest = _norm_remote_posix(dest)
    if len(norm_srcs) == 1:
        return [(norm_srcs[0], norm_dest)]
    pairs: list[tuple[str, str]] = []
    seen_dsts: set[str] = set()
    for s in norm_srcs:
        d = f"{norm_dest.rstrip('/')}/{PurePosixPath(s).name}"
        if d in seen_dsts:
            raise SystemExit(f"ERROR: duplicate target basename under --dest for --src paths: {d}")
        seen_dsts.add(d)
        pairs.append((s, d))
    return pairs


def _crawl_remote_vm_manifest(
    proxy_url: str,
    proxy_token: str,
    pairs: list[tuple[str, str]],
    excludes: tuple[str, ...],
) -> tuple[int, int, int]:
    """Walk Old VM /api/contents to count matching files, bytes, and excluded items without touching either VM disk."""
    files_cnt = 0
    total_bytes = 0
    excluded_cnt = 0
    for src_root, _dst_root in pairs:
        api_root = src_root.lstrip("/")
        st, raw = _rest_proxy_get(proxy_url, proxy_token, f"api/contents/{urllib.parse.quote(api_root, safe='/')}?content=1", timeout_sec=12.0)
        if st != 200 or not raw:
            raise SystemExit(f"ERROR: cannot inspect source path '{src_root}' on Old VM (HTTP {st})")
        root_data = json.loads(raw)
        if root_data.get("type") == "file":
            name = str(root_data.get("name") or PurePosixPath(src_root).name)
            if _matches_any_glob(name, name, excludes):
                excluded_cnt += 1
            else:
                files_cnt += 1
                total_bytes += int(root_data.get("size") or 0)
            continue

        queue: list[tuple[str, str]] = [(api_root, "")]
        while queue:
            cur_api, rel_dir = queue.pop(0)
            st, raw = _rest_proxy_get(proxy_url, proxy_token, f"api/contents/{urllib.parse.quote(cur_api, safe='/')}?content=1", timeout_sec=12.0)
            if st != 200 or not raw:
                raise SystemExit(f"ERROR: cannot read directory '/{cur_api}' on Old VM (HTTP {st})")
            data = json.loads(raw)
            for item in data.get("content") or []:
                nm = str(item.get("name") or "")
                if not nm:
                    continue
                rel = f"{rel_dir}/{nm}" if rel_dir else nm
                if _matches_any_glob(nm, rel, excludes):
                    excluded_cnt += 1
                    continue
                c_api = str(item.get("path") or f"{cur_api}/{nm}").lstrip("/")
                if item.get("type") == "directory":
                    queue.append((c_api, rel))
                else:
                    files_cnt += 1
                    total_bytes += int(item.get("size") or 0)
    return files_cnt, total_bytes, excluded_cnt


def _build_sync_vm_worker_py(
    *,
    src_url: str,
    token_file: str,
    pairs: list[tuple[str, str]],
    excludes: tuple[str, ...],
    workers: int,
    chunk_bytes: int,
    status_file: str,
) -> str:
    """Generate a self-contained, zero-GPU HTTPS Runtime Proxy puller for New VM."""
    cfg = {
        "src_url": src_url.rstrip("/"),
        "token_file": token_file,
        "pairs": pairs,
        "excludes": list(excludes),
        "workers": max(1, int(workers)),
        "chunk_bytes": max(1024 * 1024, int(chunk_bytes)),
        "status_file": status_file,
    }
    cfg_json = json.dumps(cfg, indent=2)
    return f"""#!/usr/bin/env python3
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import email.utils
import fnmatch
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

CFG = json.loads({cfg_json!r})
SRC_URL = CFG["src_url"].rstrip("/")
TOKEN_FILE = Path(CFG["token_file"])
TOKEN = TOKEN_FILE.read_text(encoding="utf-8").strip()
try:
    TOKEN_FILE.unlink()
except OSError:
    pass

HDRS = {{
    "X-Colab-Runtime-Proxy-Token": TOKEN,
    "X-Colab-Client-Agent": "colab-cli",
}}
EXCLUDES = tuple(CFG["excludes"])
WORKERS = max(1, int(CFG["workers"]))
CHUNK_BYTES = max(1024 * 1024, int(CFG["chunk_bytes"]))
STATUS_FILE = CFG["status_file"]

_STAT_LOCK = threading.Lock()
_STATE = {{
    "state": "crawling",
    "src_url": SRC_URL,
    "pairs": CFG["pairs"],
    "files_total": 0,
    "files_done": 0,
    "files_skipped": 0,
    "files_failed": 0,
    "bytes_total": 0,
    "bytes_done": 0,
    "speed_mib_s": 0.0,
    "started_at": time.time(),
    "updated_at": time.time(),
    "error": "",
}}


def write_status() -> None:
    with _STAT_LOCK:
        _STATE["updated_at"] = time.time()
        elapsed = max(0.001, _STATE["updated_at"] - _STATE["started_at"])
        _STATE["elapsed_sec"] = round(elapsed, 2)
        _STATE["speed_mib_s"] = round((_STATE["bytes_done"] / (1024 * 1024)) / elapsed, 2)
        payload = json.dumps(_STATE, indent=2) + "\\n"
    parent = os.path.dirname(STATUS_FILE)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{{STATUS_FILE}}.tmp.{{os.getpid()}}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, STATUS_FILE)


def parse_mtime(raw: str | None) -> float:
    if not raw:
        return 0.0
    s = str(raw).strip()
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        pass
    try:
        return email.utils.parsedate_to_datetime(s).timestamp()
    except Exception:
        return 0.0


def matches_exclude(name: str, rel: str) -> bool:
    for pat in EXCLUDES:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat):
            return True
    return False


def with_retries(fn):
    delays = (0.5, 1.5, 3.0)
    last_exc = None
    for i in range(len(delays) + 1):
        try:
            return fn()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (401, 403, 404) or i == len(delays):
                raise
        except Exception as exc:
            last_exc = exc
            if i == len(delays):
                raise
        time.sleep(delays[i])
    raise last_exc  # pragma: no cover


def api_contents(api_path: str) -> dict:
    q = urllib.parse.quote(api_path.strip("/"), safe="/")
    url = f"{{SRC_URL}}/api/contents/{{q}}?content=1"

    def _do():
        req = urllib.request.Request(url, headers=HDRS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    return with_retries(_do)


def head_file(api_path: str) -> tuple[int, bool, float]:
    q = urllib.parse.quote(api_path.lstrip("/"), safe="/")
    url = f"{{SRC_URL}}/files/{{q}}"

    def _do():
        req = urllib.request.Request(url, method="HEAD", headers=HDRS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            sz_s = resp.headers.get("X-File-Size") or resp.headers.get("Content-Length") or "0"
            sz = int(sz_s) if str(sz_s).isdigit() else 0
            rng = "bytes" in (resp.headers.get("Accept-Ranges") or "").lower()
            mt = parse_mtime(resp.headers.get("Last-Modified"))
            return sz, rng, mt

    return with_retries(_do)


def crawl_all() -> list[tuple[str, str, int | None, float]]:
    items: list[tuple[str, str, int | None, float]] = []
    for src_abs, dst_abs in CFG["pairs"]:
        api_root = src_abs.lstrip("/")
        root_d = api_contents(api_root)
        if root_d.get("type") == "file":
            nm = str(root_d.get("name") or os.path.basename(src_abs))
            if not matches_exclude(nm, nm):
                items.append((api_root, dst_abs, root_d.get("size"), parse_mtime(root_d.get("last_modified"))))
            continue

        dirs = [(api_root, "")]
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, WORKERS)) as pool:
            while dirs:
                futs = {{pool.submit(api_contents, d[0]): d for d in dirs}}
                dirs = []
                for fut in concurrent.futures.as_completed(futs):
                    cur_api, rel_dir = futs[fut]
                    data = fut.result()
                    for entry in data.get("content") or []:
                        nm = str(entry.get("name") or "")
                        if not nm:
                            continue
                        rel = f"{{rel_dir}}/{{nm}}" if rel_dir else nm
                        if matches_exclude(nm, rel):
                            continue
                        c_api = str(entry.get("path") or f"{{cur_api}}/{{nm}}").lstrip("/")
                        if entry.get("type") == "directory":
                            dirs.append((c_api, rel))
                        else:
                            items.append((
                                c_api,
                                os.path.join(dst_abs, rel),
                                entry.get("size"),
                                parse_mtime(entry.get("last_modified")),
                            ))
    return items


def can_skip_local(dst_file: str, est_size: int | None, rmtime: float) -> tuple[bool, int]:
    if not os.path.isfile(dst_file) or est_size is None:
        return False, 0
    try:
        st = os.stat(dst_file)
    except OSError:
        return False, 0
    if st.st_size == int(est_size) and (rmtime <= 0 or abs(st.st_mtime - rmtime) <= 2.0 or st.st_mtime >= rmtime):
        return True, st.st_size
    return False, 0


def stream_whole_file(api_path: str, dst_file: str, rmtime: float) -> int:
    q = urllib.parse.quote(api_path.lstrip("/"), safe="/")
    url = f"{{SRC_URL}}/files/{{q}}"
    part = f"{{dst_file}}.part"
    os.makedirs(os.path.dirname(dst_file) or ".", exist_ok=True)

    def _do() -> int:
        req = urllib.request.Request(url, headers=HDRS)
        written = 0
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
                written += len(buf)
            out.flush()
            os.fsync(out.fileno())
        return written

    total = with_retries(_do)
    if rmtime > 0:
        os.utime(part, (rmtime, rmtime))
    os.replace(part, dst_file)
    return total


def fetch_range_chunk(api_path: str, fd: int, start: int, end: int) -> int:
    q = urllib.parse.quote(api_path.lstrip("/"), safe="/")
    url = f"{{SRC_URL}}/files/{{q}}"

    def _do() -> int:
        hdr = dict(HDRS)
        hdr["Range"] = f"bytes={{start}}-{{end}}"
        req = urllib.request.Request(url, headers=hdr)
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = int(getattr(resp, "status", 200))
            if status != 206:
                raise RuntimeError(f"expected 206 Partial Content, got {{status}}")
            offset = start
            got = 0
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                os.pwrite(fd, buf, offset)
                offset += len(buf)
                got += len(buf)
            return got

    return with_retries(_do)


def main() -> int:
    write_status()
    try:
        items = crawl_all()
        tot_bytes = sum(int(x[2] or 0) for x in items)
        with _STAT_LOCK:
            _STATE["state"] = "syncing"
            _STATE["files_total"] = len(items)
            _STATE["bytes_total"] = tot_bytes
        write_status()
        print(f"[sync-vm] manifest: {{len(items)}} files (~{{tot_bytes / (1024 * 1024):.2f}} MiB)", flush=True)

        small_or_unknown: list[tuple[str, str, int | None, float]] = []
        large_files: list[tuple[str, str, int, float]] = []
        for api_path, dst_file, est_sz, rmtime in items:
            skip, sk_bytes = can_skip_local(dst_file, est_sz, rmtime)
            if skip:
                with _STAT_LOCK:
                    _STATE["files_skipped"] += 1
                    _STATE["bytes_done"] += sk_bytes
                continue
            if est_sz is not None and int(est_sz) > CHUNK_BYTES:
                large_files.append((api_path, dst_file, int(est_sz), rmtime))
            else:
                small_or_unknown.append((api_path, dst_file, est_sz, rmtime))

        write_status()
        last_stat = time.monotonic()

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = {{pool.submit(stream_whole_file, ap, df, mt): (ap, df) for ap, df, _sz, mt in small_or_unknown}}
            for fut in concurrent.futures.as_completed(futs):
                ap, df = futs[fut]
                try:
                    n = fut.result()
                    with _STAT_LOCK:
                        _STATE["files_done"] += 1
                        _STATE["bytes_done"] += n
                except Exception as exc:
                    with _STAT_LOCK:
                        _STATE["files_failed"] += 1
                        if not _STATE["error"]:
                            _STATE["error"] = f"{{ap}}: {{exc}}"
                    print(f"[sync-vm] ERR {{ap}}: {{exc}}", flush=True)
                if time.monotonic() - last_stat >= 2.0:
                    write_status()
                    last_stat = time.monotonic()

            for api_path, dst_file, est_sz, rmtime in large_files:
                try:
                    real_sz, accepts_rng, h_mt = head_file(api_path)
                    sz = real_sz if real_sz > 0 else est_sz
                    mt = rmtime or h_mt
                    if os.path.isfile(dst_file) and os.path.getsize(dst_file) == sz and (mt <= 0 or abs(os.path.getmtime(dst_file) - mt) <= 2.0):
                        with _STAT_LOCK:
                            _STATE["files_skipped"] += 1
                            _STATE["bytes_done"] += sz
                        continue
                    if not accepts_rng or sz <= CHUNK_BYTES:
                        n = stream_whole_file(api_path, dst_file, mt)
                        with _STAT_LOCK:
                            _STATE["files_done"] += 1
                            _STATE["bytes_done"] += n
                        continue

                    part = f"{{dst_file}}.part"
                    os.makedirs(os.path.dirname(dst_file) or ".", exist_ok=True)
                    fd = os.open(part, os.O_CREAT | os.O_RDWR, 0o644)
                    try:
                        os.ftruncate(fd, sz)
                        ranges = [(off, min(off + CHUNK_BYTES - 1, sz - 1)) for off in range(0, sz, CHUNK_BYTES)]
                        cfuts = [pool.submit(fetch_range_chunk, api_path, fd, s, e) for s, e in ranges]
                        for cf in concurrent.futures.as_completed(cfuts):
                            got = cf.result()
                            with _STAT_LOCK:
                                _STATE["bytes_done"] += got
                            if time.monotonic() - last_stat >= 2.0:
                                write_status()
                                last_stat = time.monotonic()
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    if mt > 0:
                        os.utime(part, (mt, mt))
                    os.replace(part, dst_file)
                    with _STAT_LOCK:
                        _STATE["files_done"] += 1
                except Exception as exc:
                    with _STAT_LOCK:
                        _STATE["files_failed"] += 1
                        if not _STATE["error"]:
                            _STATE["error"] = f"{{api_path}}: {{exc}}"
                    print(f"[sync-vm] ERR {{api_path}}: {{exc}}", flush=True)
                write_status()

        with _STAT_LOCK:
            _STATE["state"] = "error" if _STATE["files_failed"] > 0 else "done"
        write_status()
        print(
            f"[sync-vm] {{_STATE['state'].upper()}} done={{_STATE['files_done']}} skipped={{_STATE['files_skipped']}} "
            f"failed={{_STATE['files_failed']}} bytes={{_STATE['bytes_done']}} speed={{_STATE['speed_mib_s']}}MiB/s",
            flush=True,
        )
        return 1 if _STATE["files_failed"] > 0 else 0
    except Exception as exc:
        with _STAT_LOCK:
            _STATE["state"] = "error"
            _STATE["error"] = str(exc)
        write_status()
        print(f"[sync-vm] FATAL: {{exc}}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


def _wait_sync_vm_rest(
    new_sess: str,
    status_file: str,
    *,
    account: str = "",
    poll_sec: float = 2.0,
) -> int:
    """Poll remote sync_vm_status.json on New VM via zero-SSH REST until completion."""
    meta = _load_session_meta(new_sess, account=account)
    url, tok = meta.get("url", ""), meta.get("token", "")
    if not url or not tok:
        print(f"WARNING: cannot poll --wait via REST (missing proxy url/token for {new_sess})", file=sys.stderr)
        return 0
    rel = f"files/{urllib.parse.quote(status_file.lstrip('/'), safe='/')}"
    last_line = ""
    consecutive_misses = 0
    while True:
        code, raw = _rest_proxy_get(url, tok, rel, timeout_sec=10.0)
        if code == 200 and raw:
            consecutive_misses = 0
            try:
                st = json.loads(raw)
            except Exception:
                st = {}
            if isinstance(st, dict) and st.get("state"):
                state = str(st.get("state"))
                msg = (
                    f"[sync-vm] state={state} files={st.get('files_done', 0)}+{st.get('files_skipped', 0)}skip/"
                    f"{st.get('files_total', 0)} bytes={int(st.get('bytes_done', 0)) / (1024 * 1024):.1f}/"
                    f"{int(st.get('bytes_total', 0)) / (1024 * 1024):.1f}MiB speed={st.get('speed_mib_s', 0)}MiB/s"
                )
                if msg != last_line:
                    print(msg, file=sys.stderr)
                    last_line = msg
                if state == "done":
                    print(
                        f"SYNC_VM_DONE from={st.get('src_url', '')} files={st.get('files_done', 0)} "
                        f"skipped={st.get('files_skipped', 0)} bytes={st.get('bytes_done', 0)} speed={st.get('speed_mib_s', 0)}MiB/s"
                    )
                    return 0
                if state == "error":
                    print(f"ERROR: sync-vm failed on '{new_sess}': {st.get('error') or 'see log'}", file=sys.stderr)
                    return 1
        else:
            consecutive_misses += 1
            if consecutive_misses >= 10:
                print(f"WARNING: sync-vm status poll returned HTTP {code}; check remote log on {new_sess}", file=sys.stderr)
                return 1
        time.sleep(max(0.5, poll_sec))


def cmd_sync_vm(args: argparse.Namespace) -> int:
    """Directly pre-warm a New VM by pulling data from Old VM's HTTPS Runtime Proxy."""
    new_sess = _check_session_owner(args.session)
    new_acct = _resolve_sess_acct(new_sess, account=str(getattr(args, "account", "") or ""))
    me = cb.resolve_current_owner(strict=False)
    old_sess = str(args.from_session).strip()
    old_acct = _resolve_sess_acct(old_sess, account=str(getattr(args, "from_account", "") or ""))
    _check_source_vm_access(old_sess, me, allow_team=bool(args.allow_team))
    if old_sess == new_sess:
        print(f"ERROR: source and target sessions must differ ({old_sess})", file=sys.stderr)
        return 2

    pairs = _resolve_vm_sync_pairs(
        list(args.src or []),
        args.dest,
        allow_unpacked_symlinks=bool(args.allow_unpacked_symlinks),
    )
    all_excludes = DEFAULT_SYNC_VM_EXCLUDES + tuple(e.strip() for e in (args.exclude or []) if e.strip())

    if cb.resolve_gcp_target(old_sess) is not None:
        print(
            f"ERROR: source VM '{old_sess}' is a GCP/GCE instance without a Colab HTTPS runtime proxy; "
            "sync via hf:// or gs:// (`watch-sync --once` + `pull`) or `gcloud compute scp`.",
            file=sys.stderr,
        )
        return 2

    src_url, src_tok, _ = _load_fresh_proxy_meta(old_sess, account=old_acct, min_ttl_sec=2400.0)

    min_free_gb = max(0.0, float(args.min_free_gb))
    is_new_gcp = cb.resolve_gcp_target(new_sess) is not None
    free_gb, free_src = (None, "") if is_new_gcp else _probe_free_disk_gb_rest(new_sess, account=new_acct)
    if free_gb is None and min_free_gb > 0 and not args.dry_run:
        free_gb, free_src = _probe_free_disk_gb_ssh(new_sess, account=new_acct, retry_delay=args.retry_delay)
    if min_free_gb > 0 and not args.dry_run:
        if free_gb is None:
            print(
                f"ERROR: unable to verify free disk on '{new_sess}' (pass --min-free-gb 0 to override)",
                file=sys.stderr,
            )
            return 2
        if free_gb < min_free_gb:
            print(
                f"ERROR: target VM '{new_sess}' has only {free_gb:.1f} GiB free (< --min-free-gb {min_free_gb:g} GiB)",
                file=sys.stderr,
            )
            return 2

    if args.dry_run:
        files_cnt, tot_bytes, excl_cnt = _crawl_remote_vm_manifest(src_url, src_tok, pairs, all_excludes)
        free_s = f"{free_gb:.1f}GiB({free_src})" if free_gb is not None else "unknown"
        print(
            f"DRY_RUN_SYNC_VM from={old_sess} to={new_sess} pairs={len(pairs)} files={files_cnt} "
            f"excluded={excl_cnt} bytes={tot_bytes} ({tot_bytes / (1024 * 1024):.2f}MiB) free_disk={free_s}"
        )
        return 0

    default_rdir = pairs[0][1] if (args.dest and len(pairs) == 1) else f"/content/{new_sess}"
    rdir = (args.remote_dir or default_rdir).rstrip("/")
    remote_script = f"{rdir}/.colab_sync_vm.py"
    token_file = f"/tmp/.colab_sync_vm_{uuid.uuid4().hex[:10]}.tok"
    log_path = args.log or f"{rdir}/sync_vm.log"
    pid_file = args.pid_file or f"{rdir}/sync_vm.pid"
    status_file = args.status_file or f"{rdir}/sync_vm_status.json"

    worker_py = _build_sync_vm_worker_py(
        src_url=src_url,
        token_file=token_file,
        pairs=pairs,
        excludes=all_excludes,
        workers=max(1, int(args.workers)),
        chunk_bytes=max(1, int(round(float(args.chunk_mb) * 1024 * 1024))),
        status_file=status_file,
    )
    script_bytes = worker_py.encode("utf-8")

    # Step 1a: Upload ephemeral 0600 token file (auto-unlinked by worker on startup)
    tok_cmd_str = (
        f"umask 077 && mkdir -p {shlex.quote(rdir)} && "
        f"cat > {shlex.quote(token_file)} && wc -c < {shlex.quote(token_file)}"
    )
    r_tok = _ssh_run_with_429_retry(
        new_sess, tok_cmd_str, account=new_acct, input_bytes=(src_tok + "\n").encode("utf-8"), timeout=60, retry_delay=args.retry_delay
    )
    if r_tok.returncode != 0:
        err = r_tok.stderr.decode("utf-8", errors="ignore").strip()
        print(f"ERROR: sync-vm token upload failed (rc={r_tok.returncode}): {err}", file=sys.stderr)
        return r_tok.returncode or 1

    # Step 1b: Upload Python puller script with exact byte-count check
    up_cmd_str = (
        f"mkdir -p {shlex.quote(rdir)} && cat > {shlex.quote(remote_script)} && "
        f"chmod 700 {shlex.quote(remote_script)} && wc -c < {shlex.quote(remote_script)}"
    )
    r_up = _ssh_run_with_429_retry(
        new_sess, up_cmd_str, account=new_acct, input_bytes=script_bytes, timeout=60, retry_delay=args.retry_delay
    )
    if r_up.returncode != 0:
        err = r_up.stderr.decode("utf-8", errors="ignore").strip()
        print(f"ERROR: sync-vm worker upload failed (rc={r_up.returncode}): {err}", file=sys.stderr)
        return r_up.returncode or 1
    out_lines = [ln.strip() for ln in r_up.stdout.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    remote_bytes = int(out_lines[-1]) if out_lines and out_lines[-1].isdigit() else -1
    if remote_bytes != len(script_bytes):
        print(
            f"ERROR: sync-vm script byte mismatch (expected {len(script_bytes)}, remote {remote_bytes})",
            file=sys.stderr,
        )
        return 1

    # Step 2: Launch detached with zero-GPU + low CPU/IO priority
    launch_cmd_str = (
        f"cd {shlex.quote(rdir)} && "
        f"IONICE=$(command -v ionice >/dev/null 2>&1 && echo 'ionice -c 3' || true) && "
        f"setsid $IONICE env CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 nice -n 19 python3 -u {shlex.quote(remote_script)} "
        f"> {shlex.quote(log_path)} 2>&1 </dev/null & "
        f"pid=$!; echo \"$pid\" > {shlex.quote(pid_file)}; "
        f"sleep {args.verify_sec:g}; "
        f"if kill -0 \"$pid\" 2>/dev/null; then echo \"COLAB_SYNC_STATE ALIVE $pid\"; "
        f"else echo \"COLAB_SYNC_STATE EXITED $pid\"; fi; "
        f"head -n 10 {shlex.quote(log_path)} 2>/dev/null || true"
    )
    r_ln = _ssh_run_with_429_retry(
        new_sess,
        launch_cmd_str,
        account=new_acct,
        timeout=max(30, int(args.verify_sec) + 30),
        retry_delay=args.retry_delay,
    )
    if r_ln.returncode != 0:
        print(f"ERROR: sync-vm detached launch failed (rc={r_ln.returncode}): {str(r_ln.stderr).strip()}", file=sys.stderr)
        return r_ln.returncode or 1

    state, pid = "UNKNOWN", "?"
    preview: list[str] = []
    for ln in str(r_ln.stdout).splitlines():
        if ln.startswith("COLAB_SYNC_STATE "):
            parts = ln.split()
            if len(parts) >= 3:
                state, pid = parts[1], parts[2]
        else:
            preview.append(ln)

    free_s = f"{free_gb:.1f}GiB({free_src})" if free_gb is not None else "skipped"
    print(
        f"SYNC_VM pid={pid} state={state} from={old_sess} to={new_sess} pairs={len(pairs)} "
        f"free_disk={free_s} status={status_file} log={log_path}"
    )
    if preview:
        print("\n".join(preview[:10]))

    if args.wait:
        return _wait_sync_vm_rest(new_sess, status_file, account=new_acct)
    return 0


# ---------------------------------------------------------------------------
# Incremental Off-Machine / VM Pull + Local Delta Measurement (`pull`)
# ---------------------------------------------------------------------------

DEFAULT_PULL_WEIGHT_EXCLUDES = (
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.gguf",
    "*.h5",
    "*.hdf5",
    "*.msgpack",
    "*.onnx",
    "*.ot",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.zip",
    "optimizer*",
    "scheduler*",
    "rng_state*",
)

DEFAULT_PULL_NOISE_EXCLUDES = (
    ".pull_state.json",
    ".pull_delta.json",
    "*.pull_part",
    "*.tmp",
    "*.part",
    "*.partial",
    "*.lock",
    "*.sqlite-wal",
    "*.sqlite-shm",
    "*.sqlite-journal",
    "*.db-wal",
    "*.db-shm",
    "*.pyc",
    "__pycache__/*",
    "**/__pycache__/*",
    "tmp/*",
    "**/tmp/*",
    "*.pid",
    ".colab_*",
)

_PULL_STATE_FILE = ".pull_state.json"
_PULL_DELTA_FILE = ".pull_delta.json"
_PULL_TEXT_EXTS = frozenset({".jsonl", ".json", ".csv", ".tsv", ".log", ".txt", ".md"})
_PULL_METRIC_KEYS = (
    "reward",
    "reward_mean",
    "score",
    "acc",
    "accuracy",
    "pass_at_1",
    "f1",
    "em",
    "exact_match",
    "correct",
    "loss",
    "train_loss",
    "eval_loss",
    "val_loss",
    "kl",
    "entropy",
    "tokens",
    "completion_tokens",
    "prompt_tokens",
    "latency",
    "elapsed",
    "elapsed_sec",
)


def _lookup_sync_entry(session: str = "", task_id: str = "") -> dict[str, Any]:
    """Return matching entry from local `sync_status.json`, if present."""
    try:
        entries = cb.read_sync_cache()
    except Exception:
        return {}
    if task_id and isinstance(entries.get(task_id), dict):
        return dict(entries[task_id])
    for rec in entries.values():
        if not isinstance(rec, dict):
            continue
        if session and rec.get("session") == session:
            return dict(rec)
        if task_id and rec.get("task") == task_id:
            return dict(rec)
    return {}


def _resolve_pull_source(
    *,
    session: str = "",
    src: str = "",
    from_vm: bool = False,
    account: str = "",
) -> tuple[str, str, str, str, dict[str, Any], str]:
    """Resolve pull mode (`cloud|vm_proxy`), source URI/path, task_id, account, sync_entry, note."""
    sess = session.strip()
    task_id = _resolve_task_for_session(sess) if sess else ""
    entry = _lookup_sync_entry(session=sess, task_id=task_id)
    if not task_id and isinstance(entry.get("task"), str) and entry["task"]:
        task_id = entry["task"]
    sync_meta = entry.get("sync") if isinstance(entry.get("sync"), dict) else {}
    acct = account.strip() or str(entry.get("account") or "").strip()
    if not acct and sess:
        acct = _resolve_sess_acct(sess, task_id=task_id)

    clean_src = src.strip()
    if from_vm:
        if not sess:
            raise SystemExit("ERROR: --from-vm requires -s <session>")
        vm_src = _norm_remote_posix(clean_src) if clean_src else (str(sync_meta.get("src") or "").strip() or f"/content/{task_id or sess}")
        return "vm_proxy", vm_src, task_id, acct, entry, ""

    if clean_src:
        return "cloud", _validate_remote_uri(clean_src), task_id, acct, entry, ""

    cached_dst = str(sync_meta.get("dst") or "").strip()
    if cached_dst:
        return "cloud", _validate_remote_uri(cached_dst), task_id, acct, entry, ""

    if sess:
        vm_src = str(sync_meta.get("src") or "").strip() or f"/content/{task_id or sess}"
        return (
            "vm_proxy",
            _norm_remote_posix(vm_src),
            task_id,
            acct,
            entry,
            "no remote --src or cached sync.dst; pulled directly via VM REST proxy",
        )

    raise SystemExit("ERROR: pass -s <session> or --src <hf://...|gs://...|s3://...|rclone:...>")


def _parse_http_mtime(raw: str | None) -> float:
    if not raw:
        return 0.0
    s = str(raw).strip()
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except Exception:
        pass
    try:
        return email.utils.parsedate_to_datetime(s).timestamp()
    except Exception:
        return 0.0


def _pull_from_gce_ssh(
    gcp_tgt: dict[str, Any],
    remote_src: str,
    dest: Path,
    excludes: tuple[str, ...],
    includes: tuple[str, ...],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Pull incremental non-weight artifacts over `gcloud compute ssh` for opt-in GCE targets."""
    src_abs = _norm_remote_posix(remote_src)
    for pref in _UNPACKED_SYMLINK_PREFIXES:
        if src_abs == pref or src_abs.startswith(pref + "/"):
            raise SystemExit(f"ERROR: refusing to pull symlink cache dir '{src_abs}'")

    existing_meta: dict[str, list[float]] = {}
    if dest.is_dir():
        for p in dest.rglob("*"):
            if p.is_file():
                rel = p.relative_to(dest).as_posix()
                if rel in (_PULL_STATE_FILE, _PULL_DELTA_FILE) or rel.endswith(".pull_part"):
                    continue
                try:
                    st = p.stat()
                    existing_meta[rel] = [float(st.st_size), float(st.st_mtime)]
                except OSError:
                    pass

    cfg_json = json.dumps(
        {
            "src": src_abs,
            "excludes": list(excludes),
            "includes": list(includes),
            "existing": existing_meta,
            "dry_run": bool(dry_run),
        }
    )
    remote_py = (
        "import base64, fnmatch, io, json, os, sys, tarfile\n"
        f"cfg = json.loads({cfg_json!r})\n"
        "root = cfg['src']\n"
        "excludes = tuple(cfg['excludes'])\n"
        "includes = tuple(cfg['includes'])\n"
        "existing = cfg['existing']\n"
        "dry = bool(cfg['dry_run'])\n"
        "if not os.path.exists(root):\n"
        "    print('COLAB_GCE_PULL_ERR:' + root, file=sys.stderr)\n"
        "    sys.exit(2)\n"
        "def mglob(nm, rel, pats):\n"
        "    return any(fnmatch.fnmatch(nm, p) or fnmatch.fnmatch(rel, p) for p in pats)\n"
        "def wanted(nm, rel):\n"
        "    if includes:\n"
        "        return mglob(nm, rel, includes) and not mglob(nm, rel, excludes)\n"
        "    return not mglob(nm, rel, excludes)\n"
        "planned, skipped, excluded = [], 0, 0\n"
        "candidates = []\n"
        "if os.path.isfile(root):\n"
        "    candidates.append((root, os.path.basename(root)))\n"
        "else:\n"
        "    for dp, dns, fns in os.walk(root, topdown=True, followlinks=False):\n"
        "        r_dp = '' if dp == root else os.path.relpath(dp, root).replace('\\\\', '/')\n"
        "        kept = []\n"
        "        for d in sorted(dns):\n"
        "            rel_d = f'{r_dp}/{d}' if r_dp else d\n"
        "            if mglob(d, rel_d, excludes) or mglob(d, rel_d + '/*', excludes):\n"
        "                excluded += 1\n"
        "            else:\n"
        "                kept.append(d)\n"
        "        dns[:] = kept\n"
        "        for fn in sorted(fns):\n"
        "            rel_f = f'{r_dp}/{fn}' if r_dp else fn\n"
        "            candidates.append((os.path.join(dp, fn), rel_f))\n"
        "to_send = []\n"
        "for ap, rel in candidates:\n"
        "    if os.path.islink(ap) or not os.path.isfile(ap):\n"
        "        continue\n"
        "    nm = os.path.basename(ap)\n"
        "    if not wanted(nm, rel):\n"
        "        excluded += 1\n"
        "        continue\n"
        "    st = os.stat(ap)\n"
        "    ex = existing.get(rel)\n"
        "    if ex and int(ex[0]) == int(st.st_size) and (abs(float(ex[1]) - float(st.st_mtime)) <= 2.0 or float(ex[1]) >= float(st.st_mtime)):\n"
        "        skipped += 1\n"
        "        continue\n"
        "    planned.append(rel)\n"
        "    to_send.append((ap, rel))\n"
        "print('COLAB_GCE_PULL_JSON:' + json.dumps({'planned': planned, 'skipped': skipped, 'excluded': excluded}))\n"
        "if not dry and to_send:\n"
        "    buf = io.BytesIO()\n"
        "    with tarfile.open(fileobj=buf, mode='w:gz') as tf:\n"
        "        for ap, rel in to_send:\n"
        "            tf.add(ap, arcname=rel, recursive=False)\n"
        "    print('COLAB_GCE_TAR_BASE64:' + base64.b64encode(buf.getvalue()).decode('ascii'))\n"
    )
    cmd = cb.build_gcp_ssh_cmd(gcp_tgt, "python3 -")
    r = subprocess.run(cmd, input=remote_py.encode("utf-8"), capture_output=True, timeout=180.0)
    out = _decode_output(r.stdout)
    err = _decode_output(r.stderr).strip()
    if r.returncode != 0:
        raise SystemExit(f"ERROR: GCE SSH pull failed on '{src_abs}' (rc={r.returncode}): {err or out[-300:]}")
    meta_ln = next((ln for ln in out.splitlines() if ln.startswith("COLAB_GCE_PULL_JSON:")), "")
    if not meta_ln:
        raise SystemExit(f"ERROR: GCE SSH pull returned no manifest on '{src_abs}'")
    meta = json.loads(meta_ln.split("COLAB_GCE_PULL_JSON:", 1)[1])
    planned = list(meta.get("planned") or [])
    skipped = int(meta.get("skipped") or 0)
    excluded = int(meta.get("excluded") or 0)
    downloaded = 0
    bytes_fetched = 0
    tar_ln = next((ln for ln in out.splitlines() if ln.startswith("COLAB_GCE_TAR_BASE64:")), "")
    if not dry_run and tar_ln:
        raw_tgz = base64.b64decode(tar_ln.split("COLAB_GCE_TAR_BASE64:", 1)[1].strip())
        bytes_fetched = len(raw_tgz)
        with tarfile.open(fileobj=io.BytesIO(raw_tgz), mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                rel = PurePosixPath(member.name.lstrip("/")).as_posix()
                if ".." in PurePosixPath(rel).parts:
                    continue
                dst_path = (dest / rel).resolve()
                if dest.resolve() not in dst_path.parents and dst_path != dest.resolve():
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                data = fh.read()
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                part = dst_path.with_name(f".{dst_path.name}.pull_part")
                part.write_bytes(data)
                if member.mtime > 0:
                    os.utime(part, (member.mtime, member.mtime))
                os.replace(part, dst_path)
                downloaded += 1
    return {
        "backend": "gce_ssh",
        "command": cmd,
        "downloaded": downloaded,
        "skipped": skipped,
        "excluded": excluded,
        "bytes_fetched": bytes_fetched,
        "planned_files": planned[:20],
        "output": "",
    }


def _pull_from_vm_proxy(
    sess: str,
    remote_src: str,
    dest: Path,
    excludes: tuple[str, ...],
    includes: tuple[str, ...],
    *,
    account: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Pull incremental files directly from Colab runtime proxy (or GCE SSH for opt-in GCP targets)."""
    gcp_tgt = cb.resolve_gcp_target(sess)
    if gcp_tgt is not None:
        return _pull_from_gce_ssh(gcp_tgt, remote_src, dest, excludes, includes, dry_run=dry_run)
    proxy_url, proxy_tok, _ = _load_fresh_proxy_meta(sess, account=account, min_ttl_sec=1200.0)
    src_abs = _norm_remote_posix(remote_src)
    for pref in _UNPACKED_SYMLINK_PREFIXES:
        if src_abs == pref or src_abs.startswith(pref + "/"):
            raise SystemExit(f"ERROR: refusing to pull symlink cache dir '{src_abs}'")

    api_root = src_abs.lstrip("/")
    st, raw = _rest_proxy_get(
        proxy_url,
        proxy_tok,
        f"api/contents/{urllib.parse.quote(api_root, safe='/')}?content=1",
        timeout_sec=15.0,
    )
    if st != 200 or not raw:
        raise SystemExit(f"ERROR: cannot read '{src_abs}' on '{sess}' via REST proxy (HTTP {st})")

    root_data = json.loads(raw)
    to_fetch: list[tuple[str, Path, int | None, float]] = []
    skipped = 0
    excluded = 0

    def _wanted(name: str, rel: str) -> bool:
        if includes:
            return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(rel, p) for p in includes) and not _matches_any_glob(
                name, rel, excludes
            )
        return not _matches_any_glob(name, rel, excludes)

    if root_data.get("type") == "file":
        nm = str(root_data.get("name") or PurePosixPath(src_abs).name)
        if _wanted(nm, nm):
            to_fetch.append((api_root, dest / nm, root_data.get("size"), _parse_http_mtime(root_data.get("last_modified"))))
        else:
            excluded += 1
    else:
        queue: list[tuple[str, str]] = [(api_root, "")]
        while queue:
            cur_api, rel_dir = queue.pop(0)
            cst, craw = _rest_proxy_get(
                proxy_url,
                proxy_tok,
                f"api/contents/{urllib.parse.quote(cur_api, safe='/')}?content=1",
                timeout_sec=15.0,
            )
            if cst != 200 or not craw:
                raise SystemExit(f"ERROR: cannot list '/{cur_api}' on '{sess}' via REST proxy (HTTP {cst})")
            cdata = json.loads(craw)
            for item in cdata.get("content") or []:
                nm = str(item.get("name") or "")
                if not nm:
                    continue
                rel = f"{rel_dir}/{nm}" if rel_dir else nm
                c_api = str(item.get("path") or f"{cur_api}/{nm}").lstrip("/")
                if item.get("type") == "directory":
                    if _matches_any_glob(nm, rel, excludes) or _matches_any_glob(nm, rel + "/*", excludes):
                        excluded += 1
                        continue
                    queue.append((c_api, rel))
                    continue
                if not _wanted(nm, rel):
                    excluded += 1
                    continue
                to_fetch.append((c_api, dest / rel, item.get("size"), _parse_http_mtime(item.get("last_modified"))))

    downloaded = 0
    bytes_fetched = 0
    planned_paths: list[str] = []
    for api_path, dst_path, est_size, rmtime in to_fetch:
        if dst_path.is_file() and est_size is not None:
            try:
                lst = dst_path.stat()
                if lst.st_size == int(est_size) and (rmtime <= 0 or abs(lst.st_mtime - rmtime) <= 2.0 or lst.st_mtime >= rmtime):
                    skipped += 1
                    continue
            except OSError:
                pass
        planned_paths.append(dst_path.relative_to(dest).as_posix() if dest in dst_path.parents else dst_path.name)
        if dry_run:
            continue
        f_code, data = _rest_proxy_get_bytes(
            proxy_url,
            proxy_tok,
            f"files/{urllib.parse.quote(api_path.lstrip('/'), safe='/')}",
            timeout_sec=120.0,
        )
        if f_code != 200:
            raise SystemExit(f"ERROR: failed downloading '/{api_path}' from '{sess}' (HTTP {f_code})")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        part = dst_path.with_name(f".{dst_path.name}.pull_part")
        part.write_bytes(data)
        if rmtime > 0:
            os.utime(part, (rmtime, rmtime))
        os.replace(part, dst_path)
        downloaded += 1
        bytes_fetched += len(data)

    return {
        "backend": "vm_proxy",
        "command": [f"GET {proxy_url}/api/contents/{api_root}"],
        "downloaded": downloaded,
        "skipped": skipped,
        "excluded": excluded,
        "bytes_fetched": bytes_fetched,
        "planned_files": planned_paths[:20],
        "output": "",
    }


def _pull_from_cloud_uri(
    src_uri: str,
    dest: Path,
    excludes: tuple[str, ...],
    includes: tuple[str, ...],
    *,
    dry_run: bool = False,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Pull incremental artifacts locally from HF Buckets/Repos, GCS, S3, or rclone."""
    cmd: list[str]
    backend = "rclone"
    if src_uri.startswith("hf://buckets/"):
        hf_bin = shutil.which("hf")
        if not hf_bin:
            raise SystemExit("ERROR: local `hf` CLI not found (install huggingface_hub >= 1.0)")
        backend = "hf_buckets"
        cmd = [hf_bin, "buckets", "sync", src_uri, str(dest), "--no-delete"]
        for inc in includes:
            cmd.extend(["--include", inc])
        for ex in excludes:
            cmd.extend(["--exclude", ex])
        if dry_run:
            cmd.append("--dry-run")
    elif (hf_repo := _parse_hf_repo_uri(src_uri)) is not None:
        hf_bin = shutil.which("hf")
        if not hf_bin:
            raise SystemExit("ERROR: local `hf` CLI not found (install huggingface_hub >= 1.0)")
        repo_type, repo_id, subpath = hf_repo
        backend = f"hf_{repo_type}"
        cmd = [hf_bin, "download", repo_id, "--repo-type", repo_type, "--local-dir", str(dest)]
        if subpath != ".":
            cmd.extend(["--include", f"{subpath}/*"])
        for inc in includes:
            cmd.extend(["--include", inc])
        for ex in excludes:
            cmd.extend(["--exclude", ex])
        if dry_run:
            cmd.append("--dry-run")
    elif src_uri.startswith("gs://"):
        gcloud_bin = shutil.which("gcloud")
        if not gcloud_bin:
            raise SystemExit("ERROR: local `gcloud` CLI not found for gs:// pull")
        backend = "gcs"
        ex_regex = "|".join(re.escape(p).replace(r"\*\*", ".*").replace(r"\*", "[^/]*") for p in excludes)
        cmd = [gcloud_bin, "storage", "rsync", "-r", f"--exclude=({ex_regex})$", src_uri, str(dest)]
        if dry_run:
            cmd.append("--dry-run")
    elif src_uri.startswith("s3://"):
        rclone_bin = shutil.which("rclone")
        aws_bin = shutil.which("aws")
        if rclone_bin:
            backend = "rclone_s3"
            cmd = [rclone_bin, "copy", src_uri, str(dest)]
            for ex in excludes:
                cmd.extend(["--exclude", ex])
            for inc in includes:
                cmd.extend(["--include", inc])
            if dry_run:
                cmd.append("--dry-run")
        elif aws_bin:
            backend = "aws_s3"
            cmd = [aws_bin, "s3", "sync", src_uri, str(dest)]
            for ex in excludes:
                cmd.extend(["--exclude", ex])
            for inc in includes:
                cmd.extend(["--include", inc])
            if dry_run:
                cmd.append("--dry-run")
        else:
            raise SystemExit("ERROR: neither `rclone` nor `aws` CLI found for s3:// pull")
    else:
        rclone_bin = shutil.which("rclone")
        if not rclone_bin:
            raise SystemExit("ERROR: local `rclone` CLI not found")
        backend = "rclone"
        cmd = [rclone_bin, "copy", src_uri, str(dest)]
        for ex in excludes:
            cmd.extend(["--exclude", ex])
        for inc in includes:
            cmd.extend(["--include", inc])
        if dry_run:
            cmd.append("--dry-run")

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    if r.returncode != 0:
        raise SystemExit(f"ERROR: local pull via `{cmd[0]}` failed (rc={r.returncode}): {err or out}")
    return {
        "backend": backend,
        "command": cmd,
        "output": out[-1500:] if out else "",
    }


def _pull_text_val(obj: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        if k in obj and obj[k] is not None:
            v = obj[k]
            if isinstance(v, (dict, list)):
                s = json.dumps(v, ensure_ascii=False)
            else:
                s = str(v)
            if s.strip():
                return s.strip()
    return ""


def _pull_is_degen(text: str) -> bool:
    s = str(text or "").strip()
    if len(s) < 60:
        return False
    if re.search(r"(.)\1{24,}", s):
        return True
    toks = s.split()
    if len(toks) >= 24:
        grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        if grams and (len(set(grams)) / len(grams)) < 0.25:
            return True
    return False


def _pull_has_nonfinite(val: Any) -> bool:
    if isinstance(val, float):
        return math.isnan(val) or math.isinf(val)
    if isinstance(val, dict):
        return any(_pull_has_nonfinite(v) for v in val.values())
    if isinstance(val, list):
        return any(_pull_has_nonfinite(v) for v in val[:50])
    return False


def _pull_trunc_str(s: Any, limit: int = 160) -> str:
    txt = re.sub(r"\s+", " ", str(s or "")).strip()
    return txt if len(txt) <= limit else (txt[: limit - 1] + "…")


def analyze_local_pull_delta(
    dest: Path,
    prev_state: dict[str, Any] | None,
    *,
    samples_n: int = 3,
    max_scan_rows: int = 5000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare local `dest` against previous `.pull_state.json`, inspect only new delta lines/rows, return `(delta_report, next_state)`."""
    prev_files = (prev_state.get("files") if isinstance(prev_state, dict) else {}) or {}
    prev_count = int((prev_state.get("pull_count") if isinstance(prev_state, dict) else 0) or 0)

    new_files: list[dict[str, Any]] = []
    updated_files: list[dict[str, Any]] = []
    unchanged_count = 0
    total_files = 0
    total_bytes = 0
    delta_bytes = 0
    delta_rows = 0

    structured_rows = 0
    parse_errors = 0
    nonfinite_count = 0
    empty_targets = 0
    degenerate_repeats = 0
    dup_seen: collections.Counter[str] = collections.Counter()
    metric_vals: dict[str, list[float]] = collections.defaultdict(list)
    log_error_samples: list[str] = []
    delta_samples: list[dict[str, str]] = []
    next_files: dict[str, dict[str, Any]] = {}

    if dest.exists():
        all_paths = sorted(p for p in dest.rglob("*") if p.is_file())
    else:
        all_paths = []

    for fp in all_paths:
        rel = fp.relative_to(dest).as_posix()
        name = fp.name
        if name in (_PULL_STATE_FILE, _PULL_DELTA_FILE) or name.endswith(".pull_part"):
            continue
        if any(part.startswith(".hf") or part == "__pycache__" for part in fp.relative_to(dest).parts[:-1]):
            continue
        try:
            st = fp.stat()
        except OSError:
            continue

        cur_sz = int(st.st_size)
        cur_mt = round(float(st.st_mtime), 3)
        total_files += 1
        total_bytes += cur_sz

        prev_rec = prev_files.get(rel) if isinstance(prev_files.get(rel), dict) else None
        prev_sz = int((prev_rec.get("size") if prev_rec else 0) or 0)
        prev_mt = float((prev_rec.get("mtime") if prev_rec else 0.0) or 0.0)
        prev_lines = int((prev_rec.get("lines") if prev_rec else 0) or 0)

        is_new = prev_rec is None
        is_changed = (not is_new) and (cur_sz != prev_sz or abs(cur_mt - prev_mt) > 1.0)
        cur_lines = prev_lines

        ext = fp.suffix.lower()
        file_new_rows = 0
        if (is_new or is_changed) and ext in _PULL_TEXT_EXTS and cur_sz <= 64 * 1024 * 1024:
            try:
                raw_lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                raw_lines = []
            cur_lines = len(raw_lines)
            if not is_new and cur_sz >= prev_sz and 0 < prev_lines <= cur_lines:
                scan_lines = raw_lines[prev_lines:]
            else:
                scan_lines = raw_lines
            if len(scan_lines) > max_scan_rows:
                scan_lines = scan_lines[-max_scan_rows:]
            file_new_rows = len(scan_lines)
            delta_rows += file_new_rows

            if ext == ".jsonl":
                for ln in scan_lines:
                    s = ln.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except Exception:
                        parse_errors += 1
                        continue
                    if not isinstance(obj, dict):
                        continue
                    structured_rows += 1
                    if _pull_has_nonfinite(obj):
                        nonfinite_count += 1
                    ptxt = _pull_text_val(obj, ("prompt", "question", "instruction", "input", "query", "problem"))
                    ttxt = _pull_text_val(obj, ("response", "output", "completion", "answer", "target", "prediction", "solution"))
                    if not ttxt and any(k in obj for k in ("response", "output", "completion", "answer", "target", "prediction")):
                        empty_targets += 1
                    if _pull_is_degen(ttxt):
                        degenerate_repeats += 1
                    sig = f"{ptxt[:120]}||{ttxt[:160]}" if (ptxt or ttxt) else s[:180]
                    dup_seen[sig] += 1
                    for mk, mv in obj.items():
                        kl = str(mk).strip().lower()
                        if kl in _PULL_METRIC_KEYS and isinstance(mv, (int, float)):
                            fv = float(mv)
                            if not (math.isnan(fv) or math.isinf(fv)):
                                metric_vals[kl].append(fv)
                        elif kl in ("correct", "passed", "ok", "success") and isinstance(mv, bool):
                            metric_vals[kl].append(1.0 if mv else 0.0)
                    if samples_n > 0:
                        preview_bits = [f"file={rel}"]
                        if ptxt:
                            preview_bits.append(f"in={_pull_trunc_str(ptxt, 90)}")
                        if ttxt:
                            preview_bits.append(f"out={_pull_trunc_str(ttxt, 110)}")
                        for mk in ("reward", "reward_mean", "score", "correct", "loss"):
                            if mk in obj:
                                preview_bits.append(f"{mk}={obj[mk]!r}")
                        if len(preview_bits) == 1:
                            preview_bits.append(_pull_trunc_str(s, 150))
                        delta_samples.append({"file": rel, "preview": " | ".join(preview_bits)})
            elif ext == ".json":
                try:
                    jobj = json.loads("\n".join(raw_lines))
                    items = jobj if isinstance(jobj, list) else ([jobj] if isinstance(jobj, dict) else [])
                    for it in items[-max_scan_rows:]:
                        if not isinstance(it, dict):
                            continue
                        structured_rows += 1
                        if _pull_has_nonfinite(it):
                            nonfinite_count += 1
                        for mk, mv in it.items():
                            kl = str(mk).strip().lower()
                            if kl in _PULL_METRIC_KEYS and isinstance(mv, (int, float)):
                                fv = float(mv)
                                if not (math.isnan(fv) or math.isinf(fv)):
                                    metric_vals[kl].append(fv)
                        if samples_n > 0:
                            delta_samples.append({"file": rel, "preview": f"file={rel} | {_pull_trunc_str(json.dumps(it, ensure_ascii=False), 160)}"})
                except Exception:
                    parse_errors += 1
            elif ext in (".csv", ".tsv"):
                sep = "\t" if ext == ".tsv" else ","
                nonempty = [ln for ln in scan_lines if ln.strip()]
                if not is_new:
                    file_new_rows = len(nonempty)
                elif nonempty:
                    file_new_rows = max(0, len(nonempty) - 1)
                if ext == ".csv" and scan_lines and samples_n > 0:
                    delta_samples.append({"file": rel, "preview": f"file={rel} | {_pull_trunc_str(scan_lines[-1], 160)}"})
                del sep
            else:
                for ln in scan_lines:
                    if re.search(r"(CUDA out of memory|OutOfMemoryError|RuntimeError:|Traceback \(most recent call last\)|NaN|inf\b)", ln, re.I):
                        if len(log_error_samples) < 5:
                            log_error_samples.append(f"{rel}: {_pull_trunc_str(ln, 150)}")

        next_files[rel] = {"size": cur_sz, "mtime": cur_mt, "lines": cur_lines}
        if is_new:
            delta_bytes += cur_sz
            new_files.append({"path": rel, "bytes": cur_sz, "new_rows": file_new_rows})
        elif is_changed:
            diff_b = max(0, cur_sz - prev_sz)
            delta_bytes += diff_b
            updated_files.append({"path": rel, "prev_bytes": prev_sz, "bytes": cur_sz, "delta_bytes": diff_b, "new_rows": file_new_rows})
        else:
            unchanged_count += 1

    metric_summary: dict[str, dict[str, Any]] = {}
    for mk, vals in sorted(metric_vals.items()):
        if not vals:
            continue
        zeros = sum(1 for v in vals if abs(v) < 1e-12)
        metric_summary[mk] = {
            "count": len(vals),
            "min": round(min(vals), 4),
            "mean": round(sum(vals) / len(vals), 4),
            "max": round(max(vals), 4),
            "last": round(vals[-1], 4),
            "zero_rate": round(zeros / len(vals), 4),
        }

    dup_extra = sum(max(0, c - 1) for c in dup_seen.values())
    kept_samples = delta_samples[-samples_n:] if samples_n > 0 else []

    delta_report = {
        "pull_count": prev_count + 1,
        "new_files": new_files,
        "updated_files": updated_files,
        "unchanged_files": unchanged_count,
        "total_files": total_files,
        "total_bytes": total_bytes,
        "delta_bytes": delta_bytes,
        "delta_rows": delta_rows,
        "structured_rows": structured_rows,
        "parse_errors": parse_errors,
        "nonfinite_count": nonfinite_count,
        "empty_target_count": empty_targets,
        "degenerate_repeat_count": degenerate_repeats,
        "exact_duplicate_rate": round(dup_extra / structured_rows, 4) if structured_rows >= 2 else 0.0,
        "metric_summary": metric_summary,
        "log_error_samples": log_error_samples,
        "samples": kept_samples,
    }
    next_state = {
        "version": 1,
        "last_pull_at": round(time.time(), 3),
        "pull_count": prev_count + 1,
        "files": next_files,
    }
    return delta_report, next_state


def evaluate_pull_report(report: dict[str, Any]) -> dict[str, Any]:
    """Evaluate local pulled incremental data quality & freshness -> `(ok|warn|abort)`."""
    findings: list[dict[str, str]] = []

    def add(sev: str, code: str, msg: str) -> None:
        findings.append({"severity": sev, "code": code, "message": msg})

    fresh = report.get("sync_freshness") if isinstance(report.get("sync_freshness"), dict) else {}
    if fresh.get("alive") and fresh.get("sync_ok") is False and fresh.get("detail"):
        add("warn", "remote_sync_error", f"remote watch-sync reported error: {fresh['detail']}")
    age_min = fresh.get("sync_age_min")
    if fresh.get("alive") and isinstance(age_min, (int, float)) and age_min > 35.0:
        add("warn", "remote_sync_stale", f"remote last_ok sync is {age_min:.0f}m old (>35m) — pull may lag live VM")

    delta = report.get("delta") if isinstance(report.get("delta"), dict) else {}
    n_new = len(delta.get("new_files") or [])
    n_upd = len(delta.get("updated_files") or [])
    pull_cnt = int(delta.get("pull_count") or 1)
    tot_files = int(delta.get("total_files") or 0)

    if tot_files == 0 and not report.get("dry_run"):
        add("warn", "empty_pull", "no files landed in local destination")
    elif pull_cnt > 1 and n_new == 0 and n_upd == 0 and not report.get("dry_run"):
        add("warn", "no_new_incremental_data", "0 new/updated files since previous pull — check if job or watch-sync stalled")

    srows = int(delta.get("structured_rows") or 0)
    perr = int(delta.get("parse_errors") or 0)
    if perr > 0:
        prate = perr / max(1, srows + perr)
        add("abort" if (srows + perr >= 5 and prate >= 0.05) else "warn", "delta_parse_errors", f"{perr} malformed JSON/JSONL row(s) in incremental data")

    nf = int(delta.get("nonfinite_count") or 0)
    if nf > 0:
        add("abort", "delta_nonfinite", f"{nf} NaN/Inf value(s) in newly pulled rows")

    degen = int(delta.get("degenerate_repeat_count") or 0)
    if degen > 0 and srows > 0:
        dr = degen / srows
        add("abort" if (srows >= 5 and dr >= 0.20) else "warn", "delta_degenerate_repeat", f"{degen}/{srows} new rows show degenerate repetition")

    empty_t = int(delta.get("empty_target_count") or 0)
    if empty_t > 0 and srows > 0:
        er = empty_t / srows
        add("abort" if (srows >= 5 and er >= 0.25) else "warn", "delta_empty_targets", f"{empty_t}/{srows} new rows have empty outputs/responses")

    dup_r = float(delta.get("exact_duplicate_rate") or 0.0)
    if srows >= 10 and dup_r >= 0.50:
        add("warn", "delta_high_duplicates", f"{dup_r * 100:.0f}% exact duplicate rows in incremental batch")

    msum = delta.get("metric_summary") if isinstance(delta.get("metric_summary"), dict) else {}
    for rk in ("reward", "reward_mean", "score", "acc", "accuracy", "correct"):
        minfo = msum.get(rk)
        if isinstance(minfo, dict) and int(minfo.get("count") or 0) >= 10 and float(minfo.get("zero_rate") or 0.0) >= 1.0:
            add("abort", "delta_zero_reward", f"{rk}=0 across all {minfo['count']} new rows (verifier or data broken)")
            break

    lerrs = delta.get("log_error_samples") or []
    if lerrs:
        add("warn", "delta_log_errors", f"new error line(s) in pulled logs: {lerrs[0]}")

    an = report.get("analyze") if isinstance(report.get("analyze"), dict) else {}
    if an.get("ran") and int(an.get("returncode") or 0) != 0:
        add("abort", "analyze_cmd_failed", f"local analyzer exited rc={an.get('returncode')}: {_pull_trunc_str(an.get('stderr') or an.get('stdout') or '', 120)}")

    sevs = {f["severity"] for f in findings}
    if "abort" in sevs:
        health, rec = "abort", "ABORT_OR_FIX"
    elif "warn" in sevs:
        health, rec = "warn", "INSPECT"
    else:
        health, rec = "ok", "KEEP"

    bits: list[str] = [f"+{n_new}new/{n_upd}upd ({int(delta.get('delta_bytes') or 0) / 1024:.1f}KiB)"]
    if delta.get("delta_rows"):
        bits.append(f"+{delta['delta_rows']}rows")
    for mk in ("reward", "reward_mean", "score", "acc", "accuracy", "loss"):
        if mk in msum:
            bits.append(f"{mk}={msum[mk]['mean']:.3g}")
            break
    if findings:
        bits.append("; ".join(f["message"] for f in findings[:2]))

    return {
        "health": health,
        "recommended_decision": rec,
        "findings": findings,
        "summary": " | ".join(bits)[:180],
    }


def format_pull_report(report: dict[str, Any], evaluation: dict[str, Any]) -> str:
    health = str(evaluation.get("health") or "ok").upper()
    delta = report.get("delta") if isinstance(report.get("delta"), dict) else {}
    n_new = delta.get("new_files") or []
    n_upd = delta.get("updated_files") or []
    header = (
        f"PULL [{health}] mode={report.get('mode')} src={report.get('source')} -> {report.get('dest')} | "
        f"+{len(n_new)} new, {len(n_upd)} updated (+{int(delta.get('delta_bytes') or 0) / 1024:.1f} KiB, "
        f"+{int(delta.get('delta_rows') or 0)} rows, total={delta.get('total_files', 0)} files)"
    )
    lines = [header]
    if n_new or n_upd:
        changed = [f"+{f['path']} ({f['new_rows']}r)" for f in n_new[:6]] + [
            f"~{f['path']} (+{f['new_rows']}r)" for f in n_upd[:6]
        ]
        lines.append("Changed: " + ", ".join(changed))
    msum = delta.get("metric_summary") if isinstance(delta.get("metric_summary"), dict) else {}
    if msum:
        mb = [
            f"{k}: mean={v['mean']:.4g} [{v['min']:.4g}..{v['max']:.4g}] (n={v['count']}, z={v['zero_rate']*100:.0f}%)"
            for k, v in list(msum.items())[:6]
        ]
        lines.append("Delta metrics: " + " | ".join(mb))
    for sm in (delta.get("samples") or [])[:3]:
        lines.append("Sample: " + sm.get("preview", ""))
    an = report.get("analyze") if isinstance(report.get("analyze"), dict) else {}
    if an.get("ran"):
        lines.append(f"Analyze rc={an.get('returncode')}: {_pull_trunc_str(an.get('stdout') or an.get('stderr') or '(no output)', 240)}")
    for f in evaluation.get("findings") or []:
        lines.append(f"[{f['severity'].upper()}] ({f['code']}) {f['message']}")
    return "\n".join(lines)


def cmd_pull(args: argparse.Namespace) -> int:
    """Pull incremental experiment outputs locally (0-CU cloud store or VM proxy) and run real delta measurements."""
    sess = (args.session or "").strip()
    if sess:
        sess = _check_session_owner(sess, allow_team=bool(getattr(args, "allow_team", False)))
    mode, resolved_src, task_id, acct, sync_entry, fallback_note = _resolve_pull_source(
        session=sess,
        src=str(args.src or ""),
        from_vm=bool(getattr(args, "from_vm", False)),
        account=str(getattr(args, "account", "") or ""),
    )

    dest_raw = (args.dest or "").strip()
    if not dest_raw:
        label = re.sub(r"[^A-Za-z0-9_.-]+", "_", (task_id or sess or "default").strip()) or "default"
        dest_raw = f"./local_results/{label}"
    dest = Path(dest_raw).expanduser().resolve()

    probe_dir = dest if dest.exists() else dest.parent
    probe_dir.mkdir(parents=True, exist_ok=True)
    min_free_gb = max(0.0, float(args.min_free_gb))
    if min_free_gb > 0:
        du = shutil.disk_usage(probe_dir)
        free_gb = du.free / (1024**3)
        if free_gb < min_free_gb:
            print(f"ERROR: local disk free {free_gb:.1f} GiB < --min-free-gb {min_free_gb:g} GiB at {dest}", file=sys.stderr)
            return 2

    if getattr(args, "flush", False) and mode == "cloud" and sess:
        sync_meta = sync_entry.get("sync") if isinstance(sync_entry.get("sync"), dict) else {}
        vm_src = str(sync_meta.get("src") or "").strip()
        if vm_src:
            f_rc, f_msg = _start_watch_sync(
                sess=sess,
                src=vm_src,
                dst=resolved_src,
                every_min=15.0,
                remote_dir=f"/content/{task_id or sess}",
                once=True,
                account=acct,
                retry_delay=float(args.retry_delay),
            )
            if f_rc != 0:
                print(f"WARNING: --flush remote watch-sync failed: {f_msg}", file=sys.stderr)

    state_file = dest / _PULL_STATE_FILE
    prev_state: dict[str, Any] = {}
    if state_file.is_file():
        try:
            loaded_st = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(loaded_st, dict):
                prev_state = loaded_st
        except Exception:
            prev_state = {}

    dest.mkdir(parents=True, exist_ok=True)
    excludes: list[str] = list(DEFAULT_PULL_NOISE_EXCLUDES)
    if not bool(getattr(args, "include_weights", False)):
        excludes.extend(DEFAULT_PULL_WEIGHT_EXCLUDES)
    excludes.extend(e.strip() for e in (getattr(args, "exclude", None) or []) if e.strip())
    includes = tuple(i.strip() for i in (getattr(args, "include", None) or []) if i.strip())

    if mode == "vm_proxy":
        transfer = _pull_from_vm_proxy(
            sess,
            resolved_src,
            dest,
            tuple(excludes),
            includes,
            account=acct,
            dry_run=bool(args.dry_run),
        )
    else:
        transfer = _pull_from_cloud_uri(
            resolved_src,
            dest,
            tuple(excludes),
            includes,
            dry_run=bool(args.dry_run),
            timeout=float(args.timeout),
        )

    if args.dry_run:
        delta, next_state = (
            {
                "pull_count": int(prev_state.get("pull_count") or 0),
                "new_files": [],
                "updated_files": [],
                "unchanged_files": 0,
                "total_files": 0,
                "total_bytes": 0,
                "delta_bytes": 0,
                "delta_rows": 0,
                "structured_rows": 0,
                "parse_errors": 0,
                "nonfinite_count": 0,
                "empty_target_count": 0,
                "degenerate_repeat_count": 0,
                "exact_duplicate_rate": 0.0,
                "metric_summary": {},
                "log_error_samples": [],
                "samples": [],
            },
            prev_state,
        )
    else:
        delta, next_state = analyze_local_pull_delta(
            dest,
            prev_state,
            samples_n=max(0, int(args.samples)),
            max_scan_rows=max(100, int(args.max_scan_rows)),
        )
        delta_path = dest / _PULL_DELTA_FILE
        delta_path.write_text(json.dumps(delta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        state_tmp = dest / f"{_PULL_STATE_FILE}.tmp.{os.getpid()}"
        state_tmp.write_text(json.dumps(next_state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(state_tmp, state_file)

    analyze_info: dict[str, Any] = {"ran": False, "returncode": 0, "stdout": "", "stderr": ""}
    analyze_cmd = str(getattr(args, "analyze_cmd", "") or "").strip()
    if analyze_cmd and not args.dry_run:
        a_env = dict(os.environ)
        a_env["COLAB_PULL_DEST"] = str(dest)
        a_env["COLAB_PULL_SESSION"] = sess
        a_env["COLAB_PULL_TASK"] = task_id or sess
        a_env["COLAB_PULL_DELTA_JSON"] = str(dest / _PULL_DELTA_FILE)
        a_env["COLAB_PULL_NEW_FILES"] = "\n".join(
            [f["path"] for f in delta.get("new_files") or []] + [f["path"] for f in delta.get("updated_files") or []]
        )
        ar = subprocess.run(analyze_cmd, shell=True, cwd=str(dest), env=a_env, capture_output=True, text=True, timeout=float(args.timeout))
        analyze_info = {
            "ran": True,
            "cmd": analyze_cmd,
            "returncode": ar.returncode,
            "stdout": (ar.stdout or "").strip()[-2000:],
            "stderr": (ar.stderr or "").strip()[-1000:],
        }

    sync_meta = sync_entry.get("sync") if isinstance(sync_entry.get("sync"), dict) else {}
    ok_ts = float(sync_meta.get("last_ok_at") or 0.0)
    sync_freshness = {
        "alive": bool(sync_entry.get("alive")),
        "sync_ok": (sync_meta.get("status") == "ok") if sync_meta.get("status") else None,
        "sync_age_min": round((time.time() - ok_ts) / 60.0, 1) if ok_ts > 0 else None,
        "detail": str(sync_meta.get("detail") or ""),
    }

    report = {
        "utc_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "session": sess,
        "task": task_id,
        "mode": mode,
        "source": resolved_src,
        "dest": str(dest),
        "dry_run": bool(args.dry_run),
        "note": fallback_note,
        "sync_freshness": sync_freshness,
        "transfer": transfer,
        "delta": delta,
        "analyze": analyze_info,
    }
    evaluation = evaluate_pull_report(report)

    if getattr(args, "update_board", False) and (task_id or sess):
        try:
            cb.update_task_health(
                task_id or sess,
                health=evaluation["health"],
                health_note=f"pull: {evaluation['summary']}",
                session=sess,
            )
        except Exception:
            pass

    if getattr(args, "json", False):
        print(json.dumps({"report": report, "evaluation": evaluation}, ensure_ascii=False, indent=2))
    else:
        if fallback_note:
            print(f"NOTE: {fallback_note}", file=sys.stderr)
        print(format_pull_report(report, evaluation))
        if args.dry_run and transfer.get("output"):
            print(transfer["output"])
    return 0 if evaluation["health"] != "abort" else 1


# ---------------------------------------------------------------------------
# Experiment Patrol Probe (`inspect`): metrics + artifact data sanity + early-stop
# ---------------------------------------------------------------------------

INSPECT_JSON_MARKER = "INSPECT_JSON:"


def _build_inspect_probe_script(
    *,
    remote_dir: str,
    log_path: str = "",
    artifact_globs: list[str] | None = None,
    spec_path: str = "",
    samples: int = 3,
    tail_lines: int = 30,
    extra_metric_keys: list[str] | None = None,
    gpu_samples: int = 5,
) -> str:
    """Build a self-contained stdlib-only remote Python probe for `colab-sync inspect`."""
    cfg = {
        "remote_dir": remote_dir,
        "log_path": log_path,
        "artifact_globs": list(artifact_globs or []),
        "spec_path": spec_path,
        "samples": max(0, min(10, int(samples))),
        "tail_lines": max(5, min(200, int(tail_lines))),
        "extra_metric_keys": list(extra_metric_keys or []),
        "gpu_samples": max(1, min(10, int(gpu_samples))),
        "marker": INSPECT_JSON_MARKER,
    }
    cfg_json = json.dumps(cfg, ensure_ascii=False)
    return f"""import csv, datetime, glob, json, math, os, re, shutil, subprocess, time
from pathlib import Path

CFG = json.loads({cfg_json!r})
NOW = time.time()
REMOTE_DIR = Path(CFG["remote_dir"])
if not REMOTE_DIR.exists():
    REMOTE_DIR = Path("/content")

def _run(cmd, timeout=10):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout or "", r.stderr or ""
    except Exception as exc:
        return -1, "", str(exc)

def _safe_float(v):
    try:
        f = float(v)
        return f
    except Exception:
        return None

def _is_nonfinite(v):
    return isinstance(v, float) and (math.isnan(v) or math.isinf(v))

def _trunc(s, n=160):
    s = re.sub(r"\\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else (s[: n - 1] + "…")

# 1. On-machine multi-second GPU telemetry (5x1s median; never fooled by 1s spike or panel cache)
def _med_num(xs):
    vals = [x for x in xs if x is not None]
    if not vals:
        return None
    vals.sort()
    return vals[len(vals) // 2]

gpu_sample_target = max(1, int(CFG.get("gpu_samples", 5)))
gpu_frames = []
for si in range(gpu_sample_target):
    rc, out, _ = _run([
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,temperature.gpu",
        "--format=csv,noheader,nounits",
    ])
    if rc != 0:
        break
    frame = []
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 8:
            frame.append({{
                "name": parts[0],
                "util_pct": _safe_float(parts[1]),
                "mem_util_pct": _safe_float(parts[2]),
                "vram_used_mib": _safe_float(parts[3]),
                "vram_total_mib": _safe_float(parts[4]),
                "power_w": _safe_float(parts[5]),
                "power_limit_w": _safe_float(parts[6]),
                "temp_c": _safe_float(parts[7]),
            }})
    if not frame:
        break
    gpu_frames.append(frame)
    if si + 1 < gpu_sample_target:
        time.sleep(1.0)

gpus = []
if gpu_frames:
    n_gpus = len(gpu_frames[0])
    n_samp = len(gpu_frames)
    for gi in range(n_gpus):
        g_hist = [fr[gi] for fr in gpu_frames if gi < len(fr)]
        utils = [x["util_pct"] for x in g_hist if x["util_pct"] is not None]
        mutils = [x["mem_util_pct"] for x in g_hist if x["mem_util_pct"] is not None]
        pws = [x["power_w"] for x in g_hist if x["power_w"] is not None]
        plim = _med_num([x["power_limit_w"] for x in g_hist])
        pw_med = _med_num(pws)
        pw_pct = round(pw_med / plim * 100.0, 1) if (pw_med is not None and plim and plim > 0) else None
        gpus.append({{
            "name": g_hist[0]["name"],
            "samples_n": n_samp,
            "util_pct": _med_num(utils),
            "util_min": min(utils) if utils else None,
            "util_max": max(utils) if utils else None,
            "mem_util_pct": _med_num(mutils),
            "vram_used_mib": _med_num([x["vram_used_mib"] for x in g_hist]),
            "vram_total_mib": _med_num([x["vram_total_mib"] for x in g_hist]),
            "power_w": pw_med,
            "power_limit_w": plim,
            "power_pct": pw_pct,
            "power_min": min(pws) if pws else None,
            "power_max": max(pws) if pws else None,
            "temp_c": _med_num([x["temp_c"] for x in g_hist]),
        }})

# 2. Top processes & execution provenance (full cmdlines + CLI flags + git SHA)
procs = []
job_cmdlines = []
cli_args = {{}}

def _parse_cli_scalar(v):
    s = str(v).strip().strip("'\\\"")
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    fv = _safe_float(s)
    if fv is not None:
        return int(fv) if float(int(fv)) == fv and "." not in s and "e" not in low else fv
    return s

def _extract_cli_args(cmd_str):
    import shlex as _shlex
    try:
        toks = _shlex.split(cmd_str)
    except Exception:
        toks = cmd_str.split()
    out = {{}}
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("--") and len(t) > 2:
            body = t[2:]
            if "=" in body:
                k, v = body.split("=", 1)
                nk = k.strip().lower().replace("-", "_")
                if nk:
                    out[nk] = _parse_cli_scalar(v)
            elif body.startswith("no-") or body.startswith("no_"):
                nk = body[3:].strip().lower().replace("-", "_")
                if nk:
                    out[nk] = False
                out[body.strip().lower().replace("-", "_")] = True
            else:
                nk = body.strip().lower().replace("-", "_")
                if i + 1 < len(toks) and not toks[i + 1].startswith("-"):
                    out[nk] = _parse_cli_scalar(toks[i + 1])
                    i += 1
                else:
                    out[nk] = True
        elif len(t) == 2 and t.startswith("-") and t[1].isalpha():
            nk = t[1].lower()
            if i + 1 < len(toks) and not toks[i + 1].startswith("-"):
                out[nk] = _parse_cli_scalar(toks[i + 1])
                i += 1
        i += 1
    return out

rc, out, _ = _run(["ps", "-eo", "pid,pcpu,pmem,etime,args", "--sort=-pcpu"])
if rc == 0:
    for ln in out.splitlines()[1:]:
        if "INSPECT_JSON:" in ln or "ps -eo pid,pcpu" in ln:
            continue
        if len(procs) < 8:
            procs.append(_trunc(ln, 140))
        low_ln = ln.lower()
        if any(skip in low_ln for skip in ("watch_sync", "sshd", "jupyter-server", "colab-cli", "tail -f")):
            continue
        parts = ln.strip().split(None, 4)
        if len(parts) == 5:
            cmd_full = parts[4].strip()
            if any(tok in cmd_full.lower() for tok in ("python", "bash", "sh ", "torchrun", "accelerate", "vllm", "sglang", "uv ")):
                if len(job_cmdlines) < 4:
                    job_cmdlines.append({{"pid": parts[0], "pcpu": _safe_float(parts[1]), "etime": parts[3], "cmd": _trunc(cmd_full, 500)}})
                    for ck, cv in _extract_cli_args(cmd_full).items():
                        cli_args.setdefault(ck, cv)

git_info = {{}}
rc_g, out_g, _ = _run(["git", "-C", str(REMOTE_DIR), "rev-parse", "--short", "HEAD"], timeout=3)
if rc_g == 0 and out_g.strip():
    git_info["head"] = out_g.strip()
    rc_s, out_s, _ = _run(["git", "-C", str(REMOTE_DIR), "status", "--porcelain"], timeout=3)
    if rc_s == 0:
        git_info["dirty_files"] = len([x for x in out_s.splitlines() if x.strip()])

# 2b. Active-process on-machine environment & fast-kernel probe (/proc/<pid>/exe & non-secret tuning env)
SECRET_ENV_SUBS = ("TOKEN", "KEY", "SECRET", "PASS", "AUTH", "COOKIE", "CRED", "PRIVATE", "WEBHOOK", "URL")
TUNING_ENV_SUBS = (
    "CUDA", "TORCH", "TRITON", "SGLANG", "VLLM", "NCCL", "OMP_", "HF_HOME",
    "HWC_", "MAX_TOKENS", "BATCH", "CONCURRENCY", "WORKERS", "ATTN", "FLASH",
    "COMPILE", "MEM", "DTYPE", "PRECISION", "PYTORCH", "TOKENIZERS", "FLAGS",
)
KERNEL_PKGS = ("torch", "triton", "flash_attn", "causal_conv1d", "fla", "xformers", "bitsandbytes", "sglang", "vllm")
runtime_env = {{"python": "", "installed_kernels": [], "missing_kernels": [], "tuning_env": {{}}, "job_pcpu": None}}
target_job = None
for jc in job_cmdlines:
    if "python" in str(jc.get("cmd") or "").lower():
        target_job = jc
        break
if target_job is None and job_cmdlines:
    target_job = job_cmdlines[0]
if target_job:
    runtime_env["job_pcpu"] = target_job.get("pcpu")
    tpid = str(target_job.get("pid") or "").strip()
    py_exe = ""
    if tpid.isdigit():
        proc_exe = Path(f"/proc/{{tpid}}/exe")
        try:
            if proc_exe.exists():
                py_exe = os.path.realpath(str(proc_exe))
        except Exception:
            pass
        proc_env = Path(f"/proc/{{tpid}}/environ")
        try:
            if proc_env.is_file():
                raw_env = proc_env.read_bytes().split(b"\\x00")
                for item in raw_env:
                    if b"=" not in item:
                        continue
                    ek_b, ev_b = item.split(b"=", 1)
                    ek = ek_b.decode("utf-8", errors="ignore").strip()
                    ev = ev_b.decode("utf-8", errors="ignore").strip()
                    eku = ek.upper()
                    if not ek or any(sec in eku for sec in SECRET_ENV_SUBS):
                        continue
                    if any(tk in eku for tk in TUNING_ENV_SUBS):
                        if len(runtime_env["tuning_env"]) < 24:
                            runtime_env["tuning_env"][ek] = _trunc(ev, 100)
        except Exception:
            pass
    if not py_exe:
        cmd0 = str(target_job.get("cmd") or "").split()
        if cmd0 and "python" in os.path.basename(cmd0[0]).lower() and os.path.exists(cmd0[0]):
            py_exe = cmd0[0]
    if py_exe and "python" in os.path.basename(py_exe).lower():
        runtime_env["python"] = py_exe
        kcheck_code = (
            "import importlib.util, json; "
            f"pkgs={{list(KERNEL_PKGS)!r}}; "
            "print(json.dumps([p for p in pkgs if importlib.util.find_spec(p) is not None]))"
        )
        rc_k, out_k, _ = _run([py_exe, "-c", kcheck_code], timeout=4)
        if rc_k == 0 and out_k.strip():
            try:
                inst = json.loads(out_k.strip().splitlines()[-1])
                if isinstance(inst, list):
                    runtime_env["installed_kernels"] = inst
                    runtime_env["missing_kernels"] = [p for p in KERNEL_PKGS if p not in inst]
            except Exception:
                pass

provenance = {{
    "job_cmdlines": job_cmdlines,
    "cli_args": cli_args,
    "git": git_info,
    "runtime_env": runtime_env,
}}

# 3. Disk usage
disk = {{}}
try:
    du = shutil.disk_usage("/content" if os.path.exists("/content") else str(REMOTE_DIR))
    disk = {{
        "total_gb": round(du.total / (1024 ** 3), 2),
        "used_gb": round(du.used / (1024 ** 3), 2),
        "free_gb": round(du.free / (1024 ** 3), 2),
        "used_pct": round(du.used / du.total * 100.0, 1) if du.total else 0.0,
    }}
except Exception:
    pass

# 4. Off-machine RPO (last_sync.json)
def _parse_ts_any(v):
    if isinstance(v, (int, float)) and v > 0:
        return float(v)
    if isinstance(v, str) and v.strip():
        s = v.strip()
        fv = _safe_float(s)
        if fv is not None and fv > 0:
            return fv
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.datetime.fromisoformat(s).timestamp()
        except Exception:
            return 0.0
    return 0.0

sync_info = {{"found": False}}
sync_cands = [REMOTE_DIR / "last_sync.json", REMOTE_DIR / "logs" / "last_sync.json", Path("/content/last_sync.json")]
for sp in sync_cands:
    if sp.is_file():
        try:
            d = json.loads(sp.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(d, dict):
                ok_raw = d.get("ok")
                rc_val = int(d.get("rc")) if d.get("rc") is not None else (0 if ok_raw else 1)
                ok_flag = bool(ok_raw) if "ok" in d else (rc_val == 0)
                att_utc = str(d.get("last_attempt_utc") or d.get("utc") or d.get("timestamp") or "").strip()
                ts_ep = _parse_ts_any(d.get("ts"))
                att_ep = _parse_ts_any(att_utc) or ts_ep
                ok_ep = _parse_ts_any(d.get("last_ok_epoch")) or _parse_ts_any(d.get("last_ok_utc"))
                if ok_flag and ok_ep <= 0:
                    ok_ep = ts_ep or att_ep
                ok_utc = str(d.get("last_ok_utc") or "").strip()
                if not ok_utc and ok_ep > 0:
                    ok_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ok_ep))
                if not att_utc and att_ep > 0:
                    att_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(att_ep))
                rpo_min = round(max(0.0, (NOW - ok_ep) / 60.0), 1) if ok_ep > 0 else None
                detail_s = str(d.get("detail") or d.get("error") or "").strip()
                if not detail_s and d.get("stage"):
                    detail_s = f"stage={{d.get('stage')}}"
                sync_info = {{
                    "found": True,
                    "path": str(sp),
                    "ok": ok_flag,
                    "rc": rc_val,
                    "cycle": int(d.get("cycle") or 0),
                    "elapsed_sec": int(d.get("elapsed_sec") or 0),
                    "last_attempt_epoch": att_ep,
                    "last_attempt_utc": att_utc,
                    "last_ok_epoch": ok_ep,
                    "last_ok_utc": ok_utc,
                    "rpo_min": rpo_min,
                    "src": str(d.get("src") or ""),
                    "dst": str(d.get("dst") or ""),
                    "detail": _trunc(detail_s, 120),
                    "every_min": float(_safe_float(d.get("every_min")) or 0.0),
                    "final": bool(d.get("final", False)),
                    "error": _trunc(d.get("error") or "", 140),
                }}
                break
        except Exception as exc:
            sync_info = {{"found": True, "path": str(sp), "ok": False, "rc": 1, "error": f"invalid json: {{exc}}"}}
            break

# 5. Optional patrol_spec.json
spec = {{}}
spec_candidates = []
if CFG["spec_path"]:
    spec_candidates.append(Path(CFG["spec_path"]))
spec_candidates.append(REMOTE_DIR / "patrol_spec.json")
for sp in spec_candidates:
    if sp.is_file():
        try:
            loaded = json.loads(sp.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(loaded, dict):
                spec = loaded
                spec["_loaded_from"] = str(sp)
                break
        except Exception:
            pass

# 5b. Optional data_audit.json (pre-flight dataset gate record)
data_audit = {{"found": False}}
for ap_cand in (REMOTE_DIR / "data_audit.json", REMOTE_DIR / "logs" / "data_audit.json"):
    if ap_cand.is_file():
        try:
            ao = json.loads(ap_cand.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(ao, dict):
                ev = ao.get("evaluation") if isinstance(ao.get("evaluation"), dict) else ao
                rep = ao.get("report") if isinstance(ao.get("report"), dict) else ao
                tk_c = rep.get("tokenizer_check") if isinstance(rep.get("tokenizer_check"), dict) else {{}}
                ftl = tk_c.get("full_tok_len") if isinstance(tk_c.get("full_tok_len"), dict) else {{}}
                gl_c = rep.get("group_len") if isinstance(rep.get("group_len"), dict) else {{}}
                data_audit = {{
                    "found": True,
                    "path": str(ap_cand),
                    "verdict": str(ev.get("verdict") or "unknown").lower(),
                    "summary": _trunc(ev.get("summary") or "", 120),
                    "rows_checked": int(rep.get("rows_checked") or 0),
                    "tok_len_p95": int(ftl.get("p95") or 0),
                    "group_field": str(gl_c.get("field") or ""),
                    "group_length_ratio": float(gl_c.get("max_mean_ratio") or 0.0),
                    "fail_count": sum(1 for f in (ev.get("findings") or []) if isinstance(f, dict) and f.get("severity") == "fail"),
                    "warn_count": sum(1 for f in (ev.get("findings") or []) if isinstance(f, dict) and f.get("severity") == "warn"),
                }}
                break
        except Exception as exc:
            data_audit = {{"found": True, "path": str(ap_cand), "verdict": "fail", "summary": f"invalid json: {{exc}}"}}
            break

# 5c. Experiment setup & training config audit (catches silent fp16/no-eval/packing/lr/seq-len flaws)
SETUP_KEYS = {{
    "learning_rate", "lr", "fp16", "bf16", "packing", "completion_only_loss", "assistant_only_loss",
    "eval_strategy", "evaluation_strategy", "do_eval", "max_grad_norm", "warmup_ratio", "warmup_steps",
    "per_device_train_batch_size", "gradient_accumulation_steps", "num_train_epochs", "max_steps",
    "max_seq_length", "max_length", "max_prompt_length", "max_completion_length",
    "lora_r", "r", "lora_alpha", "target_modules", "seed", "pad_token_id", "eos_token_id",
}}
SETUP_FILENAMES = (
    "training_args.json", "train_config.json", "run_config.json", "args.json",
    "adapter_config.json", "trainer_state.json", "config.yaml", "hparams.yaml", "train_config.yaml",
)
setup_cfg = {{"found": False, "files": [], "values": {{}}, "all_values": {{}}}}

def _parse_simple_yaml(text):
    out = {{}}
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, v = s.split(":", 1)
        k = k.strip().strip("'\\\"")
        v = v.split("#", 1)[0].strip().strip("'\\\"")
        if not k or not v:
            continue
        low = v.lower()
        if low == "true":
            out[k] = True
        elif low == "false":
            out[k] = False
        elif low in ("null", "none", "~"):
            out[k] = None
        else:
            fv = _safe_float(v)
            out[k] = fv if fv is not None else v
    return out

def _collect_setup_dict(obj, depth=0, overwrite=False):
    if depth > 2 or not isinstance(obj, dict):
        return
    for k, v in obj.items():
        lk = str(k).lower()
        nk = lk.replace("-", "_")
        if not isinstance(v, (dict, list)):
            if (overwrite or nk not in setup_cfg["all_values"]) and len(setup_cfg["all_values"]) < 120:
                setup_cfg["all_values"][nk] = v
        if lk in SETUP_KEYS and (overwrite or lk not in setup_cfg["values"]) and not isinstance(v, dict):
            setup_cfg["values"][lk] = v
        elif isinstance(v, dict):
            _collect_setup_dict(v, depth + 1, overwrite=overwrite)

cfg_cands = []
for fn in SETUP_FILENAMES:
    for base in (REMOTE_DIR, REMOTE_DIR / "runs", REMOTE_DIR / "outputs", REMOTE_DIR / "configs"):
        p = base / fn
        if p.is_file():
            cfg_cands.append(p)
for sub_pat in ("runs/*/training_args.json", "runs/*/run_config.json", "runs/*/adapter_config.json", "outputs/*/training_args.json"):
    for m in sorted(REMOTE_DIR.glob(sub_pat)):
        if m.is_file() and m not in cfg_cands:
            cfg_cands.append(m)
cfg_cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
for cp in cfg_cands[:6]:
    try:
        raw_c = cp.read_text(encoding="utf-8", errors="ignore")
        if cp.suffix.lower() in (".yaml", ".yml"):
            parsed_c = _parse_simple_yaml(raw_c)
        else:
            parsed_c = json.loads(raw_c)
        if isinstance(parsed_c, dict):
            before_n = len(setup_cfg["values"]) + len(setup_cfg["all_values"])
            _collect_setup_dict(parsed_c)
            if (len(setup_cfg["values"]) + len(setup_cfg["all_values"])) > before_n:
                setup_cfg["files"].append(str(cp))
    except Exception:
        pass
if setup_cfg["values"] or setup_cfg["all_values"]:
    setup_cfg["found"] = True

# 6. Locate & parse log file
def _find_log():
    if CFG["log_path"]:
        p = Path(CFG["log_path"])
        if not p.is_absolute():
            p = REMOTE_DIR / p
        return p if p.is_file() else None
    preferred = [
        REMOTE_DIR / "run.log",
        REMOTE_DIR / "train.log",
        Path("/content/run.log"),
    ]
    cands = [p for p in preferred if p.is_file()]
    if not cands:
        skip_names = {{"watch_sync.log", "sync_vm.log", "prestage.log"}}
        for pat in ("*.log", "logs/*.log", "runs/*.log", "runs/*/*.log"):
            for m in REMOTE_DIR.glob(pat):
                if m.is_file() and m.name not in skip_names:
                    cands.append(m)
    if not cands:
        return None
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]

CORE_METRICS = {{
    "loss", "train_loss", "eval_loss", "val_loss", "grad_norm", "lr", "learning_rate",
    "reward", "reward_mean", "reward_std", "frac_reward_zero_std", "reward_zero_std_frac",
    "kl", "kl_div", "kl_penalty", "clipfrac", "clip_ratio", "clipped_ratio", "completions_clipped_ratio",
    "entropy", "policy_entropy", "resp_len", "response_length", "completion_length", "mean_length", "completions_mean_length",
    "acc", "accuracy", "eval_acc", "val_acc", "f1", "eval_f1", "em", "exact_match", "eval_em",
    "pass_at_1", "pass@1", "eval_pass_at_1", "pass_at_k", "score", "eval_score", "val_score", "eval_reward", "val_reward",
    "step", "global_step", "epoch",
    "step_s", "steps_per_sec", "tok_s", "tokens_per_sec",
}}
for k in CFG.get("extra_metric_keys", []):
    if k:
        CORE_METRICS.add(str(k).lower())
if isinstance(spec.get("metrics"), dict):
    for k in spec["metrics"].keys():
        CORE_METRICS.add(str(k).lower())

KV_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_@./-]{{0,47}})\\s*(?:=|:)\\s*([+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?|nan|inf|-inf)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

def _norm_metric_key(k):
    k2 = k.strip().lower().strip("'\\\"")
    if k2 in CORE_METRICS:
        return k2
    if "/" in k2:
        parts = [p for p in k2.split("/") if p]
        tail = parts[-1] if parts else k2
        if parts and parts[0] == "rewards":
            if tail == "mean":
                return "reward_mean"
            if tail == "std":
                return "reward_std"
        if parts and parts[0] == "completions":
            if tail == "clipped_ratio":
                return "clipped_ratio"
            if tail == "mean_length":
                return "mean_length"
        if parts and parts[0] == "eval" and tail in ("score", "acc", "accuracy", "reward", "loss", "em", "f1"):
            return f"eval_{{tail}}"
        if tail in CORE_METRICS:
            return tail
    return k2

log_info = {{"found": False, "metrics": {{}}, "errors": {{}}, "tail": [], "head": []}}
pace_info = {{}}
log_file = _find_log()
if log_file is not None:
    st = log_file.stat()
    size = st.st_size
    max_read = 512 * 1024
    head_lines = []
    with log_file.open("rb") as fh:
        if size > max_read:
            head_raw = fh.read(32 * 1024).decode("utf-8", errors="ignore")
            head_lines = head_raw.splitlines()
            fh.seek(size - max_read)
            raw_txt = fh.read().decode("utf-8", errors="ignore")
        else:
            raw_txt = fh.read().decode("utf-8", errors="ignore")
    lines = raw_txt.splitlines()
    all_scan_lines = (head_lines + lines) if head_lines else lines

    # Extract RESOLVED_CONFIG / EFFECTIVE_CONFIG JSON line from log head if present
    RESOLVED_CFG_RE = re.compile(r"(?:RESOLVED_CONFIG|EFFECTIVE_CONFIG|RUN_CONFIG)\\s*[:=]\\s*(\\{{.*\\}})")
    for hln in all_scan_lines[:120]:
        rm = RESOLVED_CFG_RE.search(hln)
        if rm:
            try:
                rcfg = json.loads(rm.group(1))
                if isinstance(rcfg, dict):
                    _collect_setup_dict(rcfg, overwrite=True)
                    setup_cfg["found"] = True
                    if "log:RESOLVED_CONFIG" not in setup_cfg["files"]:
                        setup_cfg["files"].insert(0, "log:RESOLVED_CONFIG")
            except Exception:
                pass

    err_counts = {{"oom": 0, "cuda_error": 0, "traceback": 0, "killed": 0, "nonfinite_lines": 0, "slow_fallbacks": 0}}
    err_samples = []
    fallback_samples = []
    series = {{}}
    nonfinite_keys = set()
    FALLBACK_RE = re.compile(
        r"(?:fast path is not available|falling back to|fallback to|slow path|eager attention|pure python|torch\\.compile.*disabled|(?:causal_conv1d|flash[_-]attn|flash[_-]linear[_-]attention|\\bfla\\b).*(?:not installed|not available|unavailable|missing|fallback))",
        re.IGNORECASE,
    )
    for fln in all_scan_lines:
        if FALLBACK_RE.search(fln):
            err_counts["slow_fallbacks"] += 1
            tfln = _trunc(fln, 180)
            if tfln not in fallback_samples and len(fallback_samples) < 5:
                fallback_samples.append(tfln)

    # Universal pace, boundary transition, work-per-item & projected stage ETA parser
    BOUNDARY_KV_RE = re.compile(r"(?<![A-Za-z0-9_])(stage|subset|dataset|benchmark|split)\\s*[:=]\\s*([A-Za-z0-9_./-]{{2,40}})", re.IGNORECASE)
    BOUNDARY_HDR_RE = re.compile(r"^(?:===|---)\\s*([A-Za-z0-9_ .:/()-]{{2,48}}?)\\s*(?:===|---)$")
    PROG_RE = re.compile(r"(?<![A-Za-z0-9_])(chunk|step|epoch|batch|item|sample|shard|task)\\s*#?\\s*(\\d+)\\s*/\\s*(\\d+)", re.IGNORECASE)
    DUR_RE = re.compile(r"(?:took|elapsed|duration|dt|time|sec/chunk|chunk_time|unit_time)\\s*[:=]?\\s*(\\d+(?:\\.\\d+)?)\\s*(h|hr|hrs|hour|hours|m|min|mins|s|sec|secs)\\b", re.IGNORECASE)
    PER_IT_RE = re.compile(r"(\\d+(?:\\.\\d+)?)\\s*(s/it|s/step|s/chunk|sec/it|sec/chunk|min/chunk|m/chunk|h/chunk)", re.IGNORECASE)
    RATE_RE = re.compile(r"(\\d+(?:\\.\\d+)?)\\s*(it/s|step/s|steps/s|items/s|tok/s|q/s|queries/s)", re.IGNORECASE)
    WPI_RE = re.compile(r"(?:queries/item|calls/item|work_per_item|q_per_item)\\s*[:=]\\s*(\\d+(?:\\.\\d+)?)", re.IGNORECASE)
    Q_CNT_RE = re.compile(r"(?:queries|calls|requests)\\s*[:=]?\\s*(\\d+)|(\\d+)\\s*(?:queries|calls)\\b", re.IGNORECASE)
    I_CNT_RE = re.compile(r"(?:items|examples|questions|prompts)\\s*[:=]?\\s*(\\d+)|(\\d+)\\s*(?:items|examples|questions)\\b", re.IGNORECASE)
    TS_RE = re.compile(r"(?:(\\d{{4}}-\\d{{2}}-\\d{{2}})[T ])?(\\d{{2}}):(\\d{{2}}):(\\d{{2}})")

    def _to_sec(val_f, unit_s):
        u = unit_s.lower()
        if u.startswith("h"):
            return val_f * 3600.0
        if u.startswith("m"):
            return val_f * 60.0
        return val_f

    def _line_ts_sec(ln_s):
        tm = TS_RE.search(ln_s[:40])
        if not tm:
            return None
        hh, mm, ss = int(tm.group(2)), int(tm.group(3)), int(tm.group(4))
        if hh > 23 or mm > 59 or ss > 59:
            return None
        return hh * 3600 + mm * 60 + ss

    boundaries = []
    unit_sec_samples = []
    cur_stage_unit_sec = []
    rate_samples = []
    work_per_item_samples = []
    latest_prog = None
    last_prog_ts = None

    for pln in all_scan_lines:
        bm = BOUNDARY_KV_RE.search(pln)
        if bm:
            lbl = f"{{bm.group(1).lower()}}={{bm.group(2)}}"
            if not boundaries or boundaries[-1] != lbl:
                if len(boundaries) < 12:
                    boundaries.append(lbl)
                cur_stage_unit_sec = []
                last_prog_ts = None
        else:
            hm = BOUNDARY_HDR_RE.match(pln.strip())
            if hm:
                lbl = _trunc(hm.group(1), 40)
                if not boundaries or boundaries[-1] != lbl:
                    if len(boundaries) < 12:
                        boundaries.append(lbl)
                    cur_stage_unit_sec = []
                    last_prog_ts = None

        pm = PROG_RE.search(pln)
        cur_prog = None
        if pm:
            u_name = pm.group(1).lower()
            d_v = int(pm.group(2))
            t_v = int(pm.group(3))
            if t_v >= 2 and 0 <= d_v <= t_v:
                cur_prog = (u_name, d_v, t_v)
                latest_prog = cur_prog
                lts = _line_ts_sec(pln)
                if lts is not None and last_prog_ts is not None:
                    pu, pd, pt, pts = last_prog_ts
                    if pu == u_name and pt == t_v and d_v > pd:
                        dt_s = lts - pts
                        if dt_s < -43200:
                            dt_s += 86400
                        if 0 < dt_s < 86400:
                            u_dt = dt_s / float(d_v - pd)
                            unit_sec_samples.append(u_dt)
                            cur_stage_unit_sec.append(u_dt)
                if lts is not None:
                    last_prog_ts = (u_name, d_v, t_v, lts)

        dm = DUR_RE.search(pln)
        if dm and cur_prog is not None:
            dv = _safe_float(dm.group(1))
            if dv is not None and dv > 0:
                u_dt = _to_sec(dv, dm.group(2))
                unit_sec_samples.append(u_dt)
                cur_stage_unit_sec.append(u_dt)
        else:
            pim = PER_IT_RE.search(pln)
            if pim:
                dv = _safe_float(pim.group(1))
                if dv is not None and dv > 0:
                    u_dt = _to_sec(dv, pim.group(2).split("/", 1)[0])
                    unit_sec_samples.append(u_dt)
                    cur_stage_unit_sec.append(u_dt)

        rm = RATE_RE.search(pln)
        if rm:
            rv = _safe_float(rm.group(1))
            if rv is not None and rv > 0:
                rate_samples.append(rv)

        wm = WPI_RE.search(pln)
        if wm:
            wv = _safe_float(wm.group(1))
            if wv is not None and wv > 0:
                work_per_item_samples.append(wv)
        else:
            qm = Q_CNT_RE.search(pln)
            im = I_CNT_RE.search(pln)
            if qm and im:
                qv = _safe_float(qm.group(1) or qm.group(2))
                iv = _safe_float(im.group(1) or im.group(2))
                if qv is not None and iv is not None and iv > 0 and qv > 0:
                    work_per_item_samples.append(qv / iv)

    def _record_metric(k, raw_val):
        nk = _norm_metric_key(k)
        if nk not in CORE_METRICS:
            return
        if isinstance(raw_val, str):
            low = raw_val.lower()
            if low in ("nan", "inf", "-inf"):
                nonfinite_keys.add(nk)
                return
            fv = _safe_float(raw_val)
        elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            fv = float(raw_val)
        else:
            return
        if fv is None:
            return
        if _is_nonfinite(fv):
            nonfinite_keys.add(nk)
            return
        series.setdefault(nk, []).append(fv)

    for ln in lines:
        low = ln.lower()
        hit_err = False
        if "out of memory" in low or "cuda out of memory" in low or "oom" in re.findall(r"\\boom\\b", low):
            err_counts["oom"] += 1
            hit_err = True
        if "cuda error" in low or "cublas" in low and "error" in low:
            err_counts["cuda_error"] += 1
            hit_err = True
        if "traceback (most recent call last)" in low:
            err_counts["traceback"] += 1
            hit_err = True
        if re.search(r"\\bkilled\\b", low) and "sigkill" in low or low.strip().endswith("killed"):
            err_counts["killed"] += 1
            hit_err = True
        # Parse JSON dict log line if present
        s_ln = ln.strip()
        if s_ln.startswith("{{") and s_ln.endswith("}}"):
            try:
                obj = json.loads(s_ln)
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        _record_metric(str(k), v)
            except Exception:
                pass
        for m in KV_RE.finditer(ln):
            k, val_s = m.group(1), m.group(2)
            _record_metric(k, val_s)
            if val_s.lower() in ("nan", "inf", "-inf") and _norm_metric_key(k) in CORE_METRICS:
                err_counts["nonfinite_lines"] += 1
                hit_err = True
        if hit_err and len(err_samples) < 8:
            err_samples.append(_trunc(ln, 180))

    metrics_summary = {{}}
    for k, vals in series.items():
        if not vals:
            continue
        metrics_summary[k] = {{
            "count": len(vals),
            "first": vals[0],
            "min": min(vals),
            "max": max(vals),
            "last": vals[-1],
            "recent": vals[-6:],
            "has_nonfinite": k in nonfinite_keys,
        }}
    for k in nonfinite_keys:
        if k not in metrics_summary:
            metrics_summary[k] = {{
                "count": 0, "first": None, "min": None, "max": None,
                "last": None, "recent": [], "has_nonfinite": True,
            }}

    # Summarize universal pace & stage ETA projection
    def _med(xs):
        if not xs:
            return None
        s = sorted(xs)
        return s[len(s) // 2]

    for rk_s in ("step_s", "steps_per_sec", "tok_s", "tokens_per_sec"):
        if not rate_samples and rk_s in series and len(series[rk_s]) >= 2:
            rate_samples = [v for v in series[rk_s] if v > 0]
            break

    unit_sec_first = _med(unit_sec_samples[: max(1, min(3, len(unit_sec_samples) - 1))]) if len(unit_sec_samples) >= 2 else None
    recent_pool = cur_stage_unit_sec if cur_stage_unit_sec else unit_sec_samples
    unit_sec_recent = _med(recent_pool[-3:]) if recent_pool else None
    rate_first = _med(rate_samples[:3]) if len(rate_samples) >= 4 else None
    rate_recent = _med(rate_samples[-3:]) if len(rate_samples) >= 4 else None

    rate_drop_ratio = None
    pace_detail = ""
    if unit_sec_first and unit_sec_recent and unit_sec_first > 0 and len(unit_sec_samples) >= 2:
        rate_drop_ratio = round(unit_sec_recent / unit_sec_first, 2)
        pace_detail = f"unit_sec {{unit_sec_first:.1f}}s -> {{unit_sec_recent:.1f}}s"
    elif rate_first and rate_recent and rate_recent > 0:
        rate_drop_ratio = round(rate_first / rate_recent, 2)
        pace_detail = f"rate {{rate_first:.3g}} -> {{rate_recent:.3g}}"

    proj_eta_h = None
    proj_total_h = None
    prog_obj = None
    if latest_prog is not None:
        u_name, d_v, t_v = latest_prog
        prog_obj = {{"unit": u_name, "done": d_v, "total": t_v, "pct": round(d_v / t_v * 100.0, 1) if t_v else 0.0}}
        if unit_sec_recent and unit_sec_recent > 0:
            rem_u = max(0, t_v - d_v)
            proj_eta_h = round(rem_u * unit_sec_recent / 3600.0, 2)
            proj_total_h = round(t_v * unit_sec_recent / 3600.0, 2)

    pace_info = {{
        "boundaries": boundaries,
        "progress": prog_obj,
        "unit_sec_first": round(unit_sec_first, 2) if unit_sec_first is not None else None,
        "unit_sec_recent": round(unit_sec_recent, 2) if unit_sec_recent is not None else None,
        "unit_sec_count": len(unit_sec_samples),
        "rate_drop_ratio": rate_drop_ratio,
        "pace_detail": pace_detail,
        "projected_stage_eta_h": proj_eta_h,
        "projected_stage_total_h": proj_total_h,
        "work_per_item": round(work_per_item_samples[-1], 2) if work_per_item_samples else None,
    }}

    head_nonempty = [_trunc(x, 160) for x in all_scan_lines if x.strip()][:12]
    log_info = {{
        "found": True,
        "path": str(log_file),
        "size_bytes": size,
        "age_min": round(max(0.0, (NOW - st.st_mtime) / 60.0), 1),
        "head": head_nonempty,
        "tail": [_trunc(x, 200) for x in lines[-CFG["tail_lines"]:]],
        "errors": err_counts,
        "error_samples": err_samples,
        "fallback_samples": fallback_samples,
        "metrics": metrics_summary,
    }}

# 7. Discover & inspect data/result artifacts
SKIP_DIRS = {{"tmp", "checkpoints", "wandb", "hf_cache", ".git", "__pycache__", "venvs", "node_modules"}}
SKIP_FILES = {{"last_sync.json", "patrol_spec.json", "data_audit.json", "sync_vm_status.json", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "trainer_state.json"}}
ARTIFACT_EXTS = {{".jsonl", ".json", ".csv", ".tsv"}}

globs_to_use = list(CFG["artifact_globs"] or [])
if not globs_to_use and isinstance(spec.get("artifact_globs"), list):
    globs_to_use = [str(g) for g in spec["artifact_globs"] if g]

art_paths = []
if globs_to_use:
    for g in globs_to_use:
        pat = g if os.path.isabs(g) else str(REMOTE_DIR / g)
        for m in glob.glob(pat, recursive=True):
            p = Path(m)
            if p.is_file() and p.suffix.lower() in ARTIFACT_EXTS:
                art_paths.append(p)
else:
    search_roots = [REMOTE_DIR]
    for sub in ("outputs", "runs", "results", "eval", "predictions"):
        d = REMOTE_DIR / sub
        if d.is_dir():
            search_roots.append(d)
    seen_p = set()
    for root in search_roots:
        for dirpath, dirnames, filenames in os.walk(root):
            rel_parts = Path(dirpath).relative_to(root).parts
            if len(rel_parts) > 3:
                dirnames[:] = []
                continue
            dirnames[:] = [dn for dn in dirnames if dn not in SKIP_DIRS and not dn.startswith("checkpoint-")]
            for fn in filenames:
                if fn in SKIP_FILES or fn.startswith("watch_sync") or fn.endswith(".tmp"):
                    continue
                p = Path(dirpath) / fn
                if p.suffix.lower() in ARTIFACT_EXTS and str(p) not in seen_p:
                    seen_p.add(str(p))
                    art_paths.append(p)

# Deduplicate & sort newest first, cap at 5 artifacts
uniq_arts = []
seen_real = set()
for p in art_paths:
    try:
        rp = str(p.resolve())
        if rp not in seen_real and p.stat().st_size > 0:
            seen_real.add(rp)
            uniq_arts.append(p)
    except OSError:
        continue
uniq_arts.sort(key=lambda p: p.stat().st_mtime, reverse=True)
uniq_arts = uniq_arts[:5]

PRIMARY_OUT_FIELDS = ("output", "response", "prediction", "pred", "answer", "completion", "generated_text", "text", "content", "model_output")

def _is_degenerate_repeat(text):
    s = str(text or "").strip()
    if len(s) < 60:
        return False
    if re.search(r"(.)\\1{{24,}}", s):
        return True
    toks = s.split()
    if len(toks) >= 24:
        grams = [tuple(toks[i:i+4]) for i in range(len(toks) - 3)]
        if grams and (len(set(grams)) / len(grams)) < 0.25:
            return True
    return False

def _summarize_nums(num_map):
    out = {{}}
    for k, vals in list(num_map.items())[:8]:
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / len(vals)
        zeros = sum(1 for x in vals if x == 0.0)
        out[k] = {{
            "n": len(vals),
            "mean": round(mean, 6),
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
            "std": round(math.sqrt(var), 6),
            "zero_rate": round(zeros / len(vals), 4),
        }}
    return out

def _inspect_jsonl(p):
    st = p.stat()
    lines = []
    with p.open("r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if ln.strip():
                lines.append(ln)
    total = len(lines)
    sampled = lines if total <= 2000 else (lines[:200] + lines[-500:])
    parse_err = 0
    nonfinite = 0
    rows_ok = []
    for ln in sampled:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                rows_ok.append(obj)
            else:
                rows_ok.append({{"value": obj}})
        except Exception:
            parse_err += 1
    # Determine primary output text field
    pfield = ""
    for cand in PRIMARY_OUT_FIELDS:
        if any(cand in r for r in rows_ok[:20]):
            pfield = cand
            break
    empty_cnt = 0
    non_empty_texts = []
    degen_cnt = 0
    num_map = {{}}
    for r in rows_ok:
        for k, v in r.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if _is_nonfinite(fv):
                    nonfinite += 1
                else:
                    num_map.setdefault(k, []).append(fv)
            elif isinstance(v, bool):
                num_map.setdefault(k, []).append(1.0 if v else 0.0)
        if pfield:
            val = r.get(pfield)
            if val is None or (isinstance(val, str) and not val.strip()) or val == [] or val == {{}}:
                empty_cnt += 1
            else:
                ts = str(val).strip()
                non_empty_texts.append(ts)
                if _is_degenerate_repeat(ts):
                    degen_cnt += 1
    dup_cnt = max(0, len(non_empty_texts) - len(set(non_empty_texts)))
    avg_len = round(sum(len(x) for x in non_empty_texts) / len(non_empty_texts), 1) if non_empty_texts else 0.0
    n_chk = len(sampled)
    n_ok = len(rows_ok)
    # Build paired input->output sample previews from latest rows
    previews = []
    INPUT_PREVIEW_FIELDS = ("prompt", "question", "input", "instruction", "query")
    for r in rows_ok[-CFG["samples"]:]:
        if pfield:
            bits = []
            for inf in INPUT_PREVIEW_FIELDS:
                if inf in r and inf != pfield and r.get(inf):
                    bits.append(f"{{inf}}={{_trunc(r.get(inf), 70)}}")
                    break
            bits.append(f"{{pfield}}={{_trunc(r.get(pfield), 120)}}")
            for k in ("id", "idx", "score", "reward", "correct", "acc", "label", "gold", "ground_truth", "status"):
                if k in r and k != pfield:
                    bits.append(f"{{k}}={{_trunc(r.get(k), 40)}}")
            previews.append(" | ".join(bits))
        else:
            previews.append(_trunc(json.dumps(r, ensure_ascii=False), 160))
    return {{
        "path": str(p),
        "kind": "jsonl",
        "size_bytes": st.st_size,
        "age_min": round(max(0.0, (NOW - st.st_mtime) / 60.0), 1),
        "total_lines": total,
        "rows_checked": n_chk,
        "parse_errors": parse_err,
        "parse_error_rate": round(parse_err / n_chk, 4) if n_chk else 0.0,
        "primary_field": pfield,
        "empty_field_count": empty_cnt,
        "empty_field_rate": round(empty_cnt / n_ok, 4) if (pfield and n_ok) else 0.0,
        "duplicate_output_count": dup_cnt,
        "duplicate_output_rate": round(dup_cnt / len(non_empty_texts), 4) if len(non_empty_texts) >= 2 else 0.0,
        "avg_output_len": avg_len,
        "degenerate_repeat_count": degen_cnt,
        "degenerate_repeat_rate": round(degen_cnt / len(non_empty_texts), 4) if non_empty_texts else 0.0,
        "nonfinite_count": nonfinite,
        "numeric_summary": _summarize_nums(num_map),
        "samples": previews,
    }}

def _flatten_json_nums(obj, prefix="", out=None, nonfinite_ref=None, depth=0):
    if out is None:
        out = {{}}
    if nonfinite_ref is None:
        nonfinite_ref = [0]
    if depth > 2 or len(out) >= 25:
        return out, nonfinite_ref[0]
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{{prefix}}.{{k}}" if prefix else str(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if _is_nonfinite(fv):
                    nonfinite_ref[0] += 1
                else:
                    out[key] = fv
            elif isinstance(v, dict):
                _flatten_json_nums(v, key, out, nonfinite_ref, depth + 1)
    return out, nonfinite_ref[0]

def _inspect_json(p):
    st = p.stat()
    try:
        raw = p.read_text(encoding="utf-8", errors="ignore")
        obj = json.loads(raw)
    except Exception as exc:
        return {{
            "path": str(p),
            "kind": "json",
            "size_bytes": st.st_size,
            "age_min": round(max(0.0, (NOW - st.st_mtime) / 60.0), 1),
            "parse_errors": 1,
            "parse_error_rate": 1.0,
            "error": _trunc(str(exc), 120),
            "metrics": {{}},
            "nonfinite_count": 0,
            "samples": [],
        }}
    nums, nf = _flatten_json_nums(obj)
    all_zero = bool(nums) and len(nums) >= 2 and all(v == 0.0 for v in nums.values())
    return {{
        "path": str(p),
        "kind": "json",
        "size_bytes": st.st_size,
        "age_min": round(max(0.0, (NOW - st.st_mtime) / 60.0), 1),
        "parse_errors": 0,
        "parse_error_rate": 0.0,
        "metrics": nums,
        "all_zero_metrics": all_zero,
        "nonfinite_count": nf,
        "samples": [_trunc(json.dumps(obj, ensure_ascii=False), 160)] if CFG["samples"] > 0 else [],
    }}

def _inspect_csv(p):
    st = p.stat()
    delim = "\\t" if p.suffix.lower() == ".tsv" else ","
    rows = []
    parse_err = 0
    try:
        with p.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            for row in reader:
                if None in row:
                    parse_err += 1
                rows.append(row)
    except Exception as exc:
        return {{
            "path": str(p),
            "kind": "csv",
            "size_bytes": st.st_size,
            "age_min": round(max(0.0, (NOW - st.st_mtime) / 60.0), 1),
            "rows_checked": 0,
            "parse_errors": 1,
            "parse_error_rate": 1.0,
            "error": _trunc(str(exc), 120),
            "samples": [],
        }}
    total = len(rows)
    sampled = rows[-500:]
    num_map = {{}}
    nonfinite = 0
    empty_cells = 0
    total_cells = 0
    for r in sampled:
        for k, v in r.items():
            if k is None:
                continue
            total_cells += 1
            s = str(v or "").strip()
            if not s:
                empty_cells += 1
                continue
            fv = _safe_float(s)
            if fv is not None:
                if _is_nonfinite(fv):
                    nonfinite += 1
                else:
                    num_map.setdefault(k, []).append(fv)
    previews = [_trunc(json.dumps(r, ensure_ascii=False), 160) for r in sampled[-CFG["samples"]:]]
    return {{
        "path": str(p),
        "kind": "csv",
        "size_bytes": st.st_size,
        "age_min": round(max(0.0, (NOW - st.st_mtime) / 60.0), 1),
        "total_lines": total,
        "rows_checked": len(sampled),
        "parse_errors": parse_err,
        "parse_error_rate": round(parse_err / len(sampled), 4) if sampled else 0.0,
        "empty_cell_rate": round(empty_cells / total_cells, 4) if total_cells else 0.0,
        "nonfinite_count": nonfinite,
        "numeric_summary": _summarize_nums(num_map),
        "samples": previews,
    }}

artifacts = []
for ap in uniq_arts:
    try:
        ext = ap.suffix.lower()
        if ext == ".jsonl":
            artifacts.append(_inspect_jsonl(ap))
        elif ext == ".json":
            artifacts.append(_inspect_json(ap))
        else:
            artifacts.append(_inspect_csv(ap))
    except Exception as exc:
        artifacts.append({{"path": str(ap), "kind": "error", "error": _trunc(str(exc), 120)}})

report = {{
    "utc_time": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "now_epoch": NOW,
    "remote_dir": str(REMOTE_DIR),
    "gpus": gpus,
    "procs": procs,
    "provenance": provenance,
    "disk": disk,
    "sync": sync_info,
    "spec": spec,
    "data_audit": data_audit,
    "setup": setup_cfg,
    "pace": pace_info,
    "log": log_info,
    "artifacts": artifacts,
}}
print(CFG["marker"] + json.dumps(report, ensure_ascii=False))
"""


def _extract_metric_lookup(report: dict[str, Any]) -> tuple[dict[str, float], int | None]:
    """Collect latest scalar metric values from logs and inspected artifacts, plus current step if known."""
    vals: dict[str, float] = {}
    log = report.get("log") if isinstance(report.get("log"), dict) else {}
    log_metrics = log.get("metrics") if isinstance(log.get("metrics"), dict) else {}
    for k, info in log_metrics.items():
        if isinstance(info, dict) and info.get("last") is not None:
            try:
                vals[str(k).lower()] = float(info["last"])
            except (TypeError, ValueError):
                pass
    for art in report.get("artifacts") or []:
        if not isinstance(art, dict):
            continue
        if art.get("kind") == "json" and isinstance(art.get("metrics"), dict):
            for k, v in art["metrics"].items():
                try:
                    fv = float(v)
                    lk = str(k).lower()
                    vals.setdefault(lk, fv)
                    if "." in lk:
                        vals.setdefault(lk.split(".")[-1], fv)
                except (TypeError, ValueError):
                    pass
        ns = art.get("numeric_summary")
        if isinstance(ns, dict):
            for k, info in ns.items():
                if isinstance(info, dict) and info.get("mean") is not None:
                    try:
                        vals.setdefault(str(k).lower(), float(info["mean"]))
                    except (TypeError, ValueError):
                        pass
    step: int | None = None
    for sk in ("global_step", "step"):
        if sk in vals:
            step = int(vals[sk])
            break
    return vals, step


def evaluate_inspect_report(
    report: dict[str, Any],
    spec_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a raw inspect probe report into health=(ok|warn|abort), findings, and decision."""
    spec: dict[str, Any] = {}
    if isinstance(report.get("spec"), dict):
        spec.update(report["spec"])
    if isinstance(spec_override, dict):
        spec.update(spec_override)

    findings: list[dict[str, str]] = []
    gated_pending: list[str] = []

    def add(severity: str, category: str, code: str, message: str) -> None:
        findings.append(
            {
                "severity": severity,
                "category": category,
                "code": code,
                "message": message,
            }
        )

    gpus = report.get("gpus") or []
    gpu_util = 0.0
    mem_util_pct = -1.0
    power_w = 0.0
    power_lim = 0.0
    power_pct = -1.0
    vram_pct = 0.0
    gpu_samples_n = 1
    if gpus and isinstance(gpus[0], dict):
        g0 = gpus[0]
        gpu_util = float(g0.get("util_pct") or 0.0)
        if g0.get("mem_util_pct") is not None:
            mem_util_pct = float(g0["mem_util_pct"])
        if g0.get("power_w") is not None:
            power_w = float(g0["power_w"])
        if g0.get("power_limit_w") is not None:
            power_lim = float(g0["power_limit_w"])
        if g0.get("power_pct") is not None:
            power_pct = float(g0["power_pct"])
        elif power_w > 0 and power_lim > 0:
            power_pct = power_w / power_lim * 100.0
        gpu_samples_n = int(g0.get("samples_n") or 1)
        v_used = float(g0.get("vram_used_mib") or 0.0)
        v_tot = float(g0.get("vram_total_mib") or 0.0)
        if v_tot > 0:
            vram_pct = v_used / v_tot * 100.0

    # On-machine sustained GPU starvation / CPU-dispatch bottleneck detection (power/TDP + mem_bw + util)
    if gpus and 5.0 <= gpu_util <= 55.0:
        low_power = power_pct > 0.0 and power_pct < 35.0
        low_bw = 0.0 <= mem_util_pct < 15.0
        if low_power or low_bw:
            pw_s = f"{power_w:.0f}/{power_lim:.0f}W ({power_pct:.0f}% TDP)" if power_lim > 0 else f"{power_w:.0f}W"
            bw_s = f"{mem_util_pct:.0f}%" if mem_util_pct >= 0 else "?"
            add(
                "warn",
                "runtime",
                "gpu_starved_cpu_bound",
                f"GPU starved ({gpu_samples_n}s med): util={gpu_util:.0f}% mem_bw={bw_s} power={pw_s} — inspect CPU loop / missing CUDA kernels / batching",
            )

    # 1. Log & training/RL metric anomalies
    log = report.get("log") if isinstance(report.get("log"), dict) else {}
    log_metrics = log.get("metrics") if isinstance(log.get("metrics"), dict) else {}
    errs = log.get("errors") if isinstance(log.get("errors"), dict) else {}
    log_age = float(log.get("age_min") or 0.0) if log.get("found") else 0.0

    fb_samples = log.get("fallback_samples") or []
    if fb_samples or int(errs.get("slow_fallbacks") or 0) > 0:
        sample_msg = str(fb_samples[0])[:110] if fb_samples else f"{errs.get('slow_fallbacks')} fallback warning(s)"
        add("warn", "runtime", "silent_slow_path_fallback", f"slow-path kernel fallback in log: {sample_msg}")

    nonfinite_keys = [k for k, info in log_metrics.items() if isinstance(info, dict) and info.get("has_nonfinite")]
    if nonfinite_keys or int(errs.get("nonfinite_lines") or 0) > 0:
        keys_s = ",".join(sorted(nonfinite_keys)[:4]) or "log"
        add("abort", "metric", "nonfinite_metric", f"NaN/Inf detected in {keys_s}")

    hard_err_cnt = int(errs.get("oom") or 0) + int(errs.get("cuda_error") or 0) + int(errs.get("traceback") or 0)
    if hard_err_cnt > 0:
        if gpu_util < 5.0 and log_age >= 3.0:
            add("abort", "runtime", "crashed_runtime", f"Runtime error/OOM/Traceback in log & GPU idle ({log_age:.0f}m stale)")
        else:
            add("warn", "runtime", "log_errors", f"Detected {hard_err_cnt} OOM/CUDA/Traceback line(s) in log tail")

    for lk in ("loss", "train_loss"):
        info = log_metrics.get(lk)
        if not isinstance(info, dict):
            continue
        rec = [float(x) for x in (info.get("recent") or []) if isinstance(x, (int, float))]
        cnt = int(info.get("count") or 0)
        first = info.get("first")
        last = info.get("last")
        if cnt >= 8 and len(rec) >= 5 and len(set(round(x, 6) for x in rec[-5:])) == 1:
            add("warn", "metric", "loss_flatline", f"{lk} flatlined at {rec[-1]:.4g} over last 5 steps")
        elif cnt >= 5 and isinstance(first, (int, float)) and isinstance(last, (int, float)) and first > 0 and last > max(2.0, first * 2.0):
            add("warn", "metric", "loss_diverging", f"{lk} diverged {first:.3g} -> {last:.3g}")

    gn = log_metrics.get("grad_norm")
    if isinstance(gn, dict):
        rec = [float(x) for x in (gn.get("recent") or []) if isinstance(x, (int, float))]
        if len(rec) >= 5 and all(abs(x) < 1e-12 for x in rec[-5:]):
            add("warn", "metric", "zero_grad_norm", "grad_norm=0 across last 5 logged steps")
        elif rec and rec[-1] > 100.0:
            add("warn", "metric", "exploding_grad_norm", f"grad_norm exploded to {rec[-1]:.1f}")

    rstd = log_metrics.get("reward_std")
    if isinstance(rstd, dict):
        rec = [float(x) for x in (rstd.get("recent") or []) if isinstance(x, (int, float))]
        if len(rec) >= 5 and all(abs(x) < 1e-9 for x in rec[-5:]):
            add("abort", "metric", "rl_zero_reward_std", "RL reward_std=0 for 5 consecutive steps (collapsed advantage)")

    kl = log_metrics.get("kl") or log_metrics.get("kl_div")
    if isinstance(kl, dict) and isinstance(kl.get("last"), (int, float)):
        kl_last = float(kl["last"])
        if kl_last > 5.0:
            add("abort", "metric", "rl_kl_exploded", f"RL KL diverged to {kl_last:.2f}")
        elif kl_last > 1.0:
            add("warn", "metric", "rl_kl_high", f"RL KL elevated at {kl_last:.2f}")

    # Additional GRPO/RL silent collapse detectors (rlprobe / Axolotl heuristics)
    fz = log_metrics.get("frac_reward_zero_std") or log_metrics.get("reward_zero_std_frac")
    if isinstance(fz, dict):
        rec = [float(x) for x in (fz.get("recent") or []) if isinstance(x, (int, float))]
        if len(rec) >= 3 and all(x >= 0.98 for x in rec[-3:]):
            add("abort", "metric", "rl_all_zero_std", f"frac_reward_zero_std={rec[-1]:.2f} for 3+ steps (all groups skipped)")
        elif rec and rec[-1] >= 0.85:
            add("warn", "metric", "rl_high_zero_std", f"frac_reward_zero_std elevated at {rec[-1]:.2f}")

    cr = log_metrics.get("clipped_ratio") or log_metrics.get("completions_clipped_ratio")
    if isinstance(cr, dict) and isinstance(cr.get("last"), (int, float)):
        cr_last = float(cr["last"])
        if cr_last >= 0.85:
            add("abort", "metric", "rl_truncation_saturation", f"completions clipped_ratio={cr_last * 100:.0f}% (max_len saturation)")
        elif cr_last >= 0.50:
            add("warn", "metric", "rl_high_truncation", f"completions clipped_ratio={cr_last * 100:.0f}%")

    ent = log_metrics.get("entropy") or log_metrics.get("policy_entropy")
    if isinstance(ent, dict) and int(ent.get("count") or 0) >= 5 and isinstance(ent.get("last"), (int, float)):
        ent_last = float(ent["last"])
        if ent_last < 0.01:
            add("warn", "metric", "rl_entropy_collapse", f"policy entropy collapsed to {ent_last:.4g}")

    for rk in ("reward_mean", "reward"):
        rinfo = log_metrics.get(rk)
        if not isinstance(rinfo, dict):
            continue
        rcnt = int(rinfo.get("count") or 0)
        rrec = [float(x) for x in (rinfo.get("recent") or []) if isinstance(x, (int, float))]
        rmax = rinfo.get("max")
        if rcnt >= 15 and len(rrec) >= 6 and all(abs(x) < 1e-9 for x in rrec[-6:]) and isinstance(rmax, (int, float)) and abs(rmax) < 1e-9:
            add("abort", "metric", "rl_reward_always_zero", f"{rk}=0 across all {rcnt} steps (broken verifier or dropped dataset column)")
            break

    # Mid-run overfitting check: eval_loss rising monotonically while train loss fell
    evl = log_metrics.get("eval_loss") or log_metrics.get("val_loss")
    trl = log_metrics.get("loss") or log_metrics.get("train_loss")
    if isinstance(evl, dict) and int(evl.get("count") or 0) >= 4:
        erec = [float(x) for x in (evl.get("recent") or []) if isinstance(x, (int, float))]
        if len(erec) >= 3 and erec[-3] < erec[-2] < erec[-1]:
            train_down = (
                isinstance(trl, dict)
                and isinstance(trl.get("first"), (int, float))
                and isinstance(trl.get("last"), (int, float))
                and float(trl["last"]) < float(trl["first"])
            )
            if train_down:
                add("warn", "metric", "eval_loss_rising", f"eval_loss rising ({erec[-3]:.3g}->{erec[-2]:.3g}->{erec[-1]:.3g}) while train loss fell")

    # Pre-flight data_audit.json gate (if present in remote_dir)
    da = report.get("data_audit") if isinstance(report.get("data_audit"), dict) else {}
    if da.get("found") and str(da.get("verdict") or "").lower() == "fail":
        add("abort", "data", "data_audit_failed", f"pre-flight data_audit.json FAILED: {da.get('summary') or 'see data_audit.json'}")

    # Experiment setup / training config sanity checks
    setup_obj = report.get("setup") if isinstance(report.get("setup"), dict) else {}
    svals = setup_obj.get("values") if isinstance(setup_obj.get("values"), dict) else {}
    if svals:
        gpu_name_u = str((gpus[0].get("name") if gpus and isinstance(gpus[0], dict) else "") or "").upper()
        ampere_plus = any(tok in gpu_name_u for tok in ("A100", "L4", "G4", "H100", "H200", "RTX PRO 6000", "B200", "A10"))
        if svals.get("fp16") is True and svals.get("bf16") is not True and (ampere_plus or not gpu_name_u):
            add("warn", "setup", "setup_fp16_precision", "config uses fp16=True instead of bf16=True (risk of silent overflow)")
        if svals.get("packing") is True and (svals.get("completion_only_loss") is True or svals.get("assistant_only_loss") is True):
            add("abort", "setup", "setup_packing_completion_conflict", "packing=True combined with completion/assistant_only_loss masks wrong tokens")
        ev_strat = str(svals.get("eval_strategy") or svals.get("evaluation_strategy") or "").strip().lower()
        if ev_strat in ("no", "none") or svals.get("do_eval") is False:
            add("warn", "setup", "setup_no_midrun_eval", "eval_strategy=no / do_eval=False — no mid-run validation configured")
        lr_v = svals.get("learning_rate") if svals.get("learning_rate") is not None else svals.get("lr")
        if isinstance(lr_v, (int, float)) and not isinstance(lr_v, bool):
            lr_f = float(lr_v)
            if lr_f > 5e-3:
                add("abort", "setup", "setup_lr_too_high", f"learning_rate={lr_f:.3g} dangerously high for LLM fine-tuning")
            elif 0.0 < lr_f < 1e-7:
                add("warn", "setup", "setup_lr_too_low", f"learning_rate={lr_f:.3g} too low to learn")
            bs = svals.get("per_device_train_batch_size")
            ga = svals.get("gradient_accumulation_steps", 1)
            if isinstance(bs, (int, float)) and isinstance(ga, (int, float)) and (bs * ga) <= 2 and lr_f >= 1e-4:
                add("warn", "setup", "setup_small_batch_high_lr", f"effective_batch={int(bs * ga)} with high lr={lr_f:.3g}")
        mgn = svals.get("max_grad_norm")
        if isinstance(mgn, (int, float)) and not isinstance(mgn, bool) and float(mgn) <= 0.0:
            add("warn", "setup", "setup_grad_clip_disabled", f"max_grad_norm={mgn} (gradient clipping disabled)")
        ep_v = svals.get("num_train_epochs")
        if isinstance(ep_v, (int, float)) and not isinstance(ep_v, bool) and float(ep_v) > 12.0:
            add("warn", "setup", "setup_overtraining_epochs", f"num_train_epochs={ep_v} (>12 epochs; high overfitting risk)")
        msl = svals.get("max_seq_length") or svals.get("max_length")
        tok_p95 = int(da.get("tok_len_p95") or 0)
        if isinstance(msl, (int, float)) and tok_p95 > 0 and float(msl) < tok_p95:
            add("warn", "setup", "setup_max_seq_too_short", f"config max_seq_length={int(msl)} < dataset p95={tok_p95} tokens")

    # Config reconciliation: diff patrol_spec.json `expected_config` against observed runtime config / CLI args
    exp_cfg = spec.get("expected_config") if isinstance(spec.get("expected_config"), dict) else {}
    if exp_cfg:
        def _cfg_equal(obs_v: Any, exp_v: Any) -> bool:
            if isinstance(exp_v, bool) or isinstance(obs_v, bool):
                if isinstance(obs_v, bool) and isinstance(exp_v, bool):
                    return obs_v is exp_v
                if isinstance(obs_v, str) and obs_v.strip().lower() in ("true", "false"):
                    return (obs_v.strip().lower() == "true") is bool(exp_v)
                return False
            if isinstance(exp_v, (int, float)) and isinstance(obs_v, (int, float)):
                return abs(float(obs_v) - float(exp_v)) <= max(1e-9, abs(float(exp_v)) * 1e-6)
            return str(obs_v).strip().lower() == str(exp_v).strip().lower()

        prov_obj = report.get("provenance") if isinstance(report.get("provenance"), dict) else {}
        cli_map = prov_obj.get("cli_args") if isinstance(prov_obj.get("cli_args"), dict) else {}
        all_sv = setup_obj.get("all_values") if isinstance(setup_obj.get("all_values"), dict) else {}
        observed_cfg: dict[str, Any] = {}
        for src_d in (cli_map, svals, all_sv):
            for ck, cv in src_d.items():
                observed_cfg[str(ck).lower().replace("-", "_")] = cv
        for ek, ev_expected in exp_cfg.items():
            nk = str(ek).lower().replace("-", "_")
            if nk in observed_cfg:
                obs_v = observed_cfg[nk]
                if not _cfg_equal(obs_v, ev_expected):
                    add(
                        "abort",
                        "setup",
                        "config_spec_mismatch",
                        f"config drift: {ek}={obs_v!r} != expected {ev_expected!r}",
                    )
            elif spec.get("strict_expected_config"):
                add("warn", "setup", "config_spec_missing", f"expected config key {ek!r} not observed in runtime config or cmdline")

    # Universal pace / unit-work / regime-shift physics gates (catches silent 10x work bloat & subset cliffs even at GPU 100%)
    pace = report.get("pace") if isinstance(report.get("pace"), dict) else {}
    if pace:
        prog = pace.get("progress") if isinstance(pace.get("progress"), dict) else {}
        p_unit = str(prog.get("unit") or "unit")
        p_done = prog.get("done")
        p_tot = prog.get("total")
        prog_s = f" ({p_done}/{p_tot} {p_unit})" if (p_done is not None and p_tot is not None) else ""

        exp_eta_h = spec.get("expected_stage_eta_h")
        warn_eta_h = float(spec.get("max_stage_eta_h") or (float(exp_eta_h) * 2.5 if exp_eta_h else 12.0))
        abort_eta_h = float(spec.get("abort_stage_eta_h") or (float(exp_eta_h) * 4.0 if exp_eta_h else 24.0))
        proj_eta_h = pace.get("projected_stage_eta_h")
        if isinstance(proj_eta_h, (int, float)) and proj_eta_h > 0:
            if proj_eta_h > abort_eta_h:
                add(
                    "abort",
                    "pace",
                    "stage_eta_exceeded",
                    f"projected stage ETA={proj_eta_h:.1f}h > {abort_eta_h:.1f}h{prog_s} — audit config & work/item via --packet!",
                )
            elif proj_eta_h > warn_eta_h:
                add(
                    "warn",
                    "pace",
                    "stage_eta_high",
                    f"projected stage ETA={proj_eta_h:.1f}h > {warn_eta_h:.1f}h{prog_s} — run --packet red-team audit",
                )

        drop_ratio = pace.get("rate_drop_ratio")
        cliff_thr = float(spec.get("max_rate_drop_ratio") or 3.0)
        if isinstance(drop_ratio, (int, float)) and drop_ratio >= cliff_thr:
            pdet = f" ({pace.get('pace_detail')})" if pace.get("pace_detail") else ""
            add(
                "warn",
                "pace",
                "throughput_cliff",
                f"throughput dropped {drop_ratio:.1f}x{pdet} — possible stage/subset regime shift; run --packet audit",
            )

        wpi = pace.get("work_per_item")
        max_wpi = spec.get("max_work_per_item")
        if isinstance(wpi, (int, float)) and max_wpi is not None and float(wpi) > float(max_wpi):
            add(
                "abort",
                "pace",
                "work_per_item_exceeded",
                f"work_per_item={float(wpi):.1f} > max_work_per_item={float(max_wpi):.1f} — check sampling/CLI defaults!",
            )

    if log.get("found") and log_age > 15.0 and gpu_util < 5.0:
        add("warn", "runtime", "log_stalled", f"Log stale {log_age:.0f}m with GPU idle ({gpu_util:.0f}%)")

    # 2. Artifact & data-quality anomalies
    min_rows = int(spec.get("min_rows") or 10)
    parse_abort_thr = float(spec.get("max_parse_error_rate") or 0.25)
    empty_abort_thr = float(spec.get("max_empty_rate") or 0.30)
    dup_abort_thr = float(spec.get("max_duplicate_rate") or 0.60)

    for art in report.get("artifacts") or []:
        if not isinstance(art, dict):
            continue
        aname = Path(str(art.get("path") or "?")).name
        kind = str(art.get("kind") or "")
        rows_chk = int(art.get("rows_checked") or 0)
        perr_rate = float(art.get("parse_error_rate") or 0.0)
        nf_cnt = int(art.get("nonfinite_count") or 0)

        if nf_cnt > 0:
            add("abort", "data", "artifact_nonfinite", f"{aname}: {nf_cnt} NaN/Inf value(s) in output")

        if kind == "json":
            if int(art.get("parse_errors") or 0) > 0:
                add("abort", "data", "json_corrupt", f"{aname}: corrupt/unparseable JSON")
            elif art.get("all_zero_metrics"):
                add("warn", "data", "all_zero_metrics", f"{aname}: all numeric metrics are 0.0")
            continue

        if rows_chk >= 5 and perr_rate >= parse_abort_thr:
            add("abort", "data", "high_parse_error", f"{aname}: parse_err={perr_rate * 100:.0f}% ({art.get('parse_errors')}/{rows_chk})")
        elif rows_chk >= 5 and perr_rate > 0.05:
            add("warn", "data", "parse_error", f"{aname}: parse_err={perr_rate * 100:.1f}%")

        if kind == "jsonl" and art.get("primary_field") and rows_chk >= min_rows:
            emp_rate = float(art.get("empty_field_rate") or 0.0)
            dup_rate = float(art.get("duplicate_output_rate") or 0.0)
            deg_rate = float(art.get("degenerate_repeat_rate") or 0.0)
            avg_len = float(art.get("avg_output_len") or 0.0)
            pf = str(art.get("primary_field"))

            if emp_rate >= empty_abort_thr:
                add("abort", "data", "empty_outputs", f"{aname}: {pf} empty={emp_rate * 100:.0f}% (n={rows_chk})")
            elif emp_rate > 0.10:
                add("warn", "data", "some_empty_outputs", f"{aname}: {pf} empty={emp_rate * 100:.0f}%")

            if avg_len >= 12.0:
                if dup_rate >= dup_abort_thr:
                    add("abort", "data", "duplicate_collapse", f"{aname}: {pf} dup={dup_rate * 100:.0f}% (collapsed outputs)")
                elif dup_rate > 0.30:
                    add("warn", "data", "duplicate_outputs", f"{aname}: {pf} dup={dup_rate * 100:.0f}%")

            if deg_rate >= 0.30:
                add("abort", "data", "degenerate_repeat", f"{aname}: {pf} degenerate loops={deg_rate * 100:.0f}%")
            elif deg_rate > 0.10:
                add("warn", "data", "some_degenerate_repeat", f"{aname}: {pf} degenerate loops={deg_rate * 100:.0f}%")

    # 3. Spec-driven metric gates (early-stop / futility against baseline)
    metric_vals, cur_step = _extract_metric_lookup(report)
    spec_metrics = spec.get("metrics") if isinstance(spec.get("metrics"), dict) else {}
    for mname, rule in spec_metrics.items():
        if not isinstance(rule, dict):
            continue
        key = str(mname).lower()
        if key not in metric_vals:
            gated_pending.append(f"{mname}:missing")
            continue
        min_step = rule.get("min_step")
        if min_step is not None and cur_step is not None and cur_step < int(min_step):
            gated_pending.append(f"{mname}:step {cur_step}<{int(min_step)}")
            continue
        val = metric_vals[key]
        if rule.get("abort_below") is not None and val < float(rule["abort_below"]):
            add("abort", "spec", "spec_abort_below", f"{mname}={val:.4g} < abort_below {float(rule['abort_below']):.4g}")
        elif rule.get("abort_above") is not None and val > float(rule["abort_above"]):
            add("abort", "spec", "spec_abort_above", f"{mname}={val:.4g} > abort_above {float(rule['abort_above']):.4g}")
        elif rule.get("warn_below") is not None and val < float(rule["warn_below"]):
            add("warn", "spec", "spec_warn_below", f"{mname}={val:.4g} < warn_below {float(rule['warn_below']):.4g}")
        elif rule.get("warn_above") is not None and val > float(rule["warn_above"]):
            add("warn", "spec", "spec_warn_above", f"{mname}={val:.4g} > warn_above {float(rule['warn_above']):.4g}")

    req_eval_step = spec.get("require_eval_by_step")
    if req_eval_step is not None and cur_step is not None and cur_step >= int(req_eval_step):
        eval_keys = [
            k for k in metric_vals
            if k.startswith(("eval_", "val_")) or k in ("acc", "accuracy", "f1", "em", "exact_match", "pass_at_1", "pass@1")
        ]
        if not eval_keys:
            add("warn", "spec", "missing_midrun_eval", f"step={cur_step} >= require_eval_by_step({int(req_eval_step)}) with no eval metric logged")

    # 4. Off-machine RPO & disk hygiene
    sync_info = report.get("sync") if isinstance(report.get("sync"), dict) else {}
    if sync_info.get("found"):
        if not sync_info.get("ok"):
            add("warn", "sync", "sync_failed", f"watch-sync failed: {sync_info.get('error') or 'ok=false'}")
        elif sync_info.get("rpo_min") is not None and float(sync_info["rpo_min"]) > 20.0:
            add("warn", "sync", "sync_stale", f"off-machine RPO={float(sync_info['rpo_min']):.0f}m > 20m")

    disk = report.get("disk") if isinstance(report.get("disk"), dict) else {}
    if disk.get("free_gb") is not None and float(disk["free_gb"]) < 10.0:
        add("warn", "runtime", "low_disk", f"/content free disk {float(disk['free_gb']):.1f} GiB < 10 GiB")

    # Derive overall health & recommended action
    aborts = [f for f in findings if f["severity"] == "abort"]
    warns = [f for f in findings if f["severity"] == "warn"]

    if aborts:
        health = "abort"
        cats = {f["category"] for f in aborts}
        if "spec" in cats and "data" not in cats and "runtime" not in cats:
            rec = "EARLY_STOP_YIELD"
        else:
            rec = "FIX_DATA_OR_CODE"
    elif warns:
        health = "warn"
        cats = {f["category"] for f in warns}
        if "data" in cats or "metric" in cats or "setup" in cats or "pace" in cats:
            rec = "STOP_OR_ESCALATE"
        elif "runtime" in cats and (
            any(f["code"] in ("gpu_starved_cpu_bound", "silent_slow_path_fallback") for f in warns)
            or (gpus and vram_pct < 65.0 and gpu_util > 5.0)
        ):
            rec = "HOT_TUNE_RESUME"
        else:
            rec = "KEEP"
    else:
        health = "ok"
        if gpus and gpu_util > 5.0 and vram_pct > 0 and vram_pct < 65.0:
            rec = "HOT_TUNE_RESUME"
        else:
            rec = "KEEP"

    top_msgs = [f["message"] for f in (aborts + warns)[:2]]
    if top_msgs:
        summary = "; ".join(top_msgs)
    elif rec == "HOT_TUNE_RESUME":
        summary = f"VRAM only {vram_pct:.0f}% used (util={gpu_util:.0f}%) — profile bottleneck & hot-tune"
    else:
        summary = "metrics & outputs healthy"
    if len(summary) > 120:
        summary = summary[:119] + "…"

    return {
        "health": health,
        "recommended_decision": rec,
        "findings": findings,
        "gated_pending": gated_pending,
        "summary": summary,
        "current_step": cur_step,
        "latest_metrics": metric_vals,
    }


def format_inspect_report(
    report: dict[str, Any],
    evaluation: dict[str, Any],
    *,
    session: str,
    task_id: str = "",
    verbose: bool = False,
) -> str:
    """Format an exception-first patrol report: 1 line when healthy, findings-first when abnormal."""
    health = str(evaluation.get("health") or "ok").upper()
    rec = str(evaluation.get("recommended_decision") or "KEEP")
    findings = evaluation.get("findings") or []

    # Exception-first quiet mode: healthy & KEEP -> single concise line (user reads dashboard for GPU/Disk/Sync)
    if not verbose and health == "OK" and rec == "KEEP" and not findings:
        step = evaluation.get("current_step")
        log = report.get("log") or {}
        lmetrics = log.get("metrics") or {}
        key_order = ("loss", "train_loss", "eval_loss", "eval_acc", "eval_score", "reward_mean", "reward", "acc")
        mbits = []
        if step is not None:
            mbits.append(f"step={step}")
        for k in key_order:
            m = lmetrics.get(k)
            if isinstance(m, dict) and m.get("last") is not None:
                if m.get("first") is not None and int(m.get("count") or 0) >= 2:
                    mbits.append(f"{k}={m['first']:.4g}->{m['last']:.4g}")
                else:
                    mbits.append(f"{k}={m['last']:.4g}")
            if len(mbits) >= 4:
                break
        tail = (" | " + " ".join(mbits)) if mbits else ""
        return f"OK [{session}]{tail} — 正常"

    lines = [f"=== COLAB-SYNC INSPECT [{session}] | HEALTH: {health} | REC: {rec} ==="]

    # Put findings FIRST so anomalies / setup bugs are visible immediately
    if findings:
        lines.append("--- FINDINGS ---")
        for f in findings:
            lines.append(f"  [{f['severity'].upper()}/{f['category']}] {f['message']}")
    elif verbose:
        lines.append("Findings: (none — outputs & metrics look healthy)")

    fcats = {f.get("category") for f in findings}
    if verbose or "runtime" in fcats or "sync" in fcats or rec == "HOT_TUNE_RESUME":
        gpus = report.get("gpus") or []
        if gpus:
            g0 = gpus[0]
            v_u = (g0.get("vram_used_mib") or 0) / 1024.0
            v_t = (g0.get("vram_total_mib") or 0) / 1024.0
            pw_s = f"{g0.get('power_w', '?')}/{g0.get('power_limit_w')}W" if g0.get("power_limit_w") else f"{g0.get('power_w', '?')}W"
            bw_s = f" mem_bw={g0.get('mem_util_pct')}%" if g0.get("mem_util_pct") is not None else ""
            sn_s = f" ({g0.get('samples_n')}s med)" if int(g0.get("samples_n") or 1) > 1 else ""
            lines.append(
                f"GPU{sn_s}: {g0.get('name', '?')} | util={g0.get('util_pct', '?')}%{bw_s} "
                f"VRAM={v_u:.1f}/{v_t:.1f} GiB | P={pw_s} T={g0.get('temp_c', '?')}C"
            )
        renv = (report.get("provenance") or {}).get("runtime_env") or {}
        if renv.get("python") or renv.get("tuning_env"):
            inst_k = ",".join(renv.get("installed_kernels") or []) or "none"
            miss_k = ",".join(renv.get("missing_kernels") or []) or "none"
            lines.append(f"Env ({renv.get('python') or '?'}, pcpu={renv.get('job_pcpu', '?')}%): installed=[{inst_k}] missing=[{miss_k}]")
            if renv.get("tuning_env"):
                ebits = [f"{k}={v}" for k, v in list(renv["tuning_env"].items())[:8]]
                lines.append("TuningEnv: " + " | ".join(ebits))
        disk = report.get("disk") or {}
        sync_i = report.get("sync") or {}
        rpo_s = (
            f"ok={sync_i.get('ok')} rpo={sync_i.get('rpo_min')}m"
            if sync_i.get("found")
            else "NO_WATCH_SYNC"
        )
        disk_s = f"{disk.get('free_gb', '?')} GiB free ({disk.get('used_pct', '?')}% used)" if disk else "?"
        lines.append(f"Disk: {disk_s} | Sync: {rpo_s} | Dir: {report.get('remote_dir', '?')}")

    da = report.get("data_audit") or {}
    if da.get("found"):
        lines.append(
            f"DataAudit: {str(da.get('verdict') or '?').upper()} "
            f"(rows={da.get('rows_checked', 0)}, fail={da.get('fail_count', 0)}, warn={da.get('warn_count', 0)})"
            + (f" | {da.get('summary')}" if da.get("summary") else "")
        )

    setup_obj = report.get("setup") or {}
    if setup_obj.get("found") and (verbose or "setup" in fcats):
        sv = setup_obj.get("values") or {}
        sbits = [f"{k}={sv[k]}" for k in ("learning_rate", "lr", "bf16", "fp16", "eval_strategy", "packing", "max_seq_length", "max_grad_norm") if k in sv]
        if sbits:
            lines.append("Setup: " + " | ".join(sbits[:8]))

    pace = report.get("pace") or {}
    if pace and (verbose or "pace" in fcats):
        pbits = []
        prog = pace.get("progress") if isinstance(pace.get("progress"), dict) else {}
        if prog:
            pbits.append(f"{prog.get('unit','unit')}={prog.get('done')}/{prog.get('total')} ({prog.get('pct')}%)")
        if pace.get("unit_sec_recent") is not None:
            pbits.append(f"unit_sec={pace['unit_sec_recent']}s")
        if pace.get("rate_drop_ratio") is not None:
            pbits.append(f"drop={pace['rate_drop_ratio']}x")
        if pace.get("projected_stage_eta_h") is not None:
            pbits.append(f"proj_eta={pace['projected_stage_eta_h']}h")
        if pace.get("work_per_item") is not None:
            pbits.append(f"work/item={pace['work_per_item']}")
        if pace.get("boundaries"):
            pbits.append("stages=" + "->".join(str(b) for b in pace["boundaries"][-4:]))
        if pbits:
            lines.append("Pace: " + " | ".join(pbits))

    log = report.get("log") or {}
    if log.get("found"):
        if verbose or any(int(v or 0) > 0 for v in (log.get("errors") or {}).values()):
            lines.append(
                f"Log: {log.get('path')} ({log.get('size_bytes', 0)} B, age={log.get('age_min', '?')}m) "
                f"| errors={log.get('errors', {})}"
            )
        lmetrics = log.get("metrics") or {}
        if lmetrics:
            mbits = []
            for k in sorted(lmetrics.keys())[:10]:
                m = lmetrics[k]
                nf = " [NaN!]" if m.get("has_nonfinite") else ""
                if m.get("first") is not None and m.get("last") is not None:
                    mbits.append(f"{k}={m['first']:.4g}->{m['last']:.4g}(n={m['count']}){nf}")
                else:
                    mbits.append(f"{k}=?{nf}")
            lines.append("Metrics: " + " | ".join(mbits))
    elif verbose:
        lines.append("Log: (not found)")

    arts = report.get("artifacts") or []
    if arts and (verbose or "data" in fcats or "metric" in fcats or "spec" in fcats):
        lines.append("--- ARTIFACTS & DATA SANITY ---")
        for a in arts:
            aname = Path(str(a.get("path") or "?")).name
            kind = a.get("kind", "?")
            if kind == "jsonl":
                pf = a.get("primary_field") or "-"
                lines.append(
                    f"  {aname} [jsonl, lines={a.get('total_lines', 0)}, age={a.get('age_min', '?')}m] "
                    f"parse_err={a.get('parse_error_rate', 0)*100:.1f}% "
                    f"empty({pf})={a.get('empty_field_rate', 0)*100:.1f}% "
                    f"dup={a.get('duplicate_output_rate', 0)*100:.1f}% "
                    f"loop={a.get('degenerate_repeat_rate', 0)*100:.1f}%"
                )
                ns = a.get("numeric_summary") or {}
                if ns:
                    nb = [f"{k}={v['mean']:.4g}(±{v['std']:.3g},0s={v['zero_rate']*100:.0f}%)" for k, v in list(ns.items())[:5]]
                    lines.append("    nums: " + " | ".join(nb))
            elif kind == "json":
                ms = a.get("metrics") or {}
                mb = [f"{k}={v:.4g}" for k, v in list(ms.items())[:6]]
                lines.append(
                    f"  {aname} [json, age={a.get('age_min', '?')}m] "
                    f"parse_err={a.get('parse_errors', 0)} | {', '.join(mb) if mb else '(no numeric keys)'}"
                )
            elif kind == "csv":
                lines.append(
                    f"  {aname} [csv, lines={a.get('total_lines', 0)}, age={a.get('age_min', '?')}m] "
                    f"parse_err={a.get('parse_error_rate', 0)*100:.1f}% empty_cells={a.get('empty_cell_rate', 0)*100:.1f}%"
                )
            for idx, sm in enumerate((a.get("samples") or [])[:3], 1):
                lines.append(f"    sample[{idx}]: {sm}")
    elif verbose:
        lines.append("Artifacts: (none discovered under remote_dir)")

    if evaluation.get("gated_pending"):
        lines.append("Spec gates pending: " + ", ".join(evaluation["gated_pending"]))

    if verbose:
        tgt_task = task_id or session
        note_q = shlex.quote(str(evaluation.get("summary") or ""))
        lines.append(
            f"Board update: colab-board progress {tgt_task} --health {evaluation['health']} --health-note {note_q}"
        )
    return "\n".join(lines)


def format_inspect_packet(
    report: dict[str, Any],
    evaluation: dict[str, Any],
    *,
    session: str,
    task_id: str = "",
    spec_file_path: str = "",
    spec_file_excerpt: str = "",
) -> str:
    """Format a compact First-Unit Adversarial Audit Evidence Packet (5 raw artifacts + red-team prompt)."""
    health = str(evaluation.get("health") or "ok").upper()
    rec = str(evaluation.get("recommended_decision") or "KEEP")
    lines = [
        f"# FIRST-UNIT AUDIT PACKET [{session}]" + (f" (task={task_id})" if task_id else ""),
        f"UTC: {report.get('utc_time', '?')} | Mechanical Health: {health} | Rec: {rec} | Dir: {report.get('remote_dir', '?')}",
        "",
        "## 1. Execution Provenance (Actual Runtime vs Intended Spec)",
    ]
    prov = report.get("provenance") if isinstance(report.get("provenance"), dict) else {}
    git_i = prov.get("git") if isinstance(prov.get("git"), dict) else {}
    if git_i.get("head"):
        lines.append(f"- Git: HEAD={git_i['head']} (dirty_files={git_i.get('dirty_files', 0)})")
    cmds = prov.get("job_cmdlines") or []
    if cmds:
        for c in cmds[:3]:
            lines.append(f"- Active CMD [pid={c.get('pid')} pcpu={c.get('pcpu','?')}% etime={c.get('etime')}]: `{c.get('cmd')}`")
    else:
        lines.append("- Active CMD: (none detected)")
    renv = prov.get("runtime_env") if isinstance(prov.get("runtime_env"), dict) else {}
    if renv.get("python"):
        lines.append(
            f"- Active Python Env (`{renv['python']}`): installed={renv.get('installed_kernels') or []} "
            f"| missing={renv.get('missing_kernels') or []}"
        )
    if renv.get("tuning_env"):
        lines.append("- Active Tuning Env: " + ", ".join(f"{k}={v!r}" for k, v in list(renv["tuning_env"].items())[:12]))
    gpus_p = report.get("gpus") or []
    if gpus_p and isinstance(gpus_p[0], dict):
        g0 = gpus_p[0]
        lines.append(
            f"- On-Machine GPU ({g0.get('samples_n', 1)}s med): {g0.get('name', '?')} | "
            f"util={g0.get('util_pct')}% (range {g0.get('util_min')}..{g0.get('util_max')}%) | "
            f"mem_bw={g0.get('mem_util_pct')}% | vram={g0.get('vram_used_mib')}/{g0.get('vram_total_mib')} MiB | "
            f"power={g0.get('power_w')}/{g0.get('power_limit_w')}W ({g0.get('power_pct')}% TDP)"
        )

    setup_obj = report.get("setup") if isinstance(report.get("setup"), dict) else {}
    all_sv = setup_obj.get("all_values") if isinstance(setup_obj.get("all_values"), dict) else {}
    sv = setup_obj.get("values") if isinstance(setup_obj.get("values"), dict) else {}
    merged_cfg = dict(all_sv)
    merged_cfg.update(sv)
    if merged_cfg:
        cfg_pairs = [f"{k}={merged_cfg[k]!r}" for k in sorted(merged_cfg.keys())[:24]]
        lines.append(f"- Resolved Config ({', '.join(setup_obj.get('files') or [])}): " + ", ".join(cfg_pairs))
    elif prov.get("cli_args"):
        cli_pairs = [f"{k}={v!r}" for k, v in list(prov["cli_args"].items())[:20]]
        lines.append("- Parsed CLI Args: " + ", ".join(cli_pairs))
    else:
        lines.append("- Resolved Config: (none found — verify log head below or emit RESOLVED_CONFIG: {...})")

    if spec_file_excerpt:
        lines.append(f"- Intended Spec ({spec_file_path}):")
        lines.append("```")
        lines.append(spec_file_excerpt.rstrip())
        lines.append("```")

    lines.append("")
    lines.append("## 2. Work-Unit, Stage Boundaries & Projected Stage ETA")
    pace = report.get("pace") if isinstance(report.get("pace"), dict) else {}
    prog = pace.get("progress") if isinstance(pace.get("progress"), dict) else {}
    lines.append(
        "- Progress: "
        + (f"{prog.get('done')}/{prog.get('total')} {prog.get('unit')} ({prog.get('pct')}%)" if prog else "(no X/Y progress parsed)")
        + f" | Boundaries: {' -> '.join(pace.get('boundaries') or ['(none)'])}"
    )
    lines.append(
        f"- Unit Pace: first={pace.get('unit_sec_first')}s recent={pace.get('unit_sec_recent')}s "
        f"| drop={pace.get('rate_drop_ratio')}x | work/item={pace.get('work_per_item')} "
        f"| proj_rem_eta={pace.get('projected_stage_eta_h')}h (proj_total={pace.get('projected_stage_total_h')}h)"
    )

    lines.append("")
    lines.append("## 3. Pre-Flight Data Audit & Mechanical Findings")
    da = report.get("data_audit") if isinstance(report.get("data_audit"), dict) else {}
    if da.get("found"):
        g_extra = f", group_cliff={da['group_length_ratio']:.1f}x ({da.get('group_field')})" if float(da.get("group_length_ratio") or 0) >= 1.5 else ""
        lines.append(
            f"- data_audit.json: {str(da.get('verdict') or '?').upper()} "
            f"(rows={da.get('rows_checked', 0)}, tok_p95={da.get('tok_len_p95', 0)}{g_extra}) | {da.get('summary', '')}"
        )
    else:
        lines.append("- data_audit.json: (missing)")

    findings = evaluation.get("findings") or []
    if findings:
        for f in findings:
            lines.append(f"- [{f['severity'].upper()}/{f['category']}] {f['message']}")
    else:
        lines.append("- Mechanical Findings: (none)")

    lines.append("")
    lines.append("## 4. Metrics & Log Head/Tail")
    log = report.get("log") if isinstance(report.get("log"), dict) else {}
    lmetrics = log.get("metrics") or {}
    if lmetrics:
        mb = [
            f"{k}={m['first']:.4g}->{m['last']:.4g}(n={m['count']})"
            for k, m in sorted(lmetrics.items())[:10]
            if isinstance(m, dict) and m.get("first") is not None and m.get("last") is not None
        ]
        if mb:
            lines.append("- Metrics: " + " | ".join(mb))
    head = log.get("head") or []
    if head:
        lines.append("- Log Head:")
        for ln in head[:6]:
            lines.append(f"  | {ln}")
    tail = log.get("tail") or []
    if tail:
        lines.append("- Log Tail:")
        for ln in tail[-8:]:
            lines.append(f"  | {ln}")

    lines.append("")
    lines.append("## 5. Raw Input -> Output Samples (Unedited)")
    arts = report.get("artifacts") or []
    any_samples = False
    for a in arts[:3]:
        aname = Path(str(a.get("path") or "?")).name
        slist = (a.get("samples") or [])[:3]
        if slist:
            any_samples = True
            lines.append(f"- Artifact `{aname}` (lines={a.get('total_lines', '?')}):")
            for idx, sm in enumerate(slist, 1):
                lines.append(f"  {idx}. {sm}")
    if not any_samples:
        lines.append("- (no artifact samples discovered yet)")

    lines.extend([
        "",
        "## Adversarial Red-Team Audit Prompt (Fresh Read-Only Reviewer)",
        "> Assume this run contains a silent bug that will invalidate the paper or waste 50+ CU. "
        "Diff Section 1 (actual cmdline + resolved config) against the intended experiment YAML/spec; "
        "back-calculate Section 2 (queries/items per unit x total units vs expected complexity & 12h VM budget); "
        "inspect Section 5 raw samples for semantic, template, cache, or eval-parser defects. "
        "Verdict MUST be `PASS` (prove why) or `STOP: <exact bug + evidence>`.",
    ])
    return "\n".join(lines)


def _resolve_task_for_session(sess: str) -> str:
    """Best-effort lookup of active task_id matching `sess` in board.json."""
    try:
        with cb.locked_board(write=False) as st:
            for tid, rec in (st.get("active") or {}).items():
                if isinstance(rec, dict) and rec.get("session") == sess:
                    return str(tid)
    except Exception:
        pass
    return ""


def _sync_patch_from_inspect(sync_info: dict[str, Any]) -> dict[str, Any] | None:
    """Convert `report['sync']` from `colab-sync inspect` into a `sync_status.json` patch."""
    if not isinstance(sync_info, dict) or not sync_info.get("found"):
        return None
    ok_flag = bool(sync_info.get("ok"))
    rc_val = int(sync_info.get("rc") if sync_info.get("rc") is not None else (0 if ok_flag else 1))
    ok_at = float(sync_info.get("last_ok_epoch") or 0.0)
    att_at = float(sync_info.get("last_attempt_epoch") or 0.0) or ok_at
    if ok_flag:
        st_name = "ok"
    elif rc_val == 0 and ok_at <= 0:
        st_name = "wait_src"
    else:
        st_name = "err"
    ok_utc = str(sync_info.get("last_ok_utc") or "").strip()
    if not ok_utc and ok_at > 0:
        ok_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ok_at))
    att_utc = str(sync_info.get("last_attempt_utc") or "").strip()
    if not att_utc and att_at > 0:
        att_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(att_at))
    return {
        "status": st_name,
        "rc": rc_val,
        "cycle": int(sync_info.get("cycle") or 0),
        "elapsed_sec": int(sync_info.get("elapsed_sec") or 0),
        "last_attempt_at": att_at,
        "last_attempt_utc": att_utc,
        "last_ok_at": ok_at,
        "last_ok_utc": ok_utc,
        "src": str(sync_info.get("src") or ""),
        "dst": str(sync_info.get("dst") or ""),
        "detail": str(sync_info.get("detail") or sync_info.get("error") or "")[:120],
        "status_path": str(sync_info.get("path") or ""),
        "every_min": float(sync_info.get("every_min") or 0.0),
        "final": bool(sync_info.get("final", False)),
    }


def cmd_inspect(args: argparse.Namespace) -> int:
    sess = args.session
    acct = _resolve_sess_acct(sess, account=getattr(args, "account", ""))
    _check_session_owner(sess, allow_team=getattr(args, "allow_team", False), account=acct)

    task_id = getattr(args, "task", "") or _resolve_task_for_session(sess)
    remote_dir = args.remote_dir
    if not remote_dir:
        remote_dir = f"/content/{task_id}" if task_id else f"/content/{sess}"

    local_spec: dict[str, Any] | None = None
    if getattr(args, "local_spec", None):
        lp = Path(args.local_spec).expanduser()
        if not lp.is_file():
            print(f"ERROR: --local-spec file not found: {lp}", file=sys.stderr)
            return 2
        try:
            loaded = json.loads(lp.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("spec must be a JSON object")
            local_spec = loaded
        except Exception as exc:
            print(f"ERROR: invalid --local-spec JSON: {exc}", file=sys.stderr)
            return 2

    extra_keys = list((local_spec.get("metrics") or {}).keys()) if isinstance(local_spec, dict) and isinstance(local_spec.get("metrics"), dict) else []
    script = _build_inspect_probe_script(
        remote_dir=remote_dir,
        log_path=args.log or "",
        artifact_globs=list(args.artifact or []),
        spec_path=args.spec or "",
        samples=args.samples,
        tail_lines=args.tail_lines,
        extra_metric_keys=extra_keys,
        gpu_samples=getattr(args, "gpu_samples", 5),
    )
    r = _ssh_run_with_429_retry(
        sess,
        "python3 -",
        account=acct,
        input_bytes=script.encode("utf-8"),
        timeout=args.timeout,
        retry_delay=args.retry_delay,
    )
    out = r.stdout.decode("utf-8", errors="ignore") if isinstance(r.stdout, bytes) else (r.stdout or "")
    err = r.stderr.decode("utf-8", errors="ignore") if isinstance(r.stderr, bytes) else (r.stderr or "")
    if r.returncode != 0:
        print(f"ERROR: inspect SSH failed on {sess} (rc={r.returncode}): {err.strip() or out.strip()}", file=sys.stderr)
        return r.returncode or 1

    raw_json = ""
    for ln in reversed(out.splitlines()):
        if INSPECT_JSON_MARKER in ln:
            raw_json = ln.split(INSPECT_JSON_MARKER, 1)[1].strip()
            break
    if not raw_json:
        print(f"ERROR: inspect probe returned no payload on {sess}. stdout={out[-300:]!r}", file=sys.stderr)
        return 1

    report = json.loads(raw_json)
    evaluation = evaluate_inspect_report(report, spec_override=local_spec)

    # Always refresh local sync_status.json cache when inspect reads a live last_sync.json
    try:
        spatch = _sync_patch_from_inspect(report.get("sync") or {})
        if spatch:
            cb.upsert_sync_entry(
                session=sess,
                task_id=task_id,
                endpoint=cb.lookup_local_endpoint(sess, account=acct),
                account=acct,
                alive=True,
                sync_patch=spatch,
            )
    except Exception:
        pass

    if getattr(args, "update_board", False):
        target_tid = task_id or sess
        cb.update_task_health(
            target_tid,
            health=evaluation["health"],
            health_note=evaluation["summary"],
            session=sess,
        )

    gcp_tgt = cb.resolve_gcp_target(sess)
    payload_out: dict[str, Any] = {
        "session": sess,
        "task": task_id,
        "provider": "gcp" if gcp_tgt is not None else "colab",
        "report": report,
        "evaluation": evaluation,
    }
    save_rep = (getattr(args, "save_report", "") or "").strip()
    if save_rep:
        sp_out = Path(save_rep).expanduser().resolve()
        sp_out.parent.mkdir(parents=True, exist_ok=True)
        sp_out.write_text(json.dumps(payload_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    want_packet = bool(getattr(args, "packet", False))
    packet_out = (getattr(args, "packet_out", "") or "").strip()
    packet_text = ""
    if want_packet or packet_out:
        sf_path = (getattr(args, "spec_file", "") or "").strip()
        sf_excerpt = ""
        if sf_path:
            sfp = Path(sf_path).expanduser()
            if sfp.is_file():
                raw_sf = sfp.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]
                sf_excerpt = "\n".join(raw_sf)[:2400]
            else:
                sf_excerpt = f"(spec file not found: {sfp})"
        packet_text = format_inspect_packet(
            report,
            evaluation,
            session=sess,
            task_id=task_id,
            spec_file_path=sf_path,
            spec_file_excerpt=sf_excerpt,
        )
        if packet_out:
            po = Path(packet_out).expanduser().resolve()
            po.parent.mkdir(parents=True, exist_ok=True)
            po.write_text(packet_text + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload_out, ensure_ascii=False, indent=2))
    elif want_packet:
        print(packet_text)
    else:
        print(format_inspect_report(report, evaluation, session=sess, task_id=task_id, verbose=bool(getattr(args, "verbose", False))))
    return 0


def build_patrol_prompt(
    *,
    session: str,
    task_id: str = "",
    spec_file: str = "",
    remote_dir: str = "",
    local_dest: str = "",
    analyze_cmd: str = "",
) -> str:
    """Return a zero-checklist, maximum-pressure 30m incremental pull + direct on-machine Owner Patrol Prompt."""
    tid = task_id or session
    rdir = remote_dir or f"/content/{tid}"
    dest = local_dest or f"./local_results/{tid}"
    spec_flag = f" --spec-file {shlex.quote(spec_file)}" if spec_file else ""
    analyze_flag = f" --analyze-cmd {shlex.quote(analyze_cmd)}" if analyze_cmd else ""
    return (
        f"你是 [{session}]（任务 `{tid}`，目录 `{rdir}`）的唯一责任人（Owner），**绝不是看门狗，更绝不准只看服务器状态或面板糊弄过关**。**数据才是唯一交付物**，"
        "默认有罪推定：此刻本地拉到的增量数据可能静默崩坏、训练/评测可能在无效空转、真机可能正在严重浪费算力或走次优慢路径，直到你用**本地真数据实测 + 真机硬核证据**推翻为止。\n"
        f"1. **先把增量数据拉回本地实测（每 30 分钟必做）**：先执行 `colab-sync pull -s {session} --dest {dest}{analyze_flag} --update-board`，"
        "用本地 Python/评测脚本直接实测这次**新增落盘的样本、分布、指标曲线与解析输出**——绝不拿远端摘要或旧缓存代替真实增量数据检验。\n"
        f"2. **再直接上真机查底层状态**：执行 `colab-sync inspect -s {session} --remote-dir {rdir} --update-board`（必要时加 `--packet{spec_flag}` 或直接 SSH），"
        "连续多秒核查真机 GPU/显存带宽/功耗/CPU 是否真正打满、真实 Python 环境加速核与生效配置是否偏离实验设计、当前卡型与调度是否严重吃亏。\n"
        "3. **查到问题立刻处置（不要等用户问）**：确定性故障、数据/格式异常、静默降级或等价性能优化，保全 checkpoint 后立刻修/改/重跑（必要时止损）并简报「问题 → 根因证据 → 动作与实测对比」；"
        "会改写实验语义的优化或科学早停，立刻带量化 ROI 找用户拍板。\n"
        "4. **静默铁律**：只有当你既完成**本地增量数据实测**、又在**真机底层**验证零缺陷且无显著提速空间时，才只回复一行：`正常（增量产出与关键指标摘要）。` 绝不刷屏废话。"
    )


def cmd_patrol_prompt(args: argparse.Namespace) -> int:
    sess = args.session.strip()
    tid = (getattr(args, "task", "") or "").strip() or _resolve_task_for_session(sess)
    prompt = build_patrol_prompt(
        session=sess,
        task_id=tid,
        spec_file=(getattr(args, "spec_file", "") or "").strip(),
        remote_dir=(getattr(args, "remote_dir", "") or "").strip(),
        local_dest=(getattr(args, "dest", "") or "").strip(),
        analyze_cmd=(getattr(args, "analyze_cmd", "") or "").strip(),
    )
    print(prompt)
    return 0


DATA_AUDIT_JSON_MARKER = "DATA_AUDIT_JSON:"


def _build_data_audit_script(cfg: dict[str, Any]) -> str:
    """Build a self-contained Python dataset & contract audit probe (local or remote VM)."""
    cfg_json = json.dumps(cfg, ensure_ascii=False)
    template = r'''import collections, csv, datetime, hashlib, json, math, os, re, sys
from pathlib import Path

CFG = json.loads(__CFG_JSON__)
MAX_ROWS = int(CFG.get("max_rows", 5000))
SAMPLES_N = max(0, min(10, int(CFG.get("samples", 3))))
SUPPORTED_EXTS = {".jsonl", ".json", ".csv", ".tsv", ".parquet"}

PROMPT_CANDS = ("prompt", "question", "instruction", "input", "query", "problem", "context", "text")
TARGET_CANDS = ("completion", "response", "output", "answer", "target", "chosen", "solution")
LABEL_CANDS = ("label", "gold", "ground_truth", "ground_truth_answer", "target_label", "class", "answer")
MSG_CANDS = ("messages", "conversations", "dialogue")

def _trunc(s, n=180):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else (s[: n - 1] + "…")

def _norm_text(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()

def _is_nonfinite(v):
    return isinstance(v, float) and (math.isnan(v) or math.isinf(v))

def _is_degenerate_repeat(text):
    s = str(text or "").strip()
    if len(s) < 60:
        return False
    if re.search(r"(.)\1{24,}", s):
        return True
    toks = s.split()
    if len(toks) >= 24:
        grams = [tuple(toks[i:i+4]) for i in range(len(toks) - 3)]
        if grams and (len(set(grams)) / len(grams)) < 0.25:
            return True
    return False

def _pctile(vals, p):
    if not vals:
        return 0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]

def _len_summary(vals):
    if not vals:
        return {"count": 0, "min": 0, "p50": 0, "p95": 0, "p99": 0, "max": 0}
    return {
        "count": len(vals),
        "min": min(vals),
        "p50": _pctile(vals, 50),
        "p95": _pctile(vals, 95),
        "p99": _pctile(vals, 99),
        "max": max(vals),
    }

def _resolve_files(path_str):
    p = Path(path_str).expanduser()
    if p.is_file():
        return [p]
    if p.is_dir():
        found = []
        for sub in sorted(p.rglob("*")):
            if sub.is_file() and sub.suffix.lower() in SUPPORTED_EXTS and not sub.name.startswith("."):
                found.append(sub)
        return found
    return []

def _load_records(path_str, max_rows):
    files = _resolve_files(path_str)
    if not files:
        return [], 0, 0, [f"path not found or no supported files: {path_str}"], []
    rows = []
    parse_err = 0
    total_seen = 0
    notes = []
    used_files = [str(f) for f in files[:20]]
    limit = max_rows if max_rows > 0 else 10**9

    for fp in files:
        if len(rows) + parse_err >= limit:
            break
        ext = fp.suffix.lower()
        if ext == ".jsonl":
            with fp.open("r", encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    total_seen += 1
                    if len(rows) + parse_err >= limit:
                        continue
                    try:
                        obj = json.loads(ln)
                        if isinstance(obj, dict):
                            rows.append(obj)
                        else:
                            rows.append({"value": obj})
                    except Exception:
                        parse_err += 1
        elif ext == ".json":
            try:
                obj = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(obj, list):
                    for item in obj:
                        total_seen += 1
                        if len(rows) + parse_err >= limit:
                            continue
                        rows.append(item if isinstance(item, dict) else {"value": item})
                elif isinstance(obj, dict):
                    wrapped = None
                    for k in ("data", "rows", "examples", "items", "records"):
                        if isinstance(obj.get(k), list):
                            wrapped = obj[k]
                            break
                    if wrapped is not None:
                        for item in wrapped:
                            total_seen += 1
                            if len(rows) + parse_err >= limit:
                                continue
                            rows.append(item if isinstance(item, dict) else {"value": item})
                    else:
                        total_seen += 1
                        rows.append(obj)
                else:
                    parse_err += 1
            except Exception as exc:
                parse_err += 1
                notes.append(f"{fp.name}: json parse error ({exc})")
        elif ext in (".csv", ".tsv"):
            delim = "\t" if ext == ".tsv" else ","
            try:
                with fp.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
                    reader = csv.DictReader(fh, delimiter=delim)
                    for row in reader:
                        total_seen += 1
                        if len(rows) + parse_err >= limit:
                            continue
                        if None in row:
                            parse_err += 1
                        rows.append({k: v for k, v in row.items() if k is not None})
            except Exception as exc:
                parse_err += 1
                notes.append(f"{fp.name}: csv parse error ({exc})")
        elif ext == ".parquet":
            loaded_pq = False
            try:
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(str(fp))
                total_seen += int(pf.metadata.num_rows or 0)
                rem = max(0, limit - (len(rows) + parse_err))
                if rem > 0:
                    tbl = pf.read()
                    if len(tbl) > rem:
                        tbl = tbl.slice(0, rem)
                    rows.extend(tbl.to_pylist())
                loaded_pq = True
            except ImportError:
                pass
            except Exception as exc:
                parse_err += 1
                notes.append(f"{fp.name}: pyarrow error ({exc})")
                loaded_pq = True
            if not loaded_pq:
                try:
                    import pandas as pd
                    df = pd.read_parquet(str(fp))
                    total_seen += len(df)
                    rem = max(0, limit - (len(rows) + parse_err))
                    if rem > 0:
                        rows.extend(df.head(rem).to_dict(orient="records"))
                    loaded_pq = True
                except Exception as exc:
                    parse_err += 1
                    notes.append(f"{fp.name}: parquet requires pyarrow or pandas ({exc})")
    return rows, total_seen, parse_err, notes, used_files

def _detect_fields(rows):
    sample = rows[:50]
    mfield = CFG.get("messages_field") or ""
    pfield = CFG.get("prompt_field") or ""
    tfield = CFG.get("target_field") or ""
    lfield = CFG.get("label_field") or ""
    if not mfield:
        for c in MSG_CANDS:
            if any(isinstance(r.get(c), list) for r in sample):
                mfield = c
                break
    if not pfield and not mfield:
        for c in PROMPT_CANDS:
            if any(c in r for r in sample):
                pfield = c
                break
    if not tfield and not mfield:
        for c in TARGET_CANDS:
            if any(c in r and c != pfield for r in sample):
                tfield = c
                break
    if not lfield:
        for c in LABEL_CANDS:
            if any(c in r and c != pfield for r in sample):
                lfield = c
                break
    return mfield, pfield, tfield, lfield

def _extract_ptl(row, mfield, pfield, tfield, lfield):
    prompt_s = ""
    target_s = ""
    label_s = ""
    msg_err = ""
    if mfield:
        msgs = row.get(mfield)
        if not isinstance(msgs, list) or not msgs:
            msg_err = "missing_or_empty_messages"
        else:
            p_parts = []
            t_parts = []
            for m in msgs:
                if not isinstance(m, dict):
                    msg_err = "non_dict_message"
                    continue
                role = str(m.get("role") or m.get("from") or "").strip().lower()
                content = m.get("content") if "content" in m else m.get("value")
                if isinstance(content, list):
                    content = " ".join(str(x.get("text", x) if isinstance(x, dict) else x) for x in content)
                cstr = str(content or "").strip()
                if role in ("assistant", "gpt", "model"):
                    t_parts.append(cstr)
                elif role in ("user", "human", "system", "tool"):
                    p_parts.append(f"{role}: {cstr}")
                else:
                    msg_err = f"unknown_role:{role or '?'}"
            prompt_s = "\n".join(x for x in p_parts if x).strip()
            target_s = "\n".join(x for x in t_parts if x).strip()
    else:
        if pfield and pfield in row and row.get(pfield) is not None:
            prompt_s = str(row.get(pfield)).strip()
        if tfield and tfield in row and row.get(tfield) is not None:
            target_s = str(row.get(tfield)).strip()
    if lfield and lfield in row and row.get(lfield) is not None:
        label_s = str(row.get(lfield)).strip()
    return prompt_s, target_s, label_s, msg_err

def _count_nonfinite(obj):
    if isinstance(obj, float):
        return 1 if _is_nonfinite(obj) else 0
    if isinstance(obj, dict):
        return sum(_count_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_nonfinite(v) for v in obj)
    return 0

rows, total_seen, parse_err, notes, used_files = _load_records(CFG["dataset"], MAX_ROWS)
mfield, pfield, tfield, lfield = _detect_fields(rows)

n_ok = len(rows)
n_chk = n_ok + parse_err
key_counter = collections.Counter()
missing_req = 0
empty_prompt = 0
empty_target = 0
prompt_eq_target = 0
degen_repeat = 0
nonfinite_cnt = 0
msg_errors = 0

prompt_lens = []
target_lens = []
pair_hashes = set()
dup_cnt = 0
prompt_to_targets = collections.defaultdict(set)
prompt_orig_example = {}
label_counts = collections.Counter()
norm_prompts_train = set()
samples = []

GROUP_CANDS = ("dataset", "subset", "benchmark", "source", "task", "domain", "split", "category")
group_req = str(CFG.get("group_by") or "auto").strip()
gfield = ""
if group_req.lower() not in ("", "none", "off", "false"):
    if group_req.lower() == "auto":
        for gc in GROUP_CANDS:
            vals_g = [str(r.get(gc)).strip() for r in rows if gc in r and r.get(gc) is not None and str(r.get(gc)).strip()]
            if n_ok > 0 and len(vals_g) >= max(5, int(0.8 * n_ok)):
                uniq_g = set(vals_g)
                if 2 <= len(uniq_g) <= 30:
                    gfield = gc
                    break
    else:
        gfield = group_req

group_char_lens = collections.defaultdict(list)
req_fields = [f for f in (mfield, pfield, tfield, lfield) if f]
for idx, r in enumerate(rows):
    nonfinite_cnt += _count_nonfinite(r)
    key_counter[tuple(sorted(r.keys()))] += 1
    if req_fields and any(f not in r for f in req_fields):
        missing_req += 1
    p_s, t_s, l_s, merr = _extract_ptl(r, mfield, pfield, tfield, lfield)
    if merr:
        msg_errors += 1
    if mfield or pfield:
        if not p_s:
            empty_prompt += 1
        else:
            prompt_lens.append(len(p_s))
    if mfield or tfield:
        if not t_s:
            empty_target += 1
        else:
            target_lens.append(len(t_s))
            if _is_degenerate_repeat(t_s):
                degen_repeat += 1
    if p_s and t_s and _norm_text(p_s) == _norm_text(t_s):
        prompt_eq_target += 1

    np_s = _norm_text(p_s)
    nt_s = _norm_text(t_s or l_s)
    if np_s:
        norm_prompts_train.add(np_s)
        if nt_s:
            prompt_to_targets[np_s].add(nt_s)
            if np_s not in prompt_orig_example:
                prompt_orig_example[np_s] = _trunc(p_s, 90)
    if lfield and l_s:
        label_counts[l_s] += 1
    if gfield and gfield in r and r.get(gfield) is not None:
        gv = str(r.get(gfield)).strip()
        if gv:
            group_char_lens[gv].append(len(p_s) + len(t_s))

    sig_src = f"{np_s}\x1f{nt_s}" if (np_s or nt_s) else json.dumps(r, sort_keys=True, ensure_ascii=False, default=str)
    h = hashlib.sha256(sig_src.encode("utf-8", errors="ignore")).hexdigest()[:20]
    if h in pair_hashes:
        dup_cnt += 1
    else:
        pair_hashes.add(h)

    if len(samples) < SAMPLES_N:
        rec_s = {"index": idx}
        if p_s:
            rec_s["prompt"] = _trunc(p_s, 140)
        if t_s:
            rec_s["target"] = _trunc(t_s, 140)
        if l_s and l_s != t_s:
            rec_s["label"] = _trunc(l_s, 60)
        if not p_s and not t_s:
            rec_s["raw"] = _trunc(json.dumps(r, ensure_ascii=False, default=str), 180)
        samples.append(rec_s)

conflict_prompts = [k for k, v in prompt_to_targets.items() if len(v) >= 2]
conflict_set = set(conflict_prompts)
conflict_rows = sum(1 for r in rows if _norm_text(_extract_ptl(r, mfield, pfield, tfield, lfield)[0]) in conflict_set)
conflict_samples = [
    {"prompt": prompt_orig_example.get(k, k[:80]), "distinct_targets": sorted(list(prompt_to_targets[k]))[:3]}
    for k in conflict_prompts[:3]
]

group_len = {}
if gfield and group_char_lens:
    g_stats = {}
    means_sig = []
    for gk, glens in sorted(group_char_lens.items(), key=lambda kv: -len(kv[1]))[:20]:
        if not glens:
            continue
        mean_v = round(sum(glens) / len(glens), 1)
        g_stats[gk] = {
            "count": len(glens),
            "mean": mean_v,
            "p50": _pctile(glens, 50),
            "p95": _pctile(glens, 95),
            "max": max(glens),
        }
        if len(glens) >= 5 and mean_v > 0:
            means_sig.append((mean_v, gk))
    ratio_v = 0.0
    max_g = ""
    min_g = ""
    if len(means_sig) >= 2:
        means_sig.sort()
        min_v, min_g = means_sig[0]
        max_v, max_g = means_sig[-1]
        if min_v > 0:
            ratio_v = round(max_v / min_v, 2)
    group_len = {
        "field": gfield,
        "groups": g_stats,
        "max_mean_ratio": ratio_v,
        "longest_group": max_g,
        "shortest_group": min_g,
    }

label_dist = {}
if lfield and label_counts:
    tot_l = sum(label_counts.values())
    top5 = label_counts.most_common(5)
    label_dist = {
        "field": lfield,
        "non_empty": tot_l,
        "unique_count": len(label_counts),
        "top1_rate": round(top5[0][1] / tot_l, 4) if tot_l else 0.0,
        "top_values": [[_trunc(k, 40), c] for k, c in top5],
    }

eval_check = {"enabled": False}
if CFG.get("eval_dataset"):
    erows, etotal, eparse, enotes, efiles = _load_records(CFG["eval_dataset"], MAX_ROWS)
    em, ep, et, el = _detect_fields(erows) if erows else (mfield, pfield, tfield, lfield)
    overlap_cnt = 0
    overlap_samples = []
    for er in erows:
        ep_s, et_s, el_s, _ = _extract_ptl(er, em, ep, et, el)
        nep = _norm_text(ep_s)
        net = _norm_text(et_s or el_s)
        sig_src = f"{nep}\x1f{net}" if (nep or net) else json.dumps(er, sort_keys=True, ensure_ascii=False, default=str)
        eh = hashlib.sha256(sig_src.encode("utf-8", errors="ignore")).hexdigest()[:20]
        if (nep and nep in norm_prompts_train) or (eh in pair_hashes):
            overlap_cnt += 1
            if len(overlap_samples) < 3:
                overlap_samples.append(_trunc(ep_s or str(er), 100))
    eval_check = {
        "enabled": True,
        "path": str(CFG["eval_dataset"]),
        "files": efiles,
        "rows_checked": len(erows),
        "parse_errors": eparse,
        "overlap_count": overlap_cnt,
        "overlap_rate": round(overlap_cnt / len(erows), 4) if erows else 0.0,
        "overlap_samples": overlap_samples,
        "notes": enotes,
    }

tok_check = {"enabled": False}
tok_name = str(CFG.get("tokenizer") or "").strip()
max_seq_len = int(CFG.get("max_seq_len") or 0)
if tok_name:
    tok_check = {"enabled": True, "tokenizer": tok_name, "max_seq_len": max_seq_len}
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok_name, trust_remote_code=bool(CFG.get("trust_remote_code")))
        has_tpl = bool(getattr(tok, "chat_template", None))
        pad_eq_eos = (tok.pad_token_id is not None and tok.eos_token_id is not None and tok.pad_token_id == tok.eos_token_id)
        tok_check["has_chat_template"] = has_tpl
        tok_check["pad_token_id"] = tok.pad_token_id
        tok_check["eos_token_id"] = tok.eos_token_id
        tok_check["pad_equals_eos"] = pad_eq_eos
        tok_check["chat_template_missing_for_messages"] = bool(mfield and not has_tpl)

        tok_limit = min(len(rows), int(CFG.get("tokenizer_rows", 500)))
        full_lens = []
        prompt_tok_lens = []
        trunc_cnt = 0
        no_sup_cnt = 0
        comp_trunc_cnt = 0
        missing_eos_cnt = 0
        decoded_samples = []

        for r in rows[:tok_limit]:
            p_s, t_s, _, _ = _extract_ptl(r, mfield, pfield, tfield, lfield)
            full_ids = None
            p_ids = None
            if mfield and has_tpl and isinstance(r.get(mfield), list):
                msgs = r[mfield]
                try:
                    full_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
                    non_asst = [m for m in msgs if isinstance(m, dict) and str(m.get("role") or "").lower() != "assistant"]
                    if non_asst:
                        p_ids = tok.apply_chat_template(non_asst, tokenize=True, add_generation_prompt=True)
                except Exception:
                    full_ids = None
            if full_ids is None:
                p_ids = tok.encode(p_s, add_special_tokens=True) if p_s else []
                sep = "\n" if (p_s and t_s) else ""
                full_ids = tok.encode(f"{p_s}{sep}{t_s}", add_special_tokens=True)
            if isinstance(full_ids, dict) and "input_ids" in full_ids:
                full_ids = full_ids["input_ids"]
            if isinstance(p_ids, dict) and "input_ids" in p_ids:
                p_ids = p_ids["input_ids"]
            flen = len(full_ids or [])
            plen = len(p_ids or [])
            full_lens.append(flen)
            prompt_tok_lens.append(plen)
            if tok.eos_token_id is not None and full_ids and full_ids[-1] != tok.eos_token_id:
                missing_eos_cnt += 1
            if max_seq_len > 0:
                if flen > max_seq_len:
                    trunc_cnt += 1
                    if plen >= max_seq_len:
                        no_sup_cnt += 1
                    else:
                        comp_trunc_cnt += 1
            if len(decoded_samples) < SAMPLES_N and full_ids:
                decoded_samples.append(_trunc(tok.decode(full_ids[:160], skip_special_tokens=False), 240))

        tok_check["rows_tokenized"] = tok_limit
        tok_check["full_tok_len"] = _len_summary(full_lens)
        tok_check["prompt_tok_len"] = _len_summary(prompt_tok_lens)
        tok_check["missing_eos_count"] = missing_eos_cnt
        tok_check["missing_eos_rate"] = round(missing_eos_cnt / tok_limit, 4) if tok_limit else 0.0
        tok_check["truncated_count"] = trunc_cnt
        tok_check["truncated_rate"] = round(trunc_cnt / tok_limit, 4) if tok_limit else 0.0
        tok_check["no_supervised_count"] = no_sup_cnt
        tok_check["no_supervised_rate"] = round(no_sup_cnt / tok_limit, 4) if tok_limit else 0.0
        tok_check["completion_truncated_count"] = comp_trunc_cnt
        tok_check["completion_truncated_rate"] = round(comp_trunc_cnt / tok_limit, 4) if tok_limit else 0.0
        tok_check["decoded_samples"] = decoded_samples
    except Exception as exc:
        tok_check["error"] = _trunc(str(exc), 180)

report = {
    "utc_time": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "dataset": str(CFG["dataset"]),
    "files": used_files,
    "total_rows_seen": total_seen,
    "rows_checked": n_ok,
    "parse_errors": parse_err,
    "parse_error_rate": round(parse_err / n_chk, 4) if n_chk else 0.0,
    "fields": {"messages": mfield, "prompt": pfield, "target": tfield, "label": lfield},
    "schema_variants": len(key_counter),
    "missing_required_count": missing_req,
    "missing_required_rate": round(missing_req / n_ok, 4) if n_ok else 0.0,
    "message_error_count": msg_errors,
    "message_error_rate": round(msg_errors / n_ok, 4) if n_ok else 0.0,
    "empty_prompt_count": empty_prompt,
    "empty_prompt_rate": round(empty_prompt / n_ok, 4) if (n_ok and (mfield or pfield)) else 0.0,
    "empty_target_count": empty_target,
    "empty_target_rate": round(empty_target / n_ok, 4) if (n_ok and (mfield or tfield)) else 0.0,
    "prompt_equals_target_count": prompt_eq_target,
    "prompt_equals_target_rate": round(prompt_eq_target / n_ok, 4) if n_ok else 0.0,
    "degenerate_repeat_count": degen_repeat,
    "degenerate_repeat_rate": round(degen_repeat / n_ok, 4) if n_ok else 0.0,
    "nonfinite_count": nonfinite_cnt,
    "exact_duplicate_count": dup_cnt,
    "exact_duplicate_rate": round(dup_cnt / n_ok, 4) if n_ok >= 2 else 0.0,
    "conflicting_prompt_count": len(conflict_prompts),
    "conflicting_row_count": conflict_rows,
    "conflicting_target_rate": round(conflict_rows / n_ok, 4) if n_ok else 0.0,
    "conflicting_samples": conflict_samples,
    "label_distribution": label_dist,
    "char_len": {"prompt": _len_summary(prompt_lens), "target": _len_summary(target_lens)},
    "group_len": group_len,
    "eval_check": eval_check,
    "tokenizer_check": tok_check,
    "samples": samples,
    "notes": notes,
}
print(CFG["marker"] + json.dumps(report, ensure_ascii=False))
'''
    return template.replace("__CFG_JSON__", repr(cfg_json))


def evaluate_data_audit(report: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a raw dataset audit report into verdict=(pass|warn|fail) and deterministic findings."""
    findings: list[dict[str, str]] = []

    def add(severity: str, code: str, message: str) -> None:
        findings.append({"severity": severity, "code": code, "message": message})

    rows_ok = int(report.get("rows_checked") or 0)
    perr = int(report.get("parse_errors") or 0)
    perr_rate = float(report.get("parse_error_rate") or 0.0)
    notes = report.get("notes") or []

    if rows_ok == 0:
        reason = "; ".join(str(n) for n in notes[:2]) or "0 valid rows loaded"
        add("fail", "data.empty_dataset", f"dataset empty or unreadable ({reason})")
    elif rows_ok < 20:
        add("warn", "data.tiny_dataset", f"only {rows_ok} rows checked (<20)")

    if perr_rate >= 0.05:
        add("fail", "data.parse_error", f"parse_err={perr_rate * 100:.1f}% ({perr} rows)")
    elif perr > 0:
        add("warn", "data.parse_error", f"parse_err={perr_rate * 100:.2f}% ({perr} rows)")

    nf = int(report.get("nonfinite_count") or 0)
    if nf > 0:
        add("fail", "data.nonfinite", f"{nf} NaN/Inf numeric value(s) in dataset")

    mreq = float(report.get("missing_required_rate") or 0.0)
    if mreq >= 0.10:
        add("fail", "data.missing_required_field", f"required column missing in {mreq * 100:.1f}% of rows")
    elif mreq > 0.01:
        add("warn", "data.missing_required_field", f"required column missing in {mreq * 100:.1f}% of rows")

    merr = float(report.get("message_error_rate") or 0.0)
    if merr >= 0.05:
        add("fail", "data.invalid_messages", f"invalid/empty chat messages in {merr * 100:.1f}% of rows")
    elif merr > 0.0:
        add("warn", "data.invalid_messages", f"invalid/empty chat messages in {merr * 100:.1f}% of rows")

    ep = float(report.get("empty_prompt_rate") or 0.0)
    if ep >= 0.10:
        add("fail", "data.empty_prompt", f"empty prompt in {ep * 100:.1f}% of rows")
    elif ep > 0.01:
        add("warn", "data.empty_prompt", f"empty prompt in {ep * 100:.1f}% of rows")

    et = float(report.get("empty_target_rate") or 0.0)
    if et >= 0.10:
        add("fail", "data.empty_target", f"empty target/completion in {et * 100:.1f}% of rows")
    elif et > 0.01:
        add("warn", "data.empty_target", f"empty target/completion in {et * 100:.1f}% of rows")

    peq = float(report.get("prompt_equals_target_rate") or 0.0)
    if peq >= 0.05:
        add("fail", "data.prompt_equals_target", f"prompt == target in {peq * 100:.1f}% of rows")
    elif peq > 0.0:
        add("warn", "data.prompt_equals_target", f"prompt == target in {peq * 100:.1f}% of rows")

    deg = float(report.get("degenerate_repeat_rate") or 0.0)
    if deg >= 0.10:
        add("fail", "data.degenerate_repeat", f"degenerate repetition loops in {deg * 100:.1f}% of targets")
    elif deg > 0.02:
        add("warn", "data.degenerate_repeat", f"degenerate repetition loops in {deg * 100:.1f}% of targets")

    dup = float(report.get("exact_duplicate_rate") or 0.0)
    if dup >= 0.50:
        add("fail", "data.duplicates", f"exact duplicates={dup * 100:.1f}% ({report.get('exact_duplicate_count')}/{rows_ok})")
    elif dup >= 0.20:
        add("warn", "data.duplicates", f"exact duplicates={dup * 100:.1f}% ({report.get('exact_duplicate_count')}/{rows_ok})")

    conf = float(report.get("conflicting_target_rate") or 0.0)
    if conf >= 0.05:
        add("fail", "data.conflicting_answers", f"same prompt maps to conflicting targets in {conf * 100:.1f}% of rows ({report.get('conflicting_prompt_count')} prompts)")
    elif conf > 0.005:
        add("warn", "data.conflicting_answers", f"conflicting targets in {conf * 100:.1f}% of rows ({report.get('conflicting_prompt_count')} prompts)")

    ld = report.get("label_distribution") if isinstance(report.get("label_distribution"), dict) else {}
    if ld:
        ln = int(ld.get("non_empty") or 0)
        luniq = int(ld.get("unique_count") or 0)
        ltop1 = float(ld.get("top1_rate") or 0.0)
        lf = str(ld.get("field") or "label")
        if ln >= 10 and luniq <= 1:
            add("fail", "data.label_collapse", f"label '{lf}' has only {luniq} unique value across {ln} rows")
        elif ln >= 20 and ltop1 >= 0.95:
            add("warn", "data.extreme_imbalance", f"label '{lf}' top-1 value covers {ltop1 * 100:.1f}% of rows")

    gl = report.get("group_len") if isinstance(report.get("group_len"), dict) else {}
    if gl and float(gl.get("max_mean_ratio") or 0.0) >= 3.0:
        ratio = float(gl["max_mean_ratio"])
        lg = str(gl.get("longest_group") or "?")
        sg = str(gl.get("shortest_group") or "?")
        gmap = gl.get("groups") if isinstance(gl.get("groups"), dict) else {}
        lmean = gmap.get(lg, {}).get("mean", "?")
        smean = gmap.get(sg, {}).get("mean", "?")
        add(
            "warn",
            "data.group_length_cliff",
            f"subset length cliff {ratio:.1f}x by '{gl.get('field')}' ({lg} mean={lmean} vs {sg} mean={smean}) — do NOT extrapolate ETA from short subset; audit first unit of '{lg}'",
        )

    evc = report.get("eval_check") if isinstance(report.get("eval_check"), dict) else {}
    if evc.get("enabled"):
        erows = int(evc.get("rows_checked") or 0)
        ov_rate = float(evc.get("overlap_rate") or 0.0)
        if erows == 0:
            add("fail", "data.eval_unreadable", f"eval split unreadable or empty ({evc.get('path')})")
        elif ov_rate >= 0.05:
            add("fail", "data.train_eval_contamination", f"train/eval exact overlap={ov_rate * 100:.1f}% ({evc.get('overlap_count')}/{erows})")
        elif ov_rate > 0.0:
            add("warn", "data.train_eval_contamination", f"train/eval exact overlap={ov_rate * 100:.2f}% ({evc.get('overlap_count')}/{erows})")

    tk = report.get("tokenizer_check") if isinstance(report.get("tokenizer_check"), dict) else {}
    if tk.get("enabled"):
        if tk.get("error"):
            add("warn", "tokenizer.load_failed", f"could not load tokenizer '{tk.get('tokenizer')}': {tk.get('error')}")
        else:
            if tk.get("chat_template_missing_for_messages"):
                add("fail", "data.no_chat_template", f"dataset has messages column but tokenizer '{tk.get('tokenizer')}' has no chat_template")
            if tk.get("pad_equals_eos"):
                add("warn", "config.pad_equals_eos", f"pad_token_id == eos_token_id ({tk.get('eos_token_id')}); verify EOS is not masked out in loss")
            ns_rate = float(tk.get("no_supervised_rate") or 0.0)
            ct_rate = float(tk.get("completion_truncated_rate") or 0.0)
            me_rate = float(tk.get("missing_eos_rate") or 0.0)
            if ns_rate >= 0.05:
                add("fail", "data.no_supervised_tokens", f"truncation starvation: prompt >= max_seq_len ({tk.get('max_seq_len')}) on {ns_rate * 100:.1f}% of rows")
            elif ns_rate > 0.0:
                add("warn", "data.no_supervised_tokens", f"prompt >= max_seq_len ({tk.get('max_seq_len')}) on {ns_rate * 100:.1f}% of rows")
            if ct_rate >= 0.25:
                add("fail", "data.completion_truncated", f"completion truncated (>max_seq_len={tk.get('max_seq_len')}) on {ct_rate * 100:.1f}% of rows")
            elif ct_rate >= 0.05:
                add("warn", "data.completion_truncated", f"completion truncated (>max_seq_len={tk.get('max_seq_len')}) on {ct_rate * 100:.1f}% of rows")
            if me_rate >= 0.10:
                add("warn", "data.missing_eos", f"tokenized targets missing EOS on {me_rate * 100:.1f}% of rows")

    fails = [f for f in findings if f["severity"] == "fail"]
    warns = [f for f in findings if f["severity"] == "warn"]
    if fails:
        verdict = "fail"
        gate = "BLOCKED — fix dataset/contract before full run"
    elif warns:
        verdict = "warn"
        gate = "REVIEW WARNINGS before full run"
    else:
        verdict = "pass"
        gate = "CLEAR TO TRAIN (verify decoded samples below)"

    top_msgs = [f["message"] for f in (fails + warns)[:2]]
    summary = "; ".join(top_msgs) if top_msgs else f"{rows_ok} rows checked; contract clean"
    if len(summary) > 140:
        summary = summary[:139] + "…"
    return {
        "verdict": verdict,
        "gate": gate,
        "fail_count": len(fails),
        "warn_count": len(warns),
        "findings": findings,
        "summary": summary,
    }


def format_data_audit_report(report: dict[str, Any], evaluation: dict[str, Any], *, target_label: str = "local") -> str:
    """Format a compact, decision-ready pre-flight dataset audit report."""
    verdict = str(evaluation.get("verdict") or "pass").upper()
    lines = [
        f"=== COLAB-SYNC AUDIT-DATA [{target_label}] | VERDICT: {verdict} | {evaluation.get('gate', '')} ===",
        f"Dataset: {report.get('dataset')} | rows={report.get('rows_checked', 0)}/{report.get('total_rows_seen', 0)} "
        f"| parse_err={report.get('parse_errors', 0)} | schema_variants={report.get('schema_variants', 0)}",
    ]
    flds = report.get("fields") or {}
    fbits = [f"{k}={v}" for k, v in flds.items() if v]
    lines.append("Fields: " + (", ".join(fbits) if fbits else "(auto-detect found no standard prompt/target/label fields)"))
    lines.append(
        f"Quality: empty_prompt={report.get('empty_prompt_rate', 0)*100:.1f}% "
        f"empty_target={report.get('empty_target_rate', 0)*100:.1f}% "
        f"dup={report.get('exact_duplicate_rate', 0)*100:.1f}% "
        f"conflict={report.get('conflicting_target_rate', 0)*100:.1f}% "
        f"loop={report.get('degenerate_repeat_rate', 0)*100:.1f}% "
        f"nonfinite={report.get('nonfinite_count', 0)}"
    )
    cl = report.get("char_len") or {}
    pl = cl.get("prompt") or {}
    tl = cl.get("target") or {}
    if pl.get("count") or tl.get("count"):
        lines.append(
            f"CharLen: prompt(p50={pl.get('p50',0)},p95={pl.get('p95',0)},max={pl.get('max',0)}) | "
            f"target(p50={tl.get('p50',0)},p95={tl.get('p95',0)},max={tl.get('max',0)})"
        )
    gl = report.get("group_len") or {}
    if gl and gl.get("groups"):
        gbits = [
            f"{gk}(n={gs.get('count',0)},mean={gs.get('mean',0)},p95={gs.get('p95',0)})"
            for gk, gs in list(gl["groups"].items())[:5]
        ]
        ratio_s = f" | ratio={gl.get('max_mean_ratio', 0)}x" if gl.get("max_mean_ratio") else ""
        lines.append(f"GroupLen ({gl.get('field')}): " + ", ".join(gbits) + ratio_s)
    ld = report.get("label_distribution") or {}
    if ld:
        top_s = ", ".join(f"{k}:{c}" for k, c in (ld.get("top_values") or [])[:5])
        lines.append(
            f"Labels ({ld.get('field')}): unique={ld.get('unique_count')} top1={ld.get('top1_rate',0)*100:.1f}% [{top_s}]"
        )
    evc = report.get("eval_check") or {}
    if evc.get("enabled"):
        lines.append(
            f"EvalLeakage ({evc.get('path')}): overlap={evc.get('overlap_count',0)}/{evc.get('rows_checked',0)} "
            f"({evc.get('overlap_rate',0)*100:.2f}%)"
        )
    tk = report.get("tokenizer_check") or {}
    if tk.get("enabled"):
        if tk.get("error"):
            lines.append(f"Tokenizer ({tk.get('tokenizer')}): ERROR {tk.get('error')}")
        else:
            ftl = tk.get("full_tok_len") or {}
            lines.append(
                f"Tokenizer ({tk.get('tokenizer')}, max_seq={tk.get('max_seq_len',0)}): "
                f"tok_len(p50={ftl.get('p50',0)},p95={ftl.get('p95',0)},max={ftl.get('max',0)}) "
                f"trunc={tk.get('truncated_rate',0)*100:.1f}% no_sup={tk.get('no_supervised_rate',0)*100:.1f}% "
                f"missing_eos={tk.get('missing_eos_rate',0)*100:.1f}% pad==eos={tk.get('pad_equals_eos')}"
            )
            for idx, ds in enumerate((tk.get("decoded_samples") or [])[:3], 1):
                lines.append(f"  decoded[{idx}]: {ds}")

    samples = report.get("samples") or []
    if samples:
        lines.append("--- SAMPLE RECORDS (VERIFY MANUALLY) ---")
        for s in samples:
            bits = [f"#{s.get('index', '?')}"]
            for k in ("prompt", "target", "label", "raw"):
                if k in s:
                    bits.append(f"{k}={s[k]}")
            lines.append("  " + " | ".join(bits))

    findings = evaluation.get("findings") or []
    if findings:
        lines.append("--- FINDINGS ---")
        for f in findings:
            lines.append(f"  [{f['severity'].upper()}] ({f['code']}) {f['message']}")
    else:
        lines.append("Findings: (none — all deterministic dataset checks passed)")
    return "\n".join(lines)


def cmd_audit_data(args: argparse.Namespace) -> int:
    """Run 0-GPU pre-flight dataset & model-contract audit locally or on a Colab VM."""
    cfg = {
        "dataset": args.dataset,
        "eval_dataset": args.eval_dataset or "",
        "messages_field": args.messages_field or "",
        "prompt_field": args.prompt_field or "",
        "target_field": args.target_field or "",
        "label_field": args.label_field or "",
        "group_by": args.group_by,
        "tokenizer": args.tokenizer or "",
        "max_seq_len": int(args.max_seq_len or 0),
        "max_rows": int(args.max_rows),
        "tokenizer_rows": int(args.tokenizer_rows),
        "samples": int(args.samples),
        "trust_remote_code": bool(args.trust_remote_code),
        "marker": DATA_AUDIT_JSON_MARKER,
    }
    script = _build_data_audit_script(cfg)
    sess = (args.session or "").strip()
    py_bin = (args.python or "").strip()

    if sess:
        sess = _check_session_owner(sess, allow_team=bool(args.allow_team))
        acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
        remote_py = shlex.quote(py_bin or "python3")
        r = _ssh_run_with_429_retry(
            sess,
            f"{remote_py} -",
            account=acct,
            input_bytes=script.encode("utf-8"),
            timeout=args.timeout,
            retry_delay=args.retry_delay,
        )
        out = _decode_output(r.stdout)
        err = _decode_output(r.stderr)
        if r.returncode != 0:
            print(f"ERROR: remote audit-data failed on {sess} (rc={r.returncode}): {err.strip() or out.strip()}", file=sys.stderr)
            return r.returncode or 1
        target_label = sess
    else:
        local_py = py_bin or sys.executable
        r = subprocess.run([local_py, "-"], input=script, capture_output=True, text=True, timeout=args.timeout)
        out = r.stdout or ""
        err = r.stderr or ""
        if r.returncode != 0:
            print(f"ERROR: local audit-data failed (rc={r.returncode}): {err.strip() or out.strip()}", file=sys.stderr)
            return r.returncode or 1
        target_label = "local"

    raw_json = ""
    for ln in reversed(out.splitlines()):
        if DATA_AUDIT_JSON_MARKER in ln:
            raw_json = ln.split(DATA_AUDIT_JSON_MARKER, 1)[1].strip()
            break
    if not raw_json:
        print(f"ERROR: audit-data returned no payload. stdout={out[-300:]!r}", file=sys.stderr)
        return 1

    report = json.loads(raw_json)
    evaluation = evaluate_data_audit(report)
    payload_out = {"target": target_label, "report": report, "evaluation": evaluation}

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.remote_out and sess:
        acct = _resolve_sess_acct(sess, account=str(getattr(args, "account", "") or ""))
        rem_p = args.remote_out.strip()
        up_cmd = f"mkdir -p $(dirname {shlex.quote(rem_p)}) && cat > {shlex.quote(rem_p)}"
        _ssh_run_with_429_retry(
            sess,
            up_cmd,
            account=acct,
            input_bytes=(json.dumps(payload_out, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            timeout=30.0,
            retry_delay=args.retry_delay,
        )

    if args.json:
        print(json.dumps(payload_out, ensure_ascii=False, indent=2))
    else:
        print(format_data_audit_report(report, evaluation, target_label=target_label))

    verdict = evaluation["verdict"]
    if verdict == "fail":
        return 2
    if verdict == "warn" and args.fail_on_warn:
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="colab-sync",
        description="Safe source sync (zero xattr, size-guarded), 2-step setsid launch, bounded exec, and JIT cache CLI",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push", help="Stream clean source-only tarball to Colab (no xattrs, default 20 MiB cap)")
    p_push.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_push.add_argument("local_dir", nargs="?", default=".", help="Local project root to sync (default: .)")
    p_push.add_argument("--dest", default=None, help="Remote destination dir (default: /content/<session>)")
    p_push.add_argument("--exclude", action="append", default=[], help="Additional glob pattern to exclude")
    p_push.add_argument("--include", action="append", default=[], help="Relative path to force-include")
    p_push.add_argument("--max-mb", type=float, default=20.0, help="Hard payload MiB cap (default: 20)")
    p_push.add_argument("--allow-large", action="store_true", help="Override --max-mb cap")
    p_push.add_argument("--timeout", type=float, default=120.0, help="SSH transfer timeout seconds (default: 120)")
    p_push.add_argument("--dry-run", action="store_true", help="Validate files and size without opening SSH")
    p_push.set_defaults(func=cmd_push)

    p_launch = sub.add_parser("launch", help="2-step verified upload + detached setsid launch + liveness check")
    p_launch.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_launch.add_argument("script", help="Local .sh or .py script to upload and run detached")
    p_launch.add_argument("--remote-dir", default=None, help="Remote working dir (default: /content/<session>)")
    p_launch.add_argument("--remote-script", default=None, help="Explicit remote script path")
    p_launch.add_argument("--log", default=None, help="Remote log path (default: <remote-dir>/<stem>.log)")
    p_launch.add_argument("--pid-file", default=None, help="Remote PID file (default: <remote-dir>/<stem>.pid)")
    p_launch.add_argument("--runner", default=None, help="Override runner (default: 'python3 -u' for .py, 'bash' for .sh)")
    p_launch.add_argument("--verify-sec", type=float, default=2.0, help="Seconds to wait before kill -0 check (default: 2)")
    p_launch.add_argument("--retry-delay", type=float, default=5.0, help="Retry delay if step-2 hits SSH 429 (default: 5)")
    p_launch.add_argument("--sync-every", type=float, default=None, help="Auto-start companion incremental off-machine sync every N minutes (default: 15 when --sync-dst is set)")
    p_launch.add_argument("--sync-src", default=None, help="Remote local dir to sync off-machine (default: --remote-dir)")
    p_launch.add_argument("--sync-dst", default=None, help="Remote bucket/repo URI (hf://buckets/..., hf://datasets/..., hf://models/..., gs://..., s3://..., or rclone remote:path)")
    p_launch.add_argument("--sync-exclude", action="append", default=[], help="Extra exclude glob for companion watch-sync")
    p_launch.add_argument("--audit-file", default="", help="Optional local data_audit.json gate; blocks launch (rc=2) if verdict is FAIL")
    p_launch.add_argument("--no-hf-auth", action="store_true", help="Disable automatic stdin injection of local HF token into ~/.cache/huggingface/token")
    p_launch.add_argument("--no-keepalive", action="store_true", help="Skip auto-starting the TFE /keep-alive/ daemon after launch")
    p_launch.add_argument("script_args", nargs="*", help="Optional args passed to script (prefix flag args with --)")
    p_launch.set_defaults(func=cmd_launch)

    p_ws = sub.add_parser(
        "watch-sync",
        help="Start detached zero-GPU periodic incremental off-machine checkpoint/cache sync daemon",
    )
    p_ws.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_ws.add_argument("--src", required=True, help="Remote local directory on VM to sync (e.g. /content/<task>/runs)")
    p_ws.add_argument("--dst", required=True, help="Remote destination URI (hf://buckets/..., hf://datasets/..., hf://models/..., gs://..., s3://..., or rclone remote:path)")
    p_ws.add_argument("--every-min", type=float, default=15.0, help="Sync cadence in minutes (default: 15)")
    p_ws.add_argument("--watch-pid-file", default="", help="Optional job PID file; runs one final sync and exits once that PID ends")
    p_ws.add_argument("--remote-dir", default=None, help="Dir for daemon script/log/status (default: /content/<session>)")
    p_ws.add_argument("--name", default="watch_sync", help="Daemon name stem (default: watch_sync)")
    p_ws.add_argument("--exclude", action="append", default=[], help="Additional glob pattern to exclude")
    p_ws.add_argument("--log", default=None, help="Remote sync log path (default: <remote-dir>/<name>.log)")
    p_ws.add_argument("--pid-file", default=None, help="Remote sync PID file (default: <remote-dir>/<name>.pid)")
    p_ws.add_argument("--status-file", default=None, help="Atomic JSON RPO status path (default: <remote-dir>/last_sync.json)")
    p_ws.add_argument("--once", action="store_true", help="Run a single sync cycle and exit")
    p_ws.add_argument("--verify-sec", type=float, default=1.5, help="Seconds before liveness check (default: 1.5)")
    p_ws.add_argument("--retry-delay", type=float, default=5.0, help="Retry delay on SSH 429 (default: 5)")
    p_ws.add_argument("--no-hf-auth", action="store_true", help="Disable automatic stdin injection of local HF token into ~/.cache/huggingface/token")
    p_ws.set_defaults(func=cmd_watch_sync)

    p_ahf = sub.add_parser(
        "auth-hf",
        help="Safely inject local HuggingFace token into remote ~/.cache/huggingface/token (0600) via stdin",
    )
    p_ahf.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_ahf.add_argument("--force", action="store_true", help="Overwrite existing remote ~/.cache/huggingface/token")
    p_ahf.add_argument("--timeout", type=float, default=30.0, help="SSH timeout seconds (default: 30)")
    p_ahf.add_argument("--retry-delay", type=float, default=5.0, help="Retry delay on SSH 429 (default: 5)")
    p_ahf.set_defaults(func=cmd_auth_hf)

    p_exec = sub.add_parser("exec", help="Run `colab exec` inside a hard OS process-group timeout")
    p_exec.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_exec.add_argument("-f", "--file", default=None, help="Local Python file to execute")
    p_exec.add_argument("-c", "--code", default=None, help="Inline Python snippet to execute")
    p_exec.add_argument("--timeout", type=float, default=45.0, help="Timeout passed to colab exec (default: 45)")
    p_exec.add_argument("--grace", type=float, default=15.0, help="Extra seconds before hard SIGKILL (default: 15)")
    p_exec.set_defaults(func=cmd_exec)

    p_pre = sub.add_parser(
        "prestage",
        help="Safely pre-stage code, venv, & weights onto a reserved active VM (zero-GPU, low I/O, disk-guarded)",
    )
    p_pre.add_argument("-s", "--session", required=True, help="Target active Colab session to pre-stage onto")
    p_pre.add_argument("--task", required=True, help="Waiting <owner>-<task> (isolates files under /content/<task>)")
    p_pre.add_argument("--local-dir", default=None, help="Optional local project root to clean-push into /content/<task>")
    p_pre.add_argument("--script", default=None, help="Optional local .sh/.py pre-stage script (venv/weights/data download)")
    p_pre.add_argument("--remote-dir", default=None, help="Override remote dir (default: /content/<task>)")
    p_pre.add_argument("--hf-cache", default="/content/hf_cache", help="Shared HF_HOME cache dir (default: /content/hf_cache)")
    p_pre.add_argument("--min-free-gb", type=float, default=50.0, help="Hard minimum free disk GiB required on target VM (default: 50, 0=disable)")
    p_pre.add_argument("--max-workers", type=int, default=4, help="Throttled concurrency for HF/uv downloads (default: 4)")
    p_pre.add_argument("--exclude", action="append", default=[], help="Additional glob pattern to exclude with --local-dir")
    p_pre.add_argument("--include", action="append", default=[], help="Relative path to force-include with --local-dir")
    p_pre.add_argument("--max-mb", type=float, default=20.0, help="Source tarball MiB cap with --local-dir (default: 20)")
    p_pre.add_argument("--allow-large", action="store_true", help="Override --max-mb cap")
    p_pre.add_argument("--log", default=None, help="Remote prestage log path (default: /content/<task>/prestage.log)")
    p_pre.add_argument("--pid-file", default=None, help="Remote PID file (default: /content/<task>/prestage.pid)")
    p_pre.add_argument("--runner", default=None, help="Override runner (default: 'python3 -u' for .py, 'bash' for .sh)")
    p_pre.add_argument("--verify-sec", type=float, default=2.0, help="Seconds before liveness check (default: 2)")
    p_pre.add_argument("--retry-delay", type=float, default=5.0, help="Retry delay if SSH hits 429 (default: 5)")
    p_pre.add_argument("--timeout", type=float, default=120.0, help="Code push SSH timeout seconds (default: 120)")
    p_pre.add_argument("--dry-run", action="store_true", help="Verify permission & free disk headroom without launching")
    p_pre.add_argument("--no-hf-auth", action="store_true", help="Disable automatic stdin injection of local HF token into ~/.cache/huggingface/token")
    p_pre.add_argument("script_args", nargs="*", help="Optional args passed to --script (prefix flag args with --)")
    p_pre.set_defaults(func=cmd_prestage)

    p_jk = sub.add_parser("jit-key", help="Print deterministic ABI key (sm<CC>-cu<ver>-py<xy>-<pkg><ver>) for a VM")
    p_jk.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_jk.add_argument("--python", default="python3", help="Remote Python interpreter to inspect (default: python3)")
    p_jk.add_argument("--pkg", default="torch", help="Package version included in ABI key (default: torch)")
    p_jk.add_argument("--tag", default="", help="Optional extra cache suffix")
    p_jk.set_defaults(func=cmd_jit_key)

    p_js = sub.add_parser("jit-save", help="Archive and upload populated JIT kernel caches keyed by GPU arch + ABI")
    p_js.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_js.add_argument("--remote", required=True, help="Remote prefix (hf://buckets/..., gs://..., s3://..., or rclone remote:path)")
    p_js.add_argument("--key", default=None, help="Explicit ABI key (auto-probed if omitted)")
    p_js.add_argument("--python", default="python3", help="Remote Python interpreter for auto-probe (default: python3)")
    p_js.add_argument("--pkg", default="torch", help="Package version for auto-probe (default: torch)")
    p_js.add_argument("--tag", default="", help="Optional extra cache suffix")
    p_js.add_argument("--extra-dir", action="append", default=[], help="Additional remote cache dir to archive")
    p_js.add_argument("--timeout", type=float, default=300.0, help="SSH timeout seconds (default: 300)")
    p_js.set_defaults(func=cmd_jit_save)

    p_jl = sub.add_parser("jit-load", help="Restore matching architecture-keyed JIT kernel cache (exits 0 on miss)")
    p_jl.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_jl.add_argument("--remote", required=True, help="Remote prefix (hf://buckets/..., gs://..., s3://..., or rclone remote:path)")
    p_jl.add_argument("--key", default=None, help="Explicit ABI key (auto-probed if omitted)")
    p_jl.add_argument("--python", default="python3", help="Remote Python interpreter for auto-probe (default: python3)")
    p_jl.add_argument("--pkg", default="torch", help="Package version for auto-probe (default: torch)")
    p_jl.add_argument("--tag", default="", help="Optional extra cache suffix")
    p_jl.add_argument("--timeout", type=float, default=300.0, help="SSH timeout seconds (default: 300)")
    p_jl.set_defaults(func=cmd_jit_load)

    p_svm = sub.add_parser(
        "sync-vm",
        help="Direct Old-VM -> New-VM pre-warm sync over HTTPS Runtime Proxy (zero Mac relay, zero SSH on old VM)",
    )
    p_svm.add_argument("-s", "--session", required=True, help="Target New VM session name")
    p_svm.add_argument("--from", "--from-session", dest="from_session", required=True, help="Source Old VM session name")
    p_svm.add_argument(
        "--src",
        action="append",
        required=True,
        help="Remote path on Old VM to pull (repeatable, e.g. --src /content/<old>/runs --src /content/<old>/assets)",
    )
    p_svm.add_argument(
        "--dest",
        default=None,
        help="Optional destination path on New VM (single --src maps directly to --dest; multiple --src land under <dest>/<basename>; omitted keeps exact paths)",
    )
    p_svm.add_argument("--exclude", action="append", default=[], help="Additional glob pattern to exclude")
    p_svm.add_argument(
        "--allow-unpacked-symlinks",
        action="store_true",
        help="Allow pulling /content/hf_cache or /content/venvs despite symlink dereferencing (default: blocked; use hf/uv on new VM)",
    )
    p_svm.add_argument("--workers", type=int, default=6, help="Concurrent HTTP streams/chunks on New VM (default: 6)")
    p_svm.add_argument("--chunk-mb", type=float, default=16.0, help="Range chunk size MiB for large files (default: 16)")
    p_svm.add_argument("--min-free-gb", type=float, default=20.0, help="Minimum free disk GiB on New VM (default: 20, 0=disable)")
    p_svm.add_argument("--remote-dir", default=None, help="Directory on New VM for sync_vm script/log/status")
    p_svm.add_argument("--log", default=None, help="Remote log path (default: <remote-dir>/sync_vm.log)")
    p_svm.add_argument("--pid-file", default=None, help="Remote PID file (default: <remote-dir>/sync_vm.pid)")
    p_svm.add_argument("--status-file", default=None, help="Remote status JSON (default: <remote-dir>/sync_vm_status.json)")
    p_svm.add_argument("--wait", action="store_true", help="Poll status via zero-SSH REST until transfer finishes")
    p_svm.add_argument("--allow-team", action="store_true", help="Allow pulling from a peer's opted-in VM on shared boards")
    p_svm.add_argument("--verify-sec", type=float, default=2.0, help="Seconds before initial liveness check (default: 2)")
    p_svm.add_argument("--retry-delay", type=float, default=5.0, help="Retry delay if SSH hits 429 (default: 5)")
    p_svm.add_argument("--dry-run", action="store_true", help="Crawl source manifest via REST & verify target disk without writing to New VM")
    p_svm.set_defaults(func=cmd_sync_vm)

    p_ins = sub.add_parser(
        "inspect",
        help="Single-SSH patrol probe: GPU/disk/RPO + metric trends + artifact data sanity + optional patrol_spec.json early-stop gate",
    )
    p_ins.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_ins.add_argument("--task", default="", help="Optional board task id (auto-resolved from session if omitted)")
    p_ins.add_argument("--remote-dir", default=None, help="Remote task directory (default: /content/<task> or /content/<session>)")
    p_ins.add_argument("--log", default="", help="Explicit remote log path (auto-discovers latest run/train log if omitted)")
    p_ins.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="Repeatable glob for output/eval artifacts relative to --remote-dir (auto-discovers jsonl/json/csv if omitted)",
    )
    p_ins.add_argument("--spec", default="", help="Remote patrol_spec.json path (default: <remote-dir>/patrol_spec.json if present)")
    p_ins.add_argument("--local-spec", default="", help="Local patrol_spec.json path (overrides remote spec without uploading)")
    p_ins.add_argument("--samples", type=int, default=3, help="Latest sample previews per artifact (default: 3)")
    p_ins.add_argument("--gpu-samples", type=int, default=5, help="Consecutive 1s on-machine nvidia-smi samples for median power/BW/util (default: 5)")
    p_ins.add_argument("--tail-lines", type=int, default=30, help="Log tail lines to include in JSON output (default: 30)")
    p_ins.add_argument("--timeout", type=float, default=45.0, help="SSH timeout seconds (default: 45)")
    p_ins.add_argument("--retry-delay", type=float, default=5.0, help="Retry delay if SSH hits 429 (default: 5)")
    p_ins.add_argument("--allow-team", action="store_true", help="Allow inspecting a teammate session on shared boards")
    p_ins.add_argument("--update-board", action="store_true", help="Write evaluated health & summary directly into board.json active task")
    p_ins.add_argument("--save-report", default="", help="Optional local path to save structured inspect JSON for audit trail")
    p_ins.add_argument("--packet", action="store_true", help="Emit First-Unit Adversarial Audit Evidence Packet (5 raw artifacts + red-team prompt)")
    p_ins.add_argument("--packet-out", default="", help="Optional local path to save the Evidence Packet markdown")
    p_ins.add_argument("--spec-file", default="", help="Optional local experiment YAML/JSON spec to embed verbatim into --packet for config diff")
    p_ins.add_argument("-v", "--verbose", action="store_true", help="Print full GPU/disk/sync/artifact telemetry even when healthy")
    p_ins.add_argument("--json", action="store_true", help="Emit structured JSON report + evaluation")
    p_ins.set_defaults(func=cmd_inspect)

    p_pull = sub.add_parser(
        "pull",
        help="Pull new incremental deliverables locally (0-CU HF/cloud store or VM proxy) and run real delta measurements",
    )
    p_pull.add_argument("-s", "--session", default="", help="Colab session name (auto-resolves sync.dst or VM fallback)")
    p_pull.add_argument("--src", default="", help="Override source URI (hf://buckets/..., gs://..., s3://..., rclone:path) or VM path with --from-vm")
    p_pull.add_argument("--dest", default="", help="Local target dir (default: ./local_results/<task_or_session>)")
    p_pull.add_argument("--from-vm", action="store_true", help="Pull directly from live VM runtime proxy REST instead of cloud object store")
    p_pull.add_argument("--flush", action="store_true", help="Trigger a remote `watch-sync --once` before pulling cloud store")
    p_pull.add_argument("--include-weights", action="store_true", help="Include checkpoint weight blobs (*.safetensors/*.pt/*.bin); excluded by default")
    p_pull.add_argument("--exclude", action="append", default=[], help="Extra exclude glob pattern")
    p_pull.add_argument("--include", action="append", default=[], help="Optional include glob filter")
    p_pull.add_argument("--samples", type=int, default=3, help="Newest incremental sample previews to display (default: 3)")
    p_pull.add_argument("--max-scan-rows", type=int, default=5000, help="Max newly appended rows per file to inspect (default: 5000)")
    p_pull.add_argument("--min-free-gb", type=float, default=5.0, help="Minimum free local disk GiB guard (default: 5, 0=disable)")
    p_pull.add_argument("--analyze-cmd", default="", help="Optional local shell command run in --dest after pull with COLAB_PULL_* env vars")
    p_pull.add_argument("--update-board", action="store_true", help="Write pull delta health summary into board.json active task")
    p_pull.add_argument("--allow-team", action="store_true", help="Allow pulling teammate session on shared boards")
    p_pull.add_argument("--retry-delay", type=float, default=5.0, help="Retry delay if optional --flush SSH hits 429 (default: 5)")
    p_pull.add_argument("--timeout", type=float, default=300.0, help="Sync & analyzer timeout seconds (default: 300)")
    p_pull.add_argument("--dry-run", action="store_true", help="Preview pull plan without modifying local files")
    p_pull.add_argument("--json", action="store_true", help="Emit structured JSON report + evaluation")
    p_pull.set_defaults(func=cmd_pull)

    p_pp = sub.add_parser(
        "patrol-prompt",
        help="Print the high-pressure 30m incremental-pull + direct on-machine Owner Patrol Prompt",
    )
    p_pp.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_pp.add_argument("--task", default="", help="Optional board task id (auto-resolved from session if omitted)")
    p_pp.add_argument("--remote-dir", default="", help="Optional remote task dir (default: /content/<task>)")
    p_pp.add_argument("--dest", default="", help="Optional local incremental pull dir (default: ./local_results/<task>)")
    p_pp.add_argument("--analyze-cmd", default="", help="Optional local measurement command embedded into pull instruction")
    p_pp.add_argument("--spec-file", default="", help="Optional local experiment YAML/JSON spec path for --packet diff")
    p_pp.set_defaults(func=cmd_patrol_prompt)

    p_aud = sub.add_parser(
        "audit-data",
        help="0-GPU pre-flight dataset & model-contract gate (schema, empty/dup/conflicting labels, train/eval leakage, tokenizer truncation/EOS + decoded samples)",
    )
    p_aud.add_argument("dataset", help="Local or remote dataset file/dir (.jsonl/.json/.csv/.tsv/.parquet)")
    p_aud.add_argument("-s", "--session", default="", help="Optional Colab session to audit remote dataset using VM filesystem/tokenizer")
    p_aud.add_argument("--eval-dataset", default="", help="Optional held-out eval/val split to check train<->eval exact overlap/leakage")
    p_aud.add_argument("--messages-field", default="", help="Explicit chat messages column name (auto-detected if omitted)")
    p_aud.add_argument("--prompt-field", default="", help="Explicit prompt/input column name (auto-detected if omitted)")
    p_aud.add_argument("--target-field", default="", help="Explicit target/completion column name (auto-detected if omitted)")
    p_aud.add_argument("--label-field", default="", help="Explicit label/gold column name for class distribution & collapse check")
    p_aud.add_argument("--group-by", default="auto", help="Stratify length check by subset/dataset column (default: auto; pass 'none' to disable)")
    p_aud.add_argument("--tokenizer", default="", help="Optional HF tokenizer name/path to verify chat_template, pad==eos, truncation & decoded samples")
    p_aud.add_argument("--max-seq-len", type=int, default=0, help="Max sequence length for truncation & zero-supervision starvation checks (requires --tokenizer)")
    p_aud.add_argument("--max-rows", type=int, default=5000, help="Max rows to scan per split (default: 5000, 0=all)")
    p_aud.add_argument("--tokenizer-rows", type=int, default=500, help="Max rows to tokenize when --tokenizer is set (default: 500)")
    p_aud.add_argument("--samples", type=int, default=3, help="Real sample records (and decoded samples) to display (default: 3)")
    p_aud.add_argument("--python", default="", help="Python interpreter for local/remote audit (e.g. /content/venvs/<proj>/bin/python)")
    p_aud.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True when loading --tokenizer")
    p_aud.add_argument("--out", default="", help="Write structured data_audit.json locally (can be passed to `colab-sync launch --audit-file`)")
    p_aud.add_argument("--remote-out", default="", help="When -s is set, also write data_audit.json on the VM (e.g. /content/<task>/data_audit.json)")
    p_aud.add_argument("--fail-on-warn", action="store_true", help="Exit 2 on WARN as well as FAIL")
    p_aud.add_argument("--timeout", type=float, default=90.0, help="Audit execution timeout seconds (default: 90)")
    p_aud.add_argument("--retry-delay", type=float, default=5.0, help="Retry delay on remote SSH 429 (default: 5)")
    p_aud.add_argument("--allow-team", action="store_true", help="Allow auditing on a teammate session on shared boards")
    p_aud.add_argument("--json", action="store_true", help="Emit structured JSON report + evaluation")
    p_aud.set_defaults(func=cmd_audit_data)

    p_ka = sub.add_parser("keepalive", help="Manage official Colab TFE /keep-alive/ daemon (prevents 90m idle pruning on web/detached VMs)")
    sub_ka = p_ka.add_subparsers(dest="ka_cmd", required=True)
    for nm, hlp in (("start", "Start detached TFE keep-alive daemon"), ("run", "Run TFE keep-alive loop in foreground"), ("once", "Send a single live TFE keep-alive ping"), ("status", "Show keep-alive daemon status"), ("stop", "Stop keep-alive daemon")):
        sp_k = sub_ka.add_parser(nm, help=hlp)
        sp_k.add_argument("-s", "--session", default="", help="Target Colab session name")
        sp_k.add_argument("--endpoint", default="", help="Explicit Colab endpoint ID")
        sp_k.add_argument("--account", default="", help="Override owning Colab account")
        sp_k.add_argument("--allow-team", action="store_true", help="Allow targeting teammate session on shared boards")
        if nm in ("start", "run"):
            sp_k.add_argument("--interval", type=float, default=60.0, help="Ping interval seconds (default: 60)")
        if nm == "start":
            sp_k.add_argument("--no-wait", action="store_true", help="Return immediately without waiting for first ping")
            sp_k.add_argument("--wait-sec", type=float, default=10.0, help="Seconds to wait for first ping status (default: 10)")
        if nm == "run":
            sp_k.add_argument("--max-pings", type=int, default=0, help="Stop after N pings (0=run until stopped/gone)")
        if nm == "stop":
            sp_k.add_argument("--all", action="store_true", help="Stop all running keep-alive daemons")
        if nm == "status":
            sp_k.add_argument("--json", action="store_true", help="Emit JSON list")
        sp_k.set_defaults(func=cmd_keepalive)

    for sp_cmd in (p_push, p_launch, p_ws, p_ahf, p_exec, p_pre, p_jk, p_js, p_jl, p_svm, p_ins, p_pull, p_aud):
        sp_cmd.add_argument("--account", default="", help="Override owning Colab account (auto-resolved from session if omitted)")
    p_svm.add_argument("--from-account", default="", help="Override source VM's owning Colab account (auto-resolved if omitted)")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    extra_script_args: list[str] = []
    if raw_argv and raw_argv[0] in ("launch", "prestage") and "--" in raw_argv:
        sep = raw_argv.index("--")
        extra_script_args = raw_argv[sep + 1 :]
        raw_argv = raw_argv[:sep]
    args = ap.parse_args(raw_argv)
    if extra_script_args and hasattr(args, "script_args"):
        args.script_args = list(args.script_args or []) + extra_script_args
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
