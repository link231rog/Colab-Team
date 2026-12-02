#!/usr/bin/env python3
"""Colab-Team safe code sync, 2-step detached launcher, and bounded exec (stdlib only).

Prevents the highest-frequency Colab environment & transfer pitfalls:
  - `push`  : Streams clean source tarballs via stdlib `tarfile` (zero macOS xattr
              warnings), excluding `data/`, logs, runs, checkpoints, and large
              binary formats by default, with a hard payload size cap (default 20 MiB).
  - `launch`: Uploads a local script in step 1 with exact remote byte-count check
              (eliminating 0-byte scripts from `cat && nohup ... &` precedence bugs),
              then starts detached via `setsid` in step 2 with liveness + log check.
  - `exec`  : Wraps `colab exec` in an OS-level process-group timeout so upstream
              init-cell WebSocket stalls cannot hang indefinitely.
"""

from __future__ import annotations

import argparse
import fnmatch
import io
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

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


def _check_session_owner(session: str) -> str:
    sess = session.strip()
    if not sess or sess.startswith("-"):
        raise SystemExit(f"ERROR: invalid session name: {session!r}")
    enforce = cb.is_shared_board() or os.environ.get("COLAB_BOARD_ENFORCE_OWNER") == "1"
    if enforce:
        owner = cb.parse_owner(sess)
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


def cmd_push(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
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
    cmd = cb.colab_cmd("ssh", "-s", sess, "--", remote_cmd)
    r = subprocess.run(cmd, input=archive, capture_output=True, timeout=args.timeout)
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


def cmd_launch(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    local_script = Path(args.script).expanduser().resolve()
    if not local_script.is_file():
        print(f"ERROR: script not found: {local_script}", file=sys.stderr)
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
    up_cmd = cb.colab_cmd("ssh", "-s", sess, "--", upload_cmd_str)
    r_up = subprocess.run(up_cmd, input=script_bytes, capture_output=True, timeout=60)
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
    run_line = f"env PYTHONUNBUFFERED=1 {runner} {shlex.quote(remote_script)}"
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
    ln_cmd = cb.colab_cmd("ssh", "-s", sess, "--", launch_cmd_str)
    r_ln = subprocess.run(ln_cmd, capture_output=True, text=True, timeout=max(30, int(args.verify_sec) + 30))
    if r_ln.returncode != 0 and _is_ssh_429(r_ln):
        time.sleep(max(0.0, args.retry_delay))
        r_ln = subprocess.run(ln_cmd, capture_output=True, text=True, timeout=max(30, int(args.verify_sec) + 30))
    if r_ln.returncode != 0:
        print(f"ERROR: step-2 detached launch failed (rc={r_ln.returncode}): {r_ln.stderr.strip()}", file=sys.stderr)
        return r_ln.returncode or 1

    state = "UNKNOWN"
    pid = "?"
    preview: list[str] = []
    for ln in r_ln.stdout.splitlines():
        if ln.startswith("COLAB_SYNC_STATE "):
            parts = ln.split()
            if len(parts) >= 3:
                state, pid = parts[1], parts[2]
        else:
            preview.append(ln)

    print(f"LAUNCHED pid={pid} state={state} bytes={remote_bytes} remote={remote_script} log={log_path}")
    if preview:
        print("\n".join(preview[:15]))
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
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

        cmd = cb.colab_cmd("exec", "-s", sess, "--timeout", str(args.timeout), "-f", target)
        hard_limit = max(1.0, float(args.timeout) + float(args.grace))
        proc = subprocess.Popen(cmd, start_new_session=True)
        try:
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="colab-sync",
        description="Safe source sync (zero xattr, size-guarded), 2-step setsid launch, and hard-timeout colab exec",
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
    p_launch.add_argument("script_args", nargs=argparse.REMAINDER, help="Optional args passed to script (prefix with --)")
    p_launch.set_defaults(func=cmd_launch)

    p_exec = sub.add_parser("exec", help="Run `colab exec` inside a hard OS process-group timeout")
    p_exec.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_exec.add_argument("-f", "--file", default=None, help="Local Python file to execute")
    p_exec.add_argument("-c", "--code", default=None, help="Inline Python snippet to execute")
    p_exec.add_argument("--timeout", type=float, default=45.0, help="Timeout passed to colab exec (default: 45)")
    p_exec.add_argument("--grace", type=float, default=15.0, help="Extra seconds before hard SIGKILL (default: 15)")
    p_exec.set_defaults(func=cmd_exec)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
