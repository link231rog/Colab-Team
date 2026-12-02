#!/usr/bin/env python3
"""Colab-Team safe code sync, 2-step detached launcher, bounded exec, and JIT cache CLI (stdlib only).

Prevents the highest-frequency Colab environment & transfer pitfalls:
  - `push`    : Streams clean source tarballs via stdlib `tarfile` (zero macOS xattr
                warnings), excluding `data/`, logs, runs, checkpoints, and large
                binary formats by default, with a hard payload size cap (default 20 MiB).
  - `launch`  : Uploads a local script in step 1 with exact remote byte-count check
                (eliminating 0-byte scripts from `cat && nohup ... &` precedence bugs),
                then starts detached via `setsid` in step 2 with liveness + log check.
  - `exec`    : Wraps `colab exec` in an OS-level process-group timeout so upstream
                init-cell WebSocket stalls cannot hang indefinitely.
  - `jit-key` / `jit-save` / `jit-load`: Persists and restores architecture-keyed
                (`sm<CC>-cu<ver>-py<xy>-<pkg><ver>`) Triton/FlashInfer/TVM-FFI/Torch
                JIT caches via cloud object storage to skip 5-7m cold `nvcc` stalls.
"""

from __future__ import annotations

import argparse
import fnmatch
import io
import os
from pathlib import Path
import re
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


def _probe_remote_jit_key(sess: str, *, remote_python: str = "python3", pkg: str = "torch", tag: str = "") -> str:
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
    r = subprocess.run(cb.colab_cmd("ssh", "-s", sess, "--", remote_cmd), capture_output=True, text=True, timeout=30)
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


def _resolve_jit_key(args: argparse.Namespace, sess: str) -> str:
    if getattr(args, "key", None):
        key = args.key.strip()
        if not JIT_KEY_RE.fullmatch(key):
            raise SystemExit(f"ERROR: invalid --key {key!r} (allowed: [A-Za-z0-9._-]+)")
        return key
    return _probe_remote_jit_key(sess, remote_python=args.python, pkg=args.pkg, tag=args.tag or "")


def _validate_remote_uri(uri: str) -> str:
    clean = uri.strip().rstrip("/")
    if not (clean.startswith(("hf://buckets/", "gs://", "s3://")) or ":" in clean):
        raise SystemExit(
            f"ERROR: unsupported --remote URI {uri!r}. Expected hf://buckets/..., gs://..., s3://..., or rclone remote:path"
        )
    return clean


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
    print(_probe_remote_jit_key(sess, remote_python=args.python, pkg=args.pkg, tag=args.tag or ""))
    return 0


def cmd_jit_save(args: argparse.Namespace) -> int:
    sess = _check_session_owner(args.session)
    remote_uri = _validate_remote_uri(args.remote)
    key = _resolve_jit_key(args, sess)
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
    cmd = cb.colab_cmd("ssh", "-s", sess, "--", f"bash -lc {shlex.quote(remote_script)}")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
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
    remote_uri = _validate_remote_uri(args.remote)
    key = _resolve_jit_key(args, sess)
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
    cmd = cb.colab_cmd("ssh", "-s", sess, "--", f"bash -lc {shlex.quote(remote_script)}")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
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
    p_launch.add_argument("script_args", nargs=argparse.REMAINDER, help="Optional args passed to script (prefix with --)")
    p_launch.set_defaults(func=cmd_launch)

    p_exec = sub.add_parser("exec", help="Run `colab exec` inside a hard OS process-group timeout")
    p_exec.add_argument("-s", "--session", required=True, help="Target Colab session name")
    p_exec.add_argument("-f", "--file", default=None, help="Local Python file to execute")
    p_exec.add_argument("-c", "--code", default=None, help="Inline Python snippet to execute")
    p_exec.add_argument("--timeout", type=float, default=45.0, help="Timeout passed to colab exec (default: 45)")
    p_exec.add_argument("--grace", type=float, default=15.0, help="Extra seconds before hard SIGKILL (default: 15)")
    p_exec.set_defaults(func=cmd_exec)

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

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
