#!/usr/bin/env python3
"""Transparent multi-account routing shim for `google-colab-cli` (`colab`).

Routes `colab` invocations across configured accounts (`~/.config/colab-cli/accounts.json`
or `$COLAB_ACCOUNTS_FILE`):
  - Honors explicit `--auth` / `--config` passthrough untouched (zero interference).
  - Resolves `COLAB_ACCOUNT=<name>` or `-s/--session <sess>` against `board.json` and
    each account's `sessions.json`, injecting `--auth`, `--config`, and
    `GOOGLE_APPLICATION_CREDENTIALS` via `os.execv` (full TTY & signal transparency).
  - Aggregates `colab usage` and `colab sessions` across all enabled accounts when
    invoked without `--auth`, `--config`, `--session`, or `COLAB_ACCOUNT`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def _accounts_file() -> Path:
    env_p = os.environ.get("COLAB_ACCOUNTS_FILE", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return Path.home() / ".config/colab-cli/accounts.json"


def _board_file() -> Path:
    env_p = os.environ.get("COLAB_BOARD_FILE", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return Path.home() / ".config/colab-cli/board.json"


def _real_colab_bin_file() -> Path:
    return _accounts_file().parent / "colab_real_bin.txt"


def _accounts_dir() -> Path:
    return _accounts_file().parent / "accounts"


def find_real_colab() -> str:
    env_bin = os.environ.get("COLAB_REAL_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)

    rec_p = _real_colab_bin_file()
    if rec_p.is_file():
        try:
            cand = rec_p.read_text(encoding="utf-8").strip()
            if cand:
                cp = Path(cand).expanduser()
                if cp.is_file() and os.access(cp, os.X_OK):
                    return str(cp)
        except OSError:
            pass

    self_paths = {os.path.realpath(__file__), os.path.realpath(sys.argv[0])}
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        cand = Path(entry) / "colab"
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                if os.path.realpath(cand) not in self_paths:
                    # Skip our own bash wrapper if it points back to colab_shim.py
                    try:
                        head = cand.read_text(encoding="utf-8", errors="ignore")[:512]
                        if "colab_shim.py" in head:
                            continue
                    except OSError:
                        pass
                    return str(cand)
        except OSError:
            continue

    uv_default = Path.home() / ".local/share/uv/tools/google-colab-cli/bin/colab"
    if uv_default.is_file() and os.access(uv_default, os.X_OK):
        return str(uv_default)
    return ""


def _load_accounts_raw() -> tuple[str, dict[str, dict[str, Any]]]:
    ap = _accounts_file()
    if not ap.exists():
        return "", {}
    try:
        raw = json.loads(ap.read_text(encoding="utf-8"))
    except Exception:
        return "", {}
    if not isinstance(raw, dict):
        return "", {}
    accs_raw = raw.get("accounts")
    if not isinstance(accs_raw, dict):
        return "", {}
    out: dict[str, dict[str, Any]] = {}
    for name, item in accs_raw.items():
        if not isinstance(item, dict):
            continue
        nm = str(name).strip()
        if not nm:
            continue
        auth = str(item.get("auth") or ("adc" if item.get("adc_file") else "oauth2")).strip().lower()
        if auth not in ("oauth2", "adc"):
            auth = "adc" if item.get("adc_file") else "oauth2"
        default_sf = (
            Path.home() / ".config/colab-cli/sessions.json"
            if nm == "default"
            else _accounts_dir() / nm / "sessions.json"
        )
        sf_raw = str(item.get("sessions_file") or "").strip()
        sf = str(Path(sf_raw).expanduser()) if sf_raw else str(default_sf)
        adc_raw = str(item.get("adc_file") or "").strip()
        adc_f = str(Path(adc_raw).expanduser()) if adc_raw else ""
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
            "priority": prio,
            "max_active": max_act,
            "enabled": bool(item.get("enabled", True)),
        }
    ordered = dict(sorted(out.items(), key=lambda kv: (kv[1]["priority"], kv[0])))
    def_acct = str(raw.get("default_account") or "").strip()
    if def_acct not in ordered or not ordered[def_acct]["enabled"]:
        def_acct = next((n for n, v in ordered.items() if v["enabled"]), next(iter(ordered), ""))
    return def_acct, ordered


def _extract_session_arg(argv: list[str]) -> str:
    for idx, tok in enumerate(argv):
        if tok in ("-s", "--session") and idx + 1 < len(argv):
            return argv[idx + 1].strip()
        if tok.startswith("--session="):
            return tok.split("=", 1)[1].strip()
        if tok.startswith("-s="):
            return tok.split("=", 1)[1].strip()
    return ""


def _extract_subcommand(argv: list[str]) -> str:
    skip_next = False
    opts_with_val = {"-c", "--client-oauth-config", "--config", "--auth"}
    for tok in argv:
        if skip_next:
            skip_next = False
            continue
        if tok in opts_with_val:
            skip_next = True
            continue
        if tok.startswith("-"):
            continue
        return tok
    return ""


def _resolve_session_account(sess: str, accounts: dict[str, dict[str, Any]]) -> str:
    if not sess:
        return ""
    bp = _board_file()
    if bp.exists():
        try:
            raw = json.loads(bp.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for bucket in ("active", "offers"):
                    items = raw.get(bucket, {})
                    if isinstance(items, dict):
                        for rec in items.values():
                            if isinstance(rec, dict) and rec.get("session") == sess:
                                acct = str(rec.get("account") or "").strip()
                                if acct and acct in accounts:
                                    return acct
        except Exception:
            pass
    for nm, spec in accounts.items():
        sf = Path(spec["sessions_file"])
        if not sf.exists():
            continue
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
            if isinstance(data, dict) and sess in data:
                return nm
        except Exception:
            continue
    return ""


def _build_account_cmd_and_env(
    real_colab: str,
    argv: list[str],
    spec: dict[str, Any],
) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    env["COLAB_ACCOUNT"] = spec["name"]
    env["COLAB_CLI_AUTH"] = spec["auth"]
    sf = spec.get("sessions_file") or ""
    if sf:
        env["COLAB_SESSIONS_FILE"] = sf
    if spec["auth"] == "adc" and spec.get("adc_file"):
        env["GOOGLE_APPLICATION_CREDENTIALS"] = spec["adc_file"]
    else:
        gac = env.get("GOOGLE_APPLICATION_CREDENTIALS", "")
        if gac and str(_accounts_dir()) in gac:
            env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)

    prefix: list[str] = [real_colab]
    has_auth = any(a == "--auth" or a.startswith("--auth=") for a in argv)
    has_config = any(a == "--config" or a.startswith("--config=") for a in argv)
    if not has_auth and spec.get("auth"):
        prefix.extend(["--auth", spec["auth"]])
    if not has_config and sf:
        default_sf = str(Path.home() / ".config/colab-cli/sessions.json")
        if sf != default_sf or spec["auth"] == "adc":
            prefix.extend(["--config", sf])
    return prefix + argv, env


def _strip_update_banner(text: str) -> str:
    noise = (
        "a new version of colab cli is available",
        "run 'colab update' to update",
        "to silence this check, set",
    )
    kept = [ln for ln in (text or "").splitlines() if not any(n in ln.lower() for n in noise)]
    return "\n".join(kept).strip()


def _run_aggregated(real_colab: str, argv: list[str], accounts: dict[str, dict[str, Any]], sub: str) -> int:
    enabled = [(nm, sp) for nm, sp in accounts.items() if sp.get("enabled", True)]
    if not enabled:
        os.execv(real_colab, [real_colab, *argv])

    def run_one(item: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], subprocess.CompletedProcess[str]]:
        nm, sp = item
        cmd, env = _build_account_cmd_and_env(real_colab, argv, sp)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
        return nm, sp, proc

    with ThreadPoolExecutor(max_workers=min(4, len(enabled))) as pool:
        results = list(pool.map(run_one, enabled))

    ok_any = False
    tot_bal = 0.0
    have_bal = False
    tot_rate = 0.0
    tot_active = 0
    tot_cap = 0

    for nm, sp, proc in results:
        email = f" ({sp['email']})" if sp.get("email") else ""
        print(f"=== [account: {nm}{email} | auth={sp['auth']}] ===")
        out = proc.stdout.strip()
        err = _strip_update_banner(proc.stderr)
        if proc.returncode == 0:
            ok_any = True
            if out:
                print(out)
            if sub == "usage":
                if m := re.search(r"Current balance:\s*([0-9.]+)", out):
                    tot_bal += float(m.group(1))
                    have_bal = True
                if m := re.search(r"Usage rate:\s*([0-9.]+)/hr", out):
                    tot_rate += float(m.group(1))
                if m := re.search(r"Active assignments:\s*(\d+)", out):
                    tot_active += int(m.group(1))
                tot_cap += int(sp.get("max_active", 2))
        else:
            if out:
                print(out)
            if err:
                print(err, file=sys.stderr)

    if sub == "usage" and ok_any:
        bal_s = f"{tot_bal:.2f}" if have_bal else "unknown"
        print("=== [combined] ===")
        print(f"Total balance: {bal_s} compute units")
        print(f"Total usage rate: {tot_rate:.2f}/hr")
        print(f"Total active assignments: {tot_active}/{tot_cap}")
    return 0 if ok_any else 1


def _has_banned_high_mem(sub: str, args: list[str]) -> bool:
    """Block A100 80GB (--high-mem) on new/run allocations; keep ssh/exec/stop untouched."""
    if sub not in ("new", "run"):
        return False
    for tok in args:
        if tok == "--":
            break
        low = tok.strip().lower()
        if low in ("--high-mem", "--high_mem"):
            return True
        if low.startswith(("--high-mem=", "--high_mem=")):
            val = low.split("=", 1)[1].strip()
            if val not in ("false", "0", "no", "off"):
                return True
    return False


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    sub = _extract_subcommand(args)
    if _has_banned_high_mem(sub, args):
        print(
            "ERROR: A100 80GB (--high-mem) is banned by Colab-Team policy. "
            "Use --gpu G4 (96GB, preferred default) or --gpu A100 (40GB, standalone small experiments only).",
            file=sys.stderr,
        )
        return 2
    real_colab = find_real_colab()
    if not real_colab:
        print("ERROR: real `colab` binary not found in PATH or COLAB_REAL_BIN", file=sys.stderr)
        return 127

    has_explicit = any(a in ("--auth", "--config") or a.startswith(("--auth=", "--config=")) for a in args)
    def_acct, accounts = _load_accounts_raw()
    if not accounts or has_explicit:
        os.execv(real_colab, [real_colab, *args])

    env_acct = os.environ.get("COLAB_ACCOUNT", "").strip()
    if env_acct and env_acct in accounts:
        cmd, env = _build_account_cmd_and_env(real_colab, args, accounts[env_acct])
        os.execvpe(cmd[0], cmd, env)

    sess = _extract_session_arg(args)
    if sess:
        sess_acct = _resolve_session_account(sess, accounts) or def_acct
        if sess_acct and sess_acct in accounts:
            cmd, env = _build_account_cmd_and_env(real_colab, args, accounts[sess_acct])
            os.execvpe(cmd[0], cmd, env)

    enabled_cnt = sum(1 for v in accounts.values() if v.get("enabled", True))
    if sub in ("usage", "sessions") and enabled_cnt > 1 and not any(a in ("-h", "--help") for a in args):
        return _run_aggregated(real_colab, args, accounts, sub)

    if def_acct and def_acct in accounts:
        cmd, env = _build_account_cmd_and_env(real_colab, args, accounts[def_acct])
        os.execvpe(cmd[0], cmd, env)

    os.execv(real_colab, [real_colab, *args])


if __name__ == "__main__":
    raise SystemExit(main())
