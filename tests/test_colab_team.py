"""Regression test suite for Colab-Team (board, grabber, wakeup hooks, and dashboard)."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import shlex
import signal
import socketserver
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_board as cb  # noqa: E402
import colab_grab as cg  # noqa: E402
import colab_sync as cs  # noqa: E402
import colab_tui as ct  # noqa: E402


def _make_fake_colab(tmp_path: Path, script_body: str) -> Path:
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    exe = bin_dir / "colab"
    exe.write_text("#!/usr/bin/env bash\n" + script_body, encoding="utf-8")
    exe.chmod(0o755)
    return bin_dir


def _run_py(script: Path, args: list[str], env: dict[str, str], timeout: int = 20) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script)] + args,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.fixture(autouse=True)
def _isolate_accounts_registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent host ~/.config/colab-cli/accounts.json from leaking into single-account unit tests."""
    if not os.environ.get("COLAB_ACCOUNTS_FILE"):
        monkeypatch.setenv("COLAB_ACCOUNTS_FILE", str(tmp_path / "_isolated_accounts.json"))


def test_shared_board_handoff_gpu_tag_and_stub_injection(tmp_path: Path) -> None:
    board = tmp_path / "shared" / "board.json"
    alice_sess = tmp_path / "alice_sessions.json"
    bob_sess = tmp_path / "bob_sessions.json"
    alice_sess.write_text(
        json.dumps({"alice-sft-g4": {"endpoint": "m-s-teamg4001", "token": "tok"}}),
        encoding="utf-8",
    )

    base_env = os.environ.copy()
    base_env["COLAB_BOARD_FILE"] = str(board)
    base_env["COLAB_BOARD_SKIP_LIVE_CHECK"] = "1"

    env_alice = {**base_env, "COLAB_OWNER": "alice", "COLAB_SESSIONS_FILE": str(alice_sess)}
    env_bob = {**base_env, "COLAB_OWNER": "bob", "COLAB_SESSIONS_FILE": str(bob_sess)}

    # Cross-owner write is rejected
    bad = _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "alice-sft"], env_bob)
    assert bad.returncode != 0
    assert "owner mismatch" in bad.stderr.lower()

    # Alice registers, updates progress, Bob waits, Alice finishes with team handoff
    assert _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["register", "alice-sft", "--session", "alice-sft-g4", "--gpu", "G4", "--vram", "97887", "--eta-min", "60"],
        env_alice,
    ).returncode == 0
    assert _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["progress", "alice-sft", "--pct", "95", "--eta-min", "3", "--phase", "sync"],
        env_alice,
    ).returncode == 0
    assert _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["wait", "bob-eval", "--min-vram", "75000"],
        env_bob,
    ).returncode == 0

    fin = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["finish", "alice-sft", "--session", "alice-sft-g4", "--allow-team"],
        env_alice,
    )
    assert fin.returncode == 0
    assert "HANDOFF alice-sft-g4 -> bob-eval" in fin.stdout

    # Bob claims and receives real GPU tag ("G4") + local 0600 SessionState stub
    clm = _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "bob-eval"], env_bob)
    assert clm.returncode == 0
    parts = clm.stdout.strip().split()
    assert parts[0] == "CLAIMED"
    assert parts[1] == "bob-eval-g4"
    assert parts[2] == "97887"
    assert parts[3] == "G4"

    assert bob_sess.exists()
    assert stat.S_IMODE(bob_sess.stat().st_mode) == 0o600
    stub = json.loads(bob_sess.read_text(encoding="utf-8"))["bob-eval-g4"]
    assert stub["endpoint"] == "m-s-teamg4001"
    assert stub["accelerator"] == "G4"
    assert stub["token_expires_at"] is None


def test_target_exclusivity_fallback_and_reap_on_handoff(tmp_path: Path) -> None:
    board = tmp_path / "board.json"
    env_a = {**os.environ, "COLAB_BOARD_FILE": str(board), "COLAB_BOARD_SKIP_LIVE_CHECK": "1", "COLAB_OWNER": "alice"}
    env_b = {**env_a, "COLAB_OWNER": "bob"}
    env_c = {**env_a, "COLAB_OWNER": "carol"}

    _run_py(SCRIPTS_DIR / "colab_board.py", ["register", "alice-run", "--session", "alice-run-g4", "--endpoint", "m-s-ep1", "--gpu", "G4", "--vram", "97887"], env_a)
    _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "bob-zombie", "--min-vram", "75000"], env_b)
    _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "carol-live", "--min-vram", "75000"], env_c)

    fin = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["finish", "alice-run", "--session", "alice-run-g4", "--allow-team", "--offer-ttl-min", "10", "--target-grace-min", "5"],
        env_a,
    )
    assert fin.returncode == 0
    assert "-> bob-zombie" in fin.stdout

    # During target exclusivity window, Carol cannot steal from Bob
    c1 = _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "carol-live"], env_c)
    assert c1.returncode == 1

    # Simulate target_expires_at elapsed (Bob crashed without cancelling)
    st = json.loads(board.read_text(encoding="utf-8"))
    st["offers"]["alice-run-g4"]["target_expires_at"] = time.time() - 5
    oid = st["offers"]["alice-run-g4"]["offer_id"]
    board.write_text(json.dumps(st), encoding="utf-8")

    # Now Carol cleanly claims the warm GPU!
    c2 = _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "carol-live"], env_c)
    assert c2.returncode == 0
    assert c2.stdout.strip().endswith("G4")

    # Alice's safety reap sees ALREADY_CLAIMED (rc=0, DO NOT STOP)
    rp = _run_py(SCRIPTS_DIR / "colab_board.py", ["reap", "alice-run", "--session", "alice-run-g4", "--offer-id", oid], env_a)
    assert rp.returncode == 0
    assert "ALREADY_CLAIMED" in rp.stdout


def test_stale_active_prune_and_sync_reconciliation(tmp_path: Path) -> None:
    board = tmp_path / "board.json"
    fake_bin = _make_fake_colab(
        tmp_path,
        """
if [ "$1" = "sessions" ]; then
  echo "[?] m-s-peer-alive | Hardware: G4 | Shape: Standard | Variant: GPU"
  exit 0
fi
exit 0
""",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board),
        "COLAB_OWNER": "alice",
    }
    now = time.time()
    board.write_text(
        json.dumps(
            {
                "version": 1,
                "active": {
                    "alice-ancient": {
                        "task": "alice-ancient", "owner": "alice", "session": "alice-ancient-g4",
                        "endpoint": "m-s-old", "vm_born_at": now - 27 * 3600, "started_at": now - 27 * 3600, "updated_at": now - 27 * 3600,
                    },
                    "alice-dead": {
                        "task": "alice-dead", "owner": "alice", "session": "alice-dead-g4",
                        "endpoint": "m-s-gone", "vm_born_at": now - 600, "started_at": now - 600, "updated_at": now - 600,
                    },
                    "bob-alive": {
                        "task": "bob-alive", "owner": "bob", "session": "bob-alive-g4",
                        "endpoint": "m-s-peer-alive", "vm_born_at": now - 600, "started_at": now - 600, "updated_at": now - 600,
                    },
                },
                "waiters": {},
                "offers": {},
                "claimed_ids": {},
            }
        ),
        encoding="utf-8",
    )

    res = _run_py(SCRIPTS_DIR / "colab_board.py", ["sync"], env)
    assert res.returncode == 0
    st = json.loads(board.read_text(encoding="utf-8"))
    assert "alice-ancient" not in st["active"]
    assert "alice-dead" not in st["active"]
    assert "bob-alive" in st["active"]


def test_webhook_redaction_and_existing_session_reuse(tmp_path: Path) -> None:
    secret_tok = "SUPER_SECRET_TOKEN_XYZ_987654"
    assert secret_tok not in cg.redact_url(f"https://open.feishu.cn/open-apis/bot/v2/hook/{secret_tok}?sign=abc")
    assert cg.redact_url(f"https://oapi.dingtalk.com/robot/send?access_token={secret_tok}") == "https://oapi.dingtalk.com/***"

    received: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length).decode("utf-8")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, *args: object) -> None:
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        board = tmp_path / "board.json"
        fake_bin = _make_fake_colab(
            tmp_path,
            """
if [ "$1" = "sessions" ]; then
  echo "[alice-sft-g4] m-s-exist01 | Hardware: G4 | Shape: Standard | Variant: GPU"
  exit 0
fi
if [ "$1" = "ssh" ]; then
  echo "NVIDIA RTX PRO 6000 Blackwell, 97887"
  exit 0
fi
exit 0
""",
        )
        env = {
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "COLAB_BOARD_FILE": str(board),
            "COLAB_OWNER": "alice",
        }
        hook_url = f"http://127.0.0.1:{port}/hook/{secret_tok}?access_token={secret_tok}"
        res = _run_py(
            SCRIPTS_DIR / "colab_grab.py",
            ["alice-sft", "--eta-min", "45", "--wake-webhook", hook_url],
            env,
        )
        assert res.returncode == 0
        assert res.stdout.strip() == "GRABBED alice-sft-g4 G4 97887"
        assert secret_tok not in res.stderr
        assert secret_tok not in res.stdout
        assert len(received) == 1
        assert received[0]["mode"] == "EXISTING"
        assert received[0]["gpu"] == "G4"
        assert received[0]["vram_mib"] == 97887

        st = json.loads(board.read_text(encoding="utf-8"))
        assert "alice-sft" in st["active"]
        assert st["active"]["alice-sft"]["gpu"] == "G4"
    finally:
        srv.shutdown()
        srv.server_close()


def test_sigterm_cancels_wait_and_umask_0660_lock(tmp_path: Path) -> None:
    board = tmp_path / "shared" / "board.json"
    fake_bin = _make_fake_colab(
        tmp_path,
        """
if [ "$1" = "sessions" ]; then exit 0; fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  echo "Active assignments: 0"
  exit 0
fi
if [ "$1" = "new" ]; then
  echo "503 Service Unavailable" >&2
  exit 1
fi
exit 0
""",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board),
        "COLAB_OWNER": "alice",
    }

    old_umask = os.umask(0o077)
    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                str(SCRIPTS_DIR / "colab_grab.py"),
                "alice-sig",
                "--max-min", "5",
                "--backoff-min", "10",
                "--backoff-max", "10",
                "--claim-poll-sec", "2",
                "--stagger-sec", "0",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Wait until board.json records alice-sig waiting and assign.lock.0 exists
        deadline = time.time() + 10
        while time.time() < deadline:
            if board.exists() and (board.parent / "assign.lock.0").exists():
                st = json.loads(board.read_text(encoding="utf-8"))
                if "alice-sig" in st.get("waiters", {}):
                    break
            time.sleep(0.1)
        assert (board.parent / "assign.lock.0").exists()
        assert stat.S_IMODE((board.parent / "assign.lock.0").stat().st_mode) == 0o660

        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=10)
        assert proc.returncode == 130
        assert "cancelled wait entry" in err.lower()
        st = json.loads(board.read_text(encoding="utf-8"))
        assert "alice-sig" not in st["waiters"]
    finally:
        os.umask(old_umask)


def test_dashboard_title_shell_quoting_and_headless_render(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_cmd: list[str] = []

    def fake_run_pg(cmd: list[str], timeout_sec: float) -> tuple[int, str, str, bool]:
        captured_cmd.extend(cmd)
        return (0, "===GPU===\nNO_GPU\n===PROCS===\n===DISK===\n===LOGFILE===\nNONE\n===LOGTAIL===\n", "", False)

    monkeypatch.setattr(ct, "_run_cmd_pg", fake_run_pg)
    tricky_log = '/content/my log $(touch /tmp/pwned) "a".log'
    tel = ct.probe_session_gpu("alice-sft-g4", remote_log=tricky_log, probe_via="ssh")
    assert tel.status == "ok"
    probe_script = captured_cmd[-1]
    assert f"LF={shlex.quote(tricky_log)}" in probe_script
    assert f'LF="{tricky_log}"' not in probe_script

    async def _run_ui() -> None:
        app = ct.ColabTopApp(
            me_owner="alice",
            initial_snapshot=ct.BoardSnapshot(fetched_at=time.time(), balance=100.0, usage_rate=11.2, active_count=1),
        )
        assert app.TITLE == "Colab-Team dashboard"
        async with app.run_test(size=(124, 34)) as pilot:
            await pilot.pause(0.1)
            top_bar = app.query_one("#top-bar")
            assert "Colab-Team dashboard" in str(top_bar.border_title)

    asyncio.run(_run_ui())


def test_412_cooldown_switches_to_handoff_watch_and_claims(tmp_path: Path) -> None:
    board = tmp_path / "board.json"
    fake_bin = _make_fake_colab(
        tmp_path,
        """
if [ "$1" = "sessions" ]; then exit 0; fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  echo "Active assignments: 2"
  exit 0
fi
if [ "$1" = "new" ]; then
  echo "HTTP 412 Precondition Failed: Too many active sessions" >&2
  exit 1
fi
exit 0
""",
    )
    env_a = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    env_b = {**env_a, "COLAB_OWNER": "bob"}

    proc = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPTS_DIR / "colab_grab.py"),
            "alice-wait412",
            "--max-min", "2",
            "--max-active", "0",
            "--cooldown-sec", "60",
            "--claim-poll-sec", "0.3",
            "--stagger-sec", "0",
        ],
        env=env_a,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # Wait until 412 trips cooldown on board.json
    deadline = time.time() + 10
    while time.time() < deadline:
        if board.exists():
            st = json.loads(board.read_text(encoding="utf-8"))
            if float(st.get("cooldown_until") or 0) > time.time():
                break
        time.sleep(0.1)
    assert board.exists()
    assert float(json.loads(board.read_text(encoding="utf-8")).get("cooldown_until") or 0) > time.time()

    # Bob finishes a warm G4 with --allow-team while Alice is in 412 cooldown
    _run_py(SCRIPTS_DIR / "colab_board.py", ["register", "bob-done", "--session", "bob-done-g4", "--endpoint", "m-s-warmg4", "--gpu", "G4", "--vram", "97887"], env_b)
    fin = _run_py(SCRIPTS_DIR / "colab_board.py", ["finish", "bob-done", "--session", "bob-done-g4", "--allow-team"], env_b)
    assert fin.returncode == 0

    out, err = proc.communicate(timeout=10)
    assert proc.returncode == 0
    assert out.strip() == "CLAIMED alice-wait412-g4 97887 G4"
    assert "cooldown" in err.lower()


def test_on_wake_fail_hold_reaps_and_stops_unclaimed(tmp_path: Path) -> None:
    board = tmp_path / "board.json"
    stop_marker = tmp_path / "stopped.txt"
    fake_bin = _make_fake_colab(
        tmp_path,
        f"""
if [ "$1" = "sessions" ]; then exit 0; fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  echo "Active assignments: 0"
  exit 0
fi
if [ "$1" = "new" ]; then
  exit 0
fi
if [ "$1" = "ssh" ]; then
  echo "NVIDIA RTX PRO 6000 Blackwell, 97887"
  exit 0
fi
if [ "$1" = "stop" ]; then
  echo "$@" >> "{stop_marker}"
  exit 0
fi
exit 0
""",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    res = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        [
            "alice-failwake",
            "--pools", "g4",
            "--max-min", "0",
            "--wake-cmd", "exit 1",
            "--on-wake-fail", "hold",
            "--wake-fail-grace-min", "0.02",
        ],
        env,
        timeout=20,
    )
    assert res.returncode == 0
    assert stop_marker.exists()
    assert "alice-failwake-g4" in stop_marker.read_text(encoding="utf-8")


def test_colab_cli_auth_env_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COLAB_CLI_AUTH", raising=False)
    assert cb.colab_cmd("sessions") == ["colab", "sessions"]
    assert ct.colab_cmd("usage") == ["colab", "usage"]

    monkeypatch.setenv("COLAB_CLI_AUTH", "adc")
    assert cb.colab_cmd("sessions") == ["colab", "--auth", "adc", "sessions"]
    assert cb.colab_cmd("--logtostderr", "usage") == ["colab", "--auth", "adc", "--logtostderr", "usage"]
    assert ct.colab_cmd("ssh", "-s", "alice-sft-g4") == ["colab", "--auth", "adc", "ssh", "-s", "alice-sft-g4"]


def test_install_sh_link_only_creates_personal_symlinks(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".claude").mkdir(parents=True)
    (fake_home / ".codex").mkdir(parents=True)
    env = {**os.environ, "HOME": str(fake_home)}
    env.pop("COLAB_TEAM_SKILL_DIR", None)
    r = subprocess.run(["bash", str(REPO_ROOT / "install.sh"), "--link-only"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for rel in (".agents/skills/colab-team", ".claude/skills/colab-team", ".codex/skills/colab-team"):
        link_p = fake_home / rel
        assert link_p.is_symlink(), f"missing symlink: {rel}"
        assert link_p.resolve() == REPO_ROOT.resolve()


def test_install_sh_server_wrappers_source_shared_env_and_respect_overrides(tmp_path: Path) -> None:
    bin_dir = tmp_path / "usr_local_bin"
    env_file = tmp_path / "srv_env.sh"
    shared_board = tmp_path / "srv_board" / "board.json"
    override_board = tmp_path / "override_board.json"
    env_file.write_text(
        f': "${{COLAB_BOARD_FILE:={shared_board}}}"\n'
        f': "${{COLAB_OWNER:=serveruser}}"\n'
        'export COLAB_BOARD_FILE COLAB_OWNER\n',
        encoding="utf-8",
    )

    install_env = {
        **os.environ,
        "COLAB_TEAM_BIN_DIR": str(bin_dir),
        "COLAB_TEAM_PYTHON": sys.executable,
        "COLAB_TEAM_ENV_FILE": str(env_file),
        "COLAB_TEAM_SKIP_SKILL": "1",
    }
    res = subprocess.run(["bash", str(REPO_ROOT / "install.sh")], env=install_env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert (bin_dir / "colab-board").is_file()
    assert (bin_dir / "colab-sync").is_file()
    assert (bin_dir / "colab-team-dashboard").is_file()
    assert sys.executable in (bin_dir / "colab-team-dashboard").read_text(encoding="utf-8")

    # Non-login invocation picks up /srv/colab-team/env.sh automatically
    clean_env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    r1 = subprocess.run([str(bin_dir / "colab-board"), "whoami"], env=clean_env, capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert r1.stdout.strip() == "serveruser"

    # Explicit caller override wins over shared env.sh
    r2 = subprocess.run(
        [str(bin_dir / "colab-board"), "show", "--no-live"],
        env={**clean_env, "COLAB_BOARD_FILE": str(override_board)},
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, r2.stderr
    assert str(override_board) in r2.stdout


def test_dashboard_honors_colab_sessions_file_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_sess = tmp_path / "custom_sessions.json"
    monkeypatch.setenv("COLAB_SESSIONS_FILE", str(custom_sess))
    app = ct.ColabTopApp(me_owner="alice")
    assert app.sessions_file == custom_sess


def test_colab_sync_push_excludes_data_enforces_cap_and_zero_xattrs(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    (proj / "src").mkdir(parents=True)
    (proj / "data" / "raw").mkdir(parents=True)
    (proj / "src" / "train.py").write_text("print('ok')\n", encoding="utf-8")
    (proj / "data" / "raw" / "huge.bin").write_bytes(b"X" * (2 * 1024 * 1024))
    (proj / "data" / "tiny.json").write_text('{"ok": true}\n', encoding="utf-8")
    (proj / "big_src.txt").write_bytes(b"A" * (600 * 1024))

    # 1) Exceeding --max-mb fails fast listing offenders
    env = {**os.environ, "COLAB_OWNER": "alice"}
    r_cap = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["push", "-s", "alice-sft-g4", str(proj), "--max-mb", "0.2", "--dry-run"],
        env,
    )
    assert r_cap.returncode == 2
    assert "big_src.txt" in r_cap.stderr
    assert "huge.bin" not in r_cap.stderr  # data/ excluded before size check

    # 2) Streaming tarball excludes data/raw, honors --include, emits zero xattrs
    received_tar = tmp_path / "received.tar.gz"
    fake_bin = _make_fake_colab(
        tmp_path,
        f"""
if [ "$1" = "ssh" ]; then
  cat > "{received_tar}"
  exit 0
fi
exit 0
""",
    )
    env_push = {**env, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
    r_ok = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["push", "-s", "alice-sft-g4", str(proj), "--include", "data/tiny.json", "--max-mb", "2"],
        env_push,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    assert "SYNCED 3 files" in r_ok.stdout

    import tarfile

    with tarfile.open(received_tar, "r:gz") as tf:
        names = sorted(tf.getnames())
        assert names == ["big_src.txt", "data/tiny.json", "src/train.py"]
        for m in tf.getmembers():
            assert not any("xattr" in k.lower() for k in m.pax_headers)


def test_colab_sync_launch_two_step_byte_check_and_setsid(tmp_path: Path) -> None:
    script = tmp_path / "setup.sh"
    script.write_text("#!/usr/bin/env bash\necho HELLO_SETUP\n", encoding="utf-8")
    expected_len = len(script.read_bytes())

    # 1) Byte mismatch aborts before step 2
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    fake_bad = _make_fake_colab(
        bad_dir,
        """
if [ "$1" = "ssh" ]; then
  echo "0"
  exit 0
fi
exit 0
""",
    )
    r_bad = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["launch", "-s", "alice-sft-g4", str(script), "--verify-sec", "0"],
        {**os.environ, "PATH": f"{fake_bad}:{os.environ['PATH']}", "COLAB_OWNER": "alice"},
    )
    assert r_bad.returncode == 1
    assert "byte mismatch" in r_bad.stderr

    # 2) Valid upload + 429 retry on step 2 + setsid ALIVE check
    calls_file = tmp_path / "calls.txt"
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    fake_ok = _make_fake_colab(
        ok_dir,
        f"""
echo "$@" >> "{calls_file}"
n=$(wc -l < "{calls_file}")
if [ "$n" -eq 1 ]; then
  cat | wc -c
  exit 0
fi
if [ "$n" -eq 2 ]; then
  echo "[colab] Already-active SSH session (HTTP 429)" >&2
  exit 255
fi
echo "COLAB_SYNC_STATE ALIVE 4321"
echo "HELLO_SETUP"
exit 0
""",
    )
    r_ok = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["launch", "-s", "alice-sft-g4", str(script), "--verify-sec", "0", "--retry-delay", "0.05"],
        {**os.environ, "PATH": f"{fake_ok}:{os.environ['PATH']}", "COLAB_OWNER": "alice"},
    )
    assert r_ok.returncode == 0, r_ok.stderr
    assert f"LAUNCHED pid=4321 state=ALIVE bytes={expected_len}" in r_ok.stdout
    assert "HELLO_SETUP" in r_ok.stdout
    calls = calls_file.read_text(encoding="utf-8")
    assert "setsid" in calls


def test_colab_sync_exec_kills_hung_colab_exec_on_timeout(tmp_path: Path) -> None:
    fake_hang = _make_fake_colab(
        tmp_path,
        """
if [ "$1" = "exec" ]; then
  sleep 30
  exit 0
fi
exit 0
""",
    )
    t0 = time.monotonic()
    r = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["exec", "-s", "alice-sft-g4", "-c", "print(1)", "--timeout", "0.3", "--grace", "0.7"],
        {**os.environ, "PATH": f"{fake_hang}:{os.environ['PATH']}", "COLAB_OWNER": "alice"},
        timeout=10,
    )
    dt = time.monotonic() - t0
    assert r.returncode == 124
    assert "hard timeout" in r.stderr
    assert dt < 5.0


def test_colab_sync_jit_key_save_and_load_miss_hit(tmp_path: Path) -> None:
    calls = tmp_path / "jit_calls.txt"
    fake_bin = _make_fake_colab(
        tmp_path,
        f"""
echo "$@" >> "{calls}"
if echo "$*" | grep -q "COLAB_JIT_KEY"; then
  echo "COLAB_JIT_KEY sm80-cu130-py312-sglang1.0.0"
  exit 0
fi
if echo "$*" | grep -q "COLAB_JIT_SAVED"; then
  echo "COLAB_JIT_SAVED 52428800 3"
  exit 0
fi
if echo "$*" | grep -q "COLAB_JIT_LOADED"; then
  if echo "$*" | grep -q "miss-key"; then
    echo "COLAB_JIT_MISS"
  else
    echo "COLAB_JIT_LOADED 52428800"
  fi
  exit 0
fi
exit 0
""",
    )
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "COLAB_OWNER": "alice"}

    # 1) Auto-probed ABI key
    r_key = _run_py(SCRIPTS_DIR / "colab_sync.py", ["jit-key", "-s", "alice-sft-a100", "--pkg", "sglang"], env)
    assert r_key.returncode == 0, r_key.stderr
    assert r_key.stdout.strip() == "sm80-cu130-py312-sglang1.0.0"

    # 2) Save to HF Buckets uses arch-keyed path
    r_save = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["jit-save", "-s", "alice-sft-a100", "--remote", "hf://buckets/org/cache/jit", "--pkg", "sglang"],
        env,
    )
    assert r_save.returncode == 0, r_save.stderr
    assert "JIT_SAVED key=sm80-cu130-py312-sglang1.0.0 dirs=3 size=50.00MiB" in r_save.stdout

    # 3) Load hit & clean rc=0 miss fallback
    r_hit = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["jit-load", "-s", "alice-sft-a100", "--remote", "hf://buckets/org/cache/jit", "--key", "sm80-cu130-py312-sglang1.0.0"],
        env,
    )
    assert r_hit.returncode == 0, r_hit.stderr
    assert "JIT_LOADED key=sm80-cu130-py312-sglang1.0.0 size=50.00MiB" in r_hit.stdout

    r_miss = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["jit-load", "-s", "alice-sft-a100", "--remote", "gs://my-bucket/jit", "--key", "miss-key"],
        env,
    )
    assert r_miss.returncode == 0, r_miss.stderr
    assert "JIT_CACHE_MISS key=miss-key" in r_miss.stdout


def test_dashboard_429_exec_fallback_subdir_logs_and_ui_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ssh_called = tmp_path / "ssh_called.flag"
    fake_bin = _make_fake_colab(
        tmp_path,
        f"""
if [ "$1" = "ssh" ]; then
  echo 1 >> "{ssh_called}"
  echo "[colab] Already-active SSH session (HTTP 429)" >&2
  exit 255
fi
if [ "$1" = "exec" ]; then
  cat <<'EOF'
===GPU===
NVIDIA A100-SXM4-80GB, 63, 80067, 81920, 68, 115.82, 400.00
===PROCS===
13348, sglang::scheduler, 49772
===DISK===
/dev/sda1 253403070464 53687091200 199715979264 22% /content
===LOGFILE===
/content/alice-w0/wave0.log
===LOGTAIL===
step 100 loss=0.23
all_gates_passed=True
EOF
  exit 0
fi
exit 0
""",
    )
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")

    # 1a) Default probe_via='exec' NEVER invokes `colab ssh` (zero SSH 429 contention)
    tel_default = ct.probe_session_gpu("alice-w0-a100", task_name="alice-w0")
    assert tel_default.status == "ok"
    assert tel_default.via == "exec"
    assert tel_default.gpu_name == "NVIDIA A100-SXM4-80GB"
    assert tel_default.gpu_util == 63.0
    assert tel_default.vram_used_mib == 80067.0
    assert tel_default.log_source == "/content/alice-w0/wave0.log"
    assert tel_default.log_tail == ["step 100 loss=0.23", "all_gates_passed=True"]
    assert not ssh_called.exists()

    # 1b) Explicit probe_via='ssh' falls back to `colab exec` on SSH 429
    tel = ct.probe_session_gpu("alice-w0-a100", task_name="alice-w0", probe_via="ssh")
    assert ssh_called.exists()
    assert tel.status == "ok"
    assert tel.via == "exec"
    assert "429" in tel.message

    # 1c) probe_via='auto' falls back to ssh when exec fails
    auto_dir = tmp_path / "auto_bin"
    auto_dir.mkdir(parents=True, exist_ok=True)
    fake_auto = _make_fake_colab(
        auto_dir,
        """
if [ "$1" = "exec" ]; then
  echo "RuntimeError: Connection was lost." >&2
  exit 1
fi
if [ "$1" = "ssh" ]; then
  cat <<'EOF'
===GPU===
NVIDIA L4, 42, 12000, 23034, 60, 50.0, 72.0
===PROCS===
===DISK===
===LOGFILE===
/content/alice-l4/run.log
===LOGTAIL===
ok_via_ssh
EOF
  exit 0
fi
exit 0
""",
    )
    monkeypatch.setenv("PATH", f"{fake_auto}:{os.environ['PATH']}")
    tel_auto = ct.probe_session_gpu("alice-l4", probe_via="auto")
    assert tel_auto.status == "ok"
    assert tel_auto.via == "ssh"
    assert tel_auto.log_tail == ["ok_via_ssh"]
    # While probe_via='exec' stays SSH-free even if exec fails
    tel_exec_fail = ct.probe_session_gpu("alice-l4", probe_via="exec")
    assert tel_exec_fail.status == "error"
    assert tel_exec_fail.via == "exec"

    # 2) Probe shell script checks session/task subdirs and /content/*/*.log
    sh = ct._build_probe_sh("/content/run.log", session="alice-w0-a100", task_name="alice-w0")
    assert "/content/alice-w0-a100/*.log" in sh
    assert "/content/alice-w0/*.log" in sh
    assert "/content/*/*.log" in sh

    # 3) Process-group timeout cleans up hung child quickly
    t0 = time.monotonic()
    rc_to, _o, _e, timed_out = ct._run_cmd_pg(["bash", "-c", "sleep 30"], timeout_sec=0.3)
    assert timed_out is True
    assert rc_to == 124
    assert time.monotonic() - t0 < 3.0

    # 4) Sparkline empty/all-zero helper avoids full-height red bar
    assert ct._spark_series([]) == []
    assert ct._spark_series([0.0, 0.0]) == []
    assert ct._spark_series([100.0]) == [0.0, 100.0]

    # 5) Headless TUI: literal [g] preserved, empty sparklines stay [], consecutive 429s retain cached telemetry
    async def _run_ui() -> None:
        sess = ct.LiveSession(
            name="alice-w0-a100",
            endpoint="gpu-a100-hm-test",
            hardware="A100",
            shape="High-RAM",
            variant="GPU",
            owner="alice",
            est_cu_hr=10.99,
            is_local=True,
        )
        snap = ct.BoardSnapshot(
            fetched_at=time.time(),
            balance=100.0,
            usage_rate=0.0,
            active_count=1,
            sessions=[sess],
        )
        app = ct.ColabTopApp(
            me_owner="alice",
            initial_snapshot=snap,
            mock_probe_fn=lambda s: ct.GpuTelemetry(session=s, probed_at=time.time(), status="busy_429", message="SSH busy (429)"),
        )
        async with app.run_test(size=(124, 34)) as pilot:
            await pilot.pause(0.15)
            log_title = app.query_one("#tel-log-title", ct.Static)
            assert "press [g] to pull" in str(log_title.render())
            assert list(app.query_one("#vram-spark", ct.Sparkline).data or []) == []
            assert list(app.query_one("#gpu-spark", ct.Sparkline).data or []) == []
            assert list(app.query_one("#burn-spark", ct.Sparkline).data or []) == []

            ok_tel = ct.GpuTelemetry(
                session="alice-w0-a100",
                probed_at=time.time(),
                status="ok",
                via="exec",
                message="SSH busy (429) — via Jupyter exec",
                gpu_name="NVIDIA A100-SXM4-80GB",
                gpu_util=50.0,
                vram_used_mib=40960.0,
                vram_total_mib=81920.0,
                log_source="/content/alice-w0/wave0.log",
                log_tail=["good line"],
            )
            app.post_message(ct.TelemetryLoaded(ok_tel))
            await pilot.pause(0.1)
            assert "via exec (SSH 429)" in str(app.query_one("#tel-header", ct.Static).render())

            # Consecutive 429 and transient exec errors must both preserve cached metrics & logs
            for st_name in ("busy_429", "busy_429", "error"):
                app.post_message(
                    ct.TelemetryLoaded(
                        ct.GpuTelemetry(
                            session="alice-w0-a100",
                            probed_at=time.time(),
                            status=st_name,
                            message="transient probe error",
                        )
                    )
                )
                await pilot.pause(0.1)
            cached = app.telemetry_cache["alice-w0-a100"]
            assert cached.status == "error"
            assert cached.vram_total_mib == 81920.0
            assert cached.log_tail == ["good line"]

    asyncio.run(_run_ui())


def test_rest_probe_and_grab_full_slot_guard_and_vram_downgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.server
    import threading

    # 1) Local mock Colab runtime proxy serving /api/colab/resources, /api/contents, and /files Range
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.headers.get("X-Colab-Runtime-Proxy-Token") != "tok-secret":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/api/colab/resources":
                payload = (
                    ")]}'\n"
                    + json.dumps(
                        {
                            "memory": {"totalBytes": 189928583168, "freeBytes": 169558503424},
                            "disks": [{"filesystem": {"label": "kernel", "totalBytes": 253055008768, "usedBytes": 58148634624}}],
                            "gpus": [
                                {
                                    "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                                    "memoryUsedBytes": 89106939904,
                                    "memoryTotalBytes": 102641958912,
                                    "gpuUtilization": 0.92,
                                }
                            ],
                        }
                    )
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/api/contents/content/alice-g4?content=1":
                payload = json.dumps(
                    {
                        "type": "directory",
                        "content": [
                            {"type": "file", "name": "old.log", "path": "content/alice-g4/old.log", "last_modified": "2026-12-01T00:00:00Z"},
                            {"type": "file", "name": "train.log", "path": "content/alice-g4/train.log", "last_modified": "2026-12-03T01:00:00Z"},
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/files/content/alice-g4/train.log":
                body = "step 1\nstep 2\nstep 3\n".encode("utf-8")
                self.send_response(206 if self.headers.get("Range") else 200)
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        sessions_file = tmp_path / "sessions.json"
        sessions_file.write_text(
            json.dumps(
                {
                    "alice-g4": {
                        "url": f"http://127.0.0.1:{port}",
                        "token": "tok-secret",
                    }
                }
            ),
            encoding="utf-8",
        )
        tel = ct.probe_session_gpu("alice-g4", task_name="alice-g4", probe_via="rest", sessions_file=sessions_file)
        assert tel.status == "ok"
        assert tel.via == "rest"
        assert tel.gpu_name == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        assert abs(tel.gpu_util - 92.0) < 0.1
        assert tel.vram_total_mib > 97000
        assert tel.ram_total_gb > 170
        assert tel.disk_total_gb > 230
        assert tel.log_source == "/content/alice-g4/train.log"
        assert tel.log_tail == ["step 1", "step 2", "step 3"]
    finally:
        srv.shutdown()
        srv.server_close()

    # 2) Fast REST VRAM downgrade check in colab_grab catches A100 40G and stops it without SSH
    import colab_grab as cg  # noqa: E402

    class _DowngradeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            payload = (
                ")]}'\n"
                + json.dumps({"gpus": [{"name": "NVIDIA A100-SXM4-40GB", "memoryTotalBytes": 40960 * 1024 * 1024}]})
            ).encode("utf-8")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

    srv2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DowngradeHandler)
    port2 = srv2.server_address[1]
    th2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    th2.start()
    try:
        sf2 = tmp_path / "sessions_40g.json"
        sf2.write_text(json.dumps({"alice-a100": {"url": f"http://127.0.0.1:{port2}", "token": "t"}}), encoding="utf-8")
        monkeypatch.setenv("COLAB_SESSIONS_FILE", str(sf2))
        stop_calls: list[list[str]] = []

        def fake_subproc_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            stop_calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with monkeypatch.context() as mp:
            mp.setattr(cg.subprocess, "run", fake_subproc_run)
            ok, vram = cg.verify_vram_safe("alice-a100", min_vram=75000, retry_delay=0.05)
        assert ok is False
        assert vram == 40960
        assert len(stop_calls) == 1 and "stop" in stop_calls[0]
        assert not any("ssh" in c for c in stop_calls)
    finally:
        srv2.shutdown()
        srv2.server_close()

    # 3) Full-slot guard (default --max-active 2): skips `colab new` 503 probes & claims warm handoff
    board = tmp_path / "board_full.json"
    new_called = tmp_path / "new_called.flag"
    full_dir = tmp_path / "full_bin"
    full_dir.mkdir(parents=True, exist_ok=True)
    fake_full = _make_fake_colab(
        full_dir,
        f"""
if [ "$1" = "sessions" ]; then exit 0; fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  echo "Active assignments: 2"
  exit 0
fi
if [ "$1" = "new" ]; then
  echo 1 >> "{new_called}"
  echo "HTTP 503 Service Unavailable" >&2
  exit 1
fi
exit 0
""",
    )
    env_a = {
        **os.environ,
        "PATH": f"{fake_full}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    env_b = {**env_a, "COLAB_OWNER": "bob"}

    # 3a) Single-shot (--max-min 0) exits 2 cleanly and cancels waiter without calling `colab new`
    r_single = _run_py(SCRIPTS_DIR / "colab_grab.py", ["alice-full-once", "--max-min", "0"], env_a)
    assert r_single.returncode == 2
    assert "Full-slot guard" in r_single.stderr
    assert not new_called.exists()
    assert "alice-full-once" not in json.loads(board.read_text(encoding="utf-8")).get("waiters", {})

    # 3b) Watch mode pauses probes (0 `colab new` calls) and intercepts Bob's warm handoff
    proc = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPTS_DIR / "colab_grab.py"),
            "alice-full-watch",
            "--max-min", "1",
            "--full-slot-poll-sec", "5",
            "--claim-poll-sec", "0.2",
        ],
        env=env_a,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.8)
    assert not new_called.exists()
    _run_py(SCRIPTS_DIR / "colab_board.py", ["register", "bob-warm", "--session", "bob-warm-g4", "--endpoint", "m-s-warm", "--gpu", "G4", "--vram", "97887"], env_b)
    fin = _run_py(SCRIPTS_DIR / "colab_board.py", ["finish", "bob-warm", "--session", "bob-warm-g4", "--allow-team"], env_b)
    assert fin.returncode == 0, fin.stderr
    out, err = proc.communicate(timeout=15)
    assert proc.returncode == 0, err
    assert out.strip() == "CLAIMED alice-full-watch-g4 97887 G4"
    assert "Full-slot guard" in err
    assert not new_called.exists()


def test_cooperative_yield_priority_return_no_steal_and_tui_idle_alert(tmp_path: Path) -> None:
    board = tmp_path / "board_yield.json"
    sessions_file = tmp_path / "sessions_yield.json"
    sessions_file.write_text(
        json.dumps(
            {
                "alice-taska-g4": {"endpoint": "ep-a", "url": "http://127.0.0.1:9", "token": ""},
                "alice-solo-g4": {"endpoint": "ep-solo", "url": "http://127.0.0.1:9", "token": ""},
            }
        ),
        encoding="utf-8",
    )
    fake_dir = tmp_path / "yield_bin"
    fake_dir.mkdir(parents=True, exist_ok=True)
    fake_colab = _make_fake_colab(
        fake_dir,
        """
if [ "$1" = "sessions" ]; then
  echo "[alice-taska-g4] ep-a | Hardware: G4 | Shape: Standard | Variant: GPU"
  echo "[alice-solo-g4] ep-solo | Hardware: G4 | Shape: Standard | Variant: GPU"
  exit 0
fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  echo "Active assignments: 2"
  exit 0
fi
exit 1
""",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_colab}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board),
        "COLAB_SESSIONS_FILE": str(sessions_file),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }

    # 1) Register active taskA; queue taskB then taskC (both P0)
    r_reg = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["register", "alice-taska", "--session", "alice-taska-g4", "--endpoint", "ep-a", "--gpu", "G4", "--vram", "97887"],
        env,
    )
    assert r_reg.returncode == 0, r_reg.stderr
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "alice-taskb", "--min-vram", "75000"], env).returncode == 0
    time.sleep(0.02)
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "alice-taskc", "--min-vram", "75000"], env).returncode == 0

    # 2) taskA yields during audit -> handed directly to earliest waiter taskB & grants P1 credit to taskA
    r_yld = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["yield", "alice-taska", "--session", "alice-taska-g4", "--reason", "audit"],
        env,
    )
    assert r_yld.returncode == 0, r_yld.stderr
    assert "YIELDED alice-taska-g4 -> alice-taskb" in r_yld.stdout
    assert "priority_credit=P1" in r_yld.stdout

    # taskB claims alice-taska-g4 (same-owner handoff keeps session name alice-taska-g4)
    r_clm = _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "alice-taskb"], env)
    assert r_clm.returncode == 0, r_clm.stderr
    assert r_clm.stdout.strip() == "CLAIMED alice-taska-g4 97887 G4"

    # 3) Anti-steal regression: taskA running colab-grab must NOT steal alice-taska-g4 while active under taskB
    r_nosteal = _run_py(SCRIPTS_DIR / "colab_grab.py", ["alice-taska", "--max-min", "0"], env)
    assert r_nosteal.returncode == 2
    assert "currently active under [alice-taskb]" in r_nosteal.stderr
    st = json.loads(board.read_text(encoding="utf-8"))
    assert "alice-taskb" in st["active"] and "alice-taska" not in st["active"]
    assert "alice-taska" in st["priority_credits"]  # preserved across cancelled single-shot grab

    # 4) taskA rejoins wait queue -> auto-inherits P1 credit and beats earlier P0 waiter taskC on finish!
    r_wait = _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "alice-taska", "--min-vram", "75000"], env)
    assert r_wait.returncode == 0, r_wait.stderr
    assert "priority=P1" in r_wait.stdout
    r_fin = _run_py(SCRIPTS_DIR / "colab_board.py", ["finish", "alice-taskb", "--session", "alice-taska-g4"], env)
    assert r_fin.returncode == 0, r_fin.stderr
    assert "HANDOFF alice-taska-g4 -> alice-taska" in r_fin.stdout
    r_reclaim = _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "alice-taska"], env)
    assert r_reclaim.returncode == 0, r_reclaim.stderr
    st2 = json.loads(board.read_text(encoding="utf-8"))
    assert "alice-taska" not in st2.get("priority_credits", {})

    # 5) Yield with NO eligible waiters -> YIELD_OPEN (rc=4); colab-grab atomically self-reclaims
    _run_py(SCRIPTS_DIR / "colab_board.py", ["cancel", "alice-taskc"], env)
    _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["register", "alice-solo", "--session", "alice-solo-g4", "--endpoint", "ep-solo", "--gpu", "G4", "--vram", "97887"],
        env,
    )
    r_open = _run_py(SCRIPTS_DIR / "colab_board.py", ["yield", "alice-solo", "--session", "alice-solo-g4"], env)
    assert r_open.returncode == 4, r_open.stderr
    assert "YIELD_OPEN alice-solo-g4" in r_open.stdout
    r_self = _run_py(SCRIPTS_DIR / "colab_grab.py", ["alice-solo", "--max-min", "0"], env)
    assert r_self.returncode == 0, r_self.stderr
    assert r_self.stdout.strip() == "CLAIMED alice-solo-g4 97887 G4"
    assert "claiming atomically via board" in r_self.stderr

    # 6) Headless Textual TUI: continuous GPU <5% for >=10m triggers IDLE yield alert; active GPU clears it
    async def _run_idle_ui() -> None:
        now = time.time()
        snap = ct.BoardSnapshot(
            fetched_at=now,
            balance=1000.0,
            usage_rate=11.2,
            active_count=1,
            sessions=[
                ct.LiveSession(
                    name="alice-taska-g4",
                    endpoint="ep-a",
                    owner="alice",
                    hardware="G4",
                    shape="Standard",
                    variant="GPU",
                    est_cu_hr=11.2,
                    is_local=True,
                )
            ],
            active_tasks={
                "alice-taska": {"task": "alice-taska", "owner": "alice", "session": "alice-taska-g4", "endpoint": "ep-a"}
            },
            waiters={
                "alice-next": {
                    "task": "alice-next",
                    "owner": "alice",
                    "min_vram_mib": 75000,
                    "priority": 1,
                    "created_at": now - 120,
                    "expires_at": now + 3600,
                }
            },
            offers={
                "alice-other-g4": {
                    "session": "alice-other-g4",
                    "owner": "alice",
                    "from_task": "alice-other",
                    "yield_from": "alice-other",
                    "yield_open": True,
                    "grace": True,
                    "target": "",
                    "gpu": "G4",
                    "vram_mib": 97887,
                    "offered_at": now - 60,
                    "expires_at": now + 1800,
                }
            },
        )
        app = ct.ColabTopApp(
            me_owner="alice",
            initial_session="alice-taska-g4",
            idle_alert_min=10.0,
            initial_snapshot=snap,
            mock_probe_fn=lambda s: ct.GpuTelemetry(
                session=s,
                probed_at=now - 720,
                status="ok",
                via="rest",
                gpu_name="NVIDIA RTX PRO 6000",
                gpu_util=0.0,
                vram_used_mib=85000.0,
                vram_total_mib=97887.0,
            ),
        )
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.pause(0.2)
            hdr_txt = str(app.query_one("#tel-header", ct.Static).render())
            handoff_txt = str(app.query_one("#handoff-content", ct.Static).render())
            assert "IDLE 12m" in hdr_txt
            assert "1 waiter(s) queued" in hdr_txt
            assert "colab-board yield" in hdr_txt
            assert "[YIELD]" in handoff_txt
            assert "[P1]" in handoff_txt

            # Active GPU clears idle alert
            app.post_message(
                ct.TelemetryLoaded(
                    ct.GpuTelemetry(
                        session="alice-taska-g4",
                        probed_at=time.time(),
                        status="ok",
                        via="rest",
                        gpu_name="NVIDIA RTX PRO 6000",
                        gpu_util=96.0,
                        vram_used_mib=85000.0,
                        vram_total_mib=97887.0,
                    )
                )
            )
            await pilot.pause(0.15)
            hdr_after = str(app.query_one("#tel-header", ct.Static).render())
            assert "IDLE" not in hdr_after
            assert "alice-taska-g4" not in app.idle_since

    asyncio.run(_run_idle_ui())


def test_shared_pool_vm_return_pin_return_hold_and_same_vm(tmp_path: Path) -> None:
    board = tmp_path / "shared_pool" / "board.json"
    alice_sess = tmp_path / "alice_s.json"
    bob_sess = tmp_path / "bob_s.json"
    charlie_sess = tmp_path / "charlie_s.json"
    alice_sess.write_text(
        json.dumps({"alice-sft-g4": {"endpoint": "ep-shared-1", "token": "tok-a"}}),
        encoding="utf-8",
    )

    base_env = {
        **os.environ,
        "COLAB_BOARD_FILE": str(board),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
    }
    env_a = {**base_env, "COLAB_OWNER": "alice", "COLAB_SESSIONS_FILE": str(alice_sess)}
    env_b = {**base_env, "COLAB_OWNER": "bob", "COLAB_SESSIONS_FILE": str(bob_sess)}
    env_c = {**base_env, "COLAB_OWNER": "charlie", "COLAB_SESSIONS_FILE": str(charlie_sess)}

    # 1) Alice registers on shared board; Bob waits; Alice yields WITHOUT explicit --allow-team
    assert _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["register", "alice-sft", "--session", "alice-sft-g4", "--endpoint", "ep-shared-1", "--gpu", "G4", "--vram", "97887"],
        env_a,
    ).returncode == 0
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "bob-eval", "--min-vram", "75000"], env_b).returncode == 0

    r_yld = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["yield", "alice-sft", "--session", "alice-sft-g4", "--reason", "audit"],
        env_a,
    )
    assert r_yld.returncode == 0, r_yld.stderr
    assert "YIELDED alice-sft-g4 -> bob-eval" in r_yld.stdout
    assert "pinned as next-up on ep-shared-1" in r_yld.stdout

    # Bob claims -> isolation reminder printed & borrowed_return_to recorded
    r_b_clm = _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "bob-eval"], env_b)
    assert r_b_clm.returncode == 0, r_b_clm.stderr
    assert r_b_clm.stdout.strip() == "CLAIMED bob-eval-g4 97887 G4"
    assert "/content/venvs/bob-eval" in r_b_clm.stderr
    st = json.loads(board.read_text(encoding="utf-8"))
    assert st["active"]["bob-eval"]["borrowed_return_to"] == "alice-sft"
    assert st["vm_return_queue"]["ep-shared-1"][0]["task"] == "alice-sft"

    # 2) Bob queues his own bob-next; Alice becomes ready with --same-vm; Bob finishes WITHOUT --allow-team
    # Tier 0 MUST return ep-shared-1 directly to Alice (lender), beating Bob's own bob-next!
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "bob-next", "--min-vram", "75000"], env_b).returncode == 0
    r_aw = _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "alice-sft", "--min-vram", "75000", "--same-vm"], env_a)
    assert r_aw.returncode == 0, r_aw.stderr
    assert "priority=P1" in r_aw.stdout and "same_vm=ep-shared-1" in r_aw.stdout

    r_bfin = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["finish", "bob-eval", "--session", "bob-eval-g4"],
        env_b,
    )
    assert r_bfin.returncode == 0, r_bfin.stderr
    assert "HANDOFF bob-eval-g4 -> alice-sft" in r_bfin.stdout
    assert "RETURN-TO-LENDER" in r_bfin.stdout

    # Alice reclaims exact home VM (keeping her existing alice-sft-g4 live token)
    r_aclm = _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "alice-sft"], env_a)
    assert r_aclm.returncode == 0, r_aclm.stderr
    assert r_aclm.stdout.strip() == "CLAIMED alice-sft-g4 97887 G4"
    assert json.loads(alice_sess.read_text(encoding="utf-8"))["alice-sft-g4"]["token"] == "tok-a"
    st2 = json.loads(board.read_text(encoding="utf-8"))
    assert "ep-shared-1" not in st2.get("vm_return_queue", {})

    # 3) Tier 2 bounded RETURN_HOLD: Alice yields -> Charlie jumps in -> Charlie finishes while Alice still coding
    _run_py(SCRIPTS_DIR / "colab_board.py", ["cancel", "bob-next"], env_b)
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "charlie-fast", "--min-vram", "75000"], env_c).returncode == 0
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["yield", "alice-sft", "--session", "alice-sft-g4"], env_a).returncode == 0
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "charlie-fast"], env_c).returncode == 0

    r_cfin = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["finish", "charlie-fast", "--session", "charlie-fast-g4", "--return-hold-min", "30"],
        env_c,
    )
    assert r_cfin.returncode == 4, r_cfin.stderr
    assert "RETURN_HOLD charlie-fast-g4" in r_cfin.stdout
    assert "return_to=alice-sft" in r_cfin.stdout

    # Extract offer_id; verify force-reap after expiry returns SAFE_TO_STOP and cleans stale return pin
    import re as _re
    m_oid = _re.search(r"offer_id=([a-f0-9]+)", r_cfin.stdout)
    assert m_oid is not None
    r_reap = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["reap", "charlie-fast", "--session", "charlie-fast-g4", "--offer-id", m_oid.group(1), "--force"],
        env_c,
    )
    assert r_reap.returncode == 3, r_reap.stderr
    assert "SAFE_TO_STOP charlie-fast-g4" in r_reap.stdout
    st3 = json.loads(board.read_text(encoding="utf-8"))
    assert "ep-shared-1" not in st3.get("vm_return_queue", {})

    # 4) Dashboard renders [next→alice-sft], [RETURN-HOLD→alice-sft], and [SAME-VM]
    async def _run_return_ui() -> None:
        now = time.time()
        snap = ct.BoardSnapshot(
            fetched_at=now,
            balance=1200.0,
            usage_rate=11.2,
            active_count=1,
            sessions=[
                ct.LiveSession(
                    name="bob-eval-g4",
                    endpoint="ep-shared-1",
                    owner="bob",
                    hardware="G4",
                    shape="Standard",
                    variant="GPU",
                    est_cu_hr=11.2,
                    is_local=True,
                )
            ],
            active_tasks={
                "bob-eval": {"task": "bob-eval", "owner": "bob", "session": "bob-eval-g4", "endpoint": "ep-shared-1"}
            },
            vm_return_queue={
                "ep-shared-1": [{"task": "alice-sft", "owner": "alice", "expires_at": now + 3600}]
            },
            waiters={
                "alice-sft": {
                    "task": "alice-sft",
                    "owner": "alice",
                    "min_vram_mib": 75000,
                    "priority": 1,
                    "require_endpoint": "ep-shared-1",
                    "created_at": now - 30,
                    "expires_at": now + 3600,
                }
            },
            offers={
                "charlie-fast-g4": {
                    "session": "charlie-fast-g4",
                    "owner": "charlie",
                    "from_task": "charlie-fast",
                    "return_to": "alice-sft",
                    "return_hold": True,
                    "allow_team": True,
                    "grace": True,
                    "target": "",
                    "gpu": "G4",
                    "vram_mib": 97887,
                    "offered_at": now - 10,
                    "expires_at": now + 1800,
                }
            },
        )
        app = ct.ColabTopApp(me_owner="bob", initial_session="bob-eval-g4", initial_snapshot=snap)
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.pause(0.2)
            hdr_txt = str(app.query_one("#tel-header", ct.Static).render())
            handoff_txt = str(app.query_one("#handoff-content", ct.Static).render())
            assert "[next→alice-sft]" in hdr_txt
            assert "[RETURN-HOLD→alice-sft]" in handoff_txt
            assert "[SAME-VM]" in handoff_txt

    asyncio.run(_run_return_ui())


def test_reserve_prestage_disk_guard_tier05_and_logs_subdir(tmp_path: Path) -> None:
    board = tmp_path / "shared_pre" / "board.json"
    alice_sess = tmp_path / "alice_pre_s.json"
    bob_sess = tmp_path / "bob_pre_s.json"

    # 1) Mock runtime proxy supporting configurable free disk + 2nd-level logs/ discovery
    disk_state = {"free_gb": 30.0}

    class _PreHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/api/colab/resources":
                tot_b = int(200 * (1024**3))
                used_b = int((200.0 - disk_state["free_gb"]) * (1024**3))
                payload = (
                    ")]}'\n"
                    + json.dumps(
                        {
                            "disks": [{"filesystem": {"label": "kernel", "totalBytes": tot_b, "usedBytes": used_b}}],
                            "gpus": [{"name": "NVIDIA RTX PRO 6000", "memoryUsedBytes": 80 * 1024**3, "memoryTotalBytes": 96 * 1024**3, "gpuUtilization": 0.99}],
                        }
                    )
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/api/contents/content/alice-short-g4?content=1":
                payload = json.dumps(
                    {
                        "type": "directory",
                        "content": [
                            {"type": "file", "name": "old.log", "path": "content/alice-short-g4/old.log", "last_modified": "2026-12-03T01:00:00Z"},
                            {"type": "directory", "name": "logs", "path": "content/alice-short-g4/logs"},
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/api/contents/content/alice-short-g4/logs?content=1":
                payload = json.dumps(
                    {
                        "type": "directory",
                        "content": [
                            {"type": "file", "name": "sglang_27b_30000.log", "path": "content/alice-short-g4/logs/sglang_27b_30000.log", "last_modified": "2026-12-03T03:43:00Z"},
                            {"type": "file", "name": "plan_a_ext.log", "path": "content/alice-short-g4/logs/plan_a_ext.log", "last_modified": "2026-12-03T03:35:00Z"},
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/files/content/alice-short-g4/logs/plan_a_ext.log":
                self.send_response(206)
                self.end_headers()
                self.wfile.write(b"[PLAN-A] step 2/20 ok\n")
                return
            self.send_response(404)
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PreHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        alice_sess.write_text(
            json.dumps(
                {
                    "alice-short-g4": {"endpoint": "ep-short", "url": f"http://127.0.0.1:{port}", "token": "tok"},
                    "alice-long-g4": {"endpoint": "ep-long", "url": f"http://127.0.0.1:{port}", "token": "tok"},
                }
            ),
            encoding="utf-8",
        )
        ssh_cmds_log = tmp_path / "ssh_cmds.log"
        pre_bin_dir = tmp_path / "pre_bin"
        pre_bin_dir.mkdir(parents=True, exist_ok=True)
        fake_bin = _make_fake_colab(
            pre_bin_dir,
            f"""
if [ "$1" = "ssh" ]; then
  echo "$@" >> "{ssh_cmds_log}"
  if echo "$*" | grep -q "wc -c"; then
    cat | wc -c
    exit 0
  fi
  if echo "$*" | grep -q "COLAB_SYNC_STATE"; then
    echo "COLAB_SYNC_STATE ALIVE 9876"
    echo "[prestage] downloading weights..."
    exit 0
  fi
  cat >/dev/null
  exit 0
fi
exit 0
""",
        )
        base_env = {
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "COLAB_BOARD_FILE": str(board),
            "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        }
        env_a = {**base_env, "COLAB_OWNER": "alice", "COLAB_SESSIONS_FILE": str(alice_sess)}
        env_b = {**base_env, "COLAB_OWNER": "bob", "COLAB_SESSIONS_FILE": str(bob_sess)}

        # Register 2 active Alice VMs (short ETA 10m vs long ETA 180m with --allow-prestage)
        assert _run_py(
            SCRIPTS_DIR / "colab_board.py",
            ["register", "alice-long", "--session", "alice-long-g4", "--endpoint", "ep-long", "--gpu", "G4", "--vram", "97887", "--eta-min", "180", "--allow-prestage"],
            env_a,
        ).returncode == 0
        assert _run_py(
            SCRIPTS_DIR / "colab_board.py",
            ["register", "alice-short", "--session", "alice-short-g4", "--endpoint", "ep-short", "--gpu", "G4", "--vram", "97887", "--eta-min", "10"],
            env_a,
        ).returncode == 0

        # Earlier normal waiter alice-early joins queue first
        assert _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "alice-early", "--min-vram", "75000"], env_a).returncode == 0
        time.sleep(0.02)

        # 2) `reserve` auto-picks shortest-ETA own VM (alice-short-g4); 2nd reserver gets BUSY_PRESTAGE
        r_res = _run_py(SCRIPTS_DIR / "colab_board.py", ["reserve", "alice-next"], env_a)
        assert r_res.returncode == 0, r_res.stderr
        assert "RESERVED alice-short-g4 endpoint=ep-short for=alice-next" in r_res.stdout

        r_busy = _run_py(
            SCRIPTS_DIR / "colab_board.py",
            ["reserve", "alice-early", "--session", "alice-short-g4"],
            env_a,
        )
        assert r_busy.returncode == 1
        assert "BUSY_PRESTAGE" in r_busy.stderr

        # Cross-owner prestage denied when target did NOT opt in; allowed when target opted in (--allow-prestage)
        r_deny = _run_py(
            SCRIPTS_DIR / "colab_board.py",
            ["reserve", "bob-sneak", "--session", "alice-short-g4", "--allow-prestage"],
            env_b,
        )
        assert r_deny.returncode == 2
        assert "cross-owner prestage denied" in r_deny.stderr

        r_opt = _run_py(
            SCRIPTS_DIR / "colab_board.py",
            ["reserve", "bob-opt", "--session", "alice-long-g4", "--allow-prestage"],
            env_b,
        )
        assert r_opt.returncode == 0, r_opt.stderr
        assert "RESERVED bob-opt-pre-g4 endpoint=ep-long for=bob-opt" in r_opt.stdout
        assert bob_sess.exists()

        # 3) colab-sync prestage: hard-aborts when free disk (30 GiB) < 50 GiB without opening SSH
        proj = tmp_path / "next_proj"
        proj.mkdir()
        (proj / "train.py").write_text("print('train')\n", encoding="utf-8")
        pre_sh = tmp_path / "prestage.sh"
        pre_sh.write_text("#!/usr/bin/env bash\necho STAGE_OK\n", encoding="utf-8")

        r_low = _run_py(
            SCRIPTS_DIR / "colab_sync.py",
            ["prestage", "-s", "alice-short-g4", "--task", "alice-next", "--script", str(pre_sh)],
            env_a,
        )
        assert r_low.returncode == 2
        assert "only 30.0 GiB free" in r_low.stderr
        assert not ssh_cmds_log.exists()

        # Already-reserved VM & cross-owner unreserved VM are both blocked cleanly
        r_b_no = _run_py(
            SCRIPTS_DIR / "colab_sync.py",
            ["prestage", "-s", "alice-short-g4", "--task", "bob-sneak", "--script", str(pre_sh)],
            env_b,
        )
        assert r_b_no.returncode != 0
        assert "already reserved" in r_b_no.stderr
        r_b_cross = _run_py(
            SCRIPTS_DIR / "colab_sync.py",
            ["prestage", "-s", "alice-other-g4", "--task", "bob-sneak", "--script", str(pre_sh)],
            env_b,
        )
        assert r_b_cross.returncode != 0
        assert "cross-owner prestage" in r_b_cross.stderr

        # With 140 GiB free -> pushes clean code & launches detached with CUDA_VISIBLE_DEVICES= + nice/ionice
        disk_state["free_gb"] = 140.0
        r_pre = _run_py(
            SCRIPTS_DIR / "colab_sync.py",
            [
                "prestage", "-s", "alice-short-g4",
                "--task", "alice-next",
                "--local-dir", str(proj),
                "--script", str(pre_sh),
                "--verify-sec", "0",
            ],
            env_a,
        )
        assert r_pre.returncode == 0, r_pre.stderr
        assert "PRESTAGED task=alice-next on=alice-short-g4 free_disk=140.0GiB(rest) pid=9876 state=ALIVE" in r_pre.stdout
        ssh_txt = ssh_cmds_log.read_text(encoding="utf-8")
        assert "CUDA_VISIBLE_DEVICES=" in ssh_txt
        assert "HF_HOME=/content/hf_cache" in ssh_txt
        assert "TMPDIR=/content/alice-next/tmp" in ssh_txt
        assert "nice -n 19" in ssh_txt
        assert "ionice -c 3" in ssh_txt
        assert "HF_HUB_MAX_WORKERS=4" in ssh_txt

        # 4) Tier 0.5 handoff: alice-short finishes -> hands directly to pre-staged alice-next (beating earlier alice-early!)
        r_fin = _run_py(
            SCRIPTS_DIR / "colab_board.py",
            ["finish", "alice-short", "--session", "alice-short-g4"],
            env_a,
        )
        assert r_fin.returncode == 0, r_fin.stderr
        assert "HANDOFF alice-short-g4 -> alice-next" in r_fin.stdout
        assert "PRESTAGED" in r_fin.stdout
        assert _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "alice-next"], env_a).returncode == 0
        st_after = json.loads(board.read_text(encoding="utf-8"))
        assert "ep-short" not in st_after.get("prestage_for", {})

        # 5) Dashboard REST log lookup scans 2nd-level logs/ & picks plan_a_ext.log over noisy sglang_*.log
        tel = ct.probe_session_gpu(
            "alice-short-g4", task_name="alice-short", probe_via="rest", sessions_file=alice_sess
        )
        assert tel.status == "ok"
        assert tel.log_source == "/content/alice-short-g4/logs/plan_a_ext.log"
        assert tel.log_tail == ["[PLAN-A] step 2/20 ok"]

        # Dashboard renders [prestage→bob-opt] on reserved VM
        async def _run_pre_ui() -> None:
            now = time.time()
            snap = ct.BoardSnapshot(
                fetched_at=now,
                balance=1000.0,
                usage_rate=11.2,
                active_count=1,
                sessions=[
                    ct.LiveSession(
                        name="alice-long-g4",
                        endpoint="ep-long",
                        owner="alice",
                        hardware="G4",
                        shape="Standard",
                        variant="GPU",
                        est_cu_hr=11.2,
                        is_local=True,
                    )
                ],
                active_tasks={"alice-long": {"task": "alice-long", "owner": "alice", "session": "alice-long-g4", "endpoint": "ep-long"}},
                prestage_for={"ep-long": {"task": "bob-opt", "expires_at": now + 3600}},
            )
            app = ct.ColabTopApp(me_owner="alice", initial_session="alice-long-g4", initial_snapshot=snap)
            async with app.run_test(size=(130, 40)) as pilot:
                await pilot.pause(0.2)
                hdr_txt = str(app.query_one("#tel-header", ct.Static).render())
                assert "[prestage→bob-opt]" in hdr_txt

        asyncio.run(_run_pre_ui())
    finally:
        srv.shutdown()
        srv.server_close()


def test_watch_sync_daemon_and_launch_companion_sync(tmp_path: Path) -> None:
    # 1) Real bash execution of _build_watch_sync_script: --once, RPO preservation on failure, lock guard, & pid-exit final sync
    hf_bin = tmp_path / "hf_bin"
    hf_bin.mkdir()
    hf_log = tmp_path / "hf_calls.log"
    hf_fail = tmp_path / "hf_fail.flag"
    hf_sleep = tmp_path / "hf_sleep.flag"
    hf_exe = hf_bin / "hf"
    hf_exe.write_text(
        f"""#!/usr/bin/env bash
if [ "$1" = "buckets" ] && [ "$2" = "sync" ] && [ "$3" = "--help" ]; then
  exit 0
fi
echo "$@" >> "{hf_log}"
if [ -f "{hf_sleep}" ]; then
  sleep 1.2
fi
if [ -f "{hf_fail}" ]; then
  echo "simulated bucket 503" >&2
  exit 1
fi
echo "[+ 3 files] 120MB / 120MB"
echo "Sync completed."
exit 0
""",
        encoding="utf-8",
    )
    hf_exe.chmod(0o755)
    hf_env = {**os.environ, "PATH": f"{hf_bin}:{os.environ['PATH']}"}

    src_dir = tmp_path / "runs"
    src_dir.mkdir()
    (src_dir / "ckpt.safetensors").write_bytes(b"weights")
    status_file = tmp_path / "last_sync.json"
    lock_file = tmp_path / "watch_sync.lock"

    once_sh = tmp_path / "watch_once.sh"
    once_sh.write_text(
        cs._build_watch_sync_script(
            src=str(src_dir),
            dst="hf://buckets/org/bkt/runs",
            every_sec=1,
            status_file=str(status_file),
            lock_file=str(lock_file),
            excludes=["*.bak"],
            once=True,
        ),
        encoding="utf-8",
    )
    once_sh.chmod(0o755)

    # (a) First --once succeeds, invokes `hf buckets sync --no-delete` with default + custom excludes, writes last_sync.json
    r_ok = subprocess.run(["bash", str(once_sh)], env=hf_env, capture_output=True, text=True, timeout=15)
    assert r_ok.returncode == 0, r_ok.stderr + r_ok.stdout
    assert "SYNC_OK cycle=1 final=true" in r_ok.stdout
    hf_calls = hf_log.read_text(encoding="utf-8")
    assert f"buckets sync {src_dir} hf://buckets/org/bkt/runs --no-delete" in hf_calls
    assert "--exclude *.tmp" in hf_calls
    assert "--exclude *.sqlite-wal" in hf_calls
    assert "--exclude *.bak" in hf_calls
    rec_ok = json.loads(status_file.read_text(encoding="utf-8"))
    assert rec_ok["ok"] is True
    assert rec_ok["rc"] == 0
    assert rec_ok["final"] is True
    assert rec_ok["last_ok_epoch"] > 0
    assert rec_ok["last_ok_utc"]
    assert "120MB" in rec_ok["detail"]
    prev_ok_epoch = rec_ok["last_ok_epoch"]
    prev_ok_utc = rec_ok["last_ok_utc"]

    # (b) Subsequent failing cycle sets ok=false & rc=1 while preserving prior last_ok_epoch / last_ok_utc RPO timestamp
    hf_fail.write_text("1", encoding="utf-8")
    r_err = subprocess.run(["bash", str(once_sh)], env=hf_env, capture_output=True, text=True, timeout=15)
    assert r_err.returncode == 1
    assert "SYNC_ERR cycle=1 final=true rc=1" in r_err.stdout
    rec_err = json.loads(status_file.read_text(encoding="utf-8"))
    assert rec_err["ok"] is False
    assert rec_err["rc"] == 1
    assert rec_err["last_ok_epoch"] == prev_ok_epoch
    assert rec_err["last_ok_utc"] == prev_ok_utc
    assert "503" in rec_err["detail"]
    hf_fail.unlink()

    # (c) Concurrent invocation hits non-blocking lock and exits cleanly without overlapping sync
    hf_sleep.write_text("1", encoding="utf-8")
    p1 = subprocess.Popen(["bash", str(once_sh)], env=hf_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.35)
    p2 = subprocess.run(["bash", str(once_sh)], env=hf_env, capture_output=True, text=True, timeout=15)
    p1_out, p1_err = p1.communicate(timeout=15)
    hf_sleep.unlink()
    assert p1.returncode == 0, p1_err + p1_out
    assert p2.returncode == 0, p2.stderr
    assert "WATCH_SYNC_ALREADY_RUNNING" in p2.stdout

    # (d) Daemon watching a job PID file runs initial sync, then auto-flushes final sync and exits once PID terminates
    sleeper = subprocess.Popen(["sleep", "0.6"])
    reaper = threading.Thread(target=sleeper.wait, daemon=True)
    reaper.start()
    wpid_file = tmp_path / "train.pid"
    wpid_file.write_text(f"{sleeper.pid}\n", encoding="utf-8")

    daemon_sh = tmp_path / "watch_daemon.sh"
    daemon_sh.write_text(
        cs._build_watch_sync_script(
            src=str(src_dir),
            dst="hf://buckets/org/bkt/runs",
            every_sec=1,
            status_file=str(status_file),
            lock_file=str(tmp_path / "daemon.lock"),
            watch_pid_file=str(wpid_file),
            once=False,
        ),
        encoding="utf-8",
    )
    daemon_sh.chmod(0o755)
    r_dm = subprocess.run(["bash", str(daemon_sh)], env=hf_env, capture_output=True, text=True, timeout=15)
    reaper.join(timeout=5)
    assert r_dm.returncode == 0, r_dm.stderr + r_dm.stdout
    assert "WATCHED_PID_EXITED running final sync" in r_dm.stdout
    assert "final=true" in r_dm.stdout
    rec_fin = json.loads(status_file.read_text(encoding="utf-8"))
    assert rec_fin["ok"] is True
    assert rec_fin["final"] is True
    assert rec_fin["cycle"] >= 2

    # 2) CLI integration: launch --sync-* validation & companion watch-sync + standalone watch-sync
    ssh_log = tmp_path / "ws_ssh.log"
    ws_bin_dir = tmp_path / "ws_bin"
    ws_bin_dir.mkdir()
    fake_bin = _make_fake_colab(
        ws_bin_dir,
        f"""
if [ "$1" = "ssh" ]; then
  echo "$@" >> "{ssh_log}"
  if echo "$*" | grep -q "wc -c"; then
    cat | wc -c
    exit 0
  fi
  if echo "$*" | grep -q "COLAB_SYNC_STATE"; then
    echo "COLAB_SYNC_STATE ALIVE 4321"
    echo "[ok] started"
    exit 0
  fi
  cat >/dev/null
  exit 0
fi
exit 0
""",
    )
    sync_cache_p = tmp_path / "sync_status.json"
    env_a = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_OWNER": "alice",
        "COLAB_BOARD_FILE": str(tmp_path / "board.json"),
        "COLAB_SYNC_CACHE_FILE": str(sync_cache_p),
    }
    train_py = tmp_path / "train.py"
    train_py.write_text("print('training')\n", encoding="utf-8")

    # --sync-every without --sync-dst fails fast before touching SSH
    r_bad = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["launch", "-s", "alice-sft-g4", str(train_py), "--sync-every", "15"],
        env_a,
    )
    assert r_bad.returncode == 2
    assert "--sync-every requires --sync-dst" in r_bad.stderr
    assert not ssh_log.exists()

    # launch with --sync-dst starts main job AND zero-GPU companion watch-sync tied to main PID file
    r_ln = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        [
            "launch", "-s", "alice-sft-g4", str(train_py),
            "--sync-dst", "hf://buckets/org/bkt/runs",
            "--sync-src", "/content/alice-sft-g4/runs",
            "--sync-every", "15",
            "--sync-exclude", "*.bin",
            "--verify-sec", "0",
        ],
        env_a,
    )
    assert r_ln.returncode == 0, r_ln.stderr + r_ln.stdout
    assert "LAUNCHED pid=4321 state=ALIVE" in r_ln.stdout
    assert (
        "WATCH_SYNC pid=4321 state=ALIVE every=15m src=/content/alice-sft-g4/runs "
        "dst=hf://buckets/org/bkt/runs status=/content/alice-sft-g4/last_sync.json"
    ) in r_ln.stdout
    ssh_txt = ssh_log.read_text(encoding="utf-8")
    assert ".colab_train_sync.sh" in ssh_txt
    assert "CUDA_VISIBLE_DEVICES=" in ssh_txt
    assert "nice -n 19" in ssh_txt
    assert "ionice -c 3" in ssh_txt
    assert sync_cache_p.exists()
    sc_data = json.loads(sync_cache_p.read_text(encoding="utf-8"))
    assert sc_data["entries"]["alice-sft-g4"]["sync"]["status"] == "armed"
    assert sc_data["entries"]["alice-sft-g4"]["sync"]["dst"] == "hf://buckets/org/bkt/runs"

    # Standalone watch-sync with gs:// destination
    r_ws = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        [
            "watch-sync", "-s", "alice-sft-g4",
            "--src", "/content/alice-sft-g4/runs",
            "--dst", "gs://my-bkt/runs",
            "--every-min", "10",
            "--verify-sec", "0",
        ],
        env_a,
    )
    assert r_ws.returncode == 0, r_ws.stderr + r_ws.stdout
    assert "WATCH_SYNC pid=4321 state=ALIVE every=10m src=/content/alice-sft-g4/runs dst=gs://my-bkt/runs" in r_ws.stdout


def test_dashboard_hf_sync_telemetry_and_reclaim_retention(tmp_path: Path) -> None:
    now = time.time()
    recent_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 120))
    boot_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 3600 * 11.2))

    class _SyncHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/api/status":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"started": boot_utc, "kernels": 1}).encode("utf-8"))
                return
            if self.path == "/api/colab/resources":
                payload = (
                    ")]}'\n"
                    + json.dumps(
                        {
                            "gpus": [{"name": "NVIDIA RTX PRO 6000", "memoryUsedBytes": 72 * 1024**3, "memoryTotalBytes": 96 * 1024**3, "gpuUtilization": 0.95}],
                            "disks": [{"filesystem": {"label": "kernel", "totalBytes": 200 * 1024**3, "usedBytes": 60 * 1024**3}}],
                        }
                    )
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/api/contents/content/alice-custom?content=1":
                payload = json.dumps(
                    {
                        "type": "directory",
                        "content": [{"type": "directory", "name": "logs", "path": "content/alice-custom/logs"}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/api/contents/content/alice-custom/logs?content=1":
                # Even though watch_sync_last.log is newer than main_runner.log, _pick_best_log must keep main_runner.log!
                payload = json.dumps(
                    {
                        "type": "directory",
                        "content": [
                            {"type": "file", "name": "last_sync.json", "path": "content/alice-custom/logs/last_sync.json", "last_modified": "2026-12-05T13:16:54Z"},
                            {"type": "file", "name": "watch_sync_last.log", "path": "content/alice-custom/logs/watch_sync_last.log", "last_modified": "2026-12-05T13:16:54Z"},
                            {"type": "file", "name": "watch_sync.log", "path": "content/alice-custom/logs/watch_sync.log", "last_modified": "2026-12-05T13:16:54Z"},
                            {"type": "file", "name": "main_runner.log", "path": "content/alice-custom/logs/main_runner.log", "last_modified": "2026-12-05T13:16:19Z"},
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/files/content/alice-custom/logs/main_runner.log":
                self.send_response(206)
                self.end_headers()
                self.wfile.write(b"[TRAIN] step=16/30 ok\n")
                return
            if self.path == "/files/content/alice-custom/logs/last_sync.json":
                # Real-world compact format: {"timestamp": "...", "rc": 0}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"timestamp": recent_utc, "rc": 0}).encode("utf-8"))
                return
            if self.path == "/files/content/alice-custom/logs/watch_sync_last.log":
                self.send_response(206)
                self.end_headers()
                self.wfile.write(b"Sync hf://buckets/org/bkt/v5_runs\n[+ 16 files] 447MB / 447MB\nSync completed.\n")
                return
            if self.path == "/files/content/alice-custom/logs/watch_sync.log":
                self.send_response(206)
                self.end_headers()
                self.wfile.write(f"[WATCH] {recent_utc} sync rc=0\n".encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SyncHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        sess_file = tmp_path / "sessions.json"
        board_file = tmp_path / "board.json"
        sync_cache_file = tmp_path / "sync_status.json"
        sess_file.write_text(
            json.dumps({"alice-custom-g4": {"endpoint": "ep-cust", "url": f"http://127.0.0.1:{port}", "token": "tok"}}),
            encoding="utf-8",
        )

        # 1) REST probe skips watch_sync* in Recent Log AND parses custom logs/last_sync.json + watch_sync_last.log
        tel = ct.probe_session_gpu(
            "alice-custom-g4", task_name="alice-custom", probe_via="rest", sessions_file=sess_file
        )
        assert tel.status == "ok"
        assert abs(tel.vm_born_at - (now - 3600 * 11.2)) < 5.0
        assert tel.log_source == "/content/alice-custom/logs/main_runner.log"
        assert tel.log_tail == ["[TRAIN] step=16/30 ok"]
        assert tel.sync is not None
        assert tel.sync.status == "ok"
        assert tel.sync.dst == "hf://buckets/org/bkt/v5_runs"
        assert "447MB" in tel.sync.detail
        assert abs(tel.sync.last_ok_at - (now - 120)) < 5.0

        # 2) Headless TUI persists live sync snapshot, flags >20m stale & errors, and retains snapshot after sudden reclaim
        async def _run_sync_ui() -> None:
            t_now = time.time()
            snap_live = ct.BoardSnapshot(
                fetched_at=t_now,
                balance=2400.0,
                usage_rate=12.35,
                active_count=1,
                sessions=[
                    ct.LiveSession(
                        name="alice-custom-g4",
                        endpoint="ep-cust",
                        owner="alice",
                        hardware="G4",
                        shape="Standard",
                        variant="GPU",
                        est_cu_hr=11.2,
                        is_local=True,
                    )
                ],
                active_tasks={
                    "alice-custom": {
                        "task": "alice-custom",
                        "owner": "alice",
                        "session": "alice-custom-g4",
                        "endpoint": "ep-cust",
                        "vm_born_at": t_now - 3600 * 11.2,
                        "stage": "GateA 16/30",
                        "progress_pct": 64.0,
                    }
                },
                sessions_ok=True,
            )
            app = ct.ColabTopApp(
                me_owner="alice",
                initial_session="alice-custom-g4",
                board_file=board_file,
                sessions_file=sess_file,
                sync_cache_file=sync_cache_file,
                initial_snapshot=snap_live,
                mock_probe_fn=lambda s: ct.probe_session_gpu(
                    s, task_name="alice-custom", probe_via="rest", sessions_file=sess_file
                ),
            )
            async with app.run_test(size=(136, 40)) as pilot:
                await pilot.pause(0.25)
                sync_txt = str(app.query_one("#tel-sync", ct.Static).render())
                assert "HF Sync" in sync_txt
                assert "OK" in sync_txt
                assert "hf://buckets/org/bkt/v5_runs" in sync_txt
                assert "447MB" in sync_txt
                assert "11.2h" in sync_txt

                # Table row should include the compact HF Sync column badge
                table = app.query_one("#sessions-table", ct.DataTable)
                row_vals = [str(c) for c in table.get_row_at(0)]
                assert any("✓" in v for v in row_vals), row_vals
                assert sync_cache_file.exists()

                # Stale (>20m) sync highlights STALE warning
                stale_tel = ct.GpuTelemetry(
                    session="alice-custom-g4",
                    probed_at=t_now,
                    status="ok",
                    via="rest",
                    gpu_name="NVIDIA RTX PRO 6000",
                    gpu_util=90.0,
                    vram_used_mib=70000.0,
                    vram_total_mib=97887.0,
                    sync=ct.SyncTelemetry(
                        status="ok",
                        rc=0,
                        cycle=5,
                        last_ok_at=t_now - 26 * 60,
                        last_ok_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_now - 26 * 60)),
                        dst="hf://buckets/org/bkt/v5_runs",
                    ),
                )
                app.post_message(ct.TelemetryLoaded(stale_tel))
                await pilot.pause(0.1)
                assert "STALE" in str(app.query_one("#tel-sync", ct.Static).render())

                # Error sync preserves prior last_ok_at & shows ERR rc=1
                err_tel = ct.GpuTelemetry(
                    session="alice-custom-g4",
                    probed_at=t_now,
                    status="ok",
                    via="rest",
                    gpu_name="NVIDIA RTX PRO 6000",
                    gpu_util=90.0,
                    vram_used_mib=70000.0,
                    vram_total_mib=97887.0,
                    sync=ct.SyncTelemetry(
                        status="err",
                        rc=1,
                        cycle=6,
                        last_attempt_at=t_now,
                        detail="HTTP 401 token expired",
                    ),
                )
                app.post_message(ct.TelemetryLoaded(err_tel))
                await pilot.pause(0.1)
                err_txt = str(app.query_one("#tel-sync", ct.Static).render())
                assert "ERR rc=1" in err_txt
                assert "last OK" in err_txt
                assert "401" in err_txt

                # Restore healthy sync before sudden VM reclaim
                app.post_message(ct.TelemetryLoaded(tel))
                await pilot.pause(0.1)

                # Simulate Google Colab suddenly reclaiming the VM -> session disappears from SnapshotLoaded
                snap_reclaimed = ct.BoardSnapshot(
                    fetched_at=time.time(),
                    balance=2400.0,
                    usage_rate=0.0,
                    active_count=0,
                    sessions=[],
                    active_tasks={},
                    sessions_ok=True,
                )
                app.post_message(ct.SnapshotLoaded(snap_reclaimed))
                await pilot.pause(0.15)

                handoff_after = str(app.query_one("#handoff-content", ct.Static).render())
                tel_sync_after = str(app.query_one("#tel-sync", ct.Static).render())
                assert "RECLAIMED HF SYNC" in handoff_after
                assert "[RECLAIMED]" in handoff_after
                assert "alice-custom" in handoff_after
                assert "Last Session (RECLAIMED)" in tel_sync_after
                assert "Last HF Sync:" in tel_sync_after
                assert "hf://buckets/org/bkt/v5_runs" in tel_sync_after

                saved = cb.read_sync_cache(sync_cache_file)
                assert saved["alice-custom"]["alive"] is False
                assert saved["alice-custom"]["ended_reason"] == "reclaimed"

        asyncio.run(_run_sync_ui())
    finally:
        srv.shutdown()
        srv.server_close()


def test_10h_proactive_rotation_board_grab_and_tui(tmp_path: Path) -> None:
    board = tmp_path / "board.json"
    sess_file = tmp_path / "sessions.json"
    fake_bin = _make_fake_colab(
        tmp_path,
        """
if [ "$1" = "usage" ]; then
  echo "Active assignments: 1"
  exit 0
fi
if [ "$1" = "sessions" ]; then
  echo "[alice-train-g4] ep-old-10h | Hardware: G4 | Shape: Standard | Variant: GPU"
  exit 0
fi
if [ "$1" = "new" ]; then
  SESS=""
  while [ $# -gt 0 ]; do
    if [ "$1" = "-s" ]; then
      SESS="$2"
      shift 2
      continue
    fi
    shift
  done
  if [ "$SESS" = "alice-train-r2-g4" ]; then
    echo "ALLOCATED $SESS"
    exit 0
  fi
  exit 1
fi
if [ "$1" = "ssh" ]; then
  echo "NVIDIA RTX PRO 6000, 97887"
  exit 0
fi
exit 0
""",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board),
        "COLAB_SESSIONS_FILE": str(sess_file),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    sess_file.write_text(
        json.dumps(
            {
                "alice-train-g4": {"endpoint": "ep-old-10h", "url": "http://127.0.0.1:9", "token": "t1"},
                "alice-train-r2-g4": {"endpoint": "ep-new-r2", "url": "http://127.0.0.1:9", "token": "t2"},
            }
        ),
        encoding="utf-8",
    )

    assert _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["register", "alice-train", "--session", "alice-train-g4", "--endpoint", "ep-old-10h", "--gpu", "G4", "--vram", "97887"],
        env,
    ).returncode == 0
    now = time.time()
    st = json.loads(board.read_text(encoding="utf-8"))
    st["active"]["alice-train"]["vm_born_at"] = now - 10.6 * 3600
    board.write_text(json.dumps(st), encoding="utf-8")

    # 1a) 10h..11h -> board show shows AGE_10h remind only (not ROLL_DUE yet)
    shw_10 = _run_py(SCRIPTS_DIR / "colab_board.py", ["show", "--no-live"], env)
    assert shw_10.returncode == 0
    assert "up=10h" in shw_10.stdout
    assert "AGE_10h 10.6h" in shw_10.stdout
    assert "ROLL_DUE" not in shw_10.stdout

    # 1b) >=11h WITH short remaining ETA (25m left, finishes ~11.6h < 11.85h) -> FINISH_IN_PLACE (no roll!)
    st = json.loads(board.read_text(encoding="utf-8"))
    st["active"]["alice-train"]["vm_born_at"] = now - 11.2 * 3600
    st["active"]["alice-train"]["eta_at"] = now + 25 * 60
    board.write_text(json.dumps(st), encoding="utf-8")
    shw_fin = _run_py(SCRIPTS_DIR / "colab_board.py", ["show", "--no-live"], env)
    assert shw_fin.returncode == 0
    assert "FINISH_IN_PLACE 11.2h" in shw_fin.stdout
    assert "ROLL_DUE" not in shw_fin.stdout

    # 1c) >=11h with long remaining ETA (90m) -> flags ROLL_DUE >=11h!
    st = json.loads(board.read_text(encoding="utf-8"))
    st["active"]["alice-train"]["eta_at"] = now + 90 * 60
    board.write_text(json.dumps(st), encoding="utf-8")
    shw = _run_py(SCRIPTS_DIR / "colab_board.py", ["show", "--no-live"], env)
    assert shw.returncode == 0
    assert "up=11h" in shw.stdout
    assert "ROLL_DUE 11.2h>=11h!" in shw.stdout

    # 2) reserve auto-pick skips >=11h VMs; explicit --session emits warning
    res_auto = _run_py(SCRIPTS_DIR / "colab_board.py", ["reserve", "alice-next"], env)
    assert res_auto.returncode == 1
    assert "rotation cutoff" in res_auto.stderr

    # 3) --roll-from acquires non-colliding alice-train-r2-g4, preserves old active entry, & prints sync-vm hint
    gr = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        ["alice-train", "--roll-from", "alice-train-g4", "--pools", "g4", "--max-rounds", "1", "--vram-retry-sec", "0"],
        env,
    )
    assert gr.returncode == 0, gr.stderr
    assert "GRABBED alice-train-r2-g4 G4 97887" in gr.stdout
    assert "sync-vm -s alice-train-r2-g4 --from alice-train-g4" in gr.stderr
    st_mid = json.loads(board.read_text(encoding="utf-8"))
    assert st_mid["active"]["alice-train"]["session"] == "alice-train-g4"
    assert st_mid["active"]["alice-train-r2"]["session"] == "alice-train-r2-g4"

    # 4) Default finish max-age-h=10.0 refuses handing >=10h VM to unpinned waiter -> SAFE_TO_STOP (rc=3)
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "alice-queued", "--min-vram", "75000"], env).returncode == 0
    fin = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["finish", "alice-train", "--session", "alice-train-g4"],
        env,
    )
    assert fin.returncode == 3
    assert "SAFE_TO_STOP alice-train-g4" in fin.stdout
    assert "rotate to fresh VM" in fin.stdout

    # 5) Headless TUI renders ROLL10h badge in table & ROLL_DUE in #tel-sync
    async def _run_roll_ui() -> None:
        t_now = time.time()
        snap = ct.BoardSnapshot(
            fetched_at=t_now,
            balance=2400.0,
            usage_rate=11.2,
            active_count=1,
            sessions=[
                ct.LiveSession(
                    name="alice-train-g4",
                    endpoint="ep-old-10h",
                    owner="alice",
                    hardware="G4",
                    shape="Standard",
                    variant="GPU",
                    est_cu_hr=11.2,
                    is_local=True,
                )
            ],
            active_tasks={
                "alice-train": {
                    "task": "alice-train",
                    "owner": "alice",
                    "session": "alice-train-g4",
                    "endpoint": "ep-old-10h",
                    "vm_born_at": t_now - 11.2 * 3600,
                    "eta_at": t_now + 90 * 60,
                    "progress_pct": 75.0,
                }
            },
            sessions_ok=True,
        )
        app = ct.ColabTopApp(
            me_owner="alice",
            initial_session="alice-train-g4",
            board_file=tmp_path / "tui_board.json",
            sessions_file=sess_file,
            sync_cache_file=tmp_path / "tui_sync.json",
            initial_snapshot=snap,
            mock_probe_fn=lambda s: ct.GpuTelemetry(
                session=s,
                probed_at=t_now,
                status="ok",
                via="rest",
                gpu_name="NVIDIA RTX PRO 6000",
                gpu_util=92.0,
                vram_used_mib=70000.0,
                vram_total_mib=97887.0,
            ),
        )
        async with app.run_test(size=(136, 36)) as pilot:
            await pilot.pause(0.2)
            row_vals = [str(c) for c in app.query_one("#sessions-table", ct.DataTable).get_row_at(0)]
            assert any("ROLL11h" in v for v in row_vals), row_vals
            assert any(v.startswith("11h") for v in row_vals), row_vals
            tel_hdr = str(app.query_one("#tel-header", ct.Static).render())
            assert "Up 11h" in tel_hdr and "boot " in tel_hdr
            tel_sync = str(app.query_one("#tel-sync", ct.Static).render())
            assert "ROLL_DUE!" in tel_sync

            # Also verify unregistered live session renders server uptime solely from LiveSession.vm_born_at (/api/status)
            unreg_snap = ct.BoardSnapshot(
                fetched_at=time.time(),
                balance=2400.0,
                usage_rate=11.2,
                active_count=1,
                sessions=[
                    ct.LiveSession(
                        name="alice-unreg-g4",
                        endpoint="ep-unreg",
                        owner="alice",
                        hardware="G4",
                        shape="Standard",
                        variant="GPU",
                        est_cu_hr=11.2,
                        is_local=True,
                        vm_born_at=time.time() - (3 * 3600 + 14 * 60),
                    )
                ],
                active_tasks={},
                sessions_ok=True,
            )
            app.pinned_session = ""
            app.selected_session = "alice-unreg-g4"
            app.post_message(ct.SnapshotLoaded(unreg_snap))
            await pilot.pause(0.15)
            unreg_row = [str(c) for c in app.query_one("#sessions-table", ct.DataTable).get_row_at(0)]
            assert any("3h14m" in v for v in unreg_row), unreg_row
            unreg_hdr = str(app.query_one("#tel-header", ct.Static).render())
            assert "Up 3h14m" in unreg_hdr and "boot " in unreg_hdr

    asyncio.run(_run_roll_ui())


def test_colab_sync_vm_direct_proxy_range_skip_and_security(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_bytes = (b"CKPT_HEAD_" + (b"0123456789ABCDEF" * 150_000))  # ~2.4 MB (> 1 MB chunk threshold)
    small_bytes = b'{"step": 18, "ok": true}\n'
    mtime_iso = "2026-12-05T13:30:00Z"
    expected_tok = "vm-proxy-jwt-secret-123"
    range_calls: list[str] = []
    whole_calls: list[str] = []

    class _OldVmProxyHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _auth_ok(self) -> bool:
            return self.headers.get("X-Colab-Runtime-Proxy-Token") == expected_tok

        def do_HEAD(self) -> None:
            if not self._auth_ok():
                self.send_response(403)
                self.end_headers()
                return
            if self.path == "/files/content/alice-old/runs/ckpt.bin":
                self.send_response(200)
                self.send_header("Content-Length", str(len(ckpt_bytes)))
                self.send_header("X-File-Size", str(len(ckpt_bytes)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:
            if not self._auth_ok():
                self.send_response(403)
                self.end_headers()
                return
            if self.path == "/api/contents/content/alice-old/runs?content=1":
                payload = {
                    "type": "directory",
                    "content": [
                        {"type": "file", "name": "metrics.json", "path": "content/alice-old/runs/metrics.json", "size": len(small_bytes), "last_modified": mtime_iso},
                        {"type": "file", "name": "ckpt.bin", "path": "content/alice-old/runs/ckpt.bin", "size": len(ckpt_bytes), "last_modified": mtime_iso},
                        {"type": "file", "name": ".hf_token", "path": "content/alice-old/runs/.hf_token", "size": 99, "last_modified": mtime_iso},
                        {"type": "file", "name": "state.sqlite-wal", "path": "content/alice-old/runs/state.sqlite-wal", "size": 512, "last_modified": mtime_iso},
                        {"type": "file", "name": "watch_sync.log", "path": "content/alice-old/runs/watch_sync.log", "size": 120, "last_modified": mtime_iso},
                    ],
                }
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode("utf-8"))
                return
            if self.path == "/files/content/alice-old/runs/metrics.json":
                whole_calls.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(small_bytes)
                return
            if self.path == "/files/content/alice-old/runs/ckpt.bin":
                rng = self.headers.get("Range")
                assert rng and rng.startswith("bytes="), f"expected Range header, got {rng!r}"
                range_calls.append(rng)
                s_s, e_s = rng[len("bytes=") :].split("-", 1)
                s_i, e_i = int(s_s), int(e_s)
                chunk = ckpt_bytes[s_i : e_i + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Content-Range", f"bytes {s_i}-{e_i}/{len(ckpt_bytes)}")
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(404)
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OldVmProxyHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        sess_file = tmp_path / "sessions.json"
        board_file = tmp_path / "board.json"
        sess_file.write_text(
            json.dumps(
                {
                    "alice-old-g4": {"endpoint": "ep-old", "url": f"http://127.0.0.1:{port}", "token": expected_tok, "token_expires_at": "2099-01-01T00:00:00Z"},
                    "alice-new-g4": {"endpoint": "ep-new", "url": f"http://127.0.0.1:{port}", "token": "new-tok", "token_expires_at": "2099-01-01T00:00:00Z"},
                    "bob-old-g4": {"endpoint": "ep-bob", "url": f"http://127.0.0.1:{port}", "token": expected_tok, "token_expires_at": "2099-01-01T00:00:00Z"},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("COLAB_SESSIONS_FILE", str(sess_file))
        monkeypatch.setenv("COLAB_BOARD_FILE", str(board_file))
        monkeypatch.setenv("COLAB_OWNER", "alice")
        monkeypatch.setenv("COLAB_BOARD_ENFORCE_OWNER", "1")
        monkeypatch.setenv("COLAB_SYNC_SKIP_TOKEN_REFRESH", "1")

        # 1) Reject hf_cache & venvs by default due to symlink dereferencing
        with pytest.raises(SystemExit):
            cs._resolve_vm_sync_pairs(["/content/hf_cache"], "/content/hf_cache")
        with pytest.raises(SystemExit):
            cs._resolve_vm_sync_pairs(["/content/venvs/p1"], "/content/venvs/p1")

        # 2) Multi-src mapping + dry-run manifest counts only safe files (excludes .hf_token, *.sqlite-wal, watch_sync.log)
        mapped = cs._resolve_vm_sync_pairs(["/content/a/runs", "/content/a/assets"], "/content/b")
        assert mapped == [("/content/a/runs", "/content/b/runs"), ("/content/a/assets", "/content/b/assets")]
        dry = _run_py(
            SCRIPTS_DIR / "colab_sync.py",
            ["sync-vm", "-s", "alice-new-g4", "--from", "alice-old-g4", "--src", "/content/alice-old/runs", "--dest", str(tmp_path / "dst"), "--dry-run"],
            os.environ.copy(),
        )
        assert dry.returncode == 0, dry.stderr
        assert "files=2 excluded=3" in dry.stdout

        # 3) Cross-owner source denied without opt-in
        bad_owner = _run_py(
            SCRIPTS_DIR / "colab_sync.py",
            ["sync-vm", "-s", "alice-new-g4", "--from", "bob-old-g4", "--src", "/content/bob/runs", "--dry-run"],
            os.environ.copy(),
        )
        assert bad_owner.returncode != 0
        assert "cross-owner sync-vm" in bad_owner.stderr

        # 4) Execute real generated worker python script (verifies Range 206 chunks, token auto-unlink, secret exclusions, and delta skip!)
        dst_dir = tmp_path / "dst_runs"
        tok_file = tmp_path / "ephemeral.tok"
        status_file = tmp_path / "sync_vm_status.json"
        worker_file = tmp_path / "worker_sync_vm.py"
        tok_file.write_text(expected_tok + "\n", encoding="utf-8")
        worker_code = cs._build_sync_vm_worker_py(
            src_url=f"http://127.0.0.1:{port}",
            token_file=str(tok_file),
            pairs=[("/content/alice-old/runs", str(dst_dir))],
            excludes=cs.DEFAULT_SYNC_VM_EXCLUDES,
            workers=3,
            chunk_bytes=1024 * 1024,
            status_file=str(status_file),
        )
        worker_file.write_text(worker_code, encoding="utf-8")
        r1 = subprocess.run([sys.executable, str(worker_file)], capture_output=True, text=True, timeout=20)
        assert r1.returncode == 0, r1.stderr + r1.stdout
        assert not tok_file.exists()  # token file unlinked immediately on worker startup
        assert (dst_dir / "metrics.json").read_bytes() == small_bytes
        assert (dst_dir / "ckpt.bin").read_bytes() == ckpt_bytes
        assert not (dst_dir / ".hf_token").exists()
        assert not (dst_dir / "state.sqlite-wal").exists()
        assert not (dst_dir / "watch_sync.log").exists()
        assert len(range_calls) == 3  # 2.4 MB split into 3 x <=1 MB Range calls
        st1 = json.loads(status_file.read_text(encoding="utf-8"))
        assert st1["state"] == "done" and st1["files_done"] == 2 and st1["files_failed"] == 0

        # Second incremental run must skip both files with ZERO /files GET/Range calls!
        range_calls.clear()
        whole_calls.clear()
        tok_file.write_text(expected_tok + "\n", encoding="utf-8")
        r2 = subprocess.run([sys.executable, str(worker_file)], capture_output=True, text=True, timeout=20)
        assert r2.returncode == 0, r2.stderr + r2.stdout
        assert range_calls == []
        assert whole_calls == []
        st2 = json.loads(status_file.read_text(encoding="utf-8"))
        assert st2["state"] == "done" and st2["files_skipped"] == 2 and st2["files_done"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_colab_grab_anti_ban_stagger_jitter_and_412_circuit_breaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Pure backoff & exit deadline helpers
    assert cg._compute_412_cooldown_sec(180.0, 1, no_jitter=True) == 180.0
    assert cg._compute_412_cooldown_sec(180.0, 2, no_jitter=True) == 360.0
    assert cg._compute_412_cooldown_sec(180.0, 3, no_jitter=True) == 720.0
    for hit_n, mult in ((1, 1.0), (2, 2.0), (3, 4.0)):
        val = cg._compute_412_cooldown_sec(180.0, hit_n)
        assert 180.0 * mult * 0.89 <= val <= 180.0 * mult * 1.41

    dl = cg._compute_watch_deadline(1000.0, 20.0, single_shot=False)
    assert 1000.0 + 1200.0 - 180.0 <= dl <= 1000.0 + 1200.0
    assert cg._compute_watch_deadline(1000.0, 20.0, single_shot=True) == 2200.0

    # 2) Staggered secondary pool skips launching when primary pool wins fast
    calls_log = tmp_path / "pool_calls.txt"
    fake_bin = _make_fake_colab(
        tmp_path,
        f"""
if [ "$1" = "sessions" ]; then exit 0; fi
if [ "$1" = "new" ]; then
  echo "$*" >> "{calls_log}"
  exit 0
fi
exit 0
""",
    )
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    monkeypatch.setenv("COLAB_BOARD_FILE", str(tmp_path / "stagger_board.json"))
    won, hit_412, aborted = cg.probe_pools_locked(
        tmp_path / "locks",
        False,
        1,
        0.0,
        0.0,
        [
            ("g4", "alice-stagger-g4", ["--gpu", "G4"], "G4"),
            ("a100", "alice-stagger-a100-40g", ["--gpu", "A100"], "A100"),
        ],
        pool_stagger_sec=1.5,
        no_jitter=False,
    )
    assert not aborted and not hit_412
    assert len(won) == 1 and won[0][0] == "g4"
    recorded = calls_log.read_text(encoding="utf-8").splitlines()
    assert len(recorded) == 1 and "G4" in recorded[0]

    # 3) Consecutive HTTP 412 trips hard circuit breaker at --max-412 2
    cb_dir = tmp_path / "cb_bin"
    cb_dir.mkdir(exist_ok=True)
    cb_calls = tmp_path / "cb_calls.txt"
    cb_bin = _make_fake_colab(
        cb_dir,
        f"""
if [ "$1" = "sessions" ]; then exit 0; fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  echo "Active assignments: 0"
  exit 0
fi
if [ "$1" = "new" ]; then
  echo "$*" >> "{cb_calls}"
  echo "HTTP 412 Precondition Failed: Too many active sessions" >&2
  exit 1
fi
exit 0
""",
    )
    env_cb = {
        **os.environ,
        "PATH": f"{cb_bin}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(tmp_path / "cb_board.json"),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    r_cb = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        [
            "alice-cb",
            "--pools", "g4",
            "--max-min", "2",
            "--max-active", "0",
            "--cooldown-sec", "0.4",
            "--claim-poll-sec", "0.1",
            "--stagger-sec", "0",
            "--max-412", "2",
        ],
        env_cb,
        timeout=15,
    )
    assert r_cb.returncode == 2
    assert "Circuit breaker: 2 consecutive HTTP 412" in r_cb.stderr
    assert len(cb_calls.read_text(encoding="utf-8").splitlines()) == 2
    assert "alice-cb" not in json.loads((tmp_path / "cb_board.json").read_text(encoding="utf-8")).get("waiters", {})


def test_tui_sync_iso_ts_keepalive_isolation_and_debounced_probe(tmp_path: Path) -> None:
    # 1) String ISO-8601 "ts" in last_sync.json parses cleanly without ValueError (REST + exec stdout)
    st_tel = ct._build_sync_telemetry(
        '{"ok":true,"stage":"executor_glm4_9b","ts":"2026-12-08T15:43:20Z"}\n',
        status_path="/content/alice-alpha/last_sync.json",
        checked_vm=True,
    )
    assert st_tel is not None
    assert st_tel.status == "ok"
    assert st_tel.last_ok_utc == "2026-12-08T15:43:20Z"
    assert st_tel.last_ok_at > 0
    assert "executor_glm4_9b" in st_tel.detail

    tel_exec = ct.GpuTelemetry(session="alice-alpha-a100")
    ok_parse = ct._parse_probe_stdout(
        tel_exec,
        "\n".join(
            [
                "===GPU===",
                "NVIDIA A100-SXM4-80GB, 98, 70000, 81920, 62, 290, 400",
                "===PROCS===",
                "===DISK===",
                "/dev/sda1 200000000000 50000000000 150000000000 25% /content",
                "===LOGFILE===",
                "/content/alice-alpha/run.log",
                "===LOGTAIL===",
                "step 1: 10%\rstep 1: 50%\rstep 1: 100%",
                "===SYNCJSON===",
                "PATH:/content/alice-alpha/last_sync.json",
                '{"ok":true,"stage":"executor_glm4_9b","ts":"2026-12-08T15:43:20Z"}',
                "===SYNCLOG===",
            ]
        ),
    )
    assert ok_parse
    assert tel_exec.sync is not None and tel_exec.sync.status == "ok"
    assert tel_exec.log_tail == ["step 1: 100%"]

    # 2) _extract_cli_error strips trailing Colab CLI update banner noise
    noisy_err = "\n".join(
        [
            "Error: Runtime disconnected or quota exceeded",
            "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)",
            "[colab] Run 'colab update' to update.",
            '[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json',
        ]
    )
    assert ct._extract_cli_error(noisy_err, "", "fallback") == "Error: Runtime disconnected or quota exceeded"

    # 3) HTTP/1.1 Keep-Alive reuse, stale-socket reconnect, and timeout fault isolation keeping run.log
    req_state = {"hang_sync": False, "drop_next": False, "client_ports": []}

    class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            req_state["client_ports"].append(self.client_address[1])
            if req_state["drop_next"]:
                req_state["drop_next"] = False
                self.close_connection = True
                self.connection.close()
                return
            if self.path == "/api/colab/resources":
                payload = (
                    ")]}'\n"
                    + json.dumps(
                        {
                            "gpus": [{"name": "NVIDIA A100-SXM4-80GB", "memoryUsedBytes": 60 * 1024**3, "memoryTotalBytes": 80 * 1024**3, "gpuUtilization": 0.99}],
                            "disks": [{"filesystem": {"label": "kernel", "totalBytes": 200 * 1024**3, "usedBytes": 80 * 1024**3}}],
                        }
                    )
                ).encode("utf-8")
                self._send_json(200, payload)
                return
            if self.path == "/api/status":
                self._send_json(200, b'{"started": "2026-12-08T10:00:00Z"}')
                return
            if self.path == "/api/contents/content/alice-ka?content=1":
                payload = json.dumps(
                    {
                        "type": "directory",
                        "content": [
                            {"type": "file", "name": "run.log", "path": "content/alice-ka/run.log", "last_modified": "2026-12-08T11:00:00Z"},
                            {"type": "file", "name": "last_sync.json", "path": "content/alice-ka/last_sync.json", "last_modified": "2026-12-08T11:00:00Z"},
                        ],
                    }
                ).encode("utf-8")
                self._send_json(200, payload)
                return
            if self.path == "/files/content/alice-ka/run.log":
                body = b"warmup\rloading weights\ntrain step 42\n"
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/files/content/alice-ka/last_sync.json":
                if req_state["hang_sync"]:
                    time.sleep(1.5)
                    return
                self._send_json(200, b'{"ok":true,"stage":"sft_ok","ts":"2026-12-08T11:00:00Z"}\n')
                return
            self._send_json(404, b"{}")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _KeepAliveHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        sess_file = tmp_path / "ka_sess.json"
        sess_file.write_text(
            json.dumps({"alice-ka": {"endpoint": "ep-ka", "url": f"http://127.0.0.1:{port}", "token": "tok"}}),
            encoding="utf-8",
        )
        tel_ok = ct.GpuTelemetry(session="alice-ka")
        ok1, err1 = ct._probe_via_rest(tel_ok, "alice-ka", sessions_file=sess_file, timeout_sec=3.0)
        assert ok1 and err1 == ""
        assert tel_ok.vm_born_at > 0
        assert tel_ok.log_source == "/content/alice-ka/run.log"
        assert tel_ok.log_tail == ["loading weights", "train step 42"]
        assert tel_ok.sync is not None and tel_ok.sync.status == "ok"
        assert len(set(req_state["client_ports"])) == 1, f"expected keep-alive single TCP socket, got {req_state['client_ports']}"

        # Force next request on the pooled socket to drop cleanly -> auto-reconnects
        req_state["drop_next"] = True
        st_reconn, body_reconn = ct._rest_get(f"http://127.0.0.1:{port}", "tok", "/api/status", timeout_sec=2.0)
        assert st_reconn == 200 and "started" in body_reconn

        # Timeout on last_sync.json must NOT discard run.log or vm_born_at
        req_state["hang_sync"] = True
        tel_partial = ct.GpuTelemetry(session="alice-ka")
        ok2, _ = ct._probe_via_rest(tel_partial, "alice-ka", sessions_file=sess_file, timeout_sec=0.6)
        assert ok2
        assert tel_partial.vm_born_at > 0
        assert tel_partial.log_tail == ["loading weights", "train step 42"]
    finally:
        with ct._REST_POOL_LOCK:
            for _, (c_obj, _) in list(ct._REST_POOL.items()):
                try:
                    c_obj.close()
                except Exception:
                    pass
            ct._REST_POOL.clear()
        srv.shutdown()
        srv.server_close()

    # 4) Startup sorted target alignment, debounced auto-probe on row switch, and cursor preservation
    async def _run_tui_checks() -> None:
        now = time.time()
        snap1 = ct.BoardSnapshot(
            fetched_at=now,
            balance=1800.0,
            usage_rate=21.98,
            active_count=2,
            sessions=[
                ct.LiveSession("alice-zebra-a100", "ep-z", "A100", "High-RAM", "GPU", "alice", 10.99, vm_born_at=now - 1200),
                ct.LiveSession("alice-alpha-a100", "ep-a", "A100", "High-RAM", "GPU", "alice", 10.99, vm_born_at=now - 3600),
            ],
            sessions_ok=True,
        )
        probed_calls: list[str] = []

        def _mock_probe(s: str) -> ct.GpuTelemetry:
            probed_calls.append(s)
            return ct.GpuTelemetry(
                session=s,
                probed_at=time.time(),
                status="ok",
                via="rest",
                gpu_name="NVIDIA A100-SXM4-80GB",
                gpu_util=88.0,
                vram_used_mib=60000.0,
                vram_total_mib=81920.0,
                log_source="/content/run.log",
                log_tail=[f"log for {s}"],
            )

        app = ct.ColabTopApp(
            me_owner="alice",
            board_file=tmp_path / "b_sort.json",
            sync_cache_file=tmp_path / "s_sort.json",
            initial_snapshot=snap1,
            mock_probe_fn=_mock_probe,
        )
        async with app.run_test(size=(136, 40)) as pilot:
            await pilot.pause(0.15)
            # Row 0 after alphabetical sort is alice-alpha-a100; initial probe matches row 0
            assert app.selected_session == "alice-alpha-a100"
            assert probed_calls == ["alice-alpha-a100"]

            # Move down to alice-zebra-a100 -> debounced 0.4s auto-probe runs automatically
            await pilot.press("down")
            await pilot.pause(0.6)
            assert app.selected_session == "alice-zebra-a100"
            assert probed_calls == ["alice-alpha-a100", "alice-zebra-a100"]

            # Subsequent snapshot rebuild keeps selection & cursor on alice-zebra-a100 (row 1)
            snap2 = ct.BoardSnapshot(
                fetched_at=time.time(),
                balance=1799.0,
                usage_rate=21.98,
                active_count=2,
                sessions=list(snap1.sessions),
                sessions_ok=True,
            )
            app.post_message(ct.SnapshotLoaded(snap2))
            await pilot.pause(0.1)
            assert app.selected_session == "alice-zebra-a100"
            assert app.query_one("#sessions-table", ct.DataTable).cursor_row == 1

    asyncio.run(_run_tui_checks())


def test_colab_grab_dev_l4_lifecycle_slot_guard_and_tui(tmp_path: Path) -> None:
    import asyncio
    import colab_tui as ct  # noqa: E402

    # 1) Happy path (Active=0): Round 1 G4 misses -> opens alice-devok-dev (L4, phase=dev) ->
    #    Round 2 G4 wins -> auto-stops alice-devok-dev & removes board entry BEFORE wake-cmd runs
    d1 = tmp_path / "dev_happy"
    d1.mkdir()
    board1 = d1 / "board.json"
    calls1 = d1 / "calls.log"
    state1 = d1 / "state.txt"
    state1.write_text("0", encoding="utf-8")
    wake_seen = d1 / "wake_seen.txt"
    fake1 = _make_fake_colab(
        d1,
        f"""
if [ "$1" = "sessions" ]; then
  if [ -f "{d1}/dev_live" ]; then echo "[alice-devok-dev] ep-dev L4 Standard GPU"; fi
  exit 0
fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  if [ -f "{d1}/dev_live" ]; then echo "Active assignments: 1"; else echo "Active assignments: 0"; fi
  exit 0
fi
if [ "$1" = "new" ]; then
  echo "new $*" >> "{calls1}"
  if echo "$*" | grep -q -- "--gpu L4"; then
    touch "{d1}/dev_live"
    exit 0
  fi
  n=$(cat "{state1}")
  n=$((n + 1))
  echo "$n" > "{state1}"
  if [ "$n" -ge 2 ]; then exit 0; fi
  echo "HTTP 503 Service Unavailable" >&2
  exit 1
fi
if [ "$1" = "ssh" ]; then
  if echo "$*" | grep -q "alice-devok-dev"; then
    echo "NVIDIA L4, 23034"
  else
    echo "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887"
  fi
  exit 0
fi
if [ "$1" = "stop" ]; then
  echo "stop $*" >> "{calls1}"
  rm -f "{d1}/dev_live"
  exit 0
fi
exit 0
""",
    )
    env1 = {
        **os.environ,
        "PATH": f"{fake1}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board1),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    wake_cmd1 = (
        f"grep -c 'stop -s alice-devok-dev' '{calls1}' > '{wake_seen}' && "
        f"python3 -c 'import json; st=json.load(open(\"{board1}\")); assert \"alice-devok-dev\" not in st[\"active\"]'"
    )
    r1 = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        [
            "alice-devok",
            "--pools", "g4",
            "--max-min", "2",
            "--backoff-min", "0.1",
            "--backoff-max", "0.1",
            "--claim-poll-sec", "0.1",
            "--stagger-sec", "0",
            "--vram-retry-sec", "0.05",
            "--no-jitter",
            "--dev-l4",
            "--wake-cmd", wake_cmd1,
        ],
        env1,
        timeout=20,
    )
    assert r1.returncode == 0, r1.stderr
    assert r1.stdout.strip() == "GRABBED alice-devok-g4 G4 97887"
    assert wake_seen.read_text(encoding="utf-8").strip() == "1"
    c1_lines = calls1.read_text(encoding="utf-8").splitlines()
    assert sum(1 for ln in c1_lines if "--gpu L4" in ln) == 1
    assert any("stop -s alice-devok-dev" in ln for ln in c1_lines)
    b1_data = json.loads(board1.read_text(encoding="utf-8"))
    assert "alice-devok" in b1_data["active"]
    assert "alice-devok-dev" not in b1_data["active"]

    # 2) Dynamic slot guard (Active=1 -> defers L4 -> drops to Active=0 -> opens L4 -> timeout auto-stops L4)
    d2 = tmp_path / "dev_dyn"
    d2.mkdir()
    board2 = d2 / "board.json"
    calls2 = d2 / "calls.log"
    rounds2 = d2 / "rounds.txt"
    rounds2.write_text("0", encoding="utf-8")
    fake2 = _make_fake_colab(
        d2,
        f"""
if [ "$1" = "sessions" ]; then
  if [ -f "{d2}/dev_live" ]; then echo "[alice-dyn-dev] ep-dyn L4 Standard GPU"; fi
  exit 0
fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  r=$(cat "{rounds2}")
  if [ -f "{d2}/dev_live" ]; then
    echo "Active assignments: 1"
  elif [ "$r" -lt 2 ]; then
    echo "Active assignments: 1"
  else
    echo "Active assignments: 0"
  fi
  exit 0
fi
if [ "$1" = "new" ]; then
  echo "new $*" >> "{calls2}"
  if echo "$*" | grep -q -- "--gpu L4"; then
    touch "{d2}/dev_live"
    exit 0
  fi
  r=$(cat "{rounds2}")
  echo $((r + 1)) > "{rounds2}"
  echo "HTTP 503 Service Unavailable" >&2
  exit 1
fi
if [ "$1" = "ssh" ]; then
  echo "NVIDIA L4, 23034"
  exit 0
fi
if [ "$1" = "stop" ]; then
  echo "stop $*" >> "{calls2}"
  rm -f "{d2}/dev_live"
  exit 0
fi
exit 0
""",
    )
    env2 = {
        **os.environ,
        "PATH": f"{fake2}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board2),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    r2 = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        [
            "alice-dyn",
            "--pools", "g4",
            "--max-min", "2",
            "--max-rounds", "3",
            "--backoff-min", "0.1",
            "--backoff-max", "0.1",
            "--claim-poll-sec", "0.1",
            "--stagger-sec", "0",
            "--vram-retry-sec", "0.05",
            "--no-jitter",
            "--dev-l4",
        ],
        env2,
        timeout=20,
    )
    assert r2.returncode == 1, r2.stderr
    assert "deferring companion L4 until >=2 slots free" in r2.stderr
    assert "Auto-stopped companion L4 [alice-dyn-dev]" in r2.stderr
    c2_lines = calls2.read_text(encoding="utf-8").splitlines()
    assert sum(1 for ln in c2_lines if "--gpu L4" in ln) == 1
    assert sum(1 for ln in c2_lines if "stop -s alice-dyn-dev" in ln) == 1
    assert "alice-dyn-dev" not in json.loads(board2.read_text(encoding="utf-8")).get("active", {})

    # 3) --keep-dev-l4 preserves companion L4 on CLAIMED handoff + board show/reserve/TUI dev handling
    d3 = tmp_path / "dev_keep"
    d3.mkdir()
    board3 = d3 / "board.json"
    calls3 = d3 / "calls.log"
    fake3 = _make_fake_colab(
        d3,
        f"""
if [ "$1" = "sessions" ]; then
  if [ -f "{d3}/dev_live" ]; then echo "[alice-keep-dev] ep-keep-dev L4 Standard GPU"; fi
  exit 0
fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  if [ -f "{d3}/dev_live" ]; then echo "Active assignments: 1"; else echo "Active assignments: 0"; fi
  exit 0
fi
if [ "$1" = "new" ]; then
  echo "new $*" >> "{calls3}"
  if echo "$*" | grep -q -- "--gpu L4"; then
    touch "{d3}/dev_live"
    exit 0
  fi
  echo "HTTP 503 Service Unavailable" >&2
  exit 1
fi
if [ "$1" = "ssh" ]; then
  echo "NVIDIA L4, 23034"
  exit 0
fi
if [ "$1" = "stop" ]; then
  echo "stop $*" >> "{calls3}"
  exit 0
fi
exit 0
""",
    )
    env3_a = {
        **os.environ,
        "PATH": f"{fake3}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board3),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    env3_b = {**env3_a, "COLAB_OWNER": "bob"}
    proc3 = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPTS_DIR / "colab_grab.py"),
            "alice-keep",
            "--pools", "g4",
            "--max-min", "1",
            "--backoff-min", "2.0",
            "--backoff-max", "2.0",
            "--claim-poll-sec", "0.15",
            "--stagger-sec", "0",
            "--vram-retry-sec", "0.05",
            "--no-jitter",
            "--dev-l4",
            "--keep-dev-l4",
        ],
        env=env3_a,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # Wait until companion L4 is registered on board.json before Bob finishes warm G4
    deadline3 = time.time() + 10.0
    while time.time() < deadline3:
        if board3.exists():
            cur3 = json.loads(board3.read_text(encoding="utf-8"))
            if "alice-keep-dev" in cur3.get("active", {}):
                break
        time.sleep(0.1)
    assert "alice-keep-dev" in json.loads(board3.read_text(encoding="utf-8")).get("active", {})

    # Verify `reserve` auto-pick ignores phase="dev" active sessions, and `show` displays [DEV]
    r_res = _run_py(SCRIPTS_DIR / "colab_board.py", ["reserve", "alice-other", "--min-vram", "0"], env3_a)
    assert r_res.returncode == 1 and "NO_TARGET" in r_res.stderr
    _run_py(SCRIPTS_DIR / "colab_board.py", ["cancel", "alice-other"], env3_a)
    r_show = _run_py(SCRIPTS_DIR / "colab_board.py", ["show", "--no-live"], env3_a)
    assert r_show.returncode == 0 and "[DEV]" in r_show.stdout

    # Bob finishes warm G4 -> Alice claims it -> alice-keep-dev stays alive (--keep-dev-l4)
    _run_py(SCRIPTS_DIR / "colab_board.py", ["register", "bob-donor", "--session", "bob-donor-g4", "--endpoint", "ep-donor", "--gpu", "G4", "--vram", "97887"], env3_b)
    _run_py(SCRIPTS_DIR / "colab_board.py", ["finish", "bob-donor", "--session", "bob-donor-g4", "--allow-team"], env3_b)
    out3, err3 = proc3.communicate(timeout=15)
    assert proc3.returncode == 0, err3
    assert out3.strip() == "CLAIMED alice-keep-g4 97887 G4"
    assert "Kept companion L4 [alice-keep-dev]" in err3
    c3_lines = calls3.read_text(encoding="utf-8").splitlines()
    assert not any("stop -s alice-keep-dev" in ln for ln in c3_lines)
    b3_data = json.loads(board3.read_text(encoding="utf-8"))
    assert b3_data["active"]["alice-keep-dev"]["phase"] == "dev"

    # Verify TUI renders DEV badge without triggering false IDLE alert on <5% GPU util
    async def _check_dev_tui() -> None:
        now = time.time()
        snap = ct.BoardSnapshot(
            fetched_at=now,
            balance=2000.0,
            usage_rate=2.3,
            active_count=1,
            sessions=[
                ct.LiveSession("alice-keep-dev", "ep-keep-dev", "L4", "Standard", "GPU", "alice", 2.3, vm_born_at=now - 900),
            ],
            active_tasks=b3_data["active"],
            waiters={"bob-wait": {"task": "bob-wait", "owner": "bob", "min_vram_mib": 75000, "created_at": now - 60, "expires_at": now + 3600}},
            sessions_ok=True,
        )
        app = ct.ColabTopApp(
            me_owner="alice",
            board_file=board3,
            sync_cache_file=d3 / "sync.json",
            initial_snapshot=snap,
            mock_probe_fn=lambda s: ct.GpuTelemetry(
                session=s, probed_at=now, status="ok", via="rest", gpu_name="NVIDIA L4", gpu_util=1.0, vram_used_mib=500.0, vram_total_mib=23034.0
            ),
            idle_alert_min=10.0,
        )
        app.idle_since["alice-keep-dev"] = now - 1200  # 20m at 1% util
        async with app.run_test(size=(136, 40)) as pilot:
            await pilot.pause(0.2)
            tbl = app.query_one("#sessions-table", ct.DataTable)
            row_cells = [str(c) for c in tbl.get_row_at(0)]
            assert "DEV" in row_cells
            assert "IDLE" not in row_cells
            hdr_txt = str(app.query_one("#tel-header", ct.Static).render())
            assert "[DEV]" in hdr_txt
            assert "IDLE" not in hdr_txt

    asyncio.run(_check_dev_tui())

    # 4) 412 circuit breaker auto-stops active companion L4, and ineligible L4 skips opening it
    d4 = tmp_path / "dev_412"
    d4.mkdir()
    board4 = d4 / "board.json"
    calls4 = d4 / "calls.log"
    r4_cnt = d4 / "cnt.txt"
    r4_cnt.write_text("0", encoding="utf-8")
    fake4 = _make_fake_colab(
        d4,
        f"""
if [ "$1" = "sessions" ]; then
  if [ -f "{d4}/dev_live" ]; then echo "[alice-d412-dev] ep-d412 L4 Standard GPU"; fi
  exit 0
fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  if [ -f "{d4}/dev_live" ]; then echo "Active assignments: 1"; else echo "Active assignments: 0"; fi
  if [ -f "{d4}/l4_inelig" ]; then echo '{{"ineligibleGpus":["L4"]}}' >&2; fi
  exit 0
fi
if [ "$1" = "new" ]; then
  echo "new $*" >> "{calls4}"
  if echo "$*" | grep -q -- "--gpu L4"; then
    touch "{d4}/dev_live"
    exit 0
  fi
  c=$(cat "{r4_cnt}")
  c=$((c + 1))
  echo "$c" > "{r4_cnt}"
  if [ "$c" -eq 1 ] || [ -f "{d4}/l4_inelig" ]; then
    echo "HTTP 503 Service Unavailable" >&2
    exit 1
  fi
  echo "HTTP 412 Precondition Failed: Too many active sessions" >&2
  exit 1
fi
if [ "$1" = "ssh" ]; then
  echo "NVIDIA L4, 23034"
  exit 0
fi
if [ "$1" = "stop" ]; then
  echo "stop $*" >> "{calls4}"
  rm -f "{d4}/dev_live"
  exit 0
fi
exit 0
""",
    )
    env4 = {
        **os.environ,
        "PATH": f"{fake4}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board4),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    r4 = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        [
            "alice-d412",
            "--pools", "g4",
            "--max-min", "2",
            "--backoff-min", "0.1",
            "--backoff-max", "0.1",
            "--claim-poll-sec", "0.1",
            "--cooldown-sec", "0.2",
            "--max-412", "1",
            "--stagger-sec", "0",
            "--vram-retry-sec", "0.05",
            "--no-jitter",
            "--dev-l4",
        ],
        env4,
        timeout=20,
    )
    assert r4.returncode == 2, r4.stderr
    assert "Auto-stopped companion L4 [alice-d412-dev] (412 circuit breaker)" in r4.stderr
    assert not (d4 / "dev_live").exists()
    assert "alice-d412-dev" not in json.loads(board4.read_text(encoding="utf-8")).get("active", {})

    # Ineligible L4 skips opening companion L4 cleanly
    (d4 / "l4_inelig").write_text("1", encoding="utf-8")
    r4_cnt.write_text("-99", encoding="utf-8")
    calls4.write_text("", encoding="utf-8")
    env4_inelig = {**env4, "COLAB_BOARD_FILE": str(d4 / "board_inelig.json")}
    r4_inelig = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        [
            "alice-d412-inelig",
            "--pools", "g4",
            "--max-min", "1",
            "--max-rounds", "2",
            "--backoff-min", "0.1",
            "--backoff-max", "0.1",
            "--claim-poll-sec", "0.1",
            "--max-412", "3",
            "--stagger-sec", "0",
            "--no-jitter",
            "--dev-l4",
        ],
        env4_inelig,
        timeout=20,
    )
    assert r4_inelig.returncode == 1
    assert "L4 is ineligible on this account" in r4_inelig.stderr
    assert "--gpu L4" not in calls4.read_text(encoding="utf-8")


def test_hf_sync_uri_validation_excludes_finish_warnings_and_wake_prompt(tmp_path: Path) -> None:
    import argparse
    import colab_grab as cg  # noqa: E402

    # 1) _validate_remote_uri accepts buckets/datasets/models/gs/s3/rclone & rejects malformed hf://
    assert cs._validate_remote_uri("hf://buckets/org/bkt/runs/") == "hf://buckets/org/bkt/runs"
    assert cs._validate_remote_uri("hf://datasets/org/ds/sub") == "hf://datasets/org/ds/sub"
    assert cs._validate_remote_uri("hf://models/org/mod") == "hf://models/org/mod"
    assert cs._validate_remote_uri("r2:my-bucket/path") == "r2:my-bucket/path"
    for bad in ("hf://org/bkt", "hf://buckets/onlyorg", "hf://datasets/onlyorg", "http://bad/x", "nocolon"):
        with pytest.raises(SystemExit):
            cs._validate_remote_uri(bad)
    with pytest.raises(SystemExit):
        cs._validate_remote_uri("hf://datasets/org/ds", allow_hf_repo=False)

    # 2) hf://datasets/... watch-sync script uses `hf upload` + excludes tmp/*, *.pid, .colab_*
    assert "tmp/*" in cs.DEFAULT_WATCH_SYNC_EXCLUDES
    assert "*.pid" in cs.DEFAULT_WATCH_SYNC_EXCLUDES
    assert ".colab_*" in cs.DEFAULT_WATCH_SYNC_EXCLUDES
    hf_bin = tmp_path / "hf_repo_bin"
    hf_bin.mkdir()
    hf_log = tmp_path / "hf_upload.log"
    hf_exe = hf_bin / "hf"
    hf_exe.write_text(f'#!/usr/bin/env bash\necho "$@" >> "{hf_log}"\necho "Uploaded"\n', encoding="utf-8")
    hf_exe.chmod(0o755)
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    (out_dir / "eval.json").write_text("{}", encoding="utf-8")
    up_sh = tmp_path / "upload_once.sh"
    up_sh.write_text(
        cs._build_watch_sync_script(
            src=str(out_dir),
            dst="hf://datasets/alice/eval-ds/run1",
            every_sec=5,
            status_file=str(tmp_path / "up_last_sync.json"),
            lock_file=str(tmp_path / "up.lock"),
            once=True,
        ),
        encoding="utf-8",
    )
    up_sh.chmod(0o755)
    r_up = subprocess.run(["bash", str(up_sh)], env={**os.environ, "PATH": f"{hf_bin}:{os.environ['PATH']}"}, capture_output=True, text=True, timeout=15)
    assert r_up.returncode == 0, r_up.stderr + r_up.stdout
    logged = hf_log.read_text(encoding="utf-8")
    assert f"upload alice/eval-ds {out_dir} run1 --repo-type dataset --private" in logged
    assert "--exclude tmp/*" in logged

    # 3) `colab-sync launch` without --sync-dst prints NOTE on stderr
    fake_bin = _make_fake_colab(
        tmp_path,
        """
if [ "$1" = "ssh" ]; then
  if echo "$*" | grep -q "wc -c"; then cat | wc -c; exit 0; fi
  echo "COLAB_SYNC_STATE ALIVE 5555"
  exit 0
fi
exit 0
""",
    )
    job_sh = tmp_path / "job.sh"
    job_sh.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    r_ln = _run_py(
        SCRIPTS_DIR / "colab_sync.py",
        ["launch", "-s", "alice-sft-g4", str(job_sh), "--verify-sec", "0"],
        {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "COLAB_OWNER": "alice"},
    )
    assert r_ln.returncode == 0
    assert "launched without --sync-dst" in r_ln.stderr
    assert "watch-sync" in r_ln.stderr

    # 4) `colab-board finish` warns on err / stale / missing sync (>=120s), stays silent on fresh ok or dev phase
    b_fin = tmp_path / "fin_board.json"
    sc_fin = tmp_path / "fin_sync.json"
    env_fin = {
        **os.environ,
        "COLAB_BOARD_FILE": str(b_fin),
        "COLAB_SYNC_CACHE_FILE": str(sc_fin),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }
    _run_py(SCRIPTS_DIR / "colab_board.py", ["register", "alice-err", "--session", "alice-err-g4", "--gpu", "G4", "--vram", "97887"], env_fin)
    cb.upsert_sync_entry(
        task_id="alice-err",
        session="alice-err-g4",
        alive=True,
        sync_patch={"status": "err", "rc": 1},
        cache_path=sc_fin,
    )
    r_err = _run_py(SCRIPTS_DIR / "colab_board.py", ["finish", "alice-err", "--session", "alice-err-g4", "--grace-min", "0"], env_fin)
    assert r_err.returncode == 3
    assert "WARNING: off-machine sync for alice-err last failed" in r_err.stderr

    _run_py(SCRIPTS_DIR / "colab_board.py", ["register", "alice-ok", "--session", "alice-ok-g4", "--gpu", "G4", "--vram", "97887"], env_fin)
    cb.upsert_sync_entry(
        task_id="alice-ok",
        session="alice-ok-g4",
        alive=True,
        sync_patch={"status": "ok", "last_ok_at": time.time() - 60},
        cache_path=sc_fin,
    )
    r_ok = _run_py(SCRIPTS_DIR / "colab_board.py", ["finish", "alice-ok", "--session", "alice-ok-g4", "--grace-min", "0"], env_fin)
    assert r_ok.returncode == 3
    assert "WARNING:" not in r_ok.stderr and "no off-machine" not in r_ok.stderr

    _run_py(SCRIPTS_DIR / "colab_board.py", ["register", "alice-nosync", "--session", "alice-nosync-g4", "--gpu", "G4", "--vram", "97887"], env_fin)
    b_obj = json.loads(b_fin.read_text(encoding="utf-8"))
    b_obj["active"]["alice-nosync"]["started_at"] = time.time() - 600
    b_fin.write_text(json.dumps(b_obj), encoding="utf-8")
    r_ns = _run_py(SCRIPTS_DIR / "colab_board.py", ["finish", "alice-nosync", "--session", "alice-nosync-g4", "--grace-min", "0"], env_fin)
    assert r_ns.returncode == 3
    assert "NOTE: no off-machine HF/object-store sync recorded for alice-nosync" in r_ns.stderr

    # 5) `build_wake_prompt` explicitly enforces HF token + watch-sync setup & pre-finish flush
    ns = argparse.Namespace(wake_prompt="", wake_prompt_file="")
    prompt = cg.build_wake_prompt(
        ns, mode="GRABBED", task_id="alice-sft", sess="alice-sft-g4", gpu="G4", vram_mib=97887, workdir="/tmp"
    )
    assert "off_machine_sync:" in prompt
    assert "hf auth token" in prompt
    assert "--sync-every 15" in prompt
    assert "watch-sync" in prompt and "--once" in prompt
    assert "last_sync.json" in prompt


def _write_multi_account_fake_colab(
    tmp_path: Path,
    *,
    log_file: Path,
    main_sess_file: Path,
    b2_sess_file: Path,
    adc2_file: Path,
    extra_handler: str = "",
) -> Path:
    """Create a stateful fake `colab` CLI distinguishing main (oauth2) vs backup1 (adc) via args/env."""
    script = f"""
set -euo pipefail
LOG={shlex.quote(str(log_file))}
MAIN_SF={shlex.quote(str(main_sess_file))}
B2_SF={shlex.quote(str(b2_sess_file))}
ADC2={shlex.quote(str(adc2_file))}
AUTH_MODE=""
CFG_PATH=""
CLEAN_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --auth)
      AUTH_MODE="${{2:-}}"; shift 2 ;;
    --auth=*)
      AUTH_MODE="${{1#--auth=}}"; shift ;;
    --config)
      CFG_PATH="${{2:-}}"; shift 2 ;;
    --config=*)
      CFG_PATH="${{1#--config=}}"; shift ;;
    --logtostderr)
      shift ;;
    *)
      CLEAN_ARGS+=("$1"); shift ;;
  esac
done
ACCT="main"
if [[ "${{GOOGLE_APPLICATION_CREDENTIALS:-}}" == "$ADC2" || "$CFG_PATH" == "$B2_SF" || "$AUTH_MODE" == "adc" ]]; then
  ACCT="backup1"
fi
CMD="${{CLEAN_ARGS[0]:-}}"
printf "%s|%s|%s|%s|%s\\n" "$ACCT" "$AUTH_MODE" "$CFG_PATH" "${{GOOGLE_APPLICATION_CREDENTIALS:-}}" "${{CLEAN_ARGS[*]}}" >> "$LOG"
{extra_handler}
case "$CMD" in
  whoami)
    echo "${{ACCT}}@example.com"
    ;;
  usage)
    if [[ "$ACCT" == "main" ]]; then
      echo "Current balance: 100.00 compute units"
      echo "Usage rate: 1.50/hr"
      echo "Active assignments: 1"
    else
      echo "Current balance: 250.00 compute units"
      echo "Usage rate: 11.20/hr"
      echo "Active assignments: 1"
    fi
    ;;
  sessions)
    if [[ "$ACCT" == "main" && -f "$MAIN_SF" ]]; then
      python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); [print("[%s] %s | Hardware: %s | Shape: %s | Variant: GPU" % (k, v.get("endpoint","m-s-ep"), v.get("hardware","L4"), v.get("shape","Standard"))) for k,v in d.items()]' "$MAIN_SF"
    elif [[ "$ACCT" == "backup1" && -f "$B2_SF" ]]; then
      python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); [print("[%s] %s | Hardware: %s | Shape: %s | Variant: GPU" % (k, v.get("endpoint","m-s-ep"), v.get("hardware","A100"), v.get("shape","High-RAM"))) for k,v in d.items()]' "$B2_SF"
    fi
    ;;
  ssh|exec|stop)
    echo "OK:$ACCT:$CMD"
    ;;
esac
"""
    return _make_fake_colab(tmp_path, script)


def test_multi_account_registry_isolation_cooldowns_and_cross_account_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acct_file = tmp_path / "accounts.json"
    board_file = tmp_path / "board.json"
    main_sf = tmp_path / "main_sessions.json"
    b2_sf = tmp_path / "backup1_sessions.json"
    adc2 = tmp_path / "backup1_adc.json"
    log_file = tmp_path / "colab_calls.log"
    adc2.write_text('{"type": "authorized_user", "client_id": "x", "refresh_token": "r"}', encoding="utf-8")
    main_sf.write_text(json.dumps({"alice-a-l4": {"endpoint": "m-s-m1", "hardware": "L4", "shape": "Standard"}}), encoding="utf-8")
    b2_sf.write_text(json.dumps({"alice-sft-g4": {"endpoint": "m-s-b2", "hardware": "G4", "shape": "Standard"}}), encoding="utf-8")

    fake_bin = _write_multi_account_fake_colab(
        tmp_path,
        log_file=log_file,
        main_sess_file=main_sf,
        b2_sess_file=b2_sf,
        adc2_file=adc2,
        extra_handler='if [[ "$CMD" == "sessions" && "$ACCT" == "backup1" && "$(tr -d "[:space:]" < "$B2_SF")" == "{}" ]]; then echo "[?] m-s-b2 | Hardware: G4 | Shape: Standard | Variant: GPU"; exit 0; fi',
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_ACCOUNTS_FILE": str(acct_file),
        "COLAB_BOARD_FILE": str(board_file),
        "COLAB_OWNER": "alice",
    }
    monkeypatch.setenv("COLAB_ACCOUNTS_FILE", str(acct_file))
    monkeypatch.setenv("COLAB_BOARD_FILE", str(board_file))
    monkeypatch.setenv("PATH", env["PATH"])

    # 1) Register main (oauth2) + backup1 (adc) without prompting or modifying ~/.local/bin
    r1 = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["account", "add", "main", "--auth", "oauth2", "--sessions-file", str(main_sf), "--email", "m@ex.com", "--make-default", "--skip-verify", "--no-shim"],
        env,
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout
    r2 = _run_py(
        SCRIPTS_DIR / "colab_board.py",
        ["account", "add", "backup1", "--auth", "adc", "--adc-file", str(adc2), "--sessions-file", str(b2_sf), "--email", "b@ex.com", "--priority", "2", "--max-active", "2", "--skip-verify", "--no-shim"],
        env,
    )
    assert r2.returncode == 0, r2.stderr + r2.stdout

    # 2) List, set, test, and verify isolated lock/session/exec-spec resolution
    r_set = _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "set", "backup1", "--priority", "1", "--max-active", "3"], env)
    assert r_set.returncode == 0, r_set.stderr
    r_ls = _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "list", "--no-live"], env)
    assert r_ls.returncode == 0 and "main" in r_ls.stdout and "backup1" in r_ls.stdout and "cap=3" in r_ls.stdout
    r_test = _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "test"], env)
    assert r_test.returncode == 0, r_test.stderr + r_test.stdout
    assert "OK main " in r_test.stdout and "OK backup1 " in r_test.stdout

    assert cb.sessions_path("main") == main_sf
    assert cb.sessions_path("backup1") == b2_sf
    assert cb.resolve_session_account("alice-sft-g4") == "backup1"
    assert cb.resolve_session_account("alice-a-l4") == "main"
    _, _, pref_m = cb.lock_dir_and_prefix("main")
    _, _, pref_b = cb.lock_dir_and_prefix("backup1")
    assert pref_m == "assign.main.lock." and pref_b == "assign.backup1.lock."

    cmd_m, env_m = cb.colab_exec_spec("usage", account="main", base_env={"PATH": env["PATH"]})
    assert "--auth" in cmd_m and "oauth2" in cmd_m and "GOOGLE_APPLICATION_CREDENTIALS" not in env_m
    cmd_b, env_b = cb.colab_exec_spec("sessions", account="backup1", base_env={"PATH": env["PATH"]})
    assert "--auth" in cmd_b and "adc" in cmd_b and str(b2_sf) in cmd_b
    assert env_b.get("GOOGLE_APPLICATION_CREDENTIALS") == str(adc2)

    # 3) Per-account cooldowns stay isolated on board.json
    cb.set_cooldown(120.0, reason="412 on backup1", account="backup1")
    rem_b, rsn_b = cb.get_cooldown(account="backup1")
    rem_m, _ = cb.get_cooldown(account="main")
    assert rem_b > 100.0 and "412" in rsn_b
    assert rem_m == 0.0

    # 4) Waiter bob waits, finish on backup1 creates offer -> bob claims into backup1's isolated sessions.json
    env_bob = {**env, "COLAB_OWNER": "bob"}
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["register", "alice-sft", "--session", "alice-sft-g4", "--gpu", "G4", "--vram", "97887", "--account", "backup1"], env).returncode == 0
    # Reconciling with only main probed must NOT wipe backup1's active task
    with cb.locked_board(write=True) as st_rec:
        st_rec["active"]["alice-sft"]["updated_at"] = time.time() - 600
        dropped = cb.reconcile_live_active(st_rec, {"alice-a-l4"}, {"m-s-m1"}, time.time(), probed_accounts={"main"})
        assert "alice-sft" not in dropped
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "bob-eval", "--min-vram", "75000"], env_bob).returncode == 0
    r_fin = _run_py(SCRIPTS_DIR / "colab_board.py", ["finish", "alice-sft", "--session", "alice-sft-g4", "--allow-team"], env)
    assert r_fin.returncode == 0, r_fin.stderr + r_fin.stdout
    b2_sf.write_text(json.dumps({}), encoding="utf-8")  # simulate bob's isolated/missing local stub before claim
    r_cl = _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "bob-eval"], env_bob)
    assert r_cl.returncode == 0, r_cl.stderr + r_cl.stdout
    assert "CLAIMED bob-eval-g4 97887 G4" in r_cl.stdout
    b2_after = json.loads(b2_sf.read_text(encoding="utf-8"))
    assert "bob-eval-g4" in b2_after and b2_after["bob-eval-g4"]["endpoint"] == "m-s-b2"
    board_after = json.loads(board_file.read_text(encoding="utf-8"))
    assert board_after["active"]["bob-eval"]["account"] == "backup1"

    # 5) Remove requires --force while active task uses account, succeeds with --force
    r_rm_fail = _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "remove", "backup1"], env)
    assert r_rm_fail.returncode == 2
    r_rm_ok = _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "remove", "backup1", "--force"], env)
    assert r_rm_ok.returncode == 0


def test_colab_shim_routing_install_uninstall_and_aggregation(tmp_path: Path) -> None:
    acct_file = tmp_path / "accounts.json"
    board_file = tmp_path / "board.json"
    main_sf = tmp_path / "main_sessions.json"
    b2_sf = tmp_path / "backup1_sessions.json"
    adc2 = tmp_path / "backup1_adc.json"
    log_file = tmp_path / "shim_calls.log"
    shim_bin = tmp_path / "shim_bin"
    shim_bin.mkdir(parents=True, exist_ok=True)
    orig_colab = shim_bin / "colab"
    orig_colab.write_text("#!/usr/bin/env bash\necho ORIGINAL_COLAB\n", encoding="utf-8")
    orig_colab.chmod(0o755)

    adc2.write_text('{"type": "authorized_user"}', encoding="utf-8")
    main_sf.write_text(json.dumps({"alice-a-l4": {"endpoint": "m-s-m1", "hardware": "L4", "shape": "Standard"}}), encoding="utf-8")
    b2_sf.write_text(json.dumps({"bob-b-g4": {"endpoint": "m-s-b2", "hardware": "G4", "shape": "Standard"}}), encoding="utf-8")
    real_bin_dir = _write_multi_account_fake_colab(
        tmp_path, log_file=log_file, main_sess_file=main_sf, b2_sess_file=b2_sf, adc2_file=adc2
    )
    real_colab = real_bin_dir / "colab"

    env = {
        **os.environ,
        "PATH": f"{shim_bin}:{os.environ['PATH']}",
        "COLAB_ACCOUNTS_FILE": str(acct_file),
        "COLAB_BOARD_FILE": str(board_file),
        "COLAB_REAL_BIN": str(real_colab),
        "COLAB_OWNER": "alice",
    }
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "main", "--auth", "oauth2", "--sessions-file", str(main_sf), "--skip-verify", "--no-shim"], env).returncode == 0
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "backup1", "--auth", "adc", "--adc-file", str(adc2), "--sessions-file", str(b2_sf), "--skip-verify", "--no-shim"], env).returncode == 0
    r_inst = _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "install-shim", "--bin-dir", str(shim_bin)], env)
    assert r_inst.returncode == 0, r_inst.stderr + r_inst.stdout
    assert "colab_shim.py" in orig_colab.read_text(encoding="utf-8")

    # 1) Aggregated usage across main (100, 1.50/h, 1) + backup1 (250, 11.20/h, 1)
    ru = subprocess.run([str(orig_colab), "usage"], env=env, capture_output=True, text=True, timeout=15)
    assert ru.returncode == 0, ru.stderr + ru.stdout
    assert "350.00 compute units" in ru.stdout
    assert "12.70/hr" in ru.stdout
    assert "Total active assignments: 2/4" in ru.stdout

    # 2) Aggregated sessions lists both accounts' sessions
    rs = subprocess.run([str(orig_colab), "sessions"], env=env, capture_output=True, text=True, timeout=15)
    assert rs.returncode == 0, rs.stderr + rs.stdout
    assert "=== [account: main" in rs.stdout and "[alice-a-l4]" in rs.stdout
    assert "=== [account: backup1" in rs.stdout and "[bob-b-g4]" in rs.stdout

    # 3) Session `-s` routes ssh directly to backup1 with ADC + isolated config
    log_file.write_text("", encoding="utf-8")
    r_ssh = subprocess.run([str(orig_colab), "ssh", "-s", "bob-b-g4", "--", "echo", "hi"], env=env, capture_output=True, text=True, timeout=15)
    assert r_ssh.returncode == 0 and "OK:backup1:ssh" in r_ssh.stdout
    calls = log_file.read_text(encoding="utf-8")
    assert f"backup1|adc|{b2_sf}|{adc2}|ssh -s bob-b-g4 -- echo hi" in calls

    # 4) Explicit COLAB_ACCOUNT=main routes whoami to main; explicit --auth passes through
    r_who = subprocess.run([str(orig_colab), "whoami"], env={**env, "COLAB_ACCOUNT": "main"}, capture_output=True, text=True, timeout=15)
    assert r_who.returncode == 0 and "main@example.com" in r_who.stdout

    log_file.write_text("", encoding="utf-8")
    r_pass = subprocess.run([str(orig_colab), "--auth", "adc", "usage"], env=env, capture_output=True, text=True, timeout=15)
    assert r_pass.returncode == 0 and "250.00 compute units" in r_pass.stdout

    # 5) uninstall-shim restores original colab cleanly
    r_un = _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "uninstall-shim", "--bin-dir", str(shim_bin)], env)
    assert r_un.returncode == 0, r_un.stderr
    assert "ORIGINAL_COLAB" in orig_colab.read_text(encoding="utf-8")


def test_colab_grab_multi_account_balanced_412_failover_and_dev_l4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acct_file = tmp_path / "accounts.json"
    board_file = tmp_path / "board.json"
    main_sf = tmp_path / "main_sessions.json"
    b2_sf = tmp_path / "backup1_sessions.json"
    adc2 = tmp_path / "backup1_adc.json"
    adc2.write_text('{"type": "authorized_user"}', encoding="utf-8")
    main_sf.write_text("{}", encoding="utf-8")
    b2_sf.write_text("{}", encoding="utf-8")

    # 1) Unit test: _pick_ready_account balanced vs order
    s_main = cg._AccountState(
        name="main", max_active=2, priority=0, pool_tasks=[("g4", "G4", ["--gpu", "G4"], "G4")],
        lock_dir=tmp_path, shared_lock=False, lock_prefix="assign.main.lock.", active_cnt=1,
    )
    s_b2 = cg._AccountState(
        name="backup1", max_active=2, priority=1, pool_tasks=[("g4", "G4", ["--gpu", "G4"], "G4")],
        lock_dir=tmp_path, shared_lock=False, lock_prefix="assign.backup1.lock.", active_cnt=0,
    )
    assert cg._pick_ready_account([s_main, s_b2], "balanced").name == "backup1"
    assert cg._pick_ready_account([s_main, s_b2], "order").name == "main"

    # 2) Integration test: --account-policy order hits 412 on `main`, fails over to `backup1` immediately & opens/closes --dev-l4 on `backup1`
    log_file = tmp_path / "grab_calls.log"
    state_file = tmp_path / "grab_round.txt"
    state_file.write_text("0", encoding="utf-8")
    fake_bin = _make_fake_colab(
        tmp_path,
        f"""
set -euo pipefail
LOG={shlex.quote(str(log_file))}
STATE={shlex.quote(str(state_file))}
MAIN_SF={shlex.quote(str(main_sf))}
B2_SF={shlex.quote(str(b2_sf))}
ADC2={shlex.quote(str(adc2))}
CFG=""
GPU=""
SESS=""
CMD=""
RAW=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --auth) shift 2 ;;
    --auth=*) shift ;;
    --config) CFG="${{2:-}}"; shift 2 ;;
    --logtostderr) shift ;;
    --gpu) GPU="${{2:-}}"; shift 2 ;;
    -s|--session) SESS="${{2:-}}"; shift 2 ;;
    --high-mem) shift ;;
    *)
      if [[ -z "$CMD" ]]; then CMD="$1"; fi
      shift ;;
  esac
done
ACCT="main"
if [[ "${{GOOGLE_APPLICATION_CREDENTIALS:-}}" == "$ADC2" || "$CFG" == "$B2_SF" ]]; then
  ACCT="backup1"
fi
echo "$ACCT|$CMD|$GPU|$SESS|${{RAW[*]}}" >> "$LOG"
if [[ "$CMD" == "usage" ]]; then
  if [[ "$ACCT" == "main" ]]; then
    echo "Current balance: 100.00 compute units"
    echo "Usage rate: 2.30/hr"
    echo "Active assignments: 1"
  else
    echo "Current balance: 250.00 compute units"
    echo "Usage rate: 0.00/hr"
    if grep -q "dev-open" "$STATE" 2>/dev/null && ! grep -q "dev-stopped" "$STATE" 2>/dev/null; then
      echo "Active assignments: 1"
    else
      echo "Active assignments: 0"
    fi
  fi
  exit 0
fi
if [[ "$CMD" == "sessions" ]]; then
  exit 0
fi
if [[ "$CMD" == "new" ]]; then
  if [[ "$GPU" == "L4" ]]; then
    echo "dev-open" >> "$STATE"
    echo "[$SESS] m-s-devl4 | Hardware: L4 | Shape: Standard | Variant: GPU"
    exit 0
  fi
  if [[ "$ACCT" == "main" ]]; then
    echo "TooManyAssignmentsError: 412 quota exceeded on main" >&2
    exit 1
  fi
  cnt=$(grep -c "b2-try" "$STATE" 2>/dev/null || true)
  echo "b2-try" >> "$STATE"
  if [[ "$cnt" -eq 0 ]]; then
    echo "503 Service Unavailable" >&2
    exit 1
  fi
  echo "[$SESS] m-s-okg4 | Hardware: G4 | Shape: Standard | Variant: GPU"
  exit 0
fi
if [[ "$CMD" == "stop" && "$SESS" == *"-dev" ]]; then
  echo "dev-stopped|$ACCT" >> "$STATE"
  exit 0
fi
""",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_ACCOUNTS_FILE": str(acct_file),
        "COLAB_BOARD_FILE": str(board_file),
        "COLAB_OWNER": "alice",
        "COLAB_SKIP_VRAM_VERIFY": "1",
        "COLAB_412_COOLDOWN_SEC": "120",
    }
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "main", "--auth", "oauth2", "--sessions-file", str(main_sf), "--priority", "0", "--skip-verify", "--no-shim"], env).returncode == 0
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "backup1", "--auth", "adc", "--adc-file", str(adc2), "--sessions-file", str(b2_sf), "--priority", "1", "--skip-verify", "--no-shim"], env).returncode == 0

    r_grab = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        [
            "alice-sft",
            "--pools", "g4",
            "--account-policy", "order",
            "--backoff-min", "0.05",
            "--backoff-max", "0.05",
            "--claim-poll-sec", "0.1",
            "--vram-retry-sec", "0",
            "--stagger-sec", "0",
            "--pool-stagger-sec", "0",
            "--no-jitter",
            "--max-min", "2",
            "--dev-l4",
        ],
        env,
        timeout=25,
    )
    assert r_grab.returncode == 0, r_grab.stderr + r_grab.stdout
    assert "GRABBED alice-sft-g4" in r_grab.stdout
    calls = log_file.read_text(encoding="utf-8")
    assert "backup1|new|L4|alice-sft-dev|" in calls
    assert "dev-stopped|backup1" in state_file.read_text(encoding="utf-8")
    board_data = json.loads(board_file.read_text(encoding="utf-8"))
    assert "main" in board_data.get("account_cooldowns", {})
    assert board_data["active"]["alice-sft"]["account"] == "backup1"


def test_colab_sync_multi_account_routing_and_cross_account_sync_vm(tmp_path: Path) -> None:
    acct_file = tmp_path / "accounts.json"
    board_file = tmp_path / "board.json"
    main_sf = tmp_path / "main_sessions.json"
    b2_sf = tmp_path / "backup1_sessions.json"
    adc2 = tmp_path / "backup1_adc.json"
    log_file = tmp_path / "sync_colab.log"
    adc2.write_text('{"type": "authorized_user"}', encoding="utf-8")

    # Serve Old VM REST manifest via an ephemeral local HTTP server
    class _SrcHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/contents/content/old/runs"):
                payload = json.dumps({"type": "directory", "content": [{"name": "ckpt.pt", "path": "content/old/runs/ckpt.pt", "type": "file", "size": 12}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200)
            self.end_headers()

        def log_message(self, fmt: str, *args: object) -> None:
            return

    with socketserver.TCPServer(("127.0.0.1", 0), _SrcHandler) as srv:
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            import base64 as _b64

            hdr_b = _b64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
            exp_b = _b64.urlsafe_b64encode(json.dumps({"exp": int(time.time()) + 60}).encode()).decode().rstrip("=")
            short_jwt = f"{hdr_b}.{exp_b}.sig"
            main_sf.write_text(
                json.dumps({"alice-old-g4": {"endpoint": "m-s-old", "url": f"http://127.0.0.1:{port}", "token": short_jwt}}),
                encoding="utf-8",
            )
            b2_sf.write_text(
                json.dumps({"alice-new-g4": {"endpoint": "m-s-new", "url": "http://127.0.0.1:1", "token": "tok-new"}}),
                encoding="utf-8",
            )
            extra = """
ALL_CLEAN="${CLEAN_ARGS[*]}"
if [[ "${CLEAN_ARGS[0]:-}" == "ssh" ]]; then
  if [[ "$ALL_CLEAN" == *"df -B1"* ]]; then
    echo "/dev/vda 250000000000 50000000000 200000000000 20% /content"
    exit 0
  fi
  if [[ "$ALL_CLEAN" == *"wc -c"* ]]; then
    cat | wc -c
    exit 0
  fi
  echo "COLAB_SYNC_STATE ALIVE 7777"
  exit 0
fi
if [[ "${CLEAN_ARGS[0]:-}" == "exec" ]]; then
  echo "EXEC_OK:$ACCT"
  exit 0
fi
"""
            fake_bin = _write_multi_account_fake_colab(
                tmp_path,
                log_file=log_file,
                main_sess_file=main_sf,
                b2_sess_file=b2_sf,
                adc2_file=adc2,
                extra_handler=extra,
            )
            env = {
                **os.environ,
                "PATH": f"{fake_bin}:{os.environ['PATH']}",
                "COLAB_ACCOUNTS_FILE": str(acct_file),
                "COLAB_BOARD_FILE": str(board_file),
                "COLAB_OWNER": "alice",
            }
            assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "main", "--auth", "oauth2", "--sessions-file", str(main_sf), "--skip-verify", "--no-shim"], env).returncode == 0
            assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "backup1", "--auth", "adc", "--adc-file", str(adc2), "--sessions-file", str(b2_sf), "--skip-verify", "--no-shim"], env).returncode == 0

            # 1) `colab-sync exec` routes automatically per owning session without `--account`
            py_s = tmp_path / "echo.py"
            py_s.write_text("print('hi')\n", encoding="utf-8")
            r_e1 = _run_py(SCRIPTS_DIR / "colab_sync.py", ["exec", "-s", "alice-old-g4", "-f", str(py_s)], env)
            assert r_e1.returncode == 0 and "EXEC_OK:main" in r_e1.stdout
            r_e2 = _run_py(SCRIPTS_DIR / "colab_sync.py", ["exec", "-s", "alice-new-g4", "-f", str(py_s)], env)
            assert r_e2.returncode == 0 and "EXEC_OK:backup1" in r_e2.stdout

            # 2) Cross-account `sync-vm`: alice-old-g4 token lookup runs under main, alice-new-g4 disk probe & worker upload/launch run under backup1
            log_file.write_text("", encoding="utf-8")
            r_svm = _run_py(
                SCRIPTS_DIR / "colab_sync.py",
                ["sync-vm", "-s", "alice-new-g4", "--from", "alice-old-g4", "--src", "/content/old/runs", "--dest", "/content/new", "--verify-sec", "0"],
                env,
            )
            assert r_svm.returncode == 0, r_svm.stderr + r_svm.stdout
            assert "SYNC_VM pid=7777 state=ALIVE" in r_svm.stdout
            assert "free_disk=186.3GiB(ssh)" in r_svm.stdout
            calls = log_file.read_text(encoding="utf-8")
            assert f"main|oauth2|{main_sf}||sessions" in calls
            assert f"backup1|adc|{b2_sf}|{adc2}|ssh -s alice-new-g4" in calls
        finally:
            srv.shutdown()


def test_colab_tui_multi_account_snapshot_render_and_probe_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acct_file = tmp_path / "accounts.json"
    board_file = tmp_path / "board.json"
    main_sf = tmp_path / "main_sessions.json"
    b2_sf = tmp_path / "b2_sessions.json"
    adc2 = tmp_path / "b2_adc.json"
    log_file = tmp_path / "tui_colab.log"
    adc2.write_text('{"type": "authorized_user"}', encoding="utf-8")
    main_sf.write_text(json.dumps({"alice-a-l4": {"endpoint": "m-s-m1", "hardware": "L4", "shape": "Standard"}}), encoding="utf-8")
    b2_sf.write_text(json.dumps({"bob-b-a100": {"endpoint": "m-s-b2", "hardware": "A100", "shape": "High-RAM"}}), encoding="utf-8")

    fake_bin = _write_multi_account_fake_colab(
        tmp_path, log_file=log_file, main_sess_file=main_sf, b2_sess_file=b2_sf, adc2_file=adc2
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_ACCOUNTS_FILE": str(acct_file),
        "COLAB_BOARD_FILE": str(board_file),
        "COLAB_OWNER": "alice",
    }
    monkeypatch.setenv("PATH", env["PATH"])
    monkeypatch.setenv("COLAB_ACCOUNTS_FILE", str(acct_file))
    monkeypatch.setenv("COLAB_BOARD_FILE", str(board_file))
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "main", "--auth", "oauth2", "--sessions-file", str(main_sf), "--skip-verify", "--no-shim"], env).returncode == 0
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "b2", "--auth", "adc", "--adc-file", str(adc2), "--sessions-file", str(b2_sf), "--skip-verify", "--no-shim"], env).returncode == 0
    cb.set_cooldown(120.0, reason="412 on main", account="main")
    board_data = json.loads(board_file.read_text(encoding="utf-8"))
    board_data["active"]["alice-a"] = {
        "task": "alice-a", "owner": "alice", "session": "alice-a-l4", "endpoint": "m-s-m1",
        "account": "main", "gpu": "L4", "vram_mib": 23000, "pct": 40, "eta_min": 20, "updated_at": time.time(),
    }
    board_data["active"]["bob-b"] = {
        "task": "bob-b", "owner": "bob", "session": "bob-b-a100", "endpoint": "m-s-b2",
        "account": "b2", "gpu": "A100", "vram_mib": 81920, "pct": 70, "eta_min": 10, "updated_at": time.time(),
    }
    board_file.write_text(json.dumps(board_data), encoding="utf-8")

    # 1) fetch_snapshot aggregates across both accounts
    snap = ct.fetch_snapshot(board_file, main_sf, tmp_path / "colab.log", sync_cache_file=tmp_path / "sc.json")
    assert snap.balance == pytest.approx(350.0)
    assert snap.usage_rate == pytest.approx(12.70)
    assert snap.active_count == 2
    assert snap.total_cap == 4
    assert len(snap.accounts) == 2
    acct_map = {s.name: s.account for s in snap.sessions}
    assert acct_map == {"alice-a-l4": "main", "bob-b-a100": "b2"}

    # 2) probe_session_gpu routes SSH/exec probe via b2's credentials automatically
    log_file.write_text("", encoding="utf-8")
    ct.probe_session_gpu("bob-b-a100", probe_via="ssh")
    assert f"|adc|{b2_sf}|{adc2}|ssh -s bob-b-a100" in log_file.read_text(encoding="utf-8")

    # 3) Headless Textual TUI renders aggregated totals, per-account cooldown pills, [acct], and @acct
    async def _run_ui() -> None:
        app = ct.ColabTopApp(me_owner="alice", initial_session="alice-a-l4", initial_snapshot=snap, board_file=board_file)
        async with app.run_test(size=(136, 40)) as pilot:
            await pilot.pause(0.15)
            top_stats = app.query_one("#top-stats").render().plain
            slot_bar = app.query_one("#slot-bar").render().plain
            tel_hdr = app.query_one("#tel-header").render().plain
            tbl = app.query_one("#sessions-table")
            assert "350.00 CU" in top_stats
            assert "2/4 sessions" in slot_bar
            assert "[main:1/2 100CU 412:" in slot_bar
            assert "[b2:1/2 250CU]" in slot_bar
            assert "alice-a-l4@main" in tel_hdr
            task_cells = [str(tbl.get_row_at(i)[1]) for i in range(tbl.row_count)]
            assert any(c.startswith("[main] ") for c in task_cells)
            assert any(c.startswith("[b2] ") for c in task_cells)

    asyncio.run(_run_ui())


def test_multi_account_abbr_prefixes_cu_history_and_board_wait_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Short prefix abbreviation + collision disambiguation
    amap = cb.build_account_abbr_map(["default", "backup1", "backup2", "b2"])
    assert amap == {"default": "def", "backup1": "bak1", "backup2": "bak2", "b2": "b2"}
    assert cb.short_account_label("default,backup1", abbr_map=amap) == "def+bak1"

    cmap = cb.build_account_abbr_map(["backup1", "bakery1", "dev"])
    assert cmap["dev"] == "dev"
    assert len(set(cmap.values())) == 3
    assert cmap["backup1"] != cmap["bakery1"]

    # Tail-preserving task label compaction
    assert ct.compact_task_label("huang", "huang-kcss-baselines-r3", "s", False, "") == "kcss-baselines-r3"
    lbl_long = ct.compact_task_label("alice", "alice-very-long-experiment-r4", "s", False, "", max_len=17)
    assert lbl_long.endswith("-r4") and "…" in lbl_long and len(lbl_long) <= 17

    # 2) Multi-account CU history handles alternating colab.log, top-ups, and combined burn sparkline
    board_file = tmp_path / "board.json"
    board_file.write_text('{"version":1,"active":{},"waiters":{},"offers":{}}', encoding="utf-8")
    mixed_log = tmp_path / "mixed_colab.log"
    today_d = ct.datetime.now().strftime("%Y-%m-%d")
    mixed_log.write_text(
        f"{today_d} 09:00:00,000 - colab_cli.client - DEBUG - Response Body:\n"
        f'{{"currentBalance":1000.0,"consumptionRateHourly":12.35,"assignmentsCount":1}}\n'
        f"{today_d} 09:00:05,000 - colab_cli.client - DEBUG - Response Body:\n"
        f'{{"currentBalance":2500.0,"consumptionRateHourly":12.35,"assignmentsCount":1}}\n',
        encoding="utf-8",
    )
    # Single-account log parser rejects >50 CU alternating jumps rather than returning bogus totals
    _, log_today = ct.parse_colab_log_history(mixed_log)
    assert log_today is None

    t0 = time.time()
    bh1, td1 = ct.update_cu_history(
        board_file,
        accounts={"default": {"balance": 100.0, "usage_rate": 20.0}, "backup1": {"balance": 250.0, "usage_rate": 0.0}},
        total_rate=20.0,
        now=t0,
        colab_log=mixed_log,
        persist=True,
    )
    assert td1 == pytest.approx(0.0)
    assert bh1 == [20.0]

    bh2, td2 = ct.update_cu_history(
        board_file,
        accounts={"default": {"balance": 92.0, "usage_rate": 20.0}, "backup1": {"balance": 246.5, "usage_rate": 10.0}},
        total_rate=30.0,
        now=t0 + 25.0,
        colab_log=mixed_log,
        persist=True,
    )
    assert td2 == pytest.approx(11.5)
    assert bh2 == [20.0, 30.0]

    # Top-up on backup1 (246.5 -> 500.0) preserves prior 11.5 spend; subsequent -2.0 adds to 13.5
    _, td3 = ct.update_cu_history(
        board_file,
        accounts={"default": {"balance": 92.0, "usage_rate": 20.0}, "backup1": {"balance": 500.0, "usage_rate": 10.0}},
        total_rate=30.0,
        now=t0 + 50.0,
        colab_log=mixed_log,
        persist=True,
    )
    assert td3 == pytest.approx(11.5)
    _, td4 = ct.update_cu_history(
        board_file,
        accounts={"default": {"balance": 92.0, "usage_rate": 20.0}, "backup1": {"balance": 498.0, "usage_rate": 10.0}},
        total_rate=30.0,
        now=t0 + 75.0,
        colab_log=mixed_log,
        persist=True,
    )
    assert td4 == pytest.approx(13.5)

    # 3) Waiter account persistence (`colab_board wait --account`) + sync account persistence + prefixed TUI bars
    acct_file = tmp_path / "accounts.json"
    sf1 = tmp_path / "s1.json"
    sf2 = tmp_path / "s2.json"
    adc2 = tmp_path / "adc2.json"
    adc2.write_text('{"type":"authorized_user"}', encoding="utf-8")
    sf1.write_text("{}", encoding="utf-8")
    sf2.write_text("{}", encoding="utf-8")
    env = {
        **os.environ,
        "COLAB_ACCOUNTS_FILE": str(acct_file),
        "COLAB_BOARD_FILE": str(board_file),
        "COLAB_OWNER": "alice",
    }
    monkeypatch.setenv("COLAB_ACCOUNTS_FILE", str(acct_file))
    monkeypatch.setenv("COLAB_BOARD_FILE", str(board_file))
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "default", "--auth", "oauth2", "--sessions-file", str(sf1), "--skip-verify", "--no-shim"], env).returncode == 0
    assert _run_py(SCRIPTS_DIR / "colab_board.py", ["account", "add", "backup1", "--auth", "adc", "--adc-file", str(adc2), "--sessions-file", str(sf2), "--skip-verify", "--no-shim"], env).returncode == 0

    rw = _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "alice-grpo", "--min-vram", "38000", "--account", "default", "--note", "only A100"], env)
    assert rw.returncode == 0 and "acct=default" in rw.stdout
    rs = _run_py(SCRIPTS_DIR / "colab_board.py", ["show", "--no-live"], env)
    assert "acct=default" in rs.stdout

    sync_cache = tmp_path / "sync_status.json"
    cb.reconcile_sync_cache(
        live_sessions=[{"name": "alice-old-g4", "endpoint": "ep-old", "owner": "alice", "hardware": "G4", "account": "default", "is_unknown": False}],
        active_tasks={"alice-old": {"task": "alice-old", "session": "alice-old-g4", "endpoint": "ep-old", "owner": "alice", "account": "default", "gpu": "G4"}},
        now=t0 - 120.0,
        mark_missing=False,
        cache_path=sync_cache,
    )
    recs = cb.reconcile_sync_cache(
        live_sessions=[],
        active_tasks={},
        now=t0 - 10.0,
        mark_missing=True,
        cache_path=sync_cache,
    )
    assert recs["alice-old"]["account"] == "default"

    snap = ct.BoardSnapshot(
        fetched_at=t0,
        balance=2000.0,
        usage_rate=24.70,
        active_count=2,
        total_cap=4,
        today_spend=13.5,
        accounts={
            "default": {"name": "default", "balance": 500.0, "usage_rate": 24.70, "active_count": 1, "max_active": 2, "error": ""},
            "backup1": {"name": "backup1", "balance": 1500.0, "usage_rate": 0.0, "active_count": 1, "max_active": 2, "error": ""},
        },
        sessions=[
            ct.LiveSession(name="alice-kcss-baselines-r3-g4", endpoint="ep1", hardware="G4", shape="Standard", variant="GPU", owner="alice", est_cu_hr=11.2, account="backup1"),
            ct.LiveSession(name="alice-kcss-baselines-r4-g4", endpoint="ep2", hardware="G4", shape="Standard", variant="GPU", owner="alice", est_cu_hr=11.2, account="default"),
        ],
        active_tasks={
            "alice-kcss-baselines-r3": {"task": "alice-kcss-baselines-r3", "owner": "alice", "session": "alice-kcss-baselines-r3-g4", "endpoint": "ep1", "account": "backup1"},
            "alice-kcss-baselines-r4": {"task": "alice-kcss-baselines-r4", "owner": "alice", "session": "alice-kcss-baselines-r4-g4", "endpoint": "ep2", "account": "default"},
        },
        offers={
            "alice-warm-g4": {"offer_id": "off1", "session": "alice-warm-g4", "account": "backup1", "owner": "alice", "gpu": "G4", "vram_mib": 97887, "expires_at": t0 + 300},
        },
        waiters={
            "alice-grpo": {"task": "alice-grpo", "owner": "alice", "min_vram_mib": 38000, "priority": 0, "account": "default", "created_at": t0 - 60, "expires_at": t0 + 600},
        },
        sync_records=recs,
        sessions_ok=True,
    )

    async def _check_abbr_tui() -> None:
        app = ct.ColabTopApp(me_owner="alice", initial_session="alice-kcss-baselines-r3-g4", initial_snapshot=snap, board_file=board_file, sync_cache_file=sync_cache)
        async with app.run_test(size=(136, 40)) as pilot:
            await pilot.pause(0.15)
            top_stats = app.query_one("#top-stats").render().plain
            slot_bar = app.query_one("#slot-bar").render().plain
            handoff_txt = app.query_one("#handoff-content").render().plain
            tbl = app.query_one("#sessions-table")
            cells = [str(tbl.get_row_at(i)[1]) for i in range(tbl.row_count)]
            assert "Today ~13.5 CU" in top_stats
            assert "pool)" in top_stats
            assert "[def:1/2 500CU]" in slot_bar
            assert "[bak1:1/2 1500CU]" in slot_bar
            assert "[bak1] kcss-baselines-r3" in cells
            assert "[def] kcss-baselines-r4" in cells
            assert "[def] grpo" in cells
            assert "[bak1] alice-warm-g4" in handoff_txt
            assert "[def] alice-grpo" in handoff_txt
            assert "[RECLAIMED] [def] alice-old" in handoff_txt

    asyncio.run(_check_abbr_tui())


def test_colab_sync_inspect_probe_and_anomaly_evaluation(tmp_path):
    """Verify inspect probe script execution + data-corruption, RL collapse, and patrol_spec early-stop gates."""
    work = tmp_path / "alice-exp"
    (work / "outputs").mkdir(parents=True)
    (work / "runs").mkdir(parents=True)

    # 1. Healthy run with short multiple-choice answers ("A"/"B" must NOT trigger duplicate-collapse false positive)
    (work / "run.log").write_text(
        "\n".join(
            [
                "step=10 loss=2.40 grad_norm=1.2 reward_std=0.22 kl=0.05",
                "step=20 loss=1.95 grad_norm=0.9 reward_std=0.19 kl=0.07",
                "step=30 loss=1.60 grad_norm=0.8 reward_std=0.25 kl=0.08",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (work / "outputs" / "mc_preds.jsonl").write_text(
        "\n".join(json.dumps({"id": i, "answer": "A" if i % 2 == 0 else "B", "correct": i % 2 == 0}) for i in range(20)) + "\n",
        encoding="utf-8",
    )
    (work / "runs" / "eval_results.json").write_text(json.dumps({"eval_acc": 0.42, "eval_loss": 1.55}), encoding="utf-8")
    (work / "last_sync.json").write_text(json.dumps({"ok": True, "last_ok_epoch": time.time() - 120, "dst": "hf://buckets/u/b/exp"}), encoding="utf-8")
    (work / "patrol_spec.json").write_text(
        json.dumps(
            {
                "task_type": "rl",
                "metrics": {
                    "eval_acc": {"direction": "max", "min_step": 100, "warn_below": 0.55, "abort_below": 0.45},
                },
            }
        ),
        encoding="utf-8",
    )

    script = cs._build_inspect_probe_script(remote_dir=str(work), samples=2, tail_lines=10)
    r = subprocess.run([sys.executable, "-"], input=script, text=True, capture_output=True, check=True)
    raw = [ln.split(cs.INSPECT_JSON_MARKER, 1)[1] for ln in r.stdout.splitlines() if cs.INSPECT_JSON_MARKER in ln][-1]
    rep = json.loads(raw)
    assert rep["log"]["found"] is True
    assert rep["log"]["metrics"]["loss"]["last"] == 1.60
    assert len(rep["artifacts"]) == 2
    # Isolate host Mac free disk from synthetic VM disk health assertion
    rep["disk"] = {"total_gb": 236.0, "used_gb": 80.0, "free_gb": 156.0, "used_pct": 33.9}

    # Warmup gate active (step 30 < min_step 100): eval_acc=0.42 must stay pending, not abort
    ev_warm = cs.evaluate_inspect_report(rep)
    assert ev_warm["health"] == "ok", ev_warm
    assert any("eval_acc:step 30<100" in g for g in ev_warm["gated_pending"])

    # Past warmup (override min_step=20): eval_acc=0.42 < abort_below=0.45 -> EARLY_STOP_YIELD
    ev_futile = cs.evaluate_inspect_report(
        rep,
        spec_override={"metrics": {"eval_acc": {"min_step": 20, "abort_below": 0.45}}},
    )
    assert ev_futile["health"] == "abort"
    assert ev_futile["recommended_decision"] == "EARLY_STOP_YIELD"
    assert any(f["code"] == "spec_abort_below" for f in ev_futile["findings"])

    # 2. Silent data corruption: empty outputs + parse errors + degenerate repetition
    bad_dir = tmp_path / "alice-corrupt"
    (bad_dir / "outputs").mkdir(parents=True)
    bad_lines = ['{"id": 1, "response": ""}' for _ in range(8)]
    bad_lines += ['{"id": 2, "response": "' + ("repeat token loop " * 12) + '"}' for _ in range(6)]
    bad_lines += ["{BROKEN JSON LINE" for _ in range(6)]
    (bad_dir / "outputs" / "rollouts.jsonl").write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
    (bad_dir / "run.log").write_text(
        "\n".join(
            [
                "step=10 loss=1.5 reward_std=0.0 kl=0.2",
                "step=11 loss=1.5 reward_std=0.0 kl=0.3",
                "step=12 loss=1.5 reward_std=0.0 kl=0.4",
                "step=13 loss=1.5 reward_std=0.0 kl=0.5",
                "step=14 loss=nan reward_std=0.0 kl=6.1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    script_bad = cs._build_inspect_probe_script(remote_dir=str(bad_dir), samples=2)
    r_bad = subprocess.run([sys.executable, "-"], input=script_bad, text=True, capture_output=True, check=True)
    raw_bad = [ln.split(cs.INSPECT_JSON_MARKER, 1)[1] for ln in r_bad.stdout.splitlines() if cs.INSPECT_JSON_MARKER in ln][-1]
    ev_bad = cs.evaluate_inspect_report(json.loads(raw_bad))
    codes = {f["code"] for f in ev_bad["findings"]}
    assert ev_bad["health"] == "abort"
    assert ev_bad["recommended_decision"] == "FIX_DATA_OR_CODE"
    assert {"nonfinite_metric", "rl_zero_reward_std", "rl_kl_exploded", "high_parse_error", "empty_outputs", "degenerate_repeat"}.issubset(codes)


def test_board_progress_health_inspect_update_and_tui_render(tmp_path, monkeypatch, capsys):
    """Verify progress --health, inspect --update-board, cmd_show tags, and TUI ABORT/WARN rendering."""
    import asyncio
    import colab_tui as ct

    board_file = tmp_path / "board.json"
    monkeypatch.setenv("COLAB_BOARD_FILE", str(board_file))
    monkeypatch.setenv("COLAB_OWNER", "alice")
    monkeypatch.setattr(cb, "resolve_endpoint", lambda s, explicit="", account="": explicit or f"ep-{s}")
    monkeypatch.setattr(cb, "live_sessions_detailed", lambda account="": None)

    def _run_cb(*argv: str) -> int:
        monkeypatch.setattr(sys, "argv", ["colab-board", *argv])
        return cb.main()

    assert _run_cb("register", "alice-rl", "--session", "alice-rl-g4", "--gpu", "G4", "--vram", "97887") == 0
    assert _run_cb("progress", "alice-rl", "--pct", "35", "--eta-min", "80", "--health", "warn", "--health-note", "eval_acc lagging baseline") == 0
    out_prog = capsys.readouterr().out
    assert "HEALTH=WARN" in out_prog
    assert "eval_acc lagging baseline" in out_prog

    assert _run_cb("show") == 0
    out_show = capsys.readouterr().out
    assert "[HEALTH:WARN: eval_acc lagging baseline]" in out_show

    # Simulate `colab-sync inspect --update-board` updating active task to abort
    fake_report = {
        "utc_time": "2026-12-11T04:00:00Z",
        "now_epoch": time.time(),
        "remote_dir": "/content/alice-rl",
        "gpus": [{"name": "RTX PRO 6000", "util_pct": 85.0, "vram_used_mib": 70000.0, "vram_total_mib": 97887.0, "power_w": 240.0, "temp_c": 62.0}],
        "procs": [],
        "disk": {"free_gb": 120.0, "used_pct": 40.0},
        "sync": {"found": True, "ok": True, "rpo_min": 4.0},
        "spec": {},
        "log": {"found": True, "path": "/content/alice-rl/run.log", "size_bytes": 1024, "age_min": 0.5, "errors": {"nonfinite_lines": 1}, "metrics": {"loss": {"count": 3, "first": 2.0, "last": 1.8, "recent": [2.0, 1.9, 1.8], "has_nonfinite": True}}, "tail": []},
        "artifacts": [],
    }
    monkeypatch.setattr(cs, "_check_session_owner", lambda *a, **kw: None)
    monkeypatch.setattr(cs, "_resolve_sess_acct", lambda *a, **kw: "default")
    monkeypatch.setattr(
        cs,
        "_ssh_run_with_429_retry",
        lambda *a, **kw: subprocess.CompletedProcess(
            args=["colab", "ssh"],
            returncode=0,
            stdout=(cs.INSPECT_JSON_MARKER + json.dumps(fake_report)).encode("utf-8"),
            stderr=b"",
        ),
    )
    assert cs.main(["inspect", "-s", "alice-rl-g4", "--update-board"]) == 0
    out_ins = capsys.readouterr().out
    assert "HEALTH: ABORT" in out_ins
    assert "NaN/Inf detected" in out_ins

    st = json.loads(board_file.read_text(encoding="utf-8"))
    assert st["active"]["alice-rl"]["health"] == "abort"
    assert "NaN/Inf" in st["active"]["alice-rl"]["health_note"]

    # TUI should show ABORT & WARN badges in Sessions table and telemetry header
    now = time.time()
    snap = ct.BoardSnapshot(
        fetched_at=now,
        balance=1500.0,
        usage_rate=22.4,
        active_count=2,
        total_cap=2,
        sessions=[
            ct.LiveSession(name="alice-rl-g4", endpoint="ep-alice-rl-g4", hardware="G4", shape="Standard", variant="GPU", owner="alice", est_cu_hr=11.2),
            ct.LiveSession(name="alice-sft-g4", endpoint="ep-alice-sft-g4", hardware="G4", shape="Standard", variant="GPU", owner="alice", est_cu_hr=11.2),
        ],
        active_tasks={
            "alice-rl": {
                "task": "alice-rl", "owner": "alice", "session": "alice-rl-g4", "endpoint": "ep-alice-rl-g4",
                "health": "abort", "health_note": "NaN/Inf detected in loss", "health_at": now - 30,
            },
            "alice-sft": {
                "task": "alice-sft", "owner": "alice", "session": "alice-sft-g4", "endpoint": "ep-alice-sft-g4",
                "health": "warn", "health_note": "eval_acc lagging baseline", "health_at": now - 45,
            },
        },
        sessions_ok=True,
    )

    async def _check_health_tui() -> None:
        app = ct.ColabTopApp(me_owner="alice", initial_session="alice-rl-g4", initial_snapshot=snap, board_file=board_file)
        async with app.run_test(size=(136, 40)) as pilot:
            await pilot.pause(0.15)
            tbl = app.query_one("#sessions-table")
            states = [str(tbl.get_row_at(i)[3]) for i in range(tbl.row_count)]
            assert "ABORT" in states
            assert "WARN" in states
            hdr_txt = app.query_one("#tel-header").render().plain
            assert "HEALTH ABORT" in hdr_txt
            assert "NaN/Inf detected in loss" in hdr_txt

    asyncio.run(_check_health_tui())


def test_colab_grab_parallel_multi_account_handoff_stop_and_412_isolation(tmp_path: Path) -> None:
    """Verify default --account-policy parallel probes both accounts concurrently,
    assigns collision-free <task>-<abbr>-<pool> session names, hands off extra multi-win
    GPUs to queued waiters (or stops them if none), and isolates sibling 412 cooldowns."""
    board_file = tmp_path / "board.json"
    accts_file = tmp_path / "accounts.json"
    main_sf = tmp_path / "main_sessions.json"
    b2_sf = tmp_path / "b2_sessions.json"
    adc2 = tmp_path / "backup1_adc.json"
    adc2.write_text('{"type":"authorized_user"}', encoding="utf-8")
    main_sf.write_text("{}", encoding="utf-8")
    b2_sf.write_text("{}", encoding="utf-8")
    log_file = tmp_path / "colab_parallel.log"
    flag_412 = tmp_path / "main_412.flag"

    accts_file.write_text(
        json.dumps(
            {
                "version": 1,
                "default_account": "main",
                "accounts": {
                    "main": {"auth": "oauth2", "sessions_file": str(main_sf), "priority": 1, "max_active": 2, "enabled": True},
                    "backup1": {"auth": "adc", "adc_file": str(adc2), "sessions_file": str(b2_sf), "priority": 2, "max_active": 2, "enabled": True},
                },
            }
        ),
        encoding="utf-8",
    )

    extra_handler = f"""
if [[ "$CMD" == "new" ]]; then
  SESS=""
  for ((i=0; i<${{#CLEAN_ARGS[@]}}; i++)); do
    if [[ "${{CLEAN_ARGS[$i]}}" == "-s" ]]; then
      SESS="${{CLEAN_ARGS[$((i+1))]}}"
    fi
  done
  if [[ "$ACCT" == "main" && -f {shlex.quote(str(flag_412))} ]]; then
    echo "HTTP 412 TooManyAssignmentsError" >&2
    exit 1
  fi
  # Register stub in owning account sessions.json so resolve_endpoint / claim work cleanly
  SF="$MAIN_SF"
  if [[ "$ACCT" == "backup1" ]]; then SF="$B2_SF"; fi
  python3 - "$SF" "$SESS" "$ACCT" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text()) if p.exists() and p.read_text().strip() else {{}}
d[sys.argv[2]] = {{"endpoint": f"gpu-g4-{{sys.argv[3]}}-{{sys.argv[2]}}", "hardware": "G4", "shape": "Standard", "variant": "GPU"}}
p.write_text(json.dumps(d))
PY
  echo "Created session $SESS"
  exit 0
fi
if [[ "$CMD" == "ssh" || "$CMD" == "exec" ]]; then
  echo "NVIDIA RTX PRO 6000, 97887"
  exit 0
fi
if [[ "$CMD" == "stop" ]]; then
  SESS=""
  for ((i=0; i<${{#CLEAN_ARGS[@]}}; i++)); do
    if [[ "${{CLEAN_ARGS[$i]}}" == "-s" ]]; then
      SESS="${{CLEAN_ARGS[$((i+1))]}}"
    fi
  done
  SF="$MAIN_SF"
  if [[ "$ACCT" == "backup1" ]]; then SF="$B2_SF"; fi
  python3 - "$SF" "$SESS" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text()) if p.exists() and p.read_text().strip() else {{}}
d.pop(sys.argv[2], None)
p.write_text(json.dumps(d))
PY
  echo "Stopped $SESS"
  exit 0
fi
"""
    fake_bin = _write_multi_account_fake_colab(
        tmp_path,
        log_file=log_file,
        main_sess_file=main_sf,
        b2_sess_file=b2_sf,
        adc2_file=adc2,
        extra_handler=extra_handler,
    )
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["COLAB_BOARD_FILE"] = str(board_file)
    env["COLAB_ACCOUNTS_FILE"] = str(accts_file)
    env["COLAB_LOCK_DIR"] = str(tmp_path / "locks")
    env["COLAB_OWNER"] = "alice"
    env["COLAB_REAL_BIN"] = str(fake_bin / "colab")

    # Scenario 1: Dual-account parallel multi-win with another task queued -> keep main, hand off backup1 warm!
    r_w = subprocess.run(
        [sys.executable, str(cb.__file__), "wait", "alice-next", "--min-vram", "75000", "--ttl-min", "60"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert "WAITING alice-next" in r_w.stdout

    r_g1 = subprocess.run(
        [
            sys.executable, str(cg.__file__), "alice-exp",
            "--pools", "g4", "--prefer", "g4", "--min-vram", "75000",
            "--max-rounds", "1", "--no-jitter", "--stagger-sec", "0", "--vram-retry-sec", "0",
        ],
        env=env, capture_output=True, text=True,
    )
    assert r_g1.returncode == 0, r_g1.stderr
    assert "GRABBED alice-exp-main-g4 G4 97887" in r_g1.stdout
    assert "handed off warm to waiting task [alice-next]" in r_g1.stderr

    st1 = json.loads(board_file.read_text(encoding="utf-8"))
    assert st1["active"]["alice-exp"]["session"] == "alice-exp-main-g4"
    assert st1["active"]["alice-exp"]["account"] == "main"
    assert "alice-exp-bak1-g4" in st1["offers"]
    off1 = st1["offers"]["alice-exp-bak1-g4"]
    assert off1["target"] == "alice-next"
    assert off1["account"] == "backup1"
    assert off1["multi_win"] is True

    # Ensure backup1 extra GPU was NOT stopped and alice-next can claim it in 0s
    log1 = log_file.read_text(encoding="utf-8")
    assert "stop -s alice-exp-bak1-g4" not in log1
    r_claim = subprocess.run(
        [sys.executable, str(cb.__file__), "claim", "alice-next"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert "CLAIMED alice-exp-bak1-g4" in r_claim.stdout

    # Scenario 2: Dual-account parallel multi-win with NO eligible waiter -> stop extra immediately
    log_file.write_text("", encoding="utf-8")
    r_g2 = subprocess.run(
        [
            sys.executable, str(cg.__file__), "alice-solo",
            "--pools", "g4", "--prefer", "g4", "--min-vram", "75000",
            "--max-rounds", "1", "--no-jitter", "--stagger-sec", "0", "--vram-retry-sec", "0",
        ],
        env=env, capture_output=True, text=True,
    )
    assert r_g2.returncode == 0, r_g2.stderr
    assert "GRABBED alice-solo-main-g4 G4 97887" in r_g2.stdout
    log2 = log_file.read_text(encoding="utf-8")
    assert "backup1|adc|" in log2 and "stop -s alice-solo-bak1-g4" in log2
    st2 = json.loads(board_file.read_text(encoding="utf-8"))
    assert "alice-solo-bak1-g4" not in st2.get("offers", {})

    # Scenario 3: `main` hits HTTP 412 while `backup1` wins in the SAME parallel round -> win succeeds & only `main` cools
    flag_412.write_text("1", encoding="utf-8")
    r_g3 = subprocess.run(
        [
            sys.executable, str(cg.__file__), "alice-failover",
            "--pools", "g4", "--prefer", "g4", "--min-vram", "75000",
            "--max-rounds", "1", "--no-jitter", "--stagger-sec", "0", "--vram-retry-sec", "0",
        ],
        env=env, capture_output=True, text=True,
    )
    assert r_g3.returncode == 0, r_g3.stderr
    assert "GRABBED alice-failover-bak1-g4 G4 97887" in r_g3.stdout
    st3 = json.loads(board_file.read_text(encoding="utf-8"))
    assert st3["active"]["alice-failover"]["account"] == "backup1"
    cds = st3.get("account_cooldowns", {})
    assert "main" in cds and float(cds["main"].get("until", 0)) > time.time()
    assert "backup1" not in cds


def test_sync_freshness_rollover_inspect_writeback_and_tui_sweep(tmp_path, monkeypatch, capsys):
    """Verify endpoint rollover sync reset, monotonicity, inspect writeback, fast REST sync, and TUI all-session sweep."""
    import argparse
    import asyncio
    import colab_board as cb
    import colab_sync as cs
    import colab_tui as ct

    board_file = tmp_path / "board.json"
    sync_cache = tmp_path / "sync_status.json"
    monkeypatch.setenv("COLAB_BOARD_FILE", str(board_file))
    monkeypatch.setenv("COLAB_SYNC_CACHE_FILE", str(sync_cache))
    monkeypatch.setenv("COLAB_OWNER", "alice")

    t0 = 1_800_000_000.0
    # 1. Seed old VM with stale sync timestamp, then roll same task onto a new endpoint
    cb.upsert_sync_entry(
        session="alice-grpo-g4",
        task_id="alice-grpo",
        endpoint="ep-old",
        owner="alice",
        gpu="G4",
        account="default",
        vm_born_at=t0 - 10_000.0,
        alive=True,
        sync_patch={
            "status": "ok",
            "cycle": 9,
            "last_ok_at": t0 - 3000.0,
            "last_ok_utc": "2026-12-11T06:26:14Z",
            "dst": "hf://buckets/u/b/grpo",
            "status_path": "/content/alice-grpo/last_sync.json",
            "detail": "Uploads: 5",
        },
        cache_path=sync_cache,
        now=t0 - 3000.0,
    )
    recs = cb.reconcile_sync_cache(
        live_sessions=[
            {
                "name": "alice-grpo-a100",
                "endpoint": "ep-new",
                "owner": "alice",
                "hardware": "A100",
                "account": "default",
                "vm_born_at": t0 - 60.0,
                "is_unknown": False,
            }
        ],
        active_tasks={
            "alice-grpo": {
                "task": "alice-grpo",
                "session": "alice-grpo-a100",
                "endpoint": "ep-new",
                "owner": "alice",
                "account": "default",
                "gpu": "A100",
            }
        },
        now=t0,
        mark_missing=True,
        cache_path=sync_cache,
    )
    r_grpo = recs["alice-grpo"]
    assert r_grpo["endpoint"] == "ep-new"
    assert r_grpo["vm_born_at"] == pytest.approx(t0 - 60.0)
    assert r_grpo["sync"]["status"] == "none"
    assert r_grpo["sync"]["last_ok_at"] == 0.0
    assert r_grpo["sync"]["status_path"] == "/content/alice-grpo/last_sync.json"

    # 2. Equal-timestamp rich-field preservation & same-VM re-arm preserving last_ok_at
    recs = cb.upsert_sync_entry(
        session="alice-grpo-a100",
        task_id="alice-grpo",
        endpoint="ep-new",
        alive=True,
        sync_patch={"status": "ok", "cycle": 2, "last_ok_at": t0 - 10.0, "detail": "Uploads: 3"},
        cache_path=sync_cache,
        now=t0,
    )
    recs = cb.upsert_sync_entry(
        session="alice-grpo-a100",
        task_id="alice-grpo",
        endpoint="ep-new",
        alive=True,
        sync_patch={"status": "ok", "cycle": 0, "last_ok_at": t0 - 10.0, "detail": ""},
        cache_path=sync_cache,
        now=t0 + 1.0,
    )
    assert recs["alice-grpo"]["sync"]["cycle"] == 2
    assert recs["alice-grpo"]["sync"]["last_ok_at"] == pytest.approx(t0 - 10.0)
    assert recs["alice-grpo"]["sync"]["detail"] == "Uploads: 3"

    # 3. `colab-sync inspect` writes live last_sync.json back into sync_status.json even without --update-board
    board_file.write_text(
        json.dumps(
            {
                "version": 1,
                "active": {
                    "alice-grpo": {
                        "task": "alice-grpo",
                        "owner": "alice",
                        "session": "alice-grpo-a100",
                        "endpoint": "ep-new",
                        "account": "default",
                    }
                },
                "waiters": {},
                "offers": {},
            }
        ),
        encoding="utf-8",
    )
    fresh_epoch = t0 + 30.0
    fake_payload = {
        "gpus": [{"util_pct": 88.0, "vram_used_mib": 32000.0, "vram_total_mib": 40960.0}],
        "procs": [],
        "disk": {"total_gb": 200.0, "free_gb": 120.0, "used_pct": 40.0},
        "sync": {
            "found": True,
            "path": "/content/alice-grpo/last_sync.json",
            "ok": True,
            "rc": 0,
            "cycle": 3,
            "elapsed_sec": 4,
            "last_attempt_epoch": fresh_epoch,
            "last_attempt_utc": "2026-12-11T07:20:30Z",
            "last_ok_epoch": fresh_epoch,
            "last_ok_utc": "2026-12-11T07:20:30Z",
            "rpo_min": 0.1,
            "src": "/content/alice-grpo/outputs",
            "dst": "hf://buckets/u/b/grpo",
            "detail": "Uploads: 2",
            "every_min": 5.0,
            "final": False,
        },
        "log": {"found": False},
        "artifacts": [],
        "spec": {},
    }
    monkeypatch.setattr(cs, "_resolve_sess_acct", lambda s, account="": "default")
    monkeypatch.setattr(cs, "_check_session_owner", lambda s, **kw: s)
    monkeypatch.setattr(cb, "lookup_local_endpoint", lambda s, account="": "ep-new")
    monkeypatch.setattr(
        cs,
        "_ssh_run_with_429_retry",
        lambda *a, **kw: subprocess.CompletedProcess(
            args=["ssh"], returncode=0, stdout=f"{cs.INSPECT_JSON_MARKER}{json.dumps(fake_payload)}\n".encode(), stderr=b""
        ),
    )
    args = argparse.Namespace(
        session="alice-grpo-a100",
        account="default",
        allow_team=False,
        task="",
        remote_dir="",
        log="",
        artifact=[],
        spec="",
        local_spec=None,
        samples=2,
        tail_lines=20,
        timeout=30,
        retry_delay=0.0,
        update_board=False,
        json=True,
    )
    assert cs.cmd_inspect(args) == 0
    capsys.readouterr()
    cached_after = cb.read_sync_cache(sync_cache)
    assert cached_after["alice-grpo"]["sync"]["cycle"] == 3
    assert cached_after["alice-grpo"]["sync"]["last_ok_at"] == pytest.approx(fresh_epoch)

    # 4. Fast-path probe_session_sync_rest hits known_status_path in 1 GET; subdir fallback works even when chosen_rel exists
    sess_file = tmp_path / "sessions.json"
    sess_file.write_text(
        json.dumps({"alice-grpo-a100": {"url": "https://proxy.example", "token": "tok1"}}),
        encoding="utf-8",
    )
    calls: list[str] = []

    def fake_rest_get(url, tok, path, **kw):
        calls.append(path)
        if path == "/files/content/alice-grpo/last_sync.json":
            return 200, json.dumps({"ok": True, "cycle": 4, "last_ok_epoch": t0 + 60.0, "dst": "hf://buckets/u/b/grpo"})
        return 404, ""

    monkeypatch.setattr(ct, "_safe_rest_get", fake_rest_get)
    st_fast = ct.probe_session_sync_rest(
        "alice-grpo-a100",
        task_name="alice-grpo",
        known_status_path="/content/alice-grpo/last_sync.json",
        sessions_file=sess_file,
    )
    assert st_fast is not None and st_fast.status == "ok" and st_fast.cycle == 4
    assert len(calls) == 1

    # Subdir scan fallback when primary log is already chosen_rel
    def fake_rest_subdir(url, tok, path, **kw):
        if path == "/api/contents/content/my.log?content=0":
            return 200, json.dumps({"type": "file"})
        if path == "/api/contents/content?content=1":
            return 200, json.dumps({"content": [{"type": "directory", "name": "other_dir", "path": "content/other_dir", "last_modified": "2026-12-11T07:20:00Z"}]})
        if path == "/api/contents/content/other_dir?content=1":
            return 200, json.dumps({"content": [{"type": "file", "name": "last_sync.json", "path": "content/other_dir/last_sync.json", "last_modified": "2026-12-11T07:21:00Z"}]})
        if path == "/files/content/other_dir/last_sync.json":
            return 200, json.dumps({"ok": True, "cycle": 7, "last_ok_epoch": t0 + 90.0})
        if path == "/files/content/my.log":
            return 200, "step 1\n"
        return 404, ""

    monkeypatch.setattr(ct, "_safe_rest_get", fake_rest_subdir)
    src_l, tail_l, st_sub = ct._rest_fetch_log_and_sync(
        "https://proxy.example", "tok1", "/content/my.log", "alice-sess", "alice-task"
    )
    assert src_l == "/content/my.log"
    assert st_sub is not None and st_sub.status == "ok" and st_sub.cycle == 7

    # 5. TUI concurrent all-session sync sweep updates BOTH selected AND unselected sessions across 2 accounts
    now_live = time.time()
    snap = ct.BoardSnapshot(
        fetched_at=now_live,
        balance=2000.0,
        usage_rate=24.0,
        active_count=2,
        total_cap=4,
        accounts={
            "default": {"name": "default", "balance": 1000.0, "usage_rate": 12.0, "active_count": 1, "max_active": 2, "error": ""},
            "backup1": {"name": "backup1", "balance": 1000.0, "usage_rate": 12.0, "active_count": 1, "max_active": 2, "error": ""},
        },
        sessions=[
            ct.LiveSession(name="alice-s1-a100", endpoint="ep1", hardware="A100", shape="Standard", variant="GPU", owner="alice", est_cu_hr=12.0, account="default", vm_born_at=now_live - 300),
            ct.LiveSession(name="alice-s2-g4", endpoint="ep2", hardware="G4", shape="Standard", variant="GPU", owner="alice", est_cu_hr=12.0, account="backup1", vm_born_at=now_live - 300),
        ],
        active_tasks={
            "alice-s1": {"task": "alice-s1", "owner": "alice", "session": "alice-s1-a100", "endpoint": "ep1", "account": "default"},
            "alice-s2": {"task": "alice-s2", "owner": "alice", "session": "alice-s2-g4", "endpoint": "ep2", "account": "backup1"},
        },
    )
    swept: list[str] = []

    def mock_sync_probe(sess, tname, acct, known_path):
        swept.append(sess)
        return ct.SyncTelemetry(
            status="ok",
            cycle=5 if sess == "alice-s2-g4" else 2,
            last_ok_at=now_live - 15.0,
            last_ok_utc="2026-12-11T07:22:00Z",
            dst=f"hf://buckets/u/b/{tname}",
            status_path=f"/content/{tname}/last_sync.json",
        )

    tui_sync_cache = tmp_path / "tui_sync_status.json"

    async def _run_tui():
        app = ct.ColabTopApp(
            me_owner="alice",
            initial_snapshot=snap,
            sync_cache_file=tui_sync_cache,
            sync_interval_sec=30,
            mock_probe_fn=lambda s: ct.GpuTelemetry(session=s, status="ok", gpu_util=75.0, vram_used_mib=20000, vram_total_mib=40960),
            mock_sync_probe_fn=mock_sync_probe,
        )
        async with app.run_test(size=(136, 40)) as pilot:
            for _ in range(20):
                await pilot.pause(0.1)
                if "alice-s2" in app.snapshot.sync_records and "alice-s1" in app.snapshot.sync_records:
                    break
            await pilot.pause(0.1)
            tbl = app.query_one("#sessions-table", ct.DataTable)
            rows = [tuple(str(c) for c in tbl.get_row_at(i)) for i in range(tbl.row_count)]
            return rows, dict(app.snapshot.sync_records)

    rows, final_recs = asyncio.run(_run_tui())
    assert set(swept) == {"alice-s1-a100", "alice-s2-g4"}
    assert final_recs["alice-s1"]["sync"]["status"] == "ok"
    assert final_recs["alice-s2"]["sync"]["status"] == "ok" and final_recs["alice-s2"]["sync"]["cycle"] == 5
    # Both selected row 0 and unselected row 1 display green checkmark in Sync column (col index 6)
    assert len(rows) >= 2
    assert rows[0][6].startswith("✓ ")
    assert rows[1][6].startswith("✓ ")


def test_colab_sync_hf_auth_injection_and_token_path(tmp_path, monkeypatch, capsys):
    """Verify auth-hf stdin injection (0600, zero arg leakage), HF_TOKEN_PATH pinning, and --no-hf-auth opt-out."""
    import argparse
    import colab_sync as cs

    fake_home = tmp_path / "home"
    tok_dir = fake_home / ".cache" / "huggingface"
    tok_dir.mkdir(parents=True)
    secret_tok = "hf_test_secret_token_987654321"
    (tok_dir / "token").write_text(secret_tok + "\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("COLAB_SYNC_NO_HF_AUTH", raising=False)
    assert cs._read_local_hf_token() == secret_tok

    # 1. Execute the generated remote shell snippet inside an isolated fake remote HOME
    remote_home = tmp_path / "remote_home"
    remote_home.mkdir()
    ssh_records: list[tuple[str, bytes | None]] = []

    def fake_ssh(sess, remote_cmd, *, account="", input_bytes=None, timeout=30, retry_delay=5.0):
        assert secret_tok not in remote_cmd, "HF token must NEVER appear in remote command args!"
        ssh_records.append((remote_cmd, input_bytes))
        env = dict(os.environ, HOME=str(remote_home))
        return subprocess.run(
            ["bash", "-c", remote_cmd],
            input=input_bytes,
            capture_output=True,
            env=env,
            timeout=15,
        )

    monkeypatch.setattr(cs, "_check_session_owner", lambda s: s)
    monkeypatch.setattr(cs, "_resolve_sess_acct", lambda s, account="": "default")
    monkeypatch.setattr(cs, "_ssh_run_with_429_retry", fake_ssh)

    # First auth-hf injects token with 0600 permissions and never prints secret
    rc = cs.cmd_auth_hf(argparse.Namespace(session="alice-demo-g4", account="", force=False, retry_delay=0.0, timeout=15.0))
    assert rc == 0
    out1 = capsys.readouterr().out
    assert "status=injected" in out1 and secret_tok not in out1
    rem_tok = remote_home / ".cache" / "huggingface" / "token"
    assert rem_tok.is_file() and rem_tok.read_text(encoding="utf-8").strip() == secret_tok
    assert (rem_tok.stat().st_mode & 0o777) == 0o600

    # Second auth-hf without --force preserves existing token
    rem_tok.write_text("hf_existing_keep\n", encoding="utf-8")
    rc2 = cs.cmd_auth_hf(argparse.Namespace(session="alice-demo-g4", account="", force=False, retry_delay=0.0, timeout=15.0))
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "status=exists" in out2
    assert rem_tok.read_text(encoding="utf-8").strip() == "hf_existing_keep"

    # Third auth-hf with --force overwrites
    rc3 = cs.cmd_auth_hf(argparse.Namespace(session="alice-demo-g4", account="", force=True, retry_delay=0.0, timeout=15.0))
    assert rc3 == 0
    assert rem_tok.read_text(encoding="utf-8").strip() == secret_tok

    # 2. _hf_auth_stdin_wrap injects zero-extra-SSH prefix & respects opt-out
    rem_tok.unlink()
    wrapped, stdin_b = cs._hf_auth_stdin_wrap('env HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}" bash -c "export HF_HOME=/content/hf_cache; echo \\$HF_TOKEN_PATH"')
    assert stdin_b == (secret_tok + "\n").encode("utf-8")
    assert secret_tok not in wrapped
    r_exec = fake_ssh("alice-demo-g4", wrapped, input_bytes=stdin_b)
    assert r_exec.returncode == 0
    assert rem_tok.read_text(encoding="utf-8").strip() == secret_tok
    assert r_exec.stdout.decode().strip() == str(rem_tok)

    # Opt-out via allow_hf_auth=False and COLAB_SYNC_NO_HF_AUTH=1
    w_off, b_off = cs._hf_auth_stdin_wrap("echo ok", allow_hf_auth=False)
    assert w_off == "echo ok" and b_off is None
    monkeypatch.setenv("COLAB_SYNC_NO_HF_AUTH", "1")
    w_env, b_env = cs._hf_auth_stdin_wrap("echo ok", allow_hf_auth=True)
    assert w_env == "echo ok" and b_env is None


def test_colab_sync_audit_data_and_launch_gate(tmp_path, monkeypatch, capsys):
    """Verify 0-GPU `colab-sync audit-data` clean pass, multi-fault fail, leakage detection, and `launch --audit-file` gate."""
    import argparse
    import colab_sync as cs

    # 1. Clean train & eval splits -> PASS (rc=0) + writes data_audit.json + prints real samples
    train_clean = tmp_path / "train_clean.jsonl"
    eval_clean = tmp_path / "eval_clean.jsonl"
    train_rows = [
        {"prompt": f"Solve arithmetic problem {i}: {i} + {i}", "completion": f"The answer is {2 * i}.", "label": "even" if i % 2 == 0 else "odd"}
        for i in range(25)
    ]
    eval_rows = [
        {"prompt": f"Held-out eval problem {i}: {i} * 3", "completion": f"The answer is {3 * i}.", "label": "even" if i % 2 == 0 else "odd"}
        for i in range(10)
    ]
    train_clean.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    eval_clean.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

    audit_pass_path = tmp_path / "audit_pass.json"
    rc_ok = cs.main([
        "audit-data", str(train_clean),
        "--eval-dataset", str(eval_clean),
        "--out", str(audit_pass_path),
        "--samples", "2",
    ])
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "VERDICT: PASS" in out_ok
    assert "SAMPLE RECORDS" in out_ok
    saved_ok = json.loads(audit_pass_path.read_text(encoding="utf-8"))
    assert saved_ok["evaluation"]["verdict"] == "pass"
    assert saved_ok["report"]["eval_check"]["overlap_count"] == 0

    # 2. Corrupted dataset: bad JSON lines, empty targets, conflicting labels, single-class collapse, train/eval leakage -> FAIL (rc=2)
    train_bad = tmp_path / "train_bad.jsonl"
    eval_bad = tmp_path / "eval_bad.jsonl"
    bad_lines = [
        json.dumps({"prompt": "Same Q", "completion": "Answer A", "label": "only_class"}),
        json.dumps({"prompt": "Same Q", "completion": "Answer B", "label": "only_class"}),
        json.dumps({"prompt": "Same Q", "completion": "Answer C", "label": "only_class"}),
    ]
    for i in range(12):
        bad_lines.append(json.dumps({"prompt": f"Q{i}", "completion": "" if i < 4 else f"Ans {i}", "label": "only_class"}))
    bad_lines.append("{broken json line")
    bad_lines.append("{broken json line 2")
    train_bad.write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
    eval_bad.write_text(
        "\n".join(json.dumps({"prompt": f"Q{i}", "completion": f"Ans {i}", "label": "only_class"}) for i in range(5)) + "\n",
        encoding="utf-8",
    )

    audit_fail_path = tmp_path / "audit_fail.json"
    rc_fail = cs.main([
        "audit-data", str(train_bad),
        "--eval-dataset", str(eval_bad),
        "--out", str(audit_fail_path),
    ])
    out_fail = capsys.readouterr().out
    assert rc_fail == 2
    assert "VERDICT: FAIL" in out_fail
    saved_fail = json.loads(audit_fail_path.read_text(encoding="utf-8"))
    codes = {f["code"] for f in saved_fail["evaluation"]["findings"]}
    assert "data.parse_error" in codes
    assert "data.empty_target" in codes
    assert "data.conflicting_answers" in codes
    assert "data.label_collapse" in codes
    assert "data.train_eval_contamination" in codes

    # 3. `colab-sync launch --audit-file` blocks launch with rc=2 when audit verdict is FAIL
    dummy_sh = tmp_path / "run.sh"
    dummy_sh.write_text("#!/usr/bin/env bash\necho hi\n", encoding="utf-8")
    monkeypatch.setattr(cs, "_check_session_owner", lambda s: s)
    monkeypatch.setattr(cs, "_resolve_sess_acct", lambda s, account="": "default")
    launch_args = argparse.Namespace(
        session="alice-demo-g4",
        account="",
        script=str(dummy_sh),
        remote_dir=None,
        remote_script=None,
        log=None,
        pid_file=None,
        runner=None,
        verify_sec=0.1,
        retry_delay=0.0,
        sync_every=None,
        sync_src=None,
        sync_dst=None,
        sync_exclude=[],
        audit_file=str(audit_fail_path),
        no_hf_auth=True,
        script_args=[],
    )
    rc_blk = cs.cmd_launch(launch_args)
    err_blk = capsys.readouterr().err
    assert rc_blk == 2
    assert "data audit FAILED" in err_blk


def test_colab_sync_inspect_midrun_grpo_eval_and_data_audit_gates(tmp_path, monkeypatch, capsys):
    """Verify upgraded inspect probe: data_audit.json gate, GRPO collapse signals, eval overfitting, missing mid-run eval, paired samples & --save-report."""
    import argparse
    import colab_sync as cs

    # 1. Execute generated remote inspect script locally against a synthetic remote_dir
    rdir = tmp_path / "remote_task"
    (rdir / "outputs").mkdir(parents=True)
    (rdir / "data_audit.json").write_text(
        json.dumps({"evaluation": {"verdict": "fail", "summary": "train/eval overlap=20%", "findings": [{"severity": "fail"}]}, "report": {"rows_checked": 100}}),
        encoding="utf-8",
    )
    log_lines = []
    for st in range(1, 21):
        log_lines.append(
            f"step={st} loss={2.5 - st * 0.05:.3f} rewards/accuracy/mean=0.0 "
            f"frac_reward_zero_std=1.0 completions/clipped_ratio=0.92 entropy=0.004"
        )
        if st in (5, 10, 15, 20):
            log_lines.append(f"step={st} eval_loss={1.0 + st * 0.05:.3f}")
    (rdir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    (rdir / "outputs" / "rollouts.jsonl").write_text(
        "\n".join(
            json.dumps({"prompt": f"Solve Q{i}", "response": f"My answer {i}", "gold": str(i), "reward": 0.0})
            for i in range(15)
        ) + "\n",
        encoding="utf-8",
    )

    probe_script = cs._build_inspect_probe_script(remote_dir=str(rdir), samples=2)
    r = subprocess.run([sys.executable, "-"], input=probe_script, capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, r.stderr
    raw_line = next(ln for ln in reversed(r.stdout.splitlines()) if cs.INSPECT_JSON_MARKER in ln)
    report = json.loads(raw_line.split(cs.INSPECT_JSON_MARKER, 1)[1])

    assert report["data_audit"]["found"] is True
    assert report["data_audit"]["verdict"] == "fail"
    # Paired prompt -> response preview present
    rollout_art = next(a for a in report["artifacts"] if a["path"].endswith("rollouts.jsonl"))
    assert any("prompt=Solve Q" in s and "response=My answer" in s for s in rollout_art["samples"])

    ev = cs.evaluate_inspect_report(report)
    codes = {f["code"] for f in ev["findings"]}
    assert ev["health"] == "abort"
    assert "data_audit_failed" in codes
    assert "rl_all_zero_std" in codes
    assert "rl_truncation_saturation" in codes
    assert "rl_entropy_collapse" in codes
    assert "rl_reward_always_zero" in codes
    assert "eval_loss_rising" in codes

    # 2. require_eval_by_step warns when step passed without any eval metric
    report_no_eval = {
        "gpus": [{"util_pct": 90.0, "vram_used_mib": 70000.0, "vram_total_mib": 96000.0}],
        "disk": {"free_gb": 100.0, "used_pct": 50.0},
        "sync": {"found": True, "ok": True, "rpo_min": 5.0},
        "spec": {"require_eval_by_step": 50},
        "data_audit": {"found": True, "verdict": "pass", "rows_checked": 200, "fail_count": 0, "warn_count": 0},
        "log": {
            "found": True,
            "age_min": 1.0,
            "errors": {},
            "metrics": {
                "step": {"count": 10, "first": 10.0, "last": 80.0, "recent": [60.0, 70.0, 80.0], "has_nonfinite": False},
                "loss": {"count": 10, "first": 2.0, "last": 1.1, "recent": [1.3, 1.2, 1.1], "has_nonfinite": False},
            },
        },
        "artifacts": [],
    }
    ev2 = cs.evaluate_inspect_report(report_no_eval)
    assert any(f["code"] == "missing_midrun_eval" for f in ev2["findings"])
    fmt = cs.format_inspect_report(report_no_eval, ev2, session="alice-sft-g4")
    assert "DataAudit: PASS" in fmt

    # 3. cmd_inspect --save-report writes persisted JSON artifact
    save_p = tmp_path / "saved_patrol.json"
    monkeypatch.setattr(cs, "_check_session_owner", lambda s, **kw: s)
    monkeypatch.setattr(cs, "_resolve_sess_acct", lambda s, account="": "default")
    monkeypatch.setattr(
        cs,
        "_ssh_run_with_429_retry",
        lambda *a, **kw: subprocess.CompletedProcess(
            args=["ssh"], returncode=0, stdout=f"{cs.INSPECT_JSON_MARKER}{json.dumps(report_no_eval)}\n".encode(), stderr=b""
        ),
    )
    rc_ins = cs.cmd_inspect(argparse.Namespace(
        session="alice-sft-g4",
        account="",
        allow_team=False,
        task="",
        remote_dir="",
        log="",
        artifact=[],
        spec="",
        local_spec="",
        samples=2,
        tail_lines=20,
        timeout=20.0,
        retry_delay=0.0,
        update_board=False,
        save_report=str(save_p),
        json=False,
    ))
    capsys.readouterr()
    assert rc_ins == 0
    assert save_p.is_file()
    saved_pat = json.loads(save_p.read_text(encoding="utf-8"))
    assert saved_pat["evaluation"]["health"] == "warn"


def test_colab_sync_inspect_terse_ok_and_experiment_setup_audit(tmp_path):
    """Verify silent 1-line output on healthy runs and setup config bug detection in inspect."""
    import colab_sync as cs

    # 1. Healthy run -> default format_inspect_report is strictly 1 line (no GPU/Disk/Sync fluff); verbose=True shows full dump
    healthy_rep = {
        "remote_dir": "/content/alice-sft",
        "gpus": [{"name": "NVIDIA RTX PRO 6000", "util_pct": 94.0, "vram_used_mib": 78000.0, "vram_total_mib": 97887.0, "power_w": 280.0, "temp_c": 65.0}],
        "disk": {"free_gb": 120.0, "used_pct": 45.0},
        "sync": {"found": True, "ok": True, "rpo_min": 4.0},
        "spec": {},
        "data_audit": {"found": True, "verdict": "pass", "rows_checked": 500, "fail_count": 0, "warn_count": 0},
        "setup": {"found": True, "values": {"bf16": True, "fp16": False, "learning_rate": 2e-5, "eval_strategy": "steps"}},
        "log": {
            "found": True,
            "age_min": 0.5,
            "errors": {"oom": 0, "cuda_error": 0, "traceback": 0, "killed": 0, "nonfinite_lines": 0},
            "metrics": {
                "step": {"count": 10, "first": 10.0, "last": 120.0, "recent": [100.0, 110.0, 120.0], "has_nonfinite": False},
                "loss": {"count": 10, "first": 2.1, "last": 0.95, "recent": [1.1, 1.0, 0.95], "has_nonfinite": False},
                "eval_acc": {"count": 3, "first": 0.55, "last": 0.72, "recent": [0.55, 0.65, 0.72], "has_nonfinite": False},
            },
        },
        "artifacts": [],
    }
    ev_ok = cs.evaluate_inspect_report(healthy_rep)
    assert ev_ok["health"] == "ok" and ev_ok["recommended_decision"] == "KEEP"
    terse = cs.format_inspect_report(healthy_rep, ev_ok, session="alice-sft-g4")
    assert len(terse.splitlines()) == 1
    assert terse.startswith("OK [alice-sft-g4]") and "正常" in terse
    assert "GPU:" not in terse and "Disk:" not in terse and "Board update:" not in terse

    full = cs.format_inspect_report(healthy_rep, ev_ok, session="alice-sft-g4", verbose=True)
    assert len(full.splitlines()) >= 5
    assert "GPU:" in full and "Board update:" in full

    # 2. Remote probe discovers broken training_args.json + data_audit tok_len_p95 mismatch
    rdir = tmp_path / "bad_setup_task"
    (rdir / "runs").mkdir(parents=True)
    (rdir / "data_audit.json").write_text(
        json.dumps({
            "evaluation": {"verdict": "pass", "summary": "ok", "findings": []},
            "report": {"rows_checked": 400, "tokenizer_check": {"enabled": True, "full_tok_len": {"p95": 3072}}},
        }),
        encoding="utf-8",
    )
    (rdir / "runs" / "training_args.json").write_text(
        json.dumps({
            "fp16": True,
            "bf16": False,
            "packing": True,
            "completion_only_loss": True,
            "eval_strategy": "no",
            "learning_rate": 0.05,
            "max_grad_norm": 0.0,
            "num_train_epochs": 20,
            "max_seq_length": 1024,
        }),
        encoding="utf-8",
    )
    probe_script = cs._build_inspect_probe_script(remote_dir=str(rdir), samples=1)
    r = subprocess.run([sys.executable, "-"], input=probe_script, capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, r.stderr
    raw_line = next(ln for ln in reversed(r.stdout.splitlines()) if cs.INSPECT_JSON_MARKER in ln)
    rep_bad = json.loads(raw_line.split(cs.INSPECT_JSON_MARKER, 1)[1])
    assert rep_bad["setup"]["found"] is True

    ev_bad = cs.evaluate_inspect_report(rep_bad)
    codes = {f["code"] for f in ev_bad["findings"]}
    assert ev_bad["health"] == "abort"
    assert "setup_fp16_precision" in codes
    assert "setup_packing_completion_conflict" in codes
    assert "setup_no_midrun_eval" in codes
    assert "setup_lr_too_high" in codes
    assert "setup_grad_clip_disabled" in codes
    assert "setup_overtraining_epochs" in codes
    assert "setup_max_seq_too_short" in codes

    # Findings-first formatting on abnormal run omits GPU/Disk noise when no runtime/sync finding
    fmt_bad = cs.format_inspect_report(rep_bad, ev_bad, session="alice-sft-g4")
    fmt_lines = fmt_bad.splitlines()
    assert fmt_lines[1] == "--- FINDINGS ---"
    assert "Setup:" in fmt_bad and "Board update:" not in fmt_bad


def test_colab_sync_config_diff_pace_cliff_packet_and_stratified_audit(tmp_path, capsys):
    """Verify expected_config drift, >=3x throughput cliff, >12h/>24h stage ETA, --packet, and --group-by audit."""
    import colab_sync as cs

    # 1. Replay B8 silent config override + KK->MASBench 14x chunk cliff + 39.2h projected ETA
    rdir = tmp_path / "b8_incident"
    (rdir / "outputs").mkdir(parents=True)
    (rdir / "patrol_spec.json").write_text(
        json.dumps({
            "expected_config": {"b": 3, "s": 16, "sequential_update": False},
            "max_work_per_item": 200,
        }),
        encoding="utf-8",
    )
    (rdir / "run.log").write_text(
        "\n".join([
            'RESOLVED_CONFIG: {"B": 4, "S": 32, "sequential_update": true, "max_greedy_steps": 3}',
            "subset=KK",
            "Chunk 1/5 took 12m, 32 items, 1400 queries",
            "Chunk 2/5 took 11m, 32 items, 1380 queries",
            "subset=MASBench",
            "Chunk 1/15 took 168m, 32 items, 38266 queries",
        ]) + "\n",
        encoding="utf-8",
    )
    (rdir / "outputs" / "stage0_preview.jsonl").write_text(
        json.dumps({"prompt": "Solve multi-agent trace", "response": "step_k=3 subset_eval", "score": 0.0}) + "\n",
        encoding="utf-8",
    )

    probe_script = cs._build_inspect_probe_script(remote_dir=str(rdir), samples=2)
    r = subprocess.run([sys.executable, "-"], input=probe_script, capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, r.stderr
    raw_line = next(ln for ln in reversed(r.stdout.splitlines()) if cs.INSPECT_JSON_MARKER in ln)
    rep = json.loads(raw_line.split(cs.INSPECT_JSON_MARKER, 1)[1])
    # Simulate GPU 100% healthy telemetry — physics & config gates must STILL catch the bug
    rep["gpus"] = [{"name": "NVIDIA RTX PRO 6000", "util_pct": 100.0, "vram_used_mib": 78000.0, "vram_total_mib": 97000.0}]

    pace = rep["pace"]
    assert pace["boundaries"] == ["subset=KK", "subset=MASBench"]
    assert pace["progress"]["unit"] == "chunk" and pace["progress"]["done"] == 1 and pace["progress"]["total"] == 15
    assert pace["rate_drop_ratio"] >= 10.0
    assert pace["projected_stage_eta_h"] > 35.0
    assert pace["work_per_item"] > 1000.0

    ev = cs.evaluate_inspect_report(rep)
    codes = {f["code"] for f in ev["findings"]}
    assert ev["health"] == "abort"
    assert ev["recommended_decision"] == "FIX_DATA_OR_CODE"
    assert "config_spec_mismatch" in codes
    assert "stage_eta_exceeded" in codes
    assert "throughput_cliff" in codes
    assert "work_per_item_exceeded" in codes

    # Verify First-Unit Adversarial Audit Evidence Packet (--packet + --spec-file)
    spec_yaml = tmp_path / "exp.yaml"
    spec_yaml.write_text("base_8_static:\n  B: 3\n  S: 16\n  sequential_update: false\n", encoding="utf-8")
    pkt = cs.format_inspect_packet(
        rep,
        ev,
        session="alice-b8-g4",
        task_id="alice-b8",
        spec_file_path=str(spec_yaml),
        spec_file_excerpt=spec_yaml.read_text(encoding="utf-8"),
    )
    assert "# FIRST-UNIT AUDIT PACKET [alice-b8-g4]" in pkt
    assert "## 1. Execution Provenance" in pkt
    assert "## 2. Work-Unit, Stage Boundaries & Projected Stage ETA" in pkt
    assert "subset=KK -> subset=MASBench" in pkt
    assert "sequential_update: false" in pkt
    assert "## 5. Raw Input -> Output Samples" in pkt
    assert "## Adversarial Red-Team Audit Prompt" in pkt

    # 2. Stratified `colab-sync audit-data --group-by auto` catches 7x subset length cliff
    ds_file = tmp_path / "mixed_subsets.jsonl"
    rows = []
    for i in range(10):
        rows.append({"dataset": "kk", "prompt": "short logic " + ("x" * 80) + str(i), "completion": "ans " + str(i)})
    for i in range(10):
        rows.append({"dataset": "masbench", "prompt": "long trace " + ("y" * 700) + str(i), "completion": "ans " + str(i)})
    ds_file.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")

    out_audit = tmp_path / "mixed_audit.json"
    rc = cs.main(["audit-data", str(ds_file), "--out", str(out_audit)])
    assert rc == 0  # warn does not block unless --fail-on-warn
    audit_out = capsys.readouterr().out
    assert "GroupLen (dataset):" in audit_out
    saved = json.loads(out_audit.read_text(encoding="utf-8"))
    assert saved["report"]["group_len"]["field"] == "dataset"
    assert saved["report"]["group_len"]["max_mean_ratio"] >= 6.0
    assert any(f["code"] == "data.group_length_cliff" for f in saved["evaluation"]["findings"])

    # 3. `patrol-prompt` emits zero-checklist high-pressure direct-on-machine Owner prompt + low-VRAM & GPU-starved & slow-fallback detection
    rc_pp = cs.main(["patrol-prompt", "-s", "alice-b6-a100", "--task", "alice-b6", "--spec-file", str(spec_yaml)])
    assert rc_pp == 0
    pp_out = capsys.readouterr().out
    assert "colab-sync pull" in pp_out and "alice-b6-a100" in pp_out
    assert "绝不是看门狗" in pp_out and "有罪推定" in pp_out and "不要等用户问" in pp_out
    assert "--packet" in pp_out and "exp.yaml" in pp_out

    low_vram_rep = {
        "gpus": [{"name": "NVIDIA A100-SXM4-80GB", "util_pct": 85.0, "vram_used_mib": 12400.0, "vram_total_mib": 81920.0}],
        "disk": {"free_gb": 120.0},
        "sync": {"found": True, "ok": True, "rpo_min": 5.0},
        "log": {"found": True, "age_min": 1.0, "metrics": {"step": {"count": 11, "first": 1.0, "last": 11.0, "recent": [10.0, 11.0]}}, "errors": {}},
        "artifacts": [],
    }
    ev_lv = cs.evaluate_inspect_report(low_vram_rep)
    assert ev_lv["recommended_decision"] == "HOT_TUNE_RESUME"
    assert "VRAM only 15% used" in ev_lv["summary"] and "healthy" not in ev_lv["summary"]

    # 4. On-machine 5s GPU starvation (25% util, 6% mem_bw, 72/400W) + silent causal_conv1d slow-path fallback log
    fb_dir = tmp_path / "b6_starved"
    fb_dir.mkdir(parents=True)
    (fb_dir / "run.log").write_text(
        "WARNING: The fast path is not available because one of (causal_conv1d, fla) is None. Falling back to the naive implementation.\n"
        "step=11 loss=0.42\n",
        encoding="utf-8",
    )
    fb_probe = cs._build_inspect_probe_script(remote_dir=str(fb_dir), samples=1, gpu_samples=1)
    rfb = subprocess.run([sys.executable, "-"], input=fb_probe, capture_output=True, text=True, timeout=20)
    assert rfb.returncode == 0, rfb.stderr
    fb_line = next(ln for ln in reversed(rfb.stdout.splitlines()) if cs.INSPECT_JSON_MARKER in ln)
    fb_rep = json.loads(fb_line.split(cs.INSPECT_JSON_MARKER, 1)[1])
    assert fb_rep["log"]["errors"]["slow_fallbacks"] >= 1
    assert fb_rep["log"]["fallback_samples"]
    fb_rep["gpus"] = [{
        "name": "NVIDIA A100-SXM4-80GB",
        "samples_n": 5,
        "util_pct": 25.0,
        "util_min": 24.0,
        "util_max": 26.0,
        "mem_util_pct": 6.0,
        "vram_used_mib": 65000.0,
        "vram_total_mib": 81920.0,
        "power_w": 72.0,
        "power_limit_w": 400.0,
        "power_pct": 18.0,
        "temp_c": 41.0,
    }]
    fb_rep["provenance"]["runtime_env"] = {
        "python": "/content/venvs/hwc/bin/python",
        "installed_kernels": ["torch", "triton"],
        "missing_kernels": ["causal_conv1d", "fla"],
        "tuning_env": {"HWC_SAMPLE_MAX_TOKENS": "8192"},
        "job_pcpu": 100.0,
    }
    ev_fb = cs.evaluate_inspect_report(fb_rep)
    fb_codes = {f["code"] for f in ev_fb["findings"]}
    assert ev_fb["health"] == "warn"
    assert ev_fb["recommended_decision"] == "HOT_TUNE_RESUME"
    assert "gpu_starved_cpu_bound" in fb_codes
    assert "silent_slow_path_fallback" in fb_codes

    fb_fmt = cs.format_inspect_report(fb_rep, ev_fb, session="alice-b6-a100")
    assert "mem_bw=6.0%" in fb_fmt and "72.0/400.0W" in fb_fmt
    assert "missing=[causal_conv1d,fla]" in fb_fmt and "HWC_SAMPLE_MAX_TOKENS=8192" in fb_fmt
    fb_pkt = cs.format_inspect_packet(fb_rep, ev_fb, session="alice-b6-a100")
    assert "On-Machine GPU (5s med)" in fb_pkt and "Active Tuning Env" in fb_pkt and "causal_conv1d" in fb_pkt


def test_a100_80g_banned_g4_first_and_small_a100_40g(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify A100 80GB is banned, default probes ONLY G4 (no fallback), and A100 40G is standalone small-job only."""
    # 1. POOL_SPECS excludes a100-hm & parse_pools rejects A100 80GB aliases
    assert "a100-hm" not in cg.POOL_SPECS
    for bad in ("a100-hm", "g4,a100-hm", "a100-80g"):
        with pytest.raises(SystemExit) as exc_info:
            cg.parse_pools(bad)
        assert "banned" in str(exc_info.value).lower()

    # 2. colab_shim blocks `--high-mem` on new/run, allows ssh/exec/stop on legacy sessions
    real_colab = tmp_path / "real_colab"
    real_colab.write_text("#!/usr/bin/env bash\necho REAL_COLAB:$*\nexit 0\n", encoding="utf-8")
    real_colab.chmod(0o755)
    shim_env = {
        **os.environ,
        "COLAB_REAL_BIN": str(real_colab),
        "COLAB_ACCOUNTS_FILE": str(tmp_path / "no_accts.json"),
    }
    r_new_hm = _run_py(SCRIPTS_DIR / "colab_shim.py", ["new", "-s", "alice-x", "--gpu", "A100", "--high-mem"], shim_env)
    assert r_new_hm.returncode == 2 and "banned" in r_new_hm.stderr.lower()
    r_run_hm = _run_py(SCRIPTS_DIR / "colab_shim.py", ["run", "--gpu", "A100", "--high-mem=true", "train.py"], shim_env)
    assert r_run_hm.returncode == 2 and "banned" in r_run_hm.stderr.lower()
    r_ssh_ok = _run_py(SCRIPTS_DIR / "colab_shim.py", ["ssh", "-s", "alice-old-a100", "--", "echo", "--high-mem"], shim_env)
    assert r_ssh_ok.returncode == 0 and "REAL_COLAB:ssh" in r_ssh_ok.stdout

    # 3. Default `colab-grab` probes ONLY G4 (no a100 fallback); mixing `g4,a100` is rejected; `--pools a100` works standalone for small jobs
    board = tmp_path / "board_gpu_policy.json"
    g_calls = tmp_path / "grab_calls.log"
    sf = tmp_path / "sessions.json"
    sf.write_text("{}", encoding="utf-8")
    fake_bin = _make_fake_colab(
        tmp_path,
        f"""
echo "$*" >> "{g_calls}"
if [ "$1" = "sessions" ]; then exit 0; fi
if [ "$1" = "--logtostderr" ] && [ "$2" = "usage" ]; then
  echo "Active assignments: 0"
  exit 0
fi
if [ "$1" = "new" ]; then
  if echo "$*" | grep -q -- "--gpu G4"; then
    if [ -f "{tmp_path / 'fail_g4.flag'}" ]; then
      echo "503 G4 full" >&2
      exit 1
    fi
    exit 0
  fi
  if echo "$*" | grep -q -- "--gpu A100" && ! echo "$*" | grep -q -- "--high-mem"; then
    exit 0
  fi
  exit 1
fi
if [ "$1" = "ssh" ]; then
  if echo "$*" | grep -q -- "-g4"; then
    echo "NVIDIA RTX PRO 6000, 97887"
  else
    echo "NVIDIA A100-SXM4-40GB, 40960"
  fi
  exit 0
fi
exit 0
""",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "COLAB_BOARD_FILE": str(board),
        "COLAB_SESSIONS_FILE": str(sf),
        "COLAB_BOARD_SKIP_LIVE_CHECK": "1",
        "COLAB_OWNER": "alice",
    }

    # 3a) Default (heavy/normal) -> strictly probes G4 only (no fallback to A100 40G even when G4 fails)
    r_def = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        ["alice-heavy", "--max-rounds", "1", "--stagger-sec", "0", "--pool-stagger-sec", "0", "--vram-retry-sec", "0", "--no-jitter"],
        env,
    )
    assert r_def.returncode == 0, r_def.stderr
    assert "GRABBED alice-heavy-g4 G4 97887" in r_def.stdout
    def_new_lines = [ln for ln in g_calls.read_text(encoding="utf-8").splitlines() if ln.startswith("new ")]
    assert len(def_new_lines) == 1 and "--gpu G4" in def_new_lines[0]

    (tmp_path / "fail_g4.flag").write_text("1", encoding="utf-8")
    g_calls.write_text("", encoding="utf-8")
    r_no_fb = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        ["alice-heavy2", "--max-rounds", "1", "--stagger-sec", "0", "--pool-stagger-sec", "0", "--vram-retry-sec", "0", "--no-jitter"],
        env,
    )
    assert r_no_fb.returncode == 1
    no_fb_new = [ln for ln in g_calls.read_text(encoding="utf-8").splitlines() if ln.startswith("new ")]
    assert len(no_fb_new) == 1 and "--gpu G4" in no_fb_new[0]

    # 3b) Mixing `g4,a100` fallback is explicitly rejected
    r_mix = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        ["alice-mix", "--pools", "g4,a100", "--max-rounds", "1"],
        env,
    )
    assert r_mix.returncode != 0 and "fallback is disabled" in r_mix.stderr.lower()

    # 3c) Explicit `--pools a100` works standalone for small experiments (auto min_vram=38000, no --high-mem)
    g_calls.write_text("", encoding="utf-8")
    r_small = _run_py(
        SCRIPTS_DIR / "colab_grab.py",
        ["alice-small", "--pools", "a100", "--max-rounds", "1", "--stagger-sec", "0", "--pool-stagger-sec", "0", "--vram-retry-sec", "0", "--no-jitter"],
        env,
    )
    assert r_small.returncode == 0, r_small.stderr + r_small.stdout
    assert "GRABBED alice-small-a100-40g A100 40960" in r_small.stdout
    small_new = [ln for ln in g_calls.read_text(encoding="utf-8").splitlines() if ln.startswith("new ")]
    assert len(small_new) == 1 and "--gpu A100" in small_new[0] and "--high-mem" not in small_new[0]

    # 4. verify_vram_safe rejects banned A100 80GB even if min_vram=38000
    stop_calls: list[list[str]] = []

    def _fake_vram_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "ssh" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "NVIDIA A100-SXM4-80GB, 81920\n", "")
        stop_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with monkeypatch.context() as mp:
        mp.setattr(cg, "_probe_vram_via_rest", lambda *a, **k: ("", 0))
        mp.setattr(cg.subprocess, "run", _fake_vram_run)
        ok80, v80 = cg.verify_vram_safe("alice-bad-a100", min_vram=38000, retry_delay=0.0)
    assert ok80 is False and v80 == 81920 and any("stop" in c for c in stop_calls)

    # 5. colab-board bans A100 80G offers/finishes/reserves while allowing A100 40G
    assert cb.is_banned_a100_80g("A100", 81920) is True
    assert cb.is_banned_a100_80g("A100", 40960) is False
    assert cb.is_banned_a100_80g("G4", 97887) is False

    env_b5 = {**env, "COLAB_BOARD_FILE": str(tmp_path / "board_ban_only.json")}
    _run_py(SCRIPTS_DIR / "colab_board.py", ["wait", "alice-low", "--min-vram", "38000"], env_b5)
    _run_py(SCRIPTS_DIR / "colab_board.py", ["register", "alice-legacy", "--session", "alice-legacy-a100", "--endpoint", "gpu-a100-hm-1", "--gpu", "A100", "--vram", "81920"], env_b5)
    r_res_ban = _run_py(SCRIPTS_DIR / "colab_board.py", ["reserve", "alice-low", "--min-vram", "38000"], env_b5)
    assert r_res_ban.returncode == 1 and "NO_TARGET" in r_res_ban.stderr
    r_fin_ban = _run_py(SCRIPTS_DIR / "colab_board.py", ["finish", "alice-legacy", "--session", "alice-legacy-a100"], env_b5)
    assert r_fin_ban.returncode == 3 and "SAFE_TO_STOP" in r_fin_ban.stdout

    # Inject a banned A100 80G offer vs A100 40G offer -> claim picks 40G and skips 80G
    old_board = os.environ.get("COLAB_BOARD_FILE")
    monkeypatch.setenv("COLAB_BOARD_FILE", str(tmp_path / "board_ban_only.json"))
    with cb.locked_board(write=True) as st_b:
        st_b["offers"]["alice-ban-80"] = {
            "offer_id": "ban80", "session": "alice-ban-80", "endpoint": "gpu-a100-hm-x",
            "owner": "alice", "gpu": "A100", "vram_mib": 81920, "offered_at": time.time(), "expires_at": time.time() + 600,
        }
        st_b["offers"]["alice-ok-40"] = {
            "offer_id": "ok40", "session": "alice-ok-40", "endpoint": "gpu-a100-s-y",
            "owner": "alice", "gpu": "A100", "vram_mib": 40960, "offered_at": time.time(), "expires_at": time.time() + 600,
        }
    r_clm = _run_py(SCRIPTS_DIR / "colab_board.py", ["claim", "alice-low"], env_b5)
    assert r_clm.returncode == 0, r_clm.stderr
    assert "CLAIMED alice-ok-40 40960 A100" in r_clm.stdout


def test_colab_sync_pull_incremental_delta_anomaly_and_vm_fallback(tmp_path: Path, monkeypatch, capsys) -> None:
    """30m incremental pull: HF pull + line-watermark delta anomaly detection + analyzer hook + VM REST fallback."""
    import colab_sync as cs
    import urllib.parse
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    # 1. Regression guard: _check_session_owner accepts allow_team & account without TypeError
    assert cs._check_session_owner("alice-eval-g4", allow_team=True, account="main") == "alice-eval-g4"

    # 2. Cloud HF Bucket incremental pull with weights excluded by default + 3-cycle delta state
    dest_dir = tmp_path / "local_results" / "alice-rl"
    board_path = tmp_path / "board.json"
    sync_cache_path = tmp_path / "sync_status.json"
    board_path.write_text(
        json.dumps(
            {
                "version": 1,
                "active": {
                    "alice-rl": {
                        "task_id": "alice-rl",
                        "session": "alice-rl-g4",
                        "owner": "alice",
                        "status": "running",
                    }
                },
                "waiters": [],
                "offers": {},
            }
        ),
        encoding="utf-8",
    )
    sync_cache_path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    "alice-rl": {
                        "key": "alice-rl",
                        "task": "alice-rl",
                        "session": "alice-rl-g4",
                        "alive": True,
                        "account": "main",
                        "sync": {
                            "status": "ok",
                            "src": "/content/alice-rl/runs",
                            "dst": "hf://buckets/alice/bkt/alice-rl/runs",
                            "last_ok_at": time.time() - 300.0,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("COLAB_BOARD_FILE", str(board_path))
    monkeypatch.setenv("COLAB_OWNER", "alice")
    monkeypatch.setattr(cs.shutil, "which", lambda name: "/usr/local/bin/hf" if name == "hf" else None)

    recorded_cmds: list[list[str]] = []
    cycle = {"n": 0}

    def _fake_hf_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        out_dir = Path(cmd[4])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = out_dir / "eval_step.jsonl"
        if cycle["n"] == 1:
            out_jsonl.write_text(
                "\n".join(
                    json.dumps({"prompt": f"q{i}", "response": f"good answer {i}", "reward": 0.8}) for i in range(3)
                )
                + "\n",
                encoding="utf-8",
            )
            os.utime(out_jsonl, (1000.0, 1000.0))
        elif cycle["n"] == 2:
            rows = [json.dumps({"prompt": f"q{i}", "response": f"good answer {i}", "reward": 0.8}) for i in range(3)]
            rows.extend(
                json.dumps({"prompt": f"bad{j}", "response": "repeat " * 30, "reward": 0.0}) for j in range(10)
            )
            out_jsonl.write_text("\n".join(rows) + "\n", encoding="utf-8")
            os.utime(out_jsonl, (2000.0, 2000.0))
        return subprocess.CompletedProcess(cmd, 0, "Synced files", "")

    # Cycle 1: initial healthy 3 rows; default excludes weight blobs
    cycle["n"] = 1
    with monkeypatch.context() as mp:
        mp.setattr(cs.subprocess, "run", _fake_hf_run)
        rc1 = cs.main(["pull", "-s", "alice-rl-g4", "--dest", str(dest_dir), "--update-board", "--json"])
    assert rc1 == 0
    assert "--exclude" in recorded_cmds[0] and "*.safetensors" in recorded_cmds[0] and "*.pt" in recorded_cmds[0]
    p1 = json.loads(capsys.readouterr().out)
    assert p1["evaluation"]["health"] == "ok"
    assert len(p1["report"]["delta"]["new_files"]) == 1
    assert p1["report"]["delta"]["delta_rows"] == 3
    assert p1["report"]["delta"]["metric_summary"]["reward"]["mean"] == pytest.approx(0.8, abs=1e-3)
    assert (dest_dir / ".pull_state.json").is_file()

    # Cycle 2: 10 bad appended rows -> analyzes ONLY the 10 incremental rows (not the earlier 3) & aborts!
    cycle["n"] = 2
    with monkeypatch.context() as mp:
        mp.setattr(cs.subprocess, "run", _fake_hf_run)
        rc2 = cs.main(["pull", "-s", "alice-rl-g4", "--dest", str(dest_dir), "--json"])
    assert rc2 == 1
    p2 = json.loads(capsys.readouterr().out)
    assert p2["evaluation"]["health"] == "abort"
    assert p2["report"]["delta"]["delta_rows"] == 10
    assert p2["report"]["delta"]["metric_summary"]["reward"]["mean"] == pytest.approx(0.0, abs=1e-6)
    codes2 = {f["code"] for f in p2["evaluation"]["findings"]}
    assert {"delta_zero_reward", "delta_degenerate_repeat"} <= codes2

    # Cycle 3: unchanged -> warns no_new_incremental_data
    cycle["n"] = 3
    with monkeypatch.context() as mp:
        mp.setattr(cs.subprocess, "run", _fake_hf_run)
        rc3 = cs.main(["pull", "-s", "alice-rl-g4", "--dest", str(dest_dir), "--json"])
    assert rc3 == 0
    p3 = json.loads(capsys.readouterr().out)
    assert p3["evaluation"]["health"] == "warn"
    assert any(f["code"] == "no_new_incremental_data" for f in p3["evaluation"]["findings"])

    # 3. `--analyze-cmd` hook runs locally inside --dest and aborts when script exits non-zero
    checker = tmp_path / "check_local.py"
    checker.write_text(
        "import os, sys; assert os.environ['COLAB_PULL_DELTA_JSON'].endswith('.pull_delta.json'); print('FAIL_METRIC'); sys.exit(2)\n",
        encoding="utf-8",
    )
    cycle["n"] = 3
    orig_run = subprocess.run
    with monkeypatch.context() as mp:
        mp.setattr(cs.subprocess, "run", lambda cmd, **kw: _fake_hf_run(cmd, **kw) if isinstance(cmd, list) and "buckets" in cmd else orig_run(cmd, **kw))
        rc_an = cs.main(["pull", "-s", "alice-rl-g4", "--dest", str(dest_dir), "--analyze-cmd", f"{sys.executable} {checker}", "--json"])
    assert rc_an == 1
    pan = json.loads(capsys.readouterr().out)
    assert pan["report"]["analyze"]["ran"] is True and pan["report"]["analyze"]["returncode"] == 2
    assert any(f["code"] == "analyze_cmd_failed" for f in pan["evaluation"]["findings"])

    # 4. Direct VM proxy fallback (--from-vm) excludes *.safetensors, downloads JSONL, skips unchanged on re-run
    remote_root = tmp_path / "vm_fs" / "content" / "alice-vm" / "runs"
    remote_root.mkdir(parents=True)
    (remote_root / "pred.jsonl").write_text(json.dumps({"prompt": "hi", "response": "ok", "score": 0.9}) + "\n", encoding="utf-8")
    (remote_root / "model.safetensors").write_bytes(b"BIGWEIGHTS")

    class _MockProxy(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/api/contents/"):
                rel = urllib.parse.unquote(parsed.path[len("/api/contents/"):]).strip("/")
                fp = tmp_path / "vm_fs" / rel
                if not fp.exists():
                    self.send_response(404)
                    self.end_headers()
                    return
                if fp.is_dir():
                    items = []
                    for ch in sorted(fp.iterdir()):
                        st = ch.stat()
                        items.append(
                            {
                                "name": ch.name,
                                "path": f"{rel}/{ch.name}",
                                "type": "directory" if ch.is_dir() else "file",
                                "size": None if ch.is_dir() else st.st_size,
                                "last_modified": "2026-12-13T10:00:00Z",
                            }
                        )
                    body = json.dumps({"type": "directory", "name": fp.name, "content": items}).encode("utf-8")
                else:
                    body = json.dumps({"type": "file", "name": fp.name, "size": fp.stat().st_size}).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path.startswith("/files/"):
                rel = urllib.parse.unquote(parsed.path[len("/files/"):]).strip("/")
                fp = tmp_path / "vm_fs" / rel
                if not fp.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                data = fp.read_bytes()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockProxy)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        proxy_url = f"http://127.0.0.1:{srv.server_port}"
        vm_dest = tmp_path / "vm_pull_local"
        with monkeypatch.context() as mp:
            mp.setattr(cs, "_load_fresh_proxy_meta", lambda *a, **k: (proxy_url, "tok123", time.time() + 3600))
            rc_v1 = cs.main(["pull", "-s", "alice-vm-g4", "--from-vm", "--src", "/content/alice-vm/runs", "--dest", str(vm_dest), "--json"])
            pv1 = json.loads(capsys.readouterr().out)
            rc_v2 = cs.main(["pull", "-s", "alice-vm-g4", "--from-vm", "--src", "/content/alice-vm/runs", "--dest", str(vm_dest), "--json"])
            pv2 = json.loads(capsys.readouterr().out)
        assert rc_v1 == 0 and rc_v2 == 0
        assert (vm_dest / "pred.jsonl").is_file() and not (vm_dest / "model.safetensors").exists()
        assert pv1["report"]["transfer"]["downloaded"] == 1 and pv1["report"]["transfer"]["excluded"] >= 1
        assert pv2["report"]["transfer"]["downloaded"] == 0 and pv2["report"]["transfer"]["skipped"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_gcp_opt_in_compatibility_layer(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify opt-in-only GCP compatibility layer across board, grab, sync (exec/pull), and TUI."""
    import base64
    import io
    import tarfile

    import colab_board as cb
    import colab_grab as cg
    import colab_sync as cs
    import colab_tui as ct

    board_path = tmp_path / "board.json"
    gcp_file = tmp_path / "gcp.json"
    sessions_file = tmp_path / "sessions.json"
    accounts_file = tmp_path / "accounts.json"
    monkeypatch.setenv("COLAB_BOARD_FILE", str(board_path))
    monkeypatch.setenv("COLAB_GCP_FILE", str(gcp_file))
    monkeypatch.setenv("COLAB_SESSIONS_FILE", str(sessions_file))
    monkeypatch.setenv("COLAB_ACCOUNTS_FILE", str(accounts_file))
    monkeypatch.setenv("COLAB_OWNER", "alice")
    monkeypatch.delenv("COLAB_TEAM_ALLOW_GCP", raising=False)

    # 1. Board GCP bind/status/list + A100 80G ban + parse_gce_uri
    assert cb.parse_gce_uri("gce://my-proj/us-central1-b/alice@my-vm")["endpoint"] == "gce://my-proj/us-central1-b/my-vm"
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", ["colab-board", "gcp", "bind", "bad-80g", "--zone", "us-central1-b", "--machine-type", "a2-ultragpu-1g"])
        cb.main()

    monkeypatch.setattr(
        sys, "argv",
        ["colab-board", "gcp", "bind", "alice-exp-gce", "--instance", "gce-g4-1", "--zone", "us-central1-b", "--project", "p1", "--gpu", "G4"],
    )
    assert cb.main() == 0
    assert "GCP_BOUND alice-exp-gce -> gce://p1/us-central1-b/gce-g4-1" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["colab-board", "gcp", "status"])
    assert cb.main() == 0
    assert "auto_overflow=disabled" in capsys.readouterr().out

    # Register active GCP task: no 12h roll cliff, not pruned by Colab-only sync, SAFE_TO_STOP_GCP on finish
    monkeypatch.setattr(
        sys, "argv",
        ["colab-board", "register", "alice-exp", "--session", "alice-exp-gce", "--gpu", "G4", "--vram", "96000"],
    )
    assert cb.main() == 0
    capsys.readouterr()

    assert cb.assess_vm_rotation(25.0, endpoint="gce://p1/us-central1-b/gce-g4-1")["state"] == "gcp_no_cliff"
    monkeypatch.setattr(sys, "argv", ["colab-board", "show", "--no-live"])
    assert cb.main() == 0
    show_out = capsys.readouterr().out
    assert "GCP COMPAT (OPT-IN ONLY; LAST RESORT)" in show_out and "no-12h" in show_out

    with cb.locked_board(write=True) as st:
        st["active"]["alice-exp"]["updated_at"] = time.time() - 600.0
        removed = cb.reconcile_live_active(st, set(), set(), time.time(), current_owner="alice")
        assert removed == [] and "alice-exp" in st["active"]

    monkeypatch.setattr(sys, "argv", ["colab-board", "finish", "alice-exp", "--grace-min", "0"])
    rc_fin = cb.main()
    fin_out = capsys.readouterr().out
    assert rc_fin == 3 and "SAFE_TO_STOP_GCP alice-exp-gce" in fin_out

    # 2. Grabber requires explicit --confirm-gcp (never spends GCP dollars accidentally)
    monkeypatch.setattr(sys, "argv", ["colab-grab", "alice-exp", "--provider", "gcp"])
    with pytest.raises(SystemExit):
        cg.main()

    created_cmds: list[list[str]] = []

    def _fake_gcp_subproc(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        created_cmds.append(list(cmd))
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            return subprocess.CompletedProcess(cmd, 0, "Created", "")
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            return subprocess.CompletedProcess(cmd, 0, "NVIDIA RTX PRO 6000, 97887\n", "")
        if cmd[:2] == [sys.executable, str(cb.__file__)] or "colab_board.py" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, "REGISTERED", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(cg.shutil, "which", lambda name: "/opt/homebrew/bin/gcloud" if name == "gcloud" else None)
    monkeypatch.setattr(
        sys, "argv",
        ["colab-grab", "alice-exp", "--provider", "gcp", "--confirm-gcp", "--gcp-project", "p1", "--gcp-zone", "us-central1-b"],
    )
    with monkeypatch.context() as mp:
        mp.setattr(cg.subprocess, "run", _fake_gcp_subproc)
        rc_grab = cg.main()
    assert rc_grab == 0
    assert "GRABBED_GCP alice-exp-g4 endpoint=gce://p1/us-central1-b/alice-exp-g4" in capsys.readouterr().out
    assert any("--provisioning-model=SPOT" in c for c in created_cmds)

    # 3. colab-sync incremental pull over gcloud compute ssh
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        payload = (json.dumps({"prompt": "hi", "response": "ok", "reward": 0.7}) + "\n").encode("utf-8")
        ti = tarfile.TarInfo("metrics.jsonl")
        ti.size = len(payload)
        ti.mtime = 1700000000
        tf.addfile(ti, io.BytesIO(payload))
    fake_pull_stdout = (
        "COLAB_GCE_PULL_JSON:" + json.dumps({"planned": ["metrics.jsonl"], "skipped": 0, "excluded": 1}) + "\n"
        "COLAB_GCE_TAR_BASE64:" + base64.b64encode(tar_buf.getvalue()).decode("ascii") + "\n"
    ).encode("utf-8")

    pull_cmds: list[list[str]] = []

    def _fake_cs_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        pull_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, fake_pull_stdout, b"")

    gce_dest = tmp_path / "gce_pull_local"
    with monkeypatch.context() as mp:
        mp.setattr(cs.subprocess, "run", _fake_cs_run)
        rc_gp = cs.main(["pull", "-s", "alice-exp-gce", "--from-vm", "--src", "/content/alice-exp/runs", "--dest", str(gce_dest), "--json"])
    assert rc_gp == 0
    assert pull_cmds[0][:5] == ["gcloud", "compute", "ssh", "gce-g4-1", "--zone"]
    pg = json.loads(capsys.readouterr().out)
    assert pg["report"]["transfer"]["backend"] == "gce_ssh"
    assert pg["report"]["delta"]["metric_summary"]["reward"]["mean"] == pytest.approx(0.7, abs=1e-3)

    # 4. colab-tui lists enabled GCP targets and routes probe via gcp-ssh cleanly
    with monkeypatch.context() as mp:
        mp.setattr(
            ct.subprocess,
            "run",
            lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
        )
        snap = ct.fetch_snapshot(board_path, sessions_file, tmp_path / "colab.log", skip_live_cli=False)
    assert any(s.endpoint.startswith("gce://p1/us-central1-b/") for s in snap.sessions)
    probe_cmds: list[list[str]] = []

    def _fake_probe_pg(cmd: list[str], **kwargs: object) -> tuple[int, str, str, bool]:
        probe_cmds.append(list(cmd))
        out = (
            "===GPU===\nNVIDIA RTX PRO 6000, 92, 42000, 97887, 61, 280, 400\n"
            "===PROCS===\n123, python3, 41000\n"
            "===DISK===\n/dev/root 200000000000 50000000000 150000000000 25% /\n"
        )
        return 0, out, "", False

    with monkeypatch.context() as mp:
        mp.setattr(ct, "_run_cmd_pg", _fake_probe_pg)
        tel = ct.probe_session_gpu("alice-exp-gce", probe_via="rest")
    assert tel.status == "ok" and tel.via == "gcp-ssh" and tel.gpu_util == 92.0
    assert probe_cmds[0][:4] == ["gcloud", "compute", "ssh", "gce-g4-1"]


def test_colab_sync_keepalive_lifecycle_and_autostop(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify official TFE /keep-alive/ headers, timeout/401/403/404 handling, status/stop, and board auto-stop."""
    import colab_board as cb
    import colab_sync as cs

    board_path = tmp_path / "board.json"
    ka_dir = tmp_path / "keepalive"
    sessions_file = tmp_path / "sessions.json"
    sync_cache = tmp_path / "sync_status.json"
    gcp_file = tmp_path / "gcp.json"
    monkeypatch.setenv("COLAB_BOARD_FILE", str(board_path))
    monkeypatch.setenv("COLAB_KEEPALIVE_DIR", str(ka_dir))
    monkeypatch.setenv("COLAB_SESSIONS_FILE", str(sessions_file))
    monkeypatch.setenv("COLAB_SYNC_CACHE_FILE", str(sync_cache))
    monkeypatch.setenv("COLAB_GCP_FILE", str(gcp_file))
    monkeypatch.setenv("COLAB_OWNER", "alice")
    sessions_file.write_text(
        json.dumps({"alice-web-g4": {"name": "alice-web-g4", "endpoint": "gpu-g4-s-test-ep1"}}),
        encoding="utf-8",
    )

    seen_reqs: list[tuple[str, dict[str, str]]] = []
    mode = {"seq": ["ok"]}

    class _FakeResp:
        def __init__(self, status: int = 200, body: bytes = b"") -> None:
            self.status = status
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _fake_urlopen(req, timeout=10.0):
        import urllib.error as _ue
        hdrs = {k.lower(): v for k, v in req.header_items()}
        seen_reqs.append((req.full_url, hdrs))
        if "/assignments" in req.full_url:
            body = b")]}'\n" + json.dumps({"assignments": mode.get("assignments", [])}).encode("utf-8")
            return _FakeResp(200, body)
        nxt = mode["seq"].pop(0) if mode["seq"] else "ok"
        if nxt == "ok":
            return _FakeResp(200, b"")
        if nxt == "timeout":
            raise TimeoutError("timed out")
        if nxt == "401":
            raise _ue.HTTPError(req.full_url, 401, "Unauthorized", None, None)
        if nxt == "403":
            raise _ue.HTTPError(req.full_url, 403, "Forbidden", None, None)
        if nxt == "404":
            raise _ue.HTTPError(req.full_url, 404, "Not Found", None, None)
        return _FakeResp(200, b"")

    monkeypatch.setattr(cs.urllib.request, "urlopen", _fake_urlopen)
    tok_calls = {"n": 0}

    def _fake_tok(account: str = "") -> tuple[str, float]:
        tok_calls["n"] += 1
        return f"tok-{tok_calls['n']}", time.time() + 3600.0

    monkeypatch.setattr(cs, "_fetch_account_access_token", _fake_tok)

    # 1. `once` sends exact TFE URL + X-Colab-Tunnel: Google + Bearer token
    rc_once = cs.main(["keepalive", "once", "-s", "alice-web-g4"])
    assert rc_once == 0
    assert "KEEPALIVE_OK sess=alice-web-g4 ep=gpu-g4-s-test-ep1" in capsys.readouterr().out
    assert seen_reqs[0][0] == "https://colab.research.google.com/tun/m/gpu-g4-s-test-ep1/keep-alive/?authuser=0"
    assert seen_reqs[0][1].get("x-colab-tunnel") == "Google"
    assert seen_reqs[0][1].get("authorization") == "Bearer tok-1"

    # 2. Read timeout counts as accepted by TFE
    mode["seq"] = ["timeout"]
    ok_t, code_t, _ = cs._colab_ping_keepalive_http("gpu-g4-s-test-ep1", "tok-x")
    assert ok_t is True and code_t == "read_timeout"

    # 3. 401 refreshes token & retries once; succeeds
    mode["seq"] = ["401", "ok"]
    rc_r = cs._run_keepalive_loop("alice-web-g4", "gpu-g4-s-test-ep1", interval_sec=15.0, max_pings=1)
    assert rc_r == 0 and tok_calls["n"] >= 3
    st_p = cb.keepalive_state_path(session="alice-web-g4", endpoint="gpu-g4-s-test-ep1")
    st_obj = json.loads(st_p.read_text(encoding="utf-8"))
    assert st_obj["pings_ok"] == 1 and st_obj["last_status"] == "ok:200"

    # 4. 403 exits 2 loudly with fatal_403
    mode["seq"] = ["403"]
    assert cs._run_keepalive_loop("alice-web-g4", "gpu-g4-s-test-ep1", interval_sec=15.0, max_pings=1) == 2
    assert json.loads(st_p.read_text(encoding="utf-8"))["last_status"] == "fatal_403"

    # 5. 404 removes state file cleanly (VM gone)
    mode["seq"] = ["404"]
    assert cs._run_keepalive_loop("alice-web-g4", "gpu-g4-s-test-ep1", interval_sec=15.0, max_pings=1) == 0
    assert not st_p.exists()

    # 6. `status --json` + `mark_sync_ended`: handoff preserves state, stopped clears it
    cb._atomic_write_json(
        st_p,
        {"pid": os.getpid(), "session": "alice-web-g4", "endpoint": "gpu-g4-s-test-ep1", "account": "default", "pings_ok": 2, "pings_err": 0, "last_ok_at": time.time(), "last_status": "ok:200"},
        file_mode=0o600,
    )
    assert cs.main(["keepalive", "status", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1 and rows[0]["endpoint"] == "gpu-g4-s-test-ep1"
    monkeypatch.setattr(cb, "_pid_is_keepalive", lambda pid: False)
    cb.mark_sync_ended(session="alice-web-g4", endpoint="gpu-g4-s-test-ep1", reason="handoff")
    assert st_p.exists()
    cb.mark_sync_ended(session="alice-web-g4", endpoint="gpu-g4-s-test-ep1", reason="stopped")
    assert not st_p.exists()

    # 7. GCP endpoint skipped cleanly
    rc_g = cs.main(["keepalive", "once", "--endpoint", "gce://p1/us-central1-b/vm1"])
    assert rc_g == 0 and "KEEPALIVE_SKIPPED" in capsys.readouterr().out



















