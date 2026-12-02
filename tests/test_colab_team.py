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

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, 0, "===GPU===\nNO_GPU\n===PROCS===\n===DISK===\n===LOGFILE===\nNONE\n===LOGTAIL===\n", "")

    monkeypatch.setattr(ct.subprocess, "run", fake_run)
    tricky_log = '/content/my log $(touch /tmp/pwned) "a".log'
    tel = ct.probe_session_gpu("alice-sft-g4", remote_log=tricky_log)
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




