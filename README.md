# Colab-Team

Share one Google Colab Pay-As-You-Go account across teammates and coding agents without stepping on each other: identify `[?]` GPUs, hand off finished 80G+ VMs directly, and wait in the background at zero LLM token cost.

[English](README.md) | [中文文档](README_CN.md)

![Colab-Team dashboard](assets/dashboard.png)

## Why Colab-Team?

Five recurring failures when teammates or Claude Code / Codex CLI / Cursor agents share one host or Colab PayG account:

1. **Teammates' VMs show as `[?]`** → Shared `board.json` maps endpoints to `<owner>-<task>`, progress, and release ETA.
2. **Stopping a finished `G4` (96 GB) / `A100-HM` (80 GB) forces another 30m wait** → `colab-board finish --allow-team` writes the live endpoint into the next waiter's `sessions.json` (`0600`).
3. **Early `Ctrl+C` leaks ghost VMs; concurrent retries hit `HTTP 412`** → `colab-grab` awaits Colab's ~30s `colab new` response, throttles probes across `assign.lock.0..N-1` (default 3 slots), and pauses 180s team-wide on `412` while polling handoffs every 5s.
4. **Polling GPU availability inside chat burns tokens** → Background Python waits for capacity, then triggers agent wakeup or webhooks (`--on-wake-fail hold` keeps the card 10m if wake fails).
5. **Disappeared waiters waste idle GPUs** → Offers stay exclusive to the top waiter for 5m before opening to the team; scarce VMs (`<18h`) with no waiters hold 10m before `reap` verifies and stops.

## Architecture

```mermaid
flowchart LR
    U1["Teammate / Agent A<br/>(colab-grab)"] -->|3-slot staggered lock<br/>assign.lock.0..N-1| API["Google Colab API<br/>(G4 96GB + A100-HM 80GB)"]
    U2["Teammate / Agent B<br/>(colab-board finish)"] -->|Sync state<br/>board.json| BOARD["Shared Board<br/>/srv/colab-team/board/board.json"]
    BOARD -->|0s handoff to local sessions.json| U1
    BOARD -->|10m grace hold +<br/>reap check| STOP["colab stop<br/>(only if unclaimed)"]
    U1 -->|Wake on GPU ready| WAKE["Codex / Claude Code<br/>Slack/Feishu/DingTalk"]
    BOARD -.->|Read-only| TUI["Colab-Team dashboard"]
    API -.->|Read-only| TUI
```

## Components

- **`colab-team-dashboard` (alias `colab-top`)**: Read-only Textual UI (never allocates, stops, or SSH-probes peers). Shows live CU balance, burn rate, runway, resolved `[?]` rows, progress bars, wait queue, and your own `nvidia-smi` telemetry + log tail.
- **`colab-grab`**: Stdlib-only multi-pool grabber. Filters `eligibleGpus`, probes `G4` + `A100 --high-mem`, checks warm handoffs every 5s during backoff/cooldown, and runs `--wake-agent codex|codex-queue|claude`, redacted Slack/Feishu/DingTalk webhooks, or `--wake-cmd`.
- **`colab-board`**: Stdlib-only `flock`-backed task board (`wait`, `claim`, `progress`, `finish`, `reap`, `sync`).
- **`colab-sync`**: Stdlib-only safe sync, 2-step launcher, bounded exec, and JIT cache CLI. `push` streams clean source tarballs via Python `tarfile` (zero macOS xattr noise, excludes `data/` and enforces a 20 MiB cap); `launch` verifies uploaded script byte count before `setsid` + liveness check (eliminating `cat && nohup ... &` 0-byte bugs); `exec` wraps `colab exec` in an OS process-group timeout; `jit-key`/`jit-save`/`jit-load` persist arch+ABI-keyed Triton/FlashInfer/TVM-FFI caches via object storage to skip 5-7m cold `nvcc` compiles.
- **Agent Skill (`SKILL.md` + `references/`)**: Rules for total-CU tier selection, parallel 10m `L4` pilots, preserving preinstalled `torch`/CUDA (Python 3.12 serving venvs, source/data separation, authenticated model pulls), detached `colab-sync` runs, **active T+5m squeeze + 10m diagnostic patrols** (task-anchored without per-task CU caps, self-calibrating stage ETA, hot-fixing bottlenecks, and resuming in place from checkpoints), and **short-context / clean-shell isolation** for remote patrol loops.

## Installation (Single Machine)

Requires Python `>=3.10` (Linux/macOS) and authenticated [`google-colab-cli`](https://github.com/googlecolab/colab-cli) (`colab` in `PATH`).

```bash
# Option 1: uv tool / pip
uv tool install git+https://github.com/link231rog/Colab-Team.git
# or local: git clone https://github.com/link231rog/Colab-Team.git && cd Colab-Team && uv tool install .

# Option 2: Install wrappers in ~/.local/bin + symlink Agent Skills (--uv-tool uses uv tool)
git clone https://github.com/link231rog/Colab-Team.git && cd Colab-Team && ./install.sh

# Option 3: Agent Skill only
git clone https://github.com/link231rog/Colab-Team.git ~/.agents/skills/colab-team
```

## Quickstart

```bash
# 1. Read-only dashboard
colab-team-dashboard                  # Team view (or `colab-top`)
colab-team-dashboard --me             # Only your <owner> tasks
colab-team-dashboard -s alice-sft-g4  # Pin session telemetry
# Keys: ↑/↓ select · g probe GPU · a toggle 60s auto-probe · o owner filter · m me-only · b pin · r refresh · q quit

# 2. Background 80G+ grab + parallel 10m L4 pilot (gate full run on pilot + speedups)
colab-grab alice-sft --max-min 120 --eta-min 90 --note "80G training" &
colab run -s alice-sft-pilot --gpu L4 --timeout 600 train.py --pilot-steps 20
colab-grab alice-sft --max-min 120 --eta-min 90 \
  --wake-agent codex --wake-workdir ~/my-project \
  --wake-prompt "Sync code, launch train.py detached, run T+5m VRAM/speed squeeze and 10m diagnostic patrols" \
  --wake-webhook "https://hooks.slack.com/services/..." \
  --on-wake-fail hold
colab-grab alice-eval --wake-agent claude --wake-session <session_id> --wake-workdir ~/my-project

# 3. Safe source sync, 2-step detached launch, progress & handoff
colab-sync push -s alice-sft-g4 .                          # Zero xattrs, excludes data/, 20 MiB cap
colab-sync launch -s alice-sft-g4 ./scripts/setup_run.sh   # Byte-verified upload + setsid + liveness check
colab-sync exec -s alice-sft-g4 --timeout 45 -f probe.py   # Hard-timeout fallback on SSH 429
colab-sync jit-load -s alice-sft-g4 --remote hf://buckets/org/cache/jit --pkg sglang  # Restore arch-keyed JIT cache
colab-board progress alice-sft --pct 65 --eta-min 25 --stage "step 325/500"
colab-board progress alice-sft --pct 95 --eta-min 4 --phase sync --stage "hf sync"
colab-board finish alice-sft --session alice-sft-g4 --allow-team
# rc=0 HANDOFF      -> Keep VM running (5m target priority, then open to team)
# rc=4 GRACE_HOLD   -> Hold 10m; run `colab-board reap ... --offer-id <oid>` after TTL
# rc=3 SAFE_TO_STOP -> Run `colab stop -s alice-sft-g4`
colab-board sync
```

## Multi-User Linux Server Deployment

### 1. Unix Group & Local Directories

> Keep `board/` on a local filesystem (ext4/xfs, not NFS/Lustre where `fcntl.flock` can fail) and never set sticky bit `+t` or use `/tmp` (breaks cross-user `os.replace` on `board.json`). Keep each user's `~/.config/colab-cli/` private (`0700`).

| Path | Owner / Group | Mode | Purpose |
| :--- | :--- | :---: | :--- |
| `/srv/colab-team/board` | `root:colab-team` | `2770` | Shared `board.json` and locks (SGID only) |
| `/srv/colab-team/auth` | `root:colab-team` | `0750` | Read-only shared user-ADC (`adc.json` `0440`) |
| `/srv/colab-team/env.sh` | `root:colab-team` | `0640` | Defaults sourced by CLI wrappers |
| `/srv/colab-team/repo` | `root:colab-team` | `0755` / `g+rX` | Shared `Colab-Team` clone |
| `/opt/colab-team-venv` | `root:root` | `0755` (`a+rX`) | Shared venv (`google-colab-cli` + `textual`) |

```bash
sudo groupadd -f colab-team
sudo usermod -aG colab-team alice
sudo usermod -aG colab-team bob

sudo mkdir -p /srv/colab-team/board /srv/colab-team/auth
sudo chgrp -R colab-team /srv/colab-team
sudo chmod 0750 /srv/colab-team /srv/colab-team/auth
sudo chmod 2770 /srv/colab-team/board
command -v setfacl >/dev/null && sudo setfacl -d -m g:colab-team:rwX /srv/colab-team/board
```

### 2. One Team Login via User-Authorized ADC

Default `--auth=oauth2` relies on per-user desktop `keyring`. A **user-authorized ADC** (`--auth=adc`, `"type": "authorized_user"` with `colaboratory` scope; GCP Service Accounts and GCE Metadata Server are unsupported) refreshes access tokens in memory without disk writes. The wrapper injects `COLAB_ADC_FILE` only inside `colab` so personal `gcloud`/GCS creds stay intact (to share GCP/GCS too, `export GOOGLE_APPLICATION_CREDENTIALS=/srv/colab-team/auth/adc.json` in `env.sh`):

```bash
# 1) Log in once with the team Google account (or copy the JSON from a laptop)
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

# 2) Install read-only (0440)
sudo install -o root -g colab-team -m 0440 \
  ~/.config/gcloud/application_default_credentials.json \
  /srv/colab-team/auth/adc.json

# 3) Shared venv with system Python (avoids /root symlink permission issues)
sudo /usr/bin/python3 -m venv /opt/colab-team-venv
sudo -E /opt/colab-team-venv/bin/pip install --upgrade pip google-colab-cli textual
sudo chmod -R a+rX /opt/colab-team-venv

# 4) Shared defaults
sudo tee /srv/colab-team/env.sh >/dev/null <<'EOF'
: "${COLAB_BOARD_FILE:=/srv/colab-team/board/board.json}"
: "${COLAB_BOARD_TEAM_HANDOFF:=1}"
: "${COLAB_CLI_AUTH:=adc}"
: "${COLAB_ADC_FILE:=/srv/colab-team/auth/adc.json}"
export COLAB_BOARD_FILE COLAB_BOARD_TEAM_HANDOFF COLAB_CLI_AUTH COLAB_ADC_FILE
EOF
sudo chown root:colab-team /srv/colab-team/env.sh && sudo chmod 0640 /srv/colab-team/env.sh

# 5) Global wrapper `/usr/local/bin/colab` (bash, zsh, non-login SSH, agents)
sudo tee /usr/local/bin/colab >/dev/null <<'EOF'
#!/usr/bin/env bash
ENV_FILE="${COLAB_TEAM_ENV_FILE:-/srv/colab-team/env.sh}"
if [[ -r "$ENV_FILE" ]]; then source "$ENV_FILE"; fi
if [[ -n "${COLAB_ADC_FILE:-}" && -r "${COLAB_ADC_FILE}" ]]; then
  export GOOGLE_APPLICATION_CREDENTIALS="$COLAB_ADC_FILE"
fi
if [[ -n "${COLAB_CLI_AUTH:-}" && " $* " != *" --auth"* ]]; then
  exec /opt/colab-team-venv/bin/colab --auth="$COLAB_CLI_AUTH" "$@"
fi
exec /opt/colab-team-venv/bin/colab "$@"
EOF
sudo chmod 0755 /usr/local/bin/colab
```

### 3. Symlinked Agent Skill & Server-Wide Updates

```bash
# Admin installs shared repo + global CLI wrappers
sudo git clone https://github.com/link231rog/Colab-Team.git /srv/colab-team/repo
sudo chgrp -R colab-team /srv/colab-team/repo && sudo chmod -R g+rX /srv/colab-team/repo
sudo COLAB_TEAM_BIN_DIR=/usr/local/bin \
     COLAB_TEAM_PYTHON=/opt/colab-team-venv/bin/python3 \
     COLAB_TEAM_ENV_FILE=/srv/colab-team/env.sh \
     COLAB_TEAM_SKIP_SKILL=1 \
     /srv/colab-team/repo/install.sh

# Each teammate links personal skill dirs (~/.agents, ~/.claude, ~/.codex)
/srv/colab-team/repo/install.sh --link-only

# Verify
which colab colab-board colab-grab colab-sync colab-team-dashboard
colab-board whoami && colab usage && colab-board show

# Admin updates Skill + CLI for everyone
sudo git -C /srv/colab-team/repo pull --ff-only
sudo chgrp -R colab-team /srv/colab-team/repo && sudo chmod -R g+rX /srv/colab-team/repo
```

## Security & Tests

- **Isolation**: `sessions.json` stays `0600`; `adc.json` is `0440` (`colab-team` only). Revoke departing users with `sudo gpasswd -d <user> colab-team` and rotate Google credentials if needed.
- **Safety**: Board writes enforce matching Linux usernames (blocking `root`, `ubuntu`, `admin`, `user`); webhook tokens are redacted in logs; dashboard is strictly read-only.
- **Test**: `pip install -e ".[dev]" && pytest -q` · [MIT](LICENSE)
