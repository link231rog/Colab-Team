# Colab-Team

Share one Google Colab Pay-As-You-Go account across teammates and coding agents without stepping on each other: identify `[?]` GPUs, hand off finished 80G+ VMs directly, and wait in the background at zero LLM token cost.

[English](README.md) | [中文文档](README_CN.md)

![Colab-Team dashboard](assets/dashboard.png)

## Why Colab-Team?

Five recurring failures when teammates or Claude Code / Codex CLI / Cursor agents share one host or Colab PayG account:

1. **Teammates' VMs show as `[?]`** → Shared `board.json` maps endpoints to `<owner>-<task>`, progress, and release ETA.
2. **Stopping a finished `G4` (96 GB) forces another 30m wait** → `colab-board finish --allow-team` writes the live endpoint into the next waiter's `sessions.json` (`0600`).
3. **Early `Ctrl+C` leaks ghost VMs; concurrent retries hit `HTTP 412`** → `colab-grab` awaits Colab's ~30s `colab new` response, throttles probes across `assign.lock.0..N-1` (default 3 slots), and pauses 180s team-wide on `412` while polling handoffs every 5s.
4. **Polling GPU availability inside chat burns tokens** → Background Python waits for capacity, then triggers agent wakeup or webhooks (`--on-wake-fail hold` keeps the card 10m if wake fails).
5. **Disappeared waiters waste idle GPUs** → Offers stay exclusive to the top waiter for 5m before opening to the team; scarce VMs (`<18h`) with no waiters hold 10m before `reap` verifies and stops.

## Architecture

```mermaid
flowchart LR
    U1["Teammate / Agent A<br/>(colab-grab)"] -->|3-slot staggered lock<br/>assign.lock.0..N-1| API["Google Colab API<br/>(G4 96GB default; small jobs A100 40G)"]
    U2["Teammate / Agent B<br/>(colab-board finish)"] -->|Sync state<br/>board.json| BOARD["Shared Board<br/>/srv/colab-team/board/board.json"]
    BOARD -->|0s handoff to local sessions.json| U1
    BOARD -->|10m grace hold +<br/>reap check| STOP["colab stop<br/>(only if unclaimed)"]
    U1 -->|Wake on GPU ready| WAKE["Codex / Claude Code<br/>Slack/Feishu/DingTalk"]
    BOARD -.->|Read-only| TUI["Colab-Team dashboard"]
    API -.->|Read-only| TUI
```

## Components

- **`colab-team-dashboard` (alias `colab-top`)**: Read-only Textual UI (never allocates, stops, or SSH-probes peers). Aggregates CU balance, burn rate, runway, per-account slot/cooldown status, resolved `[?]` rows, progress bars, wait queue, and your own `nvidia-smi` telemetry + log tail.
- **`colab-grab`**: Stdlib-only multi-pool & multi-account unified grabber. Filters `eligibleGpus`, pools healthy accounts (`--account-policy parallel|balanced|order`, concurrent multi-account racing by default with instant `412` failover and automatic warm handoff of multi-win extras), defaults strictly to `G4` (96 GB, no fallback) while explicitly banning `A100 80G` (`a100-hm` / `--high-mem`) and restricting `A100 40G` (`--pools a100`) to standalone small experiments (`<=40 GB`), checks warm handoffs every 5s during backoff/cooldown, supports companion `--dev-l4` env-debug VMs, and runs `--wake-agent codex|codex-queue|claude`, redacted Slack/Feishu/DingTalk webhooks, or `--wake-cmd`.
- **`colab-board`**: Stdlib-only `flock`-backed task board (`wait`, `claim`, `progress`, `yield`, `finish`, `reap`, `sync`) plus multi-account profile management (`account add/list/set/test/remove/install-shim`) with zero-`gcloud` OAuth-to-ADC setup and a transparent `colab` routing shim (`colab_shim.py`).
- **`colab-sync`**: Stdlib-only safe sync, 0-GPU pre-flight dataset auditor, 2-step launcher, incremental off-machine sync daemon, direct-on-machine patrol inspector, high-pressure `patrol-prompt` generator, bounded exec, VM-to-VM sync, and JIT cache CLI with automatic per-session account routing (including cross-account `sync-vm`). `audit-data` runs 0-GPU dataset/contract checks (including `--group-by` stratified subset length checks + decoded samples) into `data_audit.json` (enforceable via `launch --audit-file`); `push` streams clean source tarballs (zero macOS xattr noise, excludes `data/`, 20 MiB cap); `launch` verifies script bytes before `setsid` + liveness check, injects local HF token over `stdin` (`0600`) with `HF_TOKEN_PATH` pinning, and attaches `watch-sync`; `inspect` probes directly on the live VM in one SSH call (5-second continuous `nvidia-smi` median utilization/memory-bandwidth/power-vs-TDP, active-process Python venv/kernel & tuning-env probe, slow-path fallback log scan, config diff, pace/ETA, metrics, and raw output samples) plus `--packet --spec-file <yaml>` for full raw evidence bundles; `patrol-prompt` prints the zero-checklist, maximum-pressure direct-on-machine Owner patrol prompt for scheduled runs; `exec` wraps `colab exec` in an OS process-group timeout; `jit-key`/`jit-save`/`jit-load` persist arch+ABI-keyed kernel caches.
- **Agent Skill (`SKILL.md` + `references/`)**: Rules for total-CU tier selection, 0-GPU `audit-data` gate + parallel `L4` pilots, preserving preinstalled `torch`/CUDA, detached `colab-sync` runs with off-machine RPO, **maximum-pressure direct-on-machine Owner patrols (banning dashboard-only patrols and rigid checklists)**, ETA-aware `10h` remind / `11h` rotation, and short-context / clean-shell isolation.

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

# 3. 0-GPU pre-flight dataset audit, safe source sync, 2-step detached launch, patrol & handoff
colab-sync audit-data ./data/train.jsonl --eval-dataset ./data/eval.jsonl --out ./data_audit.json
colab-sync push -s alice-sft-g4 .                          # Zero xattrs, excludes data/, 20 MiB cap
colab-sync launch -s alice-sft-g4 ./scripts/setup_run.sh --audit-file ./data_audit.json \
  --sync-every 15 --sync-src /content/alice-sft/runs --sync-dst hf://buckets/org/bucket/alice-sft/runs
colab-sync keepalive start -s alice-sft-g4                 # Adopted web / detached VM TFE /keep-alive/ daemon (close browser tab)
colab-sync keepalive status                                # Check active keep-alive PIDs & last ping age
colab-sync inspect -s alice-sft-g4 --local-spec ./patrol_spec.json --update-board --save-report ./patrol.json
colab-sync inspect -s alice-sft-g4 --packet --spec-file ./configs/exp.yaml   # Boundary First-Unit Red-Team Evidence Packet
colab-sync pull -s alice-sft-g4 --dest ./local_results/alice-sft [--analyze-cmd "..."]  # 30m 0-CU incremental pull + local data measurement
colab-sync patrol-prompt -s alice-sft-g4 --spec-file ./configs/exp.yaml      # High-pressure 30m pull + direct-VM Owner Patrol Prompt
colab-sync exec -s alice-sft-g4 --timeout 45 -f probe.py   # Hard-timeout fallback on SSH 429
colab-sync jit-load -s alice-sft-g4 --remote hf://buckets/org/cache/jit --pkg sglang  # Restore arch-keyed JIT cache
colab-board progress alice-sft --pct 65 --eta-min 25 --stage "step 325/500"
colab-board progress alice-sft --pct 95 --eta-min 4 --phase sync --stage "hf sync"
colab-board finish alice-sft --session alice-sft-g4 --allow-team
# rc=0 HANDOFF      -> Keep VM running (5m target priority, then open to team)
# rc=4 GRACE_HOLD   -> Hold 10m; run `colab-board reap ... --offer-id <oid>` after TTL
# rc=3 SAFE_TO_STOP -> Run `colab stop -s alice-sft-g4`
colab-board sync

# Opt-in last-resort GCP/GCE compatibility (never auto-used by default)
colab-board gcp status
colab-board gcp bind alice-sft-gce --instance my-g4 --zone us-central1-b --gpu G4
# Or launch on-demand/spot GCE explicitly: colab-grab alice-sft --provider gcp --confirm-gcp
```

### Multi-Account Unified Pool (2+ Colab Accounts, Zero `gcloud`)

Keep your existing default `colab login` (`oauth2` Keychain + `~/.config/colab-cli/sessions.json`) untouched, and add secondary PayG accounts via zero-`gcloud` browser OAuth (`0600` `adc.json` + isolated `accounts/<name>/sessions.json` + transparent `~/.local/bin/colab` routing shim):

```bash
# 1. Auto-register existing default login as `default` and add a second account `backup1`
colab-board account add backup1           # Prompts once in browser; writes 0600 adc.json & installs `colab` shim
colab-board account list                  # Show priority, max_active, cred paths, and shim status
colab-board account test                  # Verify live balance & sessions across all enabled accounts

# 2. Unified grabbing, cross-account transfer & aggregated TUI
colab-grab alice-sft --max-min 120 --eta-min 90                  # Races all healthy accounts concurrently (--account-policy parallel|balanced|order)
colab-grab alice-eval --account backup1 --eta-min 45             # Pin to one account
colab-sync sync-vm -s alice-eval-g4 --from alice-sft-g4 --wait   # Auto-routes across accounts for VM-to-VM pull
colab-top                                                        # Aggregated balance/slots + per-account [acct] tags

# Optional management / clean rollback
colab-board account set backup1 --priority 2 --max-active 2 [--disable|--enable]
colab-board account uninstall-shim        # Restores original `~/.local/bin/colab`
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
