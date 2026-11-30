---
name: colab-team
description: >-
  Team workflow and CLI guardrails for Google Colab Pay-As-You-Go via `colab` CLI:
  owner-isolated naming, total-CU GPU selection, parallel 10m L4 pilot before
  full-scale runs, multi-pool grabbing with warm GPU handoffs, Colab-Team dashboard
  monitoring, off-machine persistence, and periodic experiment patrols (`colab new/run/exec/ssh/stop/usage`,
  `colab-grab`, `colab-board`, `colab-team-dashboard`).
---

# Colab-Team Operations Guide (`colab` CLI)

Coordinate shared Google Colab PayG GPUs across teammates and agents. Run `colab help <cmd>` for upstream flags.

> **CLI resolution**: Installed (`uv tool install .` or `./install.sh`): `colab-board`, `colab-grab`, `colab-team-dashboard` (`colab-top`). Skill-only: `python3 scripts/colab_board.py`, `python3 scripts/colab_grab.py`, `uv run scripts/colab_tui.py`.

## Guardrails

- **Ownership (`<owner>-<task>`)**: Use lowercase `[a-z0-9-]+` (`alice-sft`, `bob-eval`; `colab-grab` appends `-g4`/`-a100`). `<owner>` resolves `COLAB_OWNER > $SUDO_USER > $USER` (normalized `[a-z0-9]+`, rejecting `root`/`ubuntu`/`admin`/`user`). Pass `-s <owner>-<task>` everywhere; isolate remote storage under `<owner>/<task>`. Never inspect, alter, or stop peer or `[?]` sessions.
- **Protect scarce GPUs (`G4`/`A100`/`H100`)**: 10m of live debugging costs ~1.85 CU (~$0.19), cheaper than re-queueing. On OOM/`NaN`/code error/WebSocket drop/empty SSH, kill only the inner process or run `colab restart-kernel`; never put `colab stop` in error handlers or `finally`. Stop only after verifying off-machine outputs or user confirmation.
- **Cost confirmation**: CUs burn wall-clock. Before allocating `L4`, `G4`, `A100`, `H100`, or `--high-mem`, state tier, est. runtime/CU, and storage target, then confirm.
- **Total-CU GPU selection (`{T4, L4, G4, H100, A100}`)**: Minimize `CU/hr * runtime`:
  - `L4`/`T4`: 10m pre-scale pilots, smoke tests, <30m jobs, or setup-bound runs.
  - **80G+ pools** (`G4` 96 GB ~11.2 CU/hr, `A100 --high-mem` 80 GB ~11.0 CU/hr): medium/heavy training and batch eval (higher BW/CU than `L4` 300 GB/s; uniform VRAM for team handoffs).
  - `A100` 40 GB / `H100`: explicit requests only. Verify via `nvidia-smi` ([`references/gpu-grabbing.md`](references/gpu-grabbing.md)).
- **Parallel 10m `L4` pilot gate**: Whenever grabbing a high-tier GPU (`G4`/`A100`/`H100`), run a parallel `<=10m` (`~0.4 CU`) pilot on `L4` (or `T4`) named `<owner>-<task>-pilot` to catch data bugs, profile I/O and step speed, and verify 1 checkpoint save/resume, then `colab stop -s <owner>-<task>-pilot`. **Never launch full-scale runs until the pilot passes and speed bottlenecks are fixed** (if a bug needs `>10m` to fix after the 80G+ GPU arrives, release the 80G+ GPU via `colab-board finish --allow-team`; if opening `L4` hits `412`, run the 10m pilot on the acquired GPU first).
- **Off-machine persistence**: `/content` wipes on stop/preemption. Save datasets and checkpoints to HF Hub/Buckets, GCS, S3/R2, or a private archive host (avoid Drive FUSE for heavy files).
- **Patrols (>10m)**: Check every ~10m (refreshes 3600s proxy token, resets idle timer, updates `colab-board progress`).

## Workflow

### 1. Pre-Check & Estimate
1. Inspect live board: `colab-board show` (or `colab-team-dashboard [--owner <name>] [--me]`). `claim` a matching warm offer before allocating. Diagnose `401`/`403` with `colab whoami </dev/null` (`colab auth` is VM-only).
2. Run `python3 -m py_compile` locally first; run plotting locally after stopping the GPU.
3. Quote CU/hr (`~$0.10/CU` via `colab usage`: CPU ~0.1-0.2, T4 ~1.2-1.8, L4 ~2.3, A100 std ~8.2, A100-HM ~11.0, G4 ~11.2, H100 ~18-20+), `<owner>-<task>` (+ `-pilot`), pool, and storage target.

### 2. Acquire & Launch
- **Parallel background grab + 10m `L4` pilot**: Never poll GPUs inside an LLM loop. Start `colab-grab <owner>-<task> --max-min 120 --eta-min <min>` in the background (80G+ pools, `assign.lock.0..N-1`, 5s handoff checks, `--wake-agent codex|codex-queue|claude`, `--wake-webhook <URL>`, `--wake-cmd`, `--on-wake-fail hold`), and immediately run a `<=10m` pilot on `L4` (`colab run -s <owner>-<task>-pilot --gpu L4 --timeout 600 ...`, or `colab new -s <owner>-<task>-pilot --gpu L4` + `colab stop`) to check data integrity and optimize throughput before launching full-scale runs. Verify `nvidia-smi` before deps/data; on claimed handoffs inspect `nvidia-smi`/`ps` and work in `/content/<owner>-<task>` ([`references/gpu-grabbing.md`](references/gpu-grabbing.md)).
- **Dependencies**: Use `uv pip install --system` without global `-U` (pin preinstalled `torch`/`torchvision`/`torchaudio`, isolate `vllm` in a `uv venv`, run 3s import test; [`references/env-setup.md`](references/env-setup.md)).
- **Short (<=10m CPU/`T4`/`L4`)**: `colab run --gpu <TIER> --timeout <SEC> script.py [args...]`.
- **Long / scarce GPUs**: Allocate `colab new -s <owner>-<task> [--gpu <TIER>]` (or `colab run --keep`). Run detached over SSH (3600s token):
  `colab ssh -s <owner>-<task> -- 'nohup ... > /content/run.log 2>&1 </dev/null & echo $! > /content/run.pid'` (or `tmux`). Use `colab exec` only for short notebooks, stateful Jupyter debugging, or SSH `429` fallback.

### 3. Pre-Flight & 10m Patrols
- Before launch: set `PYTHONUNBUFFERED=1` (guard `.reconfigure()` with `hasattr` for `ipykernel`), test 1 step + checkpoint save/resume, set `save_total_limit`.
- Every ~10m: check processes, `nvidia-smi`, log errors, `/content` free >15%, remote sync timestamps, `colab sessions && colab usage`, and update board:
  `colab-board progress <owner>-<task> --pct <0-100> --eta-min <min> [--phase run|sync] [--stage "<label>"]`.
- Kill only faulty inner processes on errors; treat empty SSH/`429` as unknown state ([`references/experiment-patrol.md`](references/experiment-patrol.md)).

### 4. Data Transfer & Sync
- Stream filtered code via `tar | colab ssh` (1-2s). Stage datasets offline (`0 CU`) to HF/GCS/R2/S3 (pass secrets via `stdin` `umask 077` or `--env`; copy `.parquet` to `/content` SSD). Relay small private artifacts via `colab ssh --proxy-mode`; never store keys/creds inside VMs ([`references/data-transfer.md`](references/data-transfer.md)).

### 5. Finish & Handoff
Confirm off-machine outputs, cancel patrol timers, clear `/content` tokens if team handoff is enabled, and run:
```bash
colab-board finish <owner>-<task> --session <sess> [--allow-team]
```
- `rc=0` (`HANDOFF`): matched waiter (5m target priority, 15m TTL); **do NOT stop** (run `colab-board reap ... --offer-id <oid>` at TTL if unclaimed).
- `rc=4` (`GRACE_HOLD`): scarce GPU (`<18h`) held 10m; **do NOT stop yet**; run `colab-board reap <owner>-<task> --session <sess> --offer-id <oid>` after TTL (`0`=claimed, `3`=stop).
- `rc=3` (`SAFE_TO_STOP`): run `colab stop -s <sess>` (own session only) and confirm gone from `colab sessions`.

## Errors & Recovery

- **`412` (`TooManyAssignmentsError`)**: Account concurrency cap. `colab-grab` shares `assign.lock.0..N-1` (`COLAB_LOCK_SLOTS=3`) and triggers `180s` team cooldown (`COLAB_412_COOLDOWN_SEC=180`) while polling handoffs every 5s.
- **`503` (~30s)**: Pool exhausted (`0 CU`). Never abort mid-request; let `colab-grab` wait out the response and skip `ineligibleGpus`.
- **`429`**: One SSH tunnel per VM. Wait 5s between SSH calls or use `colab exec -s <owner>-<task> -f`.
- **`ipykernel` `OutStream` error**: Guard `.reconfigure()` with `hasattr(sys.stdout, "reconfigure")` or run `python3 -u` via `colab ssh`.
- **`RuntimeError: Connection was lost.` (~60m)**: 3600s proxy token expired; VM/detached process keeps running. Re-check via `colab sessions` + short `colab ssh`.
- **`404` / hung kernel**: On preemption (`404`), run `colab-board sync`, clear own stale local session, re-grab, and resume from off-machine checkpoint. On hung Jupyter kernel, run `colab restart-kernel -s <owner>-<task>`.
