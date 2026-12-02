---
name: colab-team
description: >-
  Team workflow and CLI guardrails for Google Colab Pay-As-You-Go via `colab` CLI:
  owner-isolated naming, total-CU GPU selection, parallel 10m L4 pilot before
  full-scale runs, multi-pool grabbing with warm GPU handoffs, Colab-Team dashboard
  monitoring, off-machine persistence, safe code sync & detached launch, and active
  5m/10m diagnosis & hot-tuning patrols (`colab new/run/exec/ssh/stop/usage`,
  `colab-grab`, `colab-board`, `colab-sync`, `colab-team-dashboard`).
---

# Colab-Team Operations Guide (`colab` CLI)

Coordinate shared Google Colab PayG GPUs across teammates and agents. Run `colab help <cmd>` for upstream flags.

> **CLI resolution**: Installed (`uv tool install .` or `./install.sh`): `colab-board`, `colab-grab`, `colab-sync`, `colab-team-dashboard` (`colab-top`). Skill-only: `python3 scripts/colab_board.py`, `python3 scripts/colab_grab.py`, `python3 scripts/colab_sync.py`, `uv run scripts/colab_tui.py`.

## Guardrails

- **Ownership (`<owner>-<task>`)**: Use lowercase `[a-z0-9-]+` (`alice-sft`, `bob-eval`; `colab-grab` appends `-g4`/`-a100`). `<owner>` resolves `COLAB_OWNER > $SUDO_USER > $USER` (normalized `[a-z0-9]+`, rejecting `root`/`ubuntu`/`admin`/`user`). Pass `-s <owner>-<task>` everywhere; isolate remote storage under `<owner>/<task>`. Never inspect, alter, or stop peer or `[?]` sessions.
- **Protect scarce GPUs (`G4`/`A100`/`H100`)**: 10m of live debugging costs ~1.85 CU (~$0.19), cheaper than re-queueing. On OOM/`NaN`/code error/WebSocket drop/empty SSH, kill only the inner process or run `colab restart-kernel`; never put `colab stop` in error handlers or `finally`. Stop only after verifying off-machine outputs or user confirmation.
- **Task-anchored completion (no per-task CU caps)**: Anchor execution on finishing the task's stages and target artifacts — never set hard per-task CU spend caps or cut a valid run short over consumption. Confirm explicitly only for `H100` requests; derive real stage durations and `ETA` from live throughput to plan resumable checkpoints across Colab's `<24h` VM cap (log `colab usage` for visibility; warn only if account balance nears zero).
- **Total-CU GPU selection (`{T4, L4, G4, H100, A100}`)**: Minimize `CU/hr * runtime`:
  - `L4`/`T4`: 10m pre-scale pilots, smoke tests, <30m jobs, or setup-bound runs.
  - **80G+ pools** (`G4` 96 GB ~11.2 CU/hr, `A100 --high-mem` 80 GB ~11.0 CU/hr): medium/heavy training and batch eval (higher BW/CU than `L4` 300 GB/s; uniform VRAM for team handoffs). For **FP8 workloads**, prefer `G4` (native Blackwell FP8, fast cold boot) over `A100` (`sm_80` lacks native FP8 and falls back to weight-only Marlin kernels with multi-minute cold `nvcc` JIT compilation).
  - `A100` 40 GB / `H100`: explicit requests only. Verify via `nvidia-smi` ([`references/gpu-grabbing.md`](references/gpu-grabbing.md)).
- **Parallel 10m `L4` pilot gate**: Whenever grabbing a high-tier GPU (`G4`/`A100`/`H100`), run a parallel `<=10m` (`~0.4 CU`) pilot on `L4` (or `T4`) named `<owner>-<task>-pilot` to catch data bugs, profile I/O and step speed, and verify 1 checkpoint save/resume, then `colab stop -s <owner>-<task>-pilot`. **Never launch full-scale runs until the pilot passes and speed bottlenecks are fixed** (if a bug needs `>10m` to fix after the 80G+ GPU arrives, release the 80G+ GPU via `colab-board finish --allow-team`; if opening `L4` hits `412`, run the 10m pilot on the acquired GPU first).
- **Off-machine persistence**: `/content` wipes on stop/preemption. Save datasets and checkpoints to HF Hub/Buckets, GCS, S3/R2, or a private archive host (avoid Drive FUSE for heavy files).
- **Active patrols (5m squeeze + 10m workflow diagnosis)**: Patrols are for **diagnosing and fixing**, never passive status pings. Run a **T+5m squeeze check** to max out VRAM/throughput and record baseline speed, then audit **hardware utilization, stage bottlenecks, metric validity, and task ETA vs `<24h` VM age** every ~10m — hot-patching code and resuming from checkpoint whenever `time_saved > 3x restart_cost`.
- **Clean-shell & short-context isolation**: Issue `colab ssh`, `colab exec`, `colab sessions`, `colab usage`, and `colab-board` as separate single commands (keep outer `;`/`&&`/`|| true` off `colab ssh`). Inside long coding/research sessions (high token context), delegate detached launches, 5m/10m patrols, and remote syncs to a **fresh short-context subagent** passing only session name, stage spec, and baseline metrics — keeping remote loops fast and avoiding repeated full-trajectory cloud safety re-audits.

## Workflow

### 1. Pre-Check & Estimate
1. Inspect live board: `colab-board show` (or `colab-team-dashboard [--owner <name>] [--me]`). `claim` a matching warm offer before allocating. Diagnose `401`/`403` with `colab whoami </dev/null` (`colab auth` is VM-only).
2. Run `python3 -m py_compile` locally first; run plotting locally after stopping the GPU.
3. Map pipeline stages and target outputs; calibrate real stage `ETA` from pilot + 5m live throughput (`colab usage` rates — CPU ~0.1-0.2, T4 ~1.2-1.8, L4 ~2.3, A100 std ~8.2, A100-HM ~11.0, G4 ~11.2, H100 ~18-20+ CU/hr — guide tier efficiency, not per-task spend caps).

### 2. Acquire & Launch
- **Parallel background grab + 10m `L4` pilot**: Never poll GPUs inside an LLM loop. Start `colab-grab <owner>-<task> --max-min 120 --eta-min <min>` in the background (80G+ pools, `assign.lock.0..N-1`, 5s handoff checks, `--wake-agent codex|codex-queue|claude`, `--wake-webhook <URL>`, `--wake-cmd`, `--on-wake-fail hold`), and immediately run a `<=10m` pilot on `L4` (`colab run -s <owner>-<task>-pilot --gpu L4 --timeout 600 ...`, or `colab new -s <owner>-<task>-pilot --gpu L4` + `colab stop`) to check data integrity and optimize throughput before launching full-scale runs. Verify `nvidia-smi` before deps/data; on claimed handoffs inspect `nvidia-smi`/`ps` and work in `/content/<owner>-<task>` ([`references/gpu-grabbing.md`](references/gpu-grabbing.md)).
- **Dependencies**: Pin preinstalled `torch`/`torchvision`/`torchaudio` (`-c /tmp/torch-pin.txt`) and install with `uv pip install --system` without global `-U` (avoid `colab install` for heavy ML deps, as it skips torch pins and falls back to unconstrained `pip`). Isolate heavy inference stacks (`vllm`/`sglang`) in a Python `3.12` venv (`uv venv --python /usr/bin/python3.12`) on Python `3.13+` Colab images, check prebuilt fast kernels (`--only-binary=:all:` e.g. `causal-conv1d`), restore/persist arch-keyed JIT caches via `colab-sync jit-load`/`jit-save`, and run a 3s import + fast-kernel smoke test ([`references/env-setup.md`](references/env-setup.md)).
- **Short (<=10m CPU/`T4`/`L4`)**: `colab run --gpu <TIER> --timeout <SEC> script.py [args...]`.
- **Long / scarce GPUs**: Allocate `colab new -s <owner>-<task> [--gpu <TIER>]` (or `colab run --keep`). Launch long setup or training detached via `colab-sync launch -s <owner>-<task> <script>` (2-step verified upload + `setsid` + liveness check). Never mix stdin `cat > script` with `&` inside one `&&` chain (shell precedence yields a 0-byte file), and never keep long setup/runs attached to foreground `colab ssh ... | tee`. Use `colab-sync exec -s <owner>-<task> --timeout 45 -f <script.py>` for `colab exec` fallback (enforces an external hard timeout).

### 3. Pre-Flight, T+5m Squeeze & Active 10m Patrols
- **Before launch**: Set `PYTHONUNBUFFERED=1` (guard `.reconfigure()` with `hasattr` for `ipykernel`), ensure resumable checkpoints + `save_total_limit`, and map out every pipeline stage (`prep -> train -> eval -> infer -> sync`).
- **T+5m squeeze check**: 5 minutes into full-scale launch, inspect `nvidia-smi` + step/serving logs + code. If VRAM free `>35%`, request queues build up, or GPU util/power sags, hot-tune **iso-semantics speed knobs** immediately (`micro_batch` up + `grad_accum` down keeping global batch constant, `0.85-0.90` static VRAM during pure-inference stages before training loads, prefix-grouped request ordering to raise Radix/KV cache hits from `0%`, trimming CUDA graph capture bounds to real concurrency, `num_workers`/`pin_memory`, `.parquet` on `/content` SSD, `bf16`/SDPA, trimming eval/save overhead `<15%`), restart from ckpt, and record calibrated baseline `step/s` + derived stage `ETA`.
- **Every ~10m active 4-axis audit** *(dispatch to a fresh short-context subagent when parent context is large; run `colab ssh`, `colab sessions`, and `colab usage` as separate single commands)*: Read current stage code + recent logs + telemetry to evaluate:
  1. **Throughput drift**: `step/s` down `>20%` vs 5m baseline or `>35%` VRAM left with `>20m` remaining.
  2. **Stage/flow bottlenecks**: eval, save, or sync eating `>15%` wall time; stage handoffs stalled, repeating shards, or writing empty/corrupt outputs.
  3. **Metric & training health**: flatlined loss, zero/exploding `grad_norm`, or regressing eval — fix **code/data/mask/eval bugs** in place and resume; for **scientific/hyperparameter dead ends** (code clean, objective failing), save ckpt + evidence, pivot via quick `L4`/subset probes if exploring autonomously, or pause & report if strict ablation parity is required.
  4. **Task ETA & `<24h` continuity**: recompute `pct` and `rem_min` to task completion against `<24h` VM age (split or tighten checkpoints before 24h so multi-session tasks resume cleanly — never stop a progressing task over per-task CU spend), then run `colab-board progress <owner>-<task> --pct <0-100> --eta-min <min> [--phase run|sync] [--stage "<label>"]`.
- **Action rule**: End every patrol with `KEEP`, `HOT_TUNE_RESUME` (when `time_saved > 3x restart_cost`), `FIX_STAGE_BUG`, or `STOP_OR_ESCALATE`. Kill only inner processes (keep the VM); treat empty SSH/`429` as unknown state ([`references/experiment-patrol.md`](references/experiment-patrol.md)).

### 4. Data Transfer & Sync
- **Source only (`colab-sync push`)**: Stream clean source code via `colab-sync push -s <owner>-<task> .` (zero macOS xattr noise, excludes `data/` + logs/runs/weights/datasets by default, hard 20 MiB cap). Never bundle `data/` (especially raw splits) into SSH code tarballs.
- **Datasets, weights & artifacts**: Stage datasets `>20 MB` offline (`0 CU`) in HF Buckets / GCS / R2 / S3 (pass secrets via `stdin` `umask 077` or `--env`; inject `HF_TOKEN` before downloading multi-shard models and filter unused formats via `ignore_patterns`; copy `.parquet` to `/content` SSD). Restrict `colab upload`/`download` to `<10 MB` single files; relay small private outputs via `colab ssh --proxy-mode`; never store keys/creds inside VMs ([`references/data-transfer.md`](references/data-transfer.md)).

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
- **`429`**: One SSH tunnel per VM. Check local `ps aux | grep <sess>` first (never kill an interactive user terminal); wait 5s between SSH calls or use `colab-sync exec -s <owner>-<task> --timeout 45 -f <probe.py>` (external hard timeout prevents upstream `colab exec` init-cell hangs).
- **`ipykernel` `OutStream` error**: Guard `.reconfigure()` with `hasattr(sys.stdout, "reconfigure")` or run `python3 -u` via `colab ssh`.
- **`RuntimeError: Connection was lost.` (~60m)**: 3600s proxy token expired; VM/detached process keeps running. Re-check via `colab sessions` + short `colab ssh`.
- **`404` / hung kernel**: On preemption (`404`), run `colab-board sync`, clear own stale local session, re-grab, and resume from off-machine checkpoint. On hung Jupyter kernel, run `colab restart-kernel -s <owner>-<task>`.
