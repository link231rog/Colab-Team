# Experiment Pre-Flight, Self-Calibration & Active Patrols

Patrols exist to **diagnose bottlenecks, fix pipeline/stage bugs, and squeeze full GPU throughput** — never to print passive "still alive" pings. Anchor every patrol on finishing the task cleanly — never enforce hard per-task CU caps; calibrate baseline speed, stage durations, and task `ETA` autonomously from live runs.

## 1. Pre-Launch & Autonomous Calibration

1. **Map pipeline stages & unbuffered logs**: Identify all stages (`prep -> train -> eval -> infer -> sync`), expected outputs per stage, and resume flags. Set `PYTHONUNBUFFERED=1` (guard `sys.stdout.reconfigure()` with `hasattr` under `ipykernel`) and log timestamped steps, `dt/step`, `loss`, `grad_norm`, and stage markers to `/content/run.log`.
2. **Parallel 10m `L4` pilot (`<owner>-<task>-pilot`)**: Follow [`env-setup.md`](env-setup.md); while `colab-grab` queues for 80G+, run `<=10m` on `L4`/`T4` to catch bad data shards/shapes/masks, profile data I/O vs GPU compute, and verify 1 eval + ckpt save/resume, then `colab stop -s <owner>-<task>-pilot`. Gate full-scale launch on pilot pass + speed fixes.
3. **Disk & cursors**: Set `save_total_limit` (delete local ckpts only after off-machine sync succeeds) and save step/shard cursors so hot-restarts lose `<2m`.
4. **No auto-stop**: Allocate with `colab new -s <owner>-<task>` (or `colab run --keep`). Never put `runtime.unassign()` or `colab stop` in exception/`finally` blocks; never touch peer or `[?]` sessions.

## 2. Detached Launch, T+5m Squeeze & 10m Active Patrol Loop

> **Short-context & clean-shell discipline**: When the parent session already carries large context (e.g. long research/coding threads), run each T+5m squeeze, 10m patrol, and remote sync/hot-patch inside a **fresh short-context subagent** — pass only `(session, repo_path, stage_map, baseline_metrics)` and return the one-line patrol verdict plus patch summary. Always invoke `colab ssh`, `colab sessions`, and `colab usage` as **separate single commands** without outer `;`, `&&`, or `|| true` chaining, avoiding repeated full-trajectory tool-safety re-audits and 5-10s stalls.

Launch detached via `colab-sync launch` (uploads script + verifies exact byte count in step 1, then launches via `setsid` + verifies PID liveness & log head in step 2; never mix stdin `cat > script` with `&` in one `&&` chain, and never attach long setup/runs to foreground `colab ssh ... | tee`):

```bash
colab-sync launch -s <owner>-<task> ./scripts/run_job.sh --remote-dir /content/<owner>-<task>
# Or direct setsid for an already-synced remote script:
colab ssh -s <owner>-<task> -- 'cd /content/<owner>-<task> && setsid env PYTHONUNBUFFERED=1 python3 -u train.py > /content/run.log 2>&1 </dev/null & echo $! > /content/run.pid; sleep 2; kill -0 $(cat /content/run.pid) && head -n 5 /content/run.log'
```

### Cadence 1 — `T+5m` Hardware & Pipeline Squeeze (Mandatory First Check)
5 minutes after full-scale launch, inspect telemetry + logs + training/serving code:
- **Squeeze unused VRAM & compute (iso-semantics)**:
  - **Training**: If VRAM free `>35%` (e.g. `<60 GiB` on 96 GB `G4`) or GPU util/power sags, raise `micro_batch` and lower `grad_accum` by the **same factor** (keeping global effective batch & optimization dynamics identical), increase eval batch size, tune `num_workers`/`pin_memory`/`prefetch_factor`, stage `.parquet` to `/content` SSD, and cap eval/save wall-time share to `<15%`.
  - **Pure-inference / precompute stages**: Do not reserve 40%+ empty VRAM for a training model that has not loaded yet — raise static serving VRAM to `0.85-0.90` (and raise hybrid SSM/Mamba state ratios if `#running-req` is capped while `#queue-req > 0`). Check serving logs for `#cached-token: 0` and sort/group requests by shared prompt prefix to unlock Radix/KV prefix caching; trim CUDA graph capture bounds to actual concurrency (`bs` / prompt len) instead of capturing unused shapes. Save/restart immediately while sunk cost is `<5m`.
- **Record self-calibrated baseline**: Measure steady `step/s` (or `tok/s`), VRAM/power, and remaining steps/items per stage; compute real task `ETA`, then update `colab-board progress`.

### Cadence 2 — Every `~10m` 4-Axis Diagnosis & Hot-Fix Patrol
Run telemetry probe as clean separate commands (on SSH `429`, check `ps aux | grep <sess>` to avoid killing an interactive user terminal, wait 5s, or use `colab-sync exec -s <owner>-<task> --timeout 45 -f probe.py` so upstream `colab exec` init-cell stalls cannot hang indefinitely), inspect **both logs and current stage source code**, and score 4 axes:

```bash
colab ssh -s <owner>-<task> -- bash -lc '
  echo "=== TIME ==="; date -u "+%Y-%m-%dT%H:%M:%SZ"
  echo "=== PROCS ==="; ps -eo pid,pcpu,pmem,etime,cmd --sort=-pcpu | head -n 8
  echo "=== GPU ==="; nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader
  echo "=== DISK ==="; df -h /content | tail -n 1
  echo "=== LOG FRESHNESS ==="; [ -f /content/run.log ] && stat -c "%Y %y %s bytes" /content/run.log || echo "NO_LOG"
  echo "=== LOG TAIL ==="; [ -f /content/run.log ] && tail -n 40 /content/run.log || true
  echo "=== ANOMALIES ==="; [ -f /content/run.log ] && grep -iE "nan|inf|traceback|out of memory|cuda error|killed|error|warning" /content/run.log | tail -n 12 || true
  echo "=== OOM DMESG ==="; dmesg -T 2>/dev/null | grep -iE "oom|killed process" | tail -n 5 || true
'
```

Run session and usage checks as separate single commands (avoid chaining `;` / `&&` onto `colab ssh`):

```bash
colab sessions
colab usage
```

1. **Throughput vs 5m Baseline**: Did `step/s` drop `>20%`, is GPU util/power oscillating, or is `>35%` VRAM idle with `>20m` remaining?
2. **Stage & Pipeline Flow**: Which stage is active? Did prior stage outputs validate (file count, schema, non-empty)? Is eval, metric computation, checkpointing, or synchronous upload taking `>15%` of wall time or blocking GPU compute?
3. **Metric & Optimization Trajectory**: Are `loss`, `grad_norm`, lr schedule, and eval/generation samples improving as expected? Separate **engineering bugs** (broken mask/label/padding/dtype/eval script -> fix in place) from **scientific/hyperparameter failures** (clean code, non-converging or regressing objective).
4. **Task ETA & `<24h` Continuity**: Recompute `pct` and `rem_min` to task completion against VM age (`<24h` hard cap) so long tasks checkpoint and continue cleanly across VM lifetimes — never abort a progressing task over CU spend. Update:
   ```bash
   colab-board progress <owner>-<task> --pct <0-100> --eta-min <rem_min> [--phase run|sync] [--stage "<stage>"]
   ```

**Mandatory Patrol Output & ROI Gate** (never end a patrol without an explicit decision):
`[Patrol HH:MM | <stage>] step=N/Total (+dN, S step/s vs B base) | metric=... | GPU=U% VRAM=X/Y GiB P=W | ETA=Mm (vm_age=Hh/24h) -> DECISION: KEEP | HOT_TUNE_RESUME | FIX_STAGE_BUG | STOP_OR_ESCALATE`
- Whenever an iso-semantics speedup or stage fix saves `> 3x` restart cost, save ckpt, kill only the inner PID, patch, and resume on the same VM.

## 3. Diagnosis & Intervention Matrix

| Diagnosis | Evidence | Autonomous Action (Keep Scarce GPU) | Boundary / Escalation |
| :--- | :--- | :--- | :--- |
| **Underutilized 80G+ GPU** (`VRAM <65%`, `#queue-req > 0` with capped concurrency, or `#cached-token: 0`) | `nvidia-smi`, `dt/step`, serving queue/prefix-cache & batch config | Training: save ckpt, scale `micro_batch`↑ + `grad_accum`↓ (same global batch), raise `num_workers`. Pure inference: raise static VRAM (`0.85-0.90`) + state-cache ratio, group requests by shared prefix, trim oversized CUDA graph bounds, resume | Only skip if `<15m` left (`saved < 3x restart`) |
| **Eval / save / sync bottleneck (`>15%` wall time)** | Timestamps around eval/save/upload in `run.log` | Subsample/shard intermediate eval, raise eval batch, switch uploads to async background, resume | Keep full eval for final checkpoint |
| **Throughput decay (`step/s` down `>20%`) or `GPU <30%`** | Growing step time, disk/FUSE I/O, host RAM swap | Check memory leaks/growing history lists, copy `.parquet` to `/content` SSD, fix bottleneck & resume | Inspect `dmesg`/CPU throttling |
| **Stage handoff bug / bad output / `Killed` / OOM** | Stage output files, traceback, `dmesg` | Push intact ckpt, fix stage script / lower `micro_batch` + raise `grad_accum` / enable grad ckpt, resume | Never `colab stop` on code/OOM faults |
| **Loss flatline / `NaN` / metric collapse** | 50 lines pre-fault, `grad_norm`, lr, data batch sample | First audit code (labels, masks, `bf16` vs `fp16`, lr warmup, eval bug) & fix bugs in place | If code is clean and hyperparams/method fail: save ckpt; run quick `L4`/subset ablations if open-ended, or pause & report if benchmark spec is fixed |
| **Task ETA exceeds `24h` VM cap (or account CU near `0`)** | `rem_min` vs VM age; `colab usage` | Tighten ckpt + remote sync cadence and split into resumable stages so the task finishes cleanly across sessions (never abandon a valid run over a per-task CU cap) | Warn user only if account balance is nearly empty (`colab usage`) |
| **Empty SSH / `429` / dropped WS / `404` preemption** | `colab sessions`, `colab usage` | Empty SSH/`429`: **unknown state, do NOT stop**, re-probe in 5s. `404`: `colab-board sync`, re-grab, resume from remote ckpt | Verify step/shard cursor on resume |
