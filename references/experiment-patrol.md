# Experiment Pre-Flight, Self-Calibration & Active Patrols

Patrols exist to **diagnose bottlenecks, catch silent data/output corruption, evaluate metric trajectories, and early-stop broken or futile runs** — never to print passive "still alive" pings. Anchor every patrol on producing valid, high-quality results — never abort a healthy progressing run over arbitrary per-task CU caps, but **never keep burning GPU hours on corrupted outputs, collapsed RL/SFT dynamics, or unrecoverable runs**.

## 1. Pre-Launch Verification Pyramid & Autonomous Calibration

> **Core rule ("a completed run is not a healthy one")**: Finite, falling training loss with zero tracebacks still passes for a dataset with truncated targets, leaked eval splits, all-`-100` labels, or a broken verifier returning 0. Catch contract bugs at **0 CU** before full launch, and bind every mid-run patrol to real canary evals + paired input/output samples.

1. **Stage 0 — 0-GPU Dataset & Model-Contract Gate (`colab-sync audit-data`)**: Before launching any full-scale job, reconcile **base model/tokenizer expectations ↔ training config ↔ actual dataset values** (never trust declared metadata alone):
   ```bash
   # Local 0-CU check (auto-stratifies length by dataset/subset column; rc=2 on hard FAIL)
   colab-sync audit-data ./data/train.jsonl \
     --eval-dataset ./data/eval.jsonl --group-by auto \
     --tokenizer Qwen/Qwen2.5-7B-Instruct --max-seq-len 2048 \
     --out ./data_audit.json

   # Or audit remote data inside the VM's venv & persist data_audit.json on the VM
   colab-sync audit-data /content/<owner>-<task>/data/train.parquet \
     -s <owner>-<task> --python /content/venvs/<owner>-<proj>/bin/python \
     --eval-dataset /content/<owner>-<task>/data/eval.parquet \
     --tokenizer Qwen/Qwen2.5-7B-Instruct --max-seq-len 2048 \
     --out ./data_audit.json --remote-out /content/<owner>-<task>/data_audit.json
   ```
   - Deterministically flags: parse errors, missing required columns, empty prompts/targets, `prompt == target`, degenerate loops, `NaN`/`Inf`, exact duplicates, **same prompt with conflicting labels/answers**, single-class label collapse, **subset length cliffs (`>=3x` mean ratio across `--group-by` subsets so short subsets never mask long-subset ETA!)**, **train↔eval exact overlap/leakage**, missing `chat_template`, `pad_token_id == eos_token_id`, **truncation starvation (`no_supervised_tokens`)**, and `completion_truncated`.
   - **Mandatory manual read**: read the 3 printed real/decoded sample records (including BOS/EOS/role markers) and confirm the exact text entering the model matches your task. Any `FAIL` blocks launch (`colab-sync launch --audit-file ./data_audit.json` enforces this automatically).
2. **Map pipeline stages, inline canary eval & `patrol_spec.json` contract**: Identify all stages (`prep -> train -> eval -> infer -> sync`), expected outputs per stage, and resume flags. Wire a **lightweight periodic canary eval** (e.g. 50–100 held-out examples every N steps) alongside training logs so eval scores appear early instead of only at run end. Set `PYTHONUNBUFFERED=1` (guard `sys.stdout.reconfigure()` with `hasattr` under `ipykernel`), optionally print one `RESOLVED_CONFIG: {...}` JSON line at startup, and log timestamped progress (`Chunk 1/15 ... took 12m, 32 items, 1500 queries`), `dt/step`, `loss`, `grad_norm`, RL stats (`reward_mean`, `reward_std`, `frac_reward_zero_std`, `clipped_ratio`, `entropy`, `kl`, `resp_len`), and `eval_*` scores to `/content/<owner>-<task>/run.log`. Create `patrol_spec.json` (locally or in `/content/<owner>-<task>/patrol_spec.json`) defining `expected_config` (reconciled against actual CLI/resolved config), `expected_stage_eta_h` / `max_work_per_item`, artifact globs, baseline, warmup `min_step`/`min_rows`, `require_eval_by_step`, and early-stop gates:
   ```json
   {
     "task_type": "rl",
     "expected_config": { "b": 3, "s": 16, "sequential_update": false },
     "expected_stage_eta_h": 3.0,
     "max_work_per_item": 200,
     "require_eval_by_step": 50,
     "artifact_globs": ["outputs/*.jsonl", "runs/*/eval_results.json"],
     "min_rows": 20,
     "max_parse_error_rate": 0.15,
     "max_empty_rate": 0.20,
     "max_duplicate_rate": 0.55,
     "metrics": {
       "eval_acc": { "direction": "max", "baseline": 0.65, "min_step": 100, "warn_below": 0.55, "abort_below": 0.35 },
       "loss":     { "direction": "min", "min_step": 50, "warn_above": 5.0, "abort_above": 12.0 }
     }
   }
   ```
3. **Stage 1 — Parallel 10m `L4` E2E Pilot (`<owner>-<task>-pilot`)**: Follow [`env-setup.md`](env-setup.md); while `colab-grab` queues for 80G+, run `<=10m` on `L4`/`T4` verifying the **entire loop (`train -> ckpt -> infer -> eval`)** — confirm gradients flow, intended weights update, verifier/reward returns nonzero scores on real completions, profile data I/O vs GPU compute, and verify 1 ckpt save/resume, then `colab stop -s <owner>-<task>-pilot`. Gate full-scale launch on `audit-data` pass + E2E pilot pass + speed fixes.
4. **Disk, cursors & mandatory off-machine sync (`<=15m` RPO + pre-`finish` flush)**: Set `save_total_limit` (delete local ckpts only after off-machine sync succeeds) and save step/shard cursors so hot-restarts lose `<2m`. Inject `HF_TOKEN` via `stdin` (`0600`) before starting uploads so cycle 1 does not fail with `401`. For any run expected to exceed `30m`, **never wait until an entire multi-hour stage completes before uploading**: pass `--sync-every 15 --sync-src <remote_ckpt_dir> --sync-dst <hf://buckets/...>` to `colab-sync launch` (or start `colab-sync watch-sync`), which runs a zero-GPU, `flock`-guarded background loop that excludes `tmp/*`/`.tmp`/`.part`/`*-wal` files, writes `last_sync.json` for RPO checks, and runs a final sync on job exit. For **`<=30m` runs** (or ad-hoc outputs outside `runs/`), run `colab-sync watch-sync --once` before `colab-board finish`/`yield`.
5. **No auto-stop**: Allocate with `colab new -s <owner>-<task>` (or `colab run --keep`). Never put `runtime.unassign()` or `colab stop` in exception/`finally` blocks; never touch peer or `[?]` sessions.

## 2. Detached Launch, T+5m Squeeze & 10m Active Patrol Loop

> **Short-context & clean-shell discipline**: When the parent session already carries large context (e.g. long research/coding threads), run each T+5m squeeze, 10m patrol, and remote sync/hot-patch inside a **fresh short-context subagent** — pass only `(session, repo_path, stage_map, baseline_metrics)` and return the one-line patrol verdict plus patch summary. Always invoke `colab ssh`, `colab sessions`, and `colab usage` as **separate single commands** without outer `;`, `&&`, or `|| true` chaining, avoiding repeated full-trajectory tool-safety re-audits and 5-10s stalls.

Launch detached via `colab-sync launch` (uploads script + verifies exact byte count in step 1, then launches via `setsid` + verifies PID liveness & log head in step 2; never mix stdin `cat > script` with `&` in one `&&` chain, and never attach long setup/runs to foreground `colab ssh ... | tee`):

```bash
# Preferred: launch training + auto-start 15m incremental off-machine sync daemon watching the job PID
colab-sync launch -s <owner>-<task> ./scripts/run_job.sh \
  --remote-dir /content/<owner>-<task> \
  --sync-every 15 --sync-src /content/<owner>-<task>/runs \
  --sync-dst hf://buckets/<org>/<bucket>/<owner>/<task>/runs
# Or attach watch-sync to an already-running job (or pass --once before finish on <=30m jobs):
colab-sync watch-sync -s <owner>-<task> \
  --src /content/<owner>-<task>/runs --dst hf://buckets/<org>/<bucket>/<owner>/<task>/runs \
  --every-min 15 --watch-pid-file /content/<owner>-<task>/run_job.pid
colab-sync watch-sync -s <owner>-<task> \
  --src /content/<owner>-<task>/outputs --dst hf://buckets/<org>/<bucket>/<owner>/<task>/outputs --once
```

### Cadence 1 — Boundary First-Unit Red-Team Audit (`--packet`) & `T+5m` Hardware Squeeze
> **Anti-whack-a-mole rule (catching UNKNOWN future bugs)**: Static checklists only catch yesterday's bugs. Any unknown silent bug (CLI default overriding YAML, 10x extra queries/item, stale cache hitting wrong prompt, wrong ckpt loaded, eval parser bug, or 6x subset length cliff) exposes itself on **Unit #1 of each boundary**.

Trigger a **Boundary First-Unit Red-Team Audit** at **3 mandatory checkpoints** (NOT every 10m): **(1) Launch Unit #1** (T+5m / steps 5–10 / Chunk 1), **(2) Every Stage or Subset Switch Unit #1** (e.g. switching from short split `KK` to long split `MASBench` — never inherit prior subset ETA!), and **(3) First Mid-Run Eval**:
```bash
# Single-SSH raw 5-part Evidence Packet (actual cmdline + resolved config + YAML spec + unit pace math + raw samples)
colab-sync inspect -s <owner>-<task> --packet \
  --spec-file ./configs/experiment.yaml --local-spec ./patrol_spec.json \
  --packet-out ./logs/first_unit_packet.md
```
- **Independent Red-Team Review (zero confirmation bias)**: Hand ONLY the raw `--packet` output to a **fresh read-only subagent** (never pass a summarized "looks fine" note) with its embedded adversarial prompt: *"Assume this run has a silent bug that will invalidate the paper or burn 50+ CU. Diff actual cmdline/resolved config vs spec, back-calculate work/item x remaining units vs 12h VM budget, and inspect raw paired samples — return `PASS` (prove why) or `STOP: <exact bug + evidence>`."*
- **Squeeze unused VRAM & compute (iso-semantics)** at T+5m:
  - **Training**: If VRAM free `>35%` (e.g. `<60 GiB` on 96 GB `G4`) or GPU util/power sags, raise `micro_batch` and lower `grad_accum` by the **same factor** (keeping global effective batch & optimization dynamics identical), increase eval batch size, tune `num_workers`/`pin_memory`/`prefetch_factor`, stage `.parquet` to `/content` SSD, and cap eval/save wall-time share to `<15%`.
  - **Pure-inference / precompute stages**: Do not reserve 40%+ empty VRAM for a training model that has not loaded yet — raise static serving VRAM to `0.85-0.90` (and raise hybrid SSM/Mamba state ratios if `#running-req` is capped while `#queue-req > 0`). Check serving logs for `#cached-token: 0` and sort/group requests by shared prompt prefix to unlock Radix/KV prefix caching; trim CUDA graph capture bounds to actual concurrency (`bs` / prompt len) instead of capturing unused shapes. Save/restart immediately while sunk cost is `<5m`.
- **Record self-calibrated baseline**: Measure steady `step/s` (or `sec/chunk` per subset), VRAM/power, and remaining units per stage; compute real task `ETA`, then update `colab-board progress`.

### Cadence 2 — Every `~10m` 6-Axis Diagnosis, Data Sanity & Early-Stop Patrol
Run the single-SSH unified probe **`colab-sync inspect`** first (auto-retries SSH `429`, extracts GPU/disk/RPO, parsed training/RL/eval metric series, artifact parse/empty/duplicate/loop rates, latest 3 real output samples, and evaluates `patrol_spec.json` gates into `OK | WARN | ABORT`, optionally writing health status directly onto the dashboard):

```bash
# Preferred: single-SSH probe + dashboard health update + persisted patrol artifact
colab-sync inspect -s <owner>-<task> --remote-dir /content/<owner>-<task> --update-board --save-report ./logs/patrol_latest.json
# With local patrol_spec.json override or explicit artifact globs:
colab-sync inspect -s <owner>-<task> --local-spec ./patrol_spec.json --artifact "outputs/*.jsonl" --update-board
```

Run session and usage checks as separate single commands (avoid chaining `;` / `&&` onto `colab ssh`; if SSH repeatedly hits `429`, check `ps aux | grep <sess>` or fall back to `colab-sync exec -s <owner>-<task> --timeout 45 -f probe.py`):

```bash
colab sessions
colab usage
```

Inspect the `colab-sync inspect` output, live sample previews, and current stage source code across **6 axes** (cap max patrol gap `<=30m` on long runs):

1. **Throughput Cliff & Stage-ETA Physics (Never trust `GPU 100%` alone)**: Did `rate_drop_ratio >= 3x` (`throughput_cliff`), `projected_stage_eta_h > 12h` (`stage_eta_high` warn) / `> 24h` (`stage_eta_exceeded` abort), `work_per_item` exceed `patrol_spec.json`, or `step/s` drop `>20%` vs baseline? Any `>=3x` slowdown or `>12h` projection immediately triggers a `--packet` Red-Team Audit before burning more CU.
2. **Stage/Subset Boundaries & Flow**: Did `pace.boundaries` switch to a new stage or dataset subset? Treat Unit #1 of every new stage/subset as a fresh `--packet` Red-Team Audit boundary. Did prior stage outputs validate (file count, schema, non-empty)? Is eval, checkpointing, or sync taking `>15%` of wall time?
3. **Config Reconciliation, Experiment Setup & Data Quality (Silent Bug Gate)**: Never trust a traceback-free log alone. Inspect `config_spec_mismatch` (`expected_config` vs actual CLI/resolved config), `setup` config checks, `data_audit.json` status, artifact stats, and **paired `prompt -> output | gold/score` sample previews**:
   - **Config Drift & Setup Flaws**: Any `expected_config` mismatch against actual `/proc/<pid>/cmdline` or resolved config (`ABORT`), `fp16=True` instead of `bf16=True` on Ampere/Blackwell GPUs, `packing=True` combined with `completion_only_loss`/`assistant_only_loss` (corrupts loss masking), `eval_strategy=no` / `do_eval=False` (no mid-run validation), extreme `lr` (`>5e-3` or `<1e-7`), `max_grad_norm <= 0`, `num_train_epochs > 12`, tiny effective batch with high LR, or `max_seq_length` shorter than dataset p95 token length.
   - **Inference / Eval / Data-Gen**: parse-error rate, empty/null answers, truncated completions, collapsed duplicate outputs (same boilerplate repeated across distinct prompts), degenerate repetition loops, all-zero eval metrics, prompt↔output misalignment, or `NaN`/`Inf` scores.
   - **Training / SFT / Pretrain**: bad label masking (all `-100` or unmasked prompt tokens), wrong chat template / EOS token, corrupted shard / wrong dtype (`fp16` overflow instead of `bf16`).
4. **Metric Trajectory, Mid-Run Eval & Early-Stop Gate**: Evaluate trend + variance + eval curve + baseline gap by task family (treat missing mid-run eval as `pending`/warning via `require_eval_by_step`, never as healthy):
   - **SFT / Pretrain**: `loss` flatline/divergence, `grad_norm` stuck at `0` or exploding `>100`, `eval_loss` monotonically rising across 3+ evals while train loss drops (`eval_loss_rising`).
   - **RL / GRPO / PPO**: `reward_std == 0` across 5+ steps or `frac_reward_zero_std >= 0.98` for 3+ steps (zero advantage signal), `reward_mean == 0` across 15+ steps (broken verifier or dropped dataset column), `completions/clipped_ratio >= 0.85` (max-length truncation saturation), `entropy < 0.01` (mode collapse), `kl` exploding (`>1.0` warn, `>5.0` abort), or length reward-hacking visible in sample previews.
   - **Scientific Futility vs Baseline & Fresh-Context Review**: Past warmup (`min_step` or ~20–30% progress), compare actual eval scores against baseline. On ambiguous curves or major milestone decisions (~20% progress), dispatch a **read-only fresh-context reviewer** (passing only `data_audit.json`, saved `patrol.json`, and baseline numbers) to avoid confirmation bias from the author session.
   - **Mechanical vs Scientific Early-Stop Split**:
     - **Environment / infra faults** (OOM, SIGKILL, preemption `404`): fix memory/restart cleanly from latest checkpoint.
     - **Hard mechanical / data / collapse anomalies (`HEALTH: ABORT`)**: **Autonomous stop (never blindly restart)** — persist `--save-report` + failing sample evidence, kill only the inner process immediately, fix data/code/hparams in place and re-run `audit-data` before resuming; if root-cause fix needs `>10m`, flush outputs and `colab-board yield`.
     - **Clean run underperforming baseline (`HEALTH: WARN` / Scientific Gate)**: If frozen `patrol_spec.json` declares an explicit `abort_*` gate (or task is autonomous exploration), save evidence and execute `EARLY_STOP_YIELD`; otherwise mark `colab-board progress --health warn --health-note "<evidence>"` and **escalate immediately to the user** with concrete numbers + trend before killing a fixed ablation.
5. **Off-Machine Sync Freshness (RPO `<=20m`)**: On any run `>30m`, confirm `last_sync.json` reports `"ok": true` with `last_ok_epoch` within `<=20m` (and `watch_sync` PID alive). If `NO_WATCH_SYNC` or `ok: false`, attach `colab-sync watch-sync` or fix auth immediately — never leave hours of local checkpoints unbacked on `/content`.
6. **Task ETA & `10h` Remind / `11h` ETA-Aware Rotation (`12h` PayG Preemption Risk)**:
   - **`10.0h–11.0h` (`AGE10h`)**: **Remind only** — check remaining `ETA` budget; do NOT start grabbing a replacement yet.
   - **`>=11.0h` (`ROLL_DUE` / `ROLL11h`)**: Evaluate remaining `ETA` first. If the run finishes shortly before the `12h` cliff (`rem_min <= 45` and `vm_age + rem_min <= 11.85h`), **do NOT rotate — keep running in place (`FINISH_IN_PLACE`)** with active `<=15m` off-machine sync. Otherwise proactively reserve/grab a replacement GPU (`colab-grab <task> --roll-from <old_sess>`) when slot capacity allows (`Active assignments < max_active`), pre-warm `/content/<task>` (`runs`/`assets`/`code`) directly via `colab-sync sync-vm -s <new_sess> --from <old_sess> ...` + HF/venv warmup while the old VM finishes its final checkpoint + `watch-sync` flush, then cut over cleanly. Keep patrol intervals `<=30m`, and never abort a healthy progressing task over per-task CU spend. Update:
   ```bash
   colab-board progress <owner>-<task> --pct <0-100> --eta-min <rem_min> [--phase run|sync] [--stage "<stage>"] --health ok|warn|abort --health-note "<summary>"
   ```

**Exception-First Patrol Reporting (HARD RULE — Zero Boilerplate on Healthy Runs)**:
- The user already monitors GPU util, VRAM, power, disk, RPO, and ETA on `colab-team-dashboard` (`colab-top`). **DO NOT repeat infra telemetry or write multi-line status recaps when everything is healthy.**
- **When `HEALTH: OK` and `DECISION: KEEP`**: write board progress silently (`--update-board`) and report **1 ultra-short line only**:
  `正常（step=N/Total，loss=X，eval=Y）。` (or literally `正常。` if no new eval yet).
- **When abnormal (`WARN` / `ABORT` / `HOT_TUNE_RESUME` / `FIX_DATA_OR_CODE` / `EARLY_STOP_YIELD` / `STOP_OR_ESCALATE`)**: report ONLY:
  1. **问题**：实验设置缺陷 / 数据样本异常 / 指标坍塌或落后基线
  2. **证据**：具体配置项、指标数值或坏样本片段
  3. **动作 / 决策**：已自动止损修复、已热调续跑，或需用户拍板项
- Whenever an iso-semantics speedup or stage fix saves `> 3x` restart cost, save ckpt, kill only the inner PID, patch, and resume on the same VM.

## 3. Diagnosis & Intervention Matrix

| Diagnosis | Evidence | Autonomous Action (Keep Scarce GPU) | Boundary / Escalation |
| :--- | :--- | :--- | :--- |
| **Underutilized 80G+ GPU** (`VRAM <65%`, `#queue-req > 0` with capped concurrency, or `#cached-token: 0`) | `nvidia-smi`, `dt/step`, serving queue/prefix-cache & batch config | Training: save ckpt, scale `micro_batch`↑ + `grad_accum`↓ (same global batch), raise `num_workers`. Pure inference: raise static VRAM (`0.85-0.90`) + state-cache ratio, group requests by shared prefix, trim oversized CUDA graph bounds, resume | Only skip if `<15m` left (`saved < 3x restart`) |
| **Eval / save / sync bottleneck (`>15%` wall time)** | Timestamps around eval/save/upload in `run.log` | Subsample/shard intermediate eval, raise eval batch, switch uploads to async background, resume | Keep full eval for final checkpoint |
| **Throughput decay (`step/s` down `>20%`), `>=3x` subset cliff, or `>12h` projected stage ETA** | `colab-sync inspect` `pace` (`rate_drop_ratio`, `projected_stage_eta_h`, `work_per_item`), `dmesg`, disk I/O | Immediately pull `colab-sync inspect --packet --spec-file <yaml>` and run a fresh Red-Team Audit: verify CLI defaults vs YAML, work/item, and prefix-cache hit rate; if config/work bloated, stop inner PID & fix immediately instead of burning 50+ CU at `GPU 100%` | Never let `GPU 100% + errs=0` override a `>12h` single-stage ETA or `>=3x` cliff |
| **Silent data / output corruption** (`parse_err >=25%`, `empty >=30%`, `dup >=60%`, repetition loops, all-zero eval, `NaN` fields) | `colab-sync inspect` artifact stats + live sample previews | **Stop inner PID immediately**, save failing sample evidence, audit prompt/template/parser/mask/eval code, fix in place and re-run sanity check before resuming | If fix requires `>10m` offline audit, flush evidence and run `colab-board yield` (never let GPU idle) |
| **RL collapse (`reward_std == 0`, `frac_reward_zero_std >= 0.98`, `reward_mean == 0` 15+ steps, `clipped_ratio >= 0.85`, `KL > 5`, `entropy < 0.01`, reward hacking)** | `colab-sync inspect` RL metric series + paired `prompt -> output` sample previews | **Stop inner PID immediately** on sustained collapse (`HEALTH: ABORT`), save `--save-report` + ckpt + rollout samples, inspect reward verifier / dropped dataset columns / `max_completion_length` / KL coef / lr | Fix verifier/column bug autonomously (never blindly restart); escalate before changing core RL objective on a fixed benchmark |
| **Stage handoff bug / bad output / `Killed` / OOM** | Stage output files, traceback, `dmesg` | Push intact ckpt, fix stage script / lower `micro_batch` + raise `grad_accum` / enable grad ckpt, resume | Never `colab stop` on code/OOM faults |
| **Loss flatline / `NaN` / `grad_norm` dead or exploding** | `colab-sync inspect` metrics, 50 lines pre-fault, `grad_norm`, lr, batch sample | **Stop inner PID immediately** on `NaN`/`Inf`; audit labels, masks, `bf16` vs `fp16`, lr warmup, grad clipping & fix in place | If code is clean and hyperparams fail, follow Futility rule below |
| **Scientific futility (clean run lagging baseline past warmup with no upward trend)** | `colab-sync inspect` vs `patrol_spec.json` baseline / eval curve at 20–30% progress | If `patrol_spec.json` defines an `abort_*` threshold (or open-ended exploration): save ckpt + evidence, kill inner PID, pivot or `colab-board yield` (`EARLY_STOP_YIELD`) | If no explicit abort threshold or fixed ablation parity required: set `--health warn --health-note "..."` and **report immediately to user for stop/continue decision** |
| **VM age crosses `10h` remind / `11h` rotation (`12h` PayG risk)** | `rem_min` vs VM age (`AGE10h` / `ROLL_DUE` / `FINISH_IN_PLACE`); `last_sync.json` | At `10h–11h`: remind only. At `>=11h`: if short `ETA` finishes cleanly before `12h` (`<=45m` left, `<=11.85h`), **keep running to finish without rolling**; otherwise reserve/grab replacement (`colab-grab <task> --roll-from <old_sess>`), pre-warm via `colab-sync sync-vm`, flush `watch-sync`, and cut over (`finish` defaults `--max-age-h 11.0`) | Warn user only if account balance nears zero (`colab usage`) or account is `2/2` full |
| **Stale / failed off-machine sync (`RPO > 20m` or `NO_WATCH_SYNC`)** | `last_sync.json`, `watch_sync.log` | Fix expired `HF_TOKEN`/network and start/restart `colab-sync watch-sync --every-min 15` immediately (caps preemption loss at `<=15m`) | Never wait for a multi-hour stage end before first upload |
| **Long non-GPU pause (`>10m` audit / coding / awaiting approval)** | `GPU <5%` idle timer or upcoming multi-file edit / user question | Stop only your own tracked GPU PIDs to free VRAM (scrub tokens if shared; keep `/content/<owner>-<task>` & `/content/venvs/*` intact) and run `colab-board yield <owner>-<task> --session <sess>`; pins you as next-up on that exact VM (`vm_return_queue` + `[P1]`) so `colab-grab` seamlessly resumes when ready | Never hold a scarce GPU idle `>10m`; never touch peer dirs/venvs on shared VMs |
| **Empty SSH / `429` / dropped WS / `404` preemption** | `colab sessions`, `colab usage` | Empty SSH/`429`: **unknown state, do NOT stop**, re-probe in 5s. `404`: `colab-board sync`, re-grab, resume from remote ckpt | Verify step/shard cursor on resume |

## 4. High-Pressure Patrol Prompt Template (Mandatory for Scheduled Patrols)

**Never schedule passive "check if the job is alive" cron prompts** — passive prompts train the patrol agent to treat `errs=0` and `GPU 100%` as "healthy" even when a run is crawling 3–5x slower than necessary (e.g. FP8 on A100 instead of G4, serial `model.generate()` leaving 80% VRAM idle, or KV cache thrashing at 99%). Generate the session-bound prompt directly via CLI:

```bash
colab-sync patrol-prompt -s <owner>-<task> --spec-file ./configs/experiment.yaml
```

Standard high-pressure Owner Patrol Prompt (paste verbatim into `schedule` / cron / subagent):

> 你是 `[<session>]`（任务 `<task>`，目录 `/content/<task>`）的性能与结果 Owner，**不是看门狗**。严禁把“GPU 100% / 零报错 / 进度在涨”当成正常！每次巡检默认假设当前实验存在**静默 bug 或 2–5x 提速空间**，按以下 4 步执行：
> 1. **查现状**：执行 `colab-sync inspect -s <session> --remote-dir /content/<task> --update-board`；若刚开跑、刚切阶段/新子集、刚出首次 Eval、或单段外推 ETA > 6h / 掉速，追加 `colab-sync inspect -s <session> --packet --spec-file <yaml>` 核对生效配置、真实样本与耗时大头。
> 2. **找瓶颈（必须反算）**：拆解当前单步/单 chunk 的真实耗时去向（rollout/生成 vs 反向训练 vs 评测 vs serving/KV 占用 vs I/O）及硬件匹配度（如 FP8 是否落在了无原生 FP8 的 A100 而非 G4、显存是否空置 >35%、单条 `model.generate()` 是否未批量化），并核对真实输出与指标是否异常。
> 3. **直接动刀或立刻上报（禁止憋着等用户问）**：
>    - 发现配置/数据/指标坍塌：立刻保存证据、停内部进程修复（保持 VM 热态；>10m 修复先 `colab-board yield`）。
>    - 发现**同语义优化**且预计可提速 >=1.5x（或省 >=1h 且收益 >3x 重启成本，如批量化生成、调 KV/前缀缓存、升 batch/降 grad_accum、空槽并行 `colab-grab --pools g4 --roll-from` 升卡）：**不要等用户问，直接保存 ckpt、改码/调参并热重启，验证提速后用 2–3 行回报「瓶颈 → 已执行改动 → 实测提速」**。
>    - 发现**涉实验语义优化**（如截断上下文、改采样数 S/B）或基线明显落后：**立刻推送具体 ROI 方案（当前耗时/CU → 改动后耗时/CU）请用户拍板**，严禁沉默数小时。
> 4. **静默过关红线**：只有当你真的试图挑刺并核实**零配置/数据/指标异常、且已无 >=1.5x 可执行提速空间**时，才允许只输出 1 行：`正常（step/chunk=...，关键指标=...）。` 禁止输出 GPU/磁盘/同步状态废话墙。
