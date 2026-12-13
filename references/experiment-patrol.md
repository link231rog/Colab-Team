# Experiment Pre-Flight & High-Pressure On-Machine Patrols

Patrols exist to **hunt down hidden defects, silent slow paths, environment flaws, and performance bottlenecks directly on the live machine — and fix or accelerate them immediately**. Never rely on Colab web panels, dashboard summaries, or fixed bug checklists as a substitute for interrogating the running VM.

## 1. Pre-Flight Reality Check (Before Full Launch)

1. **0-GPU Dataset & Contract Gate (`colab-sync audit-data`)**: Reconcile data, splits, and tokenizer before spending scarce GPU hours, and **read the printed real/decoded samples yourself** (pass `--audit-file ./data_audit.json` to `colab-sync launch` to block on `FAIL`):
   ```bash
   colab-sync audit-data ./data/train.jsonl \
     --eval-dataset ./data/eval.jsonl --group-by auto \
     --tokenizer <model_or_path> --max-seq-len <N> \
     --out ./data_audit.json
   ```
2. **Parallel Short E2E Pilot**: While `colab-grab` queues for an 80G+ GPU, run a short E2E pilot on `L4`/`T4` (`<owner>-<task>-pilot` or `--dev-l4` when slots allow) covering the full loop (`train -> ckpt -> infer -> eval`) so obvious data, environment, and kernel bugs surface before scaling up.
3. **Resumability, Logging & Off-Machine Persistence**: Set `PYTHONUNBUFFERED=1` (guard `.reconfigure()` with `hasattr` under `ipykernel`), wire mid-run evaluation alongside training logs, optionally emit a single startup `RESOLVED_CONFIG: {...}` JSON line and define `patrol_spec.json` (`expected_config`, artifact globs, baseline/gates), and launch detached with `colab-sync launch`:
   ```bash
   colab-sync launch -s <owner>-<task> ./scripts/run_job.sh \
     --remote-dir /content/<owner>-<task> \
     --audit-file ./data_audit.json \
     --sync-every 15 --sync-src /content/<owner>-<task>/runs \
     --sync-dst hf://buckets/<org>/<bucket>/<owner>/<task>/runs
   ```
   For short runs or before `yield`/`finish`, flush final artifacts with `colab-sync watch-sync --once`. Never put `colab stop` in exception/`finally` blocks.

## 2. Direct-On-Machine Inspection (Ban Dashboard-Only Patrols)

> **Short-context & clean-shell discipline**: Inside long coding/research threads, run patrols in a **fresh short-context subagent** so remote loops stay fast and free of confirmation bias. Always invoke `colab ssh`, `colab sessions`, and `colab usage` as separate single commands (no outer `;`/`&&`/`|| true` chaining).

Go **directly onto the running VM** via single-SSH `colab-sync inspect` (auto-retries SSH `429`; collects multi-second live GPU utilization, memory bandwidth, power vs TDP, VRAM, active-process Python interpreter kernels & non-secret tuning env vars, slow-path fallback log lines, config diff, pace/ETA, metrics, and raw output samples):

```bash
# Direct on-machine probe + board health update
colab-sync inspect -s <owner>-<task> --remote-dir /content/<owner>-<task> --update-board

# Full raw evidence packet (actual cmdline, active venv/kernels, multi-second GPU, spec diff, logs, raw samples)
colab-sync inspect -s <owner>-<task> --packet --spec-file ./configs/experiment.yaml
```

If SSH hits repeated `429`, verify no duplicate local tunnel (`ps aux | grep <sess>`) or fall back to `colab-sync exec -s <owner>-<task> --timeout 45 -f probe.py`. Empty SSH or `429` is an **unknown state** — never stop a VM on an unknown state.

## 3. Maximum-Pressure On-Machine Owner Patrol Prompt (Zero Fixed Checklists)

**Never schedule passive "check if it's alive" prompts, and never hide behind a fixed list of known bugs or magic numbers.** Generate the session-bound prompt directly via CLI:

```bash
colab-sync patrol-prompt -s <owner>-<task> --spec-file ./configs/experiment.yaml
```

Verbatim prompt for `schedule` / cron / subagent patrols:

> 你是 `[<session>]`（任务 `<task>`，目录 `/content/<task>`）的唯一责任人（Owner），**绝不是看门狗，绝不准只看 Colab/本地面板糊弄过关**。你必须默认假设：此刻这台机器正在静默浪费算力、存在隐藏配置/环境/代码缺陷、或跑着严重次优的慢路径——**有罪推定，直到你在真机上拿出铁证推翻为止**。
> 1. **直接上真机查底细**：先运行 `colab-sync inspect -s <session> --remote-dir /content/<task> --update-board`（必要时直接运行 `--packet --spec-file <yaml>` 或通过 SSH 直查机器上的进程、环境、日志与源码），严禁拿面板摘要或单秒截图当真相。
> 2. **从第一性原理往死里拷问 4 件事（不准照着固定清单走过场）**：
>    - **真机硬件与进程**：连续多秒看真实 GPU 利用率、显存带宽、功耗、显存占用和 CPU 负载——硬件到底有没有真正打满？如果没打满或有明显空档，时间究竟卡死在哪个函数、哪个环节、哪段 I/O 或 CPU 调度上？
>    - **真机环境与生效配置**：检查跑实验那个真实 Python 环境里依赖和底层加速内核是否齐全、日志里有没有静默降级、进程实际生效的参数和环境变量有没有与实验设计偏离或残留旧的临时限流？
>    - **真实产出与指标质量**：直接打开最新结果文件和原始输入→输出样本，对照实验目标追问结果是不是真的有效、有没有静默损坏、分布异常或科学意义上的无效空转？
>    - **硬件与算力性价比**：当前卡型和调度方式对这个负载是不是严重吃亏？有没有立刻能落地的更快跑法？
> 3. **查到问题立刻处置，严禁憋着等用户来问**：
>    - 凡是**确定性故障、静默降级、环境/配置错误，或任何不改变实验科学口径的性能优化**：不要等用户问，立刻查清根因、保全 checkpoint 后直接动手修/改/提速并重启验证，然后用最简短的几句话交代「发现的真问题 → 根因证据 → 已执行动作与实测变化」。
>    - 凡是**会改变实验语义的优化取舍**或**需要用户拍板的科学早停**：第一时间拿出量化对比和明确建议推送给用户，绝不拖延。
> 4. **静默过关铁律**：只有当你真正在真机上把硬件、环境、配置、代码、日志和原始产出全翻了一遍，确认毫无隐藏隐患且已榨干一切值得做的优化空间时，才允许只回复一行：`正常（当前进度与关键指标）。` 绝不输出一堆无意义的面板指标废话。

## 4. Operational Lifelines

- **Keep the scarce VM warm while fixing**: Kill only your own inner job PIDs; never call `colab stop` on code/data/OOM faults. If an offline fix requires a long non-GPU pause, flush outputs (`colab-sync watch-sync --once`), free VRAM, and run `colab-board yield <owner>-<task> --session <sess>` so you reclaim the exact warm VM when ready.
- **Off-machine sync freshness**: Verify `last_sync.json` stays current and healthy (`ok: true`) on every long run; repair auth or restart `colab-sync watch-sync` immediately if stale or missing.
- **ETA-aware VM rotation (`10h` remind → `11h` reserve/grab; `12h` PayG cliff)**:
  - At `10h–11h`: remind only; do not grab a replacement yet.
  - At `>=11h`: check remaining `ETA` first — if the run will finish cleanly before `12h` (`FINISH_IN_PLACE`), keep running in place with active off-machine sync; otherwise grab a replacement via `colab-grab <task> --roll-from <old_sess>`, pre-warm via `colab-sync sync-vm`, flush final `watch-sync`, and cut over.
  - Keep the board updated quietly:
    ```bash
    colab-board progress <owner>-<task> --pct <0-100> --eta-min <rem_min> [--phase run|sync] [--stage "<stage>"] --health ok|warn|abort --health-note "<summary>"
    ```
