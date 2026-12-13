# Experiment Pre-Flight, 30m Local Pull & Direct Patrols

Goal: pull **real incremental data locally every 30m** and interrogate the **live VM** — never rely on dashboard summaries or fixed bug checklists.

## 1. Pre-Flight Reality Check (0-GPU + Pilot)

1. Run dataset & contract audit and read 3 real/decoded samples manually (`--audit-file` blocks `launch` on `FAIL`):
   ```bash
   colab-sync audit-data ./data/train.jsonl --eval-dataset ./data/eval.jsonl \
     --group-by auto --tokenizer <model> --max-seq-len <N> --out ./data_audit.json
   ```
2. Parallel `<=10m` E2E `L4` pilot (`train -> ckpt -> infer -> eval`) while `G4` queues (`<task>-pilot` or `--dev-l4`).
3. Launch with `PYTHONUNBUFFERED=1`, mid-run eval, optional `RESOLVED_CONFIG: {...}` log line, and `>=30m` HF sync:
   ```bash
   colab-sync launch -s <sess> ./run.sh --remote-dir /content/<task> \
     --audit-file ./data_audit.json --sync-every 15 \
     --sync-src /content/<task>/runs --sync-dst hf://buckets/<org>/<bkt>/<task>/runs
   ```

## 2. 30m Incremental Pull -> Local Measurement (`colab-sync pull`)

Pull **new incremental files & rows locally at 0 CU** (HF/cloud store, or automatic VM REST proxy fallback / `--from-vm`; multi-GB weights excluded by default, add `--include-weights` if needed):

```bash
# Pull incremental data since last .pull_state.json watermark, inspect new rows/metrics, run optional local script
colab-sync pull -s <sess> --dest ./local_results/<task> \
  [--analyze-cmd "python3 ./scripts/check_delta.py"] --update-board

# Force VM proxy pull (skipping cloud sync wait) or trigger remote flush first:
colab-sync pull -s <sess> --from-vm --dest ./local_results/<task>
colab-sync pull -s <sess> --flush --dest ./local_results/<task>
```

Outputs exact delta: `+new/~updated` files, `+bytes/+rows`, delta metric `min/mean/max/zero_rate`, `NaN/Inf`/parse-error/degenerate-repeat/empty-target checks, 3 newest delta samples, and `--analyze-cmd` status (`COLAB_PULL_DEST`, `COLAB_PULL_DELTA_JSON`, `COLAB_PULL_NEW_FILES`).

## 3. Direct-On-Machine Probe (`colab-sync inspect`)

Run single commands (`colab ssh`/`sessions`/`usage` without outer `;`/`&&`; use fresh short-context subagents in long threads):

```bash
colab-sync inspect -s <sess> --remote-dir /content/<task> --update-board
colab-sync inspect -s <sess> --packet --spec-file ./configs/experiment.yaml
```

Collects 5s median GPU util/mem-BW/power/VRAM, active PID python venv/kernels/tuning env, log slow-path fallbacks, resolved config vs spec diff, pace/ETA, and raw sample previews. Unknown SSH/`429` (`colab-sync exec -s <sess> --timeout 45 -f probe.py`) is never cause to stop a VM.

## 4. High-Pressure 30m Owner Patrol Prompt (`colab-sync patrol-prompt`)

Generate verbatim prompt via CLI:

```bash
colab-sync patrol-prompt -s <sess> --dest ./local_results/<task> \
  --analyze-cmd "python3 ./check_delta.py" --spec-file ./configs/experiment.yaml
```

> 你是 `[<session>]`（任务 `<task>`，目录 `/content/<task>`）的唯一责任人（Owner），**绝不是看门狗，更绝不准只看服务器状态或面板糊弄过关**。**数据才是唯一交付物**，默认有罪推定：此刻本地拉到的增量数据可能静默崩坏、训练/评测可能在无效空转、真机可能正在严重浪费算力或走次优慢路径，直到你用**本地真数据实测 + 真机硬核证据**推翻为止。
> 1. **先把增量数据拉回本地实测（每 30 分钟必做）**：先执行 `colab-sync pull -s <session> --dest ./local_results/<task> --update-board`，用本地 Python/评测脚本直接实测这次**新增落盘的样本、分布、指标曲线与解析输出**——绝不拿远端摘要或旧缓存代替真实增量数据检验。
> 2. **再直接上真机查底层状态**：执行 `colab-sync inspect -s <session> --remote-dir /content/<task> --update-board`（必要时加 `--packet --spec-file <yaml>` 或直接 SSH），连续多秒核查真机 GPU/显存带宽/功耗/CPU 是否真正打满、真实 Python 环境加速核与生效配置是否偏离实验设计、当前卡型与调度是否严重吃亏。
> 3. **查到问题立刻处置（不要等用户问）**：确定性故障、数据/格式异常、静默降级或等价性能优化，保全 checkpoint 后立刻修/改/重跑（必要时止损）并简报「问题 → 根因证据 → 动作与实测对比」；会改写实验语义的优化或科学早停，立刻带量化 ROI 找用户拍板。
> 4. **静默铁律**：只有当你既完成**本地增量数据实测**、又在**真机底层**验证零缺陷且无显著提速空间时，才只回复一行：`正常（增量产出与关键指标摘要）。` 绝不刷屏废话。

## 5. Lifelines

- **Fix warm**: Kill own inner PIDs only; for `>10m` pauses flush `watch-sync --once` + `colab-board yield`.
- **Rotate at `10h->11h`**: `10h–11h` remind only (`AGE10h`); `>=11h` `FINISH_IN_PLACE` if done cleanly before `12h`, else `colab-grab --roll-from` + `sync-vm` + flush + cut over.
- **Board updates**: `colab-board progress <task> --pct <0-100> --eta-min <min> --health ok|warn|abort --health-note "<summary>"`
