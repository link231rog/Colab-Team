# Experiment Pre-Flight & Periodic Patrols

Keep scarce GPUs alive during faults: validate before launch, patrol every ~10m, fix processes in place, and stop only after off-machine outputs verify or user confirms.

## 1. Pre-Launch Checklist

1. **Unbuffered log**: Set `PYTHONUNBUFFERED=1`; write timestamped steps/metrics to `/content/run.log`. Under `colab run`/`exec`, guard `sys.stdout.reconfigure()` with `hasattr(sys.stdout, "reconfigure")`, or run `python3 -u` via `colab ssh`.
2. **Parallel 10m `L4` pilot (`<owner>-<task>-pilot`)**: Follow [`env-setup.md`](env-setup.md); while `colab-grab` queues for 80G+, run `<=10m` on `L4`/`T4` to catch bad data shards/shapes, profile step time (FUSE I/O vs GPU compute, `num_workers`, `.parquet` on `/content` SSD, `bf16`/`torch.compile`), and verify 1 eval + ckpt save/resume, then `colab stop -s <owner>-<task>-pilot`. Launch full-scale runs only after pilot passes and speed fixes land.
3. **Disk & cursors**: Cap `save_total_limit` (prune local checkpoints only after remote upload succeeds) and persist step/shard cursors.
4. **No auto-stop**: Allocate with `colab new -s <owner>-<task>` (or `colab run --keep`). Never call `runtime.unassign()` or `colab stop` in exception/`finally` blocks. Never touch peer or `[?]` sessions.

## 2. Detached Launch & 10m Patrol

Run long jobs detached (`nohup`/`tmux`) over `colab ssh` (proxy token expires at 3600s):

```bash
colab ssh -s <owner>-<task> -- 'nohup env PYTHONUNBUFFERED=1 python3 -u /content/<owner>-<task>/train.py > /content/run.log 2>&1 </dev/null & echo $! > /content/run.pid'
```

Patrol every ~10m (on SSH `429`, sleep 5s or use `colab exec -s <owner>-<task> -f ...`), then update `colab-board progress`:

```bash
colab ssh -s <owner>-<task> -- bash -lc '
  echo "=== TIME ==="; date -u "+%Y-%m-%dT%H:%M:%SZ"
  echo "=== PROCS ==="; ps -eo pid,pcpu,pmem,etime,cmd --sort=-pcpu | head -n 8
  echo "=== GPU ==="; nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader
  echo "=== DISK ==="; df -h /content | tail -n 1
  echo "=== LOG FRESHNESS ==="; [ -f /content/run.log ] && stat -c "%Y %y %s bytes" /content/run.log || echo "NO_LOG"
  echo "=== LOG TAIL ==="; [ -f /content/run.log ] && tail -n 25 /content/run.log || true
  echo "=== ANOMALIES ==="; [ -f /content/run.log ] && grep -iE "nan|inf|traceback|out of memory|cuda error|killed|error" /content/run.log | tail -n 10 || true
  echo "=== OOM DMESG ==="; dmesg -T 2>/dev/null | grep -iE "oom|killed process" | tail -n 5 || true
' ; colab sessions && colab usage

colab-board progress <owner>-<task> --pct <0-100> --eta-min <rem_min> [--phase run|sync] [--stage "<stage>"]
```

Heartbeat line: `[Patrol HH:MM] step=N (+dN) | loss=... | GPU=U% VRAM=X/Y GiB | disk=D% | remote_ckpt=... | rate=R CU/hr`

## 3. Anomaly Triage

| Signal | Inspect | Action (Keep Scarce GPU) | Root Cause |
| :--- | :--- | :--- | :--- |
| **Frozen >=10m** | `ps`, `nvidia-smi` util/power | Save log, kill deadlocked PID (or `colab restart-kernel`), patch & restart | Dataloader workers, barriers, I/O |
| **GPU util `0%`/`<30%`** | Disk/net I/O, step time | Stop slow job, move `.parquet` to `/content`, tune workers, restart | FUSE bottleneck, small batch |
| **`Killed` / OOM** | Traceback + `dmesg` | Push surviving ckpt, lower batch / add grad checkpointing, resume | Peak VRAM or host RAM |
| **`NaN`/`Inf` / collapse** | 50 lines pre-fault, grad norm, lr | Kill run, tune lr/precision/clipping, restart (stop VM only for redesign) | Warmup, `bf16`/`fp16` overflow, bad shard |
| **`/content` >80% / sync stuck** | `du -sh /content/*`, stderr, token | Verify remote files before deleting local ckpts; refresh uploader auth | Missing `save_total_limit` or uncaught exit |
| **Empty SSH / `429` / dropped WS** | `colab sessions`, wait 5s, short SSH | **Unknown state; do NOT stop.** Confirm PID liveness and resume patrols | 3600s token expiry or SSH lock |
| **Preempted (`404`/`401`)** | `colab sessions && colab usage` | `colab-board sync`, clear own stale local session, re-grab, resume | Check step/shard cursor |
