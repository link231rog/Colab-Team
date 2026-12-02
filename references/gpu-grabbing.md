# GPU Selection, Grabbing & Team Board

## 1. GPU Tiers & Total-CU Selection

Rates vary (`~$0.10/CU`); check `colab usage`. Pick tiers by total cost (`CU/hr * runtime`):

| Tier / Flags | VRAM / BW | Compute / RAM | CU/hr | BW/CU & BF16/CU | Best Fit |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **CPU** | - | 2-8 vCPU / 12.7-51 GB | ~0.1-0.2 | - | Data prep, light checks |
| **`T4`** (`--gpu T4`) | 15 GB / 320 GB/s | 65 FP16 / 2-8 vCPU | ~1.2-1.8 | 229 / 46 | Smoke tests, tiny eval |
| **`L4`** (`--gpu L4`) | 22.5 GB / **300 GB/s** | 121 BF16 / 12 vCPU / ~53 GB | ~2.3 | **129** *(lowest)* / 52 | 10m pre-scale pilot, <30m runs, debug |
| **`A100`** (`--gpu A100`) | ~40 GB / 1,555 GB/s | 312 BF16 / 12 vCPU / ~83 GB | ~8.2 | **191** / 38 | Explicit <=40 GB runs |
| **`A100` HM** (`--gpu A100 --high-mem`) | ~80 GB / 2,039 GB/s | 312 BF16 / 12 vCPU / ~167 GB | ~11.0 | **186** / 28 | Default 80G+ pool; Ampere |
| **`G4`** (`--gpu G4`) | 96 GB / 1,597 GB/s | ~503 BF16 / 48 vCPU / ~177 GB | ~11.2 | 143 / **45** | Default 80G+ pool; FP8 |
| **`H100`** (`--gpu H100`) | 80 GB / 3,350 GB/s | 989 BF16 / Hopper / ~230 GB | ~18-20+ | 186 / 55 | Explicit request only |

- **Default 80G+ (`G4` + `A100 --high-mem`, `min_vram=75000`)**: Beats `L4` (129 GB/s/CU) on heavy jobs, often lowers total CU, and keeps handoffs >=80 GB.
- **FP8 preference (`G4` >> `A100`)**: At roughly the same `~11 CU/hr`, `G4` (`sm_120`) executes FP8 natively with ~20-30s serving cold boots, whereas `A100` (`sm_80`) lacks native FP8 and falls back to weight-only Marlin kernels (triggering multi-minute cold `nvcc` JIT compiles and slower weight loads). Prefer `--prefer g4` (or `--pools g4` when `G4` capacity is open) for FP8 inference/training, and cache SM80 JIT kernels via `colab-sync jit-save`/`jit-load` when falling back to `A100`.
- **Parallel 10m `L4` pilot (`<owner>-<task>-pilot`)**: Whenever grabbing an 80G+ card, immediately run a `<=10m` (`~0.4 CU`) pilot on `L4`/`T4` (`colab-grab` only matches `-g4`/`-a100*`, so `-pilot` never collides) to check data shards, profile I/O + step speed, and test 1 ckpt save/resume, then `colab stop -s <owner>-<task>-pilot`. Hold full-scale runs until pilot passes and speed bottlenecks are fixed; if a fix needs `>10m` after the 80G+ card arrives, hand it off via `colab-board finish --allow-team` (if opening `L4` hits `412`, run the 10m pilot on the acquired GPU first).
- **Overrides**: Use `--pools a100-hm` when packages lack Blackwell/CUDA 13 wheels, or `--pools g4,a100-hm,a100 --min-vram 38000` for <=40 GB. Capacity is usually best `00:00-09:00 UTC`.

## 2. Multi-Pool Grabber (`colab-grab`)

Stdlib-only [`scripts/colab_grab.py`](../scripts/colab_grab.py):
- **0s reuse first**: Reuses any matching local session (syncs `board.json` + runs wake hooks), then calls `colab-board claim`.
- **Pre-flight & lock**: Runs `colab --logtostderr usage` once to skip `ineligibleGpus`; throttles concurrent grabs via `assign.lock.0..N-1` (`COLAB_LOCK_SLOTS=3`, `0660`).
- **No orphan VMs & `412` cooldown**: Awaits Google's ~30s response per probe; polls handoffs every 5s during adaptive backoff (`8-15s`, `20-35s` after 10 rounds) and team-wide `180s` `412` cooldowns (`COLAB_412_COOLDOWN_SEC`).
- **Safe exit**: Retries `nvidia-smi` 3x before checking `min_vram` (empty SSH keeps VM). `SIGINT`/`SIGTERM` or timeout cancels the wait entry unless `--keep-wait`.

```bash
# Watch 80G+ pools in background while running a 10m L4 pilot (~0.4 CU)
colab-grab alice-sft --max-min 120 --eta-min 90 --note "SFT run" &
colab run -s alice-sft-pilot --gpu L4 --timeout 600 train.py --pilot-steps 20

# Wake Codex + Webhook (hold 10m if wake fails)
colab-grab alice-sft --max-min 120 --eta-min 90 \
  --wake-agent codex --wake-workdir ~/project \
  --wake-prompt "Sync code, start training detached, and patrol every 10m" \
  --wake-webhook "https://hooks.example.com/your-webhook" \
  --on-wake-fail hold

# Queue/resume existing agent session or custom wakeup
colab-grab alice-sft --wake-agent codex-queue --wake-session <thread_id> --wake-prompt "GPU ready"
colab-grab alice-sft --wake-agent claude --wake-session <session_id> --wake-workdir ~/project --wake-prompt "GPU ready"
colab-grab alice-sft --pools a100-hm --prefer a100-hm --wake-cmd 'notify-send "GPU {session} ({gpu}) ready"'
```

*Exit codes*: `0` = acquired (`GRABBED`/`CLAIMED`); `1` = watch time exhausted; `2` = ineligible pools, `--max-active` cap, or single-round `412`; `130` = signal interrupted. Size batch/VRAM dynamically from `torch.cuda.get_device_properties(0).total_memory` across `G4` (Blackwell/CUDA 13) and `A100` (Ampere).

## 3. Task Board (`colab-board`) & Shared Server Notes

Stdlib-only [`scripts/colab_board.py`](../scripts/colab_board.py) (`flock` on `COLAB_BOARD_FILE`, default `~/.config/colab-cli/board.json`):

```bash
colab-board whoami
colab-board show [--me] [--owner alice]
colab-board wait alice-eval --min-vram 75000 --ttl-min 180
colab-board claim alice-eval
colab-board register alice-sft --session alice-sft-g4 --gpu G4 --vram 97887 --eta-min 90
colab-board progress alice-sft --pct 65 --eta-min 25 --stage "325/500"
colab-board finish alice-sft --session alice-sft-g4 [--allow-team] [--grace-min 10]
colab-board reap alice-sft --session alice-sft-g4 --offer-id <oid> [--wait]
colab-board cancel alice-eval
colab-board sync
colab-board remove alice-old
```

- **Shared server mode** (provisioned per root `README.md` / `README_CN.md`): `board/` sits on local disk at `2770` (SGID only, no `+t`); `board.json` & locks use `0660`; wrappers load `/srv/colab-team/env.sh` (`COLAB_CLI_AUTH=adc`, `0440` user-ADC `/srv/colab-team/auth/adc.json`).
- **Handoff mechanics**: Cross-user `claim` injects a `0600` `SessionState` stub (`endpoint`) into the claimer's private `~/.config/colab-cli/sessions.json`; the first `colab ssh -s <sess>` refreshes the proxy token. Scrub secrets from `/content` before releasing; after claiming, check `nvidia-smi`/`ps` and work in `/content/<owner>-<task>`.

## 4. Dashboard (`Colab-Team dashboard`)

`colab-team-dashboard` (alias `colab-top`, flags: `[--owner <name>] [--me] [-s <sess>]`):
- **Top bar**: CU balance, burn rate, USD/hr, runway, today's spend, GPU counts, 412 banner, sparkline.
- **Left**: owner-grouped sessions (`[?]` peers resolved to `<owner>-<task>` `PEER`), progress/ETA, offers, FIFO queue.
- **Right**: selected/pinned `nvidia-smi`, disk usage, history sparklines, GPU processes, log tail (`↑`/`↓`, `g` probe, `a` auto-probe, `o`/`m` filter, `b` pin, `r` refresh, `q` quit).
