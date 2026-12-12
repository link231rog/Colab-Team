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
- **Parallel 10m `L4` pilot (`<owner>-<task>-pilot`) or companion `--dev-l4`**: Whenever grabbing an 80G+ card, either run a `<=10m` (`~0.4 CU`) pilot on `L4`/`T4` (`colab-grab` only matches `-g4`/`-a100*`, so `-pilot` never collides), or pass `--dev-l4` to `colab-grab` when `>=2` concurrency slots are free (`Active = 0` under default `--max-active 2`) to auto-open an interactive `<owner>-<task>-dev` L4 (`--phase dev`) after Round 1 misses and auto-stop it once the primary GPU arrives or `colab-grab` exits (`--keep-dev-l4` to retain it). Persist dependency/install scripts locally — and flush any generated artifacts/checkpoints off-machine via `colab-sync watch-sync --once` (or pass `--keep-dev-l4` + `colab-sync sync-vm`) — before `-dev` stops (cross-arch wheels/FP8 still need verification on `G4` `sm_120`). Hold full-scale runs until pilot passes and speed bottlenecks are fixed; if a fix needs `>10m` after the 80G+ card arrives, hand it off via `colab-board yield` (if opening `L4` hits `412`, run the 10m pilot on the acquired GPU first).
- **Overrides**: Use `--pools a100-hm` when packages lack Blackwell/CUDA 13 wheels, or `--pools g4,a100-hm,a100 --min-vram 38000` for <=40 GB. Capacity is usually best `00:00-09:00 UTC`.

## 2. Multi-Pool Grabber (`colab-grab`)

Stdlib-only [`scripts/colab_grab.py`](../scripts/colab_grab.py):
- **0s reuse first**: Reuses any matching local session (guarded against stealing a yielded/handed-off session active under another task), then calls `colab-board claim` (auto-inheriting `[P1]` priority credits + warm-VM affinity from prior `colab-board yield`).
- **Pre-flight, full-slot stop-loss & lock**: Runs `colab --logtostderr usage` per configured account to skip `ineligibleGpus` and enforces `--max-active 2` per account (default `$COLAB_MAX_ACTIVE` or `2`): when an account's slots are full, skips allocating on it (failing over to another healthy account if configured, or pausing `colab new` while watching warm handoffs at ~5s jittered intervals and re-checking `usage` at jittered ~22–42s intervals). Throttles concurrent grabs via per-account `assign.<acct>.lock.0..N-1` (`COLAB_LOCK_SLOTS=3`, `0660`, including `0-3s` slot-0 startup jitter).
- **Multi-account unified scheduling (`--account`, `--accounts`, `--account-policy`)**: When multiple profiles exist in `~/.config/colab-cli/accounts.json` (set up via `colab-board account add <name>`), `colab-grab` defaults to `parallel` — probing all non-full, non-cooled accounts **concurrently** in each round using unique `<task>-<abbr>-<pool>` session names (e.g., `alice-sft-def-g4` / `alice-sft-bak1-g4`) so accounts with different Google backend weights compete simultaneously without lock/name collisions. On a cross-account multi-win, the best GPU (by `--prefer` pool, account `priority`, then free slots) is kept for the current task, and any extra GPU is **automatically offered warm** (`5m` TTL) to the highest-priority eligible waiter in `board.json` via `handoff_extra_session` (or stopped immediately with retry if nobody is waiting). Single-account per-round pickers `balanced` (most free slots + round-robin) and `order` (strict profile priority) remain available. On `412`, cooldown is recorded per-account in `board.json`'s `account_cooldowns` without interrupting sibling accounts. `--dev-l4` uses any healthy account with `>=2` free slots and routes the L4 session on that account (`--keep-dev-l4` retains it).
- **Anti-ban staggering, jitter & `412` circuit breaker**: Staggers secondary pools (`--pool-stagger-sec 2.5`, skipping secondary pool if `--prefer` wins fast); awaits Google's ~30s response per probe; polls handoffs (~5s jittered) during wider randomized backoff (`12-25s` rounds 1-10, `28-60s` rounds 11+, plus occasional longer pauses) and randomized `--max-min` watch exit / `reap` hold release (`0-45s` tail). Escalates consecutive HTTP `412` cooldowns exponentially (`180s * 2^k` with `0.9-1.4x` jitter) per account and hard-aborts only when all selected accounts trip `--max-412 3` consecutive `412`s (`COLAB_MAX_CONSECUTIVE_412=3`).
- **Fast anti-downgrade verification**: Checks VRAM via zero-SSH proxy REST `/api/colab/resources` (`<1.5s`, SSH `nvidia-smi` fallback) before stopping `A100 40G` downgrades; keeps session on empty probe. `SIGINT`/`SIGTERM` or timeout cancels the wait entry unless `--keep-wait` (preserving returning priority credits).

```bash
# Multi-account parallel pool grab (default: probes all ready accounts concurrently, auto-hands off multi-win extras to waiters)
colab-grab alice-sft --max-min 120 --eta-min 90 &
colab-grab alice-eval --max-min 60 --eta-min 45 --account backup1

# Watch 80G+ pools in background while opening a companion interactive L4 (`--dev-l4`, requires 2 free slots on one account; auto-stops on grab/exit)
colab-grab alice-sft --max-min 120 --eta-min 90 --dev-l4 --note "SFT run" &

# Or run a standalone 10m L4 pilot (~0.4 CU)
colab run -s alice-sft-pilot --gpu L4 --timeout 600 train.py --pilot-steps 20

# Wake Codex + Webhook (hold 10m if wake fails)
colab-grab alice-sft --max-min 120 --eta-min 90 \
  --wake-agent codex --wake-workdir ~/project \
  --wake-prompt "Sync code, start training detached, and patrol every 10m" \
  --wake-webhook "https://hooks.example.com/your-webhook" \
  --on-wake-fail hold

# Queue/resume existing agent session, proactive 11h roll, or custom wakeup
colab-grab alice-sft --roll-from alice-sft-g4 --eta-min 180
colab-grab alice-sft --wake-agent codex-queue --wake-session <thread_id> --wake-prompt "GPU ready"
colab-grab alice-sft --wake-agent claude --wake-session <session_id> --wake-workdir ~/project --wake-prompt "GPU ready"
colab-grab alice-sft --pools a100-hm --prefer a100-hm --wake-cmd 'notify-send "GPU {session} ({gpu}) ready"'
```

*Exit codes*: `0` = acquired (`GRABBED`/`CLAIMED`); `1` = watch time exhausted; `2` = ineligible pools, `--max-active` cap, or `412` circuit breaker (`--max-412`); `130` = signal interrupted. Size batch/VRAM dynamically from `torch.cuda.get_device_properties(0).total_memory` across `G4` (Blackwell/CUDA 13) and `A100` (Ampere).

## 3. Task Board (`colab-board`) & Shared Server Notes

Stdlib-only [`scripts/colab_board.py`](../scripts/colab_board.py) (`flock` on `COLAB_BOARD_FILE`, default `~/.config/colab-cli/board.json`):

```bash
colab-board whoami
colab-board show [--me] [--owner alice]
colab-board wait alice-eval --min-vram 75000 --ttl-min 180 [--priority 1] [--same-vm]
colab-board reserve alice-eval [--session alice-sft-g4] [--allow-prestage] [--same-vm]
colab-board claim alice-eval
colab-board register alice-sft --session alice-sft-g4 --gpu G4 --vram 97887 --eta-min 90 [--allow-prestage]
colab-board progress alice-sft --pct 65 --eta-min 25 --stage "325/500"
colab-board yield alice-sft --session alice-sft-g4 --reason "audit" [--self-only]
colab-board finish alice-sft --session alice-sft-g4 [--return-hold-min 30] [--self-only]
colab-board reap alice-sft --session alice-sft-g4 --offer-id <oid> [--wait]
colab-board cancel alice-eval [--drop-return]
colab-board sync
colab-board remove alice-old

# Multi-account registry & transparent `colab` routing shim:
colab-board account add backup1           # Interactive OAuth -> 0600 adc.json + isolated sessions.json + shim
colab-board account list                  # Show enabled profiles, priority, max_active, cred & shim status
colab-board account test                  # Verify live balance & sessions on every configured account
colab-board account set backup1 --priority 2 --max-active 2 [--enable|--disable]
colab-board account remove backup1 [--force]
colab-board account install-shim          # Re-install / check ~/.local/bin/colab routing shim (or uninstall-shim)
colab-board colab [--account backup1] -- <colab args...>
```

- **Shared server mode** (provisioned per root `README.md` / `README_CN.md`): `board/` sits on local disk at `2770` (SGID only, no `+t`); `board.json` & locks use `0660`; wrappers load `/srv/colab-team/env.sh` (`COLAB_CLI_AUTH=adc`, `0440` user-ADC `/srv/colab-team/auth/adc.json`).
- **Multi-account isolation & cross-account warm handoffs**: Additional accounts keep the default `main` account untouched (`oauth2` Keychain + `~/.config/colab-cli/sessions.json`) while storing each extra account under `~/.config/colab-cli/accounts/<name>/` (`adc.json` `0600`, `sessions.json` `0600`). The transparent `colab` shim (`scripts/colab_shim.py`) routes `colab ssh|exec|files|stop|restart-kernel -s <sess>` (and `COLAB_ACCOUNT=<name>`) automatically via `board.json` and per-account `sessions.json`, and aggregates `colab usage` / `colab sessions` across accounts. On `claim`, callers with local credentials for `off["account"]` attach directly to that account's isolated `sessions.json` stub.
- **Cooperative mid-task `yield`, same-VM return pin (`vm_return_queue`), & shared pools**: Before any `>10m` audit/coding/approval pause, stop only your own GPU processes (scrub tokens if shared; **keep `/content/<owner>-<task>` and `/content/venvs/*` intact**) and run `colab-board yield <task> --session <sess>`. On shared boards, cross-member jump-in is enabled automatically (`--self-only` to opt out), and `<task>` is pinned as **next-up on that exact VM** (`vm_return_queue`, 6h TTL) with a `[P1]` priority credit. When a jump-in borrower runs `colab-board finish`, scheduling runs in 5 tiers: **Tier 0** returns the exact same VM straight back to the ready pinned lender (even across owners, ahead of borrower's own waiters) -> **Tier 0.5** hands off directly to the warm pre-staged reserver (`prestage_for`) -> **Tier 1** lets other waiting tasks jump in while keeping the lender pin intact -> **Tier 2** enters bounded `RETURN_HOLD` (default 30m, `$COLAB_BOARD_RETURN_HOLD_MIN`, open for jump-in or lender reclaim) if the lender is still paused -> **Tier 3** normal `GRACE_HOLD` / `SAFE_TO_STOP`. Pass `--same-vm` to `colab-grab`/`colab-board wait`/`colab-board reserve` when you strictly want that warm VM.
- **ETA-aware VM rotation (`10h` remind → `11h` reserve/grab) & target-VM pre-staging (`--roll-from`, `--max-age-h 11`, `colab-board reserve`)**: At `10h–11h`, `colab-board show`/`colab-top` show a reminder only (`AGE10h`). At `>=11h`, `assess_vm_rotation` checks remaining `ETA` budget first: if the run finishes shortly before the `12h` PayG cliff (`<=45m` left and `vm_age + ETA <= 11.85h`), it marks `FINISH_IN_PLACE` (keep running without rolling); otherwise it flags `ROLL_DUE` (`ROLL11h`). `colab-board finish`/`yield` default `--max-age-h 11.0` (refusing to hand `>=11h` VMs to new unpinned/team tasks). Use `colab-grab <task> --roll-from <old_sess>` to acquire a fresh replacement GPU without reusing `<old_sess>` or colliding session names (`-r2`, `-r3`, ...), then pull unique checkpoints/assets straight from the old VM via `colab-sync sync-vm`. For queued tasks waiting on full `<11h` slots, run `colab-board reserve <owner>-<task> [--session <target>]` (auto-pick excludes `>=11h` VMs) and `colab-sync prestage -s <target> --task <owner>-<task> --local-dir . --script prestage.sh` (`>=50 GiB` free-disk guard, `CUDA_VISIBLE_DEVICES=""`, `nice -n 19 ionice -c 3`).
- **Handoff & project-isolation mechanics**: Cross-user `claim` injects a `0600` `SessionState` stub (`endpoint`) into the claimer's private `sessions.json` (for the matching account); the first `colab ssh -s <sess>` refreshes the proxy token. Both personal and shared co-resident tasks MUST isolate code/logs/tmp in `/content/<owner>-<task>` and venvs in `/content/venvs/<owner>-<project>`, sharing only `/content/hf_cache` and `/content/jit_cache` — never touch peer directories or venvs, and scrub API tokens before releasing.

## 4. Dashboard (`Colab-Team dashboard`)

`colab-team-dashboard` (alias `colab-top`, flags: `[--owner <name>] [--me] [--account <name>] [-s <sess>] [--probe-via rest|exec|auto|ssh] [--idle-alert-min 10]`):
- **Zero-SSH default telemetry (`--probe-via rest`)**: Queries proxy `/api/colab/resources` + `/api/contents` + `/files` `Range` tail across each session's owning account credentials (auto-fallback to `colab exec`), eliminating SSH `429` contention with active agents.
- **Idle-GPU watchdog**: Flags any owned GPU staying `<5%` util for `>=10m` as `IDLE` (red with `yield!` prompt when waiters are queued) even when an idle server still occupies VRAM.
- **Panels**: Top bar (aggregated CU balance, burn rate, USD/hr, runway, today's spend, per-account slot/CU/412 pills), Left (owner-grouped sessions with `[account]` tags when multi-account, `YIELD`/`IDLE`/`WAIT P1` badges, offers, priority queue), Right (selected/pinned telemetry with `@account`, Host RAM / Power, `/content` disk, history sparklines, log tail; `↑`/`↓`, `g` probe, `a` auto-probe, `o`/`m` filter, `b` pin, `r` refresh, `q` quit).
