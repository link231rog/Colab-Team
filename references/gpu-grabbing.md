# GPU Selection, Grabbing, Board & Dashboard

Pick tier by total cost (`CU/hr * runtime`, ~$0.10/CU; check `colab usage`):

| Tier / Flags | VRAM / BW | Compute / RAM | CU/hr | Policy |
| :--- | :--- | :--- | :---: | :--- |
| **CPU** | - | 2-8 vCPU | ~0.1-0.2 | Prep / light checks |
| **`T4`** (`--gpu T4`) | 15 GB / 320 GB/s | 65 FP16 | ~1.2-1.8 | Smoke tests |
| **`L4`** (`--gpu L4`) | 22.5 GB / 300 GB/s | 121 BF16 / 12 vCPU | ~2.3 | 10m pilot, `<30m` runs, `--dev-l4` |
| **`G4`** (`--gpu G4`) | 96 GB / 1,597 GB/s | ~503 BF16 / 48 vCPU / ~177 GB | ~11.2 | **Default primary pool (`min_vram=75000`, NO fallback)** |
| **`A100` 40G** (`--pools a100`) | ~40 GB / 1,555 GB/s | 312 BF16 / 12 vCPU | ~8.2 | **Standalone `<=40 GB` small experiments ONLY** |
| ~~`A100` 80G~~ (`--high-mem`) | ~80 GB | Ampere | ~11.0 | **BANNED (`a100-hm` / `--high-mem` blocked)** |
| **`H100`** (`--gpu H100`) | 80 GB / 3,350 GB/s | 989 BF16 | ~18-20+ | Explicit user approval only |

## 1. Multi-Pool Grabber (`colab-grab`)

Reuses own session / `colab-board claim` first; checks `usage` + `--max-active 2`; uses per-account locks + exponential `412` cooldown (`--max-412 3`); verifies VRAM via REST before keeping.

- **Multi-account default**: `--account-policy parallel` probes all ready accounts simultaneously with `<task>-<abbr>-<pool>`, auto-hands off multi-win extras warm (`handoff_extra_session`, 5m TTL) or stops immediately if unwaited (`balanced|order`, `--account`, `--accounts` also supported).
- **No `G4 -> A100` fallback**: Mixing `g4,a100` errors cleanly; `--pools a100` auto-sets `min_vram=38000`.
- **Companion L4**: `--dev-l4` opens `<task>-dev` while waiting (needs `>=2` free slots; auto-stops on grab/exit unless `--keep-dev-l4`).
- **TFE Keep-Alive (adopted web / detached VMs)**: `google-colab-cli 0.8.0` omits keep-alive pings; `colab-sync launch` auto-starts `colab-sync keepalive` (`GET /tun/m/<ep>/keep-alive/` with `X-Colab-Tunnel: Google`, auto-exits on `SAFE_TO_STOP` or missing assignment). For web-created VMs, run `colab-sync keepalive start -s <sess>` and close the browser tab (`status` / `once` / `stop [--all]`).

```bash
colab-grab alice-sft --max-min 120 --eta-min 90 &            # G4-only multi-account parallel
colab-grab alice-small --pools a100 --max-min 120 &          # Standalone <=40 GB A100 40G
colab-grab alice-sft --roll-from alice-sft-g4 --eta-min 180  # >=11h rotation
colab-grab alice-sft --dev-l4 --wake-agent codex --wake-workdir ~/proj --wake-prompt "Ready" &
```

*Exit codes*: `0` acquired, `1` timeout, `2` banned/ineligible/cap/`412`-breaker, `130` interrupted.

## 2. Board & Multi-Account (`colab-board`)

```bash
colab-board show [--me] [--owner alice]
colab-board wait <task> --min-vram 75000 [--priority 1] [--same-vm]
colab-board reserve <next-task> [--session <target>] [--allow-prestage]
colab-board claim <task>
colab-board progress <task> --pct 65 --eta-min 25 --stage "325/500" --health ok|warn|abort
colab-board yield <task> --session <sess> [--reason "audit"] [--self-only]
colab-board finish <task> --session <sess> [--return-hold-min 30] [--self-only]
colab-board reap <task> --session <sess> --offer-id <oid> [--wait]
colab-board cancel <task> [--drop-return]
colab-board sync

# Multi-account registry + routing shim (~/.config/colab-cli/accounts/<name>/)
colab-board account add <name>          # Browser OAuth -> adc.json 0600 + isolated sessions + shim
colab-board account list | test
colab-board account set <name> --priority 2 --max-active 2 [--enable|--disable]
```

**Yield & Finish Tiers**: Tier `0` pinned lender (`vm_return_queue`, `[P1]`, 6h TTL) -> Tier `0.5` pre-staged reserver -> Tier `1` top waiter (5m priority, 15m TTL) -> Tier `2` `RETURN_HOLD` (30m) / `GRACE_HOLD` (10m) (`rc=4`) -> Tier `3` `SAFE_TO_STOP` (`rc=3` -> `colab stop`). `--max-age-h 11.0` blocks handing `>=11h` VMs to new tasks; `AGE10h` reminds, `ROLL11h` selects `FINISH_IN_PLACE` (`<=45m` left before `12h`) or rotate.

## 3. Dashboard (`colab-team-dashboard` / `colab-top`)

`colab-top [--owner <name>] [--me] [--account <name>] [--probe-via rest|exec|ssh] [--idle-alert-min 10]`
Default zero-SSH REST probe; marks `<5%` util `>=10m` as `IDLE`; shows per-account CU/slots/412 & owner-grouped `[acct]` badges (`g` probe, `a` auto, `o`/`m` filter, `b` pin, `q` quit).

## 4. GCP / GCE Compat Layer (Last-Resort Opt-In Only)

**Invariant**: Default commands use **Colab CU ONLY** (no auto-overflow to GCP). Only use GCP USD billing when CU pools cannot acquire GPUs and you explicitly pass `--provider gcp --confirm-gcp` or target `gce://...` / bound alias (`A100 80G` still banned; `SAFE_TO_STOP_GCP` warns to `stop`/`delete` GCE VM).

```bash
colab-board gcp status                                         # Confirm opt-in-only guardrails
colab-board gcp bind alice-exp-gce --instance my-vm --zone us-central1-b --gpu G4
colab-board gcp list [--live] | unbind alice-exp-gce
colab-grab alice-exp --provider gcp --confirm-gcp --gcp-zone us-central1-b  # Spot G4 opt-in
colab-sync push|launch|pull|inspect -s alice-exp-gce ...       # Routes over gcloud compute ssh
```
