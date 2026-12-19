---
name: colab-team
description: >-
  Colab PayG workflow & guardrails via `colab` CLI (`colab-grab`, `colab-board`,
  `colab-sync`, `colab-team-dashboard`): `<owner>-<task>` isolation, `G4`-first /
  `A100 80G`-banned / small-only `A100 40G` selection, `audit-data` + 10m `L4`
  pilots, HF off-machine sync, 30m local `pull` data measurement, and max-pressure
  direct-VM patrols (`patrol-prompt`).
---

# Colab-Team (`colab` CLI)

Coordinate shared Google Colab PayG GPUs. Run `colab help <cmd>` for upstream flags.

> **Binaries**: Installed (`uv tool install .` / `./install.sh`): `colab-board`, `colab-grab`, `colab-sync`, `colab-team-dashboard` (`colab-top`). Repo-only: `python3 scripts/colab_*.py`, `uv run scripts/colab_tui.py`.

## Guardrails

- **Isolation (`<owner>-<task>`)**: Lowercase `[a-z0-9-]`. `<owner>` = `COLAB_OWNER > $SUDO_USER > $USER` (reject `root/ubuntu/admin/user`). Isolate code/logs/tmp/ckpts in `/content/<owner>-<task>`, venvs in `/content/venvs/<owner>-<project>`; share only `/content/hf_cache` + `/content/jit_cache`. Never touch peer `/content/*`, `/content/venvs/*`, global Python, or `[?]` sessions.
- **GPU Policy (`G4` default, `A100 80G` BANNED, no fallback)**:
  - **`G4` (96 GB, `~11.2 CU/hr`)**: Default primary (`colab-grab <task>`, `--pools g4 --min-vram 75000`, zero fallback). Use for all standard/heavy/long-ctx/FP8 work.
  - **`A100 80G` (`a100-hm` / `--high-mem`)**: **BANNED** in `colab-grab`, `colab` shim, `colab-board`.
  - **`A100 40G` (`~8.2 CU/hr`)**: **Standalone small experiments only (`<=40 GB`)** via `--pools a100` (auto `min_vram=38000`). Mixing `g4,a100` disabled.
  - **`L4`/`T4`**: <30m pilots / `--dev-l4`. **`H100`**: explicit request only. Verify via `nvidia-smi` ([`references/gpu-grabbing.md`](references/gpu-grabbing.md)).
  - **GCP/GCE Compat (Last-Resort Opt-In Only)**: Never spend GCP USD automatically (zero auto-fallback from CU). Use `colab-board gcp bind|list|status|unbind`, `gce://[proj/]<zone>/<inst>`, or explicit `colab-grab <task> --provider gcp --confirm-gcp` only when Colab CU cannot acquire cards (`A100 80G` remains banned).
- **Zero-Idle Yield & Finish**: Never `colab stop` on code/OOM faults; never leave GPU `<5%` >10m. Before any `>10m` pause: flush `watch-sync --once`, kill own PIDs, scrub tokens if shared (keep `/content/<owner>-<task>`, `/content/venvs/*`, `/content/hf_cache`), run `colab-board yield <task> --session <sess>` (pins return queue + `[P1]`). Only `colab stop` after `colab-board finish`/`reap` returns `rc=3` (`SAFE_TO_STOP`).
- **ETA-Aware Rotation (`10h` -> `11h` -> `12h` cliff)**: No per-task CU caps.
  - `10h–11h` (`AGE10h`): Remind only; check `ETA`.
  - `>=11h` (`ROLL11h`): If finishing cleanly before `12h` (`<=45m` left, `age + ETA <= 11.85h`), keep running (`FINISH_IN_PLACE`, `<=15m` sync). Else `colab-grab <task> --roll-from <old>`, `colab-sync sync-vm`, flush `watch-sync --once`, cut over. Never hand `>=11h` VMs to new tasks (`--max-age-h 11.0`).
- **Pre-Flight Gate**: Run `colab-sync audit-data <data> --out ./data_audit.json`, read 3 printed samples, block launch with `--audit-file`. Parallel-run `<=10m` E2E `L4` pilot (`<task>-pilot` or `--dev-l4`) before full scale.
- **Off-Machine Sync & 30m Local Pull**: `/content` wipes on stop. `launch`/`watch-sync`/`prestage` auto-inject HF token via stdin (`0600`) + pin `HF_TOKEN_PATH="$HOME/.cache/huggingface/token"` (`--no-hf-auth` opt-out; `colab-sync auth-hf` for ad-hoc SSH).
  - **TFE Keep-Alive (prevents 90m idle pruning)**: `google-colab-cli 0.8.0` has no keep-alive daemon. `launch` auto-starts `colab-sync keepalive` (`GET /tun/m/<ep>/keep-alive/` + `X-Colab-Tunnel: Google`, `--no-keepalive` opt-out). **For web-created/adopted VMs: run `colab-sync keepalive start -s <sess>` and close the browser tab.** Auto-stops on `SAFE_TO_STOP` / VM gone.
  - `>30m` runs: `launch --sync-every 15 --sync-src /content/<task>/runs --sync-dst hf://buckets/<ns>/<bkt>/<task>/runs` (`last_sync.json` RPO).
  - `<=30m` / pre-release: `watch-sync --once`.
  - **Every 30m: run `colab-sync pull -s <sess> --dest ./local_results/<task>` (0-CU HF/cloud or VM proxy, skips `*.safetensors`/`*.pt`/`*.bin` unless `--include-weights`) + analyze actual new local data.**
- **Max-Pressure Patrols**: Generate via `colab-sync patrol-prompt -s <sess>` ([`references/experiment-patrol.md`](references/experiment-patrol.md)). No fixed bug checklists, no dashboard-only patrols. Assume silent waste/defects until disproven by **pulled local incremental data + live VM `inspect`**. Fix deterministic bugs/env/iso-semantics bottlenecks autonomously; escalate semantic changes with quantified ROI; reply 1 line `正常（...）。` only if zero issues remain.
- **Clean Shell & Subagents**: Single commands for `colab ssh/exec/sessions/usage` (no `;`/`&&` around `colab ssh`). Delegate loops/patrols to fresh short-context subagents when context is large.

## Workflow

1. **Pre-Check**: `colab-board show` (`claim` warm offer first), `colab-board account add|list|test` (multi-account), `colab-sync audit-data <data> --eval-dataset <eval> --group-by auto --out ./data_audit.json`, local `py_compile`.
2. **Acquire & Env**:
   - `colab-grab <owner>-<task> --max-min 120 --eta-min <min> &` (`parallel` multi-account default; `--pools a100` for small `<=40 GB` only; `--dev-l4`; `--roll-from <old>`).
   - Full slots? `colab-board reserve <task>` + `colab-sync prestage -s <target> --task <task> --local-dir . --script prestage.sh`.
   - Pin preinstalled `torch*` (`uv pip install --system -c /tmp/torch-pin.txt`), isolate `vllm`/`sglang` in Python 3.12 `/content/venvs/<owner>-<proj>`, use `jit-load`/`jit-save`, run 3s smoke test ([`references/env-setup.md`](references/env-setup.md)).
3. **Launch**: Short (`<=10m`): `colab run --gpu L4 --timeout 600 script.py`. Long: `colab-sync push -s <sess> .` + `colab-sync launch -s <sess> run.sh --audit-file ./data_audit.json --sync-every 15 --sync-dst hf://...` (auto-starts TFE `keepalive`). Web-adopted VM: `colab-sync keepalive start -s <sess>` and close browser tab.
4. **30m Pull & Direct Patrol** ([`references/experiment-patrol.md`](references/experiment-patrol.md)):
   - `colab-sync pull -s <sess> --dest ./local_results/<task> [--analyze-cmd "<cmd>"] --update-board`
   - `colab-sync inspect -s <sess> [--packet --spec-file <yaml>] --update-board`
   - `colab-sync patrol-prompt -s <sess> [--dest ./local_results/<task>] [--analyze-cmd "<cmd>"] [--spec-file <yaml>]`
   - `colab-board progress <task> --pct <0-100> --eta-min <min> --health ok|warn|abort`
5. **Migrate / Yield / Finish** ([`references/data-transfer.md`](references/data-transfer.md), [`references/gpu-grabbing.md`](references/gpu-grabbing.md)):
   - `colab-sync sync-vm -s <new> --from <old> --src /content/<old>/runs --wait`
   - Pause: `colab-board yield <task> --session <sess>` (`rc=0`/`4` keep VM warm).
   - Done: flush `watch-sync --once`, confirm `last_sync.json` `ok:true`, scrub creds, `colab-board finish <task> --session <sess>` -> `reap` -> `colab stop` on `rc=3`.

## Errors

- `412`: Multi-account fails over automatically; single-account cools exponentially to `--max-412 3`.
- `503`: Pool at `0 CU`; let `colab-grab` wait cleanly.
- `429`: Single SSH slot/VM; check `ps aux | grep <sess>`, wait 5s, or `colab-sync exec --timeout 45 -f probe.py`.
- `ipykernel OutStream`: Guard `.reconfigure()` with `hasattr` or run `python3 -u`.
- `Connection was lost` (~60m): Proxy JWT expired; detached jobs keep running.
- `404` / hung kernel: `colab-board sync`, clear stale session, re-grab & resume; or `colab restart-kernel`.
