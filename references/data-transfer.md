# Data Transfer, Object Storage & Archive Relay

Keep storage secrets separate from your Colab account; inject via `stdin` or runtime env vars only.

## 1. Source Code Sync (1-2s, Source Only)

Prefer `colab-sync push` — it builds a clean tarball via Python stdlib `tarfile` (zero macOS `LIBARCHIVE.xattr.*` warnings), excludes `data/`, logs, runs, checkpoints, and large binaries by default, auto-routes `-s <sess>` to the owning Colab account when multi-account profiles are configured (override with `--account`), and blocks accidental `>20 MiB` payloads before opening SSH:

```bash
colab-sync push -s <owner>-<task> . [--account <acct>]     # Defaults to /content/<owner>-<task>
colab-sync push -s <owner>-<task> . --include data/tiny.json --max-mb 20
# Overlap setup/downloads on a reserved active VM (zero GPU, low I/O, >=50 GiB free-disk guard):
colab-board reserve <owner>-<next-task>                   # Auto-picks shortest-ETA own VM
colab-sync prestage -s <target-sess> --task <owner>-<next-task> --local-dir . --script prestage.sh
```

Manual fallback (suppress macOS PAX xattr headers; `COPYFILE_DISABLE=1` alone still spams GNU `tar` warnings):

```bash
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata \
  --exclude=.git --exclude=.venv --exclude=__pycache__ \
  --exclude=data --exclude=logs --exclude=runs --exclude='*.pt' --exclude='*.parquet' --exclude='*.jsonl' \
  -czf - . \
  | colab ssh -s <owner>-<task> -- 'mkdir -p /content/<owner>-<task> && tar --warning=no-unknown-keyword -xzf - -C /content/<owner>-<task>'
```

- **Never bundle `data/` into SSH tarballs** (especially raw splits). Stage datasets `>20 MB` offline at `0 CU` in cloud object storage and pull only processed splits inside Colab.
- **Limit `colab upload`/`download` to `<10 MB` single files**: Upstream `ContentsClient` reads the whole file into memory as one Base64 JSON payload (`chunk=1`, +33% bloat) and fails or times out on large datasets and checkpoint bundles.

## 2. Cloud Object Storage

`/content` is ephemeral and Google Drive FUSE throttles large reads/writes. Use object storage:

| Backend | Best Fit | Usage Notes |
| :--- | :--- | :--- |
| **HF Hub / Buckets** | <=100 GB private, 0 egress, Xet dedup | Prefix `<owner>/<task>`. `hf://buckets/<ns>/<bkt>(/<prefix>)` via `watch-sync`/`hf buckets sync` for incremental sync; `hf://datasets/<ns>/<repo>` or `hf://models/<ns>/<repo>` via `watch-sync`/`hf upload` for repo commits. |
| **GCS** | >100 GB or GCP credits | Single-region US bucket (`us-central1`/`us-west1`/`us-east5`); pass bucket SA JSON via stdin (`umask 077`) to `/tmp/gcs-sa.json`, run `gcloud storage rsync`. |
| **R2 / S3** | >100 GB (R2 = 0 egress) | Bucket-scoped S3 creds with `rclone` or `s3fs`. |

```bash
# 0) Discover existing HF namespace & buckets locally (0 CU); create private bucket if missing
hf auth whoami
hf buckets list
hf buckets create <org_or_user>/<bucket> --private --exist-ok

# 1) Stage input data offline at 0 CU via HF Buckets
hf buckets sync ./sharded_data hf://buckets/<org_or_user>/<bucket>/<owner>/<task>/data

# 2) Inject fine-grained HF token via stdin (0600) — `colab-sync launch`/`watch-sync`/`prestage` do this automatically & pin HF_TOKEN_PATH (use `--no-hf-auth` to disable)
colab-sync auth-hf -s <owner>-<task>
# Manual fallback: hf auth token | colab ssh -s <owner>-<task> -- 'mkdir -p ~/.cache/huggingface && umask 077 && cat > ~/.cache/huggingface/token'

# 3) Pull processed data onto /content SSD; filter unused weight formats with ignore_patterns
command -v hf >/dev/null || uv pip install --system -q huggingface_hub
hf buckets sync hf://buckets/<org_or_user>/<bucket>/<owner>/<task>/data /content/data
# snapshot_download(..., ignore_patterns=["*.gguf", "original/*", "*.msgpack"])

# 4) Periodic 15m off-machine sync (>30m jobs) OR one-shot flush (<=30m jobs & before finish/yield)
#    Note: watch-sync defaults exclude tmp/*, *.pid, .colab_*, *.tmp, *.part, *-wal — keep deliverables in runs/ or outputs/
colab-sync watch-sync -s <owner>-<task> \
  --src /content/<owner>-<task>/runs \
  --dst hf://buckets/<org_or_user>/<bucket>/<owner>/<task>/runs \
  --every-min 15 --watch-pid-file /content/<owner>-<task>/train.pid

# One-shot final flush before `colab-board finish` (also accepts hf://datasets/... or hf://models/...)
colab-sync watch-sync -s <owner>-<task> \
  --src /content/<owner>-<task>/outputs \
  --dst hf://buckets/<org_or_user>/<bucket>/<owner>/<task>/outputs --once

# 5) Pull synced deliverables onto local machine at 0 CU after releasing the VM
hf buckets sync hf://buckets/<org_or_user>/<bucket>/<owner>/<task>/outputs ./outputs
```

- **`.parquet` shards (<=80 GB / multi-epoch)**: Copy to `/content` SSD before training (avoid random FUSE reads).
- **WebDataset `.tar` shards (>100 GB)**: Stream sequentially or mount cached (`gcsfuse` / `rclone mount --vfs-cache-mode full`); pack loose files into `.tar`.

## 3. Direct VM-to-VM Pre-Warm (`colab-sync sync-vm`)

When rotating VMs at `>=11h` (when remaining `ETA` won't finish before `12h`, via `colab-grab <task> --roll-from <old_sess>` — including **cross-account** VMs), pull unique task artifacts (`runs/`, `assets/`, `code/`) **directly from Old VM's HTTPS Runtime Proxy onto New VM** — zero Mac bandwidth relay, zero GPU overhead, and zero SSH `429` on Old VM:

```bash
# Dry-run crawl via Old VM REST + check New VM disk headroom (auto-resolves per-VM accounts)
colab-sync sync-vm -s <new_sess> --from <old_sess> \
  [--account <new_acct>] [--from-account <old_acct>] \
  --src /content/<old_task>/runs --src /content/<old_task>/assets --dry-run

# Launch detached zero-GPU parallel Range pull on New VM (--wait polls progress over REST)
colab-sync sync-vm -s <new_sess> --from <old_sess> \
  --src /content/<old_task>/runs --src /content/<old_task>/assets \
  --dest /content/<new_task> --wait
```

- **Why skip `hf_cache` & `venvs`**: Jupyter `/api/contents` + `/files` dereferences symlinks; copying `hf_cache` or `venvs` over HTTP duplicates `blobs/` vs `snapshots/` and flattens venv symlinks (`sync-vm` blocks `/content/hf_cache` and `/content/venvs` by default unless `--allow-unpacked-symlinks`). Pull base models via `hf` / HF Buckets and rebuild `uv venv` cleanly on the new VM.
- **Security & incremental behavior**: Refreshes Old VM's 3600s proxy JWT locally via its owning account credentials (`colab sessions`), uploads it to a `0600` ephemeral file unlinked immediately on worker startup, excludes secrets/WALs/partial files (`.hf_token`, `.netrc`, `token`, `.env`, `*.sqlite-wal`, `*.tmp`, `*.part`), and skips already-matching destination files on delta re-runs before stopping the old VM.

## 4. Private SSH Relay

Stream small outputs (<=few hundred MB) through your host via `colab ssh --proxy-mode`. Keep SSH keys in per-user `0700` dirs (never inside VMs) and sleep 5s between SSH calls (`429`):

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -i ~/.ssh/id_ed25519 \
  -o ProxyCommand="colab ssh --proxy-mode -s <owner>-<task> -i ~/.ssh/id_ed25519" \
  root@colab "tar -cf - -C /content/outputs ." \
  | ssh -o BatchMode=yes <remote-host> "mkdir -p ~/colab_runs/<owner>/<task> && tar -xf - -C ~/colab_runs/<owner>/<task>"
```
