# Data Transfer, Object Storage & Archive Relay

Keep storage secrets separate from your Colab account; inject via `stdin` or runtime env vars only.

## 1. Source Code Sync (1-2s, Source Only)

Prefer `colab-sync push` — it builds a clean tarball via Python stdlib `tarfile` (zero macOS `LIBARCHIVE.xattr.*` warnings), excludes `data/`, logs, runs, checkpoints, and large binaries by default, and blocks accidental `>20 MiB` payloads before opening SSH:

```bash
colab-sync push -s <owner>-<task> .                       # Defaults to /content/<owner>-<task>
colab-sync push -s <owner>-<task> . --include data/tiny.json --max-mb 20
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
| **HF Hub / Buckets** | <=100 GB private, 0 egress, Xet dedup | Prefix `<owner>/<task>`. `hf sync` Buckets for overwrites; dataset repos for `--every` commits. |
| **GCS** | >100 GB or GCP credits | Single-region US bucket (`us-central1`/`us-west1`/`us-east5`); pass bucket SA JSON via stdin (`umask 077`) to `/tmp/gcs-sa.json`, run `gcloud storage rsync`. |
| **R2 / S3** | >100 GB (R2 = 0 egress) | Bucket-scoped S3 creds with `rclone` or `s3fs`. |

```bash
# Stage offline at 0 CU via HF Buckets
hf buckets create <org_or_user>/<bucket> --private --exist-ok
hf sync ./sharded_data hf://buckets/<org_or_user>/<bucket>/<owner>/<task>/data

# Pass fine-grained HF token via stdin BEFORE weight/data pulls (0600, prevents anonymous Hub throttling)
hf auth token | colab ssh -s <owner>-<task> -- 'mkdir -p ~/.cache/huggingface && umask 077 && cat > ~/.cache/huggingface/token'

# Pull processed data onto /content SSD; filter unused weight formats with ignore_patterns
command -v hf >/dev/null || uv pip install --system -q huggingface_hub
hf sync hf://buckets/<org_or_user>/<bucket>/<owner>/<task>/data /content/data
# snapshot_download(..., ignore_patterns=["*.gguf", "original/*", "*.msgpack"])
hf sync /content/outputs hf://buckets/<org_or_user>/<bucket>/<owner>/<task>/outputs
```

- **`.parquet` shards (<=80 GB / multi-epoch)**: Copy to `/content` SSD before training (avoid random FUSE reads).
- **WebDataset `.tar` shards (>100 GB)**: Stream sequentially or mount cached (`gcsfuse` / `rclone mount --vfs-cache-mode full`); pack loose files into `.tar`.

## 3. Private SSH Relay

Stream small outputs (<=few hundred MB) through your host via `colab ssh --proxy-mode`. Keep SSH keys in per-user `0700` dirs (never inside VMs) and sleep 5s between SSH calls (`429`):

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -i ~/.ssh/id_ed25519 \
  -o ProxyCommand="colab ssh --proxy-mode -s <owner>-<task> -i ~/.ssh/id_ed25519" \
  root@colab "tar -cf - -C /content/outputs ." \
  | ssh -o BatchMode=yes <remote-host> "mkdir -p ~/colab_runs/<owner>/<task> && tar -xf - -C ~/colab_runs/<owner>/<task>"
```
