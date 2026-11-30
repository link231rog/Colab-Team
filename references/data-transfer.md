# Data Transfer, Object Storage & Archive Relay

Keep storage secrets separate from your Colab account; inject via `stdin` or runtime env vars only.

## 1. Source Code Sync (1-2s)

```bash
tar --exclude=.git --exclude=.venv --exclude=__pycache__ --exclude='*.pt' -czf - . \
  | colab ssh -s <owner>-<task> -- 'mkdir -p /content/<owner>-<task> && tar -xzf - -C /content/<owner>-<task>'
```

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

# Pass fine-grained token via stdin (0600, wiped on VM stop)
hf auth token | colab ssh -s <owner>-<task> -- 'mkdir -p ~/.cache/huggingface && umask 077 && cat > ~/.cache/huggingface/token'

# Pull to /content SSD and sync checkpoints out (download locally after stopping VM)
command -v hf >/dev/null || uv pip install --system -q huggingface_hub
hf sync hf://buckets/<org_or_user>/<bucket>/<owner>/<task>/data /content/data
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
