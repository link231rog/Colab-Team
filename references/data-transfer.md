# Data Transfer, Object Storage & Local Pull

Keep storage keys outside Colab VMs; inject HF token via stdin (`0600`) only.

## 1. Source Code (`colab-sync push`)

Clean Python `tarfile` stream (zero xattrs, excludes `data/`/logs/weights, 20 MiB cap, auto-routes account):

```bash
colab-sync push -s <sess> . [--include data/tiny.json] [--account <acct>]
# Reserve + pre-stage code/venv/weights onto shortest-ETA VM (0 GPU, >=50 GiB free guard):
colab-board reserve <next-task>
colab-sync prestage -s <target> --task <next-task> --local-dir . --script prestage.sh
```

Limit `colab upload`/`download` to `<10 MB` single files; stage datasets in object storage.

## 2. Cloud Object Storage & 30m Local Pull

`/content` wipes on stop; avoid Drive FUSE for heavy files.

| Backend | Best Fit | Notes |
| :--- | :--- | :--- |
| **HF Buckets / Hub** | <=100 GB, 0 egress, Xet | `hf://buckets/<ns>/<bkt>/<prefix>` (`hf buckets sync`), `hf://datasets\|models/<ns>/<repo>` (`hf upload`). |
| **GCS / R2 / S3** | >100 GB | US single-region GCS (`gcloud storage rsync`); `rclone` / `aws s3`. |

```bash
hf auth whoami && hf buckets create <ns>/<bkt> --private --exist-ok
colab-sync auth-hf -s <sess>   # Auto-done by launch/watch-sync/prestage; pins HF_TOKEN_PATH

# Push off-machine every 15m (>30m runs) or flush once (<=30m & pre-release)
colab-sync watch-sync -s <sess> --src /content/<task>/runs \
  --dst hf://buckets/<ns>/<bkt>/<task>/runs --every-min 15 --watch-pid-file /content/<task>/train.pid
colab-sync watch-sync -s <sess> --src /content/<task>/outputs \
  --dst hf://buckets/<ns>/<bkt>/<task>/outputs --once

# Pull incremental outputs locally (every 30m + post-finish, 0 CU; excludes weights by default)
colab-sync pull -s <sess> --dest ./local_results/<task> [--from-vm] [--include-weights] [--analyze-cmd "<cmd>"]
```

## 3. Direct VM-to-VM (`colab-sync sync-vm`)

Cross-VM transfer over HTTPS Proxy (`Range` streams, zero Mac relay, zero SSH on old VM; skips `/content/hf_cache` & `/content/venvs` symlinks):

```bash
colab-sync sync-vm -s <new> --from <old> --src /content/<old>/runs --dest /content/<new>/runs [--dry-run | --wait]
```

## 4. Private SSH Relay (<=few hundred MB)

```bash
ssh -o BatchMode=yes -i ~/.ssh/id_ed25519 \
  -o ProxyCommand="colab ssh --proxy-mode -s <sess> -i ~/.ssh/id_ed25519" \
  root@colab "tar -cf - -C /content/outputs ." | tar -xf - -C ./local_outputs
```
