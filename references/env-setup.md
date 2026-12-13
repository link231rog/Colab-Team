# Colab Runtime & Dependency Setup

## 1. Protect Preinstalled `torch` & CUDA

Inspect before installing; avoid `colab install` (unpinned) and global `-U`:

```bash
python3 - << 'PYEOF' > /tmp/torch-pin.txt
import importlib.metadata as m
for p in ("torch", "torchvision", "torchaudio"):
    try: print(f"{p}=={m.version(p)}")
    except m.PackageNotFoundError: pass
PYEOF
uv pip install --system -c /tmp/torch-pin.txt <pkgs>
uv pip install --system --no-deps -e /content/<owner>-<task>
```

## 2. Runtime Pitfalls & Co-Residency Isolation

- **`vllm` / `sglang` Python 3.12 venv**: Colab >=3.13 breaks Rust/C++ wheels; pin `/usr/bin/python3.12`:
  ```bash
  uv venv --python /usr/bin/python3.12 /content/venvs/<owner>-<proj>
  uv pip install --python /content/venvs/<owner>-<proj>/bin/python vllm
  ```
- **Isolate everything per project**: Put code/logs/tmp/ckpts in `/content/<owner>-<task>` (`TMPDIR=/content/<owner>-<task>/tmp`), share only `/content/hf_cache` and `/content/jit_cache`.
- **Pin `HF_TOKEN_PATH`**: Always export `HF_HOME=/content/hf_cache HF_TOKEN_PATH="$HOME/.cache/huggingface/token"` together (`launch`/`watch-sync`/`prestage` auto-inject `0600` token + pin it). Scrub tokens before `yield`/`finish` on shared boards; never delete peer dirs.
- **`peft` vs `torchao`**: Incompatible preinstalled `torchao` breaks `peft` import — uninstall `torchao` if unused or match versions.
- **Fast CUDA wheels**: Check binary fit (`uv pip install --system --dry-run --only-binary=:all: causal-conv1d flash-attn`) to avoid slow `nvcc` builds or silent PyTorch fallback.
- **Arch-keyed JIT cache**: Skip 5–7m cold Triton/FlashInfer compiles on `G4` (`sm_120`) / `A100` (`sm_80`):
  ```bash
  colab-sync jit-load -s <sess> --remote hf://buckets/<org>/<bkt>/jit_cache --pkg sglang
  colab-sync jit-save -s <sess> --remote hf://buckets/<org>/<bkt>/jit_cache --pkg sglang
  ```
- **Shared disk**: `/root/.cache` and `/content` share one volume; prune only own finished model blobs if free `<15%`.

## 3. 3s Post-Install Smoke Test

```bash
python3 - << 'PYEOF'
import torch, transformers
assert torch.cuda.is_available()
from transformers import AutoProcessor
print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, "cuda:", torch.version.cuda)
PYEOF
```
