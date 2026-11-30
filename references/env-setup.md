# Colab Runtime & Dependency Setup

## 1. Inspect Preinstalled Stack First

Colab GPUs ship with CUDA, `uv`, `torch`/`torchvision`/`torchaudio`/`triton`, `transformers`, `huggingface_hub`, `accelerate`, `peft`, `datasets`, `safetensors`, `numpy`, `pandas`, `pyarrow`. Check versions before installing:

```bash
python3 - << 'PYEOF'
import sys, torch
print("python:", sys.version.split()[0], "torch:", torch.__version__, "cuda:", torch.version.cuda, "avail:", torch.cuda.is_available())
for mod in ["torchvision", "torchaudio", "transformers", "huggingface_hub", "accelerate", "peft", "datasets", "vllm", "torchao"]:
    try:
        m = __import__(mod)
        print(f"  {mod}: {getattr(m, '__version__', 'installed')}")
    except Exception as e:
        print(f"  {mod}: MISSING ({type(e).__name__})")
PYEOF
```

## 2. Protect Preinstalled `torch` & CUDA

- Always pass `--system` to `uv pip install` (no active `.venv`).
- Never run global `-U` on requirements pulling `torch` (causes CUDA ABI mismatches). Pin preinstalled PyTorch first:
  ```bash
  python3 - << 'PYEOF' > /tmp/torch-pin.txt
  import importlib.metadata as m
  for pkg in ("torch", "torchvision", "torchaudio"):
      try:
          print(f"{pkg}=={m.version(pkg)}")
      except m.PackageNotFoundError:
          pass
  PYEOF

  uv pip install --system -c /tmp/torch-pin.txt <pkg1> <pkg2>
  uv pip install --system --no-deps -e /content/my_pkg
  ```
- Upgrade single pure-Python packages carefully; verify `huggingface_hub`/`fsspec` stay compatible.

## 3. Runtime Pitfalls

- **`peft` vs `torchao`**: Incompatible preinstalled `torchao` triggers `ImportError` in `peft`. Uninstall (`uv pip uninstall --system torchao`) if unused, or upgrade to match and re-test imports.
- **Isolate heavy stacks (`vllm`)**: Put `vllm` in a separate venv so system PyTorch stays intact:
  ```bash
  uv venv /content/.venv-vllm
  uv pip install --python /content/.venv-vllm/bin/python vllm
  /content/.venv-vllm/bin/python /content/proj/serve_or_eval.py
  ```
- **JIT warmup**: First-run Triton/FlashInfer compiles (especially Blackwell `G4`) keep CPU high and GPU low for minutes; check logs before killing.
- **CUDA C++ extensions**: Confirm wheel fit via `--only-binary=:all:` (`flash-attn`, `bitsandbytes`, `causal-conv1d`); avoid long `nvcc` builds on billed GPUs.
- **Shared disk**: `/root/.cache` and `/content` share one volume. Delete finished model caches and keep >15% free:
  ```bash
  du -sh /root/.cache/huggingface /content/* 2>/dev/null
  rm -rf /root/.cache/huggingface/hub/models--<org>--<finished-model>
  ```

## 4. 3-Second Post-Install Smoke Test

Run before downloading large weights or starting training:

```bash
python3 - << 'PYEOF'
import torch, transformers
assert torch.cuda.is_available(), "CUDA unavailable"
print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, "cuda:", torch.version.cuda)
from transformers import AutoProcessor  # Checks torch/torchvision/torchaudio CUDA alignment
print("AutoProcessor OK")
PYEOF
```
