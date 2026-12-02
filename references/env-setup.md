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
- **Avoid `colab install` for heavy ML deps**: Upstream `colab install` runs unpinned `uv pip install --system` and silently falls back to unconstrained `pip install`, risking CUDA/PyTorch ABI breakage.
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
- **Isolate heavy inference stacks (`vllm` / `sglang`) on Python `3.12`**: Newer Colab images default to Python `3.13+`, where Rust/C++ deps (e.g. `outlines-core`) often lack cp313 wheels and fail with `error: can't find Rust compiler`. Pin `--python /usr/bin/python3.12` (or `--python 3.12`) for isolated serving venvs:
  ```bash
  uv venv --python /usr/bin/python3.12 /content/.venv-serve
  uv pip install --python /content/.venv-serve/bin/python vllm   # or "sglang[all]"
  /content/.venv-serve/bin/python /content/proj/serve_or_eval.py
  ```
- **Parallel detached setup**: Run independent setup tracks concurrently (system train deps + isolated serving venv + authenticated HF weight download) inside one setup script launched via `colab-sync launch -s <owner>-<task> setup.sh`. Never run long setup attached to foreground `colab ssh ... | tee` (a WebSocket drop kills the process), and never combine `cat > setup.sh && nohup ... &` in one `&&` chain (`&` binds looser than `&&`, leaving a 0-byte script).
- **JIT warmup & persistent arch-keyed JIT cache**: First-run Triton / FlashInfer / TVM-FFI `nvcc` compiles (especially FP8 Marlin on `A100` `sm_80` or Blackwell `G4` `sm_120`) can stall cold boots for 5-7m at 0% GPU util. Persist compiled caches keyed by `(sm_arch, cuda, py, pkg_ver)` to object storage once warm, and restore on future cold VMs (`jit-load` exits `0` cleanly on miss):
  ```bash
  # Restore before engine/train boot (safe no-op on first run or after CUDA/version bump)
  colab-sync jit-load -s <owner>-<task> --remote hf://buckets/<org>/<bucket>/jit_cache --pkg sglang
  # Save once warm (auto-keys sm<CC>-cu<ver>-py<xy>-<pkg><ver> to prevent cross-arch ABI mismatch)
  colab-sync jit-save -s <owner>-<task> --remote hf://buckets/<org>/<bucket>/jit_cache --pkg sglang
  ```
- **CUDA C++ extensions & fast-kernel check**: Probe prebuilt wheel fit via `uv pip install --system --dry-run --only-binary=:all: <pkg>` (`flash-attn`, `bitsandbytes`, `causal-conv1d`); avoid long `nvcc` builds on billed GPUs, and verify fast kernels in the smoke test (especially `causal_conv1d` / `flash_linear_attention` for hybrid linear-attention models so runs do not silently fall back to slow reference PyTorch).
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
