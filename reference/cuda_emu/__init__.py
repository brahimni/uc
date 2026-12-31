"""Run uc's CUDA backend without a GPU: a stand-in libcuda + libnvrtc (emu.cpp) that executes kernels on the CPU.

    UC_CUDA_EMU=1 pytest tests/week08 tests/week09          # tests/conftest.py calls enable()
    UC_CUDA_EMU=1 UC_DEVICE=CUDA pytest tests/week06

It checks that generated kernels are *correct*.  It says nothing about speed, and it doesn't see PTX.  For that, save the
kernels with UC_EMU_SAVE=dir and compile them with the real NVRTC (needs no GPU either): python tools/check_cuda.py dir
Settings: UC_EMU_THREADS (OS threads), UC_EMU_SEED (thread order), UC_EMU_ARCH (compute capability, default 80), UC_EMU_GPUS.
"""
import hashlib, os, pathlib, subprocess

HERE = pathlib.Path(__file__).resolve().parent


def build() -> pathlib.Path:
  cache = pathlib.Path(os.environ.get("UC_CACHE_DIR") or pathlib.Path.home() / ".cache" / "uc") / "emu"
  cache.mkdir(parents=True, exist_ok=True)
  os.environ["UC_EMU_CACHE"] = str(cache)
  version = int(hashlib.sha256((HERE / "emu.cpp").read_bytes() + (HERE / "shim.h").read_bytes()).hexdigest()[:7], 16)
  lib = cache / f"libuc_cuda_emu_{version}.so"
  if not lib.exists():
    tmp = lib.with_suffix(f".{os.getpid()}.tmp")
    subprocess.run(["clang++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC", "-pthread", f"-DUC_EMU_VERSION={version}",
                    f'-DUC_EMU_SHIM="{HERE / "shim.h"}"', str(HERE / "emu.cpp"), "-o", str(tmp), "-ldl"], check=True)
    os.replace(tmp, lib)
  return lib


def enable() -> None:
  """Point uc at the emulator.  Call before the first use of a CUDA device."""
  os.environ["UC_LIBCUDA"] = os.environ["UC_LIBNVRTC"] = str(build())
  if save := os.environ.get("UC_EMU_SAVE"):
    from uc.runtime import cuda
    out, load = pathlib.Path(save), cuda._Device.function
    out.mkdir(parents=True, exist_ok=True)
    def function(dev, src):
      (out / f"{hashlib.sha256(src.encode()).hexdigest()[:16]}.cu").write_text(src)
      return load(dev, src)
    cuda._Device.function = function


def patch_torch() -> None:
  """Let tests written for torch + a GPU make their reference data on the CPU: device="cuda" means the CPU."""
  try:
    import torch
  except ImportError:
    return
  def on_cpu(fn):
    def wrapped(*args, device=None, **kw):
      return fn(*args, **kw) if device is None or str(device).startswith("cuda") else fn(*args, device=device, **kw)
    return wrapped
  torch.cuda.is_available, torch.cuda.synchronize = lambda: True, lambda *a: None
  for name in ("randn", "rand", "tensor", "zeros", "ones"):
    setattr(torch, name, on_cpu(getattr(torch, name)))
  to = torch.Tensor.to
  is_cuda = lambda a: isinstance(a, (str, torch.device)) and str(a).startswith("cuda")
  torch.Tensor.to = lambda self, *a, **kw: to(self, *("cpu" if is_cuda(x) else x for x in a), **{k: "cpu" if is_cuda(v) else v for k, v in kw.items()})
