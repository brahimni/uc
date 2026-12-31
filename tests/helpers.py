"""Shared helpers for the Python tests (weeks 6+)."""
import os, time
import numpy as np
import pytest

def get_device() -> str: return os.environ.get("UC_DEVICE", "CPU")
DEVICE = get_device()

skip_if_shim = pytest.mark.skipif("os.environ.get('UC_TORCH_SHIM') == '1'", reason="needs a real compiler (kernel counts / perf)")

def torch_or_skip():
  return pytest.importorskip("torch")

def has_cuda():
  try:
    import torch
    return torch.cuda.is_available()
  except ImportError:
    return False

needs_cuda = pytest.mark.skipif(not has_cuda(), reason="needs an NVIDIA GPU (and torch for reference timings)")
perf = pytest.mark.perf          # deselect with -m "not perf"
slow = pytest.mark.slow          # deselect with -m "not slow"
models = pytest.mark.models      # needs uc/models/*.py, which you write; deselect with -m "not models"

def close(a, b, atol=1e-5, rtol=1e-4, equal_nan=False):
  a = a.numpy() if hasattr(a, "numpy") and not isinstance(a, np.ndarray) else a
  b = b.numpy() if hasattr(b, "numpy") and not isinstance(b, np.ndarray) else b
  np.testing.assert_allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64),
                             atol=atol, rtol=rtol, equal_nan=equal_nan)

def cuda_sync():
  import uc
  if hasattr(uc, "sync"): uc.sync("CUDA")
  try:
    import torch
    if torch.cuda.is_available(): torch.cuda.synchronize()
  except ImportError:
    pass

def bench(fn, warmup=3, iters=10, sync=None):
  """median seconds per call; `sync` is called after each call (e.g. cuda_sync)"""
  for _ in range(warmup): fn(); sync and sync()
  ts = []
  for _ in range(iters):
    t0 = time.perf_counter(); fn(); sync and sync(); ts.append(time.perf_counter() - t0)
  return float(np.median(ts))

def RefTensor():
  """The torch-backed reference implementation of the uc API (reference/torch_shim), as a class.
  Lets a test write a computation ONCE and run it on both uc and torch."""
  import importlib.util, pathlib, sys
  if "uc_torch_ref" not in sys.modules:
    p = pathlib.Path(__file__).resolve().parent.parent / "reference" / "torch_shim" / "uc" / "tensor.py"
    spec = importlib.util.spec_from_file_location("uc_torch_ref", p)
    m = importlib.util.module_from_spec(spec); sys.modules["uc_torch_ref"] = m; spec.loader.exec_module(m)
  return sys.modules["uc_torch_ref"].Tensor

def run_cuda(src, grid, block, *arrays):
  """Launch hand-written CUDA C: a `kernel` with one pointer per array.  Returns the arrays as the GPU leaves them."""
  from uc.runtime import cuda
  dev = cuda.device("CUDA")
  bufs = [cuda.upload(a, "CUDA") for a in arrays]
  step = cuda._Step(dev.function(src), grid, block, tuple(range(len(bufs))))
  cuda.exec_kernel(cuda.CompiledKernel("test", dev, (step,), (), 0, 0), dict(enumerate(bufs)))
  return [cuda.download(b).reshape(a.shape) for a, b in zip(arrays, bufs)]

def gpu_launches(monkeypatch, make, arch=80):
  """How the GPU backend maps the kernels of `make()`, a function returning a CPU tensor.  Needs no GPU."""
  from uc.opt_gpu import optimize_kernel_gpu
  from uc.runtime import cpu
  kernels, compile_kernel = [], cpu.compile_kernel
  with monkeypatch.context() as m:
    m.setattr(cpu, "compile_kernel", lambda k, d: (kernels.append(k), compile_kernel(k, d))[1])
    make().realize()
  return [l for k in kernels for l in optimize_kernel_gpu(k, arch).launches]
