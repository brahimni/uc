"""Programmatic dependent launch (sm_90): kernels are launched with PROGRAMMATIC_STREAM_SERIALIZATION and each waits
for the grid ahead of it (griddepcontrol.wait) before touching memory, so only the launch overlaps the previous
kernel's tail.  The render test needs no GPU; the chain test needs an sm_90 GPU."""
import numpy as np
import pytest
from uc import Tensor
from uc.renderer_cuda import render_launch
from helpers import gpu_launches, needs_cuda, skip_if_shim

pytestmark = [skip_if_shim]


def _sm90() -> bool:
  try:
    import uc.runtime.cuda as rt
    return rt.device("CUDA").arch >= 90
  except Exception:
    return False


def test_every_kernel_waits_before_memory(monkeypatch):
  def make():
    x = Tensor(np.arange(1024, dtype=np.float32).reshape(32, 32), device="CPU")
    return (x * 2.0 + 1.0).sum(axis=1)
  for l in gpu_launches(monkeypatch, make, 90):
    src = render_launch(l)
    body = src[src.index("kernel("):]
    wait = body.index("griddepcontrol.wait")
    assert "__CUDA_ARCH__ >= 900" in body[:wait]
    assert not any(t in body[:wait] for t in ("[v", "= b", "uc_cp16", "uc_tma"))      # nothing read before it


@needs_cuda
@pytest.mark.skipif(not _sm90(), reason="needs an sm_90 GPU")
def test_dependent_chain_is_ordered():
  """300 dependent kernels, each reading what the one before wrote: any overlap of memory access would break it."""
  import uc.runtime.cuda as rt
  assert rt._PDL and rt.device("CUDA").drv.has_launch_ex
  a = np.linspace(-1, 1, 1 << 16, dtype=np.float32)
  x, ref = Tensor(a, device="CUDA").realize(), a.copy()
  for i in range(300):
    x = (x * 0.5 + float(i % 7)).realize()
    ref = ref * np.float32(0.5) + np.float32(i % 7)
  np.testing.assert_array_equal(x.numpy(), ref)
  y, ref = Tensor(a, device="CUDA").realize(), a.copy()
  for i in range(60):                        # other mappings too: transposing copies and row reductions
    y = (y.reshape(256, 256).transpose().contiguous().reshape(-1) + 1.0).realize()
    ref = (ref.reshape(256, 256).T.reshape(-1) + np.float32(1.0)).astype(np.float32)
    if i % 10 == 9:
      y = (y.reshape(256, 256) - y.reshape(256, 256).max(axis=1, keepdim=True)).reshape(-1).realize()
      ref = (ref.reshape(256, 256) - ref.reshape(256, 256).max(axis=1, keepdims=True)).reshape(-1)
  np.testing.assert_array_equal(y.numpy(), ref)
