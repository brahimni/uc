"""uc.opt_gpu._map_vec: elementwise kernels where each thread handles 16 bytes of the output (8 halves or 4 floats)
as vectors.  Contiguous loads become vector loads; others stay scalar.  Mapping and rendering need no GPU; the
values are checked on a GPU."""
import numpy as np
import pytest
import uc.opt_gpu as opt_gpu
from uc import Tensor, dtypes
from uc.renderer_cuda import render_launch
from helpers import gpu_launches, needs_cuda, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(31)


def f32(*s): return rng.standard_normal(s).astype(np.float32)


def test_bias_add_reads_and_writes_vectors(monkeypatch):
  a, b = Tensor(f32(1024, 3072)).cast(dtypes.bf16).realize(), Tensor(f32(3072)).realize()
  (l,) = gpu_launches(monkeypatch, lambda: ((a.cast(dtypes.f32) + b) * 2.0).cast(dtypes.bf16), 90)
  assert l.grid == 1024 * 3072 // (8 * 256 * opt_gpu.MAP_UNROLL)
  assert render_launch(l).count("*(uint4 *)&b") == 1 + 2 + 1   # the bf16 input, the f32 bias (32 bytes), the output


def test_f32_output_takes_four(monkeypatch):
  x, y = Tensor(f32(512, 768)).realize(), Tensor(f32(512, 768)).cast(dtypes.bf16).realize()
  (l,) = gpu_launches(monkeypatch, lambda: x + y.cast(dtypes.f32), 90)
  assert l.grid * l.block * 4 * (opt_gpu.MAP_UNROLL if l.grid * l.block * 4 * opt_gpu.MAP_UNROLL == 512 * 768 else 1) == 512 * 768
  assert "uint4" in render_launch(l)


def test_only_contiguous_accesses_are_vectors(monkeypatch):
  x = Tensor(f32(256, 768)).realize()
  (l,) = gpu_launches(monkeypatch, lambda: x.transpose(0, 1) * 2.0, 90)
  assert render_launch(l).count("*(uint4 *)&b") == 1          # the store; the transposed read stays scalar
  (l,) = gpu_launches(monkeypatch, lambda: Tensor(f32(4096, 771)) * 3.0, 90)
  assert "uint4" not in render_launch(l)                      # rows of 771 floats: no 16-byte vectors


def test_vec_off(monkeypatch):
  monkeypatch.setattr(opt_gpu, "MAP_VEC", False)
  a = Tensor(f32(1024, 3072)).realize()
  (l,) = gpu_launches(monkeypatch, lambda: a * 2.0, 90)
  assert "uint4" not in render_launch(l)


def bf16(x):
  u = x.astype(np.float32).view(np.uint32)
  return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16).astype(np.uint32).view(np.float32)


@needs_cuda
@pytest.mark.parametrize("shape", [(64, 3072), (8, 128, 768), (2048, 64)])
def test_values(shape):
  a, b, c = f32(*shape), f32(shape[-1]), f32(*shape[:-1], 1)
  A, B, C = (Tensor(v, device="CUDA") for v in (a, b, c))
  ah = A.cast(dtypes.bf16).realize()
  got = ((ah.cast(dtypes.f32) + B) * C).cast(dtypes.bf16).cast(dtypes.f32).numpy()   # row and column broadcasts
  np.testing.assert_array_equal(got, bf16((bf16(a) + b) * c))
  np.testing.assert_array_equal((A * 2.0 + B).numpy(), a * 2.0 + b)                  # f32 out
  t = A.reshape(-1, shape[-1]).transpose(0, 1).contiguous().numpy()                  # vector store, scalar loads
  np.testing.assert_array_equal(t, a.reshape(-1, shape[-1]).T)
  np.testing.assert_array_equal(A[..., 8:].contiguous().numpy(), a[..., 8:])         # rows start 8 floats in


def test_column_sum_slices_read_vectors(monkeypatch):
  """split's slice kernels: a serial row loop per output.  With lanes, the renderer runs the row loop outside the
  lanes (an accumulator per lane), so each row step is one vector load; each lane adds its rows in the same order."""
  x = Tensor(f32(8, 4096, 768)).realize()
  ls = gpu_launches(monkeypatch, lambda: x.sum(axis=(0, 1)), 90)
  src = render_launch(ls[0])
  assert "uc_acc" in src and src.count("*(uint4 *)&b") == 2         # the row's 4 columns in, the 4 partials out


@needs_cuda
@pytest.mark.parametrize("shape", [(16, 1024, 768), (4, 512, 2304), (64, 1000, 64)])
def test_column_sums_on_gpu(shape):
  """Against float64: the slice count depends on the lane count, so vector and scalar runs group the additions
  differently, and neither is bit-equal to the other."""
  x = f32(*shape)
  got = Tensor(x, device="CUDA").sum(axis=(0, 1)).numpy()
  np.testing.assert_allclose(got, x.astype(np.float64).sum(axis=(0, 1)), rtol=1e-4, atol=1e-3)
