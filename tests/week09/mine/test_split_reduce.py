"""uc.opt_gpu `split`: column sums (reductions that read along an output axis, with too few outputs to fill the
GPU) cut into slices across blocks, then summed in order.  Mapping choice needs no GPU; the numerics run on a GPU
or with UC_CUDA_EMU=1."""
import numpy as np
import pytest
from uc import Tensor, dtypes
from uc.opt_gpu import optimize_kernel_gpu
from uc.runtime import cpu
from helpers import close, needs_cuda, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(13)


def kinds(monkeypatch, make):
  ks = []
  orig = cpu.compile_kernel
  with monkeypatch.context() as m:
    m.setattr(cpu, "compile_kernel", lambda k, d: (ks.append(k), orig(k, d))[1])
    make().realize()
  return [optimize_kernel_gpu(k, 90).kind for k in ks]


def f32(*s): return rng.standard_normal(s).astype(np.float32)


def test_which_reductions_split(monkeypatch):
  x = Tensor(f32(8, 256, 192))
  h = lambda *s: Tensor(f32(*s)).cast(dtypes.bf16)
  assert kinds(monkeypatch, lambda: x.sum(axis=(0, 1))) == ["split"]                         # a bias gradient
  assert kinds(monkeypatch, lambda: (x * x).sum(axis=(0, 1))) == ["split"]                   # a layernorm weight gradient
  q, k, v = h(4, 256, 64), h(4, 256, 64), h(4, 256, 64)                                      # concatenated pieces
  assert kinds(monkeypatch, lambda: Tensor.cat(q, k, v, dim=-1).cast(dtypes.f32).sum(axis=(0, 1))) == ["split"]
  hs = h(4, 3, 256, 64)                                                                      # head-split (B, H, T, D) read as (B, T, H*D)
  assert kinds(monkeypatch, lambda: hs.permute(0, 2, 1, 3).reshape(4, 256, 192).cast(dtypes.f32).sum(axis=(0, 1))) == ["split"]
  st, g = Tensor(f32(8, 256, 1)).realize(), Tensor(f32(8, 256, 192)).realize()               # per-row statistics:
  assert kinds(monkeypatch, lambda: ((x - st) * g).sum(axis=(0, 1))) == ["split"]             # contiguous along rows,
  mu, var = Tensor(f32(8, 256, 1)).realize(), Tensor(f32(8, 256, 1)).realize()               # two of them tie with x, g:
  assert kinds(monkeypatch, lambda: (h(8, 256, 192).cast(dtypes.f32) * ((x - mu / 768) * (var / 768 + 1e-5).rsqrt()))
               .sum(axis=(0, 1))) == ["split"]                                               # only column-varying loads count
  assert kinds(monkeypatch, lambda: x.sum(axis=-1)) == ["row"]                               # but outvoted by x and g
  assert kinds(monkeypatch, lambda: Tensor(f32(8, 40)).sum(axis=0)) != ["split"]             # too short to be worth it


@needs_cuda
@pytest.mark.parametrize("shape", [(16, 1024, 96), (3, 777, 130), (2049, 33)])
def test_split_column_sum(shape):
  x = f32(*shape)
  axes = tuple(range(len(shape) - 1))
  got = Tensor(x, device="CUDA").sum(axis=axes).numpy()
  close(got, x.astype(np.float64).sum(axis=axes), atol=1e-3, rtol=1e-4)


@needs_cuda
def test_split_epilogue_bf16_and_determinism():
  x, g = f32(16, 512, 192), f32(16, 512, 192)
  X, G = (Tensor(a, device="CUDA").cast(dtypes.bf16) for a in (x, g))
  make = lambda: ((X.cast(dtypes.f32) * G.cast(dtypes.f32)).sum(axis=(0, 1)) * 0.5 + 1.0).numpy()
  got = make()
  xr, gr = (Tensor(a).cast(dtypes.bf16).cast(dtypes.f32).numpy().astype(np.float64) for a in (x, g))
  close(got, (xr * gr).sum(axis=(0, 1)) * 0.5 + 1.0, atol=2e-3, rtol=1e-4)
  assert all(np.array_equal(got, make()) for _ in range(3))              # slices summed in a fixed order


@needs_cuda
def test_split_head_split_layout():
  hs = f32(4, 3, 512, 64)
  got = Tensor(hs, device="CUDA").permute(0, 2, 1, 3).reshape(4, 512, 192).sum(axis=(0, 1)).numpy()
  close(got, hs.transpose(0, 2, 1, 3).reshape(4, 512, 192).astype(np.float64).sum(axis=(0, 1)), atol=1e-3, rtol=1e-4)


def test_short_rows_take_a_warp_each(monkeypatch):
  """Many short rows (attention's delta = rowsum(dO * O)): one warp per row, 8 rows per block."""
  do, o = Tensor(f32(65536, 64)).cast(dtypes.bf16).realize(), Tensor(f32(65536, 64)).realize()
  assert kinds(monkeypatch, lambda: (do.cast(dtypes.f32) * o).sum(axis=-1)) == ["warp_row"]
  assert kinds(monkeypatch, lambda: Tensor(f32(65536, 768)).sum(axis=-1)) == ["row"]          # long rows: a block each
  assert kinds(monkeypatch, lambda: Tensor(f32(512, 64)).sum(axis=-1)) == ["row"]             # too few rows to fill the GPU


@needs_cuda
@pytest.mark.parametrize("rows,width", [(65536, 64), (8192, 200), (16384, 33)])
def test_warp_row_values(rows, width):
  x, y = f32(rows, width), f32(rows, width)
  got = (Tensor(x, device="CUDA") * Tensor(y, device="CUDA")).sum(axis=-1).numpy()
  close(got, (x.astype(np.float64) * y).sum(axis=-1), atol=1e-4, rtol=1e-5)
  m = Tensor(x, device="CUDA").max(axis=-1).numpy()
  np.testing.assert_array_equal(m, x.max(axis=-1))
