"""uc.opt_gpu GemmPlan.tma: the Hopper GEMM (TMA copies, wgmma, warp-specialized, persistent) chosen on sm_90 for
half operands read straight from buffers, with M and N multiples of 128 and K of 64.  Render tests need no GPU;
the exact tests need an sm_90 GPU (wgmma has no emulator)."""
import numpy as np
import pytest
from uc import Tensor, dtypes
import uc.opt_gpu as opt_gpu
from uc.renderer_cuda import render_launch
from helpers import gpu_launches, needs_cuda, skip_if_shim
from test_gemm_pipeline import LAYOUTS, bf16, half, ints, operands

pytestmark = [skip_if_shim]


def _launches(monkeypatch, make, arch=90):
  return [l for l in gpu_launches(monkeypatch, make, arch) if l.tmaps]


@pytest.mark.parametrize("a_kfast,b_kfast", LAYOUTS)
def test_tma_is_chosen_on_sm90(monkeypatch, a_kfast, b_kfast):
  def make():                     # 128 x 128 tiles would take more waves: 128 x 256
    A, B, _, _ = operands(16384, 128, 512, a_kfast, b_kfast, "CPU")
    return (A @ B).cast(dtypes.f32)
  (l,) = _launches(monkeypatch, make)
  src = render_launch(l)
  assert "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16" in src and "// uc: sm_90a" in src
  assert f", {0 if a_kfast else 1}, {0 if b_kfast else 1};" in src            # transpose bits follow the layouts
  assert l.block == 384 and l.smem <= opt_gpu.TMA_SMEM_MAX and len(l.tmaps) == 2
  ta, tb = l.tmaps
  mt = 64 if opt_gpu.GEMM_PINGPONG else 128                                    # rows per tile (ping-pong: per group)
  assert ta.box == ((64, mt) if a_kfast else (64, 64)) and tb.box == ((64, 256) if b_kfast else (64, 64))


def test_tma_not_chosen(monkeypatch):
  a, b = ints(256, 128), ints(128, 256)
  assert not _launches(monkeypatch, lambda: (half(a, "CPU") @ half(b, "CPU")).cast(dtypes.f32), arch=80)
  assert not _launches(monkeypatch, lambda: (half(a[:, :96], "CPU") @ half(b[:96], "CPU")).cast(dtypes.f32))  # K % 64
  assert not _launches(monkeypatch, lambda: (half(a, "CPU") @ half(b[:, :192], "CPU")).cast(dtypes.f32))      # N % 128
  monkeypatch.setattr(opt_gpu, "GEMM_TMA", False)
  assert not _launches(monkeypatch, lambda: (half(a, "CPU") @ half(b, "CPU")).cast(dtypes.f32))


def _sm90():
  from uc.runtime import cuda as rt
  try:
    return rt.device("CUDA").arch >= 90
  except Exception:
    return False


needs_sm90 = pytest.mark.skipif(not _sm90(), reason="needs an sm_90 GPU")


@needs_cuda
@needs_sm90
@pytest.mark.parametrize("a_kfast,b_kfast", LAYOUTS)
@pytest.mark.parametrize("M,K,N", [(128, 64, 128), (256, 192, 512), (384, 128, 640), (1024, 512, 768)])
def test_tma_exact(a_kfast, b_kfast, M, K, N):
  A, B, a, b = operands(M, K, N, a_kfast, b_kfast)
  out = (A @ B).cast(dtypes.f32).numpy()
  np.testing.assert_array_equal(out, bf16(a @ b))


@needs_cuda
@needs_sm90
def test_tma_batched():
  A, B, a, b = operands(256, 128, 256, True, False, batch=3)
  np.testing.assert_array_equal((A @ B).cast(dtypes.f32).numpy(), bf16(a @ b))


@needs_cuda
@needs_sm90
def test_tma_epilogues():
  """Fused epilogues: bias + f32 output, a transposed (m-contiguous) f32 output, and an accumulate into f32."""
  A, B, a, b = operands(256, 128, 384, True, True)
  bias = ints(384)
  y = ((A @ B).cast(dtypes.f32) + Tensor(bias, device="CUDA")).numpy()
  np.testing.assert_array_equal(y, bf16(a @ b) + bias)
  yt = (A @ B).cast(dtypes.f32).transpose(0, 1).contiguous().numpy()
  np.testing.assert_array_equal(yt, bf16(a @ b).T)
  g0 = ints(256, 384)
  g = Tensor(g0, device="CUDA").realize()
  g.assign(g + (A @ B).cast(dtypes.f32)).realize()
  np.testing.assert_array_equal(g.numpy(), g0 + bf16(a @ b))


def test_split_k_is_planned_for_few_tiles(monkeypatch):
  def make():                      # a weight gradient: 2 x 3 tiles of 128 x 256, K = 4096: split K
    A, B, _, _ = operands(256, 4096, 768, False, False, "CPU")
    return (A @ B).cast(dtypes.f32)
  ls = gpu_launches(monkeypatch, make, 90)
  tma = [l for l in ls if l.tmaps]
  assert len(tma) == 1 and tma[0].kernel.plan.splits > 1
  monkeypatch.setattr(opt_gpu, "GEMM_SPLIT_K", False)
  whole = gpu_launches(monkeypatch, make, 90)
  assert len(ls) == len(whole) + 1 and [l.kernel.plan.splits for l in whole if l.tmaps] == [1]   # + the ordered sum


@needs_cuda
@needs_sm90
@pytest.mark.parametrize("a_kfast,b_kfast", LAYOUTS)
def test_split_k_exact(a_kfast, b_kfast):
  A, B, a, b = operands(256, 2048, 768, a_kfast, b_kfast)
  np.testing.assert_array_equal((A @ B).cast(dtypes.f32).numpy(), bf16(a @ b))
  g0 = ints(768, 256)           # a weight-gradient accumulation stored transposed, as GPT-2's backward does
  g = Tensor(g0, device="CUDA").realize()
  g.assign(g + (A @ B).cast(dtypes.f32).transpose(0, 1)).realize()
  np.testing.assert_array_equal(g.numpy(), g0 + bf16(a @ b).T)
