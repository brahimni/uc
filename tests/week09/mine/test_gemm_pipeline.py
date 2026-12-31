"""uc.opt_gpu GemmPlan.direct: the cp.async, two-stage tensor-core GEMM for operands read straight from half buffers.
Four layouts (A contiguous along k or m, B along k or n), batches, and the cases that must fall back to the general
kernel.  The render tests need no GPU; the rest run on a GPU or with UC_CUDA_EMU=1."""
import numpy as np
import pytest
from uc import Tensor, dtypes
import uc.opt_gpu as opt_gpu
from uc.renderer_cuda import render_launch
from helpers import gpu_launches, needs_cuda, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(12)


def ints(*s):     # small integers: every product and partial sum is exact in bf16 x bf16 -> f32
  return rng.integers(-4, 5, s).astype(np.float32)


def bf16(x):      # a bf16 matmul's result is bf16: round like uc's uc_f32_to_bf16 (to nearest, ties to even)
  bits = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
  return (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32).reshape(x.shape)


def half(x, device="CUDA"):
  return Tensor(np.ascontiguousarray(x), device=device).cast(dtypes.bf16).realize()


def operands(M, K, N, a_kfast, b_kfast, device="CUDA", batch=None):
  """A (M, K) and B (K, N) as uc tensors stored in the requested layout, and their values."""
  pre = () if batch is None else (batch,)
  a = ints(*pre, M, K) if a_kfast else ints(*pre, K, M).swapaxes(-1, -2)
  b = ints(*pre, N, K).swapaxes(-1, -2) if b_kfast else ints(*pre, K, N)
  A = half(a if a_kfast else a.swapaxes(-1, -2), device)
  B = half(b.swapaxes(-1, -2) if b_kfast else b, device)
  if not a_kfast:
    A = A.transpose(-1, -2)
  if b_kfast:
    B = B.transpose(-1, -2)
  return A, B, a, b


def _src(monkeypatch, make, arch=80):
  return "\n".join(render_launch(l) for l in gpu_launches(monkeypatch, make, arch))


PIPE = "uc_cp16(SA["                    # a call in a kernel body (the preamble defines uc_cp16 for every kernel)
LAYOUTS = [(True, True), (True, False), (False, True), (False, False)]


@pytest.mark.parametrize("a_kfast,b_kfast", LAYOUTS)
def test_pipeline_is_chosen_for_each_layout(monkeypatch, a_kfast, b_kfast):
  def make():
    A, B, _, _ = operands(128, 64, 256, a_kfast, b_kfast, "CPU")
    return (A @ B).cast(dtypes.f32)
  src = _src(monkeypatch, make)
  assert PIPE in src and "uc_cp_wait<1>();" in src
  assert ("uc_load_a(a[i]" in src) == a_kfast and ("uc_load_at(a[i]" in src) != a_kfast
  assert ("uc_load_b(b[j]" in src) == b_kfast and ("uc_load_bt(b[j]" in src) != b_kfast


def test_pipeline_falls_back(monkeypatch):
  def src(make):
    return _src(monkeypatch, make)
  a, b = ints(130, 64), ints(64, 128)
  # M not a multiple of the tile
  assert PIPE not in src(lambda: (half(a, "CPU") @ half(b, "CPU")).cast(dtypes.f32))
  # computed operand (not a plain load): the general kernel stages it through registers
  assert PIPE not in src(lambda: ((half(a[:128], "CPU") * 2.0).cast(dtypes.bf16) @ half(b, "CPU")).cast(dtypes.f32))
  # a flipped view walks memory backwards: not 16-byte rows
  assert PIPE not in src(lambda: (half(a[:128], "CPU").flip(1) @ half(b, "CPU")).cast(dtypes.f32))
  # a view starting at an odd offset: rows not 16-byte aligned
  assert PIPE not in src(lambda: (half(ints(128, 65), "CPU")[:, 1:] @ half(b, "CPU")).cast(dtypes.f32))
  monkeypatch.setattr(opt_gpu, "GEMM_PIPE", False)
  assert PIPE not in src(lambda: (half(a[:128], "CPU") @ half(b, "CPU")).cast(dtypes.f32))


@needs_cuda
@pytest.mark.parametrize("a_kfast,b_kfast", LAYOUTS)
@pytest.mark.parametrize("M,K,N", [(128, 32, 128), (256, 96, 128), (64, 64, 384)])
def test_pipeline_exact(a_kfast, b_kfast, M, K, N):
  A, B, a, b = operands(M, K, N, a_kfast, b_kfast)
  assert np.array_equal((A @ B).cast(dtypes.f32).numpy(), bf16(a @ b))


@needs_cuda
@pytest.mark.parametrize("a_kfast,b_kfast", [(True, False), (False, True)])
def test_pipeline_batched_with_epilogue(a_kfast, b_kfast):
  A, B, a, b = operands(128, 64, 128, a_kfast, b_kfast, batch=3)
  bias = ints(128)
  got = ((A @ B).cast(dtypes.f32) + Tensor(bias, device="CUDA")).relu().numpy()
  assert np.array_equal(got, np.maximum(bf16(a @ b) + bias, 0))
