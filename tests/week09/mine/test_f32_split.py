"""uc.opt_gpu._gemm_f32_split: on sm_90, an f32 GEMM runs on the bf16 tensor cores as six products of the operands'
three-way bf16 splits (x = h + m + l), summed by one bf16 TMA GEMM over K' = 6 K.  The error is f32-class: each
product of bf16 values is exact in f32, and the dropped products are below 2^-24 of the leading one."""
import numpy as np
import pytest
from uc import Tensor, dtypes
import uc.opt_gpu as opt_gpu
from uc.opt_gpu import GemmPlan
from helpers import gpu_launches, needs_cuda, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(0)


def f32(*s):
  return rng.standard_normal(s).astype(np.float32)


def _sm90():
  try:
    from uc.runtime.cuda import device
    return device("CUDA").arch >= 90
  except Exception:
    return False


# the value tests hold the split path to numpy's accuracy; before sm_90 the GEMM is the plain f32 one (serial sums)
needs_sm90 = pytest.mark.skipif(not _sm90(), reason="the bf16x6 split runs on sm_90 only")


def test_bf16_terms_rebuild_f32_exactly():
  """h + m + l == x for f32 values above 2^-110 (numpy model of the split: three roundings to bf16, exact
  subtractions).  Nearer f32's smallest normal the last remainder is subnormal and bf16 keeps 7 of its bits: an
  absolute error below 2^-126, invisible next to any normal product."""
  def bf16(v):                                  # round to nearest even, as cvt.rn.bf16.f32
    u = v.astype(np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)
  x = np.concatenate([f32(100000), f32(1000) * 1e-30, f32(1000) * 1e30])
  x = x[np.abs(x) >= 2.0**-110]
  h = bf16(x); r1 = x - h; m = bf16(r1); r2 = r1 - m; l = bf16(r2)
  assert np.array_equal(r2, l)                                     # 24 mantissa bits = 8 + 8 + 8: nothing is left
  assert np.array_equal((h.astype(np.float64) + m + l).astype(np.float32), x)


def test_f32_gemm_lowers_to_splits_and_one_bf16_gemm(monkeypatch):
  def make():
    return Tensor(f32(1024, 256)) @ Tensor(f32(256, 512))
  ls = gpu_launches(monkeypatch, make, 90)
  gemms = [l for l in ls if isinstance(l.kernel.plan, GemmPlan)]
  assert len(ls) == 3 and len(gemms) == 1
  p = gemms[0].kernel.plan
  assert p.tma and p.half == dtypes.bf16 and p.K == 6 * 256 and p.f32_terms == 6 and p.flops == 2 * 1024 * 512 * 256


def test_simt_flag_and_older_gpus_keep_f32(monkeypatch):
  make = lambda: Tensor(f32(1024, 256)) @ Tensor(f32(256, 512))
  assert all(not isinstance(l.kernel.plan, GemmPlan) or l.kernel.plan.half is None for l in gpu_launches(monkeypatch, make, 80))
  monkeypatch.setattr(opt_gpu, "F32_SPLIT", False)
  (l,) = gpu_launches(monkeypatch, make, 90)
  assert l.kernel.plan.half is None


def _rel_err(got, a, b):
  ref = a.astype(np.float64) @ b.astype(np.float64)
  return np.abs(got - ref).max() / np.abs(ref).max()


@needs_cuda
@pytest.mark.parametrize("M,N,K,ta,tb", [(1024, 512, 768, False, False), (768, 3072, 4096, True, False),
                                         (2048, 768, 2304, False, True), (512, 512, 50304 // 4, True, True)])
@needs_sm90
def test_values_f32_class(M, N, K, ta, tb):
  """As accurate as numpy's own f32 matmul (within 4x of its error against float64), for every operand layout."""
  a, b = f32(M, K), f32(K, N)
  A = Tensor(np.ascontiguousarray(a.T), device="CUDA").transpose() if ta else Tensor(a, device="CUDA")
  B = Tensor(np.ascontiguousarray(b.T), device="CUDA").transpose() if tb else Tensor(b, device="CUDA")
  got = (A @ B).numpy()
  assert _rel_err(got, a, b) <= 4 * max(_rel_err(a @ b, a, b), 2**-24)


@needs_cuda
@needs_sm90
def test_epilogue_and_batches():
  a, b, bias = f32(4, 256, 384), f32(4, 384, 256), f32(256)
  got = ((Tensor(a, device="CUDA") @ Tensor(b, device="CUDA")) + Tensor(bias, device="CUDA")).relu().numpy()
  ref = np.maximum(np.matmul(a.astype(np.float64), b.astype(np.float64)) + bias, 0)
  assert np.abs(got - ref).max() <= 1e-5 * np.abs(ref).max()


@needs_cuda
@needs_sm90
def test_wide_dynamic_range():
  """Rows scaled across 2^-60 .. 2^60: the split's terms scale with each value, as f32 does."""
  a, b = f32(256, 512) * np.exp2(rng.integers(-60, 60, (256, 1))).astype(np.float32), f32(512, 256)
  got = (Tensor(a, device="CUDA") @ Tensor(b, device="CUDA")).numpy()
  ref = a.astype(np.float64) @ b.astype(np.float64)
  scale = np.abs(ref).max(axis=1, keepdims=True)
  assert (np.abs(got - ref) / scale).max() <= 1e-6


def test_huge_gemms_run_in_k_chunks(monkeypatch):
  """Split operands past F32_SPLIT_MAX elements (lm_head's gradients) cut K into chunks: per chunk, two splits and a
  GEMM into f32 partials; then one map adds the partials."""
  monkeypatch.setattr(opt_gpu, "F32_SPLIT_MAX", 6 * 1024 * 1024 + 1)
  ls = gpu_launches(monkeypatch, lambda: Tensor(f32(1024, 4096)) @ Tensor(f32(4096, 512)), 90)
  gemms = [l.kernel.plan for l in ls if isinstance(l.kernel.plan, GemmPlan)]
  assert len(gemms) == 4 and all(g.K == 6 * 1024 and g.splits == 1 for g in gemms) and len(ls) == 4 * 3 + 1


@needs_cuda
@needs_sm90
def test_chunked_values(monkeypatch):
  monkeypatch.setattr(opt_gpu, "F32_SPLIT_MAX", 6 * 1024 * 1024 + 1)
  a, b, bias = f32(1024, 4096), f32(4096, 512), f32(512)
  got = ((Tensor(a, device="CUDA") @ Tensor(b, device="CUDA")) + Tensor(bias, device="CUDA")).numpy()
  ref = a.astype(np.float64) @ b.astype(np.float64) + bias
  assert np.abs(got - ref).max() / np.abs(ref).max() <= 4 * max(_rel_err(a @ b, a, b), 2**-24)


def test_narrow_gemms_stay_simt(monkeypatch):
  """A 64-wide side (attention's P V): splitting the 1024-wide operand would cost ~5x the GEMM."""
  ls = gpu_launches(monkeypatch, lambda: Tensor(f32(8, 1024, 1024)) @ Tensor(f32(8, 1024, 64)), 90)
  assert [l.kernel.plan.half for l in ls if isinstance(l.kernel.plan, GemmPlan)] == [None]


@needs_cuda
@pytest.mark.parametrize("ta,tb", [(False, False), (False, True), (True, False), (True, True)])
@needs_sm90
def test_mixed_layouts_pair_the_same_terms(ta, tb):
  """A k-fast and an x-fast operand split in different layouts must still order K' alike (a regression: they once
  did not, and the GEMM paired the wrong terms)."""
  a, b = f32(512, 1024), f32(1024, 384)
  A = Tensor(np.ascontiguousarray(a.T), device="CUDA").transpose() if ta else Tensor(a, device="CUDA")
  B = Tensor(np.ascontiguousarray(b.T), device="CUDA").transpose() if tb else Tensor(b, device="CUDA")
  assert _rel_err((A @ B).numpy(), a, b) <= 4 * max(_rel_err(a @ b, a, b), 2**-24)
