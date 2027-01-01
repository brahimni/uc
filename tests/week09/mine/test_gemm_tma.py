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
  assert not _launches(monkeypatch, lambda: (half(a, "CPU") @ half(b[:, :160], "CPU")).cast(dtypes.f32))      # N % 64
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


def test_staged_epilogue_moves_16_bytes(monkeypatch):
  """An f32 output that adds the old value (a gradient accumulated across micro-steps) is finished 4 columns per
  thread: one 16-byte load of the old values and one 16-byte store (renderer_cuda._staged_vec_store)."""
  import uc.renderer_cuda as rc

  def make():
    A, B, _, _ = operands(256, 128, 384, True, True, "CPU")
    g = Tensor(ints(256, 384), device="CPU")
    return g + (A @ B).cast(dtypes.f32)
  src = render_launch(_launches(monkeypatch, make)[0])
  assert "uc_a[ul]" in src and src.count("*(uint4 *)&") >= 2
  monkeypatch.setattr(rc, "GEMM_EPI_VEC", False)
  src = render_launch(_launches(monkeypatch, make)[0])
  assert "uc_a[ul]" not in src


def _acc_t(dev):
  """A weight gradient as training accumulates it: g (stored contiguous along the GEMM's m) + (A @ B)^T in f32."""
  A, B, a, b = operands(256, 128, 384, True, False, dev)
  g0 = ints(384, 256)
  return Tensor(g0, device=dev) + (A @ B).cast(dtypes.f32).transpose(0, 1), g0 + bf16(a @ b).T


def test_staged_epilogue_m_fast_moves_16_bytes(monkeypatch):
  """The same when the output is contiguous along m (every weight gradient in GPT-2 training): staging transposed,
  [c][r] pitch 68, a thread finishes 4 consecutive rows with one 16-byte load and one 16-byte store."""
  import uc.renderer_cuda as rc
  (l,) = _launches(monkeypatch, lambda: _acc_t("CPU")[0])
  assert l.kernel.plan.m_fast
  src = render_launch(l)
  assert "uc_a[ul]" in src and "stg[c * 68 + r]" in src and src.count("*(uint4 *)&") >= 2
  monkeypatch.setattr(rc, "GEMM_EPI_VEC_M", False)
  src = render_launch(_launches(monkeypatch, lambda: _acc_t("CPU")[0])[0])
  assert "uc_a[ul]" not in src and "stg[r * 65 + c]" in src


@needs_cuda
@needs_sm90
@pytest.mark.parametrize("force", [None, "128,64,1", "128,128,2", "128,256,1", "192,128,3", "192,192,1"])
def test_staged_epilogue_m_fast_exact(monkeypatch, force):
  """Exact for every tile shape and split count (split-K's final pass is a map; S = 1 takes the staged epilogue)."""
  if force:
    monkeypatch.setenv("UC_GEMM_FORCE", force)
  out, want = _acc_t("CUDA")
  np.testing.assert_array_equal(out.numpy(), want)


@pytest.mark.parametrize("a_kfast,b_kfast", LAYOUTS)
def test_cluster_pairs_share_an_operand(monkeypatch, a_kfast, b_kfast):
  """A long k-loop (K >= 2048) over many tiles: pairs of blocks (a cluster of 2) share the larger tile's operand, each
  copying half of it into both blocks with TMA multicast.  (Small operands: the rule's "many tiles" is lowered.)"""
  monkeypatch.setattr(opt_gpu, "_gemm_share", lambda p, s, sms, f=opt_gpu._gemm_share: f(p, s, 1))
  def make():
    A, B, _, _ = operands(512, 2048, 768, a_kfast, b_kfast, "CPU")
    return A @ B
  (l,) = _launches(monkeypatch, make)
  p = l.kernel.plan
  share = "b" if p.NT >= p.MT else "a"
  assert l.cluster == 2 and p.cluster == 2 and p.share == share and l.grid % 2 == 0
  src = render_launch(l)
  assert "_mc(sb + " in src and "uc_mb_arrive_peer(EMPTY" in src and "uc_cluster_sync();" in src
  i = "ab".index(share)
  if (a_kfast, b_kfast)[i]:            # a shared operand contiguous along k: its box is half the tile's rows
    assert l.tmaps[i].box == (64, (p.MT, p.NT)[i] // 2)
  monkeypatch.setattr(opt_gpu, "GEMM_CLUSTER", "0")
  (l,) = _launches(monkeypatch, make)
  assert l.cluster == 1 and "_mc(sb + " not in render_launch(l)


@needs_cuda
@needs_sm90
@pytest.mark.parametrize("a_kfast,b_kfast", LAYOUTS)
@pytest.mark.parametrize("M,K,N", [(1024, 256, 768), (512, 128, 2048), (2048, 192, 384)])
def test_cluster_exact(monkeypatch, a_kfast, b_kfast, M, K, N):
  """Every legal pairing (UC_GEMM_CLUSTER=all), both shared operands (B when the tile is wider, A otherwise), bf16
  and accumulated f32 outputs: bit-exact."""
  monkeypatch.setattr(opt_gpu, "GEMM_CLUSTER", "all")
  monkeypatch.setattr(opt_gpu, "_gemm_share", lambda p, s, sms, f=opt_gpu._gemm_share: f(p, s, 1))
  A, B, a, b = operands(M, K, N, a_kfast, b_kfast)
  np.testing.assert_array_equal((A @ B).cast(dtypes.f32).numpy(), bf16(a @ b))
  g0 = ints(M, N)
  g = Tensor(g0, device="CUDA").realize()
  g.assign(g + (A @ B).cast(dtypes.f32)).realize()
  np.testing.assert_array_equal(g.numpy(), g0 + bf16(a @ b))
  A, B, a, b = operands(256, 128, 512, a_kfast, b_kfast, batch=3)
  np.testing.assert_array_equal((A @ B).cast(dtypes.f32).numpy(), bf16(a @ b))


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


def _round_bits(x: np.ndarray, dtype) -> np.ndarray:
  """The bits uc stores for f32 values x as `dtype`: round to nearest even; a bf16 NaN is 0x7fc0 (uc_f32_to_bf16)."""
  if dtype == dtypes.f16:
    return x.astype(np.float16).view(np.uint16)
  u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
  return np.where(np.isnan(x), 0x7FC0, (u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


@needs_cuda
@needs_sm90
@pytest.mark.parametrize("dtype", [dtypes.bf16, dtypes.f16])
@pytest.mark.parametrize("stmatrix", [True, False])
def test_tma_store_bits(monkeypatch, dtype, stmatrix):
  """The TMA-store epilogue rounds every f32 accumulator as the one-value conversion does, bit for bit: ties to
  even, overflow to infinity, NaN and infinities.  Each output is the exact f32 sum of two products with 1 (A
  selects two rows of B), so only the epilogue's rounding is under test; three rows of A carry NaN, inf and a huge
  value."""
  import uc.renderer_cuda as rc
  monkeypatch.setattr(rc, "STMATRIX_EPILOGUE", stmatrix)
  g = np.random.default_rng(7 + stmatrix)
  M, K, N = 256, 128, 384
  lo, hi = (-2, 14) if dtype == dtypes.f16 else (-100, 100)   # every input normal (e - 12 >= -14 in f16)
  mant = 8 if dtype == dtypes.bf16 else 11                     # significand bits of the stored inputs

  def grid(shape, exp):                                        # values exactly representable in `dtype`
    frac = g.integers(1 << (mant - 1), 1 << mant, shape) / float(1 << (mant - 1))
    return (g.choice([-1.0, 1.0], shape) * frac * np.exp2(exp)).astype(np.float32)

  e = g.integers(lo, hi, (K // 2, N))
  b = np.concatenate([grid((K // 2, N), e), grid((K // 2, N), e - g.integers(1, 13, (K // 2, N)))])
  b[K // 2:K // 2 + 8] = np.sign(b[:8]) * np.exp2(e[:8] - mant).astype(np.float32)   # rows 0..7: exact ties
  a = np.zeros((M, K), np.float32)
  a[np.arange(M), np.arange(M) % (K // 2)] = 1
  a[np.arange(M), K // 2 + np.arange(M) % (K // 2)] = 1
  a[5, 5], a[6, 6], a[8, K // 2 + 8] = np.nan, np.inf, -np.inf
  big = 2.0 ** 120 if dtype == dtypes.bf16 else 2.0 ** 14
  a[7, 7] = big
  b[7] = np.sign(b[7]) * (2.0 ** 10 if dtype == dtypes.bf16 else 8.0)                 # row 7: overflow
  with np.errstate(all="ignore"):
    want = _round_bits((a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32), dtype)
  A = Tensor(a, device="CUDA").cast(dtype).realize()
  B = Tensor(b, device="CUDA").cast(dtype).realize()
  got = (A @ B).realize()
  raw = got._buf.host()[:M * N].reshape(M, N).view(np.uint16)
  if dtype == dtypes.f16:                       # NaN payloads differ between numpy and cvt: compare NaN as NaN
    nan = np.isnan(want.view(np.float16))
    assert np.isnan(raw.view(np.float16)[nan]).all()
    raw, want = np.where(nan, 0, raw), np.where(nan, 0, want)
  assert np.isinf(want.view(np.float16) if dtype == dtypes.f16 else (want.astype(np.uint32) << 16).view(np.float32)).any()
  np.testing.assert_array_equal(raw, want)


@pytest.mark.parametrize("dtype", [dtypes.bf16, dtypes.f16])
def test_tma_store_uses_stmatrix(monkeypatch, dtype):
  """A half output takes the TMA store with the paired-conversion stmatrix staging; an f32 output does not."""
  def make(out):
    A = Tensor(ints(256, 128), device="CPU").cast(dtype).realize()
    B = Tensor(ints(128, 256), device="CPU").cast(dtype).realize()
    return (A @ B) if out is None else (A @ B).cast(out)
  (l,) = _launches(monkeypatch, lambda: make(None))
  src = render_launch(l)
  assert l.kernel.plan.store_tma and "uc_stmatrix4(ost_s" in src
  assert ("uc_cvt2_bf16(" if dtype == dtypes.bf16 else "uc_cvt2_f16(") in src
  (l,) = _launches(monkeypatch, lambda: make(dtypes.f32))
  assert "uc_stmatrix4(ost_s" not in render_launch(l)
