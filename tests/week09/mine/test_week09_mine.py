"""Week 9: author's tests for half precision, tensor cores, convolutions and fused attention.
The first group needs no GPU.  The rest does; without one, run it with UC_CUDA_EMU=1 (see reference/cuda_emu)."""
import numpy as np
import pytest
from uc import Tensor, dtypes, stats
from uc.renderer_cuda import PREAMBLE, TENSOR_CORE_PREAMBLE, render_launch
from helpers import close, gpu_launches, needs_cuda, run_cuda, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(9)
HALF = [dtypes.bf16, dtypes.f16]


def f32(*s):
  return rng.standard_normal(s).astype(np.float32)


def rounded(x, dt):
  """x as f32, after rounding to a half type (by numpy, not by uc)."""
  if dt == dtypes.f16:
    return x.astype(np.float16).astype(np.float32)
  bits = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
  up = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
  return (up << 16).astype(np.uint32).view(np.float32).reshape(x.shape)


def half(x, dt, device="CUDA"):
  return Tensor(x, device=device).cast(dt).realize()


# ---------------------------------------------------------------- without a GPU
@pytest.mark.parametrize("dt", HALF)
def test_half_arithmetic_on_the_cpu(dt):
  a, b = rounded(f32(50), dt), rounded(f32(50), dt)
  A, B = half(a, dt, "CPU"), half(b, dt, "CPU")
  for got, want in [(A + B, a + b), (A * 2.0, a * 2), (1.0 - A, 1 - a), (A.maximum(B), np.maximum(a, b)), ((A < B).where(A, B), np.minimum(a, b))]:
    assert got.dtype == dt
    assert np.array_equal(got.cast(dtypes.f32).numpy(), rounded(want, dt))
  assert np.array_equal(Tensor.full((3,), 0.1, dtype=dt, device="CPU").cast(dtypes.f32).numpy(), rounded(np.full(3, 0.1, np.float32), dt))


@pytest.mark.parametrize("device", ["CPU", pytest.param("CUDA", marks=needs_cuda)])
def test_every_nan_stays_nan(device):
  # rounding the mantissa to 7 bits would turn 0x7f800001 into inf and 0x7fffffff into -0
  x = np.array([0x7F800001, 0x7FFFFFFF, 0xFFFFFFFF, 0xFF800001, 0x7FC00000], np.uint32).view(np.float32)
  for dt in HALF:
    assert np.isnan(half(x, dt, device).cast(dtypes.f32).numpy()).all()


def test_half_reductions_accumulate_in_f32():
  # 4096 + 1 == 4096 in f16 and 256 + 1 == 256 in bf16: a half accumulator would get stuck
  for dt, n in ((dtypes.f16, 10_000), (dtypes.bf16, 1000)):
    assert half(np.ones(n, np.float32), dt, "CPU").sum().cast(dtypes.f32).item() == rounded(np.float32([n]), dt)[0]


def test_what_uses_tensor_cores(monkeypatch):
  def src(x, w, arch=80, op=lambda x, w: x @ w):
    make = lambda: op(half(f32(*x), dx, "CPU"), half(f32(*w), dw, "CPU")).cast(dtypes.f32)
    return "\n".join(render_launch(l) for l in gpu_launches(monkeypatch, make, arch))
  conv = lambda x, w: x.conv2d(w, padding=1)
  dx = dw = dtypes.bf16
  assert "uc_mma_bf16(c" in src((64, 32), (32, 48))
  assert "uc_mma_bf16(c" in src((2, 16, 9, 9), (16, 16, 3, 3), op=conv)       # implicit GEMM: no im2col buffer
  assert "uc_mma" not in src((64, 32), (32, 48), arch=75)                     # bf16 needs Ampere
  dx = dw = dtypes.f16
  assert "uc_mma_f16(c" in src((64, 32), (32, 48))
  dw = dtypes.bf16                                                            # mma takes one type for both inputs
  assert "uc_mma" not in src((64, 32), (32, 48), op=lambda x, w: x.cast(dtypes.f32) @ w.cast(dtypes.f32))


# ---------------------------------------------------------------- on the GPU
gpu = needs_cuda


@gpu
@pytest.mark.parametrize("dt", HALF)
def test_single_mma_matches_numpy(dt):
  # one warp, one instruction, integer-valued inputs: any mistake in a fragment layout gives a wrong integer
  a, b = rng.integers(-15, 16, (16, 16)).astype(np.float32), rng.integers(-15, 16, (8, 16)).astype(np.float32)
  c0 = rng.integers(-99, 99, (16, 8)).astype(np.float32)
  src = PREAMBLE + TENSOR_CORE_PREAMBLE + """
extern "C" __global__ void kernel(float *a, float *b, float *c) {
  __shared__ __align__(16) unsigned short SA[16 * 16], SB[8 * 16];
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  for (int i = lane; i < 256; i += 32) SA[i] = uc_f32_to_DT(a[i]);
  for (int i = lane; i < 128; i += 32) SB[i] = uc_f32_to_DT(b[i]);
  __syncthreads();
  unsigned ra[4], rb[2];
  float rc[4];
  for (int r = 0; r < 4; r++) rc[r] = c[(g + 8 * (r >> 1)) * 8 + 2 * t + (r & 1)];
  uc_load_a(ra, SA, 16, lane);
  uc_load_b(rb, SB, 16, lane);
  uc_mma_DT(rc, ra, rb);
  for (int r = 0; r < 4; r++) c[(g + 8 * (r >> 1)) * 8 + 2 * t + (r & 1)] = rc[r];
}""".replace("DT", str(dt))
  assert np.array_equal(run_cuda(src, 1, 32, a, b, c0)[2], c0 + a @ b.T)


@gpu
@pytest.mark.parametrize("dt", HALF + [dtypes.f32])
@pytest.mark.parametrize("M,K,N", [(16, 4, 16), (17, 5, 19), (65, 63, 33), (129, 65, 127), (40, 200, 1), (100, 3, 100)])
def test_gemm_edge_tiles(dt, M, K, N):
  # small integers: every product and sum is exact, so a dropped or doubled edge can't hide in a tolerance
  a, b = rng.integers(-8, 9, (M, K)).astype(np.float32), rng.integers(-8, 9, (K, N)).astype(np.float32)
  assert np.array_equal((half(a, dt) @ half(b, dt)).cast(dtypes.f32).numpy(), rounded(a @ b, dt) if dt != dtypes.f32 else a @ b)


@gpu
def test_gemm_reads_views_and_fuses_the_epilogue():
  a, b, bias = (rounded(x, dtypes.bf16) for x in (f32(3, 70, 40), f32(50, 40), f32(50)))
  A, B, C = (half(x, dtypes.bf16) for x in (a, b, bias))
  stats.reset()
  got = (A.flip(1) @ B.transpose()).cast(dtypes.f32) + C.cast(dtypes.f32)
  got = got.relu().realize()
  assert stats.kernels == 1
  close(got, np.maximum(a[:, ::-1] @ b.T + bias, 0), atol=5e-2, rtol=2e-2)


@gpu
def test_f16_overflow():
  a = np.full((32, 64), 60.0, np.float32)              # 64 * 60 * 60 = 230400 > 65504
  A = half(a, dtypes.f16)
  assert np.isinf((A @ A.transpose()).cast(dtypes.f32).numpy()).all()            # the result overflows ...
  assert ((A / 60.0) @ (A / 60.0).transpose()).cast(dtypes.f32).numpy().max() == 64.0
  B = half(np.concatenate([a, -a], 1), dtypes.f16)     # ... but the partial sums, up to 230400, must not
  ones = half(np.concatenate([a, a], 1), dtypes.f16)
  assert np.array_equal((B @ ones.transpose()).cast(dtypes.f32).numpy(), np.zeros((32, 32)))


@gpu
@pytest.mark.parametrize("dt", HALF + [dtypes.f32])
@pytest.mark.parametrize("stride,padding,k", [(1, 0, 1), (1, 1, 3), (2, 1, 3), (3, 2, 5)])
def test_conv_strides_and_padding(dt, stride, padding, k):
  x, w = rng.integers(-4, 5, (2, 5, 17, 14)).astype(np.float32), rng.integers(-4, 5, (18, 5, k, k)).astype(np.float32)
  p = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
  win = np.lib.stride_tricks.sliding_window_view(p, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]
  want = np.einsum("bchwij,ocij->bohw", win, w)
  got = half(x, dt).conv2d(half(w, dt), stride=stride, padding=padding).cast(dtypes.f32).numpy()
  assert np.array_equal(got, want if dt == dtypes.f32 else rounded(want.astype(np.float32), dt))


def attention(q, k, v, causal):
  k, v = (np.repeat(x, q.shape[1] // x.shape[1], axis=1).astype(np.float64) for x in (k, v))
  s = q.astype(np.float64) @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
  if causal:
    s = np.where(np.tri(*s.shape[-2:], dtype=bool), s, -np.inf)
  p = np.exp(s - s.max(-1, keepdims=True))
  return p / p.sum(-1, keepdims=True) @ v


@gpu
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("T,D", [(1, 16), (15, 8), (31, 20), (64, 64), (65, 64), (130, 24)])
@pytest.mark.parametrize("dt,kv_heads", [(dtypes.bf16, 4), (dtypes.bf16, 1), (dtypes.f16, 2)])
def test_attention_lengths(dt, kv_heads, T, D, causal):
  # T around the 64-query blocks and 32-key steps, D not a multiple of the tensor core's 16
  q, k, v = (rounded(f32(2, h, T, D), dt) for h in (4, kv_heads, kv_heads))
  stats.reset()
  out = half(q, dt).scaled_dot_product_attention(half(k, dt), half(v, dt), is_causal=causal)
  close(out.cast(dtypes.f32), attention(q, k, v, causal), atol=3e-2, rtol=3e-2)


@gpu
def test_attention_with_other_keys():
  q, k, v = (rounded(x, dtypes.bf16) for x in (f32(1, 2, 70, 32), f32(1, 2, 33, 32), f32(1, 2, 33, 40)))
  out = half(q, dtypes.bf16).scaled_dot_product_attention(*(half(x, dtypes.bf16) for x in (k, v)))
  close(out.cast(dtypes.f32), attention(q, k, v, False), atol=3e-2, rtol=3e-2)


@gpu
def test_online_softmax_rescales():
  # scores grow with the key index up to ~900, so every step raises the running maximum and exp() of a score overflows
  T, D = 200, 16
  q, k = np.full((1, 1, T, D), 4.0, np.float32), np.repeat(np.arange(T, dtype=np.float32)[:, None], D, 1)[None, None] * 0.28
  k, v = rounded(k, dtypes.bf16), rounded(f32(1, 1, T, D), dtypes.bf16)
  for causal in (False, True):
    for order in (slice(None), slice(None, None, -1)):
      out = half(q, dtypes.bf16).scaled_dot_product_attention(half(k[:, :, order], dtypes.bf16), half(v, dtypes.bf16), is_causal=causal)
      close(out.cast(dtypes.f32), attention(q, k[:, :, order], v, causal), atol=3e-2, rtol=3e-2)


@gpu
def test_attention_that_cannot_fuse_is_still_right():
  q, k, v = (rounded(f32(1, 2, 20, 144), dtypes.bf16) for _ in range(3))         # heads wider than the kernel's registers
  out = half(q, dtypes.bf16).scaled_dot_product_attention(half(k, dtypes.bf16), half(v, dtypes.bf16), is_causal=True)
  close(out.cast(dtypes.f32), attention(q, k, v, True), atol=4e-2, rtol=4e-2)


@gpu
def test_bf16_gradients():
  a, b = rounded(f32(40, 24), dtypes.bf16), rounded(f32(24, 32), dtypes.bf16)
  A, B = (Tensor(x, device="CUDA", requires_grad=True) for x in (a, b))
  (A.cast(dtypes.bf16) @ B.cast(dtypes.bf16)).cast(dtypes.f32).sum().backward()
  close(A.grad, np.broadcast_to(b.sum(1), (40, 24)), atol=5e-2, rtol=2e-2)
  close(B.grad, np.broadcast_to(a.sum(0)[:, None], (24, 32)), atol=5e-2, rtol=2e-2)
