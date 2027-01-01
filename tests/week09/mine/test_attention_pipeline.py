"""uc.opt_gpu AttentionPlan.direct: the cp.async, two-stage fused attention forward (and lse) for q, k, v read
straight from half buffers.  Render tests need no GPU; numerics run on a GPU or with UC_CUDA_EMU=1."""
import numpy as np
import pytest
from uc import Tensor, dtypes
from uc.uop import Ops, UOp
import uc.opt_gpu as opt_gpu
from helpers import needs_cuda, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(14)
PIPE = "uc_cp16(SK["
WGMMA = "wgmma.mma_async"      # sm_90: the wgmma forward (also cp.async-pipelined, straight from the buffers)


def pipelined(src: str) -> bool:
  """Whether the forward streams K/V with cp.async: the mma.sync pipeline, or on sm_90 the wgmma kernel (the
  Hopper preamble declares wgmma helpers, so look past it at the kernel body)."""
  return PIPE in src or any(WGMMA in k for k in src.split('extern "C"')[1:])


def f32(*s): return rng.standard_normal(s).astype(np.float32)
def half(x, device): return Tensor(np.ascontiguousarray(x), device=device).cast(dtypes.bf16).realize()


def _src(monkeypatch, make):
  """The CUDA sources the runtime renders while make() runs (attention fuses only on a CUDA device)."""
  import uc.runtime.cuda as rt
  srcs, orig = [], rt.render_launch
  monkeypatch.setattr(rt, "render_launch", lambda l: (srcs.append(orig(l)), srcs[-1])[1])
  make().realize()
  monkeypatch.setattr(rt, "render_launch", orig)
  return "\n".join(srcs)


@needs_cuda
def test_pipeline_is_chosen(monkeypatch):
  monkeypatch.setenv("UC_CACHE_DIR", "")
  q, k, v = (half(f32(2, 3, 128, 64), "CUDA") for _ in range(3))
  assert pipelined(_src(monkeypatch, lambda: q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32)))
  # a packed (B, T, 3, H, D) qkv tensor, as GPT-2 makes it: q, k, v are strided views with a head-split base
  qkv = half(f32(2, 128, 3, 2, 64), "CUDA")
  q, k, v = (qkv[:, :, i].permute(0, 2, 1, 3) for i in range(3))
  assert pipelined(_src(monkeypatch, lambda: q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32)))


@needs_cuda
def test_pipeline_falls_back_and_stores_computed_operands(monkeypatch):
  q, k, v = (half(f32(1, 2, 100, 64), "CUDA") for _ in range(3))         # 100 is not a multiple of the tiles
  assert not pipelined(_src(monkeypatch, lambda: q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32)))
  q, k, v = (half(f32(1, 2, 128, 64), "CUDA") for _ in range(3))
  q2 = (q.cast(dtypes.f32) * 2.0).cast(dtypes.bf16)                        # computed: the scheduler stores it first
  assert pipelined(_src(monkeypatch, lambda: q2.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32)))
  monkeypatch.setattr(opt_gpu, "ATTN_PIPE", False)
  q3 = (q.cast(dtypes.f32) + 0.0).cast(dtypes.bf16).realize()             # a fresh graph: no cached kernel
  assert not pipelined(_src(monkeypatch, lambda: q3.scaled_dot_product_attention(k, v, is_causal=False).cast(dtypes.f32)))


def _reference(q, k, v, causal):
  q, k, v = (x.astype(np.float64) for x in (q, k, v))
  s = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
  if causal:
    s = np.where(np.tril(np.ones(s.shape[-2:], bool)), s, -np.inf)
  p = np.exp(s - s.max(-1, keepdims=True))
  return (p / p.sum(-1, keepdims=True)) @ v


def _rounded(x):
  return Tensor(x).cast(dtypes.bf16).cast(dtypes.f32).numpy()


@needs_cuda
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T,D", [(64, 64), (256, 64), (192, 32), (1024, 64)])
def test_pipeline_forward(T, D, causal):
  q, k, v = (_rounded(f32(2, 3, T, D)) for _ in range(3))
  got = half(q, "CUDA").scaled_dot_product_attention(half(k, "CUDA"), half(v, "CUDA"), is_causal=causal).cast(dtypes.f32).numpy()
  ref = _reference(q, k, v, causal)
  assert np.abs(got - ref).max() < 2e-2


@needs_cuda
def test_pipeline_packed_qkv():
  x = _rounded(f32(2, 256, 3, 4, 64))
  qkv = half(x, "CUDA")
  q, k, v = (qkv[:, :, i].permute(0, 2, 1, 3) for i in range(3))
  got = q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32).numpy()
  ref = _reference(*(x[:, :, i].transpose(0, 2, 1, 3) for i in range(3)), True)
  assert np.abs(got - ref).max() < 2e-2


@needs_cuda
@pytest.mark.parametrize("fused", ["1", "0"])
def test_backward_pipeline_is_chosen(monkeypatch, fused):
  """dq and dkv stream K/V (or Q/dO) tiles with cp.async and read the transposed products with ldmatrix.trans.
  Fused (the default), one dkv kernel also adds dS K into dq: with atomics, or on sm_90 with one bulk reduce per
  warp and tile (test_attention_backward.test_dq_bulk_*)."""
  import uc.runtime.cuda as rt
  monkeypatch.setenv("UC_CACHE_DIR", "")
  monkeypatch.setenv("UC_ATTN_FUSED_BWD", fused)
  q, k, v = (half(f32(2, 3, 256, 64), "CUDA") for _ in range(3))
  for t in (q, k, v):
    t.requires_grad = True
  srcs, orig = [], rt.render_launch
  monkeypatch.setattr(rt, "render_launch", lambda l: (srcs.append(orig(l)), srcs[-1])[1])
  q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32).sum().backward()
  bwd = [s for s in srcs if "uc_smem_raw" in s and "SX[st]" in s]
  assert len(bwd) == (1 if fused == "1" else 2) and all("uc_cp16(SX[" in s and "uc_load_bt4(b, SX[st]" in s for s in bwd)
  adds_dq = lambda s: "uc_red2(b" in s or "cp.reduce.async.bulk" in s   # the call (uc_red2 is in every preamble)
  assert all(adds_dq(s) == (fused == "1") for s in bwd)


@needs_cuda
@pytest.mark.parametrize("fused", ["1", "0"])
def test_training_forward_writes_lse(monkeypatch, fused):
  """With gradients, the forward kernel writes [O | logsumexp] (mode fwdlse) and no separate lse pass runs."""
  import uc.runtime.cuda as rt
  from uc.opt_gpu import AttentionPlan
  monkeypatch.setenv("UC_CACHE_DIR", "")
  monkeypatch.setenv("UC_ATTN_FUSED_BWD", fused)
  q, k, v = (half(f32(1, 2, 128, 64), "CUDA") for _ in range(3))
  for t in (q, k, v):
    t.requires_grad = True
  modes, orig = [], rt.render_launch
  def spy(l):
    if isinstance(l.kernel.plan, AttentionPlan):
      modes.append(l.kernel.plan.mode)
    return orig(l)
  monkeypatch.setattr(rt, "render_launch", spy)
  q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32).sum().backward()
  q.grad.numpy()
  assert sorted(modes) == (["dkv", "fwdlse"] if fused == "1" else ["dkv", "dq", "fwdlse"])


def _sm90():
  import uc.runtime.cuda as rt
  try:
    return rt.device("CUDA").arch >= 90
  except Exception:
    return False


needs_sm90 = pytest.mark.skipif(not _sm90(), reason="needs an sm_90 GPU (wgmma has no emulator)")


@needs_cuda
@needs_sm90
def test_wgmma_forward_is_chosen(monkeypatch):
  """On sm_90 the forward (and the training forward, fwdlse) with D = E = 64 runs on wgmma; UC_ATTN_WGMMA=0 keeps
  the mma.sync kernel."""
  monkeypatch.setenv("UC_CACHE_DIR", "")
  qkv = half(f32(2, 256, 3, 2, 64), "CUDA")
  q, k, v = (qkv[:, :, i].permute(0, 2, 1, 3) for i in range(3))
  src = _src(monkeypatch, lambda: q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32))
  assert "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16" in src and PIPE not in src
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA", False)
  q2 = (q.cast(dtypes.f32) + 0.0).cast(dtypes.bf16).realize()
  src = _src(monkeypatch, lambda: q2.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32))
  assert "wgmma.mma_async" not in src.split('extern "C"')[-1] and PIPE in src


@needs_cuda
@needs_sm90
@pytest.mark.parametrize("dtype", [dtypes.bf16, dtypes.f16])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T,tq,kt", [(64, 64, 64), (256, 64, 128), (1024, 64, 128), (1024, 128, 64), (512, 128, 128)])
@pytest.mark.parametrize("pipe", ["1", "0"])
def test_wgmma_forward(monkeypatch, dtype, causal, T, tq, kt, pipe):
  """The wgmma forward against a float64 reference, for each tile shape; and its [O | L] (fwdlse) against the
  mma.sync kernel's.  pipe: FlashAttention-3's intra-warpgroup overlap (renderer_cuda._attention_wgmma_pipe,
  UC_ATTN_WGMMA_PIPE=1), else the plain loop (_attention_wgmma, the default)."""
  import uc.runtime.cuda as rt
  monkeypatch.setenv("UC_ATTN_WGMMA_PIPE", pipe)
  monkeypatch.setenv("UC_CACHE_DIR", "")
  monkeypatch.setattr(opt_gpu, "ATTN_WS", False)        # the cp.async kernels (test_attention_ws.py: the other)
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA_TQ", tq)
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA_KT", kt)
  srcs, orig = [], rt.render_launch
  monkeypatch.setattr(rt, "render_launch", lambda l: (srcs.append(orig(l)), srcs[-1])[1])
  cast = lambda x: Tensor(x).cast(dtype).cast(dtypes.f32).numpy()
  q, k, v = (cast(f32(2, 3, T, 64)) for _ in range(3))
  dev = lambda x: Tensor(np.ascontiguousarray(x), device="CUDA").cast(dtype).realize()
  Q, K, V = dev(q), dev(k), dev(v)
  got = Q.scaled_dot_product_attention(K, V, is_causal=causal).cast(dtypes.f32).numpy()
  wg = [x for x in srcs if "wgmma.mma_async" in x.split('extern "C"')[-1]]
  assert wg and all(("wgmma.wait_group.sync.aligned 1" in x) == (pipe == "1") for x in wg)
  assert np.abs(got - _reference(q, k, v, causal)).max() < 2e-2
  fwdlse = lambda Q: Tensor._from_uop(UOp(Ops.ATTENTION, dtypes.f32, (Q._uop, K._uop, V._uop), (causal, "fwdlse")),
                                      (Q, K, V), Q._device).numpy()
  both = fwdlse(Q)
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA", False)
  Q2 = (Q.cast(dtypes.f32) + 0.0).cast(dtype).realize()                  # a fresh graph: no cached kernel
  ref = fwdlse(Q2)
  np.testing.assert_allclose(both[..., :64], ref[..., :64], atol=2e-3, rtol=0)      # O: same algorithm, f32 sums
  np.testing.assert_allclose(both[..., 64], ref[..., 64], atol=1e-4, rtol=1e-5)     # L
