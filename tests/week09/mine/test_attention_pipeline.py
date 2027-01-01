"""uc.opt_gpu AttentionPlan.direct: the cp.async, two-stage fused attention forward (and lse) for q, k, v read
straight from half buffers.  Render tests need no GPU; numerics run on a GPU or with UC_CUDA_EMU=1."""
import numpy as np
import pytest
from uc import Tensor, dtypes
import uc.opt_gpu as opt_gpu
from helpers import needs_cuda, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(14)
PIPE = "uc_cp16(SK["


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
  assert PIPE in _src(monkeypatch, lambda: q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32))
  # a packed (B, T, 3, H, D) qkv tensor, as GPT-2 makes it: q, k, v are strided views with a head-split base
  qkv = half(f32(2, 128, 3, 2, 64), "CUDA")
  q, k, v = (qkv[:, :, i].permute(0, 2, 1, 3) for i in range(3))
  assert PIPE in _src(monkeypatch, lambda: q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32))


@needs_cuda
def test_pipeline_falls_back_and_stores_computed_operands(monkeypatch):
  q, k, v = (half(f32(1, 2, 100, 64), "CUDA") for _ in range(3))         # 100 is not a multiple of the tiles
  assert PIPE not in _src(monkeypatch, lambda: q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32))
  q, k, v = (half(f32(1, 2, 128, 64), "CUDA") for _ in range(3))
  q2 = (q.cast(dtypes.f32) * 2.0).cast(dtypes.bf16)                        # computed: the scheduler stores it first
  assert PIPE in _src(monkeypatch, lambda: q2.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32))
  monkeypatch.setattr(opt_gpu, "ATTN_PIPE", False)
  q3 = (q.cast(dtypes.f32) + 0.0).cast(dtypes.bf16).realize()             # a fresh graph: no cached kernel
  assert PIPE not in _src(monkeypatch, lambda: q3.scaled_dot_product_attention(k, v, is_causal=False).cast(dtypes.f32))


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
  Fused (the default), one dkv kernel also adds dS K into dq with atomics."""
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
  assert all(("uc_red2(b" in s) == (fused == "1") for s in bwd)     # the call (the helper is in every preamble)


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
