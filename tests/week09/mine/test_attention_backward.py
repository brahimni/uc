"""Fused attention backward (FlashAttention-2): gradients of the tensor-core attention kernel against PyTorch."""
import numpy as np
import pytest
from uc import Tensor, dtypes, stats
from helpers import needs_cuda, skip_if_shim

pytestmark = [needs_cuda]
torch = pytest.importorskip("torch")


def _run(B, H, Hk, T, D, causal, seed=0):
  g = torch.Generator(device="cuda").manual_seed(seed)
  q, k, v = (torch.randn(B, h, T, D, device="cuda", generator=g).bfloat16() for h in (H, Hk, Hk))
  w = torch.randn(B, H, T, D, device="cuda", generator=g)           # loss = sum(out * w): dO = w (rounded to bf16)
  # reference: f32 math on the same bf16 inputs
  qr, kr, vr = (x.float().requires_grad_(True) for x in (q, k, v))
  rep = lambda x: x.repeat_interleave(H // Hk, dim=1)
  out = torch.nn.functional.scaled_dot_product_attention(qr, rep(kr), rep(vr), is_causal=causal)
  (out * w.bfloat16().float()).sum().backward()

  uq, uk, uv = (Tensor(x.float().cpu().numpy(), device="CUDA").cast(dtypes.bf16).realize() for x in (q, k, v))
  for t in (uq, uk, uv): t.requires_grad = True
  uw = Tensor(w.cpu().numpy(), device="CUDA").cast(dtypes.bf16).realize()
  o = uq.scaled_dot_product_attention(uk, uv, is_causal=causal)
  assert any(n.op.name == "ATTENTION" for n in o._uop.toposort()), "training should use the fused kernel"
  (o * uw).cast(dtypes.f32).sum().backward()
  for name, ut, rt in (("dq", uq, qr), ("dk", uk, kr), ("dv", uv, vr)):
    got, ref = ut.grad.cast(dtypes.f32).numpy(), rt.grad.cpu().numpy()
    scale = np.abs(ref).max() + 1e-6
    err = np.abs(got - ref).max() / scale
    assert err < 3e-2, f"{name}: max error {err:.3g} of max |grad| {scale:.3g}"


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T", [64, 100, 256, 1024])
def test_attention_backward_matches_torch(T, causal):
  _run(2, 4, 4, T, 64, causal)


@pytest.mark.parametrize("D", [32, 48])
def test_attention_backward_narrow_heads(D):
  _run(1, 2, 2, 130, D, True)


def test_attention_backward_grouped_query():
  _run(2, 8, 2, 192, 64, True)


@skip_if_shim
def test_attention_backward_kernel_count():
  q = Tensor(np.random.default_rng(0).standard_normal((1, 4, 512, 64), np.float32), device="CUDA").cast(dtypes.bf16).realize()
  q.requires_grad = True
  o = q.scaled_dot_product_attention(q, q, is_causal=True)
  loss = o.cast(dtypes.f32).sum()
  stats.reset()
  loss.backward()
  # forward, lse, delta, dq, dkv, then the sums of the three gradients of the shared q: no T x T intermediates
  assert stats.kernels <= 10, stats.kernels


@skip_if_shim
@pytest.mark.parametrize("fused", ["1", "0"])
def test_attention_backward_fused_dq(monkeypatch, fused):
  """UC_ATTN_FUSED_BWD=1 (default): dq comes out of the dkv kernel (atomics into f32), not a kernel of its own."""
  from uc.runtime import cuda
  monkeypatch.setattr(cuda, "optimize_kernel_gpu", _record(cuda.optimize_kernel_gpu, kinds := []))
  monkeypatch.setenv("UC_ATTN_FUSED_BWD", fused)
  _run(2, 4, 4, 256, 64, True, seed=3)
  assert ("attention dqkv" in kinds) == (fused == "1"), kinds
  assert ("attention dq" in kinds) == (fused == "0"), kinds


def _record(fn, kinds):
  def wrapped(*a, **kw):
    prog = fn(*a, **kw)
    kinds.append(prog.kind)
    return prog
  return wrapped
