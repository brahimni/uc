"""Fused f32 attention (renderer_cuda._attention_f32): forward, logsumexp and the FlashAttention-2 backward on the
f32 cores, against a float64 reference.  Small enough for the emulator (UC_CUDA_EMU=1)."""
import numpy as np
import pytest
from uc import Tensor, dtypes
from helpers import needs_cuda

pytestmark = [needs_cuda]


def _ref(q, k, v, w, causal):
  """float64 attention O and the gradients of sum(O * w)."""
  B, H, T, D = q.shape
  rep = H // k.shape[1]
  kk, vv = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
  s = q @ kk.transpose(0, 1, 3, 2) / np.sqrt(D)
  if causal:
    s = np.where(np.tril(np.ones((T, kk.shape[2]), bool)), s, -np.inf)
  p = np.exp(s - s.max(-1, keepdims=True))
  p /= p.sum(-1, keepdims=True)
  o = p @ vv
  dv = p.transpose(0, 1, 3, 2) @ w
  dp = w @ vv.transpose(0, 1, 3, 2)
  ds = p * (dp - (dp * p).sum(-1, keepdims=True))
  dq = ds @ kk / np.sqrt(D)
  dk = ds.transpose(0, 1, 3, 2) @ q / np.sqrt(D)
  group = lambda x: x.reshape(B, k.shape[1], rep, *x.shape[2:]).sum(2)
  return o, dq, group(dk), group(dv)


def _close(name, got, ref, tol=2e-5):
  err = np.abs(got - ref).max() / (np.abs(ref).max() + 1e-30)
  assert err < tol, f"{name}: max error {err:.3g} of max |ref| {np.abs(ref).max():.3g}"


def _run(B, H, Hk, T, D, causal, E=None, grad=True, seed=0):
  E = E or D
  rng = np.random.default_rng(seed)
  q = rng.standard_normal((B, H, T, D)).astype(np.float32)
  k = rng.standard_normal((B, Hk, T, D)).astype(np.float32)
  v = rng.standard_normal((B, Hk, T, E)).astype(np.float32)
  w = rng.standard_normal((B, H, T, E)).astype(np.float32)
  o_ref, *g_ref = _ref(*(x.astype(np.float64) for x in (q, k, v, w)), causal)
  uq, uk, uv = (Tensor(x, device="CUDA") for x in (q, k, v))
  for t in (uq, uk, uv):
    t.requires_grad = grad
  o = uq.scaled_dot_product_attention(uk, uv, is_causal=causal)
  assert any(n.op.name == "ATTENTION" for n in o._uop.toposort()), "f32 should use the fused kernel"
  if grad:                                   # before o.numpy(): realizing o first would cut the graph
    (o * Tensor(w, device="CUDA")).sum().backward()
  _close("o", o.numpy(), o_ref)
  if grad:
    for name, t, ref in zip(("dq", "dk", "dv"), (uq, uk, uv), g_ref):
      _close(name, t.grad.numpy(), ref)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T", [64, 100, 192])
def test_attention_f32_matches_float64(T, causal):
  _run(1, 2, 2, T, 64, causal)


@pytest.mark.parametrize("D,E", [(16, 16), (32, 48), (48, 32)])
def test_attention_f32_head_widths(D, E):
  _run(1, 2, 2, 80, D, True, E=E)


def test_attention_f32_grouped_query():
  _run(1, 4, 2, 96, 32, True)


def test_attention_f32_inference():
  _run(2, 2, 2, 130, 64, True, grad=False)


def test_attention_f32_wide_heads_fall_back():
  # heads wider than 64 (or not a multiple of 16) take the unfused path
  rng = np.random.default_rng(1)
  q = Tensor(rng.standard_normal((1, 1, 64, 80)).astype(np.float32), device="CUDA")
  o = q.scaled_dot_product_attention(q, q, is_causal=True)
  assert not any(n.op.name == "ATTENTION" for n in o._uop.toposort())


@pytest.mark.parametrize("fused", ["1", "0"])
def test_attention_f32_backward_fused_and_apart(fused, monkeypatch):
  # "1": dq accumulated with atomics inside the dk/dv kernel (FlashAttention-2); "0": a separate dq kernel
  monkeypatch.setenv("UC_ATTN_FUSED_BWD", fused)
  _run(2, 2, 2, 160, 64, True, seed=3)
