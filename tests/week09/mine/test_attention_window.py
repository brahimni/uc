"""CPU parity for the unfused D128 nanochat causal window."""
import numpy as np
import pytest
from helpers import skip_if_shim
from uc import Tensor


@skip_if_shim
@pytest.mark.parametrize("t,s,left,block", [
  (7,7,2,None), (7,7,0,None), (7,7,6,None), (3,9,2,None), (1,514,512,None),
  (7,7,2,3), (7,7,0,3), (7,7,6,3), (3,9,2,2), (3,515,512,2),
])
def test_window_forward_and_gradients(t, s, left, block):
  rng = np.random.default_rng(31)
  q, k, v, dy = (rng.standard_normal((1, 1, n, 128), dtype=np.float32) for n in (t,s,s,t))
  uq, uk, uv = (Tensor(x, device="CPU", requires_grad=True) for x in (q,k,v))
  out = uq.scaled_dot_product_attention(uk, uv, is_causal=True, window_left=left, query_block_size=block)
  (out * Tensor(dy, device="CPU")).sum().backward()

  # Compute only the visible segment of each row, including both endpoints.
  y, dq, dk, dv = (np.zeros_like(x) for x in (q,q,k,v))
  scale = 128**-0.5
  for i in range(t):
    end = s - t + i + 1
    span = slice(max(0, end-left-1), end)
    row = slice(i, i+1)
    keys, vals = k[..., span, :], v[..., span, :]
    qi, go = q[..., row, :], dy[..., row, :]
    score = qi @ keys.swapaxes(-1,-2) * scale
    prob = np.exp(score - score.max())
    prob /= prob.sum()
    y[..., row, :] = prob @ vals
    dp = go @ vals.swapaxes(-1,-2)
    ds = prob * (dp - (prob * dp).sum()) * scale
    dq[..., row, :] = ds @ keys
    dk[..., span, :] += ds.swapaxes(-1,-2) @ qi
    dv[..., span, :] += prob.swapaxes(-1,-2) @ go
  for actual, expected in ((out,y), (uq.grad,dq), (uk.grad,dk), (uv.grad,dv)):
    np.testing.assert_allclose(actual.numpy(), expected, atol=3e-6, rtol=1e-4)


@skip_if_shim
def test_window_requires_causal_mask():
  q = Tensor(np.ones((1,1,3,128), dtype=np.float32), device="CPU")
  with pytest.raises(ValueError, match="causal"):
    q.scaled_dot_product_attention(q, q, window_left=2)


@skip_if_shim
def test_d24_window_score_tiles(monkeypatch):
  # Trace the real training shape with broadcast inputs. No large allocations or execution.
  sizes = []
  original = Tensor.softmax
  def record(x, *args, **kwargs):
    sizes.append(x.shape)
    return original(x, *args, **kwargs)
  monkeypatch.setattr(Tensor, "softmax", record)
  q = Tensor.ones(1, 1, 1, 1, device="CPU", requires_grad=True).expand(16, 12, 2048, 128)
  y = q.scaled_dot_product_attention(q, q, is_causal=True, window_left=512, query_block_size=128)
  assert y.shape == q.shape
  assert sizes == [(16, 12, 128, min(640, end)) for end in range(128, 2049, 128)]


@skip_if_shim
@pytest.mark.parametrize("block,left", [(0,2), (-1,2), (2,-1)])
def test_invalid_block(block, left):
  q = Tensor.ones(1, 1, 2, 128, device="CPU")
  with pytest.raises(ValueError, match="query_block_size"):
    q.scaled_dot_product_attention(q, q, is_causal=True, window_left=left, query_block_size=block)
