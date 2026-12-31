"""Tensor.autocast: PyTorch's mixed-precision rules (bf16 matmuls with f32 accumulation, f32 everywhere else)."""
import numpy as np
import pytest
from uc import Tensor, dtypes

torch = pytest.importorskip("torch")
rng = np.random.default_rng(0)


def test_autocast_dtypes_follow_torch():
  x = Tensor(rng.standard_normal((4, 8), np.float32))
  w = Tensor(rng.standard_normal((8, 16), np.float32))
  b = Tensor(rng.standard_normal((16,), np.float32))
  with Tensor.autocast(dtypes.bf16):
    y = x @ w
    z = y + b
  assert y.dtype == dtypes.bf16 and z.dtype == dtypes.f32
  assert Tensor._autocast is None
  with pytest.raises(Exception):
    y + b          # outside autocast, mixing dtypes is still an error


def test_autocast_matches_torch_forward_and_backward():
  xs, ws, bs = rng.standard_normal((32, 64), np.float32), rng.standard_normal((64, 48), np.float32), rng.standard_normal((48,), np.float32)
  x, w, b = (Tensor(a, requires_grad=True) for a in (xs, ws, bs))
  with Tensor.autocast(dtypes.bf16):
    out = ((x @ w + b).gelu() @ w.T).cast(dtypes.f32)
  loss = (out * out).mean()
  loss.backward()

  tx, tw, tb = (torch.tensor(a, requires_grad=True) for a in (xs, ws, bs))
  with torch.autocast("cpu", dtype=torch.bfloat16):
    tout = torch.nn.functional.gelu(tx @ tw + tb, approximate="tanh") @ tw.T
  tl = (tout.float() ** 2).mean()
  tl.backward()
  np.testing.assert_allclose(out.numpy(), tout.float().detach().numpy(), rtol=2e-2, atol=2e-2)
  for u, t in ((x, tx), (w, tw), (b, tb)):
    assert u.grad.dtype == dtypes.f32
    ref = t.grad.numpy()
    np.testing.assert_allclose(u.grad.numpy(), ref, atol=3e-2 * np.abs(ref).max())

