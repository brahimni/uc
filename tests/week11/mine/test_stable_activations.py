"""tanh, sigmoid and GELU at large |x|: they must saturate, and so must their gradients (no inf / inf, no 0 * inf)."""
import numpy as np
import pytest
from uc import Tensor

torch = pytest.importorskip("torch")


def test_tanh_and_gelu_saturate_instead_of_nan():
  x = np.array([-1000.0, -50.0, -3.0, 0.0, 3.0, 50.0, 1000.0], np.float32)
  np.testing.assert_allclose(Tensor(x).tanh().numpy(), np.tanh(x), atol=1e-6)
  ref = torch.nn.functional.gelu(torch.tensor(x), approximate="tanh").numpy()
  np.testing.assert_allclose(Tensor(x).gelu().numpy(), ref, rtol=1e-5, atol=1e-6)
  t = Tensor(x, requires_grad=True)
  t.gelu().sum().backward()
  tt = torch.tensor(x, requires_grad=True)
  torch.nn.functional.gelu(tt, approximate="tanh").sum().backward()
  np.testing.assert_allclose(t.grad.numpy(), tt.grad.numpy(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", ["gelu", "tanh", "sigmoid", "silu"])
def test_hand_written_gradients_match_torch(name):
  # Tensor._with_vjp: gelu, tanh and sigmoid carry their derivative (PyTorch's formulas) instead of autodiff through
  # the overflow-safe pieces; the output may be used again downstream (y * y), and the input twice (x * f(x))
  rng = np.random.default_rng(0)
  x = np.concatenate([rng.standard_normal(200) * 3, np.linspace(-60, 60, 57)]).astype(np.float32)
  w = rng.standard_normal(x.shape).astype(np.float32)
  fn = {"gelu": lambda t: torch.nn.functional.gelu(t, approximate="tanh"), "tanh": torch.tanh,
        "sigmoid": torch.sigmoid, "silu": torch.nn.functional.silu}[name]
  t = Tensor(x, requires_grad=True)
  y = getattr(t, name)()
  ((y * y + t * y) * Tensor(w)).sum().backward()
  tt = torch.tensor(x, requires_grad=True)
  ty = fn(tt)
  ((ty * ty + tt * ty) * torch.tensor(w)).sum().backward()
  np.testing.assert_allclose(y.numpy(), ty.detach().numpy(), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(t.grad.numpy(), tt.grad.numpy(), rtol=1e-4, atol=1e-5)
  assert len(y._parents) == 1 and y._parents[0] is t if name != "silu" else True


def test_no_tracking_without_requires_grad():
  y = Tensor(np.ones(4, np.float32)).gelu()
  assert not y.requires_grad and getattr(y, "_vjp", None) is None
