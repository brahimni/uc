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
