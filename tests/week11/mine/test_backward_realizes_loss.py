"""backward() computes the forward pass for the gradients; it must keep the loss it computed, so reading the loss
afterwards does not run the forward again."""
import numpy as np
from uc import Tensor, stats


def test_loss_is_realized_with_the_gradients():
  rng = np.random.default_rng(0)
  w = Tensor(rng.standard_normal((32, 8), np.float32), requires_grad=True)
  x = Tensor(rng.standard_normal((16, 32), np.float32))
  loss = (x @ w).relu().sum()
  loss.backward()
  stats.reset()
  value = loss.item()
  assert stats.kernels == 0, "the loss was computed again after backward"
  assert np.isclose(value, np.maximum(x.numpy() @ w.detach().numpy(), 0).sum(), rtol=1e-5)
  assert w.grad is not None
