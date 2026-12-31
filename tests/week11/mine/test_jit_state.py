"""@jit must see weights updated between calls (optimizer steps assign new buffers to the same Tensor)."""
import numpy as np
from uc import Tensor
from uc.jit import jit
from helpers import close, DEVICE


def test_jit_replay_sees_assigned_weights():
  w = Tensor(np.ones((4, 4), np.float32), device=DEVICE).realize()
  @jit
  def f(x): return (x @ w).sum(axis=1)
  x = np.arange(8, dtype=np.float32).reshape(2, 4)
  for i in range(4):                     # call 0 captures, calls 1-3 replay
    w.assign(Tensor(np.full((4, 4), float(i + 1), np.float32), device=DEVICE))
    close(f(Tensor(x, device=DEVICE)).numpy(), (x @ np.full((4, 4), i + 1.0)).sum(1), atol=1e-4)


def test_jit_true_constants_stay_captured():
  @jit
  def f(x): return x + Tensor(np.full((3,), 2.0, np.float32), device=DEVICE)
  for i in range(3):
    close(f(Tensor(np.full((3,), float(i), np.float32), device=DEVICE)).numpy(), np.full((3,), i + 2.0), atol=0)
