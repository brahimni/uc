"""UC_DETERMINISTIC=1: f32 scatter-add (the embedding gradient) accumulates in int64 fixed point, so it is
bit-identical from run to run.  Float atomics are not."""
import numpy as np
import pytest
from uc import Tensor
from helpers import needs_cuda

pytestmark = [needs_cuda]


def _embedding_grad(idx, g, V):
  w = Tensor(np.zeros((V, g.shape[1]), np.float32), device="CUDA")
  w.requires_grad = True
  (w[Tensor(idx, device="CUDA")] * Tensor(g, device="CUDA")).sum().backward()
  return w.grad.numpy()


def test_deterministic_scatter_is_bit_identical(monkeypatch):
  monkeypatch.setenv("UC_DETERMINISTIC", "1")
  rng = np.random.default_rng(0)
  V, N, C = 64, 1 << 16, 32                          # ~1000 contributions per row: atomics reorder them
  idx = rng.integers(0, V, N).astype(np.int32)
  g = (rng.standard_normal((N, C)) * 1e-3).astype(np.float32)
  runs = [_embedding_grad(idx, g, V) for _ in range(4)]
  for r in runs[1:]:
    assert np.array_equal(r, runs[0])
  ref = np.zeros((V, C)); np.add.at(ref, idx, g.astype(np.float64))
  assert np.abs(runs[0] - ref).max() <= 2e-6 * np.abs(ref).max()    # exact sum, rounded once


def test_float_atomics_are_close():
  rng = np.random.default_rng(1)
  idx = rng.integers(0, 64, 1 << 14).astype(np.int32)
  g = rng.standard_normal((1 << 14, 8)).astype(np.float32)
  ref = np.zeros((64, 8)); np.add.at(ref, idx, g.astype(np.float64))
  np.testing.assert_allclose(_embedding_grad(idx, g, 64), ref, rtol=1e-4, atol=1e-4)
