"""Tensor.iota and the one-hot pick lowering (uc.rangeify._onehot_pick): sum_r where(r == e, x[r], 0) reads x once."""
import numpy as np
import pytest
import torch
from uc import Tensor, dtypes
from helpers import gpu_launches, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(16)


def test_iota_values():
  np.testing.assert_array_equal(Tensor.iota((3, 5), 1).numpy(), np.broadcast_to(np.arange(5), (3, 5)))
  np.testing.assert_array_equal(Tensor.iota((3, 5), 0).numpy(), np.broadcast_to(np.arange(3)[:, None], (3, 5)))
  np.testing.assert_array_equal((Tensor.iota((4,), 0) * 2 + 1).numpy(), np.arange(4) * 2 + 1)


@pytest.mark.parametrize("labels", [[0, 3, 49, 7], [-1, 50, 2, 2], [49, 49, 0, 0]])
def test_pick_matches_numpy(labels):
  """Labels outside [0, C) pick nothing (the sum of an all-false one-hot is 0)."""
  x = rng.standard_normal((4, 50)).astype(np.float32)
  lab = np.array(labels, np.int32)
  hit = Tensor.iota((1, 50), 1) == Tensor(lab).reshape(4, 1)
  got = hit.where(Tensor(x), 0.0).sum(axis=-1).numpy()
  want = np.array([x[i, l] if 0 <= l < 50 else 0.0 for i, l in enumerate(lab)], np.float32)
  np.testing.assert_array_equal(got, want)


def test_cross_entropy_matches_torch():
  x = rng.standard_normal((16, 300)).astype(np.float32)
  lab = rng.integers(0, 300, 16).astype(np.int32)
  X = Tensor(x, requires_grad=True)
  loss = X.cross_entropy(Tensor(lab))
  loss.backward()
  tx = torch.tensor(x, requires_grad=True)
  tl = torch.nn.functional.cross_entropy(tx, torch.tensor(lab).long())
  tl.backward()
  np.testing.assert_allclose(loss.numpy(), tl.item(), rtol=1e-6)
  np.testing.assert_allclose(X.grad.numpy(), tx.grad.numpy(), atol=1e-7)


def test_pick_is_one_read(monkeypatch):
  """On a GPU the target logit is a single load inside an existing kernel; without the rewrite it is an extra
  pass over every logits row (a chunked `split` reduction)."""
  import uc.rangeify as R
  x = Tensor(rng.standard_normal((64, 50304)).astype(np.float32))
  lab = Tensor(np.zeros(64, np.int32))
  on = len(gpu_launches(monkeypatch, lambda: x.cross_entropy(lab), 90))
  monkeypatch.setattr(R, "_onehot_pick", lambda *a, **k: None)
  off = len(gpu_launches(monkeypatch, lambda: x.cross_entropy(lab), 90))
  assert on < off
