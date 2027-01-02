"""Check split, average and gather ordering on CPU by substituting transport only."""
from unittest.mock import Mock
import numpy as np
import pytest

from uc.distributed import pair
from uc.dtype import dtypes
from uc.tensor import Tensor


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("dtype", [dtypes.f32, dtypes.bf16])
def test_average_gather(monkeypatch, rank, dtype):
  monkeypatch.setenv("UC_BACKEND", "interp")
  monkeypatch.setattr(pair, "_check", lambda x: None)
  g = pair.Pair(rank, None)
  a = np.arange(15, dtype=np.float32).reshape(5,3)
  b = a + 7
  avg = (a+b)*0.5
  mine, other = (slice(0,3), slice(3,None))[::1 if rank == 0 else -1]
  def exchange(op, send, expected):
    if op == "avg":
      np.testing.assert_array_equal(send.numpy(), a[other])
      recv = b[mine]
    else:
      assert op == "gather"
      np.testing.assert_array_equal(send.numpy(), avg[mine])
      recv = avg[other]
    assert expected == recv.shape
    return Tensor(recv, dtype=dtype, device="CPU")
  monkeypatch.setattr(g, "_exchange", exchange)
  local = g.reduce_scatter_avg(Tensor(a, dtype=dtype, device="CPU"))
  np.testing.assert_array_equal(local.numpy(), avg[mine])
  result = g.all_gather(local, 5)
  assert result.dtype == dtype
  np.testing.assert_array_equal(result.numpy(), avg)


def test_exchange_rejects_wrong_shapes(monkeypatch):
  g = pair.Pair(0, Mock())
  g.pipe.recv.return_value = ("avg", 1, (5,), "f32", None)
  lease = Mock()
  monkeypatch.setattr(pair.cuda_ipc, "export", lambda src: lease)
  with pytest.raises(ValueError, match="mismatch"):
    g._exchange("avg", Tensor.ones(5, device="CPU"), (4,))
  assert g.pending is lease


def test_gradient_tags_and_scalar_mean(monkeypatch):
  monkeypatch.setenv("UC_BACKEND", "interp")
  monkeypatch.setattr(pair, "_check", lambda x, **kwargs: None)
  g = pair.Pair(0, None)
  tags = []
  def exchange(op, send, expected):
    tags.append(op)
    return Tensor.ones(expected, device="CPU") * 3.0
  monkeypatch.setattr(g, "_exchange", exchange)
  weights = {"z": Tensor.ones(2, device="CPU"), "a": Tensor.ones((), device="CPU")}
  with pytest.raises(ValueError, match="missing"):
    g.average_gradients(weights)
  for p in weights.values():
    p.grad = Tensor.ones(p.shape, device="CPU")
  g.average_gradients(weights)
  assert tags == [("all_reduce_avg", "a"), ("all_reduce_avg", "z")]
  for p in weights.values():
    assert p.grad.shape == p.shape
    np.testing.assert_array_equal(p.grad.numpy(), 2.)
