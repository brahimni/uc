"""Exercise peer copy ordering and unsupported topologies without a CUDA driver."""
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from uc.runtime import peer
from uc.runtime.cuda import CudaError


def pair():
  drv = Mock()
  drv.lib.cuCtxEnablePeerAccess.return_value = 0
  def buffer(index):
    dev = Mock(ordinal=index, drv=drv)
    dev.activate.return_value = drv
    return SimpleNamespace(dev=dev, ptr=1024 * (index + 1), nbytes=512)
  return buffer(0), buffer(1), drv


def test_peer_copy(monkeypatch):
  src, dst, drv = pair()
  monkeypatch.setattr(peer, "can_access", lambda d, s: (d, s) == (dst.dev, src.dev))
  order = Mock()
  order.attach_mock(src.dev.wait, "producer")
  order.attach_mock(dst.dev.wait, "consumer")
  order.attach_mock(drv, "driver")
  peer.copy_into(dst, src, repeat=2)
  drv.lib.cuCtxEnablePeerAccess.assert_called_once_with(src.dev.ctx, 0)
  assert order.mock_calls[-4:] == [
    call.producer(), *[call.driver("cuMemcpyAsync", dst.ptr, src.ptr, 512, dst.dev.stream)] * 2, call.consumer()]


def test_peer_rejects_unsupported_and_bad_size():
  src, dst, drv = pair()
  with pytest.raises(CudaError, match="unavailable"):
    peer.copy_into(src, src)
  dst.nbytes += 1
  with pytest.raises(ValueError):
    peer.copy_into(dst, src)
  drv.assert_not_called()


def test_peer_drains_on_error(monkeypatch):
  src, dst, drv = pair()
  monkeypatch.setattr(peer, "can_access", lambda d, s: True)
  drv.side_effect = [None, CudaError("failed")]
  with pytest.raises(CudaError, match="failed"):
    peer.copy_into(dst, src, repeat=2)
  dst.dev.wait.assert_called_once()
