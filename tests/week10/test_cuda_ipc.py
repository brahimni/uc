"""CUDA IPC lifecycle tests for CPU-only hosts."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from uc.runtime import cuda_ipc


def array():
  return SimpleNamespace(dev=Mock(), owner=None, nbytes=23, ptr=123)


def test_export_waits_and_retains_owner():
  src = array()
  drv = src.dev.activate.return_value
  lease = cuda_ipc.export(src)
  assert lease.source is src
  assert lease.descriptor.nbytes == src.nbytes
  assert len(lease.descriptor.handle) == 64
  assert src.dev.mock_calls[0][0] == "wait"
  assert drv.call_args.args[0] == "cuIpcGetMemHandle"


def test_reject_view_and_bad_descriptor():
  src = array()
  src.owner = object()
  with pytest.raises(ValueError):
    cuda_ipc.export(src)
  for desc in (cuda_ipc.Descriptor(bytes(63), 23), cuda_ipc.Descriptor(bytes(64), 24)):
    with pytest.raises(ValueError):
      cuda_ipc.copy_into(src, desc)
  src.dev.activate.assert_not_called()


@pytest.mark.parametrize("fail", [None, "cuIpcOpenMemHandle_v2", "cuMemcpyAsync"])
def test_mapping_lifetime(fail):
  dst = array()
  drv = dst.dev.activate.return_value
  events = []
  def driver(name, *args):
    events.append(name)
    if name == fail:
      raise RuntimeError(name)
  drv.side_effect = driver
  dst.dev.wait.side_effect = lambda: events.append("wait")
  desc = cuda_ipc.Descriptor(bytes(64), dst.nbytes)
  if fail:
    with pytest.raises(RuntimeError, match=fail):
      cuda_ipc.copy_into(dst, desc)
  else:
    cuda_ipc.copy_into(dst, desc)
  expected = ["cuIpcOpenMemHandle_v2"]
  if fail != "cuIpcOpenMemHandle_v2":
    expected += ["cuMemcpyAsync"] + ([] if fail else ["wait"]) + ["cuIpcCloseMemHandle"]
  assert events == expected
