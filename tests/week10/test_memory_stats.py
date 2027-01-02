"""Exercise UC's allocator counters without a GPU."""
from types import SimpleNamespace
import numpy as np
from uc.runtime import cuda


def test_arena_peak_and_pool(monkeypatch):
  dev = SimpleNamespace(pool={}, live_bytes=0, peak_bytes=0, reserved_bytes=32)
  monkeypatch.setattr(cuda, "device", lambda name: dev)
  a = cuda.CudaArray(dev, 1024, 8, np.float32)
  v = cuda.view(a, np.float32, 2, 4)
  del a
  assert cuda.memory_stats() == dict(live_bytes=32, peak_bytes=32, reserved_bytes=32)
  del v
  assert cuda.memory_stats(reset_peak=True) == dict(live_bytes=0, peak_bytes=32, reserved_bytes=32)
  assert cuda.memory_stats()["peak_bytes"] == 0
  assert cuda._Device.malloc(dev, 32) == 1024
