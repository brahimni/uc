"""uc.opt_gpu._map on large elementwise kernels: each thread handles MAP_UNROLL block-strided elements."""
import numpy as np
import pytest
import uc.opt_gpu as opt_gpu
from uc import Tensor, dtypes
from uc.renderer_cuda import render_launch
from helpers import gpu_launches, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(17)


@pytest.fixture(autouse=True)
def _scalar_maps(monkeypatch):            # vector maps (test_map_vec.py) take these shapes first
  monkeypatch.setattr(opt_gpu, "MAP_VEC", False)


def _launches(monkeypatch, shape):
  a = Tensor(rng.standard_normal(shape).astype(np.float32)).cast(dtypes.bf16).realize()
  b = Tensor(rng.standard_normal(shape[-1:]).astype(np.float32)).realize()
  return gpu_launches(monkeypatch, lambda: ((a.cast(dtypes.f32) + b) * 2.0).cast(dtypes.bf16), 90)


def test_large_map_is_unrolled(monkeypatch):
  (l,) = _launches(monkeypatch, (1024, 3072))
  assert l.block == 256 and l.grid == 1024 * 3072 // (256 * opt_gpu.MAP_UNROLL)
  assert "#pragma unroll" in render_launch(l)


def test_small_or_ragged_map_is_not(monkeypatch):
  for shape in ((64, 768), (1000, 1049)):          # under MAP_UNROLL_MIN; not a multiple of block * MAP_UNROLL
    (l,) = _launches(monkeypatch, shape)
    assert l.grid == -(-shape[0] * shape[1] // 256) and "#pragma unroll" not in render_launch(l)


def test_unroll_off(monkeypatch):
  monkeypatch.setattr(opt_gpu, "MAP_UNROLL", 1)
  (l,) = _launches(monkeypatch, (1024, 3072))
  assert l.grid == 1024 * 3072 // 256
