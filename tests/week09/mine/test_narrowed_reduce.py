"""uc.schedule._store_narrowed_reduces: a reduction whose only user rounds it to a half type (autocast's
bf16(x @ W), accumulated in f32) is stored rounded: half the bytes, same values for every reader.  No GPU needed."""
import numpy as np
import uc.schedule as schedule
from uc import Tensor, dtypes
from uc.runtime import cpu
from helpers import skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(14)


def _stored(monkeypatch, make):
  ks, orig = [], cpu.compile_kernel
  with monkeypatch.context() as m:
    m.setattr(cpu, "compile_kernel", lambda k, d: (ks.append(k), orig(k, d))[1])
    out = make().numpy()
  return out, [p.dtype for k in ks for p in k.params[-1:]]      # each kernel's output buffer is its last param


def test_matmul_result_stored_as_bf16(monkeypatch):
  a = Tensor(rng.standard_normal((64, 32)).astype(np.float32)).cast(dtypes.bf16).realize()
  b = Tensor(rng.standard_normal((32, 48)).astype(np.float32)).cast(dtypes.bf16).realize()
  make = lambda: ((a @ b).cast(dtypes.f32) * 2).sum(-1)        # a reduction reads it: it gets a buffer
  got, dts = _stored(monkeypatch, make)
  assert dts == [dtypes.bf16, dtypes.f32]
  monkeypatch.setattr(schedule, "_store_narrowed_reduces", lambda *a: None)
  ref, dts = _stored(monkeypatch, make)
  assert dts == [dtypes.f32, dtypes.f32]                       # without the rule: the f32 accumulator
  np.testing.assert_array_equal(got, ref)
