"""A column sum and a bf16 copy of the same unstored f32 value share one kernel (uc.schedule._column_sum_pairs).

The tanh-GELU backward makes dpre twice: rounded to bf16 for the dX/dW GEMMs, and summed over the rows for the bias
gradient.  Fused, one kernel computes it once per element, stores the bf16 copy and accumulates the sum.  Needs a GPU:
the pairing is a GPU scheduling rule."""
import os
import numpy as np
import pytest
from uc import Tensor, dtypes
import uc.runtime.cuda as rt
from uc.schedule import realize_uops
from helpers import close, needs_cuda, skip_if_shim

pytestmark = [skip_if_shim, needs_cuda]
rng = np.random.default_rng(29)


def bf16_to_f32(raw: np.ndarray) -> np.ndarray:
  return (raw.astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


def run(R, C, monkeypatch, env=None, seed=0):
  g = np.random.default_rng(seed)
  a, b = g.standard_normal((R, C)).astype(np.float32), g.standard_normal((R, C)).astype(np.float32)
  A, B = Tensor(a, device="CUDA"), Tensor(b, device="CUDA")
  y = (A * B).tanh() * A + B                         # elementwise, never stored on its own
  bias = y.transpose(0, 1).sum(axis=1)               # the bias-gradient shape: sum of y^T over its last axis
  half = y.cast(dtypes.bf16)
  launches = []
  orig = rt.compile_kernel
  with monkeypatch.context() as m:
    m.setattr(rt, "compile_kernel", lambda k, d: (launches.append(k), orig(k, d))[1])
    for k_, v in (env or {}).items():
      m.setenv(k_, v)
    res = realize_uops([bias._uop, half._uop], device="CUDA")
  ref = np.tanh(a * b) * a + b
  return (res[bias._uop].host()[:C], bf16_to_f32(res[half._uop].host()[:R * C]).reshape(R, C), ref, launches)


@pytest.mark.parametrize("R,C", [(16384, 768), (4096, 64), (64, 48), (8192, 8)])
def test_sum_and_copy_values(R, C, monkeypatch):
  s, h, ref, launches = run(R, C, monkeypatch)
  assert len(launches) == 1                          # one kernel writes both
  close(s, ref.astype(np.float64).sum(0), atol=1e-2, rtol=1e-4)
  # within one bf16 step of numpy (the GPU's tanhf and numpy's tanh differ in the last f32 bit, which can flip a
  # rounding); bit-exact against the unfused kernel in test_same_results_as_two_kernels
  np.testing.assert_array_less(np.abs(h - ref), np.abs(ref) * 2.0 ** -7 + 1e-6)   # + f32 noise where y cancels to ~0


def test_same_results_as_two_kernels(monkeypatch):
  s1, h1, _, l1 = run(4096, 256, monkeypatch)
  s2, h2, _, l2 = run(4096, 256, monkeypatch, {"UC_COLSUM_STORE": "0"})
  assert (len(l1), len(l2)) == (1, 2)
  np.testing.assert_array_equal(h1, h2)
  close(s1, s2, atol=1e-3, rtol=1e-5)               # the same sum, in a possibly different slice order


def test_mlp_bias_gradient_unchanged(monkeypatch):
  """GPT-2's MLP under autocast: the fused kernel gives the bias and weight gradients the unfused schedule does."""
  T, C, H = 2048, 256, 1024
  x0, w0, b0, v0 = (rng.standard_normal(s).astype(np.float32) * sc for s, sc in [((T, C), 1), ((C, H), .1), ((H,), .1), ((H, C), .1)])
  def grads():
    x, w1, b1, w2 = (Tensor(v, device="CUDA", requires_grad=True) for v in (x0, w0, b0, v0))
    with Tensor.autocast(dtypes.bf16):
      y = (x @ w1 + b1).gelu() @ w2
    (y.cast(dtypes.f32) * y.cast(dtypes.f32)).sum().backward()
    return [t.grad.numpy() for t in (x, w1, b1, w2)]
  fused = grads()
  with monkeypatch.context() as m:
    m.setenv("UC_COLSUM_STORE", "0")
    plain = grads()
  for f, p in zip(fused, plain):
    close(f, p, atol=1e-3, rtol=1e-3)


def test_accumulated_sum_pairs_too(monkeypatch):
  """acc + sum(Y) (a bias gradient added to the previous micro-batches') pairs with half(Y) like a bare sum."""
  R, C = 4096, 256
  g = np.random.default_rng(3)
  a, b, acc = g.standard_normal((R, C)).astype(np.float32), g.standard_normal((R, C)).astype(np.float32), g.standard_normal(C).astype(np.float32)
  A, B, ACC = Tensor(a, device="CUDA"), Tensor(b, device="CUDA"), Tensor(acc, device="CUDA").realize()
  y = (A * B).tanh() * A + B
  total = ACC + y.transpose(0, 1).sum(axis=1)
  half = y.cast(dtypes.bf16)
  launches = []
  orig = rt.compile_kernel
  with monkeypatch.context() as m:
    m.setattr(rt, "compile_kernel", lambda k, d: (launches.append(k), orig(k, d))[1])
    res = realize_uops([total._uop, half._uop], device="CUDA")
  assert len(launches) == 1
  ref = np.tanh(a * b) * a + b
  close(res[total._uop].host()[:C], acc + ref.astype(np.float64).sum(0), atol=1e-2, rtol=1e-4)
  np.testing.assert_array_less(np.abs(bf16_to_f32(res[half._uop].host()[:R * C]).reshape(R, C) - ref), np.abs(ref) * 2.0 ** -7 + 1e-6)
