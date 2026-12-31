"""uc.legalize: a half-precision reduce of products keeps the products exact, also when autodiff puts a movement op
between them (a matmul's weight gradient sums a PERMUTE of the product).  Runs on the CPU."""
import numpy as np
from uc import Tensor, dtypes
from uc.autodiff import _reduce_axes_add
from uc.legalize import legalize_halves
from uc.uop import Ops


def _bf16(a): return Tensor(a).cast(dtypes.bf16)


def test_permuted_product_reduce_stays_exact():
  rng = np.random.default_rng(0)
  a, b = _bf16(rng.standard_normal((64, 32), np.float32)), _bf16(rng.standard_normal((32, 48), np.float32))
  prod = (a.reshape(64, 1, 32).expand(64, 48, 32) * b.T.reshape(1, 48, 32).expand(64, 48, 32))._uop
  (out,) = legalize_halves([_reduce_axes_add(prod, (0,))])          # sum over a non-trailing axis: PERMUTE first
  assert out.op is Ops.CAST and out.src[0].op is Ops.REDUCE
  inner = out.src[0].src[0]
  while inner.op in (Ops.PERMUTE, Ops.RESHAPE, Ops.EXPAND):
    assert inner.dtype == dtypes.f32
    inner = inner.src[0]
  assert inner.op is Ops.MUL and inner.dtype == dtypes.f32, "products must not be rounded to bf16 before the sum"


def test_bf16_weight_gradient_matches_f32_products():
  rng = np.random.default_rng(1)
  xs, gs = rng.standard_normal((256, 16), np.float32), rng.standard_normal((256, 8), np.float32)
  x, g = _bf16(xs), _bf16(gs)
  dw = (x.T @ g).cast(dtypes.f32).numpy()
  xr, gr = (np.asarray(t.cast(dtypes.f32).numpy(), np.float64) for t in (x, g))
  ref = xr.T @ gr                                                     # exact products of the bf16 inputs
  assert np.abs(dw - ref).max() <= np.abs(ref).max() * 2 ** -8       # one bf16 rounding of the sum
