"""schedule._map_group: materialized elementwise siblings of one shape share a map kernel, one store each."""
import numpy as np
import pytest
from uc import Tensor, optim
from uc.schedule import realize_uops
from uc.runtime import cuda as rt
from helpers import needs_cuda

pytestmark = [needs_cuda]


def _launches(monkeypatch, fn):
  monkeypatch.setattr(rt, "_PROFILING", True)
  rt.PROFILE.clear()
  out = fn()
  return out, sum(v[0] for v in rt.PROFILE.values())


@pytest.mark.parametrize("group", ["1", "0"])
def test_adamw_grouped_matches_reference(group, monkeypatch):
  import uc.schedule as sch
  monkeypatch.setattr(sch, "MAP_GROUP", group == "1")
  rng = np.random.default_rng(0)
  shapes = [(64, 48), (48,), (48, 32), (32,)]
  wd = [0.1, 0.0, 0.1, 0.0]
  ws = [rng.standard_normal(s).astype(np.float32) for s in shapes]
  gs = [rng.standard_normal(s).astype(np.float32) for s in shapes]
  ps = [Tensor(w, device="CUDA") for w in ws]
  opts = [optim.AdamW([ps[0], ps[2]], lr=1e-2, weight_decay=0.1), optim.AdamW([ps[1], ps[3]], lr=1e-2, weight_decay=0.0)]
  step = optim.FusedStep(opts, max_norm=1.0)
  order = [next(i for i, q in enumerate(ps) if q is p) for p in step.params]
  b1, b2, eps, lr = opts[0].b1, opts[0].b2, opts[0].eps, 1e-2
  rp, rm, rv = [w.astype(np.float64) for w in ws], [np.zeros(s) for s in shapes], [np.zeros(s) for s in shapes]
  counts = []
  for it in range(3):
    _, n = _launches(monkeypatch, lambda: step([Tensor(gs[i] * (it + 1), device="CUDA") for i in order]).numpy())
    counts.append(n)
    g = [x.astype(np.float64) * (it + 1) for x in gs]                # torch's clip_grad_norm_ + AdamW, in float64
    coef = min(1.0, 1.0 / (np.sqrt(sum((x * x).sum() for x in g)) + 1e-6))
    t = it + 1
    for j in range(len(shapes)):
      gj = g[j] * coef
      rm[j] = b1 * rm[j] + (1 - b1) * gj
      rv[j] = b2 * rv[j] + (1 - b2) * gj * gj
      rp[j] = rp[j] * (1 - lr * wd[j]) - lr * (rm[j] / (1 - b1 ** t)) / (np.sqrt(rv[j] / (1 - b2 ** t)) + eps)
  for p, r in zip(ps, rp):
    np.testing.assert_allclose(p.numpy(), r, rtol=1e-5, atol=1e-6)
  # m, v and the parameter: one kernel per parameter grouped, three apart (the norm's kernels besides)
  assert counts[-1] <= (len(shapes) + 4 if group == "1" else 3 * len(shapes) + 4), counts
  if group == "1":
    assert counts[-1] < 2 * len(shapes), counts


def test_siblings_read_each_other_at_other_indices():
  # b reads a transposed: inside one kernel that is a recomputation, not a read of a's buffer
  rng = np.random.default_rng(1)
  x = Tensor(rng.standard_normal((32, 32)).astype(np.float32), device="CUDA")
  y = Tensor(rng.standard_normal((32, 32)).astype(np.float32), device="CUDA")
  a = x * y + 1.0
  b = a.permute(1, 0) * 2.0 - y
  c = (a * b).exp()
  res = realize_uops([a._uop, b._uop, c._uop], device="CUDA")
  xa, ya = x.numpy(), y.numpy()
  ra = xa * ya + 1.0
  rb = ra.T * 2.0 - ya
  for u, ref in ((a, ra), (b, rb), (c, np.exp(ra * rb))):
    got = Tensor._from_buf(res[u._uop], u.shape, u.device).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
