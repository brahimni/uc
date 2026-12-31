"""uc.schedule._materialize_expensive_pointwise on a GPU: which elementwise values get their own buffer.
Scheduling only (no kernels run), so no GPU is needed."""
import numpy as np
import uc.schedule as schedule
from uc import Tensor, dtypes
from uc.uop import Ops
from helpers import skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(15)


def _stored(targets, gpu=True):
  """Run the rule alone over the graph of `targets`; return the nodes it stores."""
  nodes, users = set(), {}
  stack = list(targets)
  while stack:
    n = stack.pop()
    if n in nodes:
      continue
    nodes.add(n)
    if n.op is Ops.TENSOR:
      continue
    for s in n.src:
      users.setdefault(s, []).append(n)
      stack.append(s)
  mat = set(targets)
  schedule._materialize_expensive_pointwise(targets, nodes, users, mat, gpu)
  return mat - set(targets)


def f32(*s): return Tensor(rng.standard_normal(s).astype(np.float32)).realize()


def test_expensive_value_is_not_cut_by_a_column_sum():
  """A column sum (a bias gradient) reads each element of an expensive elementwise value (a GELU-backward-sized
  chain) once: on a GPU it stays fused into the sum; a GEMM operand (read through a broadcast) is still stored."""
  pre, dh = f32(64, 128), f32(64, 128)
  e = pre.gelu() * dh
  assert not _stored([e.sum(axis=0)._uop], gpu=True)
  assert _stored([e.sum(axis=0)._uop], gpu=False)              # the CPU rule: cost > 24 and read by a reduction
  w = f32(128, 32)
  assert _stored([(e @ w)._uop], gpu=True)                     # f32 GEMM: re-read once per output tile


def test_wide_residual_stream_is_stored():
  """A value read by several kernels that itself reads many buffers (x + a1 + a2 + ...) gets a buffer on a GPU."""
  x, outs = f32(32, 64), [f32(32, 64) for _ in range(6)]
  r = x
  for a in outs:
    r = r + a
  ln = (r - r.mean(axis=-1, keepdim=True))
  target = [(ln * ln).sum(axis=-1)._uop, (r * 2.0)._uop]
  stored = _stored(target, gpu=True)
  assert any(u.op is Ops.ADD for u in stored)


def test_shared_subexpressions_count_once_on_a_gpu():
  """A value whose pieces are reused many times (the tanh-GELU backward) is cheap in one kernel, where each piece is
  computed once: the GPU rule counts distinct ops (the DAG), not the tree, so two elementwise readers recompute it."""
  x = f32(64, 128)
  y = x
  for _ in range(10):                  # each step doubles the tree: 2^10 leaves, 30 distinct ops
    y = y * y + y
  readers = [(y * 2.0)._uop, (y + 1.0).sum(axis=0)._uop]
  assert not _stored(readers, gpu=True)
  assert _stored(readers, gpu=False)
