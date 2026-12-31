"""Week 10: author's tests for resharding, reductions, collectives, and sharded autograd."""
import numpy as np
import pytest
from uc import Tensor, nn, optim
from uc.ir import Placement
from uc.multi import naive_allreduce, redistribute, ring_allreduce
from helpers import close, skip_if_shim

DEVS2 = ("CPU:0", "CPU:1")
DEVS3 = ("CPU:0", "CPU:1", "CPU:2")
DEVS4 = ("CPU:0", "CPU:1", "CPU:2", "CPU:3")
rng = np.random.default_rng(42)


def r(*s):
  return rng.standard_normal(s).astype(np.float32)


@pytest.mark.parametrize("src_ax,dst_ax", [(0, 1), (0, None), (None, 1), (1, 0), (None, 0)])
def test_resharding_paths(src_ax, dst_ax):
  a = r(8, 12)
  t = Tensor(a).shard(DEVS4, src_ax)
  out = redistribute(t, Placement(DEVS4, dst_ax))
  assert out.device == DEVS4
  assert out._placement.shard_axis == dst_ax
  close(out, a)


@pytest.mark.parametrize("op_name,np_fn", [("sum", np.sum), ("max", np.max), ("min", np.min)])
@pytest.mark.parametrize("shard_ax", [0, 1])
def test_sharded_reductions_all_axes_and_ops(op_name, np_fn, shard_ax):
  # Strictly negative values catch any zero-padding bug in max/min ring all-reduce
  a = -np.abs(r(8, 12)) - 1.5
  t = Tensor(a).shard(DEVS4, shard_ax)
  close(getattr(t, op_name)(axis=shard_ax), np_fn(a, axis=shard_ax), atol=1e-4)
  close(getattr(t, op_name)(axis=1 - shard_ax), np_fn(a, axis=1 - shard_ax), atol=1e-4)
  close(getattr(t, op_name)(), np_fn(a), atol=1e-4)


@skip_if_shim
@pytest.mark.parametrize("devs", [DEVS2, DEVS3, DEVS4])
@pytest.mark.parametrize("size", [1, 13, 17, 24])
@pytest.mark.parametrize("op", ["add", "max", "min"])
def test_ring_allreduce_matches_naive(devs, size, op):
  # Negative + positive mix tests add/max/min thoroughly on uneven chunk splits
  arrs = [-np.abs(r(size)) - 0.5 if op == "max" else r(size) for _ in devs]
  shards_ring = tuple(Tensor(a, device=d) for a, d in zip(arrs, devs))
  shards_naive = tuple(Tensor(a, device=d) for a, d in zip(arrs, devs))
  out_ring = ring_allreduce(shards_ring, op)
  out_naive = naive_allreduce(shards_naive, op)
  assert len(out_ring) == len(devs)
  for rr, rn in zip(out_ring, out_naive):
    close(rr, rn, atol=1e-5)


@pytest.mark.parametrize("a_ax,b_ax", [(0, None), (None, 1), (1, 0), (None, None)])
def test_sharded_matmul_gradients(a_ax, b_ax):
  a_np, b_np, g_np = r(8, 12), r(12, 8), r(8, 8)
  # Reference single device
  a_ref = Tensor(a_np, requires_grad=True)
  b_ref = Tensor(b_np, requires_grad=True)
  ((a_ref @ b_ref) * Tensor(g_np)).sum().backward()

  # Sharded
  a_s = Tensor(a_np, requires_grad=True).shard(DEVS4, a_ax)
  b_s = Tensor(b_np, requires_grad=True).shard(DEVS4, b_ax)
  g_s = Tensor(g_np).shard(DEVS4, None)
  ((a_s @ b_s) * g_s).sum().backward()
  close(a_s.grad, a_ref.grad, atol=1e-4)
  close(b_s.grad, b_ref.grad, atol=1e-4)


def test_megatron_mlp_backward_matches_single_device():
  x_np, w1_np, w2_np, gy_np = r(4, 16), r(16, 32), r(32, 16), r(4, 16)

  # Single device
  xr = Tensor(x_np, requires_grad=True)
  w1r = Tensor(w1_np, requires_grad=True)
  w2r = Tensor(w2_np, requires_grad=True)
  (((xr @ w1r).relu() @ w2r) * Tensor(gy_np)).sum().backward()

  # Megatron TP: X replicated, W1 col-parallel (1), W2 row-parallel (0)
  xs = Tensor(x_np, requires_grad=True).shard(DEVS4, None)
  w1s = Tensor(w1_np, requires_grad=True).shard(DEVS4, 1)
  w2s = Tensor(w2_np, requires_grad=True).shard(DEVS4, 0)
  gys = Tensor(gy_np).shard(DEVS4, None)
  (((xs @ w1s).relu() @ w2s) * gys).sum().backward()

  close(xs.grad, xr.grad, atol=1e-4)
  close(w1s.grad, w1r.grad, atol=1e-4)
  close(w2s.grad, w2r.grad, atol=1e-4)


def test_sharded_adamw_data_parallel_matches_single_device():
  def run(shard: bool):
    Tensor.manual_seed(7)
    m = nn.Linear(8, 4)
    if shard:
      m.weight = m.weight.shard(DEVS4, None)
      m.bias = m.bias.shard(DEVS4, None)
    opt = optim.AdamW([m.weight, m.bias], lr=1e-2, weight_decay=0.05)
    drng = np.random.default_rng(13)
    for _ in range(5):
      x = drng.standard_normal((16, 8)).astype(np.float32)
      y = drng.integers(0, 4, 16).astype(np.int32)
      X = Tensor(x).shard(DEVS4, 0) if shard else Tensor(x)
      Y = Tensor(y).shard(DEVS4, 0) if shard else Tensor(y)
      opt.zero_grad()
      m(X).cross_entropy(Y).backward()
      opt.step()
    return m.weight.numpy(), m.bias.numpy()

  w_s, b_s = run(True)
  w_r, b_r = run(False)
  close(w_s, w_r, atol=1e-5)
  close(b_s, b_r, atol=1e-5)


def test_sharded_movement_ops_and_broadcast():
  a = r(8, 12)
  t = Tensor(a).shard(DEVS4, 0)
  close(t.T, a.T)
  close(t.reshape(4, 2, 12), a.reshape(4, 2, 12))
  close(t.reshape(96), a.reshape(96))
  b = r(12,)
  close(t + Tensor(b).shard(DEVS4, None), a + b)
  close(t.pad(((0, 0), (1, 2))), np.pad(a, ((0, 0), (1, 2))))
  close(t.shrink(((0, 8), (2, 10))), a[:, 2:10])
  close(t.flip(1), np.flip(a, axis=1))
  close(t.flip(0), np.flip(a, axis=0))


def test_sharded_embedding_lookup_and_grad():
  w_np = r(16, 8)
  idx_np = np.array([[0, 3, 3, 5], [2, 1, 0, 15], [4, 4, 7, 8], [1, 2, 3, 4]], dtype=np.int32)
  # Reference
  w_r = Tensor(w_np, requires_grad=True)
  w_r.gather(Tensor(idx_np), axis=0).sum().backward()
  # Data-parallel embedding lookup: W replicated, idx sharded(0)
  w_s = Tensor(w_np, requires_grad=True).shard(DEVS4, None)
  idx_s = Tensor(idx_np).shard(DEVS4, 0)
  y = w_s.gather(idx_s, axis=0)
  close(y, w_np[idx_np])
  y.sum().backward()
  close(w_s.grad, w_r.grad, atol=1e-5)
