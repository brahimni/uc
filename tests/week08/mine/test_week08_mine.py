"""Week 8: author's tests for the CUDA runtime, the GPU mappings and the renderer.
The first group needs no GPU.  The rest does; without one, run it with UC_CUDA_EMU=1 (see reference/cuda_emu)."""
import threading
import numpy as np
import pytest
from uc import Tensor, dtypes, stats
from uc.errors import CompileError
from uc.jit import jit
from uc.renderer_cuda import render_launch
from uc.uop import Ops
from helpers import close, gpu_launches, needs_cuda, run_cuda, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(8)


def f32(*s):
  return rng.standard_normal(s).astype(np.float32)


def cpu(x):
  return Tensor(x, device="CPU")


# ---------------------------------------------------------------- mapping and rendering, without a GPU
@pytest.mark.parametrize("n", [1, 31, 32, 33, 257, 100_000])
def test_map_covers_every_element_once(monkeypatch, n):
  (l,) = gpu_launches(monkeypatch, lambda: cpu(f32(n)) + 1.0)
  assert l.block % 32 == 0 and l.block <= 256          # shuffles need full warps
  assert (l.grid - 1) * l.block < n <= l.grid * l.block


def test_mapping_choices(monkeypatch):
  shape = lambda make: [(l.grid, l.block) for l in gpu_launches(monkeypatch, make)]
  assert shape(lambda: cpu(f32(50, 300)).sum(axis=1)) == [(50, 96)]                   # one block per row: 75 x 4 lanes
  assert len(shape(lambda: cpu(f32(1 << 16)).sum())) == 2                             # two stages
  assert len(shape(lambda: cpu(f32(100)).sum())) == 1
  assert shape(lambda: cpu(f32(200, 64)) @ cpu(f32(64, 300))) == [(2 * 3, 256)]    # 128x128 tiles
  monkeypatch.setenv("UC_OPT", "0")
  assert shape(lambda: cpu(f32(50, 300)).sum(axis=1)) == [(1, 64)]                    # one thread per row


def test_equal_kernels_render_equally(monkeypatch):
  # the compile cache is keyed by source text: fresh UOp ids must not leak into it
  make = lambda: (cpu(f32(40, 7)) * 2.0).sum(axis=0)
  a, b = (["\n".join(render_launch(l) for l in gpu_launches(monkeypatch, make))] for _ in range(2))
  assert a == b


# ---------------------------------------------------------------- on the GPU
gpu = needs_cuda


@gpu
@pytest.mark.parametrize("n", [1, 255, 256, 257, 8191, 8192, 8193, 100_003])
@pytest.mark.parametrize("op", ["sum", "max", "min"])
def test_full_reductions_across_mapping_thresholds(n, op):
  x = rng.integers(-100, 0, n).astype(np.int32)        # all negative: a stray 0 would win max.  Sums are exact in f32
  assert getattr(Tensor(x, device="CUDA"), op)().item() == getattr(x, op)()
  y = x.astype(np.float32)
  assert getattr(Tensor(y, device="CUDA"), op)().item() == getattr(y.astype(np.float64), op)()


@gpu
@pytest.mark.parametrize("shape", [(3, 5, 7), (1, 300, 1), (33, 2, 65), (257, 1, 3)])
def test_reduce_any_axis(shape):
  x = f32(*shape)
  for axis in (0, 1, 2, (0, 1), (0, 2), (1, 2)):
    close(Tensor(x, device="CUDA").sum(axis=axis), x.sum(axis=axis), atol=1e-3)
    close(Tensor(x, device="CUDA").max(axis=axis), x.max(axis=axis))


@gpu
def test_int_sum_wraps_and_nan_propagates():
  x = np.full(10_000, 2**30, np.int32)
  assert Tensor(x, device="CUDA").sum().item() == int(x.sum(dtype=np.int32))
  y = f32(9000); y[8765] = np.nan
  assert np.isnan(Tensor(y, device="CUDA").max().item()) and np.isnan(Tensor(y, device="CUDA").sum().item())


@gpu
@pytest.mark.parametrize("shape,axis", [((40, 300), -1), ((3, 5, 1000), -1), ((300, 7), 0), ((2, 1), -1)])
def test_row_reductions_share_one_kernel(shape, axis):
  # softmax = max, sum and an elementwise epilogue over one axis: in-block reductions, no scratch buffers
  x = f32(*shape)
  e = np.exp(x - x.max(axis=axis, keepdims=True))
  stats.reset()
  out = Tensor(x, device="CUDA").softmax(axis).numpy()
  assert stats.kernels == 1
  close(out, e / e.sum(axis=axis, keepdims=True))
  mu, var = x.mean(axis=axis, keepdims=True), x.var(axis=axis, keepdims=True)
  close(Tensor(x, device="CUDA").layernorm(axis), (x - mu) / np.sqrt(var + 1e-5), atol=1e-3)


@gpu
@pytest.mark.parametrize("R,C", [(64, 768), (33, 128)])
def test_layernorm_rows_in_one_kernel_each_way(monkeypatch, R, C):
  """Training reads a layernorm's mean and variance twice: the normalized output, then the backward.  The normalizing
  kernel computes both in its block and stores them (schedule._row_side_reduces): one read of x instead of three, two
  kernels fewer.  The backward's variance term, read by the mean's gradient and by dx, is recomputed in that one row
  kernel instead of stored (schedule._unstore_row_locals): one kernel fewer.  The numbers do not change."""
  import uc.schedule as sch
  x, g, b, w = f32(R, C), f32(C), f32(C), f32(R, C)
  def step(side, local):
    monkeypatch.setattr(sch, "ROW_SIDE", side)
    monkeypatch.setattr(sch, "ROW_LOCAL", local)
    X, G, B = (Tensor(a, device="CUDA", requires_grad=True) for a in (x, g, b))
    stats.reset()
    ((X.layernorm() * G + B) * Tensor(w, device="CUDA")).sum().backward()
    out = [t.grad.numpy() for t in (X, G, B)]
    return stats.kernels, out
  seen, orig = [], sch._row_side_item
  monkeypatch.setattr(sch, "_row_side_item", lambda *a: (seen.append(orig(*a)), seen[-1])[1])
  n_both, both = step(True, True)
  assert [len(it.kernel.row_side) for it in seen] == [2]
  n_side, side = step(True, False)
  n_none, none = step(False, False)
  assert n_side == n_none - 2 and n_both == n_side - 1, (n_both, n_side, n_none)
  for got in (both, side):
    for a, c in zip(got, none):
      np.testing.assert_array_equal(a, c)
  mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
  xh = (x - mu) / np.sqrt(var + 1e-5)
  dxh = w * g
  close(both[0], (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True)) / np.sqrt(var + 1e-5), atol=1e-3)
  close(both[1], (w * xh).sum(0), atol=1e-3)
  close(both[2], w.sum(0), atol=1e-3)


@gpu
def test_layernorm_kernel_also_stores_the_residual_stream(monkeypatch):
  """A residual stream r = x + a + b + c + d (stored: it reads five buffers and has several readers) feeding a
  layernorm: the layernorm's one kernel computes r, its statistics and its bf16 output, and stores r beside the
  output for the other readers (schedule._row_side_reduces): no separate pass over r, the same numbers."""
  import uc.schedule as sch
  R, C = 48, 256
  ins = [f32(R, C) for _ in range(5)]
  g, bb, w, w2 = f32(C), f32(C), f32(R, C), f32(R, C)
  def step(on):
    monkeypatch.setattr(sch, "ROW_SIDE", on)
    X = [Tensor(a, device="CUDA", requires_grad=True) for a in ins]
    G = Tensor(g, device="CUDA", requires_grad=True)
    r = X[0] + X[1] + X[2] + X[3] + X[4]
    y = (r.layernorm() * G + Tensor(bb, device="CUDA")).cast(dtypes.bf16).cast(dtypes.f32)
    stats.reset()
    ((y * Tensor(w, device="CUDA")).sum() + (r * r * Tensor(w2, device="CUDA")).sum()).backward()
    return stats.kernels, [t.grad.numpy() for t in X + [G]]
  seen, orig = [], sch._row_side_item
  monkeypatch.setattr(sch, "_row_side_item", lambda *a: (seen.append((a[2], orig(*a))), seen[-1][1])[1])
  n_on, on = step(True)
  assert any(any(r.op is not Ops.REDUCE for r in rs) for rs, _ in seen)        # r itself went into a host
  n_off, off = step(False)
  assert n_on < n_off
  # the same arithmetic in the same order; the CUDA compiler contracts a * b + c into one FMA across statements
  # (fmad=true), so recomputing r inline instead of loading it may move a value by an ulp
  for a, c in zip(on, off):
    np.testing.assert_allclose(a, c, rtol=1e-5, atol=1e-6)


@gpu
def test_large_grid():
  n = 9_000_001                                        # 35157 blocks, the last one almost empty
  x = np.arange(n, dtype=np.int32)
  assert np.array_equal((Tensor(x, device="CUDA") + 1).numpy(), x + 1)


@gpu
def test_mixed_dtypes():
  i, f, b = rng.integers(-50, 50, (37, 11)).astype(np.int32), f32(37, 11), rng.random((37, 11)) < 0.5
  I, F, B = (Tensor(a, device="CUDA") for a in (i, f, b))
  close(B.where(I.cast(dtypes.f32) * F, F), np.where(b, i * f, f))
  close(F.cast(dtypes.f16).cast(dtypes.f32), f.astype(np.float16).astype(np.float32))
  assert np.array_equal(I.cast(dtypes.i64).numpy(), i.astype(np.int64)) and np.array_equal((I < 3).numpy(), i < 3)
  assert int(B.cast(dtypes.i32).sum().item()) == int(b.sum())


@gpu
def test_scatter_with_colliding_indices():
  # the gradient of an embedding: thousands of threads add to 5 rows
  idx, g = rng.integers(0, 5, 4000), f32(4000, 3)
  w = Tensor(np.zeros((5, 3), np.float32), device="CUDA", requires_grad=True)
  (w.gather(Tensor(idx.astype(np.int32), device="CUDA")) * Tensor(g, device="CUDA")).sum().backward()
  ref = np.zeros((5, 3)); np.add.at(ref, idx, g)
  close(w.grad, ref, atol=1e-3)


def random_program(seed, device):
  """A random chain of tensor ops.  Every draw depends on the seed only, so each device runs the same program."""
  g, dims = np.random.default_rng(seed), (1, 2, 3, 7, 16, 31, 33, 40)
  ints = seed % 4 == 0
  def leaf(*shape):
    return Tensor(g.integers(-9, 10, shape).astype(np.int32) if ints else g.standard_normal(shape).astype(np.float32), device=device)
  x = leaf(*(int(d) for d in g.choice(dims, g.integers(1, 4))))
  for _ in range(g.integers(3, 9)):
    ax = int(g.integers(x.ndim)) if x.ndim else 0
    op = g.choice(["alu", "alu", "unary", "reduce", "permute", "pad", "shrink", "flip", "expand", "matmul", "norm", "contiguous"])
    if op == "alu":
      y = leaf(*x.shape)
      x = [lambda: x + y, lambda: x * y, lambda: x.maximum(y), lambda: (x < y).where(x, y), lambda: x - 2 * y][g.integers(5)]()
    elif op == "unary":
      x = x.relu() - x.abs() if ints else [x.sin, x.tanh, x.sigmoid, x.relu, lambda: x.abs().sqrt()][g.integers(5)]()
    elif op == "contiguous":
      x = x.contiguous()
    elif x.ndim == 0:
      x = x.reshape(1, 1).expand(int(g.choice(dims)), 5)
    elif op == "reduce":
      x = getattr(x, str(g.choice(["sum", "max", "min"])))(axis=ax, keepdim=bool(g.integers(2)))
    elif op == "permute":
      x = x.permute(*(int(a) for a in g.permutation(x.ndim)))
    elif op == "pad":
      x = x.pad(tuple((int(g.integers(3)), int(g.integers(3))) for _ in x.shape))
    elif op == "shrink":
      x = x.shrink(tuple((int(lo := g.integers(d)), int(g.integers(lo + 1, d + 1))) for d in x.shape))
    elif op == "flip":
      x = x.flip(ax)
    elif op == "expand" and x.numel() < 5000:
      x = x.unsqueeze(ax).expand(*x.shape[:ax], int(g.choice(dims)), *x.shape[ax:])
    elif op == "matmul" and x.ndim >= 2 and not ints:
      x = x @ leaf(x.shape[-1], int(g.choice(dims)))
    elif op == "norm" and not ints:
      x = x.softmax(ax)
  return x.numpy()


@gpu
@pytest.mark.parametrize("seed", range(40))
def test_random_programs_match_the_cpu(monkeypatch, seed):
  want = random_program(seed, "CPU")
  if seed % 2:                                         # also under a random legal mapping
    monkeypatch.setenv("UC_OPT_FUZZ", str(seed))
  got = random_program(seed, "CUDA")
  assert got.shape == want.shape and got.dtype == want.dtype
  if want.dtype == np.int32:
    assert np.array_equal(got, want)
  else:
    close(got, want, atol=1e-3 * max(1.0, float(np.abs(want).max())), rtol=1e-3)


@gpu
def test_jit_replays_on_new_data():
  w = Tensor(f32(6, 6), device="CUDA")
  step = jit(lambda x: ((x @ w).relu().sum(axis=1) * 2.0).realize())
  for _ in range(4):
    a = f32(9, 6)
    close(step(Tensor(a, device="CUDA").realize()), np.maximum(a @ w.numpy(), 0).sum(1) * 2, atol=1e-4)


@gpu
def test_freed_memory_is_reused():
  from uc.runtime import cuda
  dev, x = cuda.device("CUDA"), Tensor(f32(777, 11), device="CUDA").realize()
  def step():
    y = (x * 2.0 + 1.0).realize()
    return (y.sum(axis=0) - 1.0).numpy()
  step(); step()
  pooled = sum(map(len, dev.pool.values()))
  assert pooled > 0
  first = step()
  for _ in range(10):
    assert np.array_equal(step(), first)
  assert sum(map(len, dev.pool.values())) == pooled


@gpu
def test_out_of_memory_returns_the_pool_and_retries(monkeypatch):
  from uc.runtime import cuda
  dev = cuda.device("CUDA")
  Tensor(f32(12345), device="CUDA").realize()          # freed at once: something for the pool
  assert any(dev.pool.values())
  alloc, calls = dev.drv.lib.cuMemAlloc_v2, []
  def full_until_retry(ptr, n):
    calls.append(n)
    return 2 if len(calls) == 1 else alloc(ptr, n)
  monkeypatch.setattr(dev.drv.lib, "cuMemAlloc_v2", full_until_retry)
  x = f32(54321)
  assert np.array_equal(Tensor(x, device="CUDA").numpy(), x)
  assert len(calls) == 2
  monkeypatch.setattr(dev.drv.lib, "cuMemAlloc_v2", lambda ptr, n: 2)
  with pytest.raises(cuda.CudaError, match="OUT_OF_MEMORY"):
    Tensor(f32(54322), device="CUDA")


@gpu
def test_works_from_another_python_thread():
  # the driver's current context is per OS thread
  x, out = f32(1000), []
  t = threading.Thread(target=lambda: out.append((Tensor(x, device="CUDA") * 3.0).numpy()))
  t.start(); t.join()
  close(out[0], x * 3)


@gpu
def test_errors_are_readable():
  from uc.runtime import cuda
  with pytest.raises(cuda.CudaError, match="CUDA:99"):
    Tensor([1.0], device="CUDA:99")
  with pytest.raises(CompileError, match="(?s)undefined_name.*CUDA source"):
    run_cuda('extern "C" __global__ void kernel(float *a) { a[0] = undefined_name; }', 1, 32, f32(4))
  with pytest.raises(CompileError, match="move it with .to"):
    (Tensor(f32(3), device="CUDA") + Tensor(f32(3), device="CPU")).realize()
