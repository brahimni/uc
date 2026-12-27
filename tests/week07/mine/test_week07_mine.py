"""Week 7 mine/: opt legality refusals, prime/degenerate shape fuzzing, odd-length parallel reductions, and stats."""
from __future__ import annotations
import numpy as np
import pytest
from uc import Tensor, dtypes, opt, stats
from uc.ir import BufferAlloc, ExecScope, MemSpace
from uc.linearize import (
  AccumStmt, ComputeStmt, Kernel, LoadStmt, LoopStmt, ReduceStmt,
  ScatterAddStmt, StoreStmt, ZeroStmt,
)
from uc.uop import Ops, UOp
from helpers import close, skip_if_shim

pytestmark = skip_if_shim
rng = np.random.default_rng(7)


def _r(*s):
  return rng.standard_normal(s).astype(np.float32)


def _mk_elem_kernel(n: int = 16, m: int | None = None) -> Kernel:
  a = BufferAlloc(1, n * (m or 1), dtypes.f32, "CPU:0", MemSpace.GLOBAL)
  b = BufferAlloc(2, n * (m or 1), dtypes.f32, "CPU:0", MemSpace.GLOBAL)
  pa = UOp(Ops.PARAM, dtypes.f32, (), (1, a.size))
  if m is None:
    ri = UOp(Ops.RANGE, dtypes.i32, (), (n, 0, ExecScope.SERIAL))
    ld = UOp(Ops.LOAD, dtypes.f32, (pa, ri))
    return Kernel("k", [a, b], [LoopStmt(ri, n, ExecScope.SERIAL, [LoadStmt(ld, a, ri), StoreStmt(b, ri, ld)])])
  ri = UOp(Ops.RANGE, dtypes.i32, (), (n, 0, ExecScope.SERIAL))
  rj = UOp(Ops.RANGE, dtypes.i32, (), (m, 1, ExecScope.SERIAL))
  mul = UOp(Ops.MUL, dtypes.i32, (ri, UOp.const(dtypes.i32, m)))
  idx = UOp(Ops.ADD, dtypes.i32, (mul, rj))
  ld = UOp(Ops.LOAD, dtypes.f32, (pa, idx))
  inner = [ComputeStmt(mul), ComputeStmt(idx), LoadStmt(ld, a, idx), StoreStmt(b, idx, ld)]
  return Kernel("k2d", [a, b], [LoopStmt(ri, n, ExecScope.SERIAL, [LoopStmt(rj, m, ExecScope.SERIAL, inner)])])


def _mk_scatter_kernel() -> Kernel:
  a = BufferAlloc(1, 8, dtypes.f32, "CPU:0", MemSpace.GLOBAL)
  ri = UOp(Ops.RANGE, dtypes.i32, (), (4, 0, ExecScope.SERIAL))
  c = UOp.const(dtypes.f32, 1.0)
  return Kernel("ksa", [a], [ZeroStmt(a), LoopStmt(ri, 4, ExecScope.SERIAL, [ScatterAddStmt(a, ri, c)])])


# ---------------------------------------------------------------------------
# Legality refusal tests (one+ per action)
# ---------------------------------------------------------------------------
def test_refuse_split_illegal():
  k = _mk_elem_kernel(16)
  with pytest.raises(opt.OptError):
    opt.split(k, 0, 1)
  with pytest.raises(opt.OptError):
    opt.split(k, 0, 16)
  with pytest.raises(opt.OptError):
    opt.split(k, 5, 2)


def test_refuse_reorder_illegal():
  k = _mk_elem_kernel(8, 8)
  with pytest.raises(opt.OptError):
    opt.reorder(k, (0, 0))
  with pytest.raises(opt.OptError):
    opt.reorder(k, (0, 1, 2))
  with pytest.raises(opt.OptError):
    opt.reorder(_mk_scatter_kernel(), (0,))


def test_refuse_unroll_illegal():
  k = _mk_elem_kernel(128)
  with pytest.raises(opt.OptError):
    opt.unroll(k, 0)  # bound > 64 without split factor
  kp = opt.parallel(_mk_elem_kernel(16), 0)
  with pytest.raises(opt.OptError):
    opt.unroll(kp, 0)


def test_refuse_upcast_illegal():
  k7 = _mk_elem_kernel(7)
  with pytest.raises(opt.OptError):
    opt.upcast(k7, 0, width=4)  # 7 % 4 != 0
  k16 = _mk_elem_kernel(16)
  with pytest.raises(opt.OptError):
    opt.upcast(k16, 0, width=3)  # invalid SIMD width
  with pytest.raises(opt.OptError):
    opt.upcast(_mk_scatter_kernel(), 0, width=4)


def test_refuse_parallel_illegal():
  k = _mk_elem_kernel(8, 8)
  with pytest.raises(opt.OptError):
    opt.parallel(k, 1)  # inner loop forbidden
  kp = opt.parallel(k, 0)
  with pytest.raises(opt.OptError):
    opt.parallel(kp, 0)  # already parallel
  with pytest.raises(opt.OptError):
    opt.parallel(_mk_scatter_kernel(), 0)


def test_refuse_parallel_reduce_illegal():
  k = _mk_elem_kernel(16)
  with pytest.raises(opt.OptError):
    opt.parallel_reduce(k)  # no ReduceStmt


def test_refuse_reg_tile_illegal():
  k = _mk_elem_kernel(16)
  with pytest.raises(opt.OptError):
    opt.reg_tile(k)


# ---------------------------------------------------------------------------
# Edge-shape & fuzzing correctness tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_prime_matmul_fuzz(seed, monkeypatch):
  a, b = _r(17, 23), _r(23, 19)
  monkeypatch.setenv("UC_OPT_FUZZ", str(seed))
  close(Tensor(a) @ Tensor(b), a @ b, atol=1e-4)


def test_prime_matmul_opt_on_off(monkeypatch):
  a, b = _r(17, 23), _r(23, 19)
  monkeypatch.setenv("UC_OPT", "0")
  base = (Tensor(a) @ Tensor(b)).numpy()
  monkeypatch.setenv("UC_OPT", "1")
  close(Tensor(a) @ Tensor(b), base, atol=1e-4)


@pytest.mark.parametrize("shape", [(1, 1024), (1024, 1), (3, 1, 7)])
def test_degenerate_shapes(shape):
  a = _r(*shape)
  close((Tensor(a) * 2.0 + 1.0).relu(), np.maximum(a * 2.0 + 1.0, 0.0), atol=1e-5)
  close(Tensor(a).sum(axis=-1), a.sum(axis=-1), atol=1e-4)


@pytest.mark.parametrize("threads", ["1", "3", "4"])
def test_odd_length_parallel_reductions(threads, monkeypatch):
  monkeypatch.setenv("UC_THREADS", threads)
  xi = (np.arange(100003, dtype=np.int32) % 11) - 5
  assert Tensor(xi).sum().item() == int(xi.sum())
  assert Tensor(xi).max().item() == int(xi.max())
  assert Tensor(xi).min().item() == int(xi.min())
  xf = _r(100003)
  close(Tensor(xf).sum(), xf.sum(), atol=1e-2, rtol=1e-4)


def test_stats_flops_and_bytes():
  a, b = Tensor(_r(64, 64)).realize(), Tensor(_r(64, 64)).realize()
  stats.reset()
  (a @ b).realize()
  assert stats.kernels == 1
  assert stats.flops >= 64 * 64 * 64
  assert stats.bytes >= 3 * 64 * 64 * 4
