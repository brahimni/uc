"""Formal checks of the compiler (formal/README.md).  Needs z3-solver: pip install z3-solver."""
import pathlib, sys
import pytest

z3 = pytest.importorskip("z3")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "formal"))


def test_every_simplifier_rule_is_proved_sound():
  import rules
  failures = rules.run(verbose=False)
  assert not failures, "\n".join(failures)


def test_simplifier_firings_on_random_index_expressions_are_sound():
  import tv
  from uc import symbolic
  rec = tv.Recorder(limit_per_rule=300)
  saved = (symbolic.symbolic_pm.rewrite, symbolic.graph_rewrite)
  rec.install()
  try:
    tv.random_exprs(400, seed=1)
  finally:
    symbolic.symbolic_pm.rewrite, symbolic.graph_rewrite = saved
  assert not tv.validate(rec, timeout_ms=20000, verbose=False)


def test_loop_optimizations_preserve_meaning_on_a_matmul():
  import numpy as np
  import tv_kernels
  from uc import opt, Tensor
  seen = []
  real = opt.optimize_kernel
  opt.optimize_kernel = lambda k: (seen.append(k), real(k))[1]
  try:
    a = Tensor(np.ones((6, 5), np.float32)); b = Tensor(np.ones((5, 7), np.float32))
    ((a @ b).relu() + 1).realize()
  finally:
    opt.optimize_kernel = real
  assert seen
  for k in seen:
    for s in range(6):
      st, why = tv_kernels.check_pair(k, opt._apply_fuzz(k, s))
      assert st in ("exact", "real", "skip"), f"{st}: {why}"


def test_gpu_backend_number_formats_softmax_and_tiling():
  import gpu
  res = gpu.run("ACE")
  bad = [r for r in res if r[1] != "PROVED"]
  assert not bad, bad


def test_gpu_backend_split_layout_and_vector_mappings():
  import gpu
  res = gpu.run("BD")
  bad = [r for r in res if r[1] != "PROVED"]
  assert not bad, bad


def test_gpu_backend_row_stats_and_f32_attention():
  import gpu
  res = gpu.run("F")
  bad = [r for r in res if r[1] != "PROVED"]
  assert not bad, bad


def test_gpu_backend_staged_output_rows():
  import gpu
  res = gpu.run("G")
  bad = [r for r in res if r[1] != "PROVED"]
  assert not bad, bad


def test_stream_certificates_reject_wrong_plans(monkeypatch):
  import numpy as np
  import streams
  from dataclasses import replace
  from uc import Tensor, opt, dtypes
  from uc.uop import UOp
  captured = []
  def record(k):
    captured.append(k)
    return k
  monkeypatch.setattr(opt, "optimize_kernel", record)
  x = Tensor(np.ones((64,64), dtype=np.float32))
  (x @ Tensor(np.ones((64,64), dtype=np.float32))).realize()
  k = captured[-1]
  tile = opt.reg_tile(k)
  assert streams.certify(k, tile)[0] == "exact"
  wrong = replace(tile, reg_tile=replace(tile.reg_tile, a_sm=1))
  assert streams.certify(k, wrong)[0] != "exact"
  Tensor(np.arange(10003, dtype=np.int32)).sum().realize()
  k = captured[-1]
  partial = opt.parallel_reduce(k)
  assert streams.certify(k, partial)[0] == "exact"
  wrong = replace(partial, par_reduce=replace(partial.par_reduce, init=UOp.const(dtypes.i32, 1)))
  assert streams.certify(k, wrong)[0] != "exact"


def test_streaming_backward_and_vocab():
  import gpu
  assert all(status == "PROVED" for _, status, _ in gpu.run("H"))
