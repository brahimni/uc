"""Translation validation of the simplifier: check what the real code did, every time it did it.

While a corpus runs (the .uir tests of weeks 1-5, the model tests that build GPT-2 and friends, and random
expressions), every rule firing inside uc.symbolic is recorded as (rule index, term before, term after), and every
call to simplify() as (input, output).  Each one is then proved sound with Z3 against formal/semantics.py: for every
value of the leaves allowed by their bounds, the output is defined whenever the input is, and they are equal.

This complements formal/rules.py: rules.py proves the identities for all constants; this checks the code that
applies them (pattern matching, bounds, the sum canonicalizer, the div/mod splitter) on the terms the compiler
actually builds.

    python formal/tv.py                      # .uir tests + random expressions
    python formal/tv.py --pytest tests/week06/test_models.py --random 0
    python formal/tv.py --random 5000 --seed 3
"""
from __future__ import annotations
import argparse, collections, os, pathlib, random, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "compiler"))
sys.path.insert(0, str(ROOT / "formal"))
from uc.dtype import dtypes
from uc.uop import Ops, UOp
from uc import symbolic as S
from semantics import equivalent


LOOP_OPS = frozenset({Ops.END, Ops.ACC})


class Recorder:
  def __init__(self, limit_per_rule: int = 4000):
    self.firings: dict[tuple, int] = {}             # (rule, before, after) -> count
    self.calls: dict[tuple, int] = {}               # (input, output) of simplify() -> count
    self.limit = limit_per_rule
    self.per_rule = collections.Counter()
    self.index = {id(fn): i for i, (_, fn) in enumerate(S.symbolic_pm._all)}

  def install(self):
    pm, rec = S.symbolic_pm, self
    def rewrite(u):
      rules = pm._by_op.get(u.op, pm._wild)
      for pat, fn in rules:
        binds = pat.match(u)
        if binds is not None:
          res = fn(**binds)
          if res is not None:
            i = rec.index[id(fn)]
            rec.per_rule[i] += 1
            key = (i, u, res)
            if key in rec.firings or rec._room(i):
              rec.firings[key] = rec.firings.get(key, 0) + 1
            return res
      return None
    pm.rewrite = rewrite
    gr = S.graph_rewrite
    def graph_rewrite(u, p):
      out = gr(u, p)
      if p is pm and out is not u:
        rec.calls[(u, out)] = rec.calls.get((u, out), 0) + 1
      return out
    S.graph_rewrite = graph_rewrite
    self._count = collections.Counter()

  def _room(self, i):
    self._count[i] += 1
    return self._count[i] <= self.limit


# ---------------------------------------------------------------------------
def random_exprs(n: int, seed: int) -> None:
  """Feed simplify() random index-like expressions: affine sums of ranges and bounded vars, nested div/mod by
  positive constants, min/max/where, comparisons.  The shapes the rangeifier and the GPU mapper build."""
  rng = random.Random(seed)
  c = lambda x: UOp.const(dtypes.i32, x)
  for t in range(n):
    leaves = [UOp(Ops.RANGE, dtypes.i32, (), (rng.choice([1, 2, 3, 4, 7, 8, 16, 32, 64, 100, 1024]), 900000 + t * 8 + j, None))
              for j in range(rng.randint(1, 3))]
    if rng.random() < 0.5:
      lo = rng.randint(-20, 20)
      leaves.append(UOp(Ops.VAR, dtypes.i32, (), (lo, lo + rng.randint(0, 64), f"x{t}")))
    if rng.random() < 0.1:
      leaves.append(UOp(Ops.VAR, dtypes.i32, (), (S.I32_MIN, S.I32_MAX, f"w{t}")))

    def e(d):
      if d == 0 or rng.random() < 0.2:
        return rng.choice(leaves) if rng.random() < 0.8 else c(rng.choice([0, 1, -1, 2, 3, 4, 8, 16, 100]))
      r = rng.random()
      if r < 0.30: return UOp(Ops.ADD, dtypes.i32, (e(d - 1), e(d - 1)))
      if r < 0.45: return UOp(Ops.MUL, dtypes.i32, (e(d - 1), c(rng.choice([-1, 2, 3, 4, 8, 16, 32, 1000]))))
      if r < 0.60: return UOp(Ops.DIV, dtypes.i32, (e(d - 1), c(rng.choice([1, 2, 3, 4, 8, 16, 7]))))
      if r < 0.75: return UOp(Ops.MOD, dtypes.i32, (e(d - 1), c(rng.choice([1, 2, 3, 4, 8, 16, 7]))))
      if r < 0.80: return UOp(Ops.SUB, dtypes.i32, (e(d - 1), e(d - 1)))
      if r < 0.85: return UOp(rng.choice([Ops.MAX, Ops.MIN]), dtypes.i32, (e(d - 1), e(d - 1)))
      if r < 0.90: return UOp(Ops.NEG, dtypes.i32, (e(d - 1),))
      if r < 0.95:
        cond = UOp(rng.choice([Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE]), dtypes.bool, (e(d - 1), e(d - 1)))
        return UOp(Ops.WHERE, dtypes.i32, (cond, e(d - 1), e(d - 1)))
      return UOp(rng.choice([Ops.AND, Ops.OR, Ops.XOR]), dtypes.i32, (e(d - 1), e(d - 1)))

    root = e(rng.randint(2, 5))
    if rng.random() < 0.3:
      root = UOp(rng.choice([Ops.CMPLT, Ops.CMPNE]), dtypes.bool, (root, e(2)))
    try:
      S.simplify(root)
    except Exception:
      pass        # e.g. folding a constant division by zero: a compile error, not a wrong answer


def run_pytest(paths: list[str]) -> None:
  import pytest
  os.environ.setdefault("UC_THREADS", "1")
  code = pytest.main(["-q", "-p", "no:cacheprovider", "-p", "no:xdist", "--rootdir", str(ROOT), *paths])
  if code: raise RuntimeError(f"scalar corpus pytest failed ({code})")


# ---------------------------------------------------------------------------
def validate(rec: Recorder, timeout_ms: int, verbose: bool = True) -> list[str]:
  from rules import rule_comments
  comments = rule_comments()
  stats = collections.defaultdict(lambda: collections.Counter())
  bad, t0 = [], time.time()
  for (i, before, after), _ in rec.firings.items():
    st, why = equivalent(before, after, timeout_ms)
    stats[i][st] += 1
    if st in ("refuted", "unknown"):
      bad.append(f"{st} rule {i} ({comments[i]}):\n  before:\n{_indent(before.render())}\n  after:\n{_indent(after.render())}\n  {why}")
  whole = collections.Counter()
  for (before, after), _ in rec.calls.items():
    if any(u.op in LOOP_OPS for u in before.toposort()):
      whole["loop"] += 1      # a loop is opaque to the scalar semantics; its rewrites were checked one firing at a time
      continue
    st, why = equivalent(before, after, timeout_ms)
    whole[st] += 1
    if st in ("refuted", "unknown"):
      bad.append(f"{st} simplify():\n  before:\n{_indent(before.render())}\n  after:\n{_indent(after.render())}\n  {why}")
  if verbose:
    print(f"\n== rule firings validated with Z3 ({time.time() - t0:.0f}s)")
    print(f"  {'rule':>4} {'fired':>8} {'distinct':>8} {'proved':>7} {'trusted':>7} {'refuted':>7} {'unknown':>7}  comment")
    for i in range(len(comments)):
      s = stats.get(i, collections.Counter())
      n = sum(s.values())
      print(f"  {i:4d} {rec.per_rule[i]:8d} {n:8d} {s['proved']:7d} {s['trusted']:7d} {s['refuted']:7d} {s['unknown']:7d}  {comments[i][:60]}")
    never = [i for i in range(len(comments)) if rec.per_rule[i] == 0]
    print(f"  rules that never fired in this corpus: {never or 'none'}")
    print(f"== whole simplify() calls: {sum(whole.values())} distinct, proved {whole['proved']}, trusted {whole['trusted']}, "
          f"refuted {whole['refuted']}, unknown {whole['unknown']}, contain loops (checked per firing) {whole['loop']}")
    for b in bad[:20]:
      print("\nUNRESOLVED OR REFUTED " + b)
    print(f"== {len(bad)} UNRESOLVED OR REFUTED" if bad else "== NO UNKNOWN OR REFUTED CHECKS")
  return bad


def _indent(s: str) -> str:
  return "\n".join("    " + l for l in s.splitlines()[-25:])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--pytest", nargs="*", default=None, help="test paths to run as the corpus (default: weeks 1-5)")
  ap.add_argument("--random", type=int, default=3000)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--timeout-ms", type=int, default=120000)
  ap.add_argument("--limit", type=int, default=4000, help="distinct firings kept per rule")
  a = ap.parse_args()
  rec = Recorder(a.limit)
  rec.install()
  paths = a.pytest if a.pytest is not None else [str(ROOT / f"tests/week0{w}") for w in range(1, 6)]
  if paths:
    run_pytest(paths)
  if a.random:
    random_exprs(a.random, a.seed)
  print(f"recorded {sum(rec.per_rule.values())} firings ({len(rec.firings)} distinct kept), {len(rec.calls)} distinct simplify() calls")
  sys.exit(1 if validate(rec, a.timeout_ms) else 0)


if __name__ == "__main__":
  main()
