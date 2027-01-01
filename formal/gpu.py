"""4. The GPU backend: proofs about the CUDA code paths added for GPT-2 training speed (formal/README.md, level 4).

    python formal/gpu.py          # every check below (~1-2 min)

  A  bf16 rounding         the emulator's integer rounding == IEEE round-to-nearest-even to bf16, for every f32
  B  f32 GEMM as bf16x6    x = h + m + l exactly; products of bf16 values are exact in f32; the dropped products
                           are < 2^-24 of the leading one; both split layouts order K' alike (from opt_gpu's code)
  C  attention softmax     the online-softmax update keeps its invariant; scaling raw maxima == maxima of scaled
                           scores in f32; no NaN for rows with no key yet (and the guard is needed); masking only
                           the tiles that straddle the diagonal skips no score that needed it
  D  GPU mappings          vectorized maps / rows / column-sum slices: every lane's access is the 16-byte chunk
                           the renderer reads or writes (vec_rest), and the store covers each output exactly once
  E  GEMM tiling           persistent tile walks and split-K ranges cover every (tile, k-step) exactly once, for
                           the tile shapes _tma_shape picks at GPT-2's shapes (finite: checked exhaustively)

Each check prints PROVED, or FAILED with a counterexample.  What is *assumed* (the trusted base) is stated next to the
check: PTX instruction semantics (cvt.rn.* is IEEE rounding, ex2.approx(-inf) = +0), and for D the 16-byte
alignment of buffers (the arena aligns every allocation to 64 bytes)."""
from __future__ import annotations
import itertools, pathlib, sys, time
import z3

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "compiler"), str(ROOT / "formal"), str(ROOT / "tests")]

FP32, BF16 = z3.FPSort(8, 24), z3.FPSort(8, 8)
if not hasattr(z3, "fpIsFinite"):       # older z3 bindings
  z3.fpIsFinite = lambda v: z3.Not(z3.Or(z3.fpIsInf(v), z3.fpIsNaN(v)))
RNE = z3.RNE()
RESULTS: list[tuple[str, str, str]] = []


def check(name: str, claim: z3.BoolRef, assume: list | tuple = (), timeout_ms: int = 120000) -> bool:
  """Prove claim under assume: unsat of (assume and not claim)."""
  s = z3.Solver()
  s.set("timeout", timeout_ms)
  t0 = time.time()
  s.add(*assume)
  if assume and s.check() == z3.unsat:          # contradictory assumptions would "prove" anything
    RESULTS.append((name, "VACUOUS", ""))
    print(f"  VACUOUS  {name}: the assumptions cannot all hold", flush=True)
    return False
  s.add(z3.Not(claim))
  r = s.check()
  status = "PROVED" if r == z3.unsat else "FAILED" if r == z3.sat else "UNKNOWN"
  detail = "" if r != z3.sat else str(s.model())[:300]
  RESULTS.append((name, status, detail))
  print(f"  {status:8s} {name}  ({time.time() - t0:.1f}s){'  ' + detail if detail else ''}", flush=True)
  return r == z3.unsat


def satisfiable(name: str, cond: list, expect: bool = True) -> bool:
  """A sanity check that a guard matters: cond is satisfiable (a counterexample exists without the guard)."""
  s = z3.Solver()
  s.set("timeout", 60000)
  s.add(*cond)
  ok = (s.check() == z3.sat) == expect
  RESULTS.append((name, "PROVED" if ok else "FAILED", ""))
  print(f"  {'PROVED' if ok else 'FAILED':8s} {name}", flush=True)
  return ok


# ---------------------------------------------------------------------------------------------------------------
# A. bf16 rounding
# ---------------------------------------------------------------------------------------------------------------
def part_a() -> None:
  """renderer_cuda's uc_f32_to_bf16: on the GPU `cvt.rn.bf16.f32` (PTX: IEEE round-to-nearest-even; trusted), in the
  emulator (u + 0x7fff + ((u >> 16) & 1)) >> 16 on the bits.  Both map NaN to 0x7fc0 by an explicit test.  Proved:
  the integer formula is IEEE RNE to bf16 for every non-NaN f32, subnormals and infinities included -- so the
  emulator, the C backend and the GPU round identically."""
  print("A. bf16 rounding")
  u = z3.BitVec("u", 32)
  x = z3.fpBVToFP(u, FP32)
  soft = z3.Extract(15, 0, z3.LShR(u + 0x7FFF + (z3.LShR(u, 16) & 1), 16))
  ieee = z3.fpToIEEEBV(z3.fpFPToFP(RNE, x, BF16))
  check("A1 emulator rounding == IEEE RNE to bf16 (all non-NaN f32)", soft == ieee, [z3.Not(z3.fpIsNaN(x))])
  # uc_f32_to_bf16x2 packs (lo, hi): cvt.rn.bf16x2.f32 d, hi, lo puts its first source in the upper half (PTX ISA,
  # trusted); the emulator packs uc_pack(bf16(lo), bf16(hi)) -- the same rounding per half, by A1.


# ---------------------------------------------------------------------------------------------------------------
# B. f32 GEMMs as six bf16 products (opt_gpu._gemm_f32_split)
# ---------------------------------------------------------------------------------------------------------------
BF16_MAX_HALF_ULP = 2.0 ** 128 * (1 - 2.0 ** -9)      # values at or above round to inf in bf16


def to_bf(v): return z3.fpFPToFP(RNE, v, BF16)
def widen(v): return z3.fpFPToFP(RNE, v, FP32)        # exact: every bf16 value is an f32 value
def real(v): return z3.fpToReal(v)


def exact(op, *args) -> z3.BoolRef:
  """An IEEE operation is exact iff rounding up and rounding down give the same value (Z3 stays in bit-vectors)."""
  return z3.fpEQ(op(z3.RTP(), *args), op(z3.RTN(), *args))


def part_b() -> None:
  """_bf16_terms: h = bf16(x), r1 = x - h, m = bf16(r1), r2 = r1 - m, l = bf16(r2), the subtractions in f32.  With
  B1a-c, x = h + r1 = h + m + r2 = h + m + l holds over the reals (B1).  The GEMM forms the six products with the
  biggest terms, ah bh + ah bm + am bh + ah bl + am bm + al bh; each is exact in f32 (B2); the three it drops are
  below 3 * 2^-24 of |ah bh| (B3), under f32's half-ulp of the leading product."""
  print("B. f32 GEMM as bf16x6")
  x = z3.FP("x", FP32)
  ax = z3.fpAbs(x)
  in_range = [z3.fpIsFinite(x), z3.Or(z3.fpIsZero(x), z3.fpGEQ(ax, z3.FPVal(2.0 ** -110, FP32))),
              z3.fpLT(ax, z3.FPVal(BF16_MAX_HALF_ULP, FP32))]
  h = widen(to_bf(x))
  r1 = z3.fpSub(RNE, x, h)
  m = widen(to_bf(r1))
  r2 = z3.fpSub(RNE, r1, m)
  l = widen(to_bf(r2))
  check("B1a x - h is exact in f32", exact(z3.fpSub, x, h), in_range)
  check("B1b r1 - m is exact in f32", exact(z3.fpSub, r1, m), in_range)
  check("B1c l == r2: nothing is left after three terms", z3.fpEQ(l, r2), in_range)
  two8 = lambda v: z3.fpMul(RNE, z3.FPVal(2.0 ** -8, FP32), z3.fpAbs(v))      # exact: |h|, |m| >= 2^-118 here
  check("B3a |m| <= 2^-8 |h|", z3.fpLEQ(z3.fpAbs(m), two8(h)), in_range)
  check("B3b |l| <= 2^-8 |m|", z3.fpLEQ(z3.fpAbs(l), two8(m)), in_range)
  # the edges of the range are real: above bf16's largest value h is inf; near f32's smallest normal bits are lost
  big = [z3.fpIsFinite(x), z3.fpGEQ(ax, z3.FPVal(BF16_MAX_HALF_ULP, FP32))]
  satisfiable("B1e (finding) |x| >= 3.3961e38: h = inf, so the split is not x", big + [z3.fpIsInf(h)])
  tiny = [z3.fpIsFinite(x), z3.fpLT(ax, z3.FPVal(2.0 ** -110, FP32)), z3.Not(z3.fpEQ(l, r2))]
  satisfiable("B1f (finding) |x| < 2^-110 can leave a remainder after three terms", tiny)
  # products of two bf16 values are exact in f32 (8 + 8 significant bits <= 24), away from underflow and overflow
  a, b = z3.FP("a", BF16), z3.FP("b", BF16)
  A, B = widen(a), widen(b)
  p = z3.fpMul(RNE, A, B)
  normal = [z3.fpIsFinite(a), z3.fpIsFinite(b), z3.fpIsFinite(p),
            z3.Or(z3.fpIsZero(a), z3.fpIsZero(b), z3.fpGEQ(z3.fpAbs(p), z3.FPVal(2.0 ** -126, FP32)))]
  check("B2  bf16 x bf16 is exact in f32 (normal range)", exact(z3.fpMul, A, B), normal)
  # the three dropped products, from B3 over the reals: each at most 2^-24 |ah bh|
  ah, am, al, bh, bm, bl = z3.Reals("ah am al bh bm bl")
  bounds = [z3.Abs(am) <= z3.Abs(ah) / 256, z3.Abs(al) <= z3.Abs(am) / 256,
            z3.Abs(bm) <= z3.Abs(bh) / 256, z3.Abs(bl) <= z3.Abs(bm) / 256]
  dropped = z3.Abs(am * bl) + z3.Abs(al * bm) + z3.Abs(al * bl)
  check("B3  dropped terms am bl + al bm + al bl <= 3 * 2^-24 |ah bh|",
        dropped <= 3 * z3.Abs(ah * bh) / 2 ** 24, bounds)
  part_b4()


def part_b4() -> None:
  """opt_gpu._split_layout, the real code: for both layouts, the element the map stores for (b, x, k, t) is what the
  GEMM reads at position k' = (k/8 * 6 + t) * 8 + k%8 of row (b, x) -- one order for A' and B', so the GEMM pairs
  A's term t with B's term t at the same k.  And the store is injective (no two terms share a slot)."""
  from semantics import Sem
  from uc.opt_gpu import F32_TERMS as T, _split_layout, _range
  from uc.ir import ExecScope
  for (B, X, K) in [(1, 768, 2304), (1, 16384, 768), (4, 256, 384), (1, 96, 40)]:
    for kfast in (True, False):
      outs, rk, rt, idx, load = _split_layout(B, X, K, kfast)
      L = 8 if K % 8 == 0 else 1
      rb = outs[0]; rx = outs[1] if kfast else outs[-1]
      rkb, rkl = (outs[2], outs[4] if L > 1 else None) if kfast else (outs[1], outs[3] if L > 1 else None)
      canon_k = lambda: None
      from uc.opt_gpu import _add, _mul
      kprime = _add(_mul(_add(_mul(rkb, T), rt), L), rkl) if L > 1 else _add(_mul(rkb, T), rt)
      vb, vx, vk2 = (_range(n, ExecScope.SERIAL) for n in (B, X, K * T))
      sem = Sem()
      s_idx, _ = sem.term(idx)
      # the load at the canonical k' of this element: substitute vk2 := kprime, vb := rb, vx := rx
      from uc.opt_gpu import _subst
      l_idx, _ = sem.term(_subst(load(vb, vx, vk2), {vb: rb, vx: rx, vk2: kprime}))
      k_val, _ = sem.term(rk)
      kb_v, _ = sem.term(rkb)
      kl_v = sem.term(rkl)[0] if L > 1 else z3.BitVecVal(0, 32)
      tag = f"{'k' if kfast else 'x'}-fast B{B} X{X} K{K}"
      check(f"B4  split store == GEMM load at k' = (k/8*6+t)*8 + k%8  [{tag}]",
            z3.And(s_idx == l_idx, k_val == kb_v * L + kl_v), sem.assumptions)
      # injective: two different (outs) store to different slots
      sem2 = Sem()
      s2, _ = sem2.term(idx)
      v1 = [sem.term(o)[0] for o in outs]; v2 = [sem2.term(o)[0] for o in outs]
      check(f"B4i split store is injective  [{tag}]", z3.Implies(z3.Or([a != b for a, b in zip(v1, v2)]), s_idx != s2),
            sem.assumptions + sem2.assumptions)


# ---------------------------------------------------------------------------------------------------------------
# C. attention softmax (renderer_cuda: _attention_pipe, the backward's P recompute)
# ---------------------------------------------------------------------------------------------------------------
def part_c() -> None:
  print("C. attention softmax")
  # C1: the online-softmax update (over the reals, exp2 uninterpreted but multiplicative): from a prefix state
  # (m, l, O) = (max a, sum 2^(a-m), sum 2^(a-m) v), one tile of scores b gives the state of prefix + tile.
  E = z3.Function("exp2", z3.RealSort(), z3.RealSort())
  a1, a2, b1, b2, v1, v2, w1, w2 = z3.Reals("a1 a2 b1 b2 v1 v2 w1 w2")
  mx2 = lambda p, q: z3.If(p >= q, p, q)
  m = mx2(a1, a2)
  l, O = E(a1 - m) + E(a2 - m), E(a1 - m) * v1 + E(a2 - m) * v2
  mx = mx2(m, mx2(b1, b2))                              # mx = max(mm, tile max): the kernel's running max
  scale = z3.If(mx == m, z3.RealVal(1), E(m - mx))      # scale = mx == mm ? 1 : exp2(mm - mx)
  l2, O2 = l * scale + E(b1 - mx) + E(b2 - mx), O * scale + E(b1 - mx) * w1 + E(b2 - mx) * w2
  M = mx2(mx2(a1, a2), mx2(b1, b2))
  mult = [E(p) * E(q) == E(p + q) for p, q in [(a1 - m, m - mx), (a2 - m, m - mx)]] + [E(z3.RealVal(0)) == 1]
  check("C1  online softmax: (m, l, O) after a tile == (max, sum 2^(s-max), sum 2^(s-max) v) of prefix + tile",
        z3.And(mx == M, l2 == E(a1 - M) + E(a2 - M) + E(b1 - M) + E(b2 - M),
               O2 == E(a1 - M) * v1 + E(a2 - M) * v2 + E(b1 - M) * w1 + E(b2 - M) * w2), mult)
  # C2: the kernel takes the max of raw scores and scales it once (mx * c); the old code scaled every score first.
  # They agree because f32 multiplication by c > 0 is monotone, so it commutes with max.  Z3 cannot bit-blast two
  # 24-bit multipliers in reasonable time, so the proof goes through IEEE's definition (trusted): fl(c s) is the
  # exact product rounded.  The exact product of two f32 values fits in f64 (48 <= 53 significand bits, exponents
  # >= -298 > -1074), and it is monotone in s over the reals; what remains is that rounding f64 -> f32 is monotone:
  W = z3.FPSort(11, 53)
  w1, w2 = z3.FP("w1", W), z3.FP("w2", W)
  check("C2  rounding f64 -> f32 is monotone, so fl(c * max(s1, s2)) == max(fl(c s1), fl(c s2)) for c > 0",
        z3.fpGEQ(z3.fpFPToFP(RNE, w1, FP32), z3.fpFPToFP(RNE, w2, FP32)),
        [z3.Not(z3.fpIsNaN(w1)), z3.Not(z3.fpIsNaN(w2)), z3.fpGEQ(w1, w2)])
  c = z3.FP("c", FP32)
  ok = lambda v: z3.Or(z3.fpIsFinite(v), z3.And(z3.fpIsInf(v), z3.fpIsNegative(v)))
  check("C2b a masked score stays masked: fl(c * -inf) = -inf for finite c > 0",
        z3.fpEQ(z3.fpMul(RNE, c, z3.fpMinusInfinity(FP32)), z3.fpMinusInfinity(FP32)),
        [z3.fpIsFinite(c), z3.fpGT(c, z3.FPVal(0.0, FP32))])
  # C3: P = ex2(fma(s, c, -ms)), ms = (mx == -inf ? 0 : mx).  Trusted: ex2.approx(-inf) = +0, ex2 of a non-NaN is not
  # NaN (PTX ISA).  Proved: the fma's result is never NaN for finite-or-masked scores, so P is never NaN; a masked
  # score gives -inf, so P = 0.  Without the guard, a row with no key yet computes fma(-inf, c, +inf) = NaN.
  s, mxv = z3.FP("s", FP32), z3.FP("mx", FP32)
  ms = z3.If(z3.And(z3.fpIsInf(mxv), z3.fpIsNegative(mxv)), z3.FPVal(0.0, FP32), mxv)
  pre = [ok(s), ok(mxv), z3.fpIsFinite(c), z3.fpGT(c, z3.FPVal(0.0, FP32)),
         z3.Or(z3.Not(z3.fpIsFinite(s)), z3.Not(z3.fpIsFinite(mxv)), z3.fpLEQ(z3.fpMul(RNE, c, s), mxv))]
  arg = z3.fpFMA(RNE, s, c, z3.fpNeg(ms))
  check("C3a ex2 argument fma(s, c, -ms) is never NaN", z3.Not(z3.fpIsNaN(arg)), pre)
  check("C3b a masked score (-inf) gives -inf, so P = ex2(-inf) = 0",
        z3.Implies(z3.fpIsInf(s), z3.And(z3.fpIsInf(arg), z3.fpIsNegative(arg))), pre)
  satisfiable("C3c the guard is needed: without it fma(-inf, c, -mx) is NaN when mx = -inf",
              [z3.fpIsInf(s), z3.fpIsNegative(s), z3.fpIsInf(mxv), z3.fpIsNegative(mxv), z3.fpGT(c, z3.FPVal(0.0, FP32)),
               z3.fpIsFinite(c), z3.fpIsNaN(z3.fpFMA(RNE, s, c, z3.fpNeg(mxv)))])
  mm = z3.FP("mm", FP32)
  sc_arg = z3.fpSub(RNE, mm, mxv)                       # scale = (mx == mm) ? 1 : ex2(mm - mx), mx = max(mm, ...)
  check("C3d the rescale factor's ex2 argument is never NaN",
        z3.Implies(z3.Not(z3.fpEQ(mxv, mm)), z3.Not(z3.fpIsNaN(sc_arg))),
        [ok(mm), ok(mxv), z3.fpGEQ(mxv, mm)])
  part_c4()


C4_SOURCE = [     # the rendered conditions C4 is stated for; part_c4 fails if renderer_cuda.py no longer has them
  'const bool diag = {f"s0 + {KT - 1} > t0 + warp * {WM} + 16 * mt" if p.causal else "false"};',
  'const int row0w = t0 + warp * {WM} + g;',
  'const int r = (i >> 1) & 1, key = s0 + (i >> 2) * 8 + 2 * t + (i & 1);',
  'below = f"s0 + {KT - 1} <= {row_own} + warp * 16" if dq else f"{row_own} + warp * 16 + 15 <= s0"',
  'const int row0 = {row_own} + warp * 16 + g;',
  'col = "const int key = s0 + (i >> 2) * 8 + 2 * t + (i & 1);"',
  'col = "const int ql = (i >> 2) * 8 + 2 * t + (i & 1), qq = s0 + ql;"',
  'keep = f"key <= row0 + 8 * r" if p.causal else "true"',
  'keep = f"row0 + 8 * r <= qq" if p.causal else "true"',
]


def part_c4() -> None:
  """Which tiles skip the causal mask.  A thread holds scores (row0 + 8 r, key) with row0 = first row of its warp's
  16-row tile + g, g < 8, and key = s0 + (i >> 2) * 8 + 2 t + (i & 1), t < 4, i < KT / 2.  Proved, for symbolic
  tile origins: whenever the kernel takes its unmasked branch, every score of the thread satisfies the causal rule
  (key <= query), so skipping the compare changes nothing.  The conditions are the rendered source's (the formal
  test asserts these strings are what renderer_cuda emits)."""
  src = (ROOT / "compiler/uc/renderer_cuda.py").read_text()
  missing = [x for x in C4_SOURCE if x not in src]
  RESULTS.append(("C4s the renderer still emits the conditions C4 is stated for", "FAILED" if missing else "PROVED", str(missing)[:300]))
  print(f"  {'FAILED' if missing else 'PROVED':8s} C4s the renderer still emits the conditions C4 is stated for {missing if missing else ''}")
  from uc.opt_gpu import ATTN_PIPE_KT
  KT, WM = ATTN_PIPE_KT, 16
  s0, t0, k0, warp, g, t, i, mt = z3.Ints("s0 t0 k0 warp g t i mt")
  lane = [0 <= g, g < 8, 0 <= t, t < 4, 0 <= i, i < KT // 2, 0 <= warp, warp < 4, s0 >= 0, t0 >= 0, k0 >= 0]
  ip = lambda e: e                                       # (i >> 2) and (i & 1), (i >> 1) & 1 as integer arithmetic
  i2, i1, r = z3.Ints("i2 i1 r")
  bits = [i == 4 * i2 + 2 * r + i1, 0 <= i1, i1 < 2, 0 <= r, r < 2, 0 <= i2, i2 < KT // 8]
  key = s0 + i2 * 8 + 2 * t + i1
  # forward: a warp owns WM = 16 R rows; row0 = t0 + warp * WM + g + 16 mt; diag = s0 + KT - 1 > t0 + warp * WM + 16 mt
  for R in (1, 2, 4):
    WMr = 16 * R
    row0 = t0 + warp * WMr + 16 * mt + g
    check(f"C4a fwd (R={R}): !diag (s0 + 63 <= t0 + {WMr} warp + 16 mt) => every key <= its row",
          z3.Implies(s0 + KT - 1 <= t0 + warp * WMr + 16 * mt, key <= row0 + 8 * r), lane + bits + [0 <= mt, mt < R])
  # dq: rows are queries row0 = t0 + warp * 16 + g; unmasked when s0 + KT - 1 <= t0 + warp * 16
  row0 = t0 + warp * 16 + g
  check("C4b dq: s0 + 63 <= t0 + 16 warp => every key <= its row",
        z3.Implies(s0 + KT - 1 <= t0 + warp * 16, key <= row0 + 8 * r), lane + bits)
  # dkv: rows are keys row0 = k0 + warp * 16 + g; columns queries qq = s0 + ...; keep when row0 + 8 r <= qq
  row0 = k0 + warp * 16 + g
  qq = s0 + i2 * 8 + 2 * t + i1
  check("C4c dkv: k0 + 16 warp + 15 <= s0 => every key row <= its query",
        z3.Implies(k0 + warp * 16 + 15 <= s0, row0 + 8 * r <= qq), lane + bits)


# ---------------------------------------------------------------------------------------------------------------
# D. vectorized GPU mappings (opt_gpu._map_vec, _row, _split; renderer_cuda._Emitter.simd / _simd_reduce)
# ---------------------------------------------------------------------------------------------------------------
def _walk(body, scopes=()):
  from uc.linearize import IfStmt, LoopStmt, ReduceStmt
  for st in body:
    yield st, scopes
    if isinstance(st, LoopStmt):
      yield from _walk(st.body, scopes + (st,))
    elif isinstance(st, ReduceStmt):
      yield from _walk(st.body, scopes)
    elif isinstance(st, IfStmt):
      yield from _walk(st.body, scopes)


def check_launch(l, name: str) -> tuple[int, int]:
  """For one launch: (a) every load/store the renderer turns into vector chunks (inside a SIMD lane loop, vec_rest
  finds rest) has index == rest + lane with rest % V == 0 -- so the chunk [rest, rest + V) is exactly the lanes'
  elements, and aligned; (b) the launch's output store, over all its block/thread/unroll/lane ranges and its guard,
  is injective and lands in [0, size)."""
  from semantics import Sem
  from uc.ir import ExecScope
  from uc.linearize import LoadStmt, LoopStmt, StoreStmt
  from uc.opt_gpu import vec_rest
  from uc.uop import Ops
  proved = failed = 0
  body = l.kernel.body
  for st, scopes in _walk(body):
    simd = [s for s in scopes if isinstance(s, LoopStmt) and s.scope is ExecScope.SIMD]
    if not simd or not isinstance(st, (LoadStmt, StoreStmt)):
      continue
    lane = simd[-1]
    rest = vec_rest(st.idx, lane.range_uop, lane.bound)
    if rest is None:
      continue
    sem = Sem()
    iv, idef = sem.term(st.idx); rv, rdef = sem.term(rest); lv, _ = sem.term(lane.range_uop)
    V = lane.bound
    ok = check(f"D   {name}: {'load' if isinstance(st, LoadStmt) else 'store'} b{st.alloc.id} = rest + lane, rest % {V} == 0",
               z3.And(iv == rv + lv, z3.SRem(rv, V) == 0), sem.assumptions + [idef, rdef], timeout_ms=60000)
    proved += ok; failed += not ok
  # (b) the output store: injective over every enclosing range, inside the buffer
  stores = [(st, scopes) for st, scopes in _walk(body) if isinstance(st, StoreStmt)]
  for st, scopes in stores[:1]:
    sem1, sem2 = Sem(), Sem()
    i1, d1 = sem1.term(st.idx); i2, d2 = sem2.term(st.idx)
    # every loop around the store (grid, block, warp, lanes, serial), not only those the index uses: a thread that
    # does not move the index is a second writer of the same element
    rs = list(dict.fromkeys([sc.range_uop for sc in scopes if isinstance(sc, LoopStmt)] +
                            [u for u in st.idx.toposort() if u.op is Ops.RANGE]))
    for u in rs:
      sem1.term(u); sem2.term(u)
    r1 = [sem1.term(u)[0] for u in rs]; r2 = [sem2.term(u)[0] for u in rs]
    guard = []
    from uc.linearize import IfStmt
    for s_, sc in _walk(body):
      if isinstance(s_, IfStmt) and any(st is x for x, _ in _walk(s_.body)):
        g1, _ = sem1.term(s_.cond); g2, _ = sem2.term(s_.cond); guard += [g1, g2]
    size = st.alloc.size
    ok = check(f"D   {name}: output store is injective and inside [0, {size})",
               z3.And(z3.Implies(z3.Or([a != b for a, b in zip(r1, r2)]), i1 != i2), i1 >= 0, i1 < size),
               sem1.assumptions + sem2.assumptions + [d1, d2] + guard, timeout_ms=60000)
    proved += ok; failed += not ok
  return proved, failed


def part_d() -> None:
  print("D. vectorized GPU mappings")
  import numpy as np
  import pytest
  from uc import Tensor, dtypes
  from helpers import gpu_launches
  rng = np.random.default_rng(0)
  f32 = lambda *s: rng.standard_normal(s).astype(np.float32)
  mp = pytest.MonkeyPatch()
  corpus = {
    "bias add bf16 (map, 8 lanes)": lambda: (Tensor(f32(1024, 3072)).cast(dtypes.bf16) + Tensor(f32(3072)).cast(dtypes.bf16)),
    "f32 scale (map, 4 lanes)": lambda: Tensor(f32(2048, 768)) * 2.0 + 1.0,
    "transpose read (map, scalar read)": lambda: Tensor(f32(768, 1024)).transpose(0, 1) * 2.0,
    "layernorm rows (row, 4 lanes)": lambda: (lambda x: (x - x.mean(-1, keepdim=True)) / ((x * x).mean(-1, keepdim=True) + 1e-5).sqrt())(Tensor(f32(512, 768))),
    "column sum (split slices, lanes around a serial loop)": lambda: Tensor(f32(8, 1024, 768)).sum(axis=(0, 1)),
  }
  for name, make in corpus.items():
    for j, l in enumerate(gpu_launches(mp, make, 90)):
      check_launch(l, f"{name} #{j}")


# ---------------------------------------------------------------------------------------------------------------
# E. GEMM tiling (renderer_cuda._gemm_tma: persistent units, uc_tile raster, split-K k-ranges)
# ---------------------------------------------------------------------------------------------------------------
def uc_tile(t, gm, gn, mt, nt):                        # renderer_cuda.py's uc_tile, transcribed
  per, first = 8 * gn, t // (8 * gn) * 8
  size, r = min(gm - first, 8), t % per
  return (first + r % size) * mt, r // size * nt


def part_e() -> None:
  """For every GEMM shape of GPT-2 124M training (bf16, and the f32 splits) and the (MT, NT, splits) _tma_shape picks:
  the persistent blocks' units u = blockIdx.x, + gridDim.x, ... visit every (tile, split) once; uc_tile maps tiles
  onto every (m0, n0) once; split s covers k-steps [s nk / S, (s + 1) nk / S), which partition [0, nk).  Finite, so
  checked exhaustively (a proof for these shapes, not for all shapes)."""
  print("E. GEMM tiling")
  src = (ROOT / "compiler/uc/renderer_cuda.py").read_text()
  pin = ("const int per = 8 * gn, first = t / per * 8, size = min(gm - first, 8), r = t % per;\n"
         "  m0 = (first + r % size) * mt; n0 = r / size * nt;")
  RESULTS.append(("E0  renderer_cuda's uc_tile is the function checked here", "PROVED" if pin in src else "FAILED", ""))
  print(f"  {'PROVED' if pin in src else 'FAILED':8s} E0  renderer_cuda's uc_tile is the function checked here")
  from types import SimpleNamespace as NS
  from uc.opt_gpu import _tma_shape
  T, C, V = 16384, 768, 50304
  shapes = [(T, 3 * C, C), (T, C, C), (T, 4 * C, C), (T, C, 4 * C), (T, C, 3 * C), (T, 4 * C, C), (C, 3 * C, T),
            (C, C, T), (C, 4 * C, T), (4 * C, C, T), (T, V, C), (T, C, V), (V, C, T)]
  for promote in (False, True):
    for M, N, K in shapes:
      Kp = K * (6 if promote else 1)
      MT, NT, S = _tma_shape(NS(B=1, M=M, N=N, K=Kp, promote=promote), 132)
      gm, gn, nk, units = M // MT, N // NT, Kp // 64, (M // MT) * (N // NT) * S
      grid = min(units, 132)
      seen_units = sorted(u for b in range(grid) for u in range(b, units, grid))
      tiles = {uc_tile(t, gm, gn, MT, NT) for t in range(gm * gn)}
      ks = [k for s in range(S) for k in range(s * nk // S, (s + 1) * nk // S)]
      ok = (seen_units == list(range(units)) and len(tiles) == gm * gn
            and tiles == {(i * MT, j * NT) for i in range(gm) for j in range(gn)} and ks == list(range(nk)))
      name = f"E   {'f32x6 ' if promote else 'bf16  '}M{M} N{N} K{Kp}: MT{MT} NT{NT} S{S} covers every (tile, k) once"
      RESULTS.append((name, "PROVED" if ok else "FAILED", ""))
      print(f"  {'PROVED' if ok else 'FAILED':8s} {name}", flush=True)


def run(parts: str = "ABCDE") -> list[tuple[str, str, str]]:
  RESULTS.clear()
  for p in parts:
    {"A": part_a, "B": part_b, "C": part_c, "D": part_d, "E": part_e}[p]()
  return RESULTS


if __name__ == "__main__":
  t0 = time.time()
  res = run(sys.argv[1] if len(sys.argv) > 1 else "ABCDE")
  bad = [r for r in res if r[1] != "PROVED"]
  print(f"\n{len(res) - len(bad)}/{len(res)} proved in {time.time() - t0:.0f}s" + ("" if not bad else f"; NOT proved: {[b[0] for b in bad]}"))
  sys.exit(1 if bad else 0)
