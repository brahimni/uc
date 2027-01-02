"""4. The GPU backend: proofs about the CUDA code paths added for GPT-2 training speed (formal/README.md, level 4).

    python formal/gpu.py          # every check below (~1-2 min)

  A  bf16 rounding         the emulator's integer rounding == IEEE round-to-nearest-even to bf16, for every f32
  B  f32 GEMM as bf16x6    x = h + m + l exactly; products of bf16 values are exact in f32; the sum of dropped product magnitudes
                           is <= 3 * 2^-24 of the leading one; both split layouts order K' alike (from opt_gpu's code)
  C  attention softmax     the online-softmax update keeps its invariant; scaling raw maxima == maxima of scaled
                           scores in f32; no NaN for rows with no key yet (and the guard is needed); masking only
                           the tiles that straddle the diagonal skips no score that needed it
  D  GPU mappings          vectorized maps / rows / column-sum slices: every lane's access is the 16-byte chunk
                           the renderer reads or writes (vec_rest), and the store covers each output exactly once
  E  GEMM tiling           persistent tile walks and split-K ranges cover every (tile, k-step) exactly once, for
                           the tile shapes _tma_shape picks at GPT-2's shapes (finite: checked exhaustively)
  F  row stats, f32 attn   merging online row statistics (cross-entropy's RowStatsPlan) == the statistics of the
                           union, never NaN (and the guard is needed); the f32 attention kernels' thread layout is a
                           bijection onto the tile (one owner per score, output and dq atomic), their shuffles stay
                           in a row group and reduce it, every shared-memory access is in bounds and aligned for all
                           head widths, and the causal loop bounds skip only masked pairs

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


def check(name: str, claim: z3.BoolRef, assume: list | tuple = (), timeout_ms: int = 300000) -> bool:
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
  ok = s.check() == (z3.sat if expect else z3.unsat)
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
  bounded by 3 * 2^-24 of |ah bh| (B3). This is not a correct-rounding guarantee."""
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
# F. online row statistics (RowStatsPlan) and the f32 attention kernels (renderer_cuda._softmax_stats, _attention_f32)
# ---------------------------------------------------------------------------------------------------------------
F_SOURCE = [     # the rendered code F is stated for; part_f fails if renderer_cuda.py no longer has it
  # _softmax_stats: the pair merge and the 8-element fold
  '{s} = ({m} == -INFINITY ? 0.0f : {s} * exp2f(({m} - M_) * {c})) + ({mo} == -INFINITY ? 0.0f : {so} * exp2f(({mo} - M_) * {c}));',
  's = (m == -INFINITY ? 0.0f : s * exp2f((m - M) * {c})) + t;',
  # _attention_f32: thread layout, the row reductions, the forward's guard, shared-memory layouts, the fused dq
  'const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;',
  'for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));',
  'const float mn = fmaxf(m[r], mx), ms = mn == -INFINITY ? 0.0f : mn, sc = exp2f(m[r] - ms);',
  'float *SQt = (float *)uc_smem_raw, *SKt = SQt + {D * 68}{"" if lse else f", *SV = SKt + {D * 65}, *SPt = SV + {64 * E}"};',
  'float *SQt = (float *)uc_smem_raw, *SdOt = SQt + {D * 68}, *SKt = SdOt + {E * 68}, *SVt = SKt + {D * 65}, *SdS = SVt + {E * 65};',
  'float *SKt = (float *)uc_smem_raw, *SVt = SKt + {D * 68}, *SQt = SVt + {E * 68}, *SdOt = SQt + {D * 65};',
  'float *SP = SdOt + {E * 65}, *SL = SP + {64 * 68}, *SD = SL + 64;',
  'put4 = lambda dst, src: f"*(float4 *)&{dst}[(tx + 16 * c) * 68 + ty * 4] = float4{{{src}[0][c], {src}[1][c], {src}[2][c], {src}[3][c]}};"',
  'for (int c = 0; c < 4; c++) SP[(ty * 4 + r) * 68 + tx + 16 * c] = dp[r][c];',
  'qstart = "s0 / 64 * 64" if p.causal else "0"',
]


def part_f() -> None:
  print("F. online row statistics and f32 attention")
  src = (ROOT / "compiler/uc/renderer_cuda.py").read_text()
  missing = [x for x in F_SOURCE if x not in src]
  RESULTS.append(("F0  the renderer still emits the code F is stated for", "FAILED" if missing else "PROVED", str(missing)[:300]))
  print(f"  {'FAILED' if missing else 'PROVED':8s} F0  the renderer still emits the code F is stated for {missing if missing else ''}")

  # F1: merging two partial row statistics (reals, exp2 uninterpreted but multiplicative, as C1).  Side A holds
  # elements a1, a2 (or none: the flag ea), side B b1, b2 (or none).  (m, s) = (max, sum 2^((x - m) c)); an empty side
  # is (-inf, 0) and the merge skips it (the rendered guard).  Claim: the merge is the statistics of A u B.
  E = z3.Function("exp2", z3.RealSort(), z3.RealSort())
  a1, a2, b1, b2, c = z3.Reals("a1 a2 b1 b2 c")
  ea, eb = z3.Bools("ea eb")                             # side is empty
  mx2 = lambda p, q: z3.If(p >= q, p, q)
  ma, mb = mx2(a1, a2), mx2(b1, b2)
  sa, sb = E((a1 - ma) * c) + E((a2 - ma) * c), E((b1 - mb) * c) + E((b2 - mb) * c)
  M = z3.If(ea, mb, z3.If(eb, ma, mx2(ma, mb)))          # fmaxf(m, mo) with -inf for an empty side
  merged = z3.If(ea, 0, sa * E((ma - M) * c)) + z3.If(eb, 0, sb * E((mb - M) * c))
  want = z3.If(ea, 0, E((a1 - M) * c) + E((a2 - M) * c)) + z3.If(eb, 0, E((b1 - M) * c) + E((b2 - M) * c))
  mult = [E(p) * E(q) == E(p + q) for p, q in [((a1 - ma) * c, (ma - M) * c), ((a2 - ma) * c, (ma - M) * c),
                                              ((b1 - mb) * c, (mb - M) * c), ((b2 - mb) * c, (mb - M) * c)]]
  check("F1  row statistics: merge((m, s) of A, (m, s) of B) == (m, s) of A u B, empty sides included",
        merged == want, mult + [z3.Not(z3.And(ea, eb))])
  # F1b: in f32 the merge and the fold never make a NaN: m, mo finite or -inf (inputs finite or masked), M = fmaxf(m,
  # mo); each exp2 argument (m - M) c is evaluated only when m != -inf, and is then finite - finite.  Without the
  # guard, two empty sides give (-inf - -inf) = NaN.
  m1, m2, cf = z3.FP("m1", FP32), z3.FP("m2", FP32), z3.FP("cf", FP32)
  ok = lambda v: z3.Or(z3.fpIsFinite(v), z3.And(z3.fpIsInf(v), z3.fpIsNegative(v)))
  Mf = z3.fpMax(m1, m2)
  arg = z3.fpMul(RNE, z3.fpSub(RNE, m1, Mf), cf)
  pre = [ok(m1), ok(m2), z3.fpIsFinite(cf), z3.fpGT(cf, z3.FPVal(0.0, FP32)),
         z3.fpLT(z3.fpAbs(m1), z3.FPVal(2.0 ** 100, FP32)), z3.fpLT(z3.fpAbs(m2), z3.FPVal(2.0 ** 100, FP32)),
         z3.fpLT(cf, z3.FPVal(2.0 ** 20, FP32))]
  check("F1b merge: the exp2 argument (m - M) c is never NaN when m != -inf (and <= 0)",
        z3.Implies(z3.Not(z3.fpIsInf(m1)), z3.And(z3.Not(z3.fpIsNaN(arg)), z3.fpLEQ(arg, z3.FPVal(0.0, FP32)))), pre)
  satisfiable("F1c the guard is needed: two empty sides give (-inf - -inf) c = NaN",
              [z3.fpIsInf(m1), z3.fpIsNegative(m1), z3.fpIsInf(m2), z3.fpIsNegative(m2), z3.fpIsNaN(arg)])
  # F1d: the f32 forward's rescale: sc = exp2(m[r] - ms), ms = (mn == -inf ? 0 : mn), mn = fmaxf(m[r], mx)
  mr, mxx = z3.FP("mr", FP32), z3.FP("mxx", FP32)
  mn = z3.fpMax(mr, mxx)
  msf = z3.If(z3.And(z3.fpIsInf(mn), z3.fpIsNegative(mn)), z3.FPVal(0.0, FP32), mn)
  check("F1d f32 attention forward: the rescale's exp2 argument m - ms is never NaN (a row with no key yet: -inf - 0)",
        z3.Not(z3.fpIsNaN(z3.fpSub(RNE, mr, msf))), [ok(mr), ok(mxx)])

  # F2: thread (ty, tx) = (tid >> 4, tid & 15) owns rows 4 ty + r and columns tx + 16 c (r, c < 4): a bijection from
  # 256 threads x 16 registers onto the 64 x 64 tile -- so each score, each output, and each dq atomic of a block
  # has exactly one owner.  Injective (proved below) + 256 * 16 == 64 * 64.
  BV = lambda n: z3.BitVec(n, 16)
  t1, t2, r1, r2, c1, c2 = (BV(n) for n in ("t1 t2 r1 r2 c1 c2".split()))
  row = lambda t, r: (t >> 4) * 4 + r
  col = lambda t, c: (t & 15) + 16 * c
  rng = lambda t, r, c: [z3.ULT(t, 256), z3.ULT(r, 4), z3.ULT(c, 4)]
  check("F2a f32 attention: (tid, r, c) -> (4 (tid >> 4) + r, (tid & 15) + 16 c) is injective on 256 x 4 x 4",
        z3.Implies(z3.And(row(t1, r1) == row(t2, r2), col(t1, c1) == col(t2, c2)), z3.And(t1 == t2, r1 == r2, c1 == c2)),
        rng(t1, r1, c1) + rng(t2, r2, c2))
  check("F2b ... and lands in the 64 x 64 tile (with 256 x 16 == 64 x 64: a bijection)",
        z3.And(z3.ULT(row(t1, r1), 64), z3.ULT(col(t1, c1), 64)), rng(t1, r1, c1))
  # F3: the row reductions shuffle over xor 1, 2, 4, 8: partners share ty (the same 4 rows), and the butterfly
  # leaves every lane of the 16-lane group with the group's sum (and max).
  o = BV("o")
  check("F3a shuffle partners (tid ^ o, o in {1, 2, 4, 8}) own the same rows: (tid ^ o) >> 4 == tid >> 4",
        ((t1 ^ o) >> 4) == (t1 >> 4), [z3.ULT(t1, 256), z3.Or(o == 1, o == 2, o == 4, o == 8)])
  xs = z3.Reals(" ".join(f"x{i}" for i in range(16)))
  vals_s, vals_m = list(xs), list(xs)
  for sh in (1, 2, 4, 8):
    vals_s = [vals_s[i] + vals_s[i ^ sh] for i in range(16)]
    vals_m = [mx2(vals_m[i], vals_m[i ^ sh]) for i in range(16)]
  total, top = sum(xs), xs[0]
  for x in xs[1:]:
    top = mx2(top, x)
  check("F3b the xor-1..8 butterfly gives every lane of a 16-lane group the group's sum and max",
        z3.And(*[v == total for v in vals_s], *[v == top for v in vals_m]))

  # F4: shared-memory layouts, for every pair of head widths D, E that attention_f32_ok accepts (multiples of 16 up to
  # 64): every access stays inside its own region, regions do not overlap and end within attention_f32_smem(p), and
  # every float4 access is 16-byte aligned (the dynamic buffer is declared __align__(16)).
  from types import SimpleNamespace
  from uc.opt_gpu import attention_f32_smem, attention_f32_ok
  ty_, tx_, r_, c_, k_, i_, j_ = z3.Ints("ty tx r c k i j")
  dm, em_ = z3.Ints("dm em")
  D, E_ = 16 * dm, 16 * em_
  thr = [0 <= ty_, ty_ < 16, 0 <= tx_, tx_ < 16, 0 <= r_, r_ < 4, 0 <= c_, c_ < 4, 1 <= dm, dm <= 4, 1 <= em_, em_ <= 4]
  # (region, size in floats) in order from the base, per mode -- the F_SOURCE declarations
  layouts = {
    "fwd": [("SQt", D * 68), ("SKt", D * 65), ("SV", 64 * E_), ("SPt", 64 * 68)],
    "dq": [("SQt", D * 68), ("SdOt", E_ * 68), ("SKt", D * 65), ("SVt", E_ * 65), ("SdS", 64 * 68)],
    "dkv": [("SKt", D * 68), ("SVt", E_ * 68), ("SQt", D * 65), ("SdOt", E_ * 65), ("SP", 64 * 68), ("SL", 64), ("SD", 64)],
  }
  # every access pattern of the kernels: (region, index expression, constraints on its variables, float4?)
  below = lambda v, n: [0 <= v, v < n]
  acc = {
    "fwd": [("SQt", j_ * 68 + i_, below(i_, 64) + below(j_, D), False),          # staging, [d][row]
            ("SQt", k_ * 68 + ty_ * 4, below(k_, D), True),                      # float4 rows
            ("SKt", j_ * 65 + i_, below(i_, 64) + below(j_, D), False),
            ("SKt", k_ * 65 + tx_ + 16 * c_, below(k_, D), False),
            ("SV", i_ * E_ + j_, below(i_, 64) + below(j_, E_), False),
            ("SV", k_ * E_ + tx_ + 16 * c_, below(k_, 64) + [16 * c_ < E_], False),
            ("SPt", (tx_ + 16 * c_) * 68 + ty_ * 4, [], True),                   # put4
            ("SPt", k_ * 68 + ty_ * 4, below(k_, 64), True)],
    "dq": [("SQt", j_ * 68 + i_, below(i_, 64) + below(j_, D), False), ("SQt", k_ * 68 + ty_ * 4, below(k_, D), True),
           ("SdOt", j_ * 68 + i_, below(i_, 64) + below(j_, E_), False), ("SdOt", k_ * 68 + ty_ * 4, below(k_, E_), True),
           ("SKt", j_ * 65 + i_, below(i_, 64) + below(j_, D), False), ("SKt", k_ * 65 + tx_ + 16 * c_, below(k_, D), False),
           ("SKt", (tx_ + 16 * c_) * 65 + k_, below(k_, 64) + [16 * c_ < D], False),
           ("SVt", j_ * 65 + i_, below(i_, 64) + below(j_, E_), False), ("SVt", k_ * 65 + tx_ + 16 * c_, below(k_, E_), False),
           ("SdS", (tx_ + 16 * c_) * 68 + ty_ * 4, [], True), ("SdS", k_ * 68 + ty_ * 4, below(k_, 64), True)],
    "dkv": [("SKt", j_ * 68 + i_, below(i_, 64) + below(j_, D), False), ("SKt", k_ * 68 + ty_ * 4, below(k_, D), True),
            ("SKt", (tx_ + 16 * c_) * 68 + k_, below(k_, 64) + [16 * c_ < D], False),   # fused dq's K
            ("SVt", j_ * 68 + i_, below(i_, 64) + below(j_, E_), False), ("SVt", k_ * 68 + ty_ * 4, below(k_, E_), True),
            ("SQt", j_ * 65 + i_, below(i_, 64) + below(j_, D), False), ("SQt", k_ * 65 + tx_ + 16 * c_, below(k_, D), False),
            ("SQt", (tx_ + 16 * c_) * 65 + k_, below(k_, 64) + [16 * c_ < D], False),
            ("SdOt", j_ * 65 + i_, below(i_, 64) + below(j_, E_), False), ("SdOt", k_ * 65 + tx_ + 16 * c_, below(k_, E_), False),
            ("SdOt", (tx_ + 16 * c_) * 65 + k_, below(k_, 64) + [16 * c_ < E_], False),
            ("SP", (tx_ + 16 * c_) * 68 + ty_ * 4, [], True), ("SP", k_ * 68 + ty_ * 4, below(k_, 64), True),
            ("SP", (ty_ * 4 + r_) * 68 + tx_ + 16 * c_, [], False),              # fused dq: dS as [key][query]
            ("SL", i_, below(i_, 64), False), ("SD", i_, below(i_, 64), False)],
  }
  for mode, regions in layouts.items():
    start, offs = 0, {}
    for name, size in regions:
      offs[name] = (start, size)
      start = start + size
    claims = []
    for name, ix, cons, vec in acc[mode]:
      base, size = offs[name]
      w = 4 if vec else 1
      cl = z3.And(0 <= ix, ix + w <= size)
      if vec:
        cl = z3.And(cl, (base + ix) % 4 == 0)                      # 16-byte aligned float4
      claims.append(z3.Implies(z3.And(*cons), cl))
    check(f"F4a f32 attention {mode}: every shared access in bounds of its region, float4s 16-byte aligned (all D, E)",
          z3.And(*claims), thr)
    ends = []
    for dd, ee in itertools.product((16, 32, 48, 64), repeat=2):
      assert attention_f32_ok(dd, ee)
      used = z3.simplify(z3.substitute(start, (dm, z3.IntVal(dd // 16)), (em_, z3.IntVal(ee // 16)))).as_long()
      p = SimpleNamespace(D=dd, E=ee, mode={"fwd": "fwdlse", "dq": "dq", "dkv": "dkv"}[mode])
      ends.append(4 * used <= attention_f32_smem(p))
    RESULTS.append((f"F4b f32 attention {mode}: the regions end within attention_f32_smem (16 D, E pairs)",
                    "PROVED" if all(ends) else "FAILED", ""))
    print(f"  {'PROVED' if all(ends) else 'FAILED':8s} F4b f32 attention {mode}: the regions end within attention_f32_smem (16 D, E pairs)")

  # F5: causal skips.  Forward: keys s0 < min(S, t0 + 64) -- every key <= a row of the tile [t0, t0 + 64) is visited.
  # dkv: query tiles start at the key block's own tile (s0 / 64 * 64): every skipped query precedes every key.
  t0, s0, rw, ky, q = z3.Ints("t0 s0 rw ky q")
  check("F5a fwd: a key <= a row of the tile [t0, t0 + 64) is < t0 + 64 (inside the loop bound min(S, t0 + 64))",
        ky < t0 + 64, [t0 >= 0, t0 <= rw, rw < t0 + 64, 0 <= ky, ky <= rw])
  check("F5b dkv: a query of a skipped tile (q < s0 / 64 * 64) precedes every key of the block [s0, s0 + 64)",
        q < ky, [s0 >= 0, s0 % 64 == 0, 0 <= q, q < (s0 / 64) * 64, s0 <= ky, ky < s0 + 64])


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


# ---------------------------------------------------------------------------------------------------------------
# G. staged output rows (AttentionPlan.rows_out: the ws forward's [O | L], the mma backward's [dK | dV])
# ---------------------------------------------------------------------------------------------------------------
G_SOURCE = [
  # opt_gpu.build_attention_kernel: the output layouts the stores would use
  "idx = _flat_index((vg, vt, ve), (B * H, T, E + 1))\n    idx2 = simplify(_add(_mul(_add(_mul(vg, T), vt), E + 1), _c(E)))",
  "row = _add(_mul(_add(_mul(vg, S), vs), D + E), _c(D))\n    idx, idx2 = simplify(_add(_mul(_add(_mul(vg, S), vs), D + E), vd)), simplify(_add(row, ve))",
  # renderer_cuda._attention_ws_rows: a warpgroup's 64 rows, then one bulk copy to row t0 + 64 (wg - 1)
  "const int lr = (warp & 3) * 16 + g;",
  "stg[(lr + 8 * r) * {W} + c] = O[i >> 2][i & 3] / l[r];",
  "stg[lr * {W} + {E}] = (m[0] + log2f(l[0])) * {ln2};",
  "stg[(lr + 8) * {W} + {E}] = (m[1] + log2f(l[1])) * {ln2};",
  "({c0}ll + {cg}ll * vg + (long long)(t0 + 64 * (wg - 1)) * {W})",
  # renderer_cuda._dkv_rows_epilogue: the block's TQ rows, then one bulk copy to row k0
  "const int lr = warp * 16 + g;                // the thread's first row in the block",
  "stg[(lr + 8 * r) * {W} + c] = {cv(f\"acc1[i >> 2][i & 3] * {_const(dtypes.f32, p.D ** -0.5)}\")};",
  "stg[(lr + 8 * r) * {W} + {D} + c] = {cv(\"acc2[i >> 2][i & 3]\")};",
  "({c0}ll + {cg}ll * vg + (long long)k0 * {W})",
  "const int r = (i >> 1) & 1, c = (i >> 2) * 8 + 2 * t + (i & 1);",
]


def part_g() -> None:
  """When _attention_rows_out accepts a plan, its staged epilogue writes every element the per-element stores
  would, to the same address, exactly once.  G1 (Z3, every index): the store index is the affine c0 + cg vg +
  W row + col it returns, for the layouts build_attention_kernel makes.  G2 (exhaustive): the threads' staging
  writes cover the block's TQ x W cells once each, so the one bulk copy of the staging puts cell (row, col) at
  dst + row W + col = the store index of (vg, block row0 + row, col).  G3: 16-byte alignment of the copies."""
  print("G. staged output rows")
  src = (ROOT / "compiler/uc/renderer_cuda.py").read_text() + (ROOT / "compiler/uc/opt_gpu.py").read_text()
  missing = [x for x in G_SOURCE if x not in src]
  RESULTS.append(("G0  the planner and renderer still use the layouts and writes G is stated for",
                  "FAILED" if missing else "PROVED", str(missing)[:300]))
  print(f"  {'FAILED' if missing else 'PROVED':8s} G0  the planner and renderer still use the layouts and writes G is stated for {missing if missing else ''}")
  from types import SimpleNamespace as NS
  from uc import dtypes
  from uc.uop import UOp, Ops
  from uc.ir import BufferAlloc, ExecScope
  from uc.symbolic import simplify
  from uc.rangeify import _flat_index
  from uc.opt_gpu import _attention_rows_out, _add, _mul, _c
  from semantics import Sem, bv
  rng = lambda n, i: UOp(Ops.RANGE, dtypes.i32, (), (n, 7000 + i, ExecScope.SERIAL))
  for mode, G_, T, out_dt in [("fwdlse", 192, 1024, dtypes.f32), ("fwdlse", 6, 256, dtypes.f32), ("fwdlse", 1, 128, dtypes.f32),
                              ("dkv", 192, 1024, dtypes.bf16), ("dkv", 8, 256, dtypes.bf16), ("dkv", 6, 128, dtypes.f32)]:
    D = E = 64
    S = T
    vg, vt, vs, vd, ve = rng(G_, 0), rng(T, 1), rng(S, 2), rng(D, 3), rng(E, 4)
    B, H = 1, G_
    if mode == "fwdlse":                  # build_attention_kernel's layouts (pinned in G0)
      idx = _flat_index((vg, vt, ve), (B * H, T, E + 1))
      idx2 = simplify(_add(_mul(_add(_mul(vg, T), vt), E + 1), _c(E)))
      W, row, c1, c2v, off = E + 1, vt, ve, None, E
    else:
      row_ = _add(_mul(_add(_mul(vg, S), vs), D + E), _c(D))
      idx, idx2 = simplify(_add(_mul(_add(_mul(vg, S), vs), D + E), vd)), simplify(_add(row_, ve))
      W, row, c1, c2v, off = D + E, vs, vd, ve, D
    acc = UOp(Ops.ACC, dtypes.f32, (), 0)
    val = acc if out_dt == dtypes.f32 else UOp(Ops.CAST, out_dt, (acc,))
    alloc = BufferAlloc(id=1, size=G_ * T * W, dtype=out_dt, device="CUDA:0")
    p = NS(mode=mode, alloc=alloc, val=val, acc=acc, idx=idx, idx2=idx2, vg=vg, vt=vt, vs=vs, vd=vd, ve=ve, D=D, E=E)
    ro = _attention_rows_out(p)
    name = f"G1  {mode} G{G_} T{T} {out_dt}: store index = c0 + cg vg + {W} row + col"
    if ro is None:
      RESULTS.append((name, "FAILED", "rows_out rejected the layout"))
      print(f"  FAILED   {name}: rows_out rejected the layout")
      continue
    c0, cg = ro
    sem = Sem()
    i1, d1 = sem.term(idx)
    i2, d2 = sem.term(idx2)
    zg, zr, z1 = sem.leaf(vg), sem.leaf(row), sem.leaf(c1)
    lin = bv(c0) + bv(cg) * zg + bv(W) * zr
    claim = z3.And(d1, d2, i1 == lin + z1, i2 == lin + bv(off) + (sem.leaf(c2v) if c2v is not None else bv(0)))
    check(f"{name} (c0={c0}, cg={cg})", claim, sem.assumptions)
    if G_ > 1 and T == 1024:              # the check has teeth: a head stride off by 16 bytes is caught
      satisfiable(f"G1n {mode}: with cg + {16 // out_dt.itemsize} some element lands elsewhere (sanity)",
                  sem.assumptions + [d1, i1 != lin + bv(16 // out_dt.itemsize) * zg + z1])
    # G2: staging coverage by the threads (exhaustive).  fwdlse: one warpgroup, 64 rows (both warpgroups alike);
    # dkv: TQ = 64 or 128 rows, TQ / 16 warps.  Thread (warp, g, t), register i -> (lr + 8 r, c) [+ D for dV]
    for TQ in ((64,) if mode == "fwdlse" else (64, 128)):
      cells = {}
      for warp in range(TQ // 16):
        for lane in range(32):
          g, t = lane >> 2, lane & 3
          lr = (warp & 3) * 16 + g if mode == "fwdlse" else warp * 16 + g
          for i in range(E // 2):
            r, c = (i >> 1) & 1, (i >> 2) * 8 + 2 * t + (i & 1)
            cells.setdefault((lr + 8 * r, c), []).append((warp, lane, i))
            if mode == "dkv":
              cells.setdefault((lr + 8 * r, D + c), []).append((warp, lane, i))
          if mode == "fwdlse" and t == 0:
            for rr in (lr, lr + 8):
              cells.setdefault((rr, E), []).append((warp, lane, "L"))
      full = set(cells) == {(a, b) for a in range(TQ) for b in range(W)}
      once = all(len(v) == 1 for v in cells.values())
      nm = f"G2  {mode} T{T} TQ{TQ}: the staging writes cover {TQ} x {W} cells, each once"
      RESULTS.append((nm, "PROVED" if full and once else "FAILED", ""))
      print(f"  {'PROVED' if full and once else 'FAILED':8s} {nm}", flush=True)
      # G3: the copies' bytes and addresses are 16-byte multiples: base (alloc aligned), c0, cg, row0 W, size
      es = out_dt.itemsize
      ok = all(x * es % 16 == 0 for x in (c0, cg, TQ * W)) and (T % TQ == 0)
      nm = f"G3  {mode} T{T} TQ{TQ}: copy size and every block's destination are 16-byte aligned"
      RESULTS.append((nm, "PROVED" if ok else "FAILED", ""))
      print(f"  {'PROVED' if ok else 'FAILED':8s} {nm}", flush=True)


def part_h():
  """Ownership and barrier numbering for streamed dKV and cached vocabulary rows.
  Assumes the declared CUDA barriers and cp.async waits implement their PTX semantics.
  """
  from types import SimpleNamespace
  from uc.opt_gpu import attention_wgmma_bwd2_layout
  src = (ROOT / "compiler/uc/renderer_cuda.py").read_text()
  for needle in ("slot = (tile - kt0) % NST", "st = (kt - kt0) % NST",
                 "tile >= kt0 + NST", "kt + NST < nkt", "uc_cp_wait<0>();",
                 "10 + slot", "10 + st", "4 + slot", "4 + st", "bar.arrive %0, 384;", "bar.sync %0, 384;", "cached[tile] = u;",
                 "const int i = (tile * {threads} + threadIdx.x) * 8;"):
    check("H0 source guard " + needle, z3.BoolVal(needle in src))
  tile, start, stop, slot = z3.Ints("tile start stop slot")
  for stages in range(2, 7):
    _, offsets = attention_wgmma_bwd2_layout(SimpleNamespace(ws=True, stages=stages))
    sizes = (16384, 16384, stages*8192, stages*8192, 16384, stages*512, 32768)
    layout = all(a % 128 == 0 and a+size <= b for a,b,size in zip(offsets,offsets[1:],sizes))
    check(f"H1 depth {stages} shared regions fit Hopper", z3.BoolVal(layout and offsets[-1]+1024 <= 227*1024))
    check(f"H2 depth {stages} barrier IDs disjoint from compute and each other",
          z3.And(4+slot >= 4, 4+slot < 10, 10+slot < 16), [slot >= 0, slot < stages])
    prev = tile - stages
    check(f"H3 depth {stages} same-slot reuse has a matching release",
          z3.And((tile-start) % stages == (prev-start) % stages,
                 (tile >= start+stages) == (prev >= start), prev+stages < stop,
                 *[(tile-start) % stages != (tile-start-i) % stages for i in range(1, stages)]),
          [0 <= start, start <= tile, tile < stop])
  pack, width = z3.Ints("pack width")
  for threads in (256,512,1024):
    check(f"H4 cached vocabulary row, {threads} threads: unique in-bounds tile, thread and lane",
          z3.And(pack / (8*threads) < (width+8*threads-1) / (8*threads),
                 8*((pack / (8*threads))*threads + ((pack / 8) % threads)) + pack % 8 == pack,
                 pack - pack % 8 + 7 < width),
          [width >= 4096, width <= 65536, width % 8 == 0, pack >= 0, pack < width])


def run(parts: str = "ABCDEFGH") -> list[tuple[str, str, str]]:
  RESULTS.clear()
  for p in parts:
    {"A": part_a, "B": part_b, "C": part_c, "D": part_d, "E": part_e, "F": part_f, "G": part_g, "H": part_h}[p]()
  return RESULTS


if __name__ == "__main__":
  t0 = time.time()
  res = run(sys.argv[1] if len(sys.argv) > 1 else "ABCDEFGH")
  bad = [r for r in res if r[1] != "PROVED"]
  print(f"\n{len(res) - len(bad)}/{len(res)} proved in {time.time() - t0:.0f}s" + ("" if not bad else f"; NOT proved: {[b[0] for b in bad]}"))
  sys.exit(1 if bad else 0)
