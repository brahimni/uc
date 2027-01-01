# Formal verification of `uc`

Do uc's transformations preserve a program's meaning? These scripts answer that with Z3 at three levels. Each level
checks something the one before it cannot.

```bash
pip install z3-solver
python formal/rules.py          # 1. every simplifier rule, for all inputs and all constants      (~45 s)
python formal/tv.py             # 2. every rule firing while the week 1-5 tests run, + random exprs (~1 min)
python formal/tv_kernels.py     # 3. the loop optimizations, kernel by kernel                      (~2 min)
python formal/gpu.py            # 4. the GPU backend's number formats, softmax, mappings, tiling, f32 attention, staged rows (~3 min)
pytest tests/formal             # a fast subset of all four
```

## The semantics (`semantics.py`)

A UOp graph means a Z3 term. `i32` is a 32-bit bit-vector that wraps, and `/` and `%` truncate like C. `bool` is
a Z3 Bool. `f32` is IEEE binary32. `exp2`, `log2`, `sin` and the f16/bf16 ops are uninterpreted functions. `VAR` and
`RANGE` are constrained to their bounds. Buffers are arrays: `STORE` updates them and `LOAD` reads them.
Each term also carries a *definedness* condition. It is false exactly where `exec_alu` raises: division or modulo by
zero, or a shift amount outside [0, 31].

A rewrite `u -> v` is **sound** when, for every value of the leaves, `defined(u)` implies `defined(v)` and
`u == v`. The output may be more defined than the input (`x*0 -> 0` drops a division by zero), never less.

## 1. The rules (`rules.py`)

All 61 rules of `uc.symbolic.symbolic_pm` are read from the source together with their soundness comments. Each one
gets one of three kinds of evidence:

| evidence | rules | what it means |
|---|---|---|
| **code** | 2, 4–51 | The rule's own Python function runs on a left-hand side whose leaves are fully symbolic: any i32 value, possibly undefined (`v / d`, undefined when `d == 0`). Z3 proves input and output equal. This checks the code itself, not a transcription of it. |
| **lemma** | 48–60 | Rules that depend on constants or on interval bounds. The identity behind each is proved with symbolic constants, so it covers every `c`, `k`, `d`. The div/mod lemmas are stated over the integers, because Z3 cannot bit-blast 32-bit division by a symbolic divisor. Some are proved from earlier lemmas (`uses`), which leaves Z3 only ring algebra. |
| **tested** | 0, 1, 3 | Constant folding *is* `exec_alu`/`exec_cast`, Python that Z3 cannot read. It is compared with the semantics on 64,010 cases: every pair of edge values plus random ones. Strong evidence, not a proof. |

The interval analysis `bounds()` that rules 53–60 rely on is proved separately: every transfer function, with
symbolic interval endpoints, including the widening to the full i32 range on overflow. 3,000 random graphs then
tie the real `bounds()` to those lemmas (Z3 proves each graph's value stays inside the interval the code computed).

**Trusted base.** Below overflow, `bvsdiv`/`bvsrem` are truncated integer division/remainder, and `bvadd`/`bvmul`
are integer `+`/`*` mod 2^32. These are SMT-LIB's definitions. The integer lemmas reach 32-bit code through them.
As a sanity check, `rules.py` confirms the division facts exhaustively at 8 bits.

## 2. What the simplifier actually did (`tv.py`)

Translation validation in the style of Pnueli and Necula. While a corpus runs, every rule firing is recorded as
(rule, before, after), and so is every call to `simplify()`. Each is then proved sound. The default corpus is the
week 1–5 tests plus 3,000 random index expressions. In the last run every one of the 9,500+ distinct firings was
proved, except 6 folds of `exp2`/`log2`/`sin` constants, which are reported as *trusted* (they hold if libm agrees
with `exec_alu`). There were no counterexamples. Graphs that contain loops (`END`) are opaque to the scalar
semantics: their rewrites are checked one firing at a time, and the loop itself is level 3's job.

## 3. Loop optimizations (`tv_kernels.py`)

For each kernel from the week 3–7 tests and its optimized form (`split`, `reorder`, `unroll`, `upcast`, `parallel`,
uc's default choice plus 8 random legal sequences per kernel), both are executed symbolically. Every input element
is a fresh symbol, loops are unrolled, and indices are evaluated exactly. Z3 proves every output element equal:
**exact** (the same IEEE bits) or **real** (equal over the reals, i.e. up to rounding: reassociation).
`PARALLEL`/`SIMD` loops are also checked for races (two iterations writing one element, or one iteration reading
another's write). In the last run: 221 optimized kernels proved exact, 0 counterexamples, 0 races. Kernels too
large to unroll are skipped (802), as are the renderer-level plans (`reg_tile`, `parallel_reduce`), which never
appear in the loop IR. The GPU backend is level 4.

## 4. The GPU backend (`gpu.py`)

The CUDA paths added for GPT-2 training speed. 103 checks, all proved, in 2-4 minutes (the bf16-split proofs take most of it). Each group is proved against the
code where it can be: the real `opt_gpu` functions, or the renderer's emitted conditions, which the checks pin by
their source text so they fail if the kernel changes.

| | what is proved | how |
|---|---|---|
| **A** bf16 rounding | The emulator's integer rounding `(u + 0x7fff + ((u >> 16) & 1)) >> 16` is IEEE round-to-nearest-even to bf16, for every non-NaN f32, subnormals and infinities included. So the emulator and `cvt.rn.bf16.f32` round identically. | bit-vectors, all 2^32 inputs |
| **B** f32 GEMM as bf16x6 | `x = h + m + l` exactly, for 2^-110 ≤ \|x\| < 3.3961e38 or x = 0 (each subtraction exact; nothing left after three terms). `bf16 × bf16` is exact in f32. The three dropped products are below 3·2^-24 of the leading one. Both operand layouts of `_split_layout` (the real function) store term t of element k where the GEMM reads position `(k/8·6 + t)·8 + k%8`, and the store is injective. | An operation is exact iff rounding up and down agree, which keeps Z3 in bit-vectors. B4 runs on `_split_layout`'s own index expressions. |
| **C** attention softmax | The online-softmax update keeps its invariant (m = running max, l and O rescaled). Taking the max of raw scores and scaling once equals the max of scaled scores in f32 (multiplication by c > 0 is monotone). The `ex2` argument `fma(s, c, -ms)` is never NaN, a masked score gives P = 0, and the `mx == -inf ? 0 : mx` guard is necessary. Skipping the causal mask on tiles that don't straddle the diagonal skips no score that needed it (forward for R = 1, 2, 4; dq; dkv). | C1 over the reals with `exp2` uninterpreted but multiplicative; C2 via monotone f64 → f32 rounding (IEEE's correctly rounded product, trusted); C4 with symbolic tile origins. |
| **D** vectorized mappings | In vector maps, row kernels and column-sum slices, every lane access the renderer turns into a 16-byte chunk is `rest + lane` with `rest % V == 0`. Each launch's output store is injective over every enclosing loop (grid, block, lanes, serial), so no element is written twice, and it stays inside the buffer. | Z3 on the launches `optimize_kernel_gpu` produces for GPT-2-shaped kernels |
| **E** GEMM tiling | For every GEMM shape of GPT-2 124M training (bf16 and f32x6) and the tile shape `_tma_shape` picks: the persistent blocks visit every (tile, split) unit once, `uc_tile` maps tiles onto every (m0, n0) once, and the split-K ranges partition the k-steps. | exhaustive (finite), on a transcription of `uc_tile` pinned to the CUDA source |
| **F** row statistics, f32 attention | Merging two partial row statistics (max, sum 2^((x − max) c)), as cross-entropy's `RowStatsPlan` kernel does across lanes and warps, gives the statistics of the union, empty sides included; its exp2 arguments are never NaN, and the `m == -inf` guard is necessary. In the f32 attention kernels: the forward's rescale is never NaN; thread `(tid >> 4, tid & 15)` owning rows `4 ty + r` and columns `tx + 16 c` is a bijection onto the 64 × 64 tile (so every score, output and fused-dq atomic has exactly one owner); the xor-1..8 shuffles stay within a row group and leave every lane with its sum and max; every shared-memory access of fwd, dq and dkv is inside its region, regions fit `attention_f32_smem`, and float4 accesses are 16-byte aligned, for every head width 16-64; the causal loop bounds skip only masked pairs. | F1 over the reals as C1; F1b/F1d in f32; F2/F3 bit-vectors; F4 integers with symbolic head widths (D = 16 dm); the rendered code is pinned by source text (F0) |
| **G** staged output rows | When `_attention_rows_out` (the real function) accepts a layout, the staged epilogues write exactly what the per-element stores would: the store index of the layouts `build_attention_kernel` makes equals `c0 + cg·vg + W·row + col` for every head, row and column (the ws forward's f32 `[O \| L]`, W = E + 1; the mma backward's `[dK \| dV]`, W = D + E, f32 or bf16); the threads' staging writes cover the block's TQ × W cells once each (so the one bulk copy puts cell (row, col) at that index); copy sizes and destinations are 16-byte aligned. A head stride off by 16 bytes is refuted (the check has teeth). | G1 bit-vectors over the plans' own index UOps; G2/G3 exhaustive over threads and registers; the layouts and the rendered writes are pinned by source text (G0) |

**Trusted base.**
- PTX instruction semantics: `cvt.rn.*` is IEEE round-to-nearest-even; `ex2.approx(-inf) = +0`, and `ex2` of a non-NaN is not NaN.
- IEEE multiplication is the exact product, correctly rounded (C2).
- Buffers are 16-byte aligned (D): the arena aligns every allocation to 64 bytes.

**Checks on the checks.** Every proof first confirms that its assumptions can hold together (otherwise it would be
vacuously true), and reports `VACUOUS` if not. Mutation tests confirm the checks can fail:
- B4 fails, with a counterexample, when one layout's load order is changed.
- D fails when a store's index is halved (two threads writing one element).
- F4 fails when a shared region is made smaller than the float4 writes into it, or when a region's offset loses its
  16-byte alignment.

**Not covered.**
- C1 is proved for a 2-score prefix and a 2-score tile. The general case is the same algebra, but Z3 cannot state
  sums of arbitrary length.
- C4 covers the mask conditions, not the whole kernel.
- The TMA/wgmma GEMM and the tensor-core attention kernels' data movement (shared-memory swizzles, fragment layouts,
  mbarrier protocol) are not proved. They are tested against numpy and PyTorch.
- F proves the f32 attention kernels' layout and index arithmetic, not their barrier placement: that a tile is
  written before it is read is tested (the emulator reorders threads between barriers, so a missing
  `__syncthreads()` gives wrong results there), not proved.

**Findings.**
- The bf16x6 split is exact only for 2^-110 ≤ |x| < 3.3961e38 (B1e, B1f). Above that range `bf16(x)` is inf. Below it,
  a remainder smaller than 2^-126 can be lost. Both are far outside the range of activations and gradients, but the
  f32 GEMM is not exact f32 there.
- Attention's `P = ex2(fma(s, c, -fl(c·mx)))` can exceed 1 by about 2^-24, because the fma's exact product and the
  rounded max can differ. It is harmless: l sums the same P values.

## Findings (levels 1-3)

* **±0 in f32 max/min.** Constant folding (numpy) returns the second operand when `a == b`, so `max(0.0, -0.0)`
  folds to `-0.0`. The generated C/CUDA calls `fmaxf`, which may return either zero. Folding and runtime can
  therefore disagree on the sign of a zero. That is only observable through `1/x` or `signbit`.
* **Constant division by zero** in a branch that never runs (`where(c, x / 0, y)`) raises a compile error during
  folding. That is a spurious error, not a wrong answer.
* Writing these checks exposed bugs in the checks themselves, not in uc: a missing precondition in one lemma
  (the MOD "otherwise" case), and memory and loops treated as opaque. They are fixed above.
