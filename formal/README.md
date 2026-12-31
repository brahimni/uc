# Formal verification of `uc`

Do uc's transformations preserve a program's meaning? These scripts answer that with Z3 at three levels. Each level
checks something the one before it cannot.

```bash
pip install z3-solver
python formal/rules.py          # 1. every simplifier rule, for all inputs and all constants      (~45 s)
python formal/tv.py             # 2. every rule firing while the week 1-5 tests run, + random exprs (~1 min)
python formal/tv_kernels.py     # 3. the loop optimizations, kernel by kernel                      (~2 min)
pytest tests/formal             # a fast subset of all three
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
appear in the loop IR. The GPU mapping (`opt_gpu.py`) is not covered yet.

## Findings

* **±0 in f32 max/min.** Constant folding (numpy) returns the second operand when `a == b`, so `max(0.0, -0.0)`
  folds to `-0.0`. The generated C/CUDA calls `fmaxf`, which may return either zero. Folding and runtime can
  therefore disagree on the sign of a zero. That is only observable through `1/x` or `signbit`.
* **Constant division by zero** in a branch that never runs (`where(c, x / 0, y)`) raises a compile error during
  folding. That is a spurious error, not a wrong answer.
* Writing these checks exposed bugs in the checks themselves, not in uc: a missing precondition in one lemma
  (the MOD "otherwise" case), and memory and loops treated as opaque. They are fixed above.
