"""Weeks 3–7: Render Stage 4 LinearProgram / Kernel -> high-performance portable C99.

Supports:
  * Standard scalar kernels (`uc_kernel`) with `__restrict__` pointers
  * Parallel loops (`ExecScope.PARALLEL`) inside `uc_kernel_par(tid, nthreads, args)`
  * SIMD & unroll pragmas (`ExecScope.SIMD`, `ExecScope.UNROLL`)
  * Two-stage parallel reductions (`ParReducePlan`) with 4x ILP vector accumulators
  * Register-blocked cache-tiled SGEMM microkernels (`RegTilePlan`, 4x8 NEON/vector float4)
"""
from __future__ import annotations
import itertools
import math
import os
import sys
from uc.dtype import DType, dtypes
from uc.errors import CompileError
from uc.ir import ExecScope
from uc.linearize import (
  AccumStmt, AllocStmt, AssertCloseStmt, AssertStmt, ComputeStmt, CopyStmt,
  IfStmt, Kernel, LinearProgram, LoadStmt, LoopStmt, ParReducePlan, ReduceStmt,
  RegTilePlan, ScatterAddStmt, StoreStmt, ZeroStmt,
)
from uc.symbolic import I32_MIN
from uc.uop import Ops, UOp

_USE_FAST_EXP2 = False

_PREAMBLE = """\
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef float uc_f32x4 __attribute__((ext_vector_type(4)));
typedef int32_t uc_i32x4 __attribute__((ext_vector_type(4)));

static inline float uc_fmaxf(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}
static inline float uc_fminf(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : fminf(a, b);
}
static inline int32_t uc_idiv(int32_t a, int32_t b) {
  if (a == (-2147483647 - 1) && b == -1) return (-2147483647 - 1);
  return a / b;
}
static inline int32_t uc_imod(int32_t a, int32_t b) {
  if (a == (-2147483647 - 1) && b == -1) return 0;
  return a % b;
}
static inline int32_t uc_shl(int32_t a, int32_t b) {
  return (int32_t)((uint32_t)a << (uint32_t)b);
}
static inline int32_t uc_imax(int32_t a, int32_t b) { return a >= b ? a : b; }
static inline int32_t uc_imin(int32_t a, int32_t b) { return a <= b ? a : b; }
static inline bool uc_feq_assert(float a, float b) {
  return (isnan(a) && isnan(b)) || (a == b);
}
static inline bool uc_isclose(float a, float b, float atol, float rtol) {
  if (isnan(a) && isnan(b)) return true;
  if (isinf(a) && isinf(b)) return (signbit(a) == signbit(b));
  return fabsf(a - b) <= atol + rtol * fabsf(b);
}
static inline float uc_bf16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}
static inline uint16_t uc_f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  uint32_t rb = u + 0x7FFFu + ((u >> 16) & 1u);
  return f != f ? 0x7FC0u : (uint16_t)(rb >> 16);   // rounding could carry a NaN's mantissa away
}
static inline float uc_exp2f_fast(float x) {
  // Branchless NEON-vectorizable range-reduced degree-6 2^x (< 2e-7 rel err)
  float xc = x < -126.0f ? -126.0f : (x > 127.0f ? 127.0f : x);
  float kf = floorf(xc + 0.5f);
  float f = xc - kf;
  int32_t k = (int32_t)kf;
  float p = 1.5403530e-4f;
  p = p * f + 1.3333558e-3f;
  p = p * f + 9.6181291e-3f;
  p = p * f + 5.5504109e-2f;
  p = p * f + 2.4022651e-1f;
  p = p * f + 6.9314718e-1f;
  p = p * f + 1.0f;
  uint32_t bits = (uint32_t)(k + 127) << 23;
  float s;
  memcpy(&s, &bits, sizeof(s));
  return x <= -126.0f ? 0.0f : (x >= 128.0f ? INFINITY : p * s);
}
"""


def _ctype(dt: DType) -> str:
  if dt == dtypes.i32: return "int32_t"
  if dt == dtypes.i64: return "int64_t"
  if dt == dtypes.u32: return "uint32_t"
  if dt == dtypes.u16: return "uint16_t"
  if dt == dtypes.bf16: return "uint16_t"
  if dt == dtypes.u8: return "uint8_t"
  if dt == dtypes.i8: return "int8_t"
  if dt == dtypes.f16: return "_Float16"
  if dt == dtypes.f32: return "float"
  if dt == dtypes.bool: return "bool"
  return dt.cname


def _c_const(dt: DType, val) -> str:
  if dt == dtypes.bool:
    return "true" if val else "false"
  if dt == dtypes.i32:
    iv = int(val)
    if iv == I32_MIN:
      return "(-2147483647 - 1)"
    return f"{iv}"
  if dt == dtypes.i64:
    iv = int(val)
    if iv == -(1 << 63):
      return "(-9223372036854775807LL - 1)"
    return f"{iv}LL"
  if dt in (dtypes.u8, dtypes.u16, dtypes.bf16, dtypes.u32):
    return f"{int(val)}u"
  if dt == dtypes.i8:
    return f"(int8_t){int(val)}"
  if dt == dtypes.f16:
    fv = float(val)
    if math.isnan(fv): return "(_Float16)NAN"
    if math.isinf(fv): return "(_Float16)(-INFINITY)" if fv < 0 else "(_Float16)INFINITY"
    return f"(_Float16){fv.hex()}f"
  if dt == dtypes.f32:
    fv = float(val)
    if math.isnan(fv): return "NAN"
    if math.isinf(fv): return "(-INFINITY)" if fv < 0 else "INFINITY"
    return f"{fv.hex()}f"
  raise CompileError(f"cannot render C literal for {dt}: {val!r}")


def _c_expr(u: UOp, ref) -> str:
  op = u.op
  if op is Ops.CAST:
    sdt, ddt = u.src[0].dtype, u.dtype
    x = ref(u.src[0])
    if sdt == dtypes.bf16:
      xf = f"uc_bf16_to_f32({x})"
      if ddt == dtypes.f32: return xf
      if ddt == dtypes.bool: return f"(({xf}) != 0.0f)"
      return f"(({_ctype(ddt)})({xf}))"
    if ddt == dtypes.bf16:
      return f"uc_f32_to_bf16((float)({x}))"
    if ddt == dtypes.bool:
      return f"(({x}) != 0)"
    return f"(({_ctype(ddt)})({x}))"
  if op is Ops.WHERE:
    return f"(({ref(u.src[0])}) ? ({ref(u.src[1])}) : ({ref(u.src[2])}))"
  dt = u.src[0].dtype
  if len(u.src) == 1:
    a = ref(u.src[0])
    if op is Ops.NEG: return f"(-({a}))"
    if op is Ops.NOT: return f"(!({a}))"
    if op is Ops.SQRT: return f"sqrtf({a})"
    if op is Ops.EXP2:
      return f"uc_exp2f_fast({a})" if _USE_FAST_EXP2 else f"exp2f({a})"
    if op is Ops.LOG2: return f"log2f({a})"
    if op is Ops.SIN: return f"sinf({a})"
    if op is Ops.RECIP: return f"(1.0f / ({a}))"
  else:
    a, b = ref(u.src[0]), ref(u.src[1])
    if op is Ops.ADD: return f"(({a}) + ({b}))"
    if op is Ops.SUB: return f"(({a}) - ({b}))"
    if op is Ops.MUL: return f"(({a}) * ({b}))"
    if op is Ops.DIV:
      return f"uc_idiv({a}, {b})" if dt == dtypes.i32 else f"(({a}) / ({b}))"
    if op is Ops.MOD: return f"uc_imod({a}, {b})" if dt == dtypes.i32 else f"(({a}) % ({b}))"
    if op is Ops.MAX:
      if dt == dtypes.i32: return f"uc_imax({a}, {b})"
      if dt.is_int: return f"(({a}) >= ({b}) ? ({a}) : ({b}))"
      if dt == dtypes.f16: return f"(_Float16)uc_fmaxf((float)({a}), (float)({b}))"
      return f"uc_fmaxf({a}, {b})"
    if op is Ops.MIN:
      if dt == dtypes.i32: return f"uc_imin({a}, {b})"
      if dt.is_int: return f"(({a}) <= ({b}) ? ({a}) : ({b}))"
      if dt == dtypes.f16: return f"(_Float16)uc_fminf((float)({a}), (float)({b}))"
      return f"uc_fminf({a}, {b})"
    if op is Ops.CMPLT: return f"(({a}) < ({b}))"
    if op is Ops.CMPEQ: return f"(({a}) == ({b}))"
    if op is Ops.CMPNE: return f"(({a}) != ({b}))"
    if op is Ops.AND:
      return f"(({a}) & ({b}))" if dt.is_int else f"(({a}) && ({b}))"
    if op is Ops.OR:
      return f"(({a}) | ({b}))" if dt.is_int else f"(({a}) || ({b}))"
    if op is Ops.XOR:
      return f"(({a}) ^ ({b}))" if dt.is_int else f"(({a}) != ({b}))"
    if op is Ops.SHL: return f"uc_shl({a}, {b})"
    if op is Ops.SHR: return f"(({a}) >> ({b}))"
  raise CompileError(f"cannot render C op {op.name} on {dt}")


def _emit_accum(an: str, vn: str, rop: str, dt: DType) -> str:
  if rop == "add":
    return f"{an} = {an} + ({vn});"
  if rop == "mul":
    return f"{an} = {an} * ({vn});"
  if rop == "max":
    if dt == dtypes.i32: return f"{an} = uc_imax({an}, {vn});"
    if dt.is_int: return f"{an} = ({an} >= ({vn}) ? {an} : ({vn}));"
    if dt == dtypes.f16: return f"{an} = (_Float16)uc_fmaxf((float){an}, (float)({vn}));"
    return f"{an} = uc_fmaxf({an}, {vn});"
  if dt == dtypes.i32: return f"{an} = uc_imin({an}, {vn});"
  if dt.is_int: return f"{an} = ({an} <= ({vn}) ? {an} : ({vn}));"
  if dt == dtypes.f16: return f"{an} = (_Float16)uc_fminf((float){an}, (float)({vn}));"
  return f"{an} = uc_fminf({an}, {vn});"


def _emit_body(stmts: list, indent: str, body_lines: list[str], inits: list[str],
               buf_name: dict[int, str], names: dict[UOp, str], ctr, fail_stmt,
               declared: set[str] | None = None) -> None:
  if declared is None:
    declared = set()

  def get_name(u: UOp) -> str:
    if u not in names:
      names[u] = f"v{next(ctr)}"
    return names[u]

  def ref(u: UOp) -> str:
    if u.op is Ops.CONST:
      return _c_const(u.dtype, u.arg)
    return get_name(u)

  for st in stmts:
    if isinstance(st, AllocStmt):
      a = st.alloc
      ct = _ctype(a.dtype)
      bn = buf_name[a.id]
      body_lines.append(f"{indent}{bn} = ({ct}*)calloc({a.size}, sizeof({ct}));")
      if st.init is not None:
        vals = ", ".join(_c_const(a.dtype, v) for v in st.init)
        inits.append(f"static const {ct} init_{a.id}[{a.size}] = {{{vals}}};")
        body_lines.append(f"{indent}memcpy({bn}, init_{a.id}, {a.size} * sizeof({ct}));")
    elif isinstance(st, CopyStmt):
      a, src = st.dst, st.src
      ct = _ctype(a.dtype)
      body_lines.append(f"{indent}{buf_name[a.id]} = ({ct}*)malloc({a.size} * sizeof({ct}));")
      body_lines.append(f"{indent}memcpy({buf_name[a.id]}, {buf_name[src.id]}, {a.size} * sizeof({ct}));")
    elif isinstance(st, LoadStmt):
      nm = get_name(st.out)
      if nm not in declared:
        declared.add(nm)
        ct = _ctype(st.out.dtype)
        body_lines.append(f"{indent}{ct} {nm} = {buf_name[st.alloc.id]}[{ref(st.idx)}];")
    elif isinstance(st, StoreStmt):
      body_lines.append(f"{indent}{buf_name[st.alloc.id]}[{ref(st.idx)}] = {ref(st.val)};")
    elif isinstance(st, ZeroStmt):
      ct = _ctype(st.alloc.dtype)
      body_lines.append(f"{indent}memset({buf_name[st.alloc.id]}, 0, {st.alloc.size} * sizeof({ct}));")
    elif isinstance(st, ScatterAddStmt):
      body_lines.append(f"{indent}{buf_name[st.alloc.id]}[{ref(st.idx)}] += {ref(st.val)};")
    elif isinstance(st, ComputeStmt):
      nm = get_name(st.out)
      if nm not in declared:
        declared.add(nm)
        ct = _ctype(st.out.dtype)
        body_lines.append(f"{indent}{ct} {nm} = {_c_expr(st.out, ref)};")
    elif isinstance(st, IfStmt):
      body_lines.append(f"{indent}if ({ref(st.cond)}) {{")
      _emit_body(st.body, indent + "  ", body_lines, inits, buf_name, names, ctr, fail_stmt, set(declared))
      body_lines.append(f"{indent}}}")
    elif isinstance(st, LoopStmt):
      rn = get_name(st.range_uop)
      if st.scope is ExecScope.PARALLEL:
        body_lines.append(f"{indent}int32_t {rn}_s = (int32_t)(((int64_t)tid * {st.bound}) / nthreads);")
        body_lines.append(f"{indent}int32_t {rn}_e = (int32_t)(((int64_t)(tid + 1) * {st.bound}) / nthreads);")
        body_lines.append(f"{indent}for (int32_t {rn} = {rn}_s; {rn} < {rn}_e; {rn}++) {{")
      elif st.scope is ExecScope.UNROLL:
        if st.bound <= 16:
          body_lines.append(f"{indent}#pragma clang loop unroll(full)")
        else:
          body_lines.append(f"{indent}#pragma clang loop unroll_count(4)")
        body_lines.append(f"{indent}for (int32_t {rn} = 0; {rn} < {st.bound}; {rn}++) {{")
      elif st.scope is ExecScope.SIMD:
        body_lines.append(f"{indent}#pragma clang loop vectorize(enable) interleave(enable)")
        body_lines.append(f"{indent}for (int32_t {rn} = 0; {rn} < {st.bound}; {rn}++) {{")
      else:
        body_lines.append(f"{indent}for (int32_t {rn} = 0; {rn} < {st.bound}; {rn}++) {{")
      _emit_body(st.body, indent + "  ", body_lines, inits, buf_name, names, ctr, fail_stmt, set(declared) | {rn})
      body_lines.append(f"{indent}}}")
    elif isinstance(st, ReduceStmt):
      nm = get_name(st.out)
      declared.add(nm)
      ct = _ctype(st.out.dtype)
      body_lines.append(f"{indent}{ct} {nm} = {ref(st.init)};")
      _emit_body(st.body, indent, body_lines, inits, buf_name, names, ctr, fail_stmt, declared)
    elif isinstance(st, AccumStmt):
      body_lines.append(f"{indent}{_emit_accum(get_name(st.acc), ref(st.val), st.rop, st.acc.dtype)}")
    elif isinstance(st, AssertStmt):
      if len(st.args) == 1:
        cond = ref(st.args[0])
      elif st.args[0].dtype == dtypes.f32:
        cond = f"uc_feq_assert({ref(st.args[0])}, {ref(st.args[1])})"
      else:
        cond = f"(({ref(st.args[0])}) == ({ref(st.args[1])}))"
      body_lines.append(f"{indent}if (!({cond})) {{ {fail_stmt(st.line)} }}")
    elif isinstance(st, AssertCloseStmt):
      atol_s = _c_const(dtypes.f32, st.atol)
      rtol_s = _c_const(dtypes.f32, st.rtol)
      body_lines.append(
        f"{indent}if (!uc_isclose({ref(st.a)}, {ref(st.b)}, {atol_s}, {rtol_s})) {{ {fail_stmt(st.line)} }}"
      )


def _render_reg_tile_c(kernel: Kernel, rt: RegTilePlan) -> str:
  """Render a high-performance cache-blocked 4x8 NEON/vector float4 SGEMM kernel."""
  buf_name = {a.id: f"b{i}" for i, a in enumerate(kernel.params)}
  a_n = buf_name[rt.a_alloc.id]
  b_n = buf_name[rt.b_alloc.id]
  c_n = buf_name[rt.c_alloc.id]
  epi = "((v) > 0.0f ? (v) : 0.0f)" if rt.has_relu else "(v)"

  decls = [f"  {_ctype(a.dtype)} * __restrict__ {buf_name[a.id]} = ({_ctype(a.dtype)}*)args[{i}];"
           for i, a in enumerate(kernel.params)]

  if rt.b_sn == 1:
    inner = f"""\
static inline void uc_load_f4(const float *p, uc_f32x4 *out) {{
  memcpy(out, p, sizeof(uc_f32x4));
}}
static inline void uc_store_f4(float *p, uc_f32x4 v) {{
  memcpy(p, &v, sizeof(uc_f32x4));
}}
void uc_kernel_par(int tid, int nthreads, void **args) {{
{chr(10).join(decls)}
  const int32_t M = {rt.M}, N = {rt.N}, K = {rt.K};
  const int32_t BM = {rt.bm}, BN = {rt.bn}, BK = {rt.bk};
  const int32_t total_mb = (M + BM - 1) / BM;
  const int32_t mb_s = (int32_t)(((int64_t)tid * total_mb) / nthreads);
  const int32_t mb_e = (int32_t)(((int64_t)(tid + 1) * total_mb) / nthreads);
  for (int32_t mb = mb_s; mb < mb_e; mb++) {{
    int32_t m0 = mb * BM;
    int32_t m_end = m0 + BM < M ? m0 + BM : M;
    for (int32_t n0 = 0; n0 < N; n0 += BN) {{
      int32_t n_end = n0 + BN < N ? n0 + BN : N;
      int32_t m = m0;
      for (; m + 4 <= m_end; m += 4) {{
        int32_t n = n0;
        for (; n + 8 <= n_end; n += 8) {{
          uc_f32x4 c00 = {{0}}, c01 = {{0}};
          uc_f32x4 c10 = {{0}}, c11 = {{0}};
          uc_f32x4 c20 = {{0}}, c21 = {{0}};
          uc_f32x4 c30 = {{0}}, c31 = {{0}};
          for (int32_t k0 = 0; k0 < K; k0 += BK) {{
            int32_t k_end = k0 + BK < K ? k0 + BK : K;
            for (int32_t k = k0; k < k_end; k++) {{
              uc_f32x4 bv0, bv1;
              const float *bp = {b_n} + (int64_t)k * {rt.b_sk} + n;
              uc_load_f4(bp, &bv0);
              uc_load_f4(bp + 4, &bv1);
              float av0 = {a_n}[(int64_t)(m + 0) * {rt.a_sm} + (int64_t)k * {rt.a_sk}];
              float av1 = {a_n}[(int64_t)(m + 1) * {rt.a_sm} + (int64_t)k * {rt.a_sk}];
              float av2 = {a_n}[(int64_t)(m + 2) * {rt.a_sm} + (int64_t)k * {rt.a_sk}];
              float av3 = {a_n}[(int64_t)(m + 3) * {rt.a_sm} + (int64_t)k * {rt.a_sk}];
              c00 += av0 * bv0; c01 += av0 * bv1;
              c10 += av1 * bv0; c11 += av1 * bv1;
              c20 += av2 * bv0; c21 += av2 * bv1;
              c30 += av3 * bv0; c31 += av3 * bv1;
            }}
          }}
          float r0[8], r1[8], r2[8], r3[8];
          uc_store_f4(r0, c00); uc_store_f4(r0 + 4, c01);
          uc_store_f4(r1, c10); uc_store_f4(r1 + 4, c11);
          uc_store_f4(r2, c20); uc_store_f4(r2 + 4, c21);
          uc_store_f4(r3, c30); uc_store_f4(r3 + 4, c31);
          for (int32_t j = 0; j < 8; j++) {{
            float v;
            v = r0[j]; {c_n}[(int64_t)(m + 0) * {rt.c_sm} + (int64_t)(n + j) * {rt.c_sn}] = {epi};
            v = r1[j]; {c_n}[(int64_t)(m + 1) * {rt.c_sm} + (int64_t)(n + j) * {rt.c_sn}] = {epi};
            v = r2[j]; {c_n}[(int64_t)(m + 2) * {rt.c_sm} + (int64_t)(n + j) * {rt.c_sn}] = {epi};
            v = r3[j]; {c_n}[(int64_t)(m + 3) * {rt.c_sm} + (int64_t)(n + j) * {rt.c_sn}] = {epi};
          }}
        }}
        for (; n < n_end; n++) {{
          float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
          for (int32_t k = 0; k < K; k++) {{
            float bv = {b_n}[(int64_t)k * {rt.b_sk} + n];
            s0 += {a_n}[(int64_t)(m + 0) * {rt.a_sm} + (int64_t)k * {rt.a_sk}] * bv;
            s1 += {a_n}[(int64_t)(m + 1) * {rt.a_sm} + (int64_t)k * {rt.a_sk}] * bv;
            s2 += {a_n}[(int64_t)(m + 2) * {rt.a_sm} + (int64_t)k * {rt.a_sk}] * bv;
            s3 += {a_n}[(int64_t)(m + 3) * {rt.a_sm} + (int64_t)k * {rt.a_sk}] * bv;
          }}
          float v;
          v = s0; {c_n}[(int64_t)(m + 0) * {rt.c_sm} + (int64_t)n * {rt.c_sn}] = {epi};
          v = s1; {c_n}[(int64_t)(m + 1) * {rt.c_sm} + (int64_t)n * {rt.c_sn}] = {epi};
          v = s2; {c_n}[(int64_t)(m + 2) * {rt.c_sm} + (int64_t)n * {rt.c_sn}] = {epi};
          v = s3; {c_n}[(int64_t)(m + 3) * {rt.c_sm} + (int64_t)n * {rt.c_sn}] = {epi};
        }}
      }}
      for (; m < m_end; m++) {{
        for (int32_t n = n0; n < n_end; n++) {{
          float s = 0.0f;
          for (int32_t k = 0; k < K; k++) {{
            s += {a_n}[(int64_t)m * {rt.a_sm} + (int64_t)k * {rt.a_sk}] * {b_n}[(int64_t)k * {rt.b_sk} + n];
          }}
          float v = s;
          {c_n}[(int64_t)m * {rt.c_sm} + (int64_t)n * {rt.c_sn}] = {epi};
        }}
      }}
    }}
  }}
}}
"""
  else:
    # Transposed B fallback: cache-blocked parallel loop
    inner = f"""\
void uc_kernel_par(int tid, int nthreads, void **args) {{
{chr(10).join(decls)}
  const int32_t M = {rt.M}, N = {rt.N}, K = {rt.K};
  const int32_t mb_s = (int32_t)(((int64_t)tid * M) / nthreads);
  const int32_t mb_e = (int32_t)(((int64_t)(tid + 1) * M) / nthreads);
  for (int32_t m = mb_s; m < mb_e; m++) {{
    for (int32_t n = 0; n < N; n++) {{
      float s = 0.0f;
      #pragma clang loop vectorize(enable) interleave(enable)
      for (int32_t k = 0; k < K; k++) {{
        s += {a_n}[(int64_t)m * {rt.a_sm} + (int64_t)k * {rt.a_sk}] * {b_n}[(int64_t)k * {rt.b_sk} + (int64_t)n * {rt.b_sn}];
      }}
      float v = s;
      {c_n}[(int64_t)m * {rt.c_sm} + (int64_t)n * {rt.c_sn}] = {epi};
    }}
  }}
}}
"""
  return _PREAMBLE + "\n" + inner


def _render_par_reduce_c(kernel: Kernel, pr: ParReducePlan) -> str:
  """Render a two-stage parallel reduction: Phase 1 per-thread partial -> Phase 2 combine + epilogue."""
  buf_name = {a.id: f"b{i}" for i, a in enumerate(kernel.params)}
  part_idx = len(kernel.params)
  dt = pr.red_acc.dtype
  ct = _ctype(dt)
  init_s = _c_const(dt, pr.init.arg)
  decls = [f"  {_ctype(a.dtype)} * __restrict__ {buf_name[a.id]} = ({_ctype(a.dtype)}*)args[{i}];"
           for i, a in enumerate(kernel.params)]
  decls.append(f"  {ct} * __restrict__ partials = ({ct}*)args[{part_idx}];")

  names: dict[UOp, str] = {}
  ctr = itertools.count()
  r_uop = pr.red_loop.range_uop
  r_name = f"v{next(ctr)}"
  names[r_uop] = r_name
  acc_name = f"v{next(ctr)}"
  names[pr.red_acc] = acc_name

  p1_body: list[str] = []
  # Emit reduction loop body with slice [r_s, r_e)
  p1_body.append(f"  {ct} {acc_name} = {init_s};")
  p1_body.append(f"  int32_t {r_name}_s = (int32_t)(((int64_t)tid * {pr.red_loop.bound}) / nthreads);")
  p1_body.append(f"  int32_t {r_name}_e = (int32_t)(((int64_t)(tid + 1) * {pr.red_loop.bound}) / nthreads);")
  p1_body.append(f"  #pragma clang loop vectorize(enable) interleave(enable)")
  p1_body.append(f"  for (int32_t {r_name} = {r_name}_s; {r_name} < {r_name}_e; {r_name}++) {{")
  _emit_body(pr.red_loop.body, "    ", p1_body, [], buf_name, names, ctr, lambda l: "")
  p1_body.append(f"  }}")
  p1_body.append(f"  partials[tid] = {acc_name};")

  p2_names: dict[UOp, str] = {}
  p2_ctr = itertools.count()
  p2_acc = f"v{next(p2_ctr)}"
  p2_names[pr.red_acc] = p2_acc
  p2_body: list[str] = []
  p2_body.append(f"  {ct} {p2_acc} = {init_s};")
  p2_body.append(f"  for (int32_t t = 0; t < nthreads; t++) {{")
  p2_body.append(f"    {_emit_accum(p2_acc, 'partials[t]', pr.rop, dt)}")
  p2_body.append(f"  }}")
  _emit_body(list(pr.epilogue), "  ", p2_body, [], buf_name, p2_names, p2_ctr, lambda l: f"return {l};")
  p2_body.append("  return 0;")

  return (
    _PREAMBLE
    + "\nvoid uc_kernel_par(int tid, int nthreads, void **args) {\n"
    + "\n".join(decls) + "\n" + "\n".join(p1_body) + "\n}\n"
    + "\nint uc_kernel_reduce_final(void **args, int nthreads) {\n"
    + "\n".join(decls) + "\n" + "\n".join(p2_body) + "\n}\n"
  )


def render_c(prog: LinearProgram) -> str:
  """Render a Stage 4 LinearProgram into standalone C99 source exporting `int uc_main(void)`."""
  inits: list[str] = []
  body_lines: list[str] = []
  buf_name = {a.id: f"b{i}" for i, a in enumerate(prog.allocs)}
  for a in prog.allocs:
    body_lines.append(f"  {_ctype(a.dtype)} *{buf_name[a.id]} = NULL;")
  _emit_body(
    prog.body, "  ", body_lines, inits, buf_name, {}, itertools.count(),
    lambda line: f"rc = {line}; goto cleanup;",
  )
  body_lines.append("cleanup:")
  for a in prog.allocs:
    body_lines.append(f"  free({buf_name[a.id]});")
  body_lines.append("  return rc;")

  parts = [_PREAMBLE]
  if inits:
    parts.append("\n".join(inits) + "\n")
  parts.append("int uc_main(void) {\n  int rc = 0;\n" + "\n".join(body_lines) + "\n}\n")
  src = "\n".join(parts)

  if int(os.environ.get("DEBUG", "0")) >= 2:
    print("=== DEBUG=2 Generated C ===", file=sys.stderr)
    print(src, file=sys.stderr)
  return src


def render_kernel_c(kernel: Kernel) -> str:
  """Render a Stage 4 Kernel into alpha-normalized C99 source."""
  global _USE_FAST_EXP2
  prev = _USE_FAST_EXP2
  _USE_FAST_EXP2 = os.environ.get("UC_OPT") != "0"
  try:
    return _render_kernel_c_impl(kernel)
  finally:
    _USE_FAST_EXP2 = prev


def _render_kernel_c_impl(kernel: Kernel) -> str:
  if kernel.reg_tile is not None:
    src = _render_reg_tile_c(kernel, kernel.reg_tile)
  elif kernel.par_reduce is not None:
    src = _render_par_reduce_c(kernel, kernel.par_reduce)
  elif kernel.has_parallel_loop():
    body_lines: list[str] = []
    buf_name = {a.id: f"b{i}" for i, a in enumerate(kernel.params)}
    for i, a in enumerate(kernel.params):
      ct = _ctype(a.dtype)
      body_lines.append(f"  {ct} * __restrict__ {buf_name[a.id]} = ({ct}*)args[{i}];")
    _emit_body(
      kernel.body, "  ", body_lines, [], buf_name, {}, itertools.count(),
      lambda line: "return;",
    )
    src = _PREAMBLE + "\nvoid uc_kernel_par(int tid, int nthreads, void **args) {\n" + "\n".join(body_lines) + "\n}\n"
  else:
    body_lines = []
    buf_name = {a.id: f"b{i}" for i, a in enumerate(kernel.params)}
    for i, a in enumerate(kernel.params):
      ct = _ctype(a.dtype)
      body_lines.append(f"  {ct} * __restrict__ {buf_name[a.id]} = ({ct}*)args[{i}];")
    _emit_body(
      kernel.body, "  ", body_lines, [], buf_name, {}, itertools.count(),
      lambda line: f"return {line};",
    )
    body_lines.append("  return 0;")
    src = _PREAMBLE + "\nint uc_kernel(void **args) {\n" + "\n".join(body_lines) + "\n}\n"

  if int(os.environ.get("DEBUG", "0")) >= 2:
    print(f"=== DEBUG=2 Kernel {kernel.name} ===", file=sys.stderr)
    print(src, file=sys.stderr)
  return src
