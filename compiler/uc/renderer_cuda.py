"""Week 8: launches -> CUDA C.  Week 9: tensor cores (mma.sync + ldmatrix) and fused attention.

One launch renders to one `extern "C" __global__ void kernel(...)`.  ALU ops reuse the C renderer's expressions;
the preamble defines the same uc_* helpers for the device.  No headers: NVRTC needs no include path.
bf16 and f16 are raw `unsigned short` (uc.legalize keeps arithmetic in f32), converted by helpers.
"""
from __future__ import annotations
import itertools
import os
import sys
import numpy as np
from uc.dtype import DType, dtypes
from uc.errors import CompileError
from uc.ir import ExecScope
from uc.legalize import HALVES
from uc.linearize import (
  AccumStmt, ComputeStmt, IfStmt, LoadStmt, LoopStmt, ReduceStmt, ScatterAddStmt, StoreStmt,
)
from uc.opt_gpu import ROW_STATS_BLOCK, AttentionPlan, GemmPlan, Launch, RowStatsPlan, expr_stmts, vec_rest
from uc.renderer_c import _c_const, _c_expr, _emit_accum
from uc.symbolic import FULL_I32, bounds
from uc.uop import Ops, UOp

PREAMBLE = r"""
#define UC_FN static __device__ __forceinline__
#undef NAN
#undef INFINITY
#define NAN __int_as_float(0x7fc00000)
#define INFINITY __int_as_float(0x7f800000)

UC_FN float uc_fmaxf(float a, float b) { return (a != a || b != b) ? NAN : fmaxf(a, b); }
UC_FN float uc_fminf(float a, float b) { return (a != a || b != b) ? NAN : fminf(a, b); }
UC_FN int uc_idiv(int a, int b) { return (b == -1) ? (int)(0u - (unsigned)a) : a / b; }
UC_FN int uc_imod(int a, int b) { return (b == -1) ? 0 : a % b; }
UC_FN int uc_shl(int a, int b) { return (int)((unsigned)a << b); }
UC_FN int uc_imax(int a, int b) { return a >= b ? a : b; }
UC_FN int uc_imin(int a, int b) { return a <= b ? a : b; }
UC_FN int uc_iadd(int a, int b) { return (int)((unsigned)a + (unsigned)b); }
UC_FN int uc_isub(int a, int b) { return (int)((unsigned)a - (unsigned)b); }
UC_FN int uc_imul(int a, int b) { return (int)((unsigned)a * (unsigned)b); }

UC_FN float uc_bf16_to_f32(unsigned short h) { return __int_as_float((int)((unsigned)h << 16)); }
UC_FN unsigned short uc_f32_to_bf16(float f) {     // round to nearest even; NaN -> 0x7fc0 (as torch and the C backend)
#ifndef UC_CUDA_EMU
  unsigned short h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return f != f ? (unsigned short)0x7fc0 : h;
#else
  unsigned u = (unsigned)__float_as_int(f);
  return f != f ? 0x7fc0 : (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
#endif
}
UC_FN float uc_rcp(float x) {                         // 1 / x, IEEE round to nearest: without the division routine
#ifndef UC_CUDA_EMU
  return __frcp_rn(x);
#else
  return 1.0f / x;
#endif
}
#ifndef UC_CUDA_EMU
UC_FN float uc_f16_to_f32(unsigned short h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
UC_FN unsigned short uc_f32_to_f16(float f) { unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#endif

UC_FN void uc_atomic_add(float *p, float v) { atomicAdd(p, v); }
// two adjacent floats added at once (sm_90's vector reduction; two atomics before)
UC_FN void uc_red2(float *p, float a, float b) {
#if !defined(UC_CUDA_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b) : "memory");
#else
  atomicAdd(p, a); atomicAdd(p + 1, b);
#endif
}
UC_FN void uc_atomic_add(int *p, int v) { atomicAdd(p, v); }
UC_FN void uc_atomic_add(unsigned *p, unsigned v) { atomicAdd(p, v); }
UC_FN void uc_atomic_add(long long *p, long long v) { atomicAdd((unsigned long long *)p, (unsigned long long)v); }

template <class T> UC_FN T uc_shfl(T v, int o) { return (T)__shfl_xor_sync(0xffffffffu, (int)v, o); }
UC_FN float uc_shfl(float v, int o) { return __shfl_xor_sync(0xffffffffu, v, o); }
UC_FN long long uc_shfl(long long v, int o) { return __shfl_xor_sync(0xffffffffu, v, o); }

struct uc_add { template <class T> UC_FN T f(T a, T b) { return (T)(a + b); } UC_FN int f(int a, int b) { return uc_iadd(a, b); } };
struct uc_mul { template <class T> UC_FN T f(T a, T b) { return (T)(a * b); } UC_FN int f(int a, int b) { return uc_imul(a, b); } };
struct uc_max { template <class T> UC_FN T f(T a, T b) { return a >= b ? a : b; } UC_FN float f(float a, float b) { return uc_fmaxf(a, b); } };
struct uc_min { template <class T> UC_FN T f(T a, T b) { return a <= b ? a : b; } UC_FN float f(float a, float b) { return uc_fminf(a, b); } };

// Reduce v over one warp; every lane gets the result.
template <class Op, class T> static __device__ T uc_warp_reduce(T v) {
  for (int o = 16; o; o >>= 1) v = Op::f(v, uc_shfl(v, o));
  return v;
}

// Reduce v over the whole block; every thread gets the result.  5 shuffles, warp results through shared memory, 5 more.
template <class Op, class T> static __device__ T uc_block_reduce(T v, T identity) {
  __shared__ T s[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  for (int o = 16; o; o >>= 1) v = Op::f(v, uc_shfl(v, o));
  if (warps == 1) return v;
  if (lane == 0) s[warp] = v;
  __syncthreads();
  v = lane < warps ? s[lane] : identity;
  for (int o = 16; o; o >>= 1) v = Op::f(v, uc_shfl(v, o));
  __syncthreads();   // the next reduction may reuse s
  return v;
}
"""

# Fragment layouts are from the PTX ISA, "Matrix Fragments for mma.m16n8k16 with floating point type".  With
# g = lane / 4 and t = lane % 4:   A reg r holds row g + 8*(r&1), cols 2t + 8*(r>>1) and the next one
#                                  B reg r holds col g,           rows 2t + 8*r and the next one
#                                  C reg r holds row g + 8*(r>>1), col 2t + (r&1)
# ldmatrix returns exactly those registers when lane i points at row i%8 of 8x8 tile i/8.
TENSOR_CORE_PREAMBLE = r"""
#ifndef UC_CUDA_EMU
// generic pointer -> shared-window address.  The builtin, not inline cvta: the compiler then folds the address
// arithmetic into 32-bit shared offsets (inline asm made every ldmatrix and cp.async rebuild a 64-bit pointer).
UC_FN unsigned uc_smem(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
UC_FN void uc_ldmatrix4(unsigned *r, const unsigned short *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(uc_smem(p)) : "memory");
}
UC_FN void uc_ldmatrix2(unsigned *r, const unsigned short *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(uc_smem(p)) : "memory");
}
#define UC_MMA(NAME, T) UC_FN void NAME(float *c, const unsigned *a, const unsigned *b) { \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." T "." T ".f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};" \
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); }
UC_MMA(uc_mma_bf16, "bf16")
UC_MMA(uc_mma_f16, "f16")
// .trans: each lane receives a column pair of the 8x8 tile instead of a row pair (tiles stored [k][x])
UC_FN void uc_ldmatrix4t(unsigned *r, const unsigned short *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(uc_smem(p)) : "memory");
}
UC_FN void uc_ldmatrix2t(unsigned *r, const unsigned short *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(uc_smem(p)) : "memory");
}
// cp.async: 16 bytes global -> shared without passing through registers (sm_80+); .cg caches in L2 only
UC_FN void uc_cp16(void *s, const void *g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(uc_smem(s)), "l"(g) : "memory");
}
UC_FN void uc_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> UC_FN void uc_cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
#endif
UC_FN unsigned uc_pack(unsigned short lo, unsigned short hi) { return (unsigned)lo | ((unsigned)hi << 16); }
// two floats -> one register of two halves (lo in the low 16 bits), one cvt; NaN payloads are the hardware's.
// The attention kernels pack P and dS fragments with these: values there are never NaN unless the inputs are.
UC_FN unsigned uc_f32_to_bf16x2(float lo, float hi) {
#ifndef UC_CUDA_EMU
  unsigned r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
#else
  return uc_pack(uc_f32_to_bf16(lo), uc_f32_to_bf16(hi));
#endif
}
UC_FN unsigned uc_f32_to_f16x2(float lo, float hi) {
#ifndef UC_CUDA_EMU
  unsigned r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
#else
  return uc_pack(uc_f32_to_f16(lo), uc_f32_to_f16(hi));
#endif
}
// 2^x, the attention softmax's: ex2.approx (2 ulp, subnormal results flush to 0; 2^-inf = 0), as FlashAttention
UC_FN float uc_ex2(float x) {
#ifndef UC_CUDA_EMU
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
#else
  return exp2f(x);
#endif
}
// A tiles are [row][k], B tiles [col][k]: both load along k
UC_FN void uc_load_a(unsigned *r, const unsigned short *s, int pitch, int lane) { uc_ldmatrix4(r, s + ((lane & 7) + (lane & 8)) * pitch + (lane >> 4) * 8); }
UC_FN void uc_load_b(unsigned *r, const unsigned short *s, int pitch, int lane) { uc_ldmatrix2(r, s + (lane & 7) * pitch + (lane & 8)); }
// the same fragments from tiles stored [k][row] / [k][col]: lanes point at k rows, and .trans hands out columns
UC_FN void uc_load_at(unsigned *r, const unsigned short *s, int pitch, int lane) { uc_ldmatrix4t(r, s + ((lane & 7) + ((lane >> 4) << 3)) * pitch + (lane & 8)); }
UC_FN void uc_load_bt(unsigned *r, const unsigned short *s, int pitch, int lane) { uc_ldmatrix2t(r, s + ((lane & 7) + (lane & 8)) * pitch); }
// two B fragments per instruction (ldmatrix.x4): r[0..1] for columns n..n+7, r[2..3] for n+8..n+15.  b4: tile [col][k],
// the next 8 columns are the next 8 rows; bt4: tile [k][col], the next 8 columns are 8 halves to the right
UC_FN void uc_load_b4(unsigned *r, const unsigned short *s, int pitch, int lane) { uc_ldmatrix4(r, s + ((lane & 7) + ((lane >> 4) << 3)) * pitch + (lane & 8)); }
UC_FN void uc_load_bt4(unsigned *r, const unsigned short *s, int pitch, int lane) { uc_ldmatrix4t(r, s + ((lane & 7) + (lane & 8)) * pitch + ((lane >> 4) << 3)); }
"""

HOPPER_PREAMBLE = r"""
// uc: sm_90a
typedef unsigned long long uc_u64;
struct __align__(64) uc_tmap { uc_u64 d[16]; };       // CUtensorMap, passed by value as a __grid_constant__
// wgmma shared-memory descriptor, 128-byte swizzle: start, leading and stride byte offsets in 16-byte units
UC_FN uc_u64 uc_wdesc(unsigned addr, unsigned lbo, unsigned sbo) {
  return (uc_u64)((addr & 0x3FFFF) >> 4) | ((uc_u64)(lbo >> 4) << 16) | ((uc_u64)(sbo >> 4) << 32) | (1ull << 62);
}
UC_FN void uc_mb_init(unsigned b, unsigned n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
UC_FN void uc_mb_expect(unsigned b, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory"); }
UC_FN void uc_mb_arrive(unsigned b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
UC_FN void uc_mb_wait(unsigned b, unsigned parity) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}"
               :: "r"(b), "r"(parity) : "memory"); }
UC_FN void uc_tma2(unsigned dst, const uc_tmap *m, int c0, int c1, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(bar) : "memory"); }
UC_FN void uc_tma_store2(const uc_tmap *m, int c0, int c1, unsigned src) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" :: "l"(m), "r"(c0), "r"(c1), "r"(src) : "memory"); }
UC_FN void uc_tma_store3(const uc_tmap *m, int c0, int c1, int c2, unsigned src) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%1, %2, %3}], [%4];" :: "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(src) : "memory"); }
// TMA multicast: the box lands at the same offset in the shared memory of every block of the cluster in mask, and
// signals the mbarrier at the same offset in each
UC_FN void uc_tma2_mc(unsigned dst, const uc_tmap *m, int c0, int c1, unsigned bar, unsigned short mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory"); }
UC_FN void uc_tma3_mc(unsigned dst, const uc_tmap *m, int c0, int c1, int c2, unsigned bar, unsigned short mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "h"(mask) : "memory"); }
// arrive on the mbarrier at offset b in block `rank` of this cluster (release at CTA scope, as CUTLASS's
// ClusterBarrier::arrive: .release.cluster added ~0.5 us to every k-step of the GEMM)
UC_FN void uc_mb_arrive_peer(unsigned b, unsigned rank) {
  asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [ra];\n}"
               :: "r"(b), "r"(rank) : "memory"); }
UC_FN unsigned uc_cluster_rank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
UC_FN void uc_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
UC_FN void uc_tma4(unsigned dst, const uc_tmap *m, int c0, int c1, int c2, int c3, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];"
               :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar) : "memory"); }
UC_FN void uc_tma3(unsigned dst, const uc_tmap *m, int c0, int c1, int c2, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory"); }
// two f32 -> one bf16x2 / f16x2 register (lo in the low half), rounding to nearest even.  A bf16 NaN becomes 0x7fc0
// as in uc_f32_to_bf16: set.nan gives 0xffff in each NaN half, and one lop3 selects (3 instructions a pair; two
// float compares and four selects before)
UC_FN unsigned uc_cvt2_bf16(float lo, float hi) {
  unsigned r, m;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  asm("set.nan.u32.bf16x2 %0, %1, %1;" : "=r"(m) : "r"(r));
  return (r & ~m) | (0x7fc07fc0u & m);
}
UC_FN unsigned uc_cvt2_f16(float lo, float hi) { unsigned r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// four 8x8 b16 matrices to shared memory: q[m] is this lane's mma-fragment pair of matrix m; lane l gives the
// address of row l % 8 of matrix l / 8
UC_FN void uc_stmatrix4(unsigned a, const unsigned *q) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]) : "memory"); }
// tile t of one batch entry -> (m0, n0), in groups of 8 row tiles so consecutive blocks share operands in L2
UC_FN void uc_tile(int t, int gm, int gn, int mt, int nt, int &m0, int &n0) {
  const int per = 8 * gn, first = t / per * 8, size = min(gm - first, 8), r = t % per;
  m0 = (first + r % size) * mt; n0 = r / size * nt;
}
"""


def _wgmma(N: int, half: str, ta: int, tb: int, scale_d: str = "1", acc=lambda i: f"d[{i}]") -> str:
  """acc(0..N/2) += A(64x16, descriptor da) B(16xN, descriptor db): one warpgroup, f32 accumulators in registers.
  scale_d: an int expression; 0 makes this one d = A B (the accumulator restarts)."""
  n = N // 2
  regs = ", ".join(f"%{i}" for i in range(n))
  outs = ", ".join(f'"+f"({acc(i)})' for i in range(n))
  return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n + 2}, 0;\\n"'
          f' "wgmma.mma_async.sync.aligned.m64n{N}k16.f32.{half}.{half} {{{regs}}}, %{n}, %{n + 1}, p, 1, 1, {ta}, {tb};\\n}}\\n"'
          f' : {outs} : "l"(da), "l"(db), "r"({scale_d}));')


def _wgmma_ra(N: int, half: str, tb: int, acc, a: str = "a", scale_d: str = "1") -> str:
  """acc(0..N/2) += A(64x16) B(16xN, descriptor db) with A in registers a[0..3]: each warp's 16 rows in mma.sync's
  A-fragment layout, which is also the layout of a 64 x 16 slice of a wgmma accumulator."""
  n = N // 2
  regs = ", ".join(f"%{i}" for i in range(n))
  outs = ", ".join(f'"+f"({acc(i)})' for i in range(n))
  return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n + 5}, 0;\\n"'
          f' "wgmma.mma_async.sync.aligned.m64n{N}k16.f32.{half}.{half} {{{regs}}}, {{%{n}, %{n + 1}, %{n + 2}, %{n + 3}}}, %{n + 4}, p, 1, 1, {tb};\\n}}\\n"'
          f' : {outs} : "r"({a}[0]), "r"({a}[1]), "r"({a}[2]), "r"({a}[3]), "l"(db), "r"({scale_d}));')


_WRAP = {Ops.ADD: "uc_iadd", Ops.SUB: "uc_isub", Ops.MUL: "uc_imul"}
_TO_F32 = {dtypes.bf16: "uc_bf16_to_f32", dtypes.f16: "uc_f16_to_f32"}
_FROM_F32 = {dtypes.bf16: "uc_f32_to_bf16", dtypes.f16: "uc_f32_to_f16"}


def _ctype(dt: DType) -> str:
  return "unsigned short" if dt in HALVES else dt.cname


def _const(dt: DType, v) -> str:
  if dt == dtypes.f16:
    return f"{int(np.float16(v).view(np.uint16))}u"
  if dt == dtypes.i8:
    return f"((signed char){int(v)})"
  return _c_const(dt, v)


class _Emitter:
  """Statements -> CUDA C.  `block`: threads per block.  Names are per kernel, so equal kernels render equally."""

  def __init__(self, launch: Launch):
    self.block = launch.block
    self.warp_rows = False        # inside a warp_row kernel: one lane per warp writes its row
    self.tmaps = launch.tmaps
    self.buf = {a.id: f"b{i}" for i, a in enumerate(launch.kernel.params)}
    self.params = launch.kernel.params
    self.lane_acc: dict[UOp, str] = {}   # inside an interchanged lane loop (simd): an ACC's per-lane array element
    self.names: dict[UOp, str] = {}
    self.ctr = itertools.count()

  def name(self, u: UOp) -> str:
    if u not in self.names:
      self.names[u] = f"v{next(self.ctr)}"
    return self.names[u]

  def ref(self, u: UOp) -> str:
    return _const(u.dtype, u.arg) if u.op is Ops.CONST else self.name(u)

  def expr(self, u: UOp) -> str:
    if u.op is Ops.CAST:
      sdt, x = u.src[0].dtype, self.ref(u.src[0])
      if sdt in HALVES:
        x, sdt = f"{_TO_F32[sdt]}({x})", dtypes.f32
      if u.dtype in HALVES:
        return f"{_FROM_F32[u.dtype]}((float)({x}))"
      return f"(({x}) != 0)" if u.dtype == dtypes.bool else f"(({_ctype(u.dtype)})({x}))"
    if u.op is Ops.WHERE:
      return f"(({self.ref(u.src[0])}) ? ({self.ref(u.src[1])}) : ({self.ref(u.src[2])}))"
    if any(s.dtype in HALVES for s in u.src):
      raise CompileError(f"{u.op.name} on {u.src[0].dtype} reached the CUDA renderer: uc.legalize should run it in f32")
    if u.op is Ops.RECIP and u.dtype == dtypes.f32:
      return f"uc_rcp({self.ref(u.src[0])})"
    if u.dtype == dtypes.i32 and bounds(u) == FULL_I32:      # may wrap: signed overflow is undefined in C++
      if u.op in _WRAP:
        return f"{_WRAP[u.op]}({self.ref(u.src[0])}, {self.ref(u.src[1])})"
      if u.op is Ops.NEG:
        return f"uc_isub(0, {self.ref(u.src[0])})"
    return _c_expr(u, self.ref)

  def emit(self, stmts: list, ind: str, declared: set[UOp], in_thread: bool) -> list[str]:
    out: list[str] = []
    for st in stmts:
      if isinstance(st, (LoadStmt, ComputeStmt)):
        if st.out in declared:
          continue
        declared.add(st.out)
        rhs = f"{self.buf[st.alloc.id]}[{self.ref(st.idx)}]" if isinstance(st, LoadStmt) else self.expr(st.out)
        out.append(f"{ind}const {_ctype(st.out.dtype)} {self.name(st.out)} = {rhs};")
      elif isinstance(st, StoreStmt):
        once = ("" if in_thread or self.block == 1 else
                "if ((threadIdx.x & 31) == 0) " if self.warp_rows else "if (threadIdx.x == 0) ")  # one writes per row
        out.append(f"{ind}{once}{self.buf[st.alloc.id]}[{self.ref(st.idx)}] = {self.ref(st.val)};")
      elif isinstance(st, ScatterAddStmt):
        out.append(f"{ind}uc_atomic_add(&{self.buf[st.alloc.id]}[{self.ref(st.idx)}], {self.ref(st.val)});")
      elif isinstance(st, IfStmt):
        out.append(f"{ind}if ({self.ref(st.cond)}) {{")
        out += self.emit(st.body, ind + "  ", set(declared), in_thread) + [f"{ind}}}"]
      elif isinstance(st, ReduceStmt):
        declared.add(st.out)
        nm = self.name(st.out)
        out.append(f"{ind}{_ctype(st.out.dtype)} {nm} = {self.ref(st.init)};")
        out += self.emit(st.body, ind, declared, in_thread)
        if any(isinstance(s, LoopStmt) and s.scope is ExecScope.THREAD_X for s in st.body):
          out.append(f"{ind}{nm} = uc_block_reduce<uc_{st.out.arg[0]}>({nm}, ({_ctype(st.out.dtype)}){self.ref(st.init)});")
        elif any(isinstance(s, LoopStmt) and s.scope is ExecScope.WARP for s in st.body):
          out.append(f"{ind}{nm} = uc_warp_reduce<uc_{st.out.arg[0]}>({nm});")
      elif isinstance(st, AccumStmt):
        nm, v = self.lane_acc.get(st.acc) or self.name(st.acc), self.ref(st.val)
        wrap = {"add": "uc_iadd", "mul": "uc_imul"}.get(st.rop) if st.acc.dtype == dtypes.i32 else None
        out.append(f"{ind}{nm} = {wrap}({nm}, {v});" if wrap else f"{ind}{_emit_accum(nm, v, st.rop, st.acc.dtype)}")
      elif isinstance(st, LoopStmt) and st.scope is ExecScope.SIMD:
        out += self.simd(st, ind, declared, in_thread)
      elif isinstance(st, LoopStmt):
        r = self.name(st.range_uop)
        if st.scope is ExecScope.BLOCK_X:
          out.append(f"{ind}const int {r} = blockIdx.x;")
          out += self.emit(st.body, ind, declared, in_thread)
          continue
        if st.scope is ExecScope.THREAD_Y:            # warp_row: this warp's row within the block
          self.warp_rows = True
          out.append(f"{ind}const int {r} = threadIdx.x >> 5;")
          out += self.emit(st.body, ind, declared, in_thread)
          continue
        if st.scope is ExecScope.WARP:
          out.append(f"{ind}for (int {r} = threadIdx.x & 31; {r} < {st.bound}; {r} += 32) {{")
          out += self.emit(st.body, ind + "  ", set(declared), True) + [f"{ind}}}"]
          continue
        if st.scope is ExecScope.THREAD_X and st.bound == self.block:
          out.append(f"{ind}{{ const int {r} = threadIdx.x;")
        elif st.scope is ExecScope.THREAD_X:
          out.append(f"{ind}for (int {r} = threadIdx.x; {r} < {st.bound}; {r} += {self.block}) {{")
        else:
          if st.scope is ExecScope.UNROLL:
            out.append(f"{ind}#pragma unroll")
          out.append(f"{ind}for (int {r} = 0; {r} < {st.bound}; {r}++) {{")
        out += self.emit(st.body, ind + "  ", set(declared), in_thread or st.scope is ExecScope.THREAD_X) + [f"{ind}}}"]
      else:
        raise CompileError(f"cannot render {type(st).__name__} for CUDA")
    return out

  def simd(self, st: LoopStmt, ind: str, declared: set[UOp], in_thread: bool, prelude: tuple = ()) -> list[str]:
    """A loop over V vector lanes (opt_gpu._map_vec, _row).  A load or store of the loop's body at rest + lane, rest
    a multiple of V, becomes 16- or 8-byte vector accesses into a register array outside the loop -- loads before
    it, stores after it -- and the unrolled loop reads and writes the array's elements.  Other accesses stay scalar."""
    V, r = st.bound, self.name(st.range_uop)
    red = [i for i, x in enumerate(st.body) if isinstance(x, ReduceStmt)]
    if len(red) == 1 and self._serial_reduce(st.body[red[0]]):
      return self._simd_reduce(st, red[0], ind, declared, in_thread)
    pre, post, inner, body = [], [], {}, []
    for x in st.body:
      if (isinstance(x, IfStmt) and len(x.body) == 1 and isinstance(x.body[0], StoreStmt)
          and (vs := self._guarded_vec_store(x, st.range_uop, V, ind, declared, in_thread)) is not None):
        # a store under a condition the lanes share (a row bound): the lanes fill the array, one guarded vector
        # store after the loop (the bf16 copy beside a column sum: 2-byte stores before)
        p_, arr, post_ = vs
        pre += p_
        post += post_
        inner[id(x)] = f"{arr}[{r}] = {{val}};"
        body.append(x)
        continue
      rest = vec_rest(x.idx, st.range_uop, V) if isinstance(x, (LoadStmt, StoreStmt)) else None
      dt = x.alloc.dtype if rest is not None else None
      nbytes = min(16, V * dt.itemsize) if dt is not None else 0
      if rest is None or nbytes not in (8, 16) or (V * dt.itemsize) % nbytes or (isinstance(x, LoadStmt) and x.out in declared):
        body.append(x)
        continue
      pre += self.emit(expr_stmts([rest], self.params), ind, declared, in_thread)
      arr, ct, step, vt = f"uc_vec{next(self.ctr)}", _ctype(dt), nbytes // dt.itemsize, "uint4" if nbytes == 16 else "uint2"
      pre.append(f"{ind}__align__(16) {ct} {arr}[{V}];")
      chunks = [(f"*({vt} *)&{arr}[{c}]", f"*({vt} *)&{self.buf[x.alloc.id]}[{self.ref(rest)} + {c}]") for c in range(0, V, step)]
      if isinstance(x, LoadStmt):
        pre += [f"{ind}{a} = {b};" for a, b in chunks]
        inner[id(x)] = f"const {_ctype(x.out.dtype)} {self.name(x.out)} = {arr}[{r}];"
      else:
        inner[id(x)] = f"{arr}[{r}] = {{val}};"
        post += [f"{ind}{b} = {a};" for a, b in chunks]
      body.append(x)
    lines = [f"{ind}  {p}" for p in prelude]
    sub = set(declared)
    for x in body:                      # (by id: statements that hold lists are not hashable)
      if id(x) in inner and isinstance(x, LoadStmt):
        sub.add(x.out)
        lines.append(f"{ind}  {inner[id(x)]}")
      elif id(x) in inner:
        lines.append(f"{ind}  " + inner[id(x)].replace("{val}", self.ref((x.body[0] if isinstance(x, IfStmt) else x).val)))
      else:
        lines += self.emit([x], ind + "  ", sub, in_thread)
    return pre + [f"{ind}#pragma unroll", f"{ind}for (int {r} = 0; {r} < {V}; {r}++) {{"] + lines + [f"{ind}}}"] + post

  def _guarded_vec_store(self, x: IfStmt, lane: UOp, V: int, ind: str, declared: set[UOp], in_thread: bool):
    """(pre lines, array, post lines) for IfStmt(cond, [store]) in a lane loop, when cond does not vary with the
    lane (no lane range, no per-lane accumulator in it) and the store is at rest + lane; else None."""
    st = x.body[0]
    if any(u is lane or u.op is Ops.ACC for u in x.cond.toposort()):
      return None
    rest, dt = vec_rest(st.idx, lane, V), st.alloc.dtype
    nbytes = min(16, V * dt.itemsize)
    if rest is None or nbytes not in (8, 16) or (V * dt.itemsize) % nbytes:
      return None
    pre = self.emit(expr_stmts([rest, x.cond], self.params), ind, declared, in_thread)
    arr, ct, step, vt = f"uc_vec{next(self.ctr)}", _ctype(dt), nbytes // dt.itemsize, "uint4" if nbytes == 16 else "uint2"
    pre.append(f"{ind}__align__(16) {ct} {arr}[{V}];")
    post = [f"{ind}if ({self.ref(x.cond)}) {{"] + [
      f"{ind}  *({vt} *)&{self.buf[st.alloc.id]}[{self.ref(rest)} + {c}] = *({vt} *)&{arr}[{c}];" for c in range(0, V, step)] + [f"{ind}}}"]
    return pre, arr, post

  @staticmethod
  def _serial_reduce(rs: ReduceStmt) -> bool:
    """A reduction whose body is lane-local statements and then one serial loop (opt_gpu._split's slices)."""
    *head, loop = rs.body or [None]
    return (isinstance(loop, LoopStmt) and loop.scope in (ExecScope.SERIAL, ExecScope.UNROLL)
            and all(isinstance(x, (LoadStmt, ComputeStmt)) for x in head))

  def _simd_reduce(self, st: LoopStmt, i: int, ind: str, declared: set[UOp], in_thread: bool) -> list[str]:
    """Lanes around a serial reduction, interchanged: one accumulator per lane, the serial loop outside and the
    lanes inside it -- so every step of the loop reads the V lanes' operands as one vector -- then a lane loop for
    what follows the reduction (its epilogue, the store).  Each lane adds its terms in the same order as before."""
    V, r, rs = st.bound, self.name(st.range_uop), st.body[i]
    *head, loop = rs.body
    before, after = st.body[:i], st.body[i + 1:]
    arr, ct = f"uc_acc{next(self.ctr)}", _ctype(rs.out.dtype)
    out = [f"{ind}{ct} {arr}[{V}];", f"{ind}#pragma unroll",
           f"{ind}for (int {r} = 0; {r} < {V}; {r}++) {arr}[{r}] = {self.ref(rs.init)};"]
    lr = self.name(loop.range_uop)
    out.append(f"{ind}#pragma unroll" if loop.scope is ExecScope.UNROLL else f"{ind}#pragma unroll 4             // loads of 4 steps in flight")
    out.append(f"{ind}for (int {lr} = 0; {lr} < {loop.bound}; {lr}++) {{")
    self.lane_acc[rs.out] = f"{arr}[{r}]"
    out += self.simd(LoopStmt(st.range_uop, V, ExecScope.SIMD, before + head + loop.body), ind + "  ", set(declared), in_thread)
    del self.lane_acc[rs.out]
    out.append(f"{ind}}}")
    bind = f"const {ct} {self.name(rs.out)} = {arr}[{r}];"
    return out + self.simd(LoopStmt(st.range_uop, V, ExecScope.SIMD, before + after), ind, declared, in_thread, (bind,))

  # -- pieces shared by the tiled kernels ------------------------------------------------------------------------
  def bind(self, **names: UOp) -> None:
    self.names.update({u: nm for nm, u in names.items()})

  def value(self, e: UOp, params, ind: str, dst: str) -> str:
    """Evaluate expression `e` and assign it to `dst`."""
    return "\n".join(self.emit(expr_stmts([e], params), ind, set(), True) + [f"{ind}{dst} = {self.ref(e)};"])

  def stage(self, params, e: UOp, ct: str, dst: str, slow: str, fast: str, lim: str, ns: int, nf: int) -> str:
    """Cooperative tile load, global -> shared: the threads walk the tile along `fast`, so a warp reads
    consecutive addresses.  Outside the tensor the tile is 0.  `slow`/`fast` define C variables from i and j."""
    return f"""\
    for (int e = threadIdx.x; e < {ns * nf}; e += {self.block}) {{
      const int i = e / {nf}, j = e % {nf};
      {slow} {fast}
      {ct} x = 0;
      if ({lim}) {{
{self.value(e, params, "        ", "x")}
      }}
      {dst} = x;
    }}"""


def _store(em: _Emitter, p, params, ind: str) -> str:
  """The epilogue: p.alloc[p.idx] = p.val, with the finished accumulator bound to `acc`."""
  return "\n".join(em.emit(expr_stmts([p.idx, p.val], params) + [StoreStmt(p.alloc, p.idx, p.val)], ind, set(), True))


def _gemm_pipe(em: _Emitter, p: GemmPlan, params) -> str:
  """Tensor-core GEMM whose operands are half buffers read with affine strides (GemmPlan.direct): tiles are copied
  with cp.async, 16 bytes per instruction, into two stages, so the copy of step k+1 overlaps the mma of step k.
  An operand contiguous along k is stored [x][k] and read with ldmatrix; one contiguous along m or n is stored
  [k][x] and read with ldmatrix.trans, which yields the same fragments: no transpose through registers."""
  KT, nk, wn = p.KT, p.K // p.KT, p.NT // 32

  def side(d, name, X0, XT):
    pid, c0, cb, cx, ck = d
    kfast = ck == 1
    pitch = KT + 8 if kfast else XT + 8
    size = XT * pitch if kfast else KT * pitch
    buf = em.buf[pid]
    base = f"(const unsigned short *){buf} + {c0}ll + {cb}ll * vb + {cx}ll * {X0}"
    if kfast:                                    # XT rows of KT halves: KT / 8 chunks per row
      per = KT // 8
      copy = f"""    {_chunks(XT * per, em.block)}
      const int r = c / {per}, q = c % {per} * 8;
      uc_cp16(S{name}[ST] + r * {pitch} + q, g{name} + {cx}ll * r + (K0) + q);
    }}"""
    else:                                        # KT rows of XT halves
      per = XT // 8
      copy = f"""    {_chunks(KT * per, em.block)}
      const int r = c / {per}, q = c % {per} * 8;
      uc_cp16(S{name}[ST] + r * {pitch} + q, g{name} + {ck}ll * ((K0) + r) + q);
    }}"""
    return kfast, pitch, size, f"  const unsigned short *g{name} = {base};", copy

  ak, ap, asz, abase, acopy = side(p.direct[0], "A", "m0", p.MT)
  bk, bp, bsz, bbase, bcopy = side(p.direct[1], "B", "n0", p.NT)
  issue = lambda st, k0: (acopy + "\n" + bcopy).replace("ST", st).replace("K0", k0)
  la = (f"uc_load_a(a[i], SA[st] + (wm + i * 16) * {ap} + kk, {ap}, lane)" if ak else
        f"uc_load_at(a[i], SA[st] + kk * {ap} + wm + i * 16, {ap}, lane)")
  lb = (f"uc_load_b(b[j], SB[st] + (wnn + j * 8) * {bp} + kk, {bp}, lane)" if bk else
        f"uc_load_bt(b[j], SB[st] + kk * {bp} + wnn + j * 8, {bp}, lane)")
  return f"""  __shared__ __align__(16) unsigned short SA[2][{asz}], SB[2][{bsz}];
  const int gm = {p.M // p.MT}, gn = {p.N // p.NT}, blk = blockIdx.x;
  const int vb = blk / (gm * gn), m0 = blk / gn % gm * {p.MT}, n0 = blk % gn * {p.NT};
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int wm = warp / {wn} * 64, wnn = warp % {wn} * 32;
{abase}
{bbase}
  float c[4][4][4];
  #pragma unroll
  for (int i = 0; i < 64; i++) c[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
{issue("0", "0")}
  uc_cp_commit();
  for (int kt = 0; kt < {nk}; kt++) {{
    const int st = kt & 1;
    if (kt + 1 < {nk}) {{
{issue("st ^ 1", f"(kt + 1) * {KT}")}
      uc_cp_commit();
      uc_cp_wait<1>();
    }} else {{
      uc_cp_wait<0>();
    }}
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < {KT}; kk += 16) {{
      unsigned a[4][4], b[4][2];
      #pragma unroll
      for (int i = 0; i < 4; i++) {la};
      #pragma unroll
      for (int j = 0; j < 4; j++) {lb};
      #pragma unroll
      for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) uc_mma_{p.half}(c[i][j], a[i], b[j]);
    }}
    __syncthreads();
  }}
  #pragma unroll
  for (int i = 0; i < 4; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      #pragma unroll
      for (int r = 0; r < 4; r++) {{
        const int vm = m0 + wm + i * 16 + g + 8 * (r >> 1), vn = n0 + wnn + j * 8 + 2 * t + (r & 1);
        const float acc = c[i][j][r];
{_store(em, p, params, "        ")}
      }}
"""


def _gemm_tma(em: _Emitter, p: GemmPlan, params) -> str:
  """Hopper GEMM.  Persistent: each block walks tiles blockIdx.x, + gridDim.x, ...  Warp-specialized: warpgroup 0
  (one thread) copies operand tiles with TMA into a ring of `stages` 128-byte-swizzled buffers, signalling a `full`
  mbarrier per stage; warpgroups 1 and 2 each own 64 rows of the 128 x NT tile and run wgmma straight from shared
  memory, then free the stage through its `empty` mbarrier.  The copy engine fills the next tile's stages while
  the epilogue of this one runs.  Epilogue: 64-column chunks of the accumulators go through a shared f32 staging
  tile, so consecutive threads finish consecutive outputs along the output's contiguous axis (coalesced)."""
  MT, NT, KT, S = p.MT, p.NT, p.KT, p.stages
  asz, bsz = MT * KT * 2, NT * KT * 2
  groups = 2 if p.pingpong else MT // 64          # consumer warpgroups
  # registers: 65536 per SM = 512 per thread slot of a warpgroup, shared by the producer and the consumers
  preg, creg = (40, 232) if groups == 2 else (24, (512 - 24) // groups // 8 * 8)
  half = "bf16" if p.half == dtypes.bf16 else "f16"
  batched = [len(t.dims) == 3 for t in em.tmaps]

  cl = p.cluster > 1

  def loads(i, name, kfast, X, x0):
    base = f"sb + {0 if i == 0 else S * asz} + s * {X * KT * 2}"
    vb = ", vb" if batched[i] else ""
    tma = "uc_tma3" if batched[i] else "uc_tma2"
    if cl and p.share == "ab"[i]:     # shared by the pair: this block copies half of the tile into both blocks
      if kfast:                       # rows x0 + rank X/2 .. of 128 bytes (the map's box is X/2 rows)
        return f"{tma}_mc({base} + rank * {X // 2 * 128}, &tm{i}, kt * {KT}, {x0} + rank * {X // 2}{vb}, full, 3);"
      blk = [f"{tma}_mc({base} + {a * KT * 128}, &tm{i}, {x0} + {a * 64}, kt * {KT}{vb}, full, 3);" for a in range(X // 64)]
      return f"if (rank == 0) {{ {' '.join(blk[0::2])} }} else {{ {' '.join(blk[1::2])} }}"
    if kfast:
      return f"{tma}({base}, &tm{i}, kt * {KT}, {x0}{vb}, full);"
    return " ".join(f"{tma}({base} + {a * KT * 128}, &tm{i}, {x0} + {a * 64}, kt * {KT}{vb}, full);" for a in range(X // 64))

  # units: tiles, or with a cluster pairs of tiles (the pair's first tile, then the block's own by its rank)
  if cl and p.share == "b":
    tgrid, tile_of = "gm / 2 * gn", f"uc_tile(tile % (gm / 2 * gn), gm / 2, gn, {2 * MT}, {NT}, m0, n0); m0 += rank * {MT};"
  elif cl:
    tgrid, tile_of = "gm * (gn / 2)", f"uc_tile(tile % (gm * (gn / 2)), gm, gn / 2, {MT}, {2 * NT}, m0, n0); n0 += rank * {NT};"
  else:
    tgrid, tile_of = "gm * gn", f"uc_tile(tile % (gm * gn), gm, gn, {MT}, {NT}, m0, n0);"
  first, step = ("blockIdx.x >> 1", "(gridDim.x >> 1)") if cl else ("blockIdx.x", "gridDim.x")
  # a consumer warpgroup frees a stage: lane 0 of warp 0 in this block, of warp 1 in the other (off warp 0's path)
  free = lambda st: (f"if (tid == 0) uc_mb_arrive({st}); else if (tid == 32) uc_mb_arrive_peer({st}, rank ^ 1);" if cl
                     else f"if (tid == 0) uc_mb_arrive({st});")

  def desc(kfast, off):           # k-major: rows of 128 bytes, 8-row groups 1024 apart; k16 = +32 bytes
    return (f"uc_wdesc({off}, 16, 1024)", 32) if kfast else (f"uc_wdesc({off}, {KT * 128}, 1024)", 2048)
  ak, bk = p.direct[0][4] == 1, p.direct[1][4] == 1
  a_wg = "0" if p.pingpong else f"(wg - 1) * {64 * 128 if ak else KT * 128}"     # cooperative: this group's 64 rows
  da0, dast = desc(ak, f"sb + st * {asz} + {a_wg}")
  db0, dbst = desc(bk, f"sb + {S * asz} + st * {bsz}")
  bars, stg = S * (asz + bsz), S * (asz + bsz) + 1024      # staging: 1 KB aligned, as TMA's swizzle needs
  if p.m_fast:      # staging [r][c] with pitch 65: threads walk r (the contiguous output axis), conflict-free
    put = "stg[r * 65 + c] = d[i]; stg[r * 65 + c + 1] = d[i + 1];"
    walk = "const int r = tid & 63, c = (tid >> 6) + 2 * e; const float acc = stg[r * 65 + c];"
  else:             # pitch 72: float2 writes; threads walk c
    put = "*(float2 *)&stg[r * 72 + c] = make_float2(d[i], d[i + 1]);"
    walk = "const int c = tid & 63, r = (tid >> 6) + 2 * e; const float acc = stg[r * 72 + c];"
  return f"""  extern __shared__ __align__(1024) unsigned char uc_smem_raw[];
  unsigned char *smem = (unsigned char *)(((unsigned long long)uc_smem_raw + 1023) & ~1023ull);
  const unsigned sb = (unsigned)__cvta_generic_to_shared(smem);
  const unsigned FULL = sb + {bars}, EMPTY = FULL + {8 * S};
  const int gm = {p.M // MT}, gn = {p.N // NT}, nunits = {p.B} * {tgrid} * {p.splits}, nk = {p.K // KT};
  const int wg = threadIdx.x >> 7, tid = threadIdx.x & 127;
  {"const unsigned rank = uc_cluster_rank();       // this block's half of the pair" if cl else ""}
  if (threadIdx.x == 0) {{
    for (int s = 0; s < {S}; s++) {{ uc_mb_init(FULL + 8 * s, 1); uc_mb_init(EMPTY + 8 * s, {1 if p.pingpong else groups * p.cluster}); }}
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }}
  {"uc_cluster_sync();                             // both blocks' mbarriers are ready" if cl else "__syncthreads();"}
  if (wg == 0) {{                                // producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 {preg};");
    if (tid == 0) {{
      int it = 0;
      for (int u = {first}; u < nunits; u += {step}) {{
        const int tile = u / {p.splits}, vs = u % {p.splits}, vb = tile / ({tgrid}); int m0, n0;
        {tile_of}
        for (int kt = vs * nk / {p.splits}; kt < (vs + 1) * nk / {p.splits}; kt++, it++) {{
          const int s = it % {S};
          if (it >= {S}) uc_mb_wait(EMPTY + 8 * s, (it / {S} - 1) & 1);
          const unsigned full = FULL + 8 * s;
          uc_mb_expect(full, {asz + bsz});
          {loads(0, "A", ak, MT, "m0")}
          {loads(1, "B", bk, NT, "n0")}
        }}
      }}
      {f"// the pair's consumers arrive on these stages' empty barriers from both blocks: exit only after the last arrivals{chr(10)}      for (int j = it; j < it + {S}; j++) if (j >= {S}) uc_mb_wait(EMPTY + 8 * (j % {S}), (j / {S} - 1) & 1);" if cl else ""}
    }}
    return;
  }}
  asm volatile("setmaxnreg.inc.sync.aligned.u32 {creg};");
  float *stg = (float *)(smem + {stg} + (wg - 1) * {64 * 72 * 4});
  int it = 0, j = 0;
  for (int u = {first}; u < nunits; u += {step}, j++) {{
    const int tile = u / {p.splits}, vs = u % {p.splits}, vb = tile / ({tgrid}); int m0, n0;
    const int kb = vs * nk / {p.splits}, ke = (vs + 1) * nk / {p.splits};
    {"if ((j & 1) != wg - 1) { it += ke - kb; continue; }   // ping-pong: the other group's unit" if p.pingpong else ""}
    {_PINGPONG_WAIT if p.pingpong else ""}
    {tile_of}
    float d[{NT // 2}];
    #pragma unroll
    for (int i = 0; i < {NT // 2}; i++) d[i] = 0.0f;
{_promoted_mainloop(p, S, KT, NT, half, ak, bk, da0, dast, db0, dbst) if p.promote else ""}
    for (int kt = kb; kt < ke && {"false" if p.promote else "true"}; kt++, it++) {{
      const int st = it % {S};
      uc_mb_wait(FULL + 8 * st, (it / {S}) & 1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < {KT // 16}; kk++) {{
        const uc_u64 da = {da0} + (uc_u64)(kk * {dast} >> 4), db = {db0} + (uc_u64)(kk * {dbst} >> 4);
        {_wgmma(NT, half, 0 if ak else 1, 0 if bk else 1)}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (kt > kb) {{ {free(f"EMPTY + 8 * ((it - 1) % {S})")} }}
    }}
    {"" if p.promote else 'asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");'}
    {"" if p.promote else free(f"EMPTY + 8 * ((it - 1) % {S})")}
    {_PINGPONG_DONE if p.pingpong else ""}
    const int warp = tid >> 5, g = (tid & 31) >> 2, t = tid & 3;
{"" if os.environ.get("UC_GEMM_NO_EPI") == "1" else _tma_epilogue(em, p, params) if p.store_tma else _staged_epilogue(em, p, params, put, walk)}
  }}
{"  if (tid == 0) asm volatile(\"cp.async.bulk.wait_group 0;\" ::: \"memory\");" if p.store_tma else ""}
"""


def _promoted_mainloop(p: GemmPlan, S, KT, NT, half, ak, bk, da0, dast, db0, dbst) -> str:
  """Two-level accumulation (an f32 GEMM on bf16 terms): the tensor cores add each MMA's products into their f32
  accumulator with truncation, a bias of up to 2^-23 of the running sum per MMA, which over K'/16 MMAs grows past
  f32's own error.  Here each k-tile's 4 MMAs start from zero (scale-d 0) and their sum is added into acc2 by
  ordinary round-to-nearest FADDs, so truncation only ever spans one k-tile."""
  fence = "asm volatile(\"\" : " + ", ".join(f'"+f"(d[{i}])' for i in range(NT // 2)) + ");"
  return f"""    float acc2[{NT // 2}];
    #pragma unroll
    for (int i = 0; i < {NT // 2}; i++) acc2[i] = 0.0f;
    for (int kt = kb; kt < ke; kt++, it++) {{
      const int st = it % {S};
      uc_mb_wait(FULL + 8 * st, (it / {S}) & 1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < {KT // 16}; kk++) {{
        const uc_u64 da = {da0} + (uc_u64)(kk * {dast} >> 4), db = {db0} + (uc_u64)(kk * {dbst} >> 4);
        {_wgmma(NT, half, 0 if ak else 1, 0 if bk else 1, "kk")}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      {fence}
      if (tid == 0) uc_mb_arrive(EMPTY + 8 * st);
      #pragma unroll
      for (int i = 0; i < {NT // 2}; i++) acc2[i] += d[i];
    }}
    #pragma unroll
    for (int i = 0; i < {NT // 2}; i++) d[i] = acc2[i];"""


# Ping-pong: the groups' mainloops run strictly in turn (named barriers 3: group 1 done, 4: group 2 done).  Besides
# keeping the tensor cores to one group while the other runs its epilogue, this is what makes the shared ring safe:
# a group's first FULL wait is then at most one phase ahead of the barrier, which mbarrier parity can tell apart
# (unordered, group 2 would wait a whole tile ahead and could mistake an earlier phase for its own).
_PINGPONG_WAIT = 'if (j > 0) asm volatile("bar.sync %0, 256;" :: "r"(wg == 1 ? 4 : 3) : "memory");'
_PINGPONG_DONE = 'asm volatile("bar.arrive %0, 256;" :: "r"(wg == 1 ? 3 : 4) : "memory");'


# the scalar staged epilogue (an m-contiguous output): outputs a thread has in flight.  With 4, an accumulated f32
# weight gradient (out = old + acc) left lm_head's dW at 1985 us, 16: 1888 (bf16 out, nothing loaded: 1607)
GEMM_EPI_UNROLL = int(os.environ.get("UC_GEMM_EPI_UNROLL", "16"))



GEMM_EPI_VEC = os.environ.get("UC_GEMM_EPI_VEC", "1") != "0"
GEMM_EPI_VEC_M = os.environ.get("UC_GEMM_EPI_VEC_M", "1") != "0"     # also outputs contiguous along m (weight grads)


def _staged_vec_store(em: _Emitter, p: GemmPlan, params, ind: str) -> str | None:
  """The staged epilogue's store for 4 consecutive elements of the output's fast axis at once: vn = 4 vq + lane, or
  vm = 4 vq + lane when the output is contiguous along m (weight gradients), the lane loop rendered by
  _Emitter.simd, so the output and every load at rest + lane (an accumulated gradient's old value) move 16 bytes
  per instruction.  The accumulator of lane ul is uc_a[ul].  None unless the output index is rest + lane.
  m-fast, H100 training: qkv dW (M 2304, N 768, K 16384) 100.9 -> 95.6 us, attn proj 39.3 -> 38.3.

  H100, an accumulated f32 weight gradient: lm_head's dW (M 50304, N 768, K 16384) 1871 -> 1678 us (cuBLAS with
  beta = 1: 1722; a bf16 output, nothing loaded: 1588), qkv's (M 2304) 106 -> 96 us (cuBLAS 96)."""
  from uc.opt_gpu import _add, _mul, _range, _subst
  ax, n_ax = (p.vm, p.M) if p.m_fast else (p.vn, p.N)       # m_fast: 4 consecutive rows (the output's fast axis)
  if not GEMM_EPI_VEC or n_ax % 4 or (p.m_fast and not GEMM_EPI_VEC_M):
    return None
  vq, vl = _range(n_ax // 4, ExecScope.SERIAL), _range(4, ExecScope.SIMD)
  v4 = _add(_mul(vq, 4), vl)
  idx, val = _subst(p.idx, {ax: v4}), _subst(p.val, {ax: v4})
  if vec_rest(idx, vl, 4) is None:
    return None
  em.bind(vq=vq, ul=vl)
  em.names[p.acc] = "uc_a[ul]"
  body = expr_stmts([idx, val], params) + [StoreStmt(p.alloc, idx, val)]
  try:
    return "\n".join(em.emit([LoopStmt(vl, 4, ExecScope.SIMD, body)], ind, set(), True))
  finally:
    em.names[p.acc] = "acc"


def _staged_epilogue(em: _Emitter, p: GemmPlan, params, put: str, walk: str) -> str:
  mo = "0" if p.pingpong else "(wg - 1) * 64"
  if p.m_fast and (vec := _staged_vec_store(em, p, params, "        ")) is not None:
    # staging transposed, [c][r] with pitch 68 floats: the fragment writes hit banks 8t + g (conflict-free), and
    # 16 threads a column read 4 consecutive rows each as one float4 -- the rows the output holds contiguously
    return f"""    #pragma unroll
    for (int cc = 0; cc < {p.NT // 64}; cc++) {{
      asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
      #pragma unroll
      for (int j = 0; j < 32; j += 2) {{
        const int i = cc * 32 + j, r = warp * 16 + g + 8 * ((j >> 1) & 1), c = (j >> 2) * 8 + 2 * t;
        stg[c * 68 + r] = d[i]; stg[(c + 1) * 68 + r] = d[i + 1];
      }}
      asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
      #pragma unroll
      for (int e = 0; e < 8; e++) {{
        const int r = (tid & 15) * 4, c = (tid >> 4) + 8 * e;
        const float4 a4 = *(const float4 *)&stg[c * 68 + r];
        const float uc_a[4] = {{a4.x, a4.y, a4.z, a4.w}};
        const int vq = (m0 + {mo} + r) >> 2, vn = n0 + cc * 64 + c;
{vec}
      }}
    }}"""
  if not p.m_fast and (vec := _staged_vec_store(em, p, params, "        ")) is not None:
    # 16 threads a row, 4 columns each (pitch 72 floats: the float4 reads are 16-byte aligned, a quarter warp a row)
    return f"""    #pragma unroll
    for (int cc = 0; cc < {p.NT // 64}; cc++) {{
      asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
      #pragma unroll
      for (int j = 0; j < 32; j += 2) {{
        const int i = cc * 32 + j, r = warp * 16 + g + 8 * ((j >> 1) & 1), c = (j >> 2) * 8 + 2 * t;
        {put}
      }}
      asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
      #pragma unroll
      for (int e = 0; e < 8; e++) {{
        const int c = (tid & 15) * 4, r = (tid >> 4) + 8 * e;
        const float4 a4 = *(const float4 *)&stg[r * 72 + c];
        const float uc_a[4] = {{a4.x, a4.y, a4.z, a4.w}};
        const int vm = m0 + {mo} + r, vq = (n0 + cc * 64 + c) >> 2;
{vec}
      }}
    }}"""
  return f"""    #pragma unroll
    for (int cc = 0; cc < {p.NT // 64}; cc++) {{
      asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
      #pragma unroll
      for (int j = 0; j < 32; j += 2) {{
        const int i = cc * 32 + j, r = warp * 16 + g + 8 * ((j >> 1) & 1), c = (j >> 2) * 8 + 2 * t;
        {put}
      }}
      asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
      #pragma unroll {GEMM_EPI_UNROLL}
      for (int e = 0; e < 32; e++) {{
        {walk}
        const int vm = m0 + {mo} + r, vn = n0 + cc * 64 + c;
{_store(em, p, params, "        ")}
      }}
    }}"""


STMATRIX_EPILOGUE = os.environ.get("UC_GEMM_STMATRIX", "1") != "0"


def _tma_epilogue(em: _Emitter, p: GemmPlan, params) -> str:
  """Each thread finishes its own accumulators in registers (the epilogue's loads hit L1/L2), rounds them to the
  output's half type and writes them into a 128-byte-swizzled staging tile, 64 x 64 per box; one thread then
  issues TMA stores, which drain while the next tile's mainloop runs.

  The consumer warpgroups' tensor cores sit idle during it, so it is short: for a value that ends in a cast from
  f32 to a half type, pairs of values are rounded by one cvt and each warp writes a 16 x 16 block of its rows with
  one stmatrix (about a third of the instructions of one 32-bit store per pair).  Either way the bits written are
  those of uc_f32_to_bf16 / uc_f32_to_f16."""
  mo = "0" if p.pingpong else "(wg - 1) * 64"
  batched = len(em.tmaps[2].dims) == 3
  store = (f"uc_tma_store3(&tm2, n0 + b * 64, m0 + {mo}, vb, src + b * 8192);" if batched else
           f"uc_tma_store2(&tm2, n0 + b * 64, m0 + {mo}, src + b * 8192);")
  # timing experiments only (results invalid): UC_GEMM_EPI_SKIP=rwait,stg,fence,store (any subset)
  skip = set(os.environ.get("UC_GEMM_EPI_SKIP", "").split(","))
  rwait = "" if "rwait" in skip else 'if (tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");'
  fence = "" if "fence" in skip else 'asm volatile("fence.proxy.async.shared::cta;" ::: "memory");'
  if "store" in skip:
    store = ""
  if "stg" in skip:
    stage = ""
  elif (STMATRIX_EPILOGUE and p.val.op is Ops.CAST and p.val.src[0].dtype == dtypes.f32
        and p.val.dtype in (dtypes.bf16, dtypes.f16)):
    inner = p.val.src[0]
    body = "\n".join(em.emit(expr_stmts([inner], params), "            ", set(), True))
    cvt = "uc_cvt2_bf16" if p.val.dtype == dtypes.bf16 else "uc_cvt2_f16"
    stage = f"""    {{
    const unsigned ost_s = (unsigned)__cvta_generic_to_shared(ost);
    const int lane = tid & 31;
    #pragma unroll
    for (int j = 0; j < {p.NT // 8}; j += 2) {{       // n8 blocks j, j + 1 of the warp's 16 rows: four 8 x 8 matrices
      unsigned q[4];
      #pragma unroll
      for (int e = 0; e < 4; e++) {{               // matrix e: n8 block j + e / 2, rows 8 (e % 2) .. + 7
        const int i = 4 * (j + (e >> 1)) + 2 * (e & 1);
        const int c = (i >> 2) * 8 + 2 * t, r = warp * 16 + g + 8 * ((i >> 1) & 1);
        float f[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {{
          const int vm = m0 + {mo} + r, vn = n0 + c + h;
          const float acc = d[i + h];
{body}
          f[h] = {em.ref(inner)};
        }}
        q[e] = {cvt}(f[0], f[1]);
      }}
      // lane l: row l % 8 of matrix l / 8
      const int mi = lane >> 3, rr = warp * 16 + 8 * (mi & 1) + (lane & 7), cc = (j + (mi >> 1)) * 8;
      uc_stmatrix4(ost_s + (cc >> 6) * 8192 + rr * 128 + ((((cc & 63) >> 3) ^ (rr & 7)) << 4), q);
    }}
    }}"""
  else:
    body = "\n".join(em.emit(expr_stmts([p.val], params), "          ", set(), True))
    stage = f"""    #pragma unroll
    for (int i = 0; i < {p.NT // 2}; i += 2) {{
      const int c = (i >> 2) * 8 + 2 * t, r = warp * 16 + g + 8 * ((i >> 1) & 1);
      unsigned short hv[2];
      #pragma unroll
      for (int h = 0; h < 2; h++) {{
        const int vm = m0 + {mo} + r, vn = n0 + c + h;
        const float acc = d[i + h];
{body}
        hv[h] = {em.ref(p.val)};
      }}
      *(unsigned *)(ost + (c >> 6) * 8192 + r * 128 + ((((c & 63) >> 3) ^ (r & 7)) << 4) + (c & 7) * 2) = uc_pack(hv[0], hv[1]);
    }}"""
  return f"""    unsigned char *ost = smem + {p.stages * (p.MT + p.NT) * p.KT * 2 + 1024} + (wg - 1) * {64 * p.NT * 2};
    {rwait}
    asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
{stage}
    {fence}
    asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
    if (tid == 0) {{
      const unsigned src = (unsigned)__cvta_generic_to_shared(ost);
      #pragma unroll
      for (int b = 0; b < {p.NT // 64}; b++) {store}
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }}"""


def _gemm(em: _Emitter, p: GemmPlan, params) -> str:
  em.bind(vb=p.vb, vm=p.vm, vn=p.vn, vk=p.vk, acc=p.acc)
  if p.vs is not None:
    em.bind(vs=p.vs)
  if p.tma:
    return _gemm_tma(em, p, params)
  if p.direct is not None:
    return _gemm_pipe(em, p, params)
  ct = "unsigned short" if p.half else "float"
  pad = 8 if p.half else 0                       # tiles are [x][k]; 64 halves is exactly one row of the 32 banks: skew it
  tc = p.half is not None
  a_dst, b_dst = (f"SA[ml * {p.KT + pad} + kl]", f"SB[nl * {p.KT + pad} + kl]") if tc else (f"SA[kl * {p.MT} + ml]", f"SB[kl * {p.NT} + nl]")

  def load(e, fast_k, x, X, XT, dst):
    k, o = "const int kl = {0}, vk = k0 + {0};", f"const int {x}l = {{0}}, v{x} = {x}0 + {{0}};"
    slow, fast = (o.format("i"), k.format("j")) if fast_k else (k.format("i"), o.format("j"))
    return em.stage(params, e, ct, dst, slow, fast, f"v{x} < {X} && vk < {p.K}", *((XT, p.KT) if fast_k else (p.KT, XT)))

  head = f"""\
  __shared__ __align__(16) {ct} SA[{p.MT * (p.KT + pad)}], SB[{p.NT * (p.KT + pad)}];
  const int gm = {-(-p.M // p.MT)}, gn = {-(-p.N // p.NT)}, blk = blockIdx.x;
  const int vb = blk / (gm * gn), m0 = blk / gn % gm * {p.MT}, n0 = blk % gn * {p.NT};
"""
  tile = f"""\
  for (int k0 = 0; k0 < {p.K}; k0 += {p.KT}) {{
{load(p.a, p.a_fast_k, "m", p.M, p.MT, a_dst)}
{load(p.b, p.b_fast_k, "n", p.N, p.NT, b_dst)}
    __syncthreads();
"""
  if not tc:                                     # every thread owns an 8x8 register tile
    cols = p.NT // 8
    return head + f"""\
  const int mi = threadIdx.x / {cols} * 8, ni = threadIdx.x % {cols} * 8;
  float c[8][8];
  #pragma unroll
  for (int i = 0; i < 8; i++)
    #pragma unroll
    for (int j = 0; j < 8; j++) c[i][j] = 0.0f;
{tile}    for (int kl = 0; kl < {p.KT}; kl++) {{
      const float4 a0 = *(const float4 *)&SA[kl * {p.MT} + mi], a1 = *(const float4 *)&SA[kl * {p.MT} + mi + 4];
      const float4 b0 = *(const float4 *)&SB[kl * {p.NT} + ni], b1 = *(const float4 *)&SB[kl * {p.NT} + ni + 4];
      const float a[8] = {{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}};
      const float b[8] = {{b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w}};
      #pragma unroll
      for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) c[i][j] += a[i] * b[j];
    }}
    __syncthreads();
  }}
  #pragma unroll
  for (int i = 0; i < 8; i++)
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      const int vm = m0 + mi + i, vn = n0 + ni + j;
      if (vm < {p.M} && vn < {p.N}) {{
        const float acc = c[i][j];
{_store(em, p, params, "        ")}
      }}
    }}
"""
  # tensor cores: a warp owns 64 x 32 outputs = 4 x 4 tiles of 16 x 8, and an mma consumes 16 of K
  wn, pitch, mma = p.NT // 32, p.KT + pad, f"uc_mma_{p.half}"
  return head + f"""\
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int wm = warp / {wn} * 64, wnn = warp % {wn} * 32;
  float c[4][4][4];
  #pragma unroll
  for (int i = 0; i < 64; i++) c[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
{tile}    #pragma unroll
    for (int kk = 0; kk < {p.KT}; kk += 16) {{
      unsigned a[4][4], b[4][2];
      #pragma unroll
      for (int i = 0; i < 4; i++) uc_load_a(a[i], SA + (wm + i * 16) * {pitch} + kk, {pitch}, lane);
      #pragma unroll
      for (int j = 0; j < 4; j++) uc_load_b(b[j], SB + (wnn + j * 8) * {pitch} + kk, {pitch}, lane);
      #pragma unroll
      for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {mma}(c[i][j], a[i], b[j]);
    }}
    __syncthreads();
  }}
  #pragma unroll
  for (int i = 0; i < 4; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      #pragma unroll
      for (int r = 0; r < 4; r++) {{
        const int vm = m0 + wm + i * 16 + g + 8 * (r >> 1), vn = n0 + wnn + j * 8 + 2 * t + (r & 1);
        if (vm < {p.M} && vn < {p.N}) {{
          const float acc = c[i][j][r];
{_store(em, p, params, "          ")}
        }}
      }}
"""


def _store_at(em: _Emitter, p, params, idx: UOp, ind: str) -> str:
  return "\n".join(em.emit(expr_stmts([idx, p.val], params) + [StoreStmt(p.alloc, idx, p.val)], ind, set(), True))


def _attention_pipe(em: _Emitter, p: AttentionPlan, params) -> str:
  """_attention with q, k, v read straight from half buffers (AttentionPlan.direct): the Q tile and two stages of
  K and V tiles are copied with cp.async, 16 bytes per instruction, so the copy of keys s0 + KT overlaps the mma
  of keys s0.  V stays [key][e] as in memory and P V reads it with ldmatrix.trans: no transpose in the copy."""
  lse = p.mode == "lse"
  KT, D, E = p.KT, p.D, p.E
  pd, pe, to_half = D + 8, E + 8, _FROM_F32[p.half]
  (qid, qb, qrs), (kid, kb, krs), (vid, vb, vrs) = p.direct
  bases = "\n".join(em.emit(expr_stmts([qb, kb] + ([] if lse else [vb]), params), "  ", set(), True))
  ptr = lambda pid, b: f"(const unsigned short *){em.buf[pid]} + (long long)({em.ref(b)})"
  copy = lambda dst, pitch, src, rs, rows, w, row0: f"""\
    {_chunks(rows * (w // 8), em.block)}
      const int r = c / {w // 8}, q = c % {w // 8} * 8;
      uc_cp16({dst} + r * {pitch} + q, {src} + {rs}ll * ({row0} + r) + q);
    }}"""
  issue = lambda st, s0: copy(f"SK[{st}]", pd, "gk", krs, KT, D, s0) + ("" if lse else "\n" + copy(f"SV[{st}]", pe, "gv", vrs, KT, E, s0))
  nkt = f"(t0 + {p.TQ} + {KT - 1}) / {KT}" if p.causal else str(p.S // KT)
  # causal: longest-first (LPT) -- blockIdx walks query blocks from the last (most keys) down, every head at once,
  # so the short blocks fill the tail instead of the long ones
  order = (f"const int gt = {p.T // p.TQ}, vg = blockIdx.x % {p.G}, t0 = (gt - 1 - blockIdx.x / {p.G}) * {p.TQ};"
           if p.causal else f"const int gt = {p.T // p.TQ}, vg = blockIdx.x / gt, t0 = blockIdx.x % gt * {p.TQ};")
  sv = "" if lse else f"\n  unsigned short (*SV)[{KT * pe}] = (unsigned short (*)[{KT * pe}])&SK[2][0];"
  R, WM = p.R, 16 * p.R              # a warp owns WM query rows: R tiles of 16, each K and V fragment feeds R mmas
  c2 = _const(dtypes.f32, p.D ** -0.5 * 1.4426950408889634)     # softmax scale x log2(e)
  pv = "" if lse else f"""\
    #pragma unroll
    for (int j = 0; j < {KT // 16}; j++) {{        // O += P V: two 16x8 C fragments of S are one 16x16 A fragment of P
      unsigned a[{R}][4], b[4];
      #pragma unroll
      for (int mt = 0; mt < {R}; mt++)
        #pragma unroll
        for (int r = 0; r < 4; r++) a[mt][r] = {to_half}x2(s[mt][2 * j + (r >> 1)][2 * (r & 1)], s[mt][2 * j + (r >> 1)][2 * (r & 1) + 1]);
      #pragma unroll
      for (int i = 0; i < {E // 8}; i += 2) {{          // columns i*8 .. i*8+15: one ldmatrix.x4.trans
        uc_load_bt4(b, SV[st] + j * 16 * {pe} + i * 8, {pe}, lane);
        #pragma unroll
        for (int mt = 0; mt < {R}; mt++) {{ uc_mma_{p.half}(Om[mt][i], a[mt], b); uc_mma_{p.half}(Om[mt][i + 1], a[mt], b + 2); }}
      }}
    }}
"""
  # the epilogues name one 16-row tile's O, m, l and row0: bind them to tile mt
  bind = (f"float (&O)[{E // 8}][4] = Om[mt]; " if not lse else "") + "float (&m)[2] = mm[mt], (&l)[2] = lm[mt]; const int row0 = row0w + 16 * mt;"
  return f"""\
  extern __shared__ __align__(16) unsigned char uc_smem_raw[];       // attention_fwd_smem() bytes
  unsigned short *SQ = (unsigned short *)uc_smem_raw;
  unsigned short (*SK)[{KT * pd}] = (unsigned short (*)[{KT * pd}])(SQ + {p.TQ * pd});{sv}
  {order}
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int row0w = t0 + warp * {WM} + g;        // tile mt: rows row0w + 16 mt and row0w + 16 mt + 8
{bases}
  const unsigned short *gq = {ptr(qid, qb)}, *gk = {ptr(kid, kb)}{"" if lse else f", *gv = {ptr(vid, vb)}"};
  float mm[{R}][2], lm[{R}][2], Om[{R}][{E // 8}][4];   // m: in log2 units
  unsigned qf[{R}][{D // 16}][4];
  #pragma unroll
  for (int mt = 0; mt < {R}; mt++) {{
    mm[mt][0] = mm[mt][1] = -INFINITY; lm[mt][0] = lm[mt][1] = 0.0f;
    #pragma unroll
    for (int i = 0; i < {E // 8 * 4}; i++) Om[mt][i >> 2][i & 3] = 0.0f;
  }}
{copy("SQ", pd, "gq", qrs, p.TQ, D, "t0")}
{issue("0", "0")}
  uc_cp_commit();
  const int nkt = {nkt};
  for (int kt = 0; kt < nkt; kt++) {{
    const int st = kt & 1, s0 = kt * {KT};
    if (kt + 1 < nkt) {{
{issue("st ^ 1", "s0 + " + str(KT))}
      uc_cp_commit();
      uc_cp_wait<1>();
    }} else {{
      uc_cp_wait<0>();
    }}
    __syncthreads();
    if (kt == 0) {{                              // this warp's query rows, as A fragments, for the whole loop
      #pragma unroll
      for (int mt = 0; mt < {R}; mt++)
        #pragma unroll
        for (int d = 0; d < {D // 16}; d++) uc_load_a(qf[mt][d], SQ + (warp * {WM} + mt * 16) * {pd} + d * 16, {pd}, lane);
    }}
    float s[{R}][{KT // 8}][4];                  // S = Q K^T / sqrt(d) * log2(e), then P
    #pragma unroll
    for (int i = 0; i < {R * KT // 2}; i++) s[i / {KT // 2}][(i >> 2) % {KT // 8}][i & 3] = 0.0f;
    #pragma unroll
    for (int d = 0; d < {D // 16}; d++) {{
      #pragma unroll
      for (int j = 0; j < {KT // 8}; j += 2) {{         // keys j*8 .. j*8+15: one ldmatrix.x4, two n8 blocks
        unsigned b[4];
        uc_load_b4(b, SK[st] + j * 8 * {pd} + d * 16, {pd}, lane);
        #pragma unroll
        for (int mt = 0; mt < {R}; mt++) {{ uc_mma_{p.half}(s[mt][j], qf[mt][d], b); uc_mma_{p.half}(s[mt][j + 1], qf[mt][d], b + 2); }}
      }}
    }}
    #pragma unroll
    for (int mt = 0; mt < {R}; mt++) {{
      const int row0 = row0w + 16 * mt;
      // S stays unscaled: the max is taken on raw scores and P = 2^(s c - m c) is one fma and one ex2
      float mx[2] = {{-INFINITY, -INFINITY}}, ms[2], sum[2] = {{0.0f, 0.0f}};
      // causal: mask only tiles whose last key lies past this tile's first query row (uniform within the warp)
      const bool diag = {f"s0 + {KT - 1} > t0 + warp * {WM} + 16 * mt" if p.causal else "false"};
      if (diag) {{                                // the tile straddles the diagonal: mask keys past each row
        #pragma unroll
        for (int i = 0; i < {KT // 2}; i++) {{
          const int r = (i >> 1) & 1, key = s0 + (i >> 2) * 8 + 2 * t + (i & 1);
          const float v = key <= row0 + 8 * r ? s[mt][i >> 2][i & 3] : -INFINITY;
          s[mt][i >> 2][i & 3] = v;
          mx[r] = fmaxf(mx[r], v);
        }}
      }} else {{
        #pragma unroll
        for (int i = 0; i < {KT // 2}; i++) mx[(i >> 1) & 1] = fmaxf(mx[(i >> 1) & 1], s[mt][i >> 2][i & 3]);
      }}
      #pragma unroll
      for (int r = 0; r < 2; r++) {{              // a row of S is spread over the 4 lanes that share g
        mx[r] = fmaxf(mx[r], uc_shfl(mx[r], 1));
        mx[r] = fmaxf(mx[r], uc_shfl(mx[r], 2));
        mx[r] = fmaxf(mm[mt][r], mx[r] * {c2});   // the running max, in log2 units
        ms[r] = mx[r] == -INFINITY ? 0.0f : mx[r];   // no key yet: 2^(-inf - 0) = 0, not 2^(-inf + inf)
      }}
      #pragma unroll
      for (int i = 0; i < {KT // 2}; i++) {{
        const int r = (i >> 1) & 1;
        const float v = uc_ex2(fmaf(s[mt][i >> 2][i & 3], {c2}, -ms[r]));
        s[mt][i >> 2][i & 3] = v;
        sum[r] += v;
      }}
      #pragma unroll
      for (int r = 0; r < 2; r++) {{
        sum[r] += uc_shfl(sum[r], 1);
        sum[r] += uc_shfl(sum[r], 2);
        const float scale = mx[r] == mm[mt][r] ? 1.0f : uc_ex2(mm[mt][r] - mx[r]);
        lm[mt][r] = lm[mt][r] * scale + sum[r];
        mm[mt][r] = mx[r];
        {"" if lse else f"#pragma unroll" + chr(10) + f"        for (int i = 0; i < {E // 8}; i++) {{ Om[mt][i][2 * r] *= scale; Om[mt][i][2 * r + 1] *= scale; }}"}
      }}
    }}
{pv}    __syncthreads();
  }}
  #pragma unroll
  for (int mt = 0; mt < {R}; mt++) {{
  {bind}
{_fwd_epilogue(em, p, params, E, log2=True)}  }}
"""


def _attention_wgmma(em: _Emitter, p: AttentionPlan, params) -> str:
  """The Hopper forward (FlashAttention-3's core, without warp specialization): each warpgroup owns 64 query rows.
  S = Q K^T is one chain of wgmma reading Q and K straight from shared memory; the online softmax runs on its
  accumulators; O += P V is a chain of wgmma with P in registers (a 64 x 16 slice of S's accumulator layout is the
  A-fragment layout) and V from shared memory as stored, [key][e] (MN-major: the instruction transposes).  With
  mma.sync every warp re-read the whole K and V tiles through ldmatrix; wgmma reads each once per warpgroup.

  Tiles are 64 halves wide (D = E = 64): one 128-byte row each, copied by cp.async in 16-byte chunks to the
  128-byte swizzle wgmma and TMA use (chunk c of row r at r * 128 + (c ^ r % 8) * 16), two stages deep.  Shared
  layout from a 1024-aligned base: Q (TQ rows), K[2], V[2] (KT rows each)."""
  lse = p.mode == "lse"
  KT, D, E, TQ = p.KT, p.D, p.E, p.TQ
  assert D == 64 and E == 64 and TQ % 64 == 0 and KT % 64 == 0
  nth, half = 2 * TQ, "bf16" if p.half == dtypes.bf16 else "f16"
  to_half = _FROM_F32[p.half]
  (qid, qb, qrs), (kid, kb, krs), (vid, vb, vrs) = p.direct
  bases = "\n".join(em.emit(expr_stmts([qb, kb] + ([] if lse else [vb]), params), "  ", set(), True))
  ptr = lambda pid, b: f"(const unsigned short *){em.buf[pid]} + (long long)({em.ref(b)})"
  copy = lambda off, src, rs, rows, row0: f"""\
    {_chunks(rows * 8, nth)}
      const int r = c >> 3, q = c & 7;
      uc_cp16(smem + {off} + r * 128 + ((q ^ (r & 7)) << 4), {src} + {rs}ll * ({row0} + r) + q * 8);
    }}"""
  ko, vo = TQ * 128, TQ * 128 + 2 * KT * 128
  issue = lambda st, s0: copy(f"{ko} + {st} * {KT * 128}", "gk", krs, KT, s0) + \
    ("" if lse else "\n" + copy(f"{vo} + {st} * {KT * 128}", "gv", vrs, KT, s0))
  nkt = f"(t0 + {TQ} + {KT - 1}) / {KT}" if p.causal else str(p.S // KT)
  order = (f"const int gt = {p.T // TQ}, vg = blockIdx.x % {p.G}, t0 = (gt - 1 - blockIdx.x / {p.G}) * {TQ};"
           if p.causal else f"const int gt = {p.T // TQ}, vg = blockIdx.x / gt, t0 = blockIdx.x % gt * {TQ};")
  c2 = _const(dtypes.f32, p.D ** -0.5 * 1.4426950408889634)     # softmax scale x log2(e)
  sacc = lambda i: f"s[{i >> 2}][{i & 3}]"
  oacc = lambda i: f"O[{i >> 2}][{i & 3}]"
  pv = "" if lse else f"""\
    unsigned pa[{KT // 16}][4];                   // P as A fragments: keys 16 j .. 16 j + 15
    #pragma unroll
    for (int j = 0; j < {KT // 16}; j++)
      #pragma unroll
      for (int r = 0; r < 4; r++) pa[j][r] = {to_half}x2(s[2 * j + (r >> 1)][2 * (r & 1)], s[2 * j + (r >> 1)][2 * (r & 1) + 1]);
    {{
      const uc_u64 dv0 = uc_wdesc(sb + {vo} + st * {KT * 128}, {KT * 128}, 1024);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int j = 0; j < {KT // 16}; j++) {{       // O += P[:, 16 j..] V[16 j.., :]: 16 key rows = 2048 bytes
        const uc_u64 db = dv0 + (uc_u64)(j * 128);
        {_wgmma_ra(E, half, 1, oacc, "pa[j]")}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }}
"""
  return f"""\
  extern __shared__ __align__(1024) unsigned char uc_smem_raw[];   // attention_wgmma_smem() bytes (+1024 to align)
  unsigned char *smem = (unsigned char *)(((unsigned long long)uc_smem_raw + 1023) & ~1023ull);
  const unsigned sb = (unsigned)__cvta_generic_to_shared(smem);
  {order}
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, wg = threadIdx.x >> 7;
  const int row0 = t0 + warp * 16 + g;           // this thread's rows: row0 and row0 + 8
{bases}
  const unsigned short *gq = {ptr(qid, qb)}, *gk = {ptr(kid, kb)}{"" if lse else f", *gv = {ptr(vid, vb)}"};
  float m[2] = {{-INFINITY, -INFINITY}}, l[2] = {{0.0f, 0.0f}};   // m: in log2 units
  float O[{E // 8}][4];
  #pragma unroll
  for (int i = 0; i < {E // 2}; i++) O[i >> 2][i & 3] = 0.0f;
{copy("0", "gq", qrs, TQ, "t0")}
{issue("0", "0")}
  uc_cp_commit();
  const uc_u64 dq0 = uc_wdesc(sb + wg * 8192, 16, 1024);    // this warpgroup's 64 query rows, K-major
  const int nkt = {nkt};
  for (int kt = 0; kt < nkt; kt++) {{
    const int st = kt & 1, s0 = kt * {KT};
    if (kt + 1 < nkt) {{
{issue("(st ^ 1)", "s0 + " + str(KT))}
      uc_cp_commit();
      uc_cp_wait<1>();
    }} else {{
      uc_cp_wait<0>();
    }}
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // cp.async writes -> wgmma's (async proxy) reads
    __syncthreads();
    float s[{KT // 8}][4];                       // S = Q K^T (unscaled), then P
    {{
      const uc_u64 dk0 = uc_wdesc(sb + {ko} + st * {KT * 128}, 16, 1024);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < {D // 16}; kk++) {{      // k16 step: 32 bytes along the swizzled 128-byte rows
        const uc_u64 da = dq0 + (uc_u64)(kk * 2), db = dk0 + (uc_u64)(kk * 2);
        {_wgmma(KT, half, 0, 0, "kk", sacc)}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }}
{_wgmma_softmax(p, KT, E, c2, lse)}{pv}    __syncthreads();                             // every warpgroup is done with stage st before it is refilled
  }}
{_fwd_epilogue(em, p, params, E, log2=True)}"""


def _attention_ws(em: _Emitter, p: AttentionPlan, params) -> str:
  """The Hopper forward, warp-specialized and persistent (FlashAttention-3's structure; modes fwd, fwdlse; D = E =
  64).  Each block walks work units (a head, TQ query rows) blockIdx.x, + gridDim.x, ..., heaviest first when causal.
  Warpgroup 0 (one thread) copies each unit's query rows into one of two Q buffers and every K and V tile into a
  ring of `stages` buffers with TMA, each buffer with a `full` mbarrier (K and V apart: S = Q K^T starts while V is
  still arriving) and an `empty` one the consumers arrive on; it runs ahead into the next unit while this one ends.
  Warpgroups 1 .. TQ / 64 own 64 query rows each and run _attention_wgmma's math on the shared tiles; they wait only
  for data, never for each other.  The 128-byte swizzle TMA writes is the layout _attention_wgmma's cp.async copies
  built: the same wgmma descriptors, the same arithmetic per row (the two kernels agree bit for bit)."""
  KT, E, TQ, NS = p.KT, p.E, p.TQ, p.stages
  assert p.D == 64 and E == 64 and TQ % 64 == 0 and p.mode in ("fwd", "fwdlse")
  half, to_half = "bf16" if p.half == dtypes.bf16 else "f16", _FROM_F32[p.half]
  groups = TQ // 64
  preg, creg = (24, 240) if groups == 2 else (24, (512 - 24) // groups // 8 * 8)
  ko, vo = 2 * TQ * 128, 2 * TQ * 128 + NS * KT * 128
  so = vo + NS * KT * 128                        # rows_out: the staged output rows
  bars = so + (TQ * (E + 1) * 4 if p.rows_out else 0)

  def tma(i, dst, row, bar):
    cs = {"d": "0", "t": row, "g": "vg"}
    co = [cs[c[0]] if c[0] in cs else (f"vg % {c[1]}" if c[0] == "h" else f"vg / {c[1]}") for c in p.tcoords[i]]
    return f"uc_tma{len(co)}({dst}, &tm{i}, {', '.join(co)}, {bar});"
  gt = p.T // TQ
  unit = (f"const int vg = u % {p.G}, t0 = ({gt - 1} - u / {p.G}) * {TQ};" if p.causal
          else f"const int vg = u / {gt}, t0 = u % {gt} * {TQ};")
  nkt = f"(t0 + {TQ} + {KT - 1}) / {KT}" if p.causal else str(p.S // KT)
  c2 = _const(dtypes.f32, p.D ** -0.5 * 1.4426950408889634)     # softmax scale x log2(e)
  sacc = lambda i: f"s[{i >> 2}][{i & 3}]"
  oacc = lambda i: f"O[{i >> 2}][{i & 3}]"
  plain = f"""\
    for (int kt = 0; kt < nkt; kt++, j++) {{
      const int st = j % {NS}, s0 = kt * {KT};
      const unsigned ph = (j / {NS}) & 1;
      float s[{KT // 8}][4];                     // S = Q K^T (unscaled), then P
      uc_mb_wait(KF + 8 * st, ph);
      {{
        const uc_u64 dk0 = uc_wdesc(sb + {ko} + st * {KT * 128}, 16, 1024);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {{         // k16 step: 32 bytes along the swizzled 128-byte rows
          const uc_u64 da = dq0 + (uc_u64)(kk * 2), db = dk0 + (uc_u64)(kk * 2);
          {_wgmma(KT, half, 0, 0, "kk", sacc)}
        }}
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      }}
      if (kt == nkt - 1 && tid == 0) uc_mb_arrive(QE + 8 * qb);    // the unit's last read of Q
{_wgmma_softmax(p, KT, E, c2, False)}
      unsigned pa[{KT // 16}][4];                 // P as A fragments: keys 16 jj .. 16 jj + 15
      #pragma unroll
      for (int jj = 0; jj < {KT // 16}; jj++)
        #pragma unroll
        for (int r = 0; r < 4; r++) pa[jj][r] = {to_half}x2(s[2 * jj + (r >> 1)][2 * (r & 1)], s[2 * jj + (r >> 1)][2 * (r & 1) + 1]);
      uc_mb_wait(VF + 8 * st, ph);
      {{
        const uc_u64 dv0 = uc_wdesc(sb + {vo} + st * {KT * 128}, {KT * 128}, 1024);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int jj = 0; jj < {KT // 16}; jj++) {{   // O += P[:, 16 jj..] V[16 jj.., :]: 16 key rows = 2048 bytes
          const uc_u64 db = dv0 + (uc_u64)(jj * 128);
          {_wgmma_ra(E, half, 1, oacc, "pa[jj]")}
        }}
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      }}
      if (tid == 0) uc_mb_arrive(KE + 8 * st);   // this warpgroup is done with K and V of stage st
    }}
"""
  sregs, oregs = [sacc(i) for i in range(KT // 2)], [oacc(i) for i in range(E // 2)]
  pregs = [f"pa[{jj}][{r}]" for jj in range(KT // 16) for r in range(4)]
  s_gemm = lambda st: f"""\
      {{
        const uc_u64 dk0 = uc_wdesc(sb + {ko} + ({st}) * {KT * 128}, 16, 1024);
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {{         // k16 step: 32 bytes along the swizzled 128-byte rows
          const uc_u64 da = dq0 + (uc_u64)(kk * 2), db = dk0 + (uc_u64)(kk * 2);
          {_wgmma(KT, half, 0, 0, "kk", sacc)}
        }}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");"""
  pv_gemm = lambda st: f"""\
      {{
        const uc_u64 dv0 = uc_wdesc(sb + {vo} + ({st}) * {KT * 128}, {KT * 128}, 1024);
        #pragma unroll
        for (int jj = 0; jj < {KT // 16}; jj++) {{   // O += P[:, 16 jj..] V[16 jj.., :]: 16 key rows = 2048 bytes
          const uc_u64 db = dv0 + (uc_u64)(jj * 128);
          {_wgmma_ra(E, half, 1, oacc, "pa[jj]")}
        }}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");"""
  pack = f"""\
      #pragma unroll
      for (int jj = 0; jj < {KT // 16}; jj++)
        #pragma unroll
        for (int r = 0; r < 4; r++) pa[jj][r] = {to_half}x2(s[2 * jj + (r >> 1)][2 * (r & 1)], s[2 * jj + (r >> 1)][2 * (r & 1) + 1]);"""
  # FlashAttention-3's intra-warpgroup overlap: tile kt issues S_kt = Q K_kt^T and O += P_(kt-1) V_(kt-1) back to
  # back and runs S_kt's softmax while the P V product is on the tensor cores; P_(kt-1) waits packed in pa while
  # S_kt accumulates into s.  A stage is freed after its V product, one tile later than its K product.
  overlapped = f"""\
    float s[{KT // 8}][4], scl[2];               // S of the current tile (then P), O's rescale for it
    unsigned pa[{KT // 16}][4];                   // P of the previous tile as A fragments
    {{
      const int kt = 0, s0 = 0, st = j % {NS};
      uc_mb_wait(KF + 8 * st, (j / {NS}) & 1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
{s_gemm("st")}
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      {_acc_fence(sregs)}
      if (nkt == 1 && tid == 0) uc_mb_arrive(QE + 8 * qb);    // the unit's last read of Q
{_wgmma_softmax(p, KT, E, c2, False, defer=True)}
{pack}
    }}
    for (int kt = 1; kt < nkt; kt++) {{
      const int st = (j + kt) % {NS}, sp = (j + kt - 1) % {NS}, s0 = kt * {KT};
      uc_mb_wait(KF + 8 * st, ((j + kt) / {NS}) & 1);
      uc_mb_wait(VF + 8 * sp, ((j + kt - 1) / {NS}) & 1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
{s_gemm("st")}
{pv_gemm("sp")}
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");   // S_kt is done; P V may still run
      {_acc_fence(sregs)}
      if (kt == nkt - 1 && tid == 0) uc_mb_arrive(QE + 8 * qb);
{_wgmma_softmax(p, KT, E, c2, False, defer=True)}
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      {_acc_fence(oregs)} {_acc_fence(pregs, "r")} {_acc_fence(sregs)}
      if (tid == 0) uc_mb_arrive(KE + 8 * sp);  // K and V of the previous tile are done
      #pragma unroll
      for (int i = 0; i < {E // 8}; i++) {{ O[i][0] *= scl[0]; O[i][1] *= scl[0]; O[i][2] *= scl[1]; O[i][3] *= scl[1]; }}
{pack}
    }}
    {{
      const int sp = (j + nkt - 1) % {NS};
      uc_mb_wait(VF + 8 * sp, ((j + nkt - 1) / {NS}) & 1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
{pv_gemm("sp")}
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      {_acc_fence(oregs)}
      if (tid == 0) uc_mb_arrive(KE + 8 * sp);
    }}
    j += nkt;
"""
  return f"""\
  extern __shared__ __align__(1024) unsigned char uc_smem_raw[];   // attention_ws_smem() bytes (+1024 to align)
  unsigned char *smem = (unsigned char *)(((unsigned long long)uc_smem_raw + 1023) & ~1023ull);
  const unsigned sb = (unsigned)__cvta_generic_to_shared(smem);
  const int nunits = {p.G * gt};
  const int wg = threadIdx.x >> 7, tid = threadIdx.x & 127;
  // mbarriers: Q full/empty for the two Q buffers, then K full, V full, K+V empty per stage
  const unsigned QF = sb + {bars}, QE = QF + 16, KF = QE + 16, VF = KF + {8 * NS}, KE = VF + {8 * NS};
  if (threadIdx.x == 0) {{
    for (int b = 0; b < 2; b++) {{ uc_mb_init(QF + 8 * b, 1); uc_mb_init(QE + 8 * b, {groups}); }}
    for (int s = 0; s < {NS}; s++) {{ uc_mb_init(KF + 8 * s, 1); uc_mb_init(VF + 8 * s, 1); uc_mb_init(KE + 8 * s, {groups}); }}
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }}
  __syncthreads();
  if (wg == 0) {{                                // producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 {preg};");
    if (tid == 0) {{
      int j = 0, qi = 0;                         // K/V tiles and units so far: ring positions and phases
      for (int u = blockIdx.x; u < nunits; u += gridDim.x, qi++) {{
        {unit}
        const int nkt = {nkt}, qb = qi & 1;
        if (qi >= 2) uc_mb_wait(QE + 8 * qb, (qi / 2 - 1) & 1);
        uc_mb_expect(QF + 8 * qb, {TQ * 128});
        {tma(0, f"sb + qb * {TQ * 128}", "t0", "QF + 8 * qb")}
        for (int kt = 0; kt < nkt; kt++, j++) {{
          const int s = j % {NS};
          if (j >= {NS}) uc_mb_wait(KE + 8 * s, (j / {NS} - 1) & 1);
          uc_mb_expect(KF + 8 * s, {KT * 128});
          {tma(1, f"sb + {ko} + s * {KT * 128}", f"kt * {KT}", "KF + 8 * s")}
          uc_mb_expect(VF + 8 * s, {KT * 128});
          {tma(2, f"sb + {vo} + s * {KT * 128}", f"kt * {KT}", "VF + 8 * s")}
        }}
      }}
    }}
    return;
  }}
  asm volatile("setmaxnreg.inc.sync.aligned.u32 {creg};");
  const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) - 4, g = lane >> 2, t = lane & 3;
  int j = 0, qi = 0;
  for (int u = blockIdx.x; u < nunits; u += gridDim.x, qi++) {{
    {unit}
    const int nkt = {nkt}, qb = qi & 1;
    const int row0 = t0 + warp * 16 + g;         // this thread's rows: row0 and row0 + 8
    float m[2] = {{-INFINITY, -INFINITY}}, l[2] = {{0.0f, 0.0f}};   // m: in log2 units
    float O[{E // 8}][4];
    #pragma unroll
    for (int i = 0; i < {E // 2}; i++) O[i >> 2][i & 3] = 0.0f;
    const uc_u64 dq0 = uc_wdesc(sb + qb * {TQ * 128} + (wg - 1) * 8192, 16, 1024);   // this warpgroup's 64 rows
    uc_mb_wait(QF + 8 * qb, (qi / 2) & 1);
{overlapped if p.overlap else plain}{_attention_ws_rows(em, p, so) if p.rows_out else _fwd_epilogue(em, p, params, E, log2=True)}  }}
{"  if (tid == 0) asm volatile(" + chr(34) + "cp.async.bulk.wait_group 0;" + chr(34) + " ::: " + chr(34) + "memory" + chr(34) + ");" if p.rows_out else ""}
"""


def _attention_ws_rows(em: _Emitter, p: AttentionPlan, so: int) -> str:
  """fwdlse's epilogue when [O | L] rows are contiguous f32 (AttentionPlan.rows_out): each warpgroup writes its 64
  rows of O / l and L into shared memory as laid out in global memory, then one thread copies them out with one
  bulk copy (64 (E + 1) floats, 16-byte aligned).  The per-element stores it replaces wrote 260-byte rows 4 bytes at
  a time with index math per element: 84 of the kernel's 148 us on GPT-2's shape.  Same values as _fwd_epilogue."""
  E, W = p.E, p.E + 1
  c0, cg = p.rows_out
  ln2 = _const(dtypes.f32, 0.6931471805599453)
  return f"""\
    {{
      const unsigned sst = sb + {so} + (wg - 1) * {64 * W * 4};
      float *stg = (float *)(smem + {so} + (wg - 1) * {64 * W * 4});
      if (tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the last unit's copy has read them
      asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
      const int lr = (warp & 3) * 16 + g;         // the thread's first row among its warpgroup's 64
      #pragma unroll
      for (int i = 0; i < {E // 2}; i++) {{
        const int r = (i >> 1) & 1, c = (i >> 2) * 8 + 2 * t + (i & 1);
        stg[(lr + 8 * r) * {W} + c] = O[i >> 2][i & 3] / l[r];
      }}
      if (t == 0) {{
        stg[lr * {W} + {E}] = (m[0] + log2f(l[0])) * {ln2};
        stg[(lr + 8) * {W} + {E}] = (m[1] + log2f(l[1])) * {ln2};
      }}
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic-proxy writes -> the bulk copy's reads
      asm volatile("bar.sync %0, 128;" :: "r"(wg) : "memory");
      if (tid == 0) {{
        float *dst = {em.buf[p.alloc.id]} + ({c0}ll + {cg}ll * vg + (long long)(t0 + 64 * (wg - 1)) * {W});
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(sst), "r"({64 * W * 4}) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }}
    }}
"""


def _wgmma_softmax(p: AttentionPlan, KT: int, E: int, c2: str, lse: bool, defer: bool = False) -> str:
  """The online softmax of one KT-key tile of S (s[KT / 8][4], unscaled) in a wgmma accumulator: mask (causal, only
  tiles past this warp's first query row), running max m (log2 units) and sum l of the thread's rows row0 and
  row0 + 8, P = 2^(S c2 - m) in place of S, O rescaled (unless lse; defer: the factors go to scl[2] instead, for
  when a wgmma still accumulates into O).  Needs s0 (the tile's first key), t0, warp (16 rows each from t0), row0, t."""
  return f"""\
    {{
      float mx[2] = {{-INFINITY, -INFINITY}}, ms[2], sum[2] = {{0.0f, 0.0f}};
      // causal: mask only tiles whose last key lies past this warp's first query row
      const bool diag = {f"s0 + {KT - 1} > t0 + warp * 16" if p.causal else "false"};
      if (diag) {{
        #pragma unroll
        for (int i = 0; i < {KT // 2}; i++) {{
          const int r = (i >> 1) & 1, key = s0 + (i >> 2) * 8 + 2 * t + (i & 1);
          const float v = key <= row0 + 8 * r ? s[i >> 2][i & 3] : -INFINITY;
          s[i >> 2][i & 3] = v;
          mx[r] = fmaxf(mx[r], v);
        }}
      }} else {{
        #pragma unroll
        for (int i = 0; i < {KT // 2}; i++) mx[(i >> 1) & 1] = fmaxf(mx[(i >> 1) & 1], s[i >> 2][i & 3]);
      }}
      #pragma unroll
      for (int r = 0; r < 2; r++) {{              // a row of S is spread over the 4 lanes that share g
        mx[r] = fmaxf(mx[r], uc_shfl(mx[r], 1));
        mx[r] = fmaxf(mx[r], uc_shfl(mx[r], 2));
        mx[r] = fmaxf(m[r], mx[r] * {c2});        // the running max, in log2 units
        ms[r] = mx[r] == -INFINITY ? 0.0f : mx[r];   // no key yet: 2^(-inf - 0) = 0, not 2^(-inf + inf)
      }}
      #pragma unroll
      for (int i = 0; i < {KT // 2}; i++) {{
        const int r = (i >> 1) & 1;
        const float v = uc_ex2(fmaf(s[i >> 2][i & 3], {c2}, -ms[r]));
        s[i >> 2][i & 3] = v;
        sum[r] += v;
      }}
      #pragma unroll
      for (int r = 0; r < 2; r++) {{
        sum[r] += uc_shfl(sum[r], 1);
        sum[r] += uc_shfl(sum[r], 2);
        const float scale = mx[r] == m[r] ? 1.0f : uc_ex2(m[r] - mx[r]);
        l[r] = l[r] * scale + sum[r];
        m[r] = mx[r];
        {"scl[r] = scale;" if defer else "" if lse else f"#pragma unroll" + chr(10) + f"        for (int i = 0; i < {E // 8}; i++) {{ O[i][2 * r] *= scale; O[i][2 * r + 1] *= scale; }}"}
      }}
    }}
"""


def _acc_fence(regs: list[str], kind: str = "f") -> str:
  """An empty asm that reads and writes `regs`: orders their later use after a preceding wgmma.wait_group (the
  compiler does not know that the wait completes the asynchronous writes), as CUTLASS's warpgroup_fence_operand."""
  out = []
  for i in range(0, len(regs), 16):
    chunk = regs[i:i + 16]
    out.append('asm volatile("" : ' + ", ".join(f'"+{kind}"({r})' for r in chunk) + ");")
  return " ".join(out)


def _attention_wgmma_pipe(em: _Emitter, p: AttentionPlan, params) -> str:
  """The Hopper forward with FlashAttention-3's intra-warpgroup overlap (modes fwd, fwdlse): per tile j the warpgroup
  issues S_j = Q K_j^T and O += P_(j-1) V_(j-1) back to back, runs the softmax of S_j while the P V product is still
  on the tensor cores, then waits, rescales O and packs P_j.  K runs one tile ahead of V: the copies issued at tile j
  are K_(j+1) and V_j, so the stages in use (K_j, V_(j-1)) are never the ones being filled.  Same tiles, layout and
  softmax arithmetic as _attention_wgmma."""
  KT, D, E, TQ = p.KT, p.D, p.E, p.TQ
  assert D == 64 and E == 64 and TQ % 64 == 0 and KT % 64 == 0 and p.mode in ("fwd", "fwdlse")
  nth, half = 2 * TQ, "bf16" if p.half == dtypes.bf16 else "f16"
  to_half = _FROM_F32[p.half]
  (qid, qb, qrs), (kid, kb, krs), (vid, vb, vrs) = p.direct
  bases = "\n".join(em.emit(expr_stmts([qb, kb, vb], params), "  ", set(), True))
  ptr = lambda pid, b: f"(const unsigned short *){em.buf[pid]} + (long long)({em.ref(b)})"
  copy = lambda off, src, rs, rows, row0: f"""\
    {_chunks(rows * 8, nth)}
      const int r = c >> 3, q = c & 7;
      uc_cp16(smem + {off} + r * 128 + ((q ^ (r & 7)) << 4), {src} + {rs}ll * ({row0} + r) + q * 8);
    }}"""
  ko, vo = TQ * 128, TQ * 128 + 2 * KT * 128
  kcopy = lambda st, s0: copy(f"{ko} + ({st}) * {KT * 128}", "gk", krs, KT, s0)
  vcopy = lambda st, s0: copy(f"{vo} + ({st}) * {KT * 128}", "gv", vrs, KT, s0)
  nkt = f"(t0 + {TQ} + {KT - 1}) / {KT}" if p.causal else str(p.S // KT)
  order = (f"const int gt = {p.T // TQ}, vg = blockIdx.x % {p.G}, t0 = (gt - 1 - blockIdx.x / {p.G}) * {TQ};"
           if p.causal else f"const int gt = {p.T // TQ}, vg = blockIdx.x / gt, t0 = blockIdx.x % gt * {TQ};")
  c2 = _const(dtypes.f32, p.D ** -0.5 * 1.4426950408889634)     # softmax scale x log2(e)
  sacc = lambda i: f"s[{i >> 2}][{i & 3}]"
  oacc = lambda i: f"O[{i >> 2}][{i & 3}]"
  sregs = [sacc(i) for i in range(KT // 2)]
  oregs = [oacc(i) for i in range(E // 2)]
  pregs = [f"pa[{j}][{r}]" for j in range(KT // 16) for r in range(4)]
  s_gemm = f"""\
      {{
        const uc_u64 dk0 = uc_wdesc(sb + {ko} + (kt & 1) * {KT * 128}, 16, 1024);
        #pragma unroll
        for (int kk = 0; kk < {D // 16}; kk++) {{    // k16 step: 32 bytes along the swizzled 128-byte rows
          const uc_u64 da = dq0 + (uc_u64)(kk * 2), db = dk0 + (uc_u64)(kk * 2);
          {_wgmma(KT, half, 0, 0, "kk", sacc)}
        }}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");"""
  pv_gemm = f"""\
      {{
        const uc_u64 dv0 = uc_wdesc(sb + {vo} + ((kt - 1) & 1) * {KT * 128}, {KT * 128}, 1024);
        #pragma unroll
        for (int j = 0; j < {KT // 16}; j++) {{     // O += P[:, 16 j..] V[16 j.., :]: 16 key rows = 2048 bytes
          const uc_u64 db = dv0 + (uc_u64)(j * 128);
          {_wgmma_ra(E, half, 1, oacc, "pa[j]")}
        }}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");"""
  softmax = f"""\
    float scl[2];                                // O's rescale for this tile's new running max
    {{
      float mx[2] = {{-INFINITY, -INFINITY}}, ms[2], sum[2] = {{0.0f, 0.0f}};
      const int s0 = kt * {KT};
      const bool diag = {f"s0 + {KT - 1} > t0 + warp * 16" if p.causal else "false"};
      if (diag) {{
        #pragma unroll
        for (int i = 0; i < {KT // 2}; i++) {{
          const int r = (i >> 1) & 1, key = s0 + (i >> 2) * 8 + 2 * t + (i & 1);
          const float v = key <= row0 + 8 * r ? s[i >> 2][i & 3] : -INFINITY;
          s[i >> 2][i & 3] = v;
          mx[r] = fmaxf(mx[r], v);
        }}
      }} else {{
        #pragma unroll
        for (int i = 0; i < {KT // 2}; i++) mx[(i >> 1) & 1] = fmaxf(mx[(i >> 1) & 1], s[i >> 2][i & 3]);
      }}
      #pragma unroll
      for (int r = 0; r < 2; r++) {{              // a row of S is spread over the 4 lanes that share g
        mx[r] = fmaxf(mx[r], uc_shfl(mx[r], 1));
        mx[r] = fmaxf(mx[r], uc_shfl(mx[r], 2));
        mx[r] = fmaxf(m[r], mx[r] * {c2});        // the running max, in log2 units
        ms[r] = mx[r] == -INFINITY ? 0.0f : mx[r];   // no key yet: 2^(-inf - 0) = 0, not 2^(-inf + inf)
      }}
      #pragma unroll
      for (int i = 0; i < {KT // 2}; i++) {{
        const int r = (i >> 1) & 1;
        const float v = uc_ex2(fmaf(s[i >> 2][i & 3], {c2}, -ms[r]));
        s[i >> 2][i & 3] = v;
        sum[r] += v;
      }}
      #pragma unroll
      for (int r = 0; r < 2; r++) {{
        sum[r] += uc_shfl(sum[r], 1);
        sum[r] += uc_shfl(sum[r], 2);
        scl[r] = mx[r] == m[r] ? 1.0f : uc_ex2(m[r] - mx[r]);
        l[r] = l[r] * scl[r] + sum[r];
        m[r] = mx[r];
      }}
    }}"""
  pack = f"""\
    #pragma unroll
    for (int j = 0; j < {KT // 16}; j++)
      #pragma unroll
      for (int r = 0; r < 4; r++) pa[j][r] = {to_half}x2(s[2 * j + (r >> 1)][2 * (r & 1)], s[2 * j + (r >> 1)][2 * (r & 1) + 1]);"""
  return f"""\
  extern __shared__ __align__(1024) unsigned char uc_smem_raw[];   // attention_wgmma_smem() bytes (+1024 to align)
  unsigned char *smem = (unsigned char *)(((unsigned long long)uc_smem_raw + 1023) & ~1023ull);
  const unsigned sb = (unsigned)__cvta_generic_to_shared(smem);
  {order}
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, wg = threadIdx.x >> 7;
  const int row0 = t0 + warp * 16 + g;           // this thread's rows: row0 and row0 + 8
{bases}
  const unsigned short *gq = {ptr(qid, qb)}, *gk = {ptr(kid, kb)}, *gv = {ptr(vid, vb)};
  float m[2] = {{-INFINITY, -INFINITY}}, l[2] = {{0.0f, 0.0f}};   // m: in log2 units
  float O[{E // 8}][4], s[{KT // 8}][4];
  unsigned pa[{KT // 16}][4];                     // P of the previous tile as A fragments: keys 16 j .. 16 j + 15
  #pragma unroll
  for (int i = 0; i < {E // 2}; i++) O[i >> 2][i & 3] = 0.0f;
  const int nkt = {nkt};
{copy("0", "gq", qrs, TQ, "t0")}
{kcopy("0", "0")}
  uc_cp_commit();                                // Q, K_0
  if (nkt > 1) {{
{kcopy("1", KT)}
  }}
{vcopy("0", "0")}
  uc_cp_commit();                                // K_1, V_0
  uc_cp_wait<1>();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  const uc_u64 dq0 = uc_wdesc(sb + wg * 8192, 16, 1024);    // this warpgroup's 64 query rows, K-major
  {{
    const int kt = 0;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
{s_gemm}
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    {_acc_fence(sregs)}
{softmax}
{pack}
  }}
  for (int kt = 1; kt < nkt; kt++) {{
    __syncthreads();                             // every warpgroup is done with K_(kt-1) and V_(kt-2)
    if (kt + 1 < nkt) {{
{kcopy("(kt + 1) & 1", f"(kt + 1) * {KT}")}
    }}
{vcopy("kt & 1", f"kt * {KT}")}
    uc_cp_commit();                              // K_(kt+1), V_kt
    uc_cp_wait<1>();                             // K_kt, V_(kt-1)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
{s_gemm}
{pv_gemm}
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");   // S_kt is done; P V may still run
    {_acc_fence(sregs)}
{softmax}
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    {_acc_fence(oregs)} {_acc_fence(pregs, "r")} {_acc_fence(sregs)}
    #pragma unroll
    for (int i = 0; i < {E // 8}; i++) {{ O[i][0] *= scl[0]; O[i][1] *= scl[0]; O[i][2] *= scl[1]; O[i][3] *= scl[1]; }}
{pack}
  }}
  uc_cp_wait<0>();                               // V of the last tile
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  {{
    const int kt = nkt;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
{pv_gemm}
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    {_acc_fence(oregs)}
  }}
{_fwd_epilogue(em, p, params, E, log2=True)}"""

# f32 attention: the same online-softmax algorithm and modes on the ordinary cores (f32 FMAs; PyTorch's f32 SDPA
# runs xFormers' memory-efficient kernels the same way).  One block of 256 threads per 64 x 64 tile.  Thread
# (ty, tx) = (tid / 16, tid % 16) owns 4 consecutive rows (ty*4 + r) and the 4 strided columns tx + 16 c, of the
# score tile and of its output tile: a row's 64 scores lie in 16 lanes of one half warp (shuffles over xor 1..8),
# and the rows' operand comes from shared memory as one broadcast float4.  Shared layouts, f32 words:
#   [d][row] pitch 68 -- read as float4 over 4 rows (16-byte aligned rows);
#   [d][col] pitch 65 -- read as scalars at col = tx + 16 c, or at d = tx + 16 c, both conflict-free (65 = 1 mod 32);
#   staged by em.stage with consecutive threads along d (coalesced global reads).
# A tile product computes 16 FMAs per float4 and 4 scalar loads.  Shared bytes: opt_gpu.attention_f32_smem.

def _attention_f32(em: _Emitter, p: AttentionPlan, params) -> str:
  em.bind(vg=p.vg, vt=p.vt, vs=p.vs, vd=p.vd, ve=p.ve, acc=p.acc)
  D, E, T, S = p.D, p.E, p.T, p.S
  cd, ce = D // 16, E // 16
  c2 = _const(dtypes.f32, D ** -0.5 * 1.4426950408889634)
  st = lambda e, dst, slow, fast, lim, ns, nf: em.stage(params, e, "float", dst, slow, fast, lim, ns, nf)
  head = f"""  extern __shared__ __align__(16) unsigned char uc_smem_raw[];
  const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
"""
  # s[r][c] += sum_k A[k][4 rows] (float4, pitch 68) * B[k][col c] (scalar, pitch 65)
  def tile(acc, a, b, n, bidx):
    return f"""    #pragma unroll 8
    for (int k = 0; k < {n}; k++) {{
      const float4 x = *(const float4 *)&{a}[k * 68 + ty * 4];
      #pragma unroll
      for (int c = 0; c < 4; c++) {{
        const float y = {b}[{bidx}];
        {acc}[0][c] = fmaf(x.x, y, {acc}[0][c]); {acc}[1][c] = fmaf(x.y, y, {acc}[1][c]);
        {acc}[2][c] = fmaf(x.z, y, {acc}[2][c]); {acc}[3][c] = fmaf(x.w, y, {acc}[3][c]);
      }}
    }}"""
  # acc[r][c] += sum_k F[k][4 rows] (float4, pitch 68) * G(k, column tx + 16 c) for c < nc
  def outer(acc, f, g, nc):
    return f"""    #pragma unroll 4
    for (int k = 0; k < 64; k++) {{
      const float4 x = *(const float4 *)&{f}[k * 68 + ty * 4];
      #pragma unroll
      for (int c = 0; c < {nc}; c++) {{
        const float y = {g};
        {acc}[0][c] = fmaf(x.x, y, {acc}[0][c]); {acc}[1][c] = fmaf(x.y, y, {acc}[1][c]);
        {acc}[2][c] = fmaf(x.z, y, {acc}[2][c]); {acc}[3][c] = fmaf(x.w, y, {acc}[3][c]);
      }}
    }}"""
  # column c of the 4 x 4 register tile -> shared [column tx + 16 c][4 rows], one float4
  put4 = lambda dst, src: f"*(float4 *)&{dst}[(tx + 16 * c) * 68 + ty * 4] = float4{{{src}[0][c], {src}[1][c], {src}[2][c], {src}[3][c]}};"
  zero = lambda name, n: f"float {name}[4][{n}];\n  #pragma unroll\n  for (int i = 0; i < {4 * n}; i++) {name}[i / {n}][i % {n}] = 0.0f;"
  gt, gs = -(-T // 64), -(-S // 64)
  if p.mode in ("fwd", "lse", "fwdlse"):
    lse = p.mode == "lse"
    order = (f"const int vg = blockIdx.x % {p.G}, t0 = ({gt} - 1 - blockIdx.x / {p.G}) * 64;" if p.causal else
             f"const int vg = blockIdx.x / {gt}, t0 = blockIdx.x % {gt} * 64;")
    pv = "" if lse else f"""
    #pragma unroll
    for (int c = 0; c < 4; c++) {put4("SPt", "s")}
    __syncthreads();
{outer("O", "SPt", f"SV[k * {E} + tx + 16 * c]", ce)}"""
    o_store = "" if lse else f"""  #pragma unroll
  for (int r = 0; r < 4; r++)
    #pragma unroll
    for (int c = 0; c < {ce}; c++) {{
      const int vt = t0 + ty * 4 + r, ve = tx + 16 * c;
      if (vt < {T}) {{
        const float acc = O[r][c] / l[r];
{_store(em, p, params, "        ")}
      }}
    }}
"""
    l_idx = p.idx if lse else p.idx2
    l_store = "" if p.mode == "fwd" else f"""  if (tx == 0)
    #pragma unroll
    for (int r = 0; r < 4; r++) {{
      const int vt = t0 + ty * 4 + r;
      if (vt < {T}) {{
        const float acc = (m[r] + log2f(l[r])) * {_const(dtypes.f32, 0.6931471805599453)};
{_store_at(em, p, params, l_idx, "        ")}
      }}
    }}
"""
    return head + f"""  float *SQt = (float *)uc_smem_raw, *SKt = SQt + {D * 68}{"" if lse else f", *SV = SKt + {D * 65}, *SPt = SV + {64 * E}"};
  {order}
  float m[4] = {{-INFINITY, -INFINITY, -INFINITY, -INFINITY}}, l[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  {"" if lse else zero("O", ce)}
{st(p.q, "SQt[j * 68 + i]", "const int vt = t0 + i;", "const int vd = j;", f"vt < {T}", 64, D)}
  for (int s0 = 0; s0 < {f"uc_imin({S}, t0 + 64)" if p.causal else S}; s0 += 64) {{
    __syncthreads();
{st(p.k, "SKt[j * 65 + i]", "const int vs = s0 + i;", "const int vd = j;", f"vs < {S}", 64, D)}
{"" if lse else st(p.v, f"SV[i * {E} + j]", "const int vs = s0 + i;", "const int ve = j;", f"vs < {S}", 64, E)}
    __syncthreads();
    {zero("s", 4)}
{tile("s", "SQt", "SKt", D, "k * 65 + tx + 16 * c")}
    #pragma unroll
    for (int r = 0; r < 4; r++) {{
      const int row = t0 + ty * 4 + r;
      float mx = -INFINITY;
      #pragma unroll
      for (int c = 0; c < 4; c++) {{
        const int key = s0 + tx + 16 * c;
        const float v = key < {S}{f" && key <= row" if p.causal else ""} ? s[r][c] * {c2} : -INFINITY;
        s[r][c] = v;
        mx = fmaxf(mx, v);
      }}
      #pragma unroll
      for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float mn = fmaxf(m[r], mx), ms = mn == -INFINITY ? 0.0f : mn, sc = exp2f(m[r] - ms);
      l[r] *= sc;
      #pragma unroll
      for (int c = 0; c < 4; c++) {{ const float e = exp2f(s[r][c] - ms); s[r][c] = e; l[r] += e; }}
      {"" if lse else f"#pragma unroll" + chr(10) + f"      for (int c = 0; c < {ce}; c++) O[r][c] *= sc;"}
      m[r] = mn;
    }}{pv}
  }}
  #pragma unroll
  for (int r = 0; r < 4; r++)                      // each lane holds a part of its row's sum (same scale)
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) l[r] += __shfl_xor_sync(0xffffffffu, l[r], o);
{o_store}{l_store}"""
  l2e = _const(dtypes.f32, 1.4426950408889634)
  stats = lambda vt_expr, dst: f"""      {{
        float x = 0.0f, y = 0.0f;
        const int vt = {vt_expr};
        if (vt < {T}) {{
          {{
{em.value(p.lse, params, "            ", "x")}
          }}
          {{
{em.value(p.delta, params, "            ", "y")}
          }}
        }}
        {dst}
      }}"""
  if p.mode == "dq":
    order = (f"const int vg = blockIdx.x % {p.G}, t0 = ({gt} - 1 - blockIdx.x / {p.G}) * 64;" if p.causal else
             f"const int vg = blockIdx.x / {gt}, t0 = blockIdx.x % {gt} * 64;")
    return head + f"""  float *SQt = (float *)uc_smem_raw, *SdOt = SQt + {D * 68}, *SKt = SdOt + {E * 68}, *SVt = SKt + {D * 65}, *SdS = SVt + {E * 65};
  {order}
{st(p.q, "SQt[j * 68 + i]", "const int vt = t0 + i;", "const int vd = j;", f"vt < {T}", 64, D)}
{st(p.do, "SdOt[j * 68 + i]", "const int vt = t0 + i;", "const int ve = j;", f"vt < {T}", 64, E)}
  float L2[4], Dl[4];
  #pragma unroll
  for (int r = 0; r < 4; r++)
{stats("t0 + ty * 4 + r", f"L2[r] = x * {l2e}; Dl[r] = y;")}
  {zero("dQ", cd)}
  for (int s0 = 0; s0 < {f"uc_imin({S}, t0 + 64)" if p.causal else S}; s0 += 64) {{
    __syncthreads();
{st(p.k, "SKt[j * 65 + i]", "const int vs = s0 + i;", "const int vd = j;", f"vs < {S}", 64, D)}
{st(p.v, "SVt[j * 65 + i]", "const int vs = s0 + i;", "const int ve = j;", f"vs < {S}", 64, E)}
    __syncthreads();
    {zero("s", 4)}
    {zero("dp", 4)}
{tile("s", "SQt", "SKt", D, "k * 65 + tx + 16 * c")}
{tile("dp", "SdOt", "SVt", E, "k * 65 + tx + 16 * c")}
    #pragma unroll
    for (int r = 0; r < 4; r++)
      #pragma unroll
      for (int c = 0; c < 4; c++) {{
        const int row = t0 + ty * 4 + r, key = s0 + tx + 16 * c;
        const float pr = key < {S}{f" && key <= row" if p.causal else ""} ? exp2f(s[r][c] * {c2} - L2[r]) : 0.0f;
        s[r][c] = pr * (dp[r][c] - Dl[r]);
      }}
    #pragma unroll
    for (int c = 0; c < 4; c++) {put4("SdS", "s")}
    __syncthreads();
{outer("dQ", "SdS", "SKt[(tx + 16 * c) * 65 + k]", cd)}
  }}
  #pragma unroll
  for (int r = 0; r < 4; r++)
    #pragma unroll
    for (int c = 0; c < {cd}; c++) {{
      const int vt = t0 + ty * 4 + r, vd = tx + 16 * c;
      if (vt < {T}) {{
        const float acc = dQ[r][c] * {_const(dtypes.f32, D ** -0.5)};
{_store(em, p, params, "        ")}
      }}
    }}
"""
  # dkv: one block per 64 keys; query tiles stream from the diagonal down.  Fused with dq (p.dq_acc, FlashAttention-2):
  # dS, already in registers, goes to shared memory as [key][query], and dQ += dS K is added into dq_acc (f32) with
  # atomics -- one add per element per 64-key block -- instead of a second kernel recomputing S and dP.
  dq_fused = "" if p.dq_acc is None else f"""
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 4; r++)
      #pragma unroll
      for (int c = 0; c < 4; c++) SP[(ty * 4 + r) * 68 + tx + 16 * c] = dp[r][c];
    __syncthreads();
    {zero("dQ", cd)}
{outer("dQ", "SP", "SKt[(tx + 16 * c) * 68 + k]", cd)}
    #pragma unroll
    for (int r = 0; r < 4; r++) {{
      const int vt = q0 + ty * 4 + r;
      if (vt < {T})
        #pragma unroll
        for (int c = 0; c < {cd}; c++) atomicAdd(&{em.buf[p.dq_acc.id]}[((long long)vg * {T} + vt) * {D} + tx + 16 * c], dQ[r][c]);
    }}"""
  order = (f"const int vg = blockIdx.x / {gs}, s0 = blockIdx.x % {gs} * 64;")
  qstart = "s0 / 64 * 64" if p.causal else "0"
  return head + f"""  float *SKt = (float *)uc_smem_raw, *SVt = SKt + {D * 68}, *SQt = SVt + {E * 68}, *SdOt = SQt + {D * 65};
  float *SP = SdOt + {E * 65}, *SL = SP + {64 * 68}, *SD = SL + 64;
  {order}
{st(p.k, "SKt[j * 68 + i]", "const int vs = s0 + i;", "const int vd = j;", f"vs < {S}", 64, D)}
{st(p.v, "SVt[j * 68 + i]", "const int vs = s0 + i;", "const int ve = j;", f"vs < {S}", 64, E)}
  {zero("dK", cd)}
  {zero("dV", ce)}
  for (int q0 = {qstart}; q0 < {T}; q0 += 64) {{
    __syncthreads();
{st(p.q, "SQt[j * 65 + i]", "const int vt = q0 + i;", "const int vd = j;", f"vt < {T}", 64, D)}
{st(p.do, "SdOt[j * 65 + i]", "const int vt = q0 + i;", "const int ve = j;", f"vt < {T}", 64, E)}
    if (tid < 64)
{stats("q0 + tid", f"SL[tid] = x * {l2e}; SD[tid] = y;")}
    __syncthreads();
    {zero("s", 4)}
    {zero("dp", 4)}
{tile("s", "SKt", "SQt", D, "k * 65 + tx + 16 * c")}
{tile("dp", "SVt", "SdOt", E, "k * 65 + tx + 16 * c")}
    #pragma unroll
    for (int r = 0; r < 4; r++)
      #pragma unroll
      for (int c = 0; c < 4; c++) {{
        const int key = s0 + ty * 4 + r, ql = tx + 16 * c, qq = q0 + ql;
        const float pr = qq < {T} && key < {S}{" && key <= qq" if p.causal else ""} ? exp2f(s[r][c] * {c2} - SL[ql]) : 0.0f;
        s[r][c] = pr;
        dp[r][c] = pr * (dp[r][c] - SD[ql]);
      }}
    #pragma unroll
    for (int c = 0; c < 4; c++) {put4("SP", "s")}
    __syncthreads();
{outer("dV", "SP", "SdOt[(tx + 16 * c) * 65 + k]", ce)}
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 4; c++) {put4("SP", "dp")}
    __syncthreads();
{outer("dK", "SP", "SQt[(tx + 16 * c) * 65 + k]", cd)}{dq_fused}
  }}
  #pragma unroll
  for (int r = 0; r < 4; r++) {{
    const int vs = s0 + ty * 4 + r;
    if (vs < {S}) {{
      #pragma unroll
      for (int c = 0; c < {cd}; c++) {{
        const int vd = tx + 16 * c;
        const float acc = dK[r][c] * {_const(dtypes.f32, D ** -0.5)};
{_store_at(em, p, params, p.idx, "        ")}
      }}
      #pragma unroll
      for (int c = 0; c < {ce}; c++) {{
        const int ve = tx + 16 * c;
        const float acc = dV[r][c];
{_store_at(em, p, params, p.idx2, "        ")}
      }}
    }}
  }}
"""


def _attention(em: _Emitter, p: AttentionPlan, params) -> str:
  """Online softmax.  Per warp: 16 queries.  m, l, O hold the running max, sum and output of both rows a thread owns.
  mode lse stops after the softmax statistics and writes m + log(l) per row: no V, no P V."""
  if p.half == dtypes.f32:
    return _attention_f32(em, p, params)
  if p.mode in ("dq", "dkv"):
    if p.direct is not None:
      return ((_attention_wgmma_dkv2 if p.TQ == 128 else _attention_wgmma_dkv) if p.wgmma else _attention_bwd_pipe)(em, p, params)
    return (_attention_dq if p.mode == "dq" else _attention_dkv)(em, p, params)
  if p.direct is not None:
    em.bind(vg=p.vg, vt=p.vt, vs=p.vs, vd=p.vd, ve=p.ve, acc=p.acc)
    if p.ws:
      return _attention_ws(em, p, params)
    # FlashAttention-3's intra-warpgroup overlap: correct, but 168 us vs 160 per GPT-2 layer on the H100 (two blocks
    # per SM already overlap one block's softmax with the other's tensor-core work): opt-in
    if p.wgmma and p.mode != "lse" and os.environ.get("UC_ATTN_WGMMA_PIPE", "0") == "1":
      return _attention_wgmma_pipe(em, p, params)
    return (_attention_wgmma if p.wgmma else _attention_pipe)(em, p, params)
  lse = p.mode == "lse"
  em.bind(vg=p.vg, vt=p.vt, vs=p.vs, vd=p.vd, ve=p.ve, acc=p.acc)
  D, E = -(-p.D // 16) * 16, -(-p.E // 8) * 8
  pd, ps, ct, to_half = D + 8, p.KT + 8, "unsigned short", _FROM_F32[p.half]
  kv = lambda ns, nf, e, dst, slow, fast, lim: em.stage(params, e, ct, dst, slow, fast, lim, ns, nf)
  return f"""\
  __shared__ __align__(16) {ct} SQ[{p.TQ * pd}], SK[{p.KT * pd}]{"" if lse else f", SV[{E * ps}]"};
  const int gt = {-(-p.T // p.TQ)}, vg = blockIdx.x / gt, t0 = blockIdx.x % gt * {p.TQ};
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int row0 = t0 + warp * 16 + g;           // this thread's rows: row0 and row0 + 8
  float m[2] = {{-INFINITY, -INFINITY}}, l[2] = {{0.0f, 0.0f}}, O[{E // 8}][4];
  #pragma unroll
  for (int i = 0; i < {E // 8 * 4}; i++) O[i >> 2][i & 3] = 0.0f;
{kv(p.TQ, D, p.q, f"SQ[i * {pd} + j]", "const int vt = t0 + i;", "const int vd = j;", f"vt < {p.T} && vd < {p.D}")}
  for (int s0 = 0; s0 < {f"uc_imin({p.S}, t0 + {p.TQ})" if p.causal else p.S}; s0 += {p.KT}) {{
{kv(p.KT, D, p.k, f"SK[i * {pd} + j]", "const int vs = s0 + i;", "const int vd = j;", f"vs < {p.S} && vd < {p.D}")}
{"" if lse else kv(p.KT, E, p.v, f"SV[j * {ps} + i]", "const int vs = s0 + i;", "const int ve = j;", f"vs < {p.S} && ve < {p.E}")}
    __syncthreads();
    float s[{p.KT // 8}][4];                     // S = Q K^T / sqrt(d), then P
    #pragma unroll
    for (int i = 0; i < {p.KT // 2}; i++) s[i >> 2][i & 3] = 0.0f;
    #pragma unroll
    for (int d = 0; d < {D}; d += 16) {{
      unsigned a[4], b[2];
      uc_load_a(a, SQ + warp * 16 * {pd} + d, {pd}, lane);
      #pragma unroll
      for (int j = 0; j < {p.KT // 8}; j++) {{
        uc_load_b(b, SK + j * 8 * {pd} + d, {pd}, lane);
        uc_mma_{p.half}(s[j], a, b);
      }}
    }}
    float mx[2] = {{m[0], m[1]}}, sum[2] = {{0.0f, 0.0f}};
    #pragma unroll
    for (int i = 0; i < {p.KT // 2}; i++) {{
      const int r = (i >> 1) & 1, key = s0 + (i >> 2) * 8 + 2 * t + (i & 1);
      const bool keep = key < {p.S}{" && key <= row0 + 8 * r" if p.causal else ""};
      const float v = keep ? s[i >> 2][i & 3] * {_const(dtypes.f32, p.D ** -0.5)} : -INFINITY;
      s[i >> 2][i & 3] = v;
      mx[r] = uc_fmaxf(mx[r], v);
    }}
    #pragma unroll
    for (int r = 0; r < 2; r++) {{                // a row of S is spread over the 4 lanes that share g
      mx[r] = uc_fmaxf(mx[r], uc_shfl(mx[r], 1));
      mx[r] = uc_fmaxf(mx[r], uc_shfl(mx[r], 2));
    }}
    #pragma unroll
    for (int i = 0; i < {p.KT // 2}; i++) {{
      const int r = (i >> 1) & 1;
      const float v = s[i >> 2][i & 3] == -INFINITY ? 0.0f : expf(s[i >> 2][i & 3] - mx[r]);
      s[i >> 2][i & 3] = v;
      sum[r] += v;
    }}
    #pragma unroll
    for (int r = 0; r < 2; r++) {{
      sum[r] += uc_shfl(sum[r], 1);
      sum[r] += uc_shfl(sum[r], 2);
      const float scale = mx[r] == m[r] ? 1.0f : expf(m[r] - mx[r]);
      l[r] = l[r] * scale + sum[r];
      m[r] = mx[r];
      #pragma unroll
      for (int i = 0; i < {E // 8}; i++) {{ O[i][2 * r] *= scale; O[i][2 * r + 1] *= scale; }}
    }}
{"" if lse else _pv(p, E, ps, to_half)}    __syncthreads();
  }}
{_fwd_epilogue(em, p, params, E)}"""


def _pv(p: AttentionPlan, E: int, ps: int, to_half: str) -> str:
  return f"""\
    #pragma unroll
    for (int j = 0; j < {p.KT // 16}; j++) {{      // O += P V: two 16x8 C fragments of S are one 16x16 A fragment of P
      unsigned a[4], b[2];
      #pragma unroll
      for (int r = 0; r < 4; r++) a[r] = {to_half}x2(s[2 * j + (r >> 1)][2 * (r & 1)], s[2 * j + (r >> 1)][2 * (r & 1) + 1]);
      #pragma unroll
      for (int i = 0; i < {E // 8}; i++) {{
        uc_load_b(b, SV + i * 8 * {ps} + j * 16, {ps}, lane);
        uc_mma_{p.half}(O[i], a, b);
      }}
    }}
"""


def _o_epilogue(em: _Emitter, p: AttentionPlan, params, E: int) -> str:
  return f"""\
  #pragma unroll
  for (int i = 0; i < {E // 8 * 4}; i++) {{
    const int r = (i >> 1) & 1, vt = row0 + 8 * r, ve = (i >> 2) * 8 + 2 * t + (i & 1);
    if (vt < {p.T} && ve < {p.E}) {{
      const float acc = O[i >> 2][i & 3] / l[r];
{_store(em, p, params, "      ")}
    }}
  }}
"""


def _fwd_epilogue(em: _Emitter, p: AttentionPlan, params, E: int, log2: bool = False) -> str:
  """fwd: O.  lse: L.  fwdlse: O at p.idx and L at p.idx2, from the same m and l."""
  if p.mode == "lse":
    return _lse_epilogue(em, p, params, log2)
  out = _o_epilogue(em, p, params, E)
  return out + _lse_epilogue(em, p, params, log2, p.idx2) if p.mode == "fwdlse" else out


def _lse_epilogue(em: _Emitter, p: AttentionPlan, params, log2: bool = False, idx: UOp | None = None) -> str:
  lse = f"(m[r] + log2f(l[r])) * {_const(dtypes.f32, 0.6931471805599453)}" if log2 else "m[r] + logf(l[r])"
  store = _store(em, p, params, "      ") if idx is None else _store_at(em, p, params, idx, "      ")
  return f"""\
  #pragma unroll
  for (int r = 0; r < 2; r++) {{                  // the 4 lanes of a row agree on m and l: one writes
    const int vt = row0 + 8 * r;
    if (t == 0 && vt < {p.T}) {{
      const float acc = {lse};
{store}
    }}
  }}
"""


def _row_stats(em: _Emitter, p: AttentionPlan, params, ind: str, dst_l: str, dst_d: str, cond: str, lscale: str = "") -> str:
  """dst_l = lse(vg, vt) [* lscale], dst_d = delta(vg, vt) where `cond`, else 0.  Each in its own scope: they share
  index math."""
  return f"""\
{ind}float x = 0.0f, y = 0.0f;
{ind}if ({cond}) {{
{ind}  {{
{em.value(p.lse, params, ind + "    ", "x")}
{ind}  }}
{ind}  {{
{em.value(p.delta, params, ind + "    ", "y")}
{ind}  }}
{ind}}}
{ind}{dst_l} = x{lscale}; {dst_d} = y;"""


def _mma_rows(acc: str, n: int, a_tile: str, a_pitch: int, b_tile: str, b_pitch: int, width: int, ind: str) -> str:
  """acc[j] += A B^T for j < n: A = 16 rows of a_tile ([row][k]), B = 8-column blocks of b_tile ([col][k]), k < width."""
  return f"""\
{ind}#pragma unroll
{ind}for (int i = 0; i < {n * 4}; i++) {acc}[i >> 2][i & 3] = 0.0f;
{ind}#pragma unroll
{ind}for (int d = 0; d < {width}; d += 16) {{
{ind}  unsigned a[4], b[2];
{ind}  uc_load_a(a, {a_tile} + d, {a_pitch}, lane);
{ind}  #pragma unroll
{ind}  for (int j = 0; j < {n}; j++) {{
{ind}    uc_load_b(b, {b_tile} + j * 8 * {b_pitch} + d, {b_pitch}, lane);
{ind}    uc_mma_{{half}}({acc}[j], a, b);
{ind}  }}
{ind}}}"""


def _mma_frag(acc: str, n: int, src: str, k: int, b_tile: str, b_pitch: int, to_half: str, ind: str) -> str:
  """acc[i] += F B for i < n, F = the 16 x k matrix held as C fragments in src (two 16x8 C fragments = one 16x16 A
  fragment), B = b_tile laid out [col][k]."""
  return f"""\
{ind}#pragma unroll
{ind}for (int j = 0; j < {k // 16}; j++) {{
{ind}  unsigned a[4], b[2];
{ind}  #pragma unroll
{ind}  for (int r = 0; r < 4; r++) a[r] = {to_half}x2({src}[2 * j + (r >> 1)][2 * (r & 1)], {src}[2 * j + (r >> 1)][2 * (r & 1) + 1]);
{ind}  #pragma unroll
{ind}  for (int i = 0; i < {n}; i++) {{
{ind}    uc_load_b(b, {b_tile} + i * 8 * {b_pitch} + j * 16, {b_pitch}, lane);
{ind}    uc_mma_{{half}}({acc}[i], a, b);
{ind}  }}
{ind}}}"""


def _attention_dq(em: _Emitter, p: AttentionPlan, params) -> str:
  """dQ = dS K / sqrt(D), one block per 64 queries, keys streamed: S = Q K^T, P = exp(S - L), dP = dO V^T,
  dS = P (dP - delta).  Shared: Q and dO for the block's queries; K (both layouts) and V for the current keys."""
  em.bind(vg=p.vg, vt=p.vt, vs=p.vs, vd=p.vd, ve=p.ve, acc=p.acc)
  D, E = -(-p.D // 16) * 16, -(-p.E // 16) * 16
  pd, pe, ps, ct, h = D + 8, E + 8, p.KT + 8, "unsigned short", _FROM_F32[p.half]
  sc = _const(dtypes.f32, p.D ** -0.5)
  kv = lambda ns, nf, e, dst, slow, fast, lim: em.stage(params, e, ct, dst, slow, fast, lim, ns, nf)
  src = f"""\
  __shared__ __align__(16) {ct} SQ[{p.TQ * pd}], SO[{p.TQ * pe}], SK[{p.KT * pd}], SKt[{D * ps}], SV[{p.KT * pe}];
  const int gt = {-(-p.T // p.TQ)}, vg = blockIdx.x / gt, t0 = blockIdx.x % gt * {p.TQ};
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int row0 = t0 + warp * 16 + g;           // this thread's rows: row0 and row0 + 8
  float L[2], Dl[2], dq[{D // 8}][4], s[{p.KT // 8}][4], dp[{p.KT // 8}][4];
  #pragma unroll
  for (int i = 0; i < {D // 8 * 4}; i++) dq[i >> 2][i & 3] = 0.0f;
  for (int r = 0; r < 2; r++) {{
    const int vt = row0 + 8 * r;
{_row_stats(em, p, params, "    ", "L[r]", "Dl[r]", f"vt < {p.T}")}
  }}
{kv(p.TQ, D, p.q, f"SQ[i * {pd} + j]", f"const int vt = t0 + i;", "const int vd = j;", f"vt < {p.T} && vd < {p.D}")}
{kv(p.TQ, E, p.do, f"SO[i * {pe} + j]", f"const int vt = t0 + i;", "const int ve = j;", f"vt < {p.T} && ve < {p.E}")}
  for (int s0 = 0; s0 < {f"uc_imin({p.S}, t0 + {p.TQ})" if p.causal else p.S}; s0 += {p.KT}) {{
{kv(p.KT, D, p.k, f"SK[i * {pd} + j]", "const int vs = s0 + i;", "const int vd = j;", f"vs < {p.S} && vd < {p.D}")}
{kv(p.KT, D, p.k, f"SKt[j * {ps} + i]", "const int vs = s0 + i;", "const int vd = j;", f"vs < {p.S} && vd < {p.D}")}
{kv(p.KT, E, p.v, f"SV[i * {pe} + j]", "const int vs = s0 + i;", "const int ve = j;", f"vs < {p.S} && ve < {p.E}")}
    __syncthreads();
{_mma_rows("s", p.KT // 8, f"SQ + warp * 16 * {pd}", pd, "SK", pd, D, "    ")}
{_mma_rows("dp", p.KT // 8, f"SO + warp * 16 * {pe}", pe, "SV", pe, E, "    ")}
    #pragma unroll
    for (int i = 0; i < {p.KT // 2}; i++) {{       // s <- dS = P (dP - delta)
      const int r = (i >> 1) & 1, key = s0 + (i >> 2) * 8 + 2 * t + (i & 1);
      const bool keep = key < {p.S}{" && key <= row0 + 8 * r" if p.causal else ""};
      const float pv = keep ? expf(s[i >> 2][i & 3] * {sc} - L[r]) : 0.0f;
      s[i >> 2][i & 3] = pv * (dp[i >> 2][i & 3] - Dl[r]);
    }}
{_mma_frag("dq", D // 8, "s", p.KT, "SKt", ps, h, "    ")}
    __syncthreads();
  }}
  #pragma unroll
  for (int i = 0; i < {D // 8 * 4}; i++) {{
    const int r = (i >> 1) & 1, vt = row0 + 8 * r, vd = (i >> 2) * 8 + 2 * t + (i & 1);
    if (vt < {p.T} && vd < {p.D}) {{
      const float acc = dq[i >> 2][i & 3] * {sc};
{_store(em, p, params, "      ")}
    }}
  }}
"""
  return src.replace("{half}", str(p.half))


def attention_bwd_smem_base(p: AttentionPlan) -> int:
  """Byte offset of the bulk dq staging slabs in the backward's dynamic shared memory."""
  from .opt_gpu import attention_dq_stage_pad
  return 2 * (p.TQ * (p.D + 8) + p.TQ * (p.E + 8) + 2 * p.KT * (p.D + 8) + 2 * p.KT * (p.E + 8)) + 16 * p.KT + \
    2 * p.TQ * (p.KT + 8) + attention_dq_stage_pad(p)


def _dkv_rows_epilogue(em: _Emitter, p: AttentionPlan, pd: int, pe: int, KT: int) -> str:
  """dkv's epilogue when [dK | dV] rows are contiguous f32 (AttentionPlan.rows_out): the block's TQ rows of D + E
  floats are one run in memory.  Each thread writes its values into shared memory in that layout (over the loop's
  dead tiles), then one thread copies the run out with one bulk copy.  The per-element stores it replaces wrote
  512-byte rows 4 bytes at a time (57 of the kernel's 450 us on GPT-2's shape).  Same values as the stores."""
  TQ, D, E = p.TQ, p.D, p.E
  W, dt = D + E, p.alloc.dtype
  c0, cg = p.rows_out
  es, ty = dt.itemsize, ("float" if dt == dtypes.f32 else "unsigned short")
  cv = (lambda x: x) if dt == dtypes.f32 else (lambda x: f"{_FROM_F32[dt]}({x})")   # the stores' own cast
  assert TQ * W * es <= 2 * (TQ * pd + TQ * pe + 2 * KT * pd + 2 * KT * pe) and (TQ * W * es) % 16 == 0
  sync = 'asm volatile("bar.sync 0, 256;" ::: "memory");' if p.ws else "__syncthreads();"
  return f"""  {{
    {ty} *stg = ({ty} *)uc_smem_raw;   // [TQ keys][D + E] over the loop's tiles (all reads done)
    {sync}
    {"const int warp = threadIdx.x >> 5;" if p.ws else ""}
    const int lr = warp * 16 + g;                // the thread's first row in the block
    #pragma unroll
    for (int i = 0; i < {D // 8 * 4}; i++) {{
      const int r = (i >> 1) & 1, c = (i >> 2) * 8 + 2 * t + (i & 1);
      stg[(lr + 8 * r) * {W} + c] = {cv(f"acc1[i >> 2][i & 3] * {_const(dtypes.f32, p.D ** -0.5)}")};
    }}
    #pragma unroll
    for (int i = 0; i < {E // 8 * 4}; i++) {{
      const int r = (i >> 1) & 1, c = (i >> 2) * 8 + 2 * t + (i & 1);
      stg[(lr + 8 * r) * {W} + {D} + c] = {cv("acc2[i >> 2][i & 3]")};
    }}
    {ty} *dst = ({ty} *){em.buf[p.alloc.id]} + ({c0}ll + {cg}ll * vg + (long long)k0 * {W});
#ifdef UC_CUDA_EMU
    {sync}
    for (int i = threadIdx.x; i < {TQ * W}; i += blockDim.x) dst[i] = stg[i];
#else
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic-proxy writes -> the bulk copy's reads
    {sync}
    if (threadIdx.x == 0) {{
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"((unsigned)__cvta_generic_to_shared(stg)), "r"({TQ * W * es}) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // shared memory stays until it is read
    }}
#endif
  }}
"""


def _attention_bwd_pipe(em: _Emitter, p: AttentionPlan, params) -> str:
  """dq / dkv with q, k, v, dO read straight from half buffers (AttentionPlan.direct).  The block's own rows (Q and
  dO for dq; K and V for dkv) are copied once and kept as A fragments in registers; the streamed side comes in
  64-row tiles, two stages deep, with cp.async.  Products whose B operand is the streamed tile transposed (dQ += dS K,
  dV += P^T dO, dK += dS^T Q) read it with ldmatrix.trans: no transposed copies.  exp2 with log2(e) folded in."""
  em.bind(vg=p.vg, vt=p.vt, vs=p.vs, vd=p.vd, ve=p.ve, acc=p.acc)
  dq = p.mode == "dq"
  KT, D, E, TQ = p.KT, p.D, p.E, p.TQ
  pd, pe, h = D + 8, E + 8, _FROM_F32[p.half]
  (qid, qb, qrs), (kid, kb, krs), (vid, vb, vrs), (oid, ob, ors) = p.direct
  l2e = 1.4426950408889634
  sc2 = _const(dtypes.f32, p.D ** -0.5 * l2e)
  bases = "\n".join(em.emit(expr_stmts([qb, kb, vb, ob], params), "  ", set(), True))
  ptr = lambda pid, b: f"(const unsigned short *){em.buf[pid]} + (long long)({em.ref(b)})"
  copy = lambda dst, pitch, src, rs, rows, w, row0: f"""\
    {_chunks(rows * (w // 8), em.block)}
      const int r = c / {w // 8}, q = c % {w // 8} * 8;
      uc_cp16({dst} + r * {pitch} + q, {src} + {rs}ll * ({row0} + r) + q);
    }}"""
  # own rows (fixed) and streamed rows: (name, pitch, ptr, row stride, width)
  own = [("SA", pd, "gq", qrs, D), ("SB", pe, "go", ors, E)] if dq else [("SA", pd, "gk", krs, D), ("SB", pe, "gv", vrs, E)]
  strm = [("SX", pd, "gk", krs, D), ("SY", pe, "gv", vrs, E)] if dq else [("SX", pd, "gq", qrs, D), ("SY", pe, "go", ors, E)]
  # timing experiments only (results invalid): UC_ATTN_BWD_SKIP=stats,atomics,dq,exp (any subset)
  skip = set(os.environ.get("UC_ATTN_BWD_SKIP", "").split(","))
  stats_body = ("      SL[ST][i] = 0.0f; SD[ST][i] = 0.0f;" if "stats" in skip else
                _row_stats(em, p, params, "      ", "SL[ST][i]", "SD[ST][i]", f"vt < {p.T}", " * " + _const(dtypes.f32, l2e)))
  stats = "" if dq else f"""
    for (int i = threadIdx.x; i < {KT}; i += {em.block}) {{
      const int vt = S0 + i;
{stats_body}
    }}"""
  issue = lambda st, s0: "\n".join(copy(f"{n}[{st}]", pt, g, rs, KT, w, s0) for n, pt, g, rs, w in strm) + stats.replace("ST", st).replace("S0", s0)
  row_own = "t0" if dq else "k0"
  first = "0"
  if dq:
    nkt = f"(t0 + {TQ} + {KT - 1}) / {KT}" if p.causal else str(p.S // KT)
    kt0 = "0"
  else:
    nkt = str(p.T // KT)
    kt0 = f"k0 / {KT}" if p.causal else "0"
  # dq: rows are queries (row0), columns keys; dkv: rows keys (key0), columns queries
  if dq:
    keep = f"key <= row0 + 8 * r" if p.causal else "true"
    col = "const int key = s0 + (i >> 2) * 8 + 2 * t + (i & 1);"
    pexpr = "uc_ex2(fmaf(s[i >> 2][i & 3], {sc2}, -L2[r]))"
    dsexpr = "pv * (dp[i >> 2][i & 3] - Dl[r])"
  else:
    keep = f"row0 + 8 * r <= qq" if p.causal else "true"
    col = "const int ql = (i >> 2) * 8 + 2 * t + (i & 1), qq = s0 + ql;"
    pexpr = "uc_ex2(fmaf(s[i >> 2][i & 3], {sc2}, -SL[st][ql]))"      # SL: lse in log2 units, scaled when staged
    dsexpr = "pv * (dp[i >> 2][i & 3] - SD[st][ql])"
  pexpr = pexpr.replace("{sc2}", sc2)
  if "exp" in skip:
    pexpr = "s[i >> 2][i & 3]"
  def frag_mma(acc, n, src, tile, pitch):           # acc[i] += F (KT wide, from C fragments) x tile[k][n] (ldmatrix.trans)
    return f"""\
    #pragma unroll
    for (int j = 0; j < {KT // 16}; j++) {{
      unsigned a[4], b[4];
      #pragma unroll
      for (int r = 0; r < 4; r++) a[r] = {h}x2({src}[2 * j + (r >> 1)][2 * (r & 1)], {src}[2 * j + (r >> 1)][2 * (r & 1) + 1]);
      #pragma unroll
      for (int i = 0; i < {n}; i += 2) {{
        uc_load_bt4(b, {tile} + j * 16 * {pitch} + i * 8, {pitch}, lane);
        uc_mma_{p.half}({acc}[i], a, b); uc_mma_{p.half}({acc}[i + 1], a, b + 2);
      }}
    }}"""
  def rows_mma(acc, af, nk16, tile, pitch):        # acc[j] = A (registers) x tile^T, tile [col][k]
    return f"""\
    #pragma unroll
    for (int i = 0; i < {KT // 2}; i++) {acc}[i >> 2][i & 3] = 0.0f;
    #pragma unroll
    for (int d = 0; d < {nk16}; d++) {{
      #pragma unroll
      for (int j = 0; j < {KT // 8}; j += 2) {{
        unsigned b[4];
        uc_load_b4(b, {tile} + j * 8 * {pitch} + d * 16, {pitch}, lane);
        uc_mma_{p.half}({acc}[j], {af}[d], b); uc_mma_{p.half}({acc}[j + 1], {af}[d], b + 2);
      }}
    }}"""
  if dq:
    head_stats = f"""  float L2[2], Dl[2];
  for (int r = 0; r < 2; r++) {{
    const int vt = row0 + 8 * r;
{_row_stats(em, p, params, "    ", "L2[r]", "Dl[r]", f"vt < {p.T}")}
    L2[r] *= {_const(dtypes.f32, l2e)};
  }}"""
    accs = f"float acc1[{D // 8}][4];"
    zero = f"for (int i = 0; i < {D // 8 * 4}; i++) acc1[i >> 2][i & 3] = 0.0f;"
    upd = frag_mma("acc1", D // 8, "s", "SX[st]", pd)
    epi = f"""  #pragma unroll
  for (int i = 0; i < {D // 8 * 4}; i++) {{
    const int r = (i >> 1) & 1, vt = row0 + 8 * r, vd = (i >> 2) * 8 + 2 * t + (i & 1);
    const float acc = acc1[i >> 2][i & 3] * {_const(dtypes.f32, p.D ** -0.5)};
{_store(em, p, params, "    ")}
  }}"""
  else:
    head_stats = ""
    accs = f"float acc1[{D // 8}][4], acc2[{E // 8}][4];"
    zero = f"for (int i = 0; i < {D // 8 * 4}; i++) acc1[i >> 2][i & 3] = 0.0f;\n  for (int i = 0; i < {E // 8 * 4}; i++) acc2[i >> 2][i & 3] = 0.0f;"
    upd = frag_mma("acc2", E // 8, "s", "SY[st]", pe) + "\n" + frag_mma("acc1", D // 8, "dp", "SX[st]", pd)
    if p.dq_acc is not None and "dq" not in skip:
      dqa = em.buf[p.dq_acc.id]
      nq, W = KT // 16, TQ // 16                  # query slices of a tile; warps
      assert W % nq == 0 and D % (8 * (W // nq)) == 0, (TQ, KT, D)
      dw = D // (W // nq)                         # D columns per warp
      bulk = p.dq_bulk                            # warps of one query slice fill disjoint column groups of its slab
      assert not bulk or dw % 8 == 0, (TQ, KT, D)
      dc = min(dw, max(8, D // 2))                # columns per pass
      dq_loads = (f"""for (int i = 0; i < {dc // 8}; i += 2) {{
          unsigned b[4];
          uc_load_bt4(b, SA + j * 16 * {pd} + c0 + i * 8, {pd}, lane);
          uc_mma_{p.half}(dqp[i], a, b); uc_mma_{p.half}(dqp[i + 1], a, b + 2);
        }}""" if dc % 16 == 0 else f"""for (int i = 0; i < {dc // 8}; i++) {{
          unsigned b[2];
          uc_load_bt(b, SA + j * 16 * {pd} + c0 + i * 8, {pd}, lane);
          uc_mma_{p.half}(dqp[i], a, b);
        }}""")
      if bulk:   # accumulator order: (column group, lane, register) -> one 16-byte store per column group, no conflicts
        slab = f"{dqa} + ((long long)vg * {p.T // 16} + (s0 + qs) / 16) * {16 * D}"
        dq_out = f"""\
      #pragma unroll
      for (int i = 0; i < {dc // 8}; i++) {{
        const int o = ((c0 / 8 + i) * 32 + lane) * 4;
#ifdef UC_CUDA_EMU
        float *gd = {slab} + o;
        atomicAdd(gd, dqp[i][0]); atomicAdd(gd + 1, dqp[i][1]); atomicAdd(gd + 2, dqp[i][2]); atomicAdd(gd + 3, dqp[i][3]);
#else
        *(float4 *)(Sq + o) = float4{{dqp[i][0], dqp[i][1], dqp[i][2], dqp[i][3]}};
#endif
      }}"""
        dq_issue = f"""
#ifndef UC_CUDA_EMU
    {{  // the slab is complete: make it visible to the async proxy, then one lane adds it into dq_acc
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) {{
        const int qs = (warp % {nq}) * 16, o = (warp / {nq}) * {dw * 16};     // this warp's column groups
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], {dw * 64};"
                     :: "l"({slab} + o), "r"(uc_smem(Sq + o)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }}
    }}
#endif"""
        dq_wait = f"""
#ifndef UC_CUDA_EMU
    // this warp's staging slab (two, alternating by tile) was last read by the bulk reduce of two tiles ago
    if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
    __syncwarp();
#endif
    float *Sq = (float *)(uc_smem_raw + {attention_bwd_smem_base(p)}) + (st * {nq} + warp % {nq}) * {16 * D};"""
      else:
        dq_out = f"""\
      #pragma unroll
      for (int i = 0; i < {dc // 8}; i++) {{
        #pragma unroll
        for (int rr = 0; rr < 2; rr++) {{
          const int q = s0 + qs + g + 8 * rr, d = c0 + i * 8 + 2 * t;
          {"if (__float_as_uint(dqp[i][2 * rr]) == 0x7fffffffu) " if "atomics" in skip else ""}uc_red2({dqa} + ((long long)vg * {p.T} + q) * {D} + d, dqp[i][2 * rr], dqp[i][2 * rr + 1]);
        }}
      }}"""
        dq_issue = dq_wait = ""
      upd += f"""
    // fused dq (FlashAttention-2): dS^T of this warp's 16 keys -> shared; after the barrier warp w takes the tile's
    // queries 16 (w % {nq}) .. +16 and D columns [{dw} (w / {nq}), +{dw}), dq[q] += dS[q][keys] K[keys] with dS read
    // transposed (ldmatrix.trans) and K from the own rows (SA), then adds its block into dq_acc (f32): one add per
    // query row and key block, so more keys per block mean fewer atomics
    #pragma unroll
    for (int i = 0; i < {KT // 2}; i += 2) {{
      const int key = warp * 16 + g + 8 * ((i >> 1) & 1), ql = (i >> 2) * 8 + 2 * t;
      *(unsigned *)&SdS[key * {KT + 8} + ql] = {h}x2(dp[i >> 2][i & 3], dp[i >> 2][(i & 3) + 1]);
    }}
    __syncthreads();{dq_wait}
    #pragma unroll
    for (int hc = 0; hc < {dw // dc}; hc++) {{           // at most D/2 columns at a time: fewer live accumulators
      const int qs = (warp % {nq}) * 16, c0 = (warp / {nq}) * {dw} + hc * {dc};
      float dqp[{dc // 8}][4];
      #pragma unroll
      for (int i = 0; i < {dc // 8 * 4}; i++) dqp[i >> 2][i & 3] = 0.0f;
      #pragma unroll
      for (int j = 0; j < {TQ // 16}; j++) {{
        unsigned a[4];
        uc_load_at(a, SdS + j * 16 * {KT + 8} + qs, {KT + 8}, lane);
        #pragma unroll
        {dq_loads}
      }}
{dq_out}
    }}{dq_issue}"""
    epi = f"""  #pragma unroll
  for (int i = 0; i < {D // 8 * 4}; i++) {{
    const int r = (i >> 1) & 1, vs = row0 + 8 * r, vd = (i >> 2) * 8 + 2 * t + (i & 1);
    const float acc = acc1[i >> 2][i & 3] * {_const(dtypes.f32, p.D ** -0.5)};
{_store_at(em, p, params, p.idx, "    ")}
  }}
  #pragma unroll
  for (int i = 0; i < {E // 8 * 4}; i++) {{
    const int r = (i >> 1) & 1, vs = row0 + 8 * r, ve = (i >> 2) * 8 + 2 * t + (i & 1);
    const float acc = acc2[i >> 2][i & 3];
{_store_at(em, p, params, p.idx2, "    ")}
  }}"""
    if p.rows_out:
      epi = _dkv_rows_epilogue(em, p, pd, pe, KT)
  # in dq, s <- dS; in dkv, s <- P^T and dp <- dS^T
  def softmax_loop(keep: str, ind: str) -> str:
    return f"""\
{ind}#pragma unroll
{ind}for (int i = 0; i < {KT // 2}; i++) {{
{ind}  const int r = (i >> 1) & 1; {col}
{ind}  const float pv = {f"({keep}) ? {pexpr} : 0.0f" if keep != "true" else pexpr};
{ind}  {"s[i >> 2][i & 3] = " + dsexpr + ";" if dq else "s[i >> 2][i & 3] = pv; dp[i >> 2][i & 3] = " + dsexpr + ";"}
{ind}}}"""
  if p.causal:   # only tiles that straddle the diagonal need the mask: the others skip the per-score key compare
    below = f"s0 + {KT - 1} <= {row_own} + warp * 16" if dq else f"{row_own} + warp * 16 + 15 <= s0"
    softmax = f"""\
    if ({below}) {{
{softmax_loop("true", "      ")}
    }} else {{
{softmax_loop(keep, "      ")}
    }}"""
  else:
    softmax = softmax_loop("true", "    ")
  rows = "TQ"
  stat_decl = "" if dq else f"""
  float (*SL)[{KT}] = (float (*)[{KT}])&SY[2][0], (*SD)[{KT}] = SL + 2;"""
  fuse = not dq and p.dq_acc is not None
  drain = """
#ifndef UC_CUDA_EMU
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");    // dq_acc complete before exit
#endif""" if fuse and p.dq_bulk and "dq" not in skip else ""
  pq = KT + 8
  if fuse:                                       # the dS^T tile, for dq += dS K
    stat_decl += f"""
  unsigned short *SdS = (unsigned short *)(SL + 4);      // [TQ keys][KT queries + 8]"""
  return f"""\
  extern __shared__ __align__(16) unsigned char uc_smem_raw[];       // attention_bwd_smem() bytes
  unsigned short *SA = (unsigned short *)uc_smem_raw, *SB = SA + {TQ * pd};
  unsigned short (*SX)[{KT * pd}] = (unsigned short (*)[{KT * pd}])(SB + {TQ * pe});
  unsigned short (*SY)[{KT * pe}] = (unsigned short (*)[{KT * pe}])&SX[2][0];{stat_decl}
  {f"const int gb = {p.T // TQ}, vg = blockIdx.x % {p.G}, t0 = (gb - 1 - blockIdx.x / {p.G}) * {TQ};   // longest first"
    if dq and p.causal else
    f"const int gb = {(p.T if dq else p.S) // TQ}, vg = blockIdx.x / gb, {row_own} = blockIdx.x % gb * {TQ};"}
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int row0 = {row_own} + warp * 16 + g;      // this thread's rows: row0 and row0 + 8
{bases}
  const unsigned short *gq = {ptr(qid, qb)}, *gk = {ptr(kid, kb)}, *gv = {ptr(vid, vb)}, *go = {ptr(oid, ob)};
{head_stats}
  {accs}
  #pragma unroll
  {zero}
{copy("SA", pd, own[0][2], own[0][3], TQ, D, row_own)}
{copy("SB", pe, own[1][2], own[1][3], TQ, E, row_own)}
  const int kt0 = {kt0}, nkt = {nkt};
{issue("0", f"kt0 * {KT}")}
  uc_cp_commit();
  unsigned af[{D // 16}][4], bf[{E // 16}][4];      // own rows as A fragments, loaded once
  float s[{KT // 8}][4], dp[{KT // 8}][4];
  for (int kt = kt0; kt < nkt; kt++) {{
    const int st = (kt - kt0) & 1, s0 = kt * {KT};
    if (kt + 1 < nkt) {{
{issue("st ^ 1", "s0 + " + str(KT))}
      uc_cp_commit();
      uc_cp_wait<1>();
    }} else {{
      uc_cp_wait<0>();
    }}
    __syncthreads();
    if (kt == kt0) {{
      #pragma unroll
      for (int d = 0; d < {D // 16}; d++) uc_load_a(af[d], SA + warp * 16 * {pd} + d * 16, {pd}, lane);
      #pragma unroll
      for (int e = 0; e < {E // 16}; e++) uc_load_a(bf[e], SB + warp * 16 * {pe} + e * 16, {pe}, lane);
    }}
{rows_mma("s", "af", D // 16, "SX[st]", pd)}
{rows_mma("dp", "bf", E // 16, "SY[st]", pe)}
{softmax}
{upd}
    __syncthreads();
  }}{drain}
{epi}
"""


def _attention_wgmma_dkv(em: _Emitter, p: AttentionPlan, params) -> str:
  """The Hopper fused backward (dkv + dq, FlashAttention-2's algorithm on wgmma): one warpgroup owns 64 keys (K, V
  rows in shared memory) and streams 64-query tiles of Q, dO, lse and delta, two stages deep.  Per tile:
    S^T = K Q^T, dP^T = V dO^T          wgmma, A = own rows, B = the tile (both K-major, straight from shared)
    P^T = exp2(S^T c - L), dS^T = P^T (dP^T - delta)        on the accumulators
    dV += P^T dO, dK += dS^T Q           wgmma, A = P^T / dS^T in registers, B = the tile MN-major (transposed)
    dQ_part = dS K                       wgmma, A = dS^T written to shared by stmatrix (MN-major), B = own K rows
  then dQ_part is added into dq_acc (f32) with atomics, one add per query row, column pair and 64 keys.  With
  mma.sync each warp re-read the streamed tiles through ldmatrix for every product; wgmma reads them once per
  warpgroup.  Shared (from a 1024-aligned base, 128-byte swizzled rows): K, V, Q[2], dO[2], dS^T, then lse/delta."""
  em.bind(vg=p.vg, vt=p.vt, vs=p.vs, vd=p.vd, ve=p.ve, acc=p.acc)
  KT, D, E, TQ = p.KT, p.D, p.E, p.TQ
  assert D == 64 and E == 64 and TQ == 64 and KT == 64 and p.dq_acc is not None
  half, h = ("bf16" if p.half == dtypes.bf16 else "f16"), _FROM_F32[p.half]
  (qid, qb, qrs), (kid, kb, krs), (vid, vb, vrs), (oid, ob, ors) = p.direct
  l2e = 1.4426950408889634
  sc2 = _const(dtypes.f32, p.D ** -0.5 * l2e)
  bases = "\n".join(em.emit(expr_stmts([qb, kb, vb, ob], params), "  ", set(), True))
  ptr = lambda pid, b: f"(const unsigned short *){em.buf[pid]} + (long long)({em.ref(b)})"
  copy = lambda off, src, rs, row0: f"""\
    {_chunks(64 * 8, 128)}
      const int r = c >> 3, q = c & 7;
      uc_cp16(smem + {off} + r * 128 + ((q ^ (r & 7)) << 4), {src} + {rs}ll * ({row0} + r) + q * 8);
    }}"""
  OK_, OV, OQ, OO, OS, OL = 0, 8192, 16384, 32768, 49152, 57344       # byte offsets
  stats = f"""
    for (int i = threadIdx.x; i < 64; i += 128) {{
      const int vt = S0 + i;
{_row_stats(em, p, params, "      ", "SL[ST][i]", "SD[ST][i]", f"vt < {p.T}", " * " + _const(dtypes.f32, l2e))}
    }}"""
  copies = lambda st, s0: copy(f"{OQ} + {st} * 8192", "gq", qrs, s0) + "\n" + copy(f"{OO} + {st} * 8192", "go", ors, s0)
  issue = lambda st, s0: copies(st, s0) + stats.replace("ST", st).replace("S0", s0)
  prefetch = f"""
    if (threadIdx.x < 64) {{                    // the next tile's lse and delta: stored after this tile's math
      const int vt = s0 + 64 + threadIdx.x;
{_row_stats(em, p, params, "      ", "nl", "nd", f"vt < {p.T}", " * " + _const(dtypes.f32, l2e))}
    }}"""
  bulk = p.dq_bulk
  skip = set(os.environ.get("UC_ATTN_BWD_SKIP", "").split(","))   # timing only (results invalid): dq, copy
  phases = os.environ.get("UC_ATTN_PHASES") == "1"       # timing only: cycles per phase, printed by three blocks
  mark = (lambda i: f"\n#ifndef UC_CUDA_EMU\n    if (threadIdx.x == 0) {{ const long long c = clock64(); uc_ph[{i}] += c - pc; pc = c; }}\n#endif") if phases else (lambda i: "")
  OB = 7 * 8192 + 4 * 64 * 4                    # bulk dq: one 16 x 64 f32 slab per warp (accumulator order)
  keep = "row0 + 8 * r <= qq" if p.causal else "true"
  def softmax_loop(keep: str, ind: str) -> str:
    pv = f"uc_ex2(fmaf(s[i >> 2][i & 3], {sc2}, -SL[st][ql]))"
    return f"""\
{ind}#pragma unroll
{ind}for (int i = 0; i < 32; i++) {{
{ind}  const int r = (i >> 1) & 1, ql = (i >> 2) * 8 + 2 * t + (i & 1), qq = s0 + ql;
{ind}  const float pv = {f"({keep}) ? {pv} : 0.0f" if keep != "true" else pv};
{ind}  s[i >> 2][i & 3] = pv; dp[i >> 2][i & 3] = pv * (dp[i >> 2][i & 3] - SD[st][ql]);
{ind}}}"""
  softmax = (f"""\
    if (k0 + warp * 16 + 15 <= s0) {{            // the whole tile lies at or after this warp's keys: no mask
{softmax_loop("true", "      ")}
    }} else {{
{softmax_loop(keep, "      ")}
    }}""" if p.causal else softmax_loop("true", "    "))
  acc = lambda name: (lambda i: f"{name}[{i >> 2}][{i & 3}]")
  dqa = em.buf[p.dq_acc.id]
  order = (f"const int vg = blockIdx.x % {p.G}, k0 = blockIdx.x / {p.G} * 64;      // longest first: k0 = 0 has every query"
           if p.causal else f"const int gb = {p.S // 64}, vg = blockIdx.x / gb, k0 = blockIdx.x % gb * 64;")
  if bulk:        # the accumulator holds this warp's 16 queries x 64 columns in exactly the slab's order
    slab = f"{dqa} + ((long long)vg * {p.T // 16} + (s0 + warp * 16) / 16) * 1024"
    dq_out = f"""\
#ifdef UC_CUDA_EMU
    #pragma unroll
    for (int c = 0; c < 8; c++) {{
      float *gd = {slab} + (c * 32 + lane) * 4;
      atomicAdd(gd, dq[c][0]); atomicAdd(gd + 1, dq[c][1]); atomicAdd(gd + 2, dq[c][2]); atomicAdd(gd + 3, dq[c][3]);
    }}
#else
    {{
      float *Sq = (float *)(smem + {OB}) + warp * 1024;
      if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the last tile's slab was read
      __syncwarp();
      #pragma unroll
      for (int c = 0; c < 8; c++) *(float4 *)(Sq + (c * 32 + lane) * 4) = float4{{dq[c][0], dq[c][1], dq[c][2], dq[c][3]}};
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) {{
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 4096;"
                     :: "l"({slab}), "r"(uc_smem(Sq)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }}
    }}
#endif"""
    drain = """
#ifndef UC_CUDA_EMU
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");    // dq_acc complete before exit
#endif"""
  else:
    dq_out = f"""\
    #pragma unroll
    for (int i = 0; i < 32; i += 2) {{            // rows: the tile's queries; columns: D
      const int q = s0 + warp * 16 + g + 8 * ((i >> 1) & 1), d = (i >> 2) * 8 + 2 * t;
      uc_red2({dqa} + ((long long)vg * {p.T} + q) * {D} + d, dq[i >> 2][i & 3], dq[i >> 2][(i & 3) + 1]);
    }}"""
    drain = ""
  names = ["top->data", "S,dP wgmma", "softmax+pack", "stmatrix+sync", "dQ,dV,dK wgmma", "dq out", "wait+stats+sync", "cp.async issue"]
  start = ("\n#ifndef UC_CUDA_EMU\n  __shared__ long long uc_ph[8];     // thread 0's cycles per phase (registers would cost occupancy)\n"
           "  if (threadIdx.x == 0) for (int i = 0; i < 8; i++) uc_ph[i] = 0;\n"
           "  long long pc = clock64(), c0 = pc;\n#endif") if phases else ""
  # phase i is charged at mark i: mark 0 (loop top) closes the previous tile's cp.async issue; reorder for printing
  report = ("\n#ifndef UC_CUDA_EMU\n  if (threadIdx.x == 0 && (blockIdx.x == 0 || blockIdx.x == gridDim.x / 2 || blockIdx.x == gridDim.x - 1))\n"
            f'    printf("uc-phases block %d tiles %d total %lld | ' + " | ".join(f"{n} %lld" for n in names) + '\\n", blockIdx.x, nkt - kt0, '
            "clock64() - c0, " + ", ".join(f"uc_ph[{(i + 1) % 8}]" for i in range(8)) + ");\n#endif") if phases else ""
  epi = f"""  #pragma unroll
  for (int i = 0; i < 32; i++) {{
    const int r = (i >> 1) & 1, vs = row0 + 8 * r, vd = (i >> 2) * 8 + 2 * t + (i & 1);
    const float acc = acc1[i >> 2][i & 3] * {_const(dtypes.f32, p.D ** -0.5)};
{_store_at(em, p, params, p.idx, "    ")}
  }}
  #pragma unroll
  for (int i = 0; i < 32; i++) {{
    const int r = (i >> 1) & 1, vs = row0 + 8 * r, ve = (i >> 2) * 8 + 2 * t + (i & 1);
    const float acc = acc2[i >> 2][i & 3];
{_store_at(em, p, params, p.idx2, "    ")}
  }}"""
  return f"""\
  extern __shared__ __align__(1024) unsigned char uc_smem_raw[];   // attention_wgmma_bwd_smem() bytes (+1024 to align)
  unsigned char *smem = (unsigned char *)(((unsigned long long)uc_smem_raw + 1023) & ~1023ull);
  const unsigned sb = (unsigned)__cvta_generic_to_shared(smem);
  float (*SL)[64] = (float (*)[64])(smem + {OL}), (*SD)[64] = SL + 2;
  {order}
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int row0 = k0 + warp * 16 + g;           // this thread's keys: row0 and row0 + 8
{bases}
  const unsigned short *gq = {ptr(qid, qb)}, *gk = {ptr(kid, kb)}, *gv = {ptr(vid, vb)}, *go = {ptr(oid, ob)};
  float acc1[8][4], acc2[8][4];                  // dK, dV
  #pragma unroll
  for (int i = 0; i < 32; i++) {{ acc1[i >> 2][i & 3] = 0.0f; acc2[i >> 2][i & 3] = 0.0f; }}
{copy(OK_, "gk", krs, "k0")}
{copy(OV, "gv", vrs, "k0")}
  const int kt0 = {"k0 / 64" if p.causal else "0"}, nkt = {p.T // 64};{start}
{issue("0", "kt0 * 64")}
  uc_cp_commit();
  const uc_u64 dk_a = uc_wdesc(sb + {OK_}, 16, 1024), dv_a = uc_wdesc(sb + {OV}, 16, 1024);    // own rows, K-major
  const uc_u64 dk_b = uc_wdesc(sb + {OK_}, 8192, 1024), ds_a = uc_wdesc(sb + {OS}, 8192, 1024);  // MN-major
  for (int kt = kt0; kt < nkt; kt++) {{
    const int st = (kt - kt0) & 1, s0 = kt * 64;{mark(0)}
    float nl = 0.0f, nd = 0.0f;
    if (kt + 1 < nkt) {{
{"" if "copy" in skip else copies("(st ^ 1)", "s0 + 64")}{prefetch}
      uc_cp_commit();
      uc_cp_wait<1>();
    }} else {{
      uc_cp_wait<0>();
    }}
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // cp.async writes -> wgmma's (async proxy) reads
    __syncthreads();{mark(1)}
    float s[8][4], dp[8][4];                     // S^T then P^T; dP^T then dS^T (rows: keys, columns: queries)
    {{
      const uc_u64 dq_b = uc_wdesc(sb + {OQ} + st * 8192, 16, 1024), do_b = uc_wdesc(sb + {OO} + st * 8192, 16, 1024);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {{
        const uc_u64 da = dk_a + (uc_u64)(kk * 2), db = dq_b + (uc_u64)(kk * 2);
        {_wgmma(64, half, 0, 0, "kk", acc("s"))}
      }}
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {{
        const uc_u64 da = dv_a + (uc_u64)(kk * 2), db = do_b + (uc_u64)(kk * 2);
        {_wgmma(64, half, 0, 0, "kk", acc("dp"))}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }}{mark(2)}
{softmax}
    unsigned pa[4][4], sa[4][4];                 // P^T, dS^T as A fragments: queries 16 j .. 16 j + 15
    #pragma unroll
    for (int j = 0; j < 4; j++)
      #pragma unroll
      for (int r = 0; r < 4; r++) {{
        pa[j][r] = {h}x2(s[2 * j + (r >> 1)][2 * (r & 1)], s[2 * j + (r >> 1)][2 * (r & 1) + 1]);
        sa[j][r] = {h}x2(dp[2 * j + (r >> 1)][2 * (r & 1)], dp[2 * j + (r >> 1)][2 * (r & 1) + 1]);
      }}
{mark(3)}
    #pragma unroll
    for (int j = 0; j < 4; j++) {{               // dS^T -> shared [key][query]: a 16 x 16 block per stmatrix
      const int mi = lane >> 3, rr = warp * 16 + 8 * (mi & 1) + (lane & 7), cc = 16 * j + 8 * (mi >> 1);
      uc_stmatrix4(sb + {OS} + rr * 128 + (((cc >> 3) ^ (rr & 7)) << 4), sa[j]);
    }}
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // stmatrix writes -> wgmma's reads
    __syncthreads();{mark(4)}
    float dq[8][4];                              // dS K over this block's 64 keys: 64 queries x D
    {{
      const uc_u64 do_m = uc_wdesc(sb + {OO} + st * 8192, 8192, 1024), dq_m = uc_wdesc(sb + {OQ} + st * 8192, 8192, 1024);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {{          // dQ = dS[:, 16 kk..] K[16 kk.., :]: A = dS^T stored [key][query]
        const uc_u64 da = ds_a + (uc_u64)(kk * 128), db = dk_b + (uc_u64)(kk * 128);
        {_wgmma(64, half, 1, 1, "kk", acc("dq"))}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");   // dQ first, its own group: it goes out
      #pragma unroll                                                    // while dV and dK still run
      for (int j = 0; j < 4; j++) {{             // dV += P^T[:, 16 j..] dO[16 j.., :]: 16 query rows = 2048 bytes
        const uc_u64 db = do_m + (uc_u64)(j * 128);
        {_wgmma_ra(64, half, 1, acc("acc2"), "pa[j]")}
      }}
      #pragma unroll
      for (int j = 0; j < 4; j++) {{             // dK += dS^T[:, 16 j..] Q[16 j.., :]
        const uc_u64 db = dq_m + (uc_u64)(j * 128);
        {_wgmma_ra(64, half, 1, acc("acc1"), "sa[j]")}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    }}{mark(5)}
{"" if "dq" in skip else dq_out}{mark(6)}
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (kt + 1 < nkt && threadIdx.x < 64) {{ SL[st ^ 1][threadIdx.x] = nl; SD[st ^ 1][threadIdx.x] = nd; }}
    __syncthreads();                             // stage st and the dS^T tile are free for the next tile{mark(7)}
  }}{drain}{report}
{epi}
"""


def _attention_wgmma_dkv2(em: _Emitter, p: AttentionPlan, params) -> str:
  """The Hopper fused backward with 128 keys a block (FlashAttention-3's shape).  Two warpgroups each run
  _attention_wgmma_dkv's algorithm on their own 64 keys and share the streamed 64-query tiles of Q, dO, lse and delta
  (NST stages deep): half the loads per key.  They sum their dQ partials in shared memory before one bulk reduce per
  warp and tile adds the 128 keys' dQ into dq_acc: half the L2 adds per key (the single-warpgroup kernel spent 158 of
  its 454 us per layer on them).  Warpgroup 1 stores its partial in accumulator order and arrives at barrier 1;
  warpgroup 0 waits there, adds its own partial in place and issues the reduce, then before the block's end-of-tile
  barrier waits until the reduce of two tiles ago has read its buffer (the buffers alternate by tile).
  Shared (from a 1024-aligned base, 128-byte swizzled rows): K, V (128 rows each), Q[NST], dO[NST] (64 rows each),
  dS^T (128 rows: warpgroup w writes rows 64 w ..), lse/delta [NST][64] f32, two 16 KB dq buffers."""
  from .opt_gpu import attention_wgmma_bwd2_layout
  em.bind(vg=p.vg, vt=p.vt, vs=p.vs, vd=p.vd, ve=p.ve, acc=p.acc)
  KT, D, E, TQ = p.KT, p.D, p.E, p.TQ
  assert D == 64 and E == 64 and TQ == 128 and KT == 64 and p.dq_acc is not None and p.dq_bulk
  NST, (OK_, OV, OQ, OO, OS, OL, OB, _) = attention_wgmma_bwd2_layout(p)
  half, h = ("bf16" if p.half == dtypes.bf16 else "f16"), _FROM_F32[p.half]
  (qid, qb, qrs), (kid, kb, krs), (vid, vb, vrs), (oid, ob, ors) = p.direct
  l2e = 1.4426950408889634
  sc2 = _const(dtypes.f32, p.D ** -0.5 * l2e)
  bases = "\n".join(em.emit(expr_stmts([qb, kb, vb, ob], params), "  ", set(), True))
  ptr = lambda pid, b: f"(const unsigned short *){em.buf[pid]} + (long long)({em.ref(b)})"
  copy = lambda off, src, rs, row0, rows: f"""\
    {_chunks(rows * 8, 128, "loader") if p.ws and rows == 64 else _chunks(rows * 8, 256)}
      const int r = c >> 3, q = c & 7;
      uc_cp16(smem + {off} + r * 128 + ((q ^ (r & 7)) << 4), {src} + {rs}ll * ({row0} + r) + q * 8);
    }}"""
  stat = lambda dl, dd, vt: f"""
    if (threadIdx.x < 64) {{
      const int vt = {vt};
{_row_stats(em, p, params, "      ", dl, dd, f"vt < {p.T}", " * " + _const(dtypes.f32, l2e))}
    }}"""
  copies = lambda st, s0: copy(f"{OQ} + ({st}) * 8192", "gq", qrs, s0, 64) + "\n" + copy(f"{OO} + ({st}) * 8192", "go", ors, s0, 64)
  keep = "row0 + 8 * r <= qq" if p.causal else "true"
  def softmax_loop(keep: str, ind: str) -> str:
    pv = f"uc_ex2(fmaf(s[i >> 2][i & 3], {sc2}, -SL[st][ql]))"
    return f"""\
{ind}#pragma unroll
{ind}for (int i = 0; i < 32; i++) {{
{ind}  const int r = (i >> 1) & 1, ql = (i >> 2) * 8 + 2 * t + (i & 1), qq = s0 + ql;
{ind}  const float pv = {f"({keep}) ? {pv} : 0.0f" if keep != "true" else pv};
{ind}  s[i >> 2][i & 3] = pv; dp[i >> 2][i & 3] = pv * (dp[i >> 2][i & 3] - SD[st][ql]);
{ind}}}"""
  softmax = (f"""\
    if (kw + warp * 16 + 15 <= s0) {{           // the whole tile lies at or after this warp's keys: no mask
{softmax_loop("true", "      ")}
    }} else {{
{softmax_loop(keep, "      ")}
    }}""" if p.causal else softmax_loop("true", "    "))
  acc = lambda name: (lambda i: f"{name}[{i >> 2}][{i & 3}]")
  dqa = em.buf[p.dq_acc.id]
  slab = f"{dqa} + ((long long)vg * {p.T // 16} + (s0 + warp * 16) / 16) * 1024"
  order = (f"const int vg = blockIdx.x % {p.G}, k0 = blockIdx.x / {p.G} * 128;     // longest first: k0 = 0 has every query"
           if p.causal else f"const int gb = {p.S // 128}, vg = blockIdx.x / gb, k0 = blockIdx.x % gb * 128;")
  epi = f"""  #pragma unroll
  for (int i = 0; i < 32; i++) {{
    const int r = (i >> 1) & 1, vs = row0 + 8 * r, vd = (i >> 2) * 8 + 2 * t + (i & 1);
    const float acc = acc1[i >> 2][i & 3] * {_const(dtypes.f32, p.D ** -0.5)};
{_store_at(em, p, params, p.idx, "    ")}
  }}
  #pragma unroll
  for (int i = 0; i < 32; i++) {{
    const int r = (i >> 1) & 1, vs = row0 + 8 * r, ve = (i >> 2) * 8 + 2 * t + (i & 1);
    const float acc = acc2[i >> 2][i & 3];
{_store_at(em, p, params, p.idx2, "    ")}
  }}"""
  # The two consumers keep K/V resident. A dedicated producer streams Q,
  # dO and statistics. Each ring slot has a full and an empty barrier.
  # Producers may run ahead by NST slots, never overwrite a live tile.
  producer = ""
  if p.ws:
    if p.rows_out:
      epi = _dkv_rows_epilogue(em, p, D, E, KT)
    stream = copies("slot", "tile * 64")
    stats = stat("SL[slot][loader]", "SD[slot][loader]", "tile * 64 + loader").replace("threadIdx.x", "loader")
    producer = f"""
  if (wg == 2) {{
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;");
    const int loader = threadIdx.x - 256;
    for (int tile = kt0; tile < nkt; ++tile) {{
      const int slot = (tile - kt0) % NST;
      if (tile >= kt0 + NST) asm volatile("bar.sync %0, 384;" :: "r"(10 + slot) : "memory");
{stream}
      uc_cp_commit();
{stats}
      uc_cp_wait<0>();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.arrive %0, 384;" :: "r"(4 + slot) : "memory");
    }}
    return;
  }}
  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");
"""
    prefetch = """
  uc_cp_commit();
  uc_cp_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 0, 256;" ::: "memory");
"""
    ready = '    asm volatile("bar.sync %0, 384;" :: "r"(4 + st) : "memory");'
    release = """
    asm volatile("bar.sync 0, 256;" ::: "memory");
    if (kt + NST < nkt) asm volatile("bar.arrive %0, 384;" :: "r"(10 + st) : "memory");"""
  else:
    prefetch = f"""
  #pragma unroll
  for (int i = 0; i < NST - 1; i++) {{            // the first NST - 1 tiles; a group each (empty past the end)
    if (kt0 + i < nkt) {{
{copies("i", "(kt0 + i) * 64")}{stat("SL[i][threadIdx.x]", "SD[i][threadIdx.x]", "(kt0 + i) * 64 + threadIdx.x")}
    }}
    uc_cp_commit();
  }}
"""
    ready = f"""
    float nl = 0.0f, nd = 0.0f;                  // tile `ahead`'s lse and delta: stored after this tile's math
    if (ahead < nkt) {{
{copies("sa_", "ahead * 64")}{stat("nl", "nd", "ahead * 64 + threadIdx.x")}
    }}
    uc_cp_commit();                              // empty past the end: the wait below always leaves NST - 1 pending
    uc_cp_wait<NST - 1>();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // cp.async writes -> wgmma's (async proxy) reads
    __syncthreads();
"""
    release = """    if (ahead < nkt && threadIdx.x < 64) { SL[sa_][threadIdx.x] = nl; SD[sa_][threadIdx.x] = nd; }
    __syncthreads();                             // stage st, the dS^T tile and the dq buffer of tile kt - 1 are free"""
  return f"""\
  extern __shared__ __align__(1024) unsigned char uc_smem_raw[];   // attention_wgmma_bwd_smem() bytes (+1024 to align)
  unsigned char *smem = (unsigned char *)(((unsigned long long)uc_smem_raw + 1023) & ~1023ull);
  const unsigned sb = (unsigned)__cvta_generic_to_shared(smem);
  constexpr int NST = {NST};
  float (*SL)[64] = (float (*)[64])(smem + {OL}), (*SD)[64] = SL + NST;
  {order}
  const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, wg = threadIdx.x >> 7, g = lane >> 2, t = lane & 3;
  const int kw = k0 + 64 * wg, row0 = kw + warp * 16 + g;     // this warpgroup's keys; this thread's: row0, row0 + 8
{bases}
  const unsigned short *gq = {ptr(qid, qb)}, *gk = {ptr(kid, kb)}, *gv = {ptr(vid, vb)}, *go = {ptr(oid, ob)};
  const int kt0 = {"k0 / 64" if p.causal else "0"}, nkt = {p.T // 64};
{producer}
  float acc1[8][4], acc2[8][4];                  // dK, dV of this warpgroup's 64 keys
  #pragma unroll
  for (int i = 0; i < 32; i++) {{ acc1[i >> 2][i & 3] = 0.0f; acc2[i >> 2][i & 3] = 0.0f; }}
{copy(OK_, "gk", krs, "k0", 128)}
{copy(OV, "gv", vrs, "k0", 128)}
{prefetch}
  const uc_u64 dk_a = uc_wdesc(sb + {OK_} + wg * 8192, 16, 1024), dv_a = uc_wdesc(sb + {OV} + wg * 8192, 16, 1024);  // K-major
  const uc_u64 dk_b = uc_wdesc(sb + {OK_} + wg * 8192, 8192, 1024), ds_a = uc_wdesc(sb + {OS} + wg * 8192, 8192, 1024); // MN-major
  for (int kt = kt0; kt < nkt; kt++) {{
    const int st = (kt - kt0) % NST, s0 = kt * 64, ahead = kt + NST - 1, sa_ = (st + NST - 1) % NST;
{ready}
    float s[8][4], dp[8][4];                     // S^T then P^T; dP^T then dS^T (rows: keys, columns: queries)
    {{
      const uc_u64 dq_b = uc_wdesc(sb + {OQ} + st * 8192, 16, 1024), do_b = uc_wdesc(sb + {OO} + st * 8192, 16, 1024);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {{
        const uc_u64 da = dk_a + (uc_u64)(kk * 2), db = dq_b + (uc_u64)(kk * 2);
        {_wgmma(64, half, 0, 0, "kk", acc("s"))}
      }}
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {{
        const uc_u64 da = dv_a + (uc_u64)(kk * 2), db = do_b + (uc_u64)(kk * 2);
        {_wgmma(64, half, 0, 0, "kk", acc("dp"))}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }}
{softmax}
    unsigned pa[4][4], sa[4][4];                 // P^T, dS^T as A fragments: queries 16 j .. 16 j + 15
    #pragma unroll
    for (int j = 0; j < 4; j++)
      #pragma unroll
      for (int r = 0; r < 4; r++) {{
        pa[j][r] = {h}x2(s[2 * j + (r >> 1)][2 * (r & 1)], s[2 * j + (r >> 1)][2 * (r & 1) + 1]);
        sa[j][r] = {h}x2(dp[2 * j + (r >> 1)][2 * (r & 1)], dp[2 * j + (r >> 1)][2 * (r & 1) + 1]);
      }}
    #pragma unroll
    for (int j = 0; j < 4; j++) {{               // dS^T -> this warpgroup's 64 rows of shared [key][query]
      const int mi = lane >> 3, rr = warp * 16 + 8 * (mi & 1) + (lane & 7), cc = 16 * j + 8 * (mi >> 1);
      uc_stmatrix4(sb + {OS} + wg * 8192 + rr * 128 + (((cc >> 3) ^ (rr & 7)) << 4), sa[j]);
    }}
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // stmatrix writes -> wgmma's reads
    if (wg == 0) asm volatile("bar.sync 2, 128;" ::: "memory");     // this warpgroup's dS^T rows are complete
    else asm volatile("bar.sync 3, 128;" ::: "memory");
    float dq[8][4];                              // dS K over this warpgroup's 64 keys: 64 queries x D
    {{
      const uc_u64 do_m = uc_wdesc(sb + {OO} + st * 8192, 8192, 1024), dq_m = uc_wdesc(sb + {OQ} + st * 8192, 8192, 1024);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {{          // dQ = dS[:, 16 kk..] K[16 kk.., :]: A = dS^T stored [key][query]
        const uc_u64 da = ds_a + (uc_u64)(kk * 128), db = dk_b + (uc_u64)(kk * 128);
        {_wgmma(64, half, 1, 1, "kk", acc("dq"))}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");   // dQ first, its own group
      #pragma unroll
      for (int j = 0; j < 4; j++) {{             // dV += P^T[:, 16 j..] dO[16 j.., :]
        const uc_u64 db = do_m + (uc_u64)(j * 128);
        {_wgmma_ra(64, half, 1, acc("acc2"), "pa[j]")}
      }}
      #pragma unroll
      for (int j = 0; j < 4; j++) {{             // dK += dS^T[:, 16 j..] Q[16 j.., :]
        const uc_u64 db = dq_m + (uc_u64)(j * 128);
        {_wgmma_ra(64, half, 1, acc("acc1"), "sa[j]")}
      }}
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    }}
#ifdef UC_CUDA_EMU
    #pragma unroll
    for (int c = 0; c < 8; c++) {{
      float *gd = {slab} + (c * 32 + lane) * 4;
      atomicAdd(gd, dq[c][0]); atomicAdd(gd + 1, dq[c][1]); atomicAdd(gd + 2, dq[c][2]); atomicAdd(gd + 3, dq[c][3]);
    }}
#else
    {{                                           // warp w of both warpgroups holds queries 16 w .. 16 w + 15
      float *Sq = (float *)(smem + {OB}) + ((kt - kt0) & 1) * 4096 + warp * 1024;
      if (wg == 1) {{
        #pragma unroll
        for (int c = 0; c < 8; c++) *(float4 *)(Sq + (c * 32 + lane) * 4) = float4{{dq[c][0], dq[c][1], dq[c][2], dq[c][3]}};
        asm volatile("bar.arrive 1, 256;" ::: "memory");
      }} else {{
        asm volatile("bar.sync 1, 256;" ::: "memory");
        #pragma unroll
        for (int c = 0; c < 8; c++) {{
          float4 *o = (float4 *)(Sq + (c * 32 + lane) * 4), v = *o;
          v.x += dq[c][0]; v.y += dq[c][1]; v.z += dq[c][2]; v.w += dq[c][3];
          *o = v;
        }}
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) {{
          asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 4096;"
                       :: "l"({slab}), "r"(uc_smem(Sq)) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }}
      }}
    }}
#endif
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#ifndef UC_CUDA_EMU
    if (wg == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");   // the buffer of tile
#endif                                                                                          // kt - 1 is free
{release}
  }}
#ifndef UC_CUDA_EMU
  if (wg == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");    // dq_acc complete before exit
#endif
{epi}
"""

def _attention_dkv(em: _Emitter, p: AttentionPlan, params) -> str:
  """[dK | dV], one block per 64 keys, queries streamed: S^T = K Q^T, P^T = exp(S^T - L), dV += P^T dO,
  dP^T = V dO^T, dS^T = P^T (dP^T - delta), dK += dS^T Q / sqrt(D).  Causal: only queries at or after the keys."""
  em.bind(vg=p.vg, vt=p.vt, vs=p.vs, vd=p.vd, ve=p.ve, acc=p.acc)
  D, E = -(-p.D // 16) * 16, -(-p.E // 16) * 16
  pd, pe, pq, ct, h = D + 8, E + 8, p.KT + 8, "unsigned short", _FROM_F32[p.half]
  sc = _const(dtypes.f32, p.D ** -0.5)
  kv = lambda ns, nf, e, dst, slow, fast, lim, c=ct: em.stage(params, e, c, dst, slow, fast, lim, ns, nf)
  qrow, qlim = "const int vt = q0 + i;", f"vt < {p.T}"
  src = f"""\
  __shared__ __align__(16) {ct} SK[{p.TQ * pd}], SV[{p.TQ * pe}], SQ[{p.KT * pd}], SQt[{D * pq}], SO[{p.KT * pe}], SOt[{E * pq}];
  __shared__ float SL[{p.KT}], SD[{p.KT}];
  const int gs = {-(-p.S // p.TQ)}, vg = blockIdx.x / gs, k0 = blockIdx.x % gs * {p.TQ};
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int key0 = k0 + warp * 16 + g;           // this thread's keys: key0 and key0 + 8
  float dk[{D // 8}][4], dv[{E // 8}][4], s[{p.KT // 8}][4], dp[{p.KT // 8}][4];
  #pragma unroll
  for (int i = 0; i < {D // 8 * 4}; i++) dk[i >> 2][i & 3] = 0.0f;
  #pragma unroll
  for (int i = 0; i < {E // 8 * 4}; i++) dv[i >> 2][i & 3] = 0.0f;
{kv(p.TQ, D, p.k, f"SK[i * {pd} + j]", "const int vs = k0 + i;", "const int vd = j;", f"vs < {p.S} && vd < {p.D}")}
{kv(p.TQ, E, p.v, f"SV[i * {pe} + j]", "const int vs = k0 + i;", "const int ve = j;", f"vs < {p.S} && ve < {p.E}")}
  for (int q0 = {"k0" if p.causal else "0"}; q0 < {p.T}; q0 += {p.KT}) {{
{kv(p.KT, D, p.q, f"SQ[i * {pd} + j]", qrow, "const int vd = j;", f"{qlim} && vd < {p.D}")}
{kv(p.KT, D, p.q, f"SQt[j * {pq} + i]", qrow, "const int vd = j;", f"{qlim} && vd < {p.D}")}
{kv(p.KT, E, p.do, f"SO[i * {pe} + j]", qrow, "const int ve = j;", f"{qlim} && ve < {p.E}")}
{kv(p.KT, E, p.do, f"SOt[j * {pq} + i]", qrow, "const int ve = j;", f"{qlim} && ve < {p.E}")}
{kv(p.KT, 1, p.lse, "SL[i]", qrow, "", qlim, "float")}
{kv(p.KT, 1, p.delta, "SD[i]", qrow, "", qlim, "float")}
    __syncthreads();
{_mma_rows("s", p.KT // 8, f"SK + warp * 16 * {pd}", pd, "SQ", pd, D, "    ")}
{_mma_rows("dp", p.KT // 8, f"SV + warp * 16 * {pe}", pe, "SO", pe, E, "    ")}
    #pragma unroll
    for (int i = 0; i < {p.KT // 2}; i++) {{       // s <- P^T, dp <- dS^T
      const int r = (i >> 1) & 1, ql = (i >> 2) * 8 + 2 * t + (i & 1), qq = q0 + ql, key = key0 + 8 * r;
      const bool keep = qq < {p.T} && key < {p.S}{" && key <= qq" if p.causal else ""};
      const float pv = keep ? expf(s[i >> 2][i & 3] * {sc} - SL[ql]) : 0.0f;
      s[i >> 2][i & 3] = pv;
      dp[i >> 2][i & 3] = pv * (dp[i >> 2][i & 3] - SD[ql]);
    }}
{_mma_frag("dv", E // 8, "s", p.KT, "SOt", pq, h, "    ")}
{_mma_frag("dk", D // 8, "dp", p.KT, "SQt", pq, h, "    ")}
    __syncthreads();
  }}
  #pragma unroll
  for (int i = 0; i < {D // 8 * 4}; i++) {{
    const int r = (i >> 1) & 1, vs = key0 + 8 * r, vd = (i >> 2) * 8 + 2 * t + (i & 1);
    if (vs < {p.S} && vd < {p.D}) {{
      const float acc = dk[i >> 2][i & 3] * {sc};
{_store_at(em, p, params, p.idx, "      ")}
    }}
  }}
  #pragma unroll
  for (int i = 0; i < {E // 8 * 4}; i++) {{
    const int r = (i >> 1) & 1, vs = key0 + 8 * r, ve = (i >> 2) * 8 + 2 * t + (i & 1);
    if (vs < {p.S} && ve < {p.E}) {{
      const float acc = dv[i >> 2][i & 3];
{_store_at(em, p, params, p.idx2, "      ")}
    }}
  }}
"""
  return src.replace("{half}", str(p.half))


def _chunks(n: int, block: int, thread: str = "threadIdx.x") -> str:
  """The header of a loop over chunks c < n shared out among `block` threads.  When block divides n: that many
  passes, fully unrolled, c = threadIdx.x + pass * block -- the compiler then knows the trip count and folds each
  pass's address into constant offsets (the strided loop cost ~17 instructions per 16-byte copy)."""
  if n % block == 0:
    return f"#pragma unroll\n    for (int it = 0; it < {n // block}; it++) {{ const int c = {thread} + it * {block};"
  return f"for (int c = {thread}; c < {n}; c += {block}) {{"


def _vocab_epilogue(em, p, params, threads):
  """Apply the original projection-gradient expression to cached logits."""
  n = p.gradient
  stride = 1
  em.names[n.outs[-1]] = "(i + j)"
  for r in reversed(n.outs[:-1]):
    em.names[r] = f"((int(blockIdx.x) / {stride}) % {r.arg[0]})"
    stride *= r.arg[0]
  loaded = set()
  for u in n.val.toposort():
    if u.op is Ops.LOAD:
      bid = u.src[0].arg[0]
      names = {p.x: "h[j]", p.m: "uc_sm[0]", p.s: "uc_ss[0]"}
      em.names[u] = names.get(bid, f"{em.buf[bid]}[blockIdx.x]")
      loaded.add(u)
  body = em.emit(expr_stmts([n.val], params), "        ", loaded, True)
  return f"""
  __syncthreads();
  unsigned short *grad = {em.buf[n.alloc.id]} + (long long)blockIdx.x * {p.C};
  #pragma unroll
  for (int tile = 0; tile < packs; ++tile) {{
    const int i = (tile * {threads} + threadIdx.x) * 8;
    if (i < {p.C}) {{
      const unsigned short *h = (const unsigned short *)&cached[tile];
      uint4 result;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {{
{chr(10).join(body)}
        ((unsigned short *)&result)[j] = {em.ref(n.val)};
      }}
      *(uint4 *)(grad + i) = result;
    }}
  }}
"""


def _softmax_stats(em: _Emitter, p: RowStatsPlan, params) -> str:
  """RowStatsPlan: (max, sum of exp2((x - max) c)) of one row per block, one pass.  A pair (m, s) merges with
  (m', s') as (M, s exp2((m - M) c) + s' exp2((m' - M) c)), M = max(m, m'); a side with no elements yet (m = -inf,
  s = 0) contributes 0 -- guarded, since -inf - -inf is NaN.  Each thread folds 8 elements at a time: their own max,
  then one rescale of its running sum."""
  threads = em.block
  header = f"for (int i = threadIdx.x * 8; i < {p.C}; i += {threads * 8}) {{"
  cache = save = publish = epilogue = ""
  if p.gradient is not None:
    cache = f"constexpr int packs = {-(-p.C // (threads * 8))}; uint4 cached[packs];"
    header = f"""#pragma unroll
  for (int tile = 0; tile < packs; ++tile) {{
    const int i = (tile * {threads} + threadIdx.x) * 8;
    if (i >= {p.C}) continue;"""
    save = "cached[tile] = u;"
    publish = "uc_sm[0] = m; uc_ss[0] = s;"
    epilogue = _vocab_epilogue(em, p, params, threads)
  nw, c = threads // 32, _const(dtypes.f32, p.c)
  to_f32 = f"uc_{p.half}_to_f32"
  merge = lambda m, s, mo, so: f"""{{ const float M_ = fmaxf({m}, {mo});
      {s} = ({m} == -INFINITY ? 0.0f : {s} * exp2f(({m} - M_) * {c})) + ({mo} == -INFINITY ? 0.0f : {so} * exp2f(({mo} - M_) * {c}));
      {m} = M_; }}"""
  return f"""  const unsigned short *x = {em.buf[p.x]} + (long long)blockIdx.x * {p.C};
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float m = -INFINITY, s = 0.0f;
  {cache}
  {header}
    uint4 u = *(const uint4 *)(x + i); {save}
    const unsigned short *h = (const unsigned short *)&u;
    float v[8], mx = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{ v[j] = {to_f32}(h[j]); mx = fmaxf(mx, v[j]); }}
    const float M = fmaxf(m, mx);
    float t = 0.0f;
    if (M != -INFINITY) {{
      #pragma unroll
      for (int j = 0; j < 8; j++) t += exp2f((v[j] - M) * {c});
      s = (m == -INFINITY ? 0.0f : s * exp2f((m - M) * {c})) + t;
    }}
    m = M;
  }}
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {{
    const float mo = __shfl_xor_sync(0xffffffffu, m, o), so = __shfl_xor_sync(0xffffffffu, s, o);
    {merge("m", "s", "mo", "so")}
  }}
  __shared__ float uc_sm[{nw}], uc_ss[{nw}];
  if (lane == 0) {{ uc_sm[warp] = m; uc_ss[warp] = s; }}
  __syncthreads();
  if (warp == 0) {{
    m = lane < {nw} ? uc_sm[lane] : -INFINITY; s = lane < {nw} ? uc_ss[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {{
      const float mo = __shfl_xor_sync(0xffffffffu, m, o), so = __shfl_xor_sync(0xffffffffu, s, o);
      {merge("m", "s", "mo", "so")}
    }}
    if (lane == 0) {{ {em.buf[p.m]}[blockIdx.x] = m; {em.buf[p.s]}[blockIdx.x] = s; {publish} }}
  }}
{epilogue}
"""


# Programmatic dependent launch (runtime/cuda.py _PDL): a kernel is launched before the kernel ahead of it in the
# stream has finished, so it first waits for that grid (complete, its writes visible): griddepcontrol.wait, before
# any memory access.  Nothing calls griddepcontrol.launch_dependents, so each grid releases the next as its last
# block exits, and the next one's launch overlaps the end of this one.  H100, GPT-2 bf16 training: 400.4k/401.0k
# tok/s without PDL, 407.9k/409.5k with it.  Releasing the next grid earlier, at the start of every block (start) or
# after the wait (after), let waiting blocks sit on SMs for a whole kernel: 396.7k/396.0k and 400.0k/399.2k.
# sm_90 only; elsewhere, and in the emulator, nothing.  UC_PDL=0: off (here and in the runtime).
PDL_PROLOGUE = ("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n"
                '  asm volatile("griddepcontrol.wait;" ::: "memory");\n'
                "#endif\n") if os.environ.get("UC_PDL", "1") != "0" else ""


def render_launch(launch: Launch) -> str:
  k = launch.kernel
  em = _Emitter(launch)
  if isinstance(k.plan, GemmPlan):
    body, tc = _gemm(em, k.plan, k.params), k.plan.half is not None
  elif isinstance(k.plan, AttentionPlan):
    body, tc = _attention(em, k.plan, k.params), k.plan.half != dtypes.f32
  elif isinstance(k.plan, RowStatsPlan):
    body, tc = _softmax_stats(em, k.plan, k.params), False
  else:
    body, tc = "\n".join(em.emit(k.body, "  ", set(), False)) + "\n", False
  args = ", ".join([f"{_ctype(a.dtype)} *__restrict__ {em.buf[a.id]}" for a in k.params] +
                   [f"const __grid_constant__ uc_tmap tm{i}" for i in range(len(launch.tmaps))])
  wg_attn = isinstance(k.plan, AttentionPlan) and k.plan.wgmma
  hopper = HOPPER_PREAMBLE if launch.tmaps or wg_attn else ""
  bounds_ = f" __launch_bounds__({launch.block}, 1)" if launch.tmaps else ""
  if wg_attn:
    minb = os.environ.get("UC_ATTN_WGMMA_BWD_MINB" if k.plan.mode == "dkv" else "UC_ATTN_WGMMA_MINB", "")
    bounds_ = f" __launch_bounds__({launch.block}{', ' + minb if minb else ''})"
  elif isinstance(k.plan, AttentionPlan) and k.plan.direct is not None:
    # cap registers for more blocks per SM: measured on the H100, dq 126 -> 136 TF/s at 3 blocks, the forward +2% at
    # 4; dkv is slower capped (248 registers uncapped).  UC_ATTN_MINB_<MODE>=n overrides.
    fwd_minb = "4" if k.plan.R == 1 else "2"         # R = 2: ~170 registers (two tiles' S and O)
    minb = os.environ.get(f"UC_ATTN_MINB_{k.plan.mode.upper()}", {"dq": "3", "fwd": fwd_minb, "fwdlse": fwd_minb}.get(k.plan.mode))
    if minb:
      bounds_ = f" __launch_bounds__({launch.block}, {int(minb)})"
  src = f'{PREAMBLE}{TENSOR_CORE_PREAMBLE if tc else ""}{hopper}\nextern "C" __global__ void{bounds_} kernel({args}) {{\n{PDL_PROLOGUE}{body}}}\n'
  if int(os.environ.get("DEBUG", "0")) >= 2:
    print(f"=== DEBUG=2 CUDA {k.name}: grid {launch.grid}, block {launch.block} ===\n{src}", file=sys.stderr)
  return src
