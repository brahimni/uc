// Force-included before every generated kernel: CUDA C as plain C++.  See emu.cpp.
#pragma once
#include <math.h>
#include <string.h>
#include <utility>
#include <type_traits>

struct uc_dim3 { int x, y, z; };
enum { UC_OP_NONE, UC_OP_BARRIER, UC_OP_SHFL, UC_OP_LDMATRIX, UC_OP_MMA_BF16, UC_OP_MMA_F16 };
struct uc_thread {                       // one CUDA thread; the emulator owns it
  uc_dim3 tid, bid, bdim, gdim;
  int op, arg;                           // the synchronizing operation it waits in
  unsigned long long val;                // SHFL
  const void *in0, *in1; void *out;      // LDMATRIX, MMA
  void *sp; bool done;
};
typedef void (*uc_wait_fn)(uc_thread *);

#ifndef UC_EMU_CORE
static thread_local uc_thread *uc_self;  // the thread running now on this OS thread
static uc_wait_fn uc_wait_ptr;
static inline void uc_wait(int op, int arg) { uc_thread *me = uc_self; me->op = op; me->arg = arg; uc_wait_ptr(me); uc_self = me; }

#define __global__
#define __launch_bounds__(...)
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __shared__ static thread_local   /* an OS thread runs one block at a time */
#define __align__(n) __attribute__((aligned(n)))
#define threadIdx (uc_self->tid)
#define blockIdx (uc_self->bid)
#define blockDim (uc_self->bdim)
#define gridDim (uc_self->gdim)
#define __syncthreads() uc_wait(UC_OP_BARRIER, 0)

struct alignas(16) float4 { float x, y, z, w; };
struct uint4 { unsigned x, y, z, w; };    // no alignas: the emulator's shared arrays need not be 16-byte aligned
struct uint2 { unsigned x, y; };
static inline float __int_as_float(int i) { float f; memcpy(&f, &i, 4); return f; }
static inline int __float_as_int(float f) { int i; memcpy(&i, &f, 4); return i; }
template <class T> static inline T __shfl_xor_sync(unsigned mask, T v, int o) {
  uc_self->val = 0; memcpy(&uc_self->val, &v, sizeof(T));
  uc_wait(UC_OP_SHFL, mask == 0xffffffffu ? o : -1);
  T r; memcpy(&r, &uc_self->val, sizeof(T)); return r;
}
static inline void atomicAdd(int *p, int v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline void atomicAdd(unsigned *p, unsigned v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline void atomicAdd(unsigned long long *p, unsigned long long v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline void atomicAdd(float *p, float v) {
  float o, n;
  int oi = __atomic_load_n((int *)p, __ATOMIC_RELAXED), ni;
  do { memcpy(&o, &oi, 4); n = o + v; memcpy(&ni, &n, 4); } while (!__atomic_compare_exchange_n((int *)p, &oi, ni, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
}

// the renderer's inline-PTX helpers (its preamble skips them when UC_CUDA_EMU is defined)
static inline float uc_f16_to_f32(unsigned short h) { _Float16 x; memcpy(&x, &h, 2); return (float)x; }
static inline unsigned short uc_f32_to_f16(float f) { _Float16 x = (_Float16)f; unsigned short h; memcpy(&h, &x, 2); return h; }
static inline void uc_ld(unsigned *r, const unsigned short *p, int n) { uc_self->in0 = p; uc_self->out = r; uc_wait(UC_OP_LDMATRIX, n); }
static inline void uc_ldmatrix4(unsigned *r, const unsigned short *p) { uc_ld(r, p, 4); }
static inline void uc_ldmatrix2(unsigned *r, const unsigned short *p) { uc_ld(r, p, 2); }
static inline void uc_ldmatrix4t(unsigned *r, const unsigned short *p) { uc_ld(r, p, 4 + 8); }   // .trans: arg + 8
static inline void uc_ldmatrix2t(unsigned *r, const unsigned short *p) { uc_ld(r, p, 2 + 8); }
// cp.async: copies at once (the pipeline's waits order nothing more on the emulator)
static inline void uc_cp16(void *s, const void *g) { memcpy(s, g, 16); }
static inline void uc_cp_commit() {}
template <int N> static inline void uc_cp_wait() {}
static inline void uc_mma(int op, float *c, const unsigned *a, const unsigned *b) { uc_self->in0 = a; uc_self->in1 = b; uc_self->out = c; uc_wait(op, 0); }
static inline void uc_mma_bf16(float *c, const unsigned *a, const unsigned *b) { uc_mma(UC_OP_MMA_BF16, c, a, b); }
static inline void uc_mma_f16(float *c, const unsigned *a, const unsigned *b) { uc_mma(UC_OP_MMA_F16, c, a, b); }

template <class... A, size_t... I> static void uc_call(void (*f)(A...), void **p, std::index_sequence<I...>) { f(*(std::remove_reference_t<A> *)p[I]...); }
template <class... A> static void uc_invoke(void (*f)(A...), void **p) { uc_call(f, p, std::index_sequence_for<A...>{}); }
#define UC_EMU_EXPORTS \
  extern "C" void uc_emu_bind(uc_wait_fn w) { uc_wait_ptr = w; } \
  extern "C" void uc_emu_run(uc_thread *t, void **params) { uc_self = t; uc_invoke(kernel, params); }
#endif
