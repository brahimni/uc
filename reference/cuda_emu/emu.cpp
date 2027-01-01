// A stand-in for libcuda.so and libnvrtc.so, to run generated CUDA kernels on the CPU.  A test tool, not a backend.
//
// NVRTC side: "compiling" builds the source with clang++ behind shim.h, and the "PTX" is the path of the .so.
// Driver side: blocks run on a few OS threads, and every CUDA thread is a fiber that runs until it synchronizes.
// Warp operations (shuffle, ldmatrix, mma) execute once all 32 lanes have arrived at the same one.
//
// Strict where hardware is silent:
//   * the order of threads is shuffled between synchronization points: a missing __syncthreads() gives wrong results
//   * memory sits between unmapped pages, with canaries in the slack: out-of-bounds writes are reported
//   * fresh device memory is 0xFF bytes (NaN), so reading uninitialized memory shows up
//   * lanes in different warp operations, or exited threads, are launch errors
// Not modelled: performance, asynchrony, shared-memory limits, address spaces, PTX syntax (compile with real NVRTC for those).
#define UC_EMU_CORE
#include "shim.h"
#include <atomic>
#include <dlfcn.h>
#include <map>
#include <algorithm>
#include <chrono>
#include <mutex>
#include <numeric>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#define API extern "C" __attribute__((visibility("default")))

static int env_int(const char *n, int d) { const char *s = getenv(n); return s && *s ? atoi(s) : d; }

// ---------------------------------------------------------------- fibers
extern "C" void uc_switch(void **save, void *load);
extern "C" void uc_fiber_boot();
#if defined(__aarch64__)
__asm__(R"(
.text
.globl uc_switch
.type uc_switch,%function
uc_switch:
  sub sp, sp, #160
  stp x19, x20, [sp, #0]
  stp x21, x22, [sp, #16]
  stp x23, x24, [sp, #32]
  stp x25, x26, [sp, #48]
  stp x27, x28, [sp, #64]
  stp x29, x30, [sp, #80]
  stp d8, d9, [sp, #96]
  stp d10, d11, [sp, #112]
  stp d12, d13, [sp, #128]
  stp d14, d15, [sp, #144]
  mov x9, sp
  str x9, [x0]
  mov sp, x1
  ldp x19, x20, [sp, #0]
  ldp x21, x22, [sp, #16]
  ldp x23, x24, [sp, #32]
  ldp x25, x26, [sp, #48]
  ldp x27, x28, [sp, #64]
  ldp x29, x30, [sp, #80]
  ldp d8, d9, [sp, #96]
  ldp d10, d11, [sp, #112]
  ldp d12, d13, [sp, #128]
  ldp d14, d15, [sp, #144]
  add sp, sp, #160
  ret
.globl uc_fiber_boot
.type uc_fiber_boot,%function
uc_fiber_boot:
  mov x0, x19
  blr x20
  brk #0
)");
static void *fiber_stack(char *top, void (*fn)(uc_thread *), uc_thread *t) {
  void **sp = (void **)(top - 160);
  memset(sp, 0, 160);
  sp[0] = t; sp[1] = (void *)fn; sp[11] = (void *)uc_fiber_boot;
  return sp;
}
#elif defined(__x86_64__)
__asm__(R"(
.text
.globl uc_switch
uc_switch:
  push %rbp
  push %rbx
  push %r12
  push %r13
  push %r14
  push %r15
  mov %rsp, (%rdi)
  mov %rsi, %rsp
  pop %r15
  pop %r14
  pop %r13
  pop %r12
  pop %rbx
  pop %rbp
  ret
.globl uc_fiber_boot
uc_fiber_boot:
  mov %r12, %rdi
  call *%r13
  ud2
)");
static void *fiber_stack(char *top, void (*fn)(uc_thread *), uc_thread *t) {
  // 6 registers and the return address: after the ret, rsp = top, 16-aligned at uc_fiber_boot's call, so the
  // callee starts at rsp = 8 (mod 16) as the ABI says (clang keeps 16-byte vector spills there with movaps)
  void **sp = (void **)(top - 56);
  memset(sp, 0, 56);
  sp[2] = (void *)fn; sp[3] = t; sp[6] = (void *)uc_fiber_boot;
  return sp;
}
#else
#error "cuda_emu: add a context switch for this CPU"
#endif

struct Module { void (*run)(uc_thread *, void **); };
static thread_local void *sched_sp;
static thread_local Module *cur_mod;
static thread_local void **cur_params;
static void fiber_wait(uc_thread *t) { uc_switch(&t->sp, sched_sp); }
static void fiber_main(uc_thread *t) { cur_mod->run(t, cur_params); t->done = true; uc_switch(&t->sp, sched_sp); }

// ---------------------------------------------------------------- warp operations
static float half_to_f32(unsigned short h, int op) {
  if (op == UC_OP_MMA_F16) { _Float16 x; memcpy(&x, &h, 2); return (float)x; }
  unsigned u = (unsigned)h << 16; float f; memcpy(&f, &u, 4); return f;
}
static unsigned short half_of(const unsigned *regs, int i) { return (unsigned short)(regs[i / 2] >> (16 * (i & 1))); }

static const char *warp_op(uc_thread *w) {
  const int op = w[0].op, arg = w[0].arg;
  for (int l = 1; l < 32; l++) if (w[l].op != op || w[l].arg != arg) return "lanes of a warp wait in different operations";
  if (op == UC_OP_SHFL) {
    if (arg < 0 || arg > 31) return "bad shuffle mask or offset";
    unsigned long long v[32];
    for (int l = 0; l < 32; l++) v[l] = w[l ^ arg].val;
    for (int l = 0; l < 32; l++) w[l].val = v[l];
  } else if (op == UC_OP_LDMATRIX) {
    // PTX ISA, ldmatrix .m8n8.xN.b16: lanes 8i..8i+7 point at the rows of tile i; a group of four lanes receives a row
    // .trans (arg + 8): the same tiles, transposed: a group of four lanes receives a column
    const bool trans = arg & 8;
    const int n = arg & 7;
    unsigned short tile[4][8][8];
    for (int i = 0; i < n; i++)
      for (int r = 0; r < 8; r++) {
        if ((uintptr_t)w[8 * i + r].in0 % 16) return "ldmatrix row address is not 16-byte aligned";
        memcpy(tile[i][r], w[8 * i + r].in0, 16);
      }
    for (int l = 0; l < 32; l++)
      for (int i = 0; i < n; i++) {
        unsigned short pair[2] = {tile[i][l / 4][l % 4 * 2], tile[i][l / 4][l % 4 * 2 + 1]};
        if (trans) { pair[0] = tile[i][l % 4 * 2][l / 4]; pair[1] = tile[i][l % 4 * 2 + 1][l / 4]; }
        memcpy((unsigned *)w[l].out + i, pair, 4);
      }
  } else {
    // PTX ISA, "Matrix Fragments for mma.m16n8k16 with floating point type" (Figures 82, 84, 86)
    float A[16][16], B[16][8], C[16][8];
    for (int l = 0; l < 32; l++) {
      const int g = l >> 2, t = 2 * (l & 3);
      const unsigned *a = (const unsigned *)w[l].in0, *b = (const unsigned *)w[l].in1;
      const float *c = (const float *)w[l].out;
      for (int h = 0; h < 2; h++) {                       // the two halves of each register
        A[g][t + h] = half_to_f32(half_of(a, h), op);          A[g + 8][t + h] = half_to_f32(half_of(a, 2 + h), op);
        A[g][t + 8 + h] = half_to_f32(half_of(a, 4 + h), op);  A[g + 8][t + 8 + h] = half_to_f32(half_of(a, 6 + h), op);
        B[t + h][g] = half_to_f32(half_of(b, h), op);          B[t + 8 + h][g] = half_to_f32(half_of(b, 2 + h), op);
        C[g][t + h] = c[h];                                    C[g + 8][t + h] = c[2 + h];
      }
    }
    for (int m = 0; m < 16; m++)
      for (int k = 0; k < 16; k++)
        for (int n = 0; n < 8; n++) C[m][n] += A[m][k] * B[k][n];
    for (int l = 0; l < 32; l++) {
      const int g = l >> 2, t = 2 * (l & 3);
      float *c = (float *)w[l].out;
      c[0] = C[g][t]; c[1] = C[g][t + 1]; c[2] = C[g + 8][t]; c[3] = C[g + 8][t + 1];
    }
  }
  return nullptr;
}

// ---------------------------------------------------------------- one block
static const size_t STACK = 64 << 10;
struct Worker {
  std::vector<uc_thread> th;
  char *stacks = nullptr; size_t cap = 0;
  ~Worker() { if (stacks) munmap(stacks, cap * STACK); }

  const char *block(uc_dim3 bid, uc_dim3 bdim, uc_dim3 gdim, uint64_t seed) {
    const int n = bdim.x;
    if ((size_t)n > cap) {
      if (stacks) munmap(stacks, cap * STACK);
      stacks = (char *)mmap(nullptr, n * STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      cap = n;
    }
    th.assign(n, uc_thread{});
    for (int i = 0; i < n; i++) {
      th[i].tid = {i, 0, 0}; th[i].bid = bid; th[i].bdim = bdim; th[i].gdim = gdim;
      th[i].sp = fiber_stack(stacks + (i + 1) * STACK, fiber_main, &th[i]);
    }
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (;;) {
      s ^= s << 13; s ^= s >> 7; s ^= s << 17;          // a new order every round: random start, random stride
      int step = 1 + (int)(s >> 40) % n, i = (int)(s >> 8 & 0xffffff) % n;
      while (std::gcd(step, n) != 1) step = step % n + 1;
      for (int k = 0; k < n; k++, i = (i + step) % n) if (!th[i].done && th[i].op == UC_OP_NONE) uc_switch(&sched_sp, th[i].sp);
      int done = 0, barrier = 0;
      for (auto &t : th) { done += t.done; barrier += !t.done && t.op == UC_OP_BARRIER; }
      if (done == n) return nullptr;
      if (barrier == n) { for (auto &t : th) t.op = UC_OP_NONE; continue; }
      bool progress = false;
      for (int w = 0; w < n; w += 32) {
        int wait = 0, b = 0, d = 0;
        for (int i = w; i < w + 32 && i < n; i++) { d += th[i].done; b += !th[i].done && th[i].op == UC_OP_BARRIER; wait += !th[i].done && th[i].op > UC_OP_BARRIER; }
        if (!wait) continue;
        if (wait != 32) return d ? "a thread exited while its warp waits in a warp operation" : "part of a warp is in a warp operation, part in __syncthreads (or the block is not a multiple of 32)";
        if (const char *e = warp_op(&th[w])) return e;
        for (int i = w; i < w + 32; i++) th[i].op = UC_OP_NONE;
        progress = true;
      }
      if (!progress) return done ? "a thread exited while others wait in __syncthreads" : "deadlock";
    }
  }
};

// ---------------------------------------------------------------- driver API
struct Alloc { char *map; size_t len; size_t n; char *lo, *hi; };
static std::map<uint64_t, Alloc> allocs;
static std::mutex mu;
static const int GUARD = 4096 * 16;       // covers 64 KB pages

static bool canaries_ok() {
  std::lock_guard<std::mutex> g(mu);
  for (auto &[p, a] : allocs) {
    char *d = (char *)p;
    for (char *c = a.lo; c < d; c++) if (*c != (char)0xA5) { fprintf(stderr, "cuda_emu: write %ld bytes before a %zu-byte allocation\n", (long)(d - c), a.n); return false; }
    for (char *c = d + a.n; c < a.hi; c++) if (*c != (char)0xA5) { fprintf(stderr, "cuda_emu: write %ld bytes past a %zu-byte allocation\n", (long)(c - d - a.n), a.n); return false; }
  }
  return true;
}
static bool in_bounds(uint64_t p, size_t n) {
  std::lock_guard<std::mutex> g(mu);
  auto it = allocs.upper_bound(p);
  if (it == allocs.begin()) return false;
  --it;
  return p + n <= it->first + it->second.n;
}

enum { OK = 0, INVALID_VALUE = 1, OUT_OF_MEMORY = 2, INVALID_DEVICE = 101, NOT_FOUND = 500, LAUNCH_FAILED = 719 };
static const char *err_name(int e) {
  switch (e) { case INVALID_VALUE: return "CUDA_ERROR_INVALID_VALUE"; case OUT_OF_MEMORY: return "CUDA_ERROR_OUT_OF_MEMORY"; case INVALID_DEVICE: return "CUDA_ERROR_INVALID_DEVICE";
    case NOT_FOUND: return "CUDA_ERROR_NOT_FOUND"; case LAUNCH_FAILED: return "CUDA_ERROR_LAUNCH_FAILED"; default: return "CUDA_SUCCESS"; }
}
API int cuInit(unsigned) { return OK; }
API int cuGetErrorName(int e, const char **s) { *s = err_name(e); return OK; }
API int cuGetErrorString(int e, const char **s) { *s = e == LAUNCH_FAILED ? "see the cuda_emu message on stderr" : "emulated driver"; return OK; }
API int cuDeviceGetCount(int *n) { *n = env_int("UC_EMU_GPUS", 1); return OK; }
API int cuDeviceGet(int *d, int i) { *d = i; return i < env_int("UC_EMU_GPUS", 1) ? OK : INVALID_DEVICE; }
API int cuDeviceGetAttribute(int *v, int attr, int) { int a = env_int("UC_EMU_ARCH", 80); *v = attr == 75 ? a / 10 : attr == 76 ? a % 10 : 0; return attr == 75 || attr == 76 ? OK : INVALID_VALUE; }
API int cuDevicePrimaryCtxRetain(void **c, int d) { *c = (void *)(uintptr_t)(d + 1); return OK; }
API int cuCtxSetCurrent(void *) { return OK; }
API int cuCtxSynchronize() { return canaries_ok() ? OK : LAUNCH_FAILED; }
API int cuStreamCreate(void **s, unsigned) { static int n; *s = (void *)(uintptr_t)++n; return OK; }
API int cuStreamSynchronize(void *) { return OK; }

API int cuMemAlloc_v2(uint64_t *p, size_t n) {
  if (n == 0) return INVALID_VALUE;
  const size_t body = (n + 63) / 64 * 64, data = (body + GUARD - 1) / GUARD * GUARD, len = data + 2 * GUARD;
  static std::atomic<size_t> used{0};
  char *m = (char *)mmap(nullptr, len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (m == MAP_FAILED || mprotect(m + GUARD, data, PROT_READ | PROT_WRITE)) return OUT_OF_MEMORY;
  char *hi = m + GUARD + data, *d = hi - body, *lo = d - 64 < m + GUARD ? m + GUARD : d - 64;
  memset(lo, 0xA5, d - lo); memset(d, 0xFF, n); memset(d + n, 0xA5, hi - d - n);
  *p = (uint64_t)d;
  std::lock_guard<std::mutex> g(mu);
  allocs[*p] = {m, len, n, lo, hi};
  return OK;
}
API int cuMemFree_v2(uint64_t p) {
  if (!canaries_ok()) return LAUNCH_FAILED;
  std::lock_guard<std::mutex> g(mu);
  auto it = allocs.find(p);
  if (it == allocs.end()) return INVALID_VALUE;
  munmap(it->second.map, it->second.len);
  allocs.erase(it);
  return OK;
}
API int cuMemcpyHtoD_v2(uint64_t d, const void *s, size_t n) { if (!in_bounds(d, n)) return INVALID_VALUE; memcpy((void *)d, s, n); return OK; }
API int cuMemcpyHtoDAsync_v2(uint64_t d, const void *s, size_t n, void *) { return cuMemcpyHtoD_v2(d, s, n); }   // the emulator runs everything at once
API int cuMemcpyDtoH_v2(void *d, uint64_t s, size_t n) { if (!in_bounds(s, n)) return INVALID_VALUE; if (!canaries_ok()) return LAUNCH_FAILED; memcpy(d, (void *)s, n); return OK; }

API int cuModuleLoadData(void **m, const char *image) {
  void *h = dlopen(image, RTLD_NOW | RTLD_LOCAL);
  if (!h) { fprintf(stderr, "cuda_emu: %s\n", dlerror()); return INVALID_VALUE; }
  *m = h;
  return OK;
}
API int cuModuleGetFunction(void **f, void *m, const char *name) {
  if (!dlsym(m, name)) return NOT_FOUND;
  ((void (*)(uc_wait_fn))dlsym(m, "uc_emu_bind"))(fiber_wait);
  *f = new Module{(void (*)(uc_thread *, void **))dlsym(m, "uc_emu_run")};
  return OK;
}
API int cuFuncSetAttribute(void *, int, int) { return OK; }
// Events: kernels run synchronously here, so there is nothing to time on a stream; every interval reads as 0 ms.
API int cuEventCreate(void **ev, unsigned) { *ev = (void *)1; return OK; }
API int cuEventRecord(void *, void *) { return OK; }
API int cuEventSynchronize(void *) { return OK; }
API int cuEventElapsedTime(float *ms, void *, void *) { *ms = 0.0f; return OK; }      // shared-memory opt-in: no limit to lift
API int cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned, void *, void **params, void **) {
  if (!gx || !gy || !gz || !bx || !by || !bz || gy > 65535 || gz > 65535 || (uint64_t)bx * by * bz > 1024 || gx > 2147483647u) return INVALID_VALUE;
  if (gy * gz * by * bz != 1) { fprintf(stderr, "cuda_emu: only 1-D grids and blocks\n"); return INVALID_VALUE; }
  static const int max_workers = env_int("UC_EMU_THREADS", (int)std::thread::hardware_concurrency());
  static const int seed = env_int("UC_EMU_SEED", 1);
  std::atomic<unsigned> next{0};
  std::atomic<const char *> err{nullptr};
  auto work = [&] {
    cur_mod = (Module *)f; cur_params = params;
    Worker w;
    for (unsigned b; !err && (b = next++) < gx;)
      if (const char *e = w.block({(int)b, 0, 0}, {(int)bx, 1, 1}, {(int)gx, 1, 1}, (uint64_t)seed * 1000003 + b)) err = e;
  };
  std::vector<std::thread> ts;
  if (gx > 1 && max_workers > 1) {         // time one block to see whether more OS threads are worth starting
    cur_mod = (Module *)f; cur_params = params;
    Worker w;
    const auto t0 = std::chrono::steady_clock::now();
    if (const char *e = w.block({0, 0, 0}, {(int)bx, 1, 1}, {(int)gx, 1, 1}, (uint64_t)seed * 1000003)) err = e;
    next = 1;
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() * (gx - 1);
    for (int i = 1; i < std::min({max_workers, (int)std::min(gx - 1, 64u), 1 + (int)std::min(us / 200, 64.0)}); i++) ts.emplace_back(work);
  }
  work();
  for (auto &t : ts) t.join();
  if (err) { fprintf(stderr, "cuda_emu: %s\n", err.load()); return LAUNCH_FAILED; }
  return OK;
}

// ---------------------------------------------------------------- NVRTC
struct Prog { std::string src, log, out; };
API int nvrtcVersion(int *a, int *b) { *a = 0; *b = UC_EMU_VERSION; return 0; }      // part of uc's cache key
API int nvrtcGetNumSupportedArchs(int *n) { *n = 4; return 0; }
API int nvrtcGetSupportedArchs(int *a) { const int v[] = {75, 80, 86, 90}; memcpy(a, v, sizeof v); return 0; }
API int nvrtcCreateProgram(void **p, const char *src, const char *, int, void *, void *) { *p = new Prog{src, "", ""}; return 0; }
API int nvrtcDestroyProgram(void **p) { delete (Prog *)*p; *p = nullptr; return 0; }
API int nvrtcCompileProgram(void *p_, int, const char **) {
  Prog *p = (Prog *)p_;
  const char *dir = getenv("UC_EMU_CACHE");
  static std::atomic<int> n{0};
  const std::string base = std::string(dir ? dir : "/tmp") + "/emu_" + std::to_string(std::hash<std::string>{}(p->src + std::to_string(UC_EMU_VERSION)));
  const std::string tmp = base + "." + std::to_string(getpid()) + "." + std::to_string(n++);
  FILE *f = fopen((tmp + ".cpp").c_str(), "w");
  if (!f) { p->log = "cannot write " + tmp; return 6; }
  // dynamic shared memory (extern __shared__ x[]): a fixed per-block array as large as an H100's shared memory
  std::string src = p->src;
  for (size_t at; (at = src.find("extern __shared__")) != std::string::npos;) {
    src.replace(at, 17, "__shared__");
    const size_t open = src.find("[]", at);
    if (open != std::string::npos) src.replace(open, 2, "[233472]");
  }
  fprintf(f, "%s\nUC_EMU_EXPORTS\n", src.c_str());
  fclose(f);
  const std::string cmd = "clang++ -std=c++17 -O2 -ffp-contract=fast -fno-strict-aliasing -shared -fPIC -Wno-everything -Werror=uninitialized -DUC_CUDA_EMU -include '" UC_EMU_SHIM "' '" + tmp + ".cpp' -o '" + tmp + ".so' 2>&1";
  FILE *q = popen(cmd.c_str(), "r");
  char buf[4096];
  for (size_t k; (k = fread(buf, 1, sizeof buf, q)) > 0;) p->log.append(buf, k);
  const int rc = pclose(q);
  unlink((tmp + ".cpp").c_str());
  if (rc) return 6;
  p->out = base + ".so";
  return rename((tmp + ".so").c_str(), p->out.c_str()) ? 6 : 0;
}
API int nvrtcGetPTXSize(void *p, size_t *n) { *n = ((Prog *)p)->out.size() + 1; return 0; }
API int nvrtcGetPTX(void *p, char *o) { strcpy(o, ((Prog *)p)->out.c_str()); return 0; }
API int nvrtcGetProgramLogSize(void *p, size_t *n) { *n = ((Prog *)p)->log.size() + 1; return 0; }
API int nvrtcGetProgramLog(void *p, char *o) { strcpy(o, ((Prog *)p)->log.c_str()); return 0; }
