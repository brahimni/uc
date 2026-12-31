"""Weeks 3–7: CPU runtime — persistent pthread worker pool + cached clang .so compilation."""
from __future__ import annotations
from dataclasses import dataclass
import ctypes
import hashlib
import os
import pathlib
import subprocess
import tempfile
import numpy as np
from uc import stats
from uc.errors import AssertFailure, CompileError
from uc.linearize import Kernel, LinearProgram
from uc.renderer_c import render_c, render_kernel_c

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_DEFAULT_FLAGS = ("-O2", "-fwrapv", "-ffp-contract=off")
_OPT_FLAGS = ("-O3", "-fwrapv", "-ffp-contract=fast")

_POOL_C_SRC = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

#define MAX_WORKERS 64

typedef void (*uc_fn_t)(int tid, int nthreads, void **args);

static pthread_t g_threads[MAX_WORKERS];
static int g_started = 0;
static int g_nthreads = 1;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cv_done = PTHREAD_COND_INITIALIZER;

static volatile uint64_t g_gen = 0;
static volatile int g_remaining = 0;
static volatile int g_stop = 0;
static uc_fn_t g_fn = NULL;
static void **g_args = NULL;

static void *worker_main(void *arg) {
  int tid = (int)(intptr_t)arg;
  uint64_t seen = 0;
  for (;;) {
    int spins = 0;
    while (__atomic_load_n(&g_gen, __ATOMIC_ACQUIRE) == seen) {
      if (__atomic_load_n(&g_stop, __ATOMIC_ACQUIRE)) return NULL;
      if (++spins > 4000) {
        pthread_mutex_lock(&g_mu);
        while (__atomic_load_n(&g_gen, __ATOMIC_ACQUIRE) == seen && !g_stop) {
          pthread_cond_wait(&g_cv_work, &g_mu);
        }
        pthread_mutex_unlock(&g_mu);
        if (g_stop) return NULL;
      }
    }
    seen = __atomic_load_n(&g_gen, __ATOMIC_ACQUIRE);
    if (tid < g_nthreads) {
      g_fn(tid, g_nthreads, g_args);
      if (__atomic_sub_fetch(&g_remaining, 1, __ATOMIC_RELEASE) == 0) {
        pthread_mutex_lock(&g_mu);
        pthread_cond_signal(&g_cv_done);
        pthread_mutex_unlock(&g_mu);
      }
    }
  }
}

static void ensure_pool(int n) {
  if (n > MAX_WORKERS) n = MAX_WORKERS;
  if (n <= g_started + 1) return;
  pthread_mutex_lock(&g_mu);
  for (int t = g_started + 1; t < n; t++) {
    pthread_create(&g_threads[t], NULL, worker_main, (void*)(intptr_t)t);
    g_started++;
  }
  pthread_mutex_unlock(&g_mu);
}

void uc_pool_run(void *fn_ptr, int nthreads, void **args) {
  uc_fn_t fn = (uc_fn_t)fn_ptr;
  if (nthreads <= 1) {
    fn(0, 1, args);
    return;
  }
  if (nthreads > MAX_WORKERS) nthreads = MAX_WORKERS;
  ensure_pool(nthreads);
  g_fn = fn;
  g_args = args;
  g_nthreads = nthreads;
  __atomic_store_n(&g_remaining, nthreads - 1, __ATOMIC_RELEASE);
  pthread_mutex_lock(&g_mu);
  __atomic_add_fetch(&g_gen, 1, __ATOMIC_RELEASE);
  pthread_cond_broadcast(&g_cv_work);
  pthread_mutex_unlock(&g_mu);

  fn(0, nthreads, args);

  int spins = 0;
  while (__atomic_load_n(&g_remaining, __ATOMIC_ACQUIRE) > 0) {
    if (++spins > 8000) {
      pthread_mutex_lock(&g_mu);
      while (__atomic_load_n(&g_remaining, __ATOMIC_ACQUIRE) > 0) {
        pthread_cond_wait(&g_cv_done, &g_mu);
      }
      pthread_mutex_unlock(&g_mu);
    }
  }
}
"""

_POOL_LIB: ctypes.CDLL | None = None
_DEFAULT_NTHREADS = max(1, min(64, os.cpu_count() or 1))


def get_num_threads() -> int:
  val = os.environ.get("UC_THREADS")
  if val:
    return max(1, min(64, int(val)))
  return _DEFAULT_NTHREADS


def _cache_dir() -> pathlib.Path:
  default = pathlib.Path(os.environ.get("UC_CACHE_DIR") or (pathlib.Path.home() / ".cache" / "uc"))
  try:
    default.mkdir(parents=True, exist_ok=True)
    return default
  except OSError:
    fallback = pathlib.Path(tempfile.gettempdir()) / "uc_cache"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _build_lib(src: str, flags: tuple[str, ...], extra_flags: tuple[str, ...] = ()) -> ctypes.CDLL:
  all_flags = flags + extra_flags
  key = hashlib.sha256((" ".join(all_flags) + "\n" + src).encode("utf-8")).hexdigest()[:24]
  if key in _LIB_CACHE:
    return _LIB_CACHE[key]

  cdir = _cache_dir()
  so_path = cdir / f"uc_{key}.so"
  if not so_path.exists():
    stats.compiles += 1
    fd_c, c_tmp = tempfile.mkstemp(prefix=f"uc_{key}_", suffix=".c", dir=cdir)
    so_tmp = str(cdir / f"uc_{key}_{os.getpid()}.so.tmp")
    try:
      with os.fdopen(fd_c, "w") as f:
        f.write(src)
      cmd = ["clang", "-shared", "-fPIC", *all_flags, c_tmp, "-o", so_tmp, "-lm"]
      proc = subprocess.run(cmd, capture_output=True, text=True)
      if proc.returncode != 0:
        raise CompileError(f"clang failed:\n{proc.stderr}\n--- C source ---\n{src}")
      os.replace(so_tmp, so_path)
    finally:
      if os.path.exists(c_tmp):
        os.unlink(c_tmp)
      if os.path.exists(so_tmp):
        os.unlink(so_tmp)

  lib = ctypes.CDLL(str(so_path))
  _LIB_CACHE[key] = lib
  return lib


def _get_pool_lib() -> ctypes.CDLL:
  global _POOL_LIB
  if _POOL_LIB is None:
    _POOL_LIB = _build_lib(_POOL_C_SRC, ("-O3",), ("-pthread",))
    _POOL_LIB.uc_pool_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    _POOL_LIB.uc_pool_run.restype = None
  return _POOL_LIB


def compile_c(src: str, flags: tuple[str, ...] = _DEFAULT_FLAGS) -> ctypes.CDLL:
  """Compile C99 source exporting `int uc_main(void)`."""
  lib = _build_lib(src, flags)
  lib.uc_main.argtypes = []
  lib.uc_main.restype = ctypes.c_int
  return lib


def compile_kernel_c(src: str, flags: tuple[str, ...] | None = None,
                     is_par: bool = False, is_par_reduce: bool = False) -> ctypes.CDLL:
  """Compile C99 kernel source (serial, parallel, or two-stage parallel reduction)."""
  if flags is None:
    flags = _DEFAULT_FLAGS if os.environ.get("UC_OPT") == "0" else _OPT_FLAGS
  lib = _build_lib(src, flags)
  if is_par or is_par_reduce:
    lib.uc_kernel_par.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    lib.uc_kernel_par.restype = None
    if is_par_reduce:
      lib.uc_kernel_reduce_final.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
      lib.uc_kernel_reduce_final.restype = ctypes.c_int
  else:
    lib.uc_kernel.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.uc_kernel.restype = ctypes.c_int
  return lib


def run_c(prog: LinearProgram) -> None:
  """Render, compile, and run a Stage 4 LinearProgram on CPU."""
  src = render_c(prog)
  lib = compile_c(src)
  rc = lib.uc_main()
  if rc != 0:
    raise AssertFailure(f"line {rc}: assert failed in C backend")


@dataclass(frozen=True)
class CompiledKernel:
  """Pre-compiled CPU kernel handle used by both eager execution and `@jit` replay."""
  name: str
  lib: ctypes.CDLL
  is_par: bool
  is_par_reduce: bool
  param_ids: tuple[int, ...]
  flops: int
  nbytes: int
  par_reduce_np_dtype: object | None = None
  par_reduce_out_size: int = 0


def prepare_kernel_c(kernel: Kernel) -> CompiledKernel:
  """Render, compile, and wrap a Kernel into a replayable CompiledKernel."""
  src = render_kernel_c(kernel)
  is_pr = kernel.par_reduce is not None
  is_par = kernel.has_parallel_loop()
  lib = compile_kernel_c(src, is_par=is_par, is_par_reduce=is_pr)
  pr_dt = None
  pr_out = 0
  if is_pr:
    dt = kernel.par_reduce.red_acc.dtype
    pr_dt = np.uint16 if dt == "bf16" else dt.np
    pr_out = kernel.par_reduce.out_size
  return CompiledKernel(
    name=kernel.name,
    lib=lib,
    is_par=is_par,
    is_par_reduce=is_pr,
    param_ids=tuple(p.id for p in kernel.params),
    flops=kernel.est_flops(),
    nbytes=kernel.est_bytes(),
    par_reduce_np_dtype=pr_dt,
    par_reduce_out_size=pr_out,
  )


def exec_compiled_kernel_c(ck: CompiledKernel, bufs: dict[int, np.ndarray]) -> None:
  """Execute a pre-compiled CPU kernel directly (zero rendering, scheduling, or compilation)."""
  stats.kernels += 1
  stats.flops += ck.flops
  stats.bytes += ck.nbytes

  if ck.is_par_reduce:
    nt = get_num_threads()
    partials = np.empty(max(1, nt * ck.par_reduce_out_size), dtype=ck.par_reduce_np_dtype)
    ptrs = (ctypes.c_void_p * (len(ck.param_ids) + 1))(
      *(bufs[pid].ctypes.data for pid in ck.param_ids),
      partials.ctypes.data,
    )
    pool = _get_pool_lib()
    fn_addr = ctypes.cast(ck.lib.uc_kernel_par, ctypes.c_void_p)
    pool.uc_pool_run(fn_addr, nt, ptrs)
    rc = ck.lib.uc_kernel_reduce_final(ptrs, nt)
    if rc != 0:
      raise AssertFailure(f"line {rc}: assert failed in C kernel {ck.name}")
  elif ck.is_par:
    nt = get_num_threads()
    ptrs = (ctypes.c_void_p * len(ck.param_ids))(
      *(bufs[pid].ctypes.data for pid in ck.param_ids)
    )
    pool = _get_pool_lib()
    fn_addr = ctypes.cast(ck.lib.uc_kernel_par, ctypes.c_void_p)
    pool.uc_pool_run(fn_addr, nt, ptrs)
  else:
    ptrs = (ctypes.c_void_p * len(ck.param_ids))(
      *(bufs[pid].ctypes.data for pid in ck.param_ids)
    )
    rc = ck.lib.uc_kernel(ptrs)
    if rc != 0:
      raise AssertFailure(f"line {rc}: assert failed in C kernel {ck.name}")


def run_kernel_c(kernel: Kernel, bufs: dict[int, np.ndarray]) -> None:
  """Render, compile, and launch a single Kernel on CPU (serial or pthread-parallel)."""
  exec_compiled_kernel_c(prepare_kernel_c(kernel), bufs)


# ---------------------------------------------------------------------------
# Backend interface (see runtime/__init__.py): storage is just numpy
# ---------------------------------------------------------------------------
def alloc(size: int, np_dtype, device: str) -> np.ndarray:
  return np.empty(size, dtype=np_dtype)


def upload(arr: np.ndarray, device: str) -> np.ndarray:
  return arr


def download(data: np.ndarray) -> np.ndarray:
  return data


def view(arena: np.ndarray, np_dtype, size: int, byte_offset: int) -> np.ndarray:
  return np.frombuffer(arena, dtype=np_dtype, count=size, offset=byte_offset)


def compile_kernel(kernel: Kernel, device: str) -> CompiledKernel:
  from uc.opt import optimize_kernel
  return prepare_kernel_c(optimize_kernel(kernel))


exec_kernel = exec_compiled_kernel_c


def sync(device: str | None = None) -> None:
  return None
