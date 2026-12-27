"""Weeks 3–5: CPU runtime — compile C99 with clang to a cached .so and execute via ctypes."""
from __future__ import annotations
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


def _cache_dir() -> pathlib.Path:
  default = pathlib.Path(os.environ.get("UC_CACHE_DIR") or (pathlib.Path.home() / ".cache" / "uc"))
  try:
    default.mkdir(parents=True, exist_ok=True)
    return default
  except OSError:
    fallback = pathlib.Path(tempfile.gettempdir()) / "uc_cache"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _build_lib(src: str, flags: tuple[str, ...]) -> ctypes.CDLL:
  key = hashlib.sha256((" ".join(flags) + "\n" + src).encode("utf-8")).hexdigest()[:24]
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
      cmd = ["clang", "-shared", "-fPIC", *flags, c_tmp, "-o", so_tmp, "-lm"]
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


def compile_c(src: str, flags: tuple[str, ...] = _DEFAULT_FLAGS) -> ctypes.CDLL:
  """Compile C99 source exporting `int uc_main(void)`."""
  lib = _build_lib(src, flags)
  lib.uc_main.argtypes = []
  lib.uc_main.restype = ctypes.c_int
  return lib


def compile_kernel_c(src: str, flags: tuple[str, ...] = _DEFAULT_FLAGS) -> ctypes.CDLL:
  """Compile C99 source exporting `int uc_kernel(void **args)`."""
  lib = _build_lib(src, flags)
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


def run_kernel_c(kernel: Kernel, bufs: dict[int, np.ndarray]) -> None:
  """Render, compile, and launch a single Kernel on CPU."""
  src = render_kernel_c(kernel)
  lib = compile_kernel_c(src)
  ptrs = (ctypes.c_void_p * len(kernel.params))(
    *(bufs[p.id].ctypes.data for p in kernel.params)
  )
  stats.kernels += 1
  stats.flops += kernel.est_flops()
  stats.bytes += kernel.est_bytes()
  rc = lib.uc_kernel(ptrs)
  if rc != 0:
    raise AssertFailure(f"line {rc}: assert failed in C kernel {kernel.name}")
