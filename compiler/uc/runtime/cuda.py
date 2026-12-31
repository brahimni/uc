"""Week 8: CUDA runtime from scratch: NVRTC compiles, the driver API launches, both through ctypes.

* One retained primary context per GPU (shared with PyTorch and other tools) and one stream per device name.
* Launches are asynchronous.  Only download() and sync() wait.
* Freed memory goes to a per-device pool.  Reusing it right away is safe: a stream runs its launches in order.
* UC_VIRTUAL_GPUS=n: CUDA:0 .. CUDA:n-1 all live on GPU 0, each with its own stream and allocations.
* UC_LIBCUDA / UC_LIBNVRTC name the libraries to load (default: the system's, then the pip wheel's NVRTC).
"""
from __future__ import annotations
import ctypes
from ctypes import POINTER, byref, c_char_p, c_int, c_size_t, c_uint, c_uint64, c_void_p
from dataclasses import dataclass
import glob
import hashlib
import os
import sys
import numpy as np
from uc import stats
from uc.errors import CompileError
from uc.linearize import Kernel
from uc.opt_gpu import optimize_kernel_gpu
from uc.renderer_cuda import render_launch
from uc.runtime.cpu import _cache_dir

_OUT_OF_MEMORY = 2
_ATTR_CC_MAJOR, _ATTR_CC_MINOR = 75, 76

# name: argument types.  Every call returns a CUresult int.  _v2: the 64-bit versions (cuda.h #defines the plain names to them).
_CUDA_API = {
  "cuInit": [c_uint],
  "cuDeviceGetCount": [POINTER(c_int)],
  "cuDeviceGet": [POINTER(c_int), c_int],
  "cuDeviceGetAttribute": [POINTER(c_int), c_int, c_int],
  "cuDevicePrimaryCtxRetain": [POINTER(c_void_p), c_int],
  "cuCtxSetCurrent": [c_void_p],
  "cuCtxSynchronize": [],
  "cuStreamCreate": [POINTER(c_void_p), c_uint],
  "cuStreamSynchronize": [c_void_p],
  "cuMemAlloc_v2": [POINTER(c_uint64), c_size_t],
  "cuMemFree_v2": [c_uint64],
  "cuMemcpyHtoD_v2": [c_uint64, c_void_p, c_size_t],
  "cuMemcpyDtoH_v2": [c_void_p, c_uint64, c_size_t],
  "cuModuleLoadData": [POINTER(c_void_p), c_char_p],
  "cuModuleGetFunction": [POINTER(c_void_p), c_void_p, c_char_p],
  "cuLaunchKernel": [c_void_p] + [c_uint] * 7 + [c_void_p, POINTER(c_void_p), POINTER(c_void_p)],
  "cuGetErrorName": [c_int, POINTER(c_char_p)],
  "cuGetErrorString": [c_int, POINTER(c_char_p)],
}
_NVRTC_API = {
  "nvrtcVersion": [POINTER(c_int), POINTER(c_int)],
  "nvrtcGetNumSupportedArchs": [POINTER(c_int)],
  "nvrtcGetSupportedArchs": [POINTER(c_int)],
  "nvrtcCreateProgram": [POINTER(c_void_p), c_char_p, c_char_p, c_int, c_void_p, c_void_p],
  "nvrtcCompileProgram": [c_void_p, c_int, POINTER(c_char_p)],
  "nvrtcDestroyProgram": [POINTER(c_void_p)],
  "nvrtcGetPTXSize": [c_void_p, POINTER(c_size_t)],
  "nvrtcGetPTX": [c_void_p, c_char_p],
  "nvrtcGetProgramLogSize": [c_void_p, POINTER(c_size_t)],
  "nvrtcGetProgramLog": [c_void_p, c_char_p],
}


class CudaError(RuntimeError):
  pass


def _load(names: list[str], api: dict, what: str) -> ctypes.CDLL:
  errs = []
  for n in names:
    try:
      lib = ctypes.CDLL(n)
    except OSError as e:
      errs.append(str(e))
      continue
    for fn, args in api.items():
      getattr(lib, fn).argtypes, getattr(lib, fn).restype = args, c_int
    return lib
  raise CudaError(f"cannot load {what}: " + "; ".join(errs))


# ---------------------------------------------------------------------------
# NVRTC
# ---------------------------------------------------------------------------
class Nvrtc:
  """Compiles CUDA C to PTX.  Needs no GPU."""

  def __init__(self, path: str | None = None):
    path = path or os.environ.get("UC_LIBNVRTC")
    wheel = sorted((p for d in sys.path for p in glob.glob(f"{d}/nvidia/cuda_nvrtc/lib/libnvrtc.so.*")), reverse=True)
    self.lib = _load([path] if path else ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", *wheel], _NVRTC_API, "NVRTC")
    major, minor, n = c_int(), c_int(), c_int()
    self.lib.nvrtcVersion(byref(major), byref(minor))
    self.version = (major.value, minor.value)
    self.lib.nvrtcGetNumSupportedArchs(byref(n))
    archs = (c_int * n.value)()
    self.lib.nvrtcGetSupportedArchs(archs)
    self.archs = sorted(archs)

  def target(self, arch: int) -> int:
    """The newest architecture NVRTC knows that is <= the GPU's: PTX is forward compatible."""
    ok = [a for a in self.archs if a <= arch]
    if not ok:
      raise CudaError(f"NVRTC {self.version} supports {self.archs}, not this GPU's compute capability {arch / 10}")
    return ok[-1]

  def compile(self, src: str, arch: int) -> bytes:
    prog = c_void_p()
    self.lib.nvrtcCreateProgram(byref(prog), src.encode(), b"k.cu", 0, None, None)
    try:
      opts = [f"--gpu-architecture=compute_{self.target(arch)}".encode(), b"-default-device"]    # fast math stays off
      if self.lib.nvrtcCompileProgram(prog, len(opts), (c_char_p * len(opts))(*opts)) != 0:
        n = c_size_t()
        self.lib.nvrtcGetProgramLogSize(prog, byref(n))
        log = ctypes.create_string_buffer(n.value + 1)
        self.lib.nvrtcGetProgramLog(prog, log)
        raise CompileError(f"NVRTC failed:\n{log.value.decode(errors='replace')}\n--- CUDA source ---\n{src}")
      n = c_size_t()
      self.lib.nvrtcGetPTXSize(prog, byref(n))
      ptx = ctypes.create_string_buffer(n.value + 1)
      self.lib.nvrtcGetPTX(prog, ptx)
      return ptx.value
    finally:
      self.lib.nvrtcDestroyProgram(byref(prog))

  def compile_cached(self, src: str, arch: int) -> bytes:
    key = hashlib.sha256(f"{self.version} {self.target(arch)}\n{src}".encode()).hexdigest()[:24]
    path = _cache_dir() / f"uc_{key}.ptx"
    if path.exists():
      return path.read_bytes()
    stats.compiles += 1
    ptx = self.compile(src, arch)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(ptx)
    os.replace(tmp, path)
    return ptx


# ---------------------------------------------------------------------------
# Driver API
# ---------------------------------------------------------------------------
class _Driver:
  def __init__(self):
    path = os.environ.get("UC_LIBCUDA")
    self.lib = _load([path] if path else ["libcuda.so.1", "libcuda.so"], _CUDA_API, "the CUDA driver")
    self("cuInit", 0)
    n = c_int()
    self("cuDeviceGetCount", byref(n))
    self.count = n.value
    self.nvrtc = Nvrtc()
    self.contexts: dict[int, tuple[c_void_p, int]] = {}      # GPU ordinal -> (context, compute capability)

  def __call__(self, fn: str, *args) -> None:
    rc = getattr(self.lib, fn)(*args)
    if rc != 0:
      raise CudaError(f"{fn}: {self.describe(rc)}")

  def describe(self, rc: int) -> str:
    name, text = c_char_p(), c_char_p()
    self.lib.cuGetErrorName(rc, byref(name))
    self.lib.cuGetErrorString(rc, byref(text))
    return f"{(name.value or b'?').decode()} ({rc}): {(text.value or b'').decode()}"

  def context(self, ordinal: int) -> tuple[c_void_p, int]:
    if ordinal not in self.contexts:
      dev, ctx, major, minor = c_int(), c_void_p(), c_int(), c_int()
      self("cuDeviceGet", byref(dev), ordinal)
      self("cuDevicePrimaryCtxRetain", byref(ctx), dev)
      self("cuDeviceGetAttribute", byref(major), _ATTR_CC_MAJOR, dev)
      self("cuDeviceGetAttribute", byref(minor), _ATTR_CC_MINOR, dev)
      self.contexts[ordinal] = (ctx, major.value * 10 + minor.value)
    return self.contexts[ordinal]


class _Device:
  """One device name: a context (shared by virtual GPUs), a stream, a memory pool and loaded kernels."""

  def __init__(self, drv: _Driver, index: int):
    virtual = int(os.environ.get("UC_VIRTUAL_GPUS", "0"))
    if index >= max(virtual, drv.count):
      raise CudaError(f"no device CUDA:{index}: {drv.count} GPU(s), UC_VIRTUAL_GPUS={virtual}")
    self.drv, self.ordinal = drv, 0 if virtual else index
    self.ctx, self.arch = drv.context(self.ordinal)
    self.pool: dict[int, list[int]] = {}
    self.functions: dict[str, c_void_p] = {}
    self.stream = c_void_p()
    self.activate()("cuStreamCreate", byref(self.stream), 0)

  def activate(self) -> _Driver:
    self.drv("cuCtxSetCurrent", self.ctx)      # every time: it is per OS thread, and PyTorch changes it too
    return self.drv

  def malloc(self, nbytes: int) -> int:
    if self.pool.get(nbytes):
      return self.pool[nbytes].pop()
    drv, ptr = self.activate(), c_uint64()
    rc = drv.lib.cuMemAlloc_v2(byref(ptr), nbytes)
    if rc == _OUT_OF_MEMORY and self.pool:                   # give the pool back to the driver and retry
      self.wait()
      for ptrs in self.pool.values():
        for p in ptrs:
          drv("cuMemFree_v2", p)
      self.pool.clear()
      rc = drv.lib.cuMemAlloc_v2(byref(ptr), nbytes)
    if rc != 0:
      raise CudaError(f"allocating {nbytes / 1e6:.1f} MB: {drv.describe(rc)}")
    return ptr.value

  def wait(self) -> None:
    self.activate()("cuStreamSynchronize", self.stream)

  def function(self, src: str) -> c_void_p:
    if src not in self.functions:
      ptx, drv = self.drv.nvrtc.compile_cached(src, self.arch), self.activate()
      mod, fn = c_void_p(), c_void_p()
      drv("cuModuleLoadData", byref(mod), ptx)
      drv("cuModuleGetFunction", byref(fn), mod, b"kernel")
      self.functions[src] = fn
    return self.functions[src]


class CudaArray:
  """A flat device allocation.  Returns to its device's pool when the last reference goes."""
  __slots__ = ("dev", "ptr", "size", "dtype", "owner")

  def __init__(self, dev: _Device, ptr: int, size: int, dtype, owner: CudaArray | None = None):
    self.dev, self.ptr, self.size, self.dtype, self.owner = dev, ptr, size, np.dtype(dtype), owner

  @property
  def nbytes(self) -> int:
    return self.size * self.dtype.itemsize

  def __del__(self):
    if self.owner is None:
      self.dev.pool.setdefault(self.nbytes, []).append(self.ptr)


_driver: _Driver | None = None
_devices: dict[str, _Device] = {}


def device(name: str) -> _Device:
  global _driver
  name = "CUDA:0" if name == "CUDA" else name
  if name not in _devices:
    if _driver is None:
      _driver = _Driver()
    _devices[name] = _Device(_driver, int(name.split(":")[1]))
  return _devices[name]


# ---------------------------------------------------------------------------
# Backend interface (see runtime/__init__.py)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Step:
  fn: c_void_p
  grid: int
  block: int
  params: tuple[int, ...]


@dataclass(frozen=True)
class CompiledKernel:
  name: str
  dev: _Device
  steps: tuple[_Step, ...]
  temps: tuple[tuple[int, int, object], ...]   # (alloc id, size, numpy dtype)
  flops: int
  nbytes: int


def alloc(size: int, np_dtype, device_name: str) -> CudaArray:
  dev, size = device(device_name), max(1, int(size))
  return CudaArray(dev, dev.malloc(size * np.dtype(np_dtype).itemsize), size, np_dtype)


def upload(arr: np.ndarray, device_name: str) -> CudaArray:
  out, arr = alloc(arr.size, arr.dtype, device_name), np.ascontiguousarray(arr)
  out.dev.wait()      # `out` may be pooled memory that a queued kernel still uses
  out.dev.activate()("cuMemcpyHtoD_v2", out.ptr, arr.ctypes.data, arr.nbytes)
  return out


def download(data: CudaArray) -> np.ndarray:
  out = np.empty(data.size, dtype=data.dtype)
  data.dev.wait()
  data.dev.activate()("cuMemcpyDtoH_v2", out.ctypes.data, data.ptr, data.nbytes)
  return out


def view(arena: CudaArray, np_dtype, size: int, byte_offset: int) -> CudaArray:
  return CudaArray(arena.dev, arena.ptr + byte_offset, size, np_dtype, owner=arena)


def compile_kernel(kernel: Kernel, device_name: str) -> CompiledKernel:
  dev = device(device_name)
  prog = optimize_kernel_gpu(kernel, dev.arch)
  steps = tuple(_Step(dev.function(render_launch(l)), l.grid, l.block, tuple(p.id for p in l.kernel.params)) for l in prog.launches)
  return CompiledKernel(kernel.name, dev, steps, tuple((t.id, t.size, t.dtype.np) for t in prog.temps), kernel.est_flops(), kernel.est_bytes())


def exec_kernel(ck: CompiledKernel, bufs: dict[int, CudaArray]) -> None:
  """Queue the kernel's launches.  A kernel mapped to several launches (two-stage sum) still counts once in stats."""
  stats.kernels += 1
  stats.flops += ck.flops
  stats.bytes += ck.nbytes
  if ck.temps:
    bufs = {**bufs, **{i: CudaArray(ck.dev, ck.dev.malloc(n * np.dtype(dt).itemsize), n, dt) for i, n, dt in ck.temps}}
  drv = ck.dev.activate()
  for st in ck.steps:
    ptrs = [c_uint64(bufs[i].ptr) for i in st.params]
    params = (c_void_p * len(ptrs))(*(ctypes.addressof(p) for p in ptrs))
    drv("cuLaunchKernel", st.fn, st.grid, 1, 1, st.block, 1, 1, 0, ck.dev.stream, params, None)


def sync(device_name: str | None = None) -> None:
  for name, dev in _devices.items():
    if device_name in ("CUDA", None, name):
      dev.activate()("cuCtxSynchronize")


def has_tensor_cores(device_name: str) -> bool:
  """mma.sync with bf16 needs Ampere (compute capability 8.0)."""
  return device(device_name).arch >= 80
