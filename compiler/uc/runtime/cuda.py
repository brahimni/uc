"""Week 8: CUDA runtime from scratch: NVRTC compiles, the driver API launches, both through ctypes.

* One retained primary context per GPU (shared with PyTorch and other tools) and one stream per device name.
* Launches are asynchronous.  Only download() and sync() wait.
* Freed memory goes to a per-device pool.  Reusing it right away is safe: a stream runs its launches in order.
* UC_VIRTUAL_GPUS=n: CUDA:0 .. CUDA:n-1 all live on GPU 0, each with its own stream and allocations.
* UC_LIBCUDA / UC_LIBNVRTC name the libraries to load (default: the system's, then the pip wheel's NVRTC).
"""
from __future__ import annotations
import ctypes
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_uint64, c_void_p
from dataclasses import dataclass, replace
import glob
import re
import time as _time
import hashlib
import os, re
import sys
import numpy as np
from uc import stats
from uc.errors import CompileError
from uc.linearize import Kernel
from uc.opt_gpu import optimize_kernel_gpu
from uc.renderer_cuda import render_launch
from uc.runtime.cpu import _cache_dir

_OUT_OF_MEMORY = 2
_ATTR_CC_MAJOR, _ATTR_CC_MINOR, _ATTR_SM_COUNT = 75, 76, 16
_ATTR_MAX_DYNAMIC_SHARED = 8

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
  "cuMemcpyHtoDAsync_v2": [c_uint64, c_void_p, c_size_t, c_void_p],
  "cuModuleLoadData": [POINTER(c_void_p), c_char_p],
  "cuModuleGetFunction": [POINTER(c_void_p), c_void_p, c_char_p],
  "cuLaunchKernel": [c_void_p] + [c_uint] * 7 + [c_void_p, POINTER(c_void_p), POINTER(c_void_p)],
  "cuFuncSetAttribute": [c_void_p, c_int, c_int],
  "cuEventCreate": [POINTER(c_void_p), c_uint],
  "cuEventRecord": [c_void_p, c_void_p],
  "cuEventSynchronize": [c_void_p],
  "cuEventElapsedTime": [POINTER(c_float), c_void_p, c_void_p],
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


# Programmatic dependent launch (sm_90): launched with PROGRAMMATIC_STREAM_SERIALIZATION, a kernel may start while
# the one before it in the stream finishes; every kernel uc renders waits for its predecessor with
# griddepcontrol.wait before it touches memory (renderer_cuda.PDL_PROLOGUE), so only the launch overlaps.
_PDL = os.environ.get("UC_PDL", "1") != "0"
_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION = 6
_ATTR_CLUSTER_DIMENSION = 4


class _LaunchAttr(ctypes.Structure):
  _fields_ = [("id", c_uint), ("pad", ctypes.c_char * 4), ("val", c_uint * 16)]      # CUlaunchAttributeValue: 64 bytes


def _launch_config(st, stream, pdl: bool):
  """CUlaunchConfig for cuLaunchKernelEx, with its attributes (kept alive with it): programmatic stream
  serialization (PDL), a thread block cluster of st.cluster blocks along x."""
  attrs = []
  if pdl:
    a = _LaunchAttr(id=_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION); a.val[0] = 1; attrs.append(a)
  if st.cluster > 1:
    a = _LaunchAttr(id=_ATTR_CLUSTER_DIMENSION); a.val[0], a.val[1], a.val[2] = st.cluster, 1, 1; attrs.append(a)
  arr = (_LaunchAttr * max(1, len(attrs)))(*attrs)
  return _LaunchConfig(st.grid, 1, 1, st.block, 1, 1, st.smem, stream, ctypes.cast(arr, POINTER(_LaunchAttr)), len(attrs)), arr


class _LaunchConfig(ctypes.Structure):
  _fields_ = [("gx", c_uint), ("gy", c_uint), ("gz", c_uint), ("bx", c_uint), ("by", c_uint), ("bz", c_uint),
              ("smem", c_uint), ("stream", c_void_p), ("attrs", POINTER(_LaunchAttr)), ("nattrs", c_uint)]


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
SM90A_MARK = "// uc: sm_90a"


class Nvrtc:
  """Compiles CUDA C to machine code (cubin) for the GPU's exact architecture, or to PTX.  Needs no GPU.

  Cubin by default: a driver older than NVRTC cannot JIT NVRTC's PTX (CUDA_ERROR_UNSUPPORTED_PTX_VERSION), but it
  loads cubin.  PTX when NVRTC lacks the GPU's architecture (PTX is forward compatible) or with UC_PTX=1."""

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
    self.has_cubin = hasattr(self.lib, "nvrtcGetCUBIN") and os.environ.get("UC_PTX") != "1"
    if self.has_cubin:
      for fn in ("nvrtcGetCUBINSize", "nvrtcGetCUBIN"):
        getattr(self.lib, fn).argtypes, getattr(self.lib, fn).restype = [c_void_p, POINTER(c_size_t) if fn.endswith("Size") else c_char_p], c_int

  def target(self, arch: int) -> int:
    """The newest architecture NVRTC knows that is <= the GPU's: PTX is forward compatible."""
    ok = [a for a in self.archs if a <= arch]
    if not ok:
      raise CudaError(f"NVRTC {self.version} supports {self.archs}, not this GPU's compute capability {arch / 10}")
    return ok[-1]

  def cubin(self, arch: int) -> bool:
    return self.has_cubin and arch in self.archs

  def compile(self, src: str, arch: int) -> bytes:
    prog = c_void_p()
    self.lib.nvrtcCreateProgram(byref(prog), src.encode(), b"k.cu", 0, None, None)
    cubin = self.cubin(arch)
    try:
      gpu = f"sm_{arch}" if cubin else f"compute_{self.target(arch)}"
      if SM90A_MARK in src:               # wgmma, setmaxnreg: the arch-specific feature set, not forward compatible
        gpu = "sm_90a" if cubin else "compute_90a"
      opts = [f"--gpu-architecture={gpu}".encode(), b"-default-device"]    # fast math stays off
      if self.lib.nvrtcCompileProgram(prog, len(opts), (c_char_p * len(opts))(*opts)) != 0:
        n = c_size_t()
        self.lib.nvrtcGetProgramLogSize(prog, byref(n))
        log = ctypes.create_string_buffer(n.value + 1)
        self.lib.nvrtcGetProgramLog(prog, log)
        raise CompileError(f"NVRTC failed:\n{log.value.decode(errors='replace')}\n--- CUDA source ---\n{src}")
      n = c_size_t()
      if cubin:
        self.lib.nvrtcGetCUBINSize(prog, byref(n))
        out = ctypes.create_string_buffer(n.value)
        self.lib.nvrtcGetCUBIN(prog, out)
        return out.raw
      self.lib.nvrtcGetPTXSize(prog, byref(n))
      ptx = ctypes.create_string_buffer(n.value + 1)
      self.lib.nvrtcGetPTX(prog, ptx)
      return ptx.value
    finally:
      self.lib.nvrtcDestroyProgram(byref(prog))

  def compile_cached(self, src: str, arch: int) -> bytes:
    kind = (f"sm_{arch}" if self.cubin(arch) else f"compute_{self.target(arch)}") + ("a" if SM90A_MARK in src else "")
    key = hashlib.sha256(f"{self.version} {kind}\n{src}".encode()).hexdigest()[:24]
    path = _cache_dir() / f"uc_{key}.{'cubin' if self.cubin(arch) else 'ptx'}"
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
    self.has_launch_ex = hasattr(self.lib, "cuLaunchKernelEx")     # CUDA 12; not in the emulator
    if self.has_launch_ex:
      self.lib.cuLaunchKernelEx.argtypes = [POINTER(_LaunchConfig), c_void_p, POINTER(c_void_p), POINTER(c_void_p)]
      self.lib.cuLaunchKernelEx.restype = c_int
    if hasattr(self.lib, "cuOccupancyMaxActiveClusters"):
      self.lib.cuOccupancyMaxActiveClusters.argtypes = [POINTER(c_int), c_void_p, POINTER(_LaunchConfig)]
      self.lib.cuOccupancyMaxActiveClusters.restype = c_int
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
    self._set_ctx = drv.lib.cuCtxSetCurrent
    self.pool: dict[int, list[int]] = {}
    self.live_bytes = self.peak_bytes = self.reserved_bytes = 0
    self.functions: dict[str, c_void_p] = {}
    self.stream = c_void_p()
    self.activate()("cuStreamCreate", byref(self.stream), 0)

  def activate(self) -> _Driver:
    # every time: it is per OS thread, and PyTorch changes it too.  Called before every launch, so the driver
    # function is looked up once and called directly.
    rc = self._set_ctx(self.ctx)
    if rc != 0:
      raise CudaError(f"cuCtxSetCurrent: {self.drv.describe(rc)}")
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
      self.reserved_bytes = self.live_bytes
      rc = drv.lib.cuMemAlloc_v2(byref(ptr), nbytes)
    if rc != 0:
      raise CudaError(f"allocating {nbytes / 1e6:.1f} MB: {drv.describe(rc)}")
    self.reserved_bytes += nbytes
    return ptr.value

  def wait(self) -> None:
    self.activate()("cuStreamSynchronize", self.stream)

  def max_clusters(self, fn: c_void_p, st) -> int:
    """How many clusters of st's shape can run at once (a persistent grid must not ask for more)."""
    cfg, _keep = _launch_config(st, self.stream, False)
    n = c_int()
    self.drv("cuOccupancyMaxActiveClusters", byref(n), fn, byref(cfg))
    return n.value

  def function(self, src: str, smem: int = 0) -> c_void_p:
    if src not in self.functions:
      name = "kernel"
      if _KERNEL_NAMES:                   # UC_KERNEL_NAMES=1: uc_<hash of the source>, for external profilers (CUPTI)
        import hashlib
        name = "uc_" + hashlib.sha1(src.encode()).hexdigest()[:8]
        src = re.sub(r"(__global__ void.*?) kernel\(", rf"\1 {name}(", src, count=1)    # also __launch_bounds__
      ptx, drv = self.drv.nvrtc.compile_cached(src, self.arch), self.activate()
      mod, fn = c_void_p(), c_void_p()
      drv("cuModuleLoadData", byref(mod), ptx)
      drv("cuModuleGetFunction", byref(fn), mod, name.encode())
      if smem > 48 * 1024:                # past 48 KB, dynamic shared memory must be opted into per function
        drv("cuFuncSetAttribute", fn, _ATTR_MAX_DYNAMIC_SHARED, smem)
      self.functions[src] = fn
    return self.functions[src]

  @property
  def sms(self) -> int:
    if not hasattr(self, "_sms"):
      n, dev = c_int(), c_int()
      self.drv("cuDeviceGet", byref(dev), self.ordinal)
      ok = self.drv.lib.cuDeviceGetAttribute(byref(n), _ATTR_SM_COUNT, dev) == 0      # the emulator has no SMs
      self._sms = n.value if ok and n.value > 0 else 1
    return self._sms


class CudaArray:
  """A flat device allocation.  Returns to its device's pool when the last reference goes."""
  __slots__ = ("dev", "ptr", "size", "dtype", "owner")

  def __init__(self, dev: _Device, ptr: int, size: int, dtype, owner: CudaArray | None = None):
    self.dev, self.ptr, self.size, self.dtype, self.owner = dev, ptr, size, np.dtype(dtype), owner

    if owner is None:
      dev.live_bytes += self.nbytes
      dev.peak_bytes = max(dev.peak_bytes, dev.live_bytes)

  @property
  def nbytes(self) -> int:
    return self.size * self.dtype.itemsize

  def __del__(self):
    if self.owner is None:
      self.dev.live_bytes -= self.nbytes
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


def memory_stats(name: str = "CUDA", *, reset_peak: bool = False) -> dict[str, int]:
  """UC array storage on this device, excluding driver and external allocations.
  Return the observed interval before optionally resetting its peak to current live bytes.
  Arena views share their owner's allocation and do not count twice.
  """
  dev = device(name)
  result = dict(live_bytes=dev.live_bytes, peak_bytes=dev.peak_bytes, reserved_bytes=dev.reserved_bytes)
  if reset_peak:
    dev.peak_bytes = dev.live_bytes
  return result


# ---------------------------------------------------------------------------
# Backend interface (see runtime/__init__.py)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Step:
  fn: c_void_p
  grid: int
  block: int
  params: tuple[int, ...]
  smem: int = 0
  tmaps: tuple = ()          # opt_gpu.TensorMap: kernel arguments after the buffers, encoded per launch
  cluster: int = 1           # blocks per thread block cluster (along x)


class _TMap(ctypes.Structure):
  """CUtensorMap: 128 opaque bytes, 64-byte aligned, passed to the kernel by value (__grid_constant__)."""
  _fields_ = [("d", c_uint64 * 16)]
  _align_ = 64


_tmaps: dict = {}


def _tensor_map(drv: _Driver, ptr: int, tm) -> _TMap:
  """Encode the TMA descriptor of a half tensor at ptr + tm.offset halves: dims innermost first, strides in bytes."""
  key = (ptr, tm)
  m = _tmaps.get(key)
  if m is None:
    if len(_tmaps) > 4096:
      _tmaps.clear()
    m, r = _TMap(), len(tm.dims)
    f = drv.lib.cuTensorMapEncodeTiled
    f.argtypes = [c_void_p, c_int, c_uint, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int, c_int]
    rc = f(byref(m), 1, r, c_void_p(ptr + 2 * tm.offset), (c_uint64 * r)(*tm.dims), (c_uint64 * (r - 1))(*tm.strides),
           (ctypes.c_uint32 * r)(*tm.box), (ctypes.c_uint32 * r)(*([1] * r)), 0, tm.swizzle, 2, 0)
    if rc != 0:
      raise CudaError(f"cuTensorMapEncodeTiled {tm}: {drv.describe(rc)}")
    _tmaps[key] = m
  return m


@dataclass(frozen=True)
class CompiledKernel:
  name: str
  dev: _Device
  steps: tuple[_Step, ...]
  temps: tuple[tuple[int, int, object], ...]   # (alloc id, size, numpy dtype)
  flops: int
  nbytes: int
  kind: str = ""


def alloc(size: int, np_dtype, device_name: str) -> CudaArray:
  dev, size = device(device_name), max(1, int(size))
  return CudaArray(dev, dev.malloc(size * np.dtype(np_dtype).itemsize), size, np_dtype)


def upload(arr: np.ndarray, device_name: str) -> CudaArray:
  out, arr = alloc(arr.size, arr.dtype, device_name), np.ascontiguousarray(arr)
  # On uc's stream, in order: after any queued kernel that still uses `out` (pooled memory), before the kernels that
  # read it.  From pageable memory the call returns once the driver has staged `arr`, without waiting for the
  # device; the synchronous cuMemcpyHtoD waited for every queued kernel first, a whole micro-step of training.
  out.dev.activate()("cuMemcpyHtoDAsync_v2", out.ptr, arr.ctypes.data, arr.nbytes, out.dev.stream)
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
  prog = optimize_kernel_gpu(kernel, dev.arch, dev.sms)
  steps = []
  for l in prog.launches:
    st = _Step(dev.function(render_launch(l), l.smem), l.grid, l.block, tuple(p.id for p in l.kernel.params), l.smem,
               l.tmaps, l.cluster)
    if l.cluster > 1:                     # a persistent grid of clusters: only as many as fit at once
      fit = dev.max_clusters(st.fn, st)
      if fit < 1:
        raise CudaError(f"{kernel.name}: no cluster of {l.cluster} blocks with {l.smem} bytes of shared memory fits")
      st = replace(st, grid=min(l.grid, l.cluster * fit))
    steps.append(st)
  steps = tuple(steps)
  from uc.opt_gpu import gemm_plan
  flops = (gemm_plan(prog).flops if prog.kind.startswith("gemm") else kernel.plan.flops
           if prog.kind.startswith("attention") else kernel.est_flops())
  name = kernel.name
  if prog.kind.startswith("gemm"):        # for profiles: shape, which operand axis is contiguous, ops per operand load
    from uc.uop import ALU1_OPS, ALU2_OPS
    g = gemm_plan(prog)
    ops = lambda e: sum(1 for u in e.toposort() if u.op in ALU1_OPS or u.op in ALU2_OPS)
    name = (f"{kernel.name} B{g.B} M{g.M} N{g.N} K{g.K} a:{'k' if g.a_fast_k else 'm'}-fast b:{'k' if g.b_fast_k else 'n'}-fast"
            f" ops a{ops(g.a)} b{ops(g.b)}")
  if _PROFILE_SRC:                        # UC_PROFILE_SRC=dir: each kernel's CUDA source, named in the profile by hash
    import hashlib
    src = "\n\n".join(render_launch(l) for l in prog.launches)
    h = hashlib.sha1(src.encode()).hexdigest()[:8]
    os.makedirs(_PROFILE_SRC, exist_ok=True)
    with open(os.path.join(_PROFILE_SRC, f"{h}.cu"), "w") as f:
      f.write(f"// {name} {prog.kind} grid {[l.grid for l in prog.launches]} block {[l.block for l in prog.launches]}\n{src}")
    name = f"{name} #{h}"
    if _KERNEL_NAMES:                     # which uc_<hash> launch belongs to which program, for external profiles
      with open(os.path.join(_PROFILE_SRC, "launches.tsv"), "a") as f:
        for l in prog.launches:
          f.write(f"uc_{hashlib.sha1(render_launch(l).encode()).hexdigest()[:8]}\t{prog.kind}\t{name}\n")
  return CompiledKernel(name, dev, steps, tuple((t.id, t.size, t.dtype.np) for t in prog.temps), flops,
                        kernel.est_bytes(), prog.kind)


# UC_PROFILE=1: time every kernel; a table per kernel kind is printed at exit.  CUDA events recorded on the stream
# around each kernel's launches give its GPU time without stopping the host (resolved in batches), so short kernels
# are not charged the launch and synchronization latency.  UC_PROFILE_SYNC=1: the old way -- wait for every kernel
# and time it on the host (includes launch latency; serializes host and GPU).
PROFILE: dict[tuple[str, str], list] = {}
_PROFILING = os.environ.get("UC_PROFILE") == "1"
_KERNEL_NAMES = os.environ.get("UC_KERNEL_NAMES") == "1"
_LAUNCH_TIMING = os.environ.get("UC_LAUNCH_TIMING") == "1"
_PROFILE_SYNC = os.environ.get("UC_PROFILE_SYNC") == "1"
_EV_FREE: list = []
_EV_PENDING: list = []            # (record, event before, event after, device)


def _event(dev) -> c_void_p:
  if _EV_FREE:
    return _EV_FREE.pop()
  ev = c_void_p()
  dev.activate()("cuEventCreate", byref(ev), 0)
  return ev


def _resolve_events() -> None:
  """Add every pending kernel's GPU time to PROFILE (waits for the newest event: all older ones are done)."""
  if not _EV_PENDING:
    return
  _EV_PENDING[-1][3].activate()("cuEventSynchronize", _EV_PENDING[-1][2])
  ms = c_float()
  for rec, e0, e1, dev in _EV_PENDING:
    dev.drv("cuEventElapsedTime", byref(ms), e0, e1)
    rec[1] += ms.value / 1e3
    _EV_FREE.extend((e0, e1))
  _EV_PENDING.clear()
_PROFILE_SRC = os.environ.get("UC_PROFILE_SRC", "")      # dir: save every kernel's source, tag profile rows by hash
_PROFILE_CSV = os.environ.get("UC_PROFILE_CSV", "")      # path: every kernel's row (kind,name,launches,s,flops,bytes)
if _PROFILING:
  import atexit, time as _time

  def _report():
    _resolve_events()
    if not PROFILE:
      return
    rows = sorted(PROFILE.items(), key=lambda kv: -kv[1][1])
    total = sum(v[1] for v in PROFILE.values())
    by_kind: dict[str, list] = {}
    for (kind, _), (n, t, f, b) in PROFILE.items():
      acc = by_kind.setdefault(kind, [0, 0.0, 0, 0]); acc[0] += n; acc[1] += t; acc[2] += f; acc[3] += b
    print(f"\n== UC_PROFILE: {total:.3f} s in kernels")
    print(f"  {'kind':14s} {'launches':>9s} {'time s':>9s} {'share':>6s} {'TFLOP/s':>8s} {'GB/s':>8s}")
    for kind, (n, t, f, b) in sorted(by_kind.items(), key=lambda kv: -kv[1][1]):
      print(f"  {kind:14s} {n:9d} {t:9.3f} {t / total:6.1%} {f / t / 1e12:8.2f} {b / t / 1e9:8.1f}")
    print(f"  top kernels:")
    for (kind, name), (n, t, f, b) in rows[:25]:
      print(f"  {kind:14s} {name[:80]:80s} {n:6d} {t:8.3f}s {t / total:6.1%} {f / t / 1e12:7.2f} TF/s {b / t / 1e9:8.1f} GB/s")
    if _PROFILE_CSV:
      import csv
      with open(_PROFILE_CSV, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["kind", "name", "launches", "seconds", "flops", "bytes"])
        for (kind, name), (n, t, f, b) in rows:
          w.writerow([kind, name, n, f"{t:.6f}", f, b])
  atexit.register(_report)



_ARGS: dict = {}          # id(step) -> [argument values, argument pointers, their addresses, tensor maps, step]


LAUNCH_TIME = [0.0, 0, 0, 0]  # UC_LAUNCH_TIMING=1: host seconds in exec_kernel, its calls; launches, argument-cache misses


def exec_kernel(ck: CompiledKernel, bufs: dict[int, CudaArray]) -> None:
  """Queue the kernel's launches.  A kernel mapped to several launches (two-stage sum) still counts once in stats."""
  if _LAUNCH_TIMING:
    t0 = _time.perf_counter()
    _exec_kernel(ck, bufs)
    LAUNCH_TIME[0] += _time.perf_counter() - t0
    LAUNCH_TIME[1] += 1
  else:
    _exec_kernel(ck, bufs)


class _Overlay(dict):
  __slots__ = ("base",)

  def __init__(self, top: dict, base: dict):
    super().__init__(top)
    self.base = base

  def __missing__(self, k):
    return self.base[k]


def _exec_kernel(ck: CompiledKernel, bufs: dict[int, CudaArray]) -> None:
  stats.kernels += 1
  stats.flops += ck.flops
  stats.bytes += ck.nbytes
  if ck.temps:                 # the kernel's scratch over the caller's map (which may resolve entries lazily)
    bufs = _Overlay({i: CudaArray(ck.dev, ck.dev.malloc(n * np.dtype(dt).itemsize), n, dt) for i, n, dt in ck.temps}, bufs)
  drv = ck.dev.activate()
  if _PROFILING and _PROFILE_SYNC:
    ck.dev.wait()
    t0 = _time.perf_counter()
  elif _PROFILING:
    e0 = _event(ck.dev)
    drv("cuEventRecord", e0, ck.dev.stream)
  launch, stream = drv.lib.cuLaunchKernel, ck.dev.stream
  pdl = _PDL and ck.dev.arch >= 90 and drv.has_launch_ex
  for st in ck.steps:
    # one kernel-argument block per step, rewritten only when a buffer address changes: cuLaunchKernel copies the
    # values at the call, so the block is reused at once.  Replays mostly pass the same buffers.
    blk = _ARGS.get(id(st))
    if blk is None:
      n = len(st.params)
      vals = (c_uint64 * max(n, 1))()
      argv = (c_void_p * (n + len(st.tmaps)))(*(ctypes.addressof(vals) + 8 * j for j in range(n)), *([None] * len(st.tmaps)))
      blk = _ARGS[id(st)] = [vals, argv, None, [None] * len(st.tmaps), st, None]  # st: its id is not reused meanwhile
      if pdl or st.cluster > 1:
        blk[5] = _launch_config(st, stream, pdl)
    ptrs = [bufs[i].ptr for i in st.params]
    if ptrs != blk[2]:
      LAUNCH_TIME[3] += 1
      if ptrs:
        blk[0][:len(ptrs)] = ptrs
      for j, t in enumerate(st.tmaps):
        m = blk[3][j] = _tensor_map(drv, bufs[t.param].ptr, t)       # held here: _tmaps may drop it
        blk[1][len(ptrs) + j] = ctypes.addressof(m)
      blk[2] = ptrs
    args = blk[1]
    LAUNCH_TIME[2] += 1
    if blk[5] is not None:
      rc = drv.lib.cuLaunchKernelEx(byref(blk[5][0]), st.fn, args, None)
    else:
      rc = launch(st.fn, st.grid, 1, 1, st.block, 1, 1, st.smem, stream, args, None)
    if rc != 0:
      raise CudaError(f"cuLaunchKernel{'Ex' if blk[5] is not None else ''}: {drv.describe(rc)}")
  if _PROFILING:
    rec = PROFILE.setdefault((ck.kind, ck.name), [0, 0.0, 0, 0])
    rec[0] += 1; rec[2] += ck.flops; rec[3] += ck.nbytes
    if _PROFILE_SYNC:
      ck.dev.wait()
      rec[1] += _time.perf_counter() - t0
    else:
      e1 = _event(ck.dev)
      drv("cuEventRecord", e1, ck.dev.stream)
      _EV_PENDING.append((rec, e0, e1, ck.dev))
      if len(_EV_PENDING) >= 4096:
        _resolve_events()


def sync(device_name: str | None = None) -> None:
  for name, dev in _devices.items():
    if device_name in ("CUDA", None, name):
      dev.activate()("cuCtxSynchronize")


def has_tensor_cores(device_name: str) -> bool:
  """mma.sync with bf16 needs Ampere (compute capability 8.0)."""
  return device(device_name).arch >= 80
