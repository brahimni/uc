"""Single-process, synchronous CUDA peer copies. No host staging or fallback."""
from ctypes import POINTER, byref, c_int, c_size_t, c_uint, c_uint64, c_void_p
from functools import cache

from uc.runtime.cuda import CudaArray, CudaError, _Device

_API = {
  "cuDeviceCanAccessPeer": [POINTER(c_int), c_int, c_int],
  "cuCtxEnablePeerAccess": [c_void_p, c_uint],
  "cuMemcpyAsync": [c_uint64, c_uint64, c_size_t, c_void_p],
}
_ALREADY_ENABLED = 704


@cache
def _bind(drv):
  for name, args in _API.items():
    fn = getattr(drv.lib, name)
    fn.argtypes, fn.restype = args, c_int


@cache
def can_access(dst: _Device, src: _Device) -> bool:
  """Is the source allocation mappable into the destination GPU's context?"""
  if dst.drv is not src.drv or dst.ordinal == src.ordinal:
    return False
  drv = dst.activate()
  _bind(drv)
  d, s, ok = c_int(), c_int(), c_int()
  drv("cuDeviceGet", byref(d), dst.ordinal)
  drv("cuDeviceGet", byref(s), src.ordinal)
  drv("cuDeviceCanAccessPeer", byref(ok), d, s)
  return bool(ok.value)


@cache
def _enable(dst: _Device, src: _Device):
  if not can_access(dst, src):
    raise CudaError(f"peer access unavailable from CUDA:{dst.ordinal} to CUDA:{src.ordinal}")
  drv = dst.activate()
  rc = drv.lib.cuCtxEnablePeerAccess(src.ctx, 0)
  if rc not in (0, _ALREADY_ENABLED):
    raise CudaError(f"cuCtxEnablePeerAccess: {drv.describe(rc)}")


def copy_into(dst: CudaArray, src: CudaArray, *, repeat: int = 1) -> None:
  """Copy equal-sized buffers over UVA. Queue repeat copies for throughput testing.

  Wait for the producer before reading and drain the destination stream before either
  array can return to its device's pool. Requires exclusive access during this call.
  """
  if dst.nbytes != src.nbytes or repeat < 1:
    raise ValueError("expected equal byte sizes and positive repeat")
  _enable(dst.dev, src.dev)
  src.dev.wait()
  drv = dst.dev.activate()
  try:
    for _ in range(repeat):
      drv("cuMemcpyAsync", dst.ptr, src.ptr, src.nbytes, dst.dev.stream)
  finally:
    dst.dev.wait()
