"""Synchronous CUDA IPC for trusted processes on a single host.

Only send descriptors over the control channel. The exporter must retain its
lease and keep the source unchanged until the receiver has returned from
copy_into and acknowledged closure, or until the receiver process exits.
"""
from ctypes import POINTER, Structure, byref, c_byte, c_int, c_size_t, c_uint, c_uint64, c_void_p
from dataclasses import dataclass
from functools import cache

from uc.runtime.cuda import CudaArray


class _Handle(Structure):
  _fields_ = [("reserved", c_byte * 64)]


@cache
def _bind(drv):
  for name, args in {
    "cuIpcGetMemHandle": [POINTER(_Handle), c_uint64],
    "cuIpcOpenMemHandle_v2": [POINTER(c_uint64), _Handle, c_uint],
    "cuIpcCloseMemHandle": [c_uint64],
    "cuMemcpyAsync": [c_uint64, c_uint64, c_size_t, c_void_p],
  }.items():
    fn = getattr(drv.lib, name)
    fn.argtypes, fn.restype = args, c_int


@dataclass(frozen=True)
class Descriptor:
  handle: bytes
  nbytes: int


@dataclass(frozen=True)
class Lease:
  source: CudaArray  # keep UC's pool from recycling the export while it is mapped
  descriptor: Descriptor


def export(src: CudaArray) -> Lease:
  if src.owner is not None or src.nbytes <= 0:
    raise ValueError("IPC export requires a nonempty standalone allocation")
  src.dev.wait()
  drv = src.dev.activate()
  _bind(drv)
  handle = _Handle()
  drv("cuIpcGetMemHandle", byref(handle), src.ptr)
  return Lease(src, Descriptor(bytes(handle), src.nbytes))


def copy_into(dst: CudaArray, remote: Descriptor) -> None:
  """Read the mapped source directly on dst's stream and close it before returning."""
  if len(remote.handle) != 64 or remote.nbytes != dst.nbytes or remote.nbytes <= 0:
    raise ValueError("invalid IPC descriptor or mismatched byte count")
  drv = dst.dev.activate()
  _bind(drv)
  ptr = c_uint64()
  drv("cuIpcOpenMemHandle_v2", byref(ptr), _Handle.from_buffer_copy(remote.handle), 1)  # LAZY_ENABLE_PEER_ACCESS
  try:
    drv("cuMemcpyAsync", dst.ptr, ptr.value, dst.nbytes, dst.dev.stream)
    dst.dev.wait()
  finally:
    drv("cuIpcCloseMemHandle", ptr.value)
