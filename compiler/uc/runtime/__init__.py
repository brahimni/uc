"""Weeks 3+: devices.  cpu.py (week 3: compile C to a .so, call it with ctypes) and cuda.py (week 8: NVRTC + the
CUDA driver API through ctypes).  Not PyTorch, not CuPy: from scratch.

Every backend module exports the same seven functions, so the scheduler and the JIT never ask which device they're on:
  alloc(size, np_dtype, device)            uninitialized storage
  upload(array, device) / download(data)   host <-> device, flat arrays
  view(arena, np_dtype, size, byte_offset) a slice of an arena from the memory planner
  compile_kernel(kernel, device)           optimize + render + compile; returns a handle
  exec_kernel(handle, {alloc_id: data})    launch it (asynchronous on CUDA)
  sync(device)
"""
from __future__ import annotations
import importlib
import sys


def backend_for(device: str):
  kind = device.split(":")[0]
  if kind not in ("CPU", "CUDA"):
    raise ValueError(f"unknown device {device!r} (expected CPU, CPU:n, CUDA or CUDA:n)")
  return importlib.import_module(f"uc.runtime.{kind.lower()}")


def sync(device: str | None = None) -> None:
  """Block until all queued work on `device` (default: every CUDA device in use) has finished.  No-op on CPU."""
  cuda = sys.modules.get("uc.runtime.cuda")   # never loaded -> nothing was ever queued
  if cuda is not None and (device is None or device.startswith("CUDA")):
    cuda.sync(device)
