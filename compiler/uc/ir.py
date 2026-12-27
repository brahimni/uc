"""First-class Memory & Placement types (docs/v1-design.md §3).

Every value in `uc` can describe two orthogonal facts:
  * Memory: MemSpace + BufferAlloc (where bytes live, lifetime, aliasing/offset)
  * Placement: Placement (horizontal across devices) + ExecScope (vertical within a kernel)
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto


class MemSpace(Enum):
  GLOBAL = auto()   # DRAM / HBM (persists across kernels)
  SHARED = auto()   # GPU __shared__ / CPU scratchpad (scoped to a threadblock / tile)
  REG    = auto()   # Per-thread / per-lane register tile or accumulator


class ExecScope(Enum):
  SERIAL   = auto() # ordinary loop
  UNROLL   = auto() # compile-time unrolled loop
  SIMD     = auto() # vector lanes (float4 / float8)
  PARALLEL = auto() # CPU worker threads
  BLOCK_X  = auto() # GPU grid X
  BLOCK_Y  = auto() # GPU grid Y
  BLOCK_Z  = auto() # GPU grid Z
  WARP     = auto() # 32-lane warp
  THREAD_X = auto() # GPU block X
  THREAD_Y = auto() # GPU block Y
  THREAD_Z = auto() # GPU block Z


@dataclass(frozen=True)
class Placement:
  """Horizontal placement across a device mesh (default: single CPU device, replicated)."""
  devices: tuple[str, ...] = ("CPU:0",)
  shard_axis: int | None = None     # None = Replicated; int = sharded along that tensor axis
  partial_op: str | None = None     # e.g. "add" after matmul over a sharded K axis -> needs AllReduce

  @property
  def is_replicated(self) -> bool:
    return self.shard_axis is None and self.partial_op is None

  @property
  def is_sharded(self) -> bool:
    return self.shard_axis is not None

  @property
  def is_partial(self) -> bool:
    return self.partial_op is not None


@dataclass(frozen=True)
class BufferAlloc:
  """First-class physical memory allocation produced by Stage 2 Bufferization."""
  id: int
  size: int                         # element count
  dtype: object                     # DType
  device: str = "CPU:0"             # single concrete device ("CPU:0", "CUDA:0", ...)
  space: MemSpace = MemSpace.GLOBAL
  byte_offset: int = 0              # offset inside a pooled arena (Memory Planner)
  aliases: int | None = None        # parent BufferAlloc.id if zero-copy view / in-place reuse

  @property
  def nbytes(self) -> int:
    return self.size * self.dtype.itemsize
