"""Two-process, single-host correctness path for leading-axis UC collectives.

Both ranks must invoke the same operations in order via a dedicated trusted
duplex Pipe. No autograd, asynchronous overlap or recovery after rank failure.
"""
import math

from uc.dtype import dtypes
from uc.ir import BufferAlloc, MemSpace
from uc.runtime import cuda, cuda_ipc
from uc.schedule import Buffer, _alloc_id_ctr, np_storage_dtype
from uc.tensor import Tensor


def _receive(shape, dtype, device, descriptor):
  # Tensor.empty currently initializes through a host upload. Allocate on GPU instead.
  size = math.prod(shape)
  data = cuda.alloc(size, np_storage_dtype(dtype), device)
  cuda_ipc.copy_into(data, descriptor)
  alloc = BufferAlloc(next(_alloc_id_ctr), size, dtype, device=device, space=MemSpace.GLOBAL)
  return Tensor._from_buf(Buffer(alloc, data, device), shape, device)


class Pair:
  def __init__(self, rank, pipe):
    if rank not in (0, 1):
      raise ValueError("rank must be 0 or 1")
    self.rank, self.pipe = rank, pipe
    self.pending = None

  def _recv(self):
    if not self.pipe.poll(30):
      raise TimeoutError("timed out waiting for peer")
    return self.pipe.recv()

  def _exchange(self, op, send, expected):
    if self.pending is not None:
      raise RuntimeError("previous exchange failed, abort this group")
    self.pending = cuda_ipc.export(send.realize()._buf.data)
    self.pipe.send((op, self.rank, send.shape, str(send.dtype), self.pending.descriptor))
    other_op, rank, shape, dtype, desc = self._recv()
    if (other_op, rank, shape, dtype) != (op, 1-self.rank, expected, str(send.dtype)):
      raise ValueError("peer operation, rank, shape or dtype mismatch")
    received = _receive(shape, send.dtype, send.device, desc)
    self.pipe.send("closed")
    if self._recv() != "closed":
      raise RuntimeError("missing IPC close acknowledgement")
    self.pending = None
    return received

  def all_reduce_avg(self, x, *, tag=""):
    """Replicated mean of same-shaped tensors, including rank-zero scalars."""
    _check(x, allow_scalar=True)
    with Tensor.no_grad():
      other = self._exchange(("all_reduce_avg", tag), x, x.shape)
      return ((x.cast(dtypes.f32) + other.cast(dtypes.f32)) * 0.5).cast(x.dtype).realize()

  def average_gradients(self, weights):
    """Average after local accumulation. Replicate every parameter and optimizer state."""
    names = sorted(weights)
    if any(weights[k].grad is None for k in names):
      raise ValueError("missing parameter gradient")
    for name in names:
      p = weights[name]
      p.grad = self.all_reduce_avg(p.grad, tag=name)

  def reduce_scatter_avg(self, x):
    """Rank 0 owns ceil(n/2) rows and rank 1 the remaining rows."""
    _check(x)
    if x.shape[0] < 2:
      raise ValueError("need at least two rows")
    with Tensor.no_grad():
      mid = (x.shape[0]+1)//2
      parts = x[:mid], x[mid:]
      local = parts[self.rank]
      remote = self._exchange("avg", parts[1-self.rank], local.shape)
      return ((local.cast(dtypes.f32) + remote.cast(dtypes.f32)) * 0.5).cast(x.dtype).realize()

  def all_gather(self, shard, rows):
    """Undo the split, preserving rank order after local updates."""
    _check(shard)
    if rows < 2 or shard.shape[0] != (rows + 1 - self.rank)//2:
      raise ValueError("wrong local shard length")
    with Tensor.no_grad():
      other = self._exchange("gather", shard, (rows-shard.shape[0], *shard.shape[1:]))
      parts = (shard, other) if self.rank == 0 else (other, shard)
      return Tensor.cat(*parts, dim=0).realize()


def _check(x, *, allow_scalar=False):
  if x.dtype not in (dtypes.f32, dtypes.bf16) or not x.numel() or not x.device.startswith("CUDA"):
    raise ValueError("expected a nonempty CUDA f32 or bf16 tensor")
  if x.ndim < 1 and not allow_scalar:
    raise ValueError("expected a nonempty CUDA f32 or bf16 tensor with a leading axis")
