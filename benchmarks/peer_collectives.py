"""Two-rank UC reduction, owner-local transform and gather against an exact CPU oracle."""
import json
import multiprocessing as mp
import os
import socket

import numpy as np

from uc.distributed.pair import Pair
from uc.dtype import dtypes
from uc.tensor import Tensor


def worker(rank, pipe):
  with pipe:
    group = Pair(rank, pipe)
    for dtype in (dtypes.f32, dtypes.bf16):
      for shape in ((2,), (7, 13), (128, 1536), (9, 3, 5)):
        for step in range(3):
          # Values and all intermediate results are exactly representable in BF16.
          rng = np.random.default_rng(step)
          a, b = rng.integers(-64, 65, size=(2, *shape)).astype(np.float32)
          x = Tensor((a,b)[rank], dtype=dtype, device=f"CUDA:{rank}")
          shard = group.reduce_scatter_avg(x)
          avg = (a+b)*0.5
          mid = (shape[0]+1)//2
          np.testing.assert_array_equal(shard.numpy(), (avg[:mid], avg[mid:])[rank])
          updated = (shard + float(rank+1)).cast(dtype)
          whole = group.all_gather(updated, shape[0])
          avg[:mid] += 1
          avg[mid:] += 2
          np.testing.assert_array_equal(whole.numpy(), avg)
          assert whole.dtype == shard.dtype == dtype


if __name__ == "__main__":
  if int(os.getenv("UC_VIRTUAL_GPUS", 0)):
    raise ValueError("requires two physical GPUs")
  ctx = mp.get_context("spawn")
  local, remote = ctx.Pipe()
  child = ctx.Process(target=worker, args=(1, remote))
  child.start()
  remote.close()
  try:
    worker(0, local)
  finally:
    child.join(10)
    if child.is_alive():
      child.kill()
      child.join()
  if child.exitcode:
    raise RuntimeError(f"rank 1 failed with code {child.exitcode}")
  print(json.dumps(dict(host=socket.gethostname(), ranks=2, dtypes=["f32", "bf16"],
                        verified=True, reduce_scatter_avg=24, all_gather=24)))
