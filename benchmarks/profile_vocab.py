"""Time a tied BF16 vocabulary projection, cross-entropy and both GEMM gradients."""
import os
import statistics
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compiler"))
from uc import Tensor, dtypes, sync
from uc.jit import jit


def main():
  rng = np.random.default_rng(1337)
  def operand(n):
    x = Tensor(rng.standard_normal((n, 768), dtype=np.float32)*.1, device="CUDA").cast(dtypes.bf16).realize()
    x.requires_grad = True
    return x
  x, w = operand(16384), operand(50304)
  y = Tensor(rng.integers(0,50304,16384,dtype=np.int32),device="CUDA")
  # Each choice gets a separate trace. All choices read the same three buffers.
  def projection(a, weight, labels):
    a.grad = weight.grad = None
    loss = (a @ weight.transpose()).cast(dtypes.f32).cross_entropy(labels) / 2
    loss.backward()
    return loss.realize(), a.grad.realize(), weight.grad.realize()
  variants = {}
  for name,ce,fuse in [("original","0","0"),("direct","1","0"),("cached","1","1")]:
    os.environ.update(UC_VOCAB_CE=ce, UC_VOCAB_FUSE=fuse)
    fn = variants[name] = jit(projection)
    for _ in range(4):
      loss, dx, dw = fn(x,w,y)
    print(name, loss.item(), flush=True)
  times = {name: [] for name in variants}
  for r in range(10):
    for name in (variants if r%2 == 0 else reversed(variants)):
      fn = variants[name]
      sync("CUDA")
      start = time.perf_counter()
      for _ in range(32): fn(x,w,y)
      sync("CUDA")
      times[name].append((time.perf_counter()-start)*1000/32)
  for name, samples in times.items():
    print(name, "ms/microbatch", statistics.mean(samples), "sd", statistics.stdev(samples), samples)


if __name__ == "__main__":
  main()
