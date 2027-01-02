"""Measure dense and tiled UC causal attention training on one GPU.

PYTHONPATH=compiler OPENBLAS_NUM_THREADS=1 python benchmarks/nanochat_attention.py
Reports UC live allocator peaks, including JIT replay arenas and inputs, excluding the driver.
"""
import argparse
import gc
import json
import statistics
import time

import numpy as np

from uc import Tensor, dtypes
from uc.jit import jit
from uc.runtime import cuda


def reference(q, k, v, dy, left):
  # FP32 NumPy reference on the same rounded operands.
  scale = q.shape[-1] ** -0.5
  t = q.shape[2]
  delta = np.arange(t)[:, None] - np.arange(t)[None, :]
  score = (q @ k.swapaxes(-1, -2)) * scale
  score = np.where((delta >= 0) & (delta <= left), score, -np.inf)
  p = np.exp(score - score.max(axis=-1, keepdims=True))
  p /= p.sum(axis=-1, keepdims=True)
  dp = dy @ v.swapaxes(-1, -2)
  ds = p * (dp - (p * dp).sum(axis=-1, keepdims=True)) * scale
  return p @ v, ds @ k, ds.swapaxes(-1, -2) @ q, p.swapaxes(-1, -2) @ dy


def bench(args, block):
  gc.collect()
  if cuda.memory_stats()["live_bytes"]:
    raise RuntimeError("previous benchmark retained UC allocations")
  rng = np.random.default_rng(101)
  shape = (args.batch, args.heads, args.seq, 128)
  dtype = getattr(dtypes, args.dtype)
  q, k, v, dy = [Tensor(rng.standard_normal(shape, dtype=np.float32), device="CUDA").cast(dtype).realize()
                  for _ in range(4)]
  for x in (q, k, v):
    x.requires_grad = True

  def attention():
    return q.scaled_dot_product_attention(k, v, is_causal=True, window_left=args.left, query_block_size=block)

  @jit
  def train(dy):
    q.grad = k.grad = v.grad = None
    loss = (attention() * dy).cast(dtypes.f32).sum()
    loss.backward()
    return loss, q.grad, k.grad, v.grad

  expected = reference(*(x.numpy() for x in (q, k, v, dy)), args.left)
  output = attention().numpy()
  train(dy)
  q.grad = k.grad = v.grad = None
  for _ in range(3):
    train(dy)
  cuda.sync()
  gc.collect()
  cuda.memory_stats(reset_peak=True)
  times = []
  for _ in range(5):
    t0 = time.perf_counter()
    for _ in range(args.repeat):
      train(dy)
    cuda.sync()
    times.append((time.perf_counter() - t0) * 1000 / args.repeat)
  mem = cuda.memory_stats()
  _, *grads = train(dy)
  observed = [output] + [g.numpy() for g in grads]
  errs = {name: float(np.linalg.norm(a - b) / np.linalg.norm(b))
          for name, a, b in zip(("out", "dq", "dk", "dv"), observed, expected)}
  result = dict(shape=shape, dtype=args.dtype, left=args.left, query_block_size=block,
                median_ms=statistics.median(times), samples_ms=times, peak_bytes=mem["peak_bytes"],
                rel_l2=errs)
  print(json.dumps(result), flush=True)
  limit = 0.03 if dtype == dtypes.bf16 else 1e-4
  if not all(e < limit for e in errs.values()):
    raise ValueError("error against NumPy reference exceeds tolerance")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--batch", type=int, default=1)
  parser.add_argument("--heads", type=int, default=2)
  parser.add_argument("--seq", type=int, default=1024)
  parser.add_argument("--left", type=int, default=512)
  parser.add_argument("--block", type=int, default=128)
  parser.add_argument("--repeat", type=int, default=10)
  parser.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
  args = parser.parse_args()
  if min(args.batch, args.heads, args.seq, args.block, args.repeat) <= 0 or args.left < 1:
    parser.error("all dimensions, repeat count and window must be positive")
  for block in (None, args.block):
    bench(args, block)
