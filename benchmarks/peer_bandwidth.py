"""Serial directional peer bandwidth and byte parity. PYTHONPATH=compiler python benchmarks/peer_bandwidth.py"""
import argparse
import json
import os
import socket
import time
from itertools import permutations

import numpy as np

from uc.runtime import cuda, peer


def measure(src, dst, size, repeat):
  s, d = cuda.device(f"CUDA:{src}"), cuda.device(f"CUDA:{dst}")
  result = dict(src=src, dst=dst, src_arch=s.arch, dst_arch=d.arch, peer_access=peer.can_access(d, s))
  if not result["peer_access"]:
    return result
  payload = np.random.default_rng(src).integers(256, size=size, dtype=np.uint8)
  source = cuda.upload(payload, f"CUDA:{src}")
  target = cuda.upload(~payload, f"CUDA:{dst}")
  peer.copy_into(target, source)
  if not np.array_equal(cuda.download(target), payload):
    raise RuntimeError(f"warmup data mismatch {src} -> {dst}")
  # Poison the destination again so a skipped transfer fails verification.
  target = cuda.upload(~payload, f"CUDA:{dst}")
  d.wait()
  start = time.perf_counter()
  peer.copy_into(target, source, repeat=repeat)
  elapsed = time.perf_counter() - start
  if not np.array_equal(cuda.download(target), payload):
    raise RuntimeError(f"data mismatch {src} -> {dst}")
  return dict(result, verified=True, seconds=elapsed, GB_per_s=size * repeat / elapsed / 1e9)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mib", type=int, default=64)
  parser.add_argument("--repeat", type=int, default=20)
  args = parser.parse_args()
  if min(args.mib, args.repeat) < 1 or int(os.getenv("UC_VIRTUAL_GPUS", "0")):
    parser.error("require positive sizes, repetitions and physical GPUs")
  n = cuda.device("CUDA:0").drv.count
  if n < 2:
    parser.error("need at least two visible GPUs")
  pairs = [measure(i, j, args.mib << 20, args.repeat) for i, j in permutations(range(n), 2)]
  print(json.dumps(dict(host=socket.gethostname(), visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                        mib=args.mib, repeat=args.repeat, pairs=pairs)))
  if not any(p["peer_access"] for p in pairs):
    raise SystemExit("No accessible device pair")


if __name__ == "__main__":
  main()
