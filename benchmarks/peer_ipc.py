"""Exercise both directions of a two-process CUDA IPC link with changed data per round."""
import argparse
import json
import multiprocessing as mp
import os
import socket

import numpy as np

from uc.runtime import cuda, cuda_ipc


def payload(size, seed):
  return np.random.default_rng(seed).integers(256, size=size, dtype=np.uint8)


def receiver(pipe, rank, size, rounds):
  with pipe:
    dst = cuda.alloc(size, np.uint8, f"CUDA:{rank}")
    for i in range(rounds):
      desc = pipe.recv()
      cuda_ipc.copy_into(dst, desc)
      if not np.array_equal(cuda.download(dst), payload(size, i)):
        raise RuntimeError(f"IPC parity failed at rank {rank}, round {i}")
      pipe.send(i)  # mapping already closed


def direction(rank, size, rounds):
  ctx = mp.get_context("spawn")
  local, remote = ctx.Pipe()
  child = ctx.Process(target=receiver, args=(remote, 1-rank, size, rounds))
  child.start()
  remote.close()
  try:
    with local:
      for i in range(rounds):
        lease = cuda_ipc.export(cuda.upload(payload(size, i), f"CUDA:{rank}"))
        local.send(lease.descriptor)
        if not local.poll(30) or local.recv() != i:
          raise RuntimeError(f"missing IPC close acknowledgement for round {i}")
        del lease
  finally:
    child.join(5)
    if child.is_alive():
      child.kill()
      child.join()  # on failure, retain the outstanding lease through receiver exit
  if child.exitcode:
    raise RuntimeError(f"receiver exited with code {child.exitcode}")
  return dict(src=rank, dst=1-rank, size=size, rounds=rounds, verified=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--bytes", type=int, default=16 * 1024**2 + 13)
  parser.add_argument("--rounds", type=int, default=4)
  args = parser.parse_args()
  if min(args.bytes, args.rounds) <= 0 or int(os.getenv("UC_VIRTUAL_GPUS", 0)):
    parser.error("require two physical GPUs and positive sizes and rounds")
  print(json.dumps(dict(host=socket.gethostname(), visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                        pairs=[direction(rank, args.bytes, args.rounds) for rank in range(2)])))
