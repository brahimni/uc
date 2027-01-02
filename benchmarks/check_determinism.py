"""Check GPT-2 weights across two independent 30-step deterministic runs."""
import hashlib
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

from compare import HERE, validate


def train():
  state = runpy.run_path(str(HERE/"train_gpt2.py"))
  digest = hashlib.sha256()
  for p in state["params"]:
    digest.update(p.numpy().tobytes())
  print("weights_sha256", digest.hexdigest())


def main():
  root = HERE/"out"
  root.mkdir(exist_ok=True)
  trial = Path(tempfile.mkdtemp(prefix="det-", dir=root)).resolve()
  print(trial, flush=True)
  hashes = []
  for i in (1, 2):
    csv_path = trial / f"run{i}.csv"
    env = dict(os.environ, UC_DETERMINISTIC="1", UC_ATTN_FUSED_BWD="1", BF16="1", UC_DEVICE="CUDA",
               SEED="1337", BATCH="16", SEQ_LEN="1024", GRAD_ACCUM="2", TOTAL_TOKENS="983040",
               WARMUP_STEPS="10", EVAL_EVERY="10", EVAL_TOKENS="65536", CSV_NAME=str(csv_path))
    log = csv_path.with_suffix(".log")
    with log.open("x") as output:
      subprocess.run([sys.executable, __file__, "--train"], env=env, check=True, stdout=output, timeout=1800)
    metrics = validate(csv_path)
    digest, = [line.split()[1] for line in log.read_text().splitlines() if line.startswith("weights_sha256 ")]
    if len(bytes.fromhex(digest)) != 32:
      raise ValueError("missing SHA-256 digest")
    print(i, metrics["val"], digest)
    hashes.append(digest)
  if hashes[0] != hashes[1]:
    raise SystemExit("final weights differ")


if __name__ == "__main__":
  if sys.argv[1:] == ["--train"]:
    train()
  else:
    main()
