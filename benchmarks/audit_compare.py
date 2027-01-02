"""Recompute the GPT-2 comparison from complete per-step CSVs, without a GPU."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev, harmonic_mean


def read(path, count=30):
  with path.open() as f:
    rows = list(csv.DictReader(f))
  if len(rows) != count:
    raise ValueError(f"{path}: expected {count} rows, got {len(rows)}")
  for i, row in enumerate(rows):
    if int(row["step"]) != i or int(row["tokens"]) != 32768 * (i + 1):
      raise ValueError(f"{path}: incorrect step or token count at {i}")
    for key in ("tok_per_s", "train_loss", "mfu", "val_loss"):
      if key == "val_loss" and i % 10 and not row[key]:
        continue
      x = float(row[key])
      if not math.isfinite(x) or x < 0 or (x == 0 and key != "mfu"):
        raise ValueError(f"{path}: invalid {key} at {i}")
  rates = [float(row["tok_per_s"]) for row in rows[5:]]
  return mean(rates), harmonic_mean(rates), mean(float(row["mfu"]) for row in rows[5:])


def compare(root, left, right, n):
  def series(tag):
    data = [read(root / f"{tag}_r{i}.csv") for i in range(1, n + 1)]
    rates, elapsed, mfu = zip(*data)
    print(f"{tag:22} {mean(rates):9.1f} SD {stdev(rates):6.1f}  tokens/time {mean(elapsed):9.1f}  MFU {mean(mfu):.2%}")
    return rates, elapsed

  a, b = series(left), series(right)
  for label, x, y in zip(("step mean", "tokens/time"), a, b):
    gains = [u / t - 1 for u, t in zip(x, y)]
    print(label, " ".join(f"{d:+.2%}" for d in gains), f"mean {mean(gains):+.2%}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--replay", type=Path, help="directory containing two fresh rounds per dtype")
  replay = parser.parse_args().replay
  if replay:
    for dtype in ("bf16", "f32"):
      compare(replay, "uc_" + dtype, "torch_" + dtype, 2)
  else:
    base = Path(__file__).resolve().parent / "results/compare"
    for cfg in ("fwd_default", "loss_default", "loss_max-autotune", "loss_max-autotune-no-cudagraphs"):
      print(cfg, round(read(base / f"torch_compile_{cfg}.csv", 12)[0]))
    compare(base, "uc_bf16", "torch_best", 5)
    for torch in ("torch_compile_f32", "torch_f32"):
      compare(base, "uc_f32", torch, 3)
