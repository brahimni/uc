"""Aggregate a training-only UC_PROFILE_CSV by GEMM dimensions and physical layout."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re


def weighted(path, steps, accum=2):
  groups = defaultdict(lambda: [0, 0.])
  with path.open() as f:
    for row in csv.DictReader(f):
      if not row["kind"].startswith("gemm"): continue
      match = re.search(r"B1 M(\d+) N(\d+) K(\d+) a:(\S+) b:(\S+)", row["name"])
      if not match: raise ValueError(row["name"])
      m,n,k,a,b = match.groups()
      key = (int(m), int(n), int(k), a, b)
      groups[key][0] += int(row["launches"])
      groups[key][1] += float(row["seconds"])
  if steps <= 0 or accum <= 0 or sum(x[0] for x in groups.values()) != steps*accum*(12*12+3):
    raise ValueError("Expected 147 GEMMs per GPT-2 microbatch. Exclude validation using PROFILE_TRAIN_FROM.")
  result = []
  for (m,n,k,a,b),(calls,seconds) in groups.items():
    role = "projection" if n == 50304 else "dX" if k == 50304 else "dW" if m == 50304 else "blocks"
    result.append(dict(role=role, M=m, N=n, K=k, A=a, B=b, calls=calls/steps,
                       us_per_call=seconds*1e6/calls, ms_per_step=seconds*1e3/steps))
  if {r["role"]: r["calls"] for r in result if r["role"] != "blocks"} != dict.fromkeys(["projection","dX","dW"],accum):
    raise ValueError("Incomplete vocabulary projection profile")
  return sorted(result, key=lambda r: -r["ms_per_step"])


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("profile", type=Path)
  parser.add_argument("--steps", type=int, required=True)
  parser.add_argument("--accum", type=int, default=2)
  args = parser.parse_args()
  rows = weighted(args.profile, args.steps, args.accum)
  with args.profile.with_suffix(".weighted.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
  for role in ("blocks", "projection", "dX", "dW", "total"):
    selected = [r for r in rows if role == "total" or r["role"] == role]
    print(role, sum(r["calls"] for r in selected), "calls/update", round(sum(r["ms_per_step"] for r in selected),3), "ms/update")
