#!/usr/bin/env python3
"""GPU time per training step, uc vs PyTorch, by role: GEMM, attention, everything else.

  python benchmarks/scoreboard.py torch      # runs train_gpt2_torch.py under torch.profiler -> out/torch_kernels.csv
  UC_PROFILE=1 UC_PROFILE_CSV=benchmarks/out/uc_kernels.csv BF16=1 python benchmarks/train_gpt2.py
  python benchmarks/scoreboard.py compare    # the table; both runs must use the same TOTAL_TOKENS / EVAL_* settings
  COMPILE=1 python benchmarks/scoreboard.py torch     # torch.compile -> out/torch_compile_kernels.csv
  python benchmarks/scoreboard.py compare --vs compile

Kernel boundaries differ (PyTorch runs one kernel per op, uc fuses), so the roles are the unit of comparison.  Per
step = total / training steps; both totals include the same evaluation passes.  With --top N it lists the N
slowest kernels of each side."""
import csv, os, pathlib, re, runpy, sys

OUT = pathlib.Path(__file__).parent / "out"
sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))


def torch_role(name: str) -> str:
  n = name.lower()
  if re.search(r"flash|fmha|attention|efficient_attention", n):
    return "attention"
  if re.search(r"gemm|cutlass|xmma|nvjet|cublas|wgmma|sm90_|sm80_", n):
    return "gemm"
  return "other"


def uc_role(kind: str) -> str:
  return "gemm" if kind.startswith("gemm") else "attention" if kind.startswith("attention") else "other"


def run_torch() -> None:
  """SKIP=n: profile only optimizer steps after the first n (torch.compile compiles during the first ones), so the
  table is per steady-state training step; the uc side still includes its two evaluation passes (conservative)."""
  import torch
  from torch.profiler import ProfilerActivity, profile, schedule
  skip = int(os.environ.get("SKIP", "0"))
  sys.argv = [str(pathlib.Path(__file__).parent / "train_gpt2_torch.py")]
  from common import HP
  steps = HP["total_tokens"] // (HP["batch"] * HP["seq_len"] * HP["grad_accum"])
  active = steps - skip if skip else steps
  sched = schedule(wait=max(skip - 1, 0), warmup=1, active=active, repeat=1) if skip else None
  with profile(activities=[ProfilerActivity.CUDA], schedule=sched) as prof:
    if skip:
      from torch.optim.optimizer import register_optimizer_step_post_hook
      register_optimizer_step_post_hook(lambda *a: prof.step())
    runpy.run_path(sys.argv[0], run_name="__main__")
    torch.cuda.synchronize()
  OUT.mkdir(exist_ok=True)
  name = "torch_compile_kernels.csv" if os.environ.get("COMPILE") == "1" else "torch_kernels.csv"
  with open(OUT / name, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["name", "launches", "seconds"])
    if skip:
      w.writerow(["__steps__", active, "0"])
    for e in prof.key_averages():
      t = getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)
      if t > 0 and e.device_type.name == "CUDA":
        w.writerow([e.key, e.count, f"{t / 1e6:.6f}"])


def compare(top: int, vs: str = "eager") -> None:
  from common import HP
  steps = HP["total_tokens"] // (HP["batch"] * HP["seq_len"] * HP["grad_accum"])
  ref = OUT / ("torch_compile_kernels.csv" if vs == "compile" else "torch_kernels.csv")
  tk = [(r["name"], int(r["launches"]), float(r["seconds"])) for r in csv.DictReader(open(ref))]
  tsteps = next((c for n, c, _ in tk if n == "__steps__"), steps)       # SKIP=n profiles: steady-state steps only
  tk = [(n, c * steps // tsteps, s * steps / tsteps) for n, c, s in tk if n != "__steps__"]
  uk = [(f'{r["kind"]}  {r["name"]}', int(r["launches"]), float(r["seconds"]), r["kind"])
        for r in csv.DictReader(open(OUT / "uc_kernels.csv"))]
  roles = ["gemm", "attention", "other"]
  t = {r: sum(s for n, _, s in tk if torch_role(n) == r) / steps for r in roles}
  u = {r: sum(s for *_, s, k in uk if uc_role(k) == r) / steps for r in roles}
  print(f"GPU seconds per training step ({steps} steps, B={HP['batch']} T={HP['seq_len']} accum={HP['grad_accum']})")
  print(f"  {'role':10s} {'uc':>8s} {'torch':>8s} {'uc/torch':>9s}   (torch = {'torch.compile' if vs == 'compile' else 'eager'})")
  for r in roles + ["total"]:
    a, b = (sum(u.values()), sum(t.values())) if r == "total" else (u[r], t[r])
    print(f"  {r:10s} {a:8.4f} {b:8.4f} {a / b if b else float('inf'):8.1f}x")
  if top:
    for side, rows in (("uc", [(n, c, s) for n, c, s, _ in uk]), ("torch", tk)):
      print(f"\n  slowest {side} kernels (s per step):")
      for n, c, s in sorted(rows, key=lambda x: -x[2])[:top]:
        print(f"    {s / steps:8.4f}  x{c // steps if c >= steps else c:<5d} {n[:110]}")


if __name__ == "__main__":
  if sys.argv[1:2] == ["torch"]:
    run_torch()
  else:
    compare(int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 0,
            sys.argv[sys.argv.index("--vs") + 1] if "--vs" in sys.argv else "eager")
