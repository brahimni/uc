"""uc's kernel times as CUPTI measures them (torch.profiler records every kernel in the process, uc's included):
exact durations, unlike UC_PROFILE's CUDA events, which overcharge short kernels.  Needs UC_KERNEL_NAMES=1 and
UC_PROFILE_SRC=dir (the launch -> kind map).  Per-step = total over the run / training steps (the run's single
evaluation pass is included).
  UC_KERNEL_NAMES=1 UC_PROFILE_SRC=runs/ksrc BF16=1 python benchmarks/uc_cupti.py   # -> out/uc_cupti.csv + table"""
import collections, csv, os, pathlib, runpy, sys
import torch
from torch.profiler import ProfilerActivity, profile
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import HP
steps = HP["total_tokens"] // (HP["batch"] * HP["seq_len"] * HP["grad_accum"])
torch.zeros(1, device="cuda")                       # CUPTI needs a context before the first uc launch
sys.argv = [str(HERE / "train_gpt2.py")]
with profile(activities=[ProfilerActivity.CUDA]) as prof:
  runpy.run_path(sys.argv[0], run_name="__main__")
  torch.cuda.synchronize()
# GPU busy fraction: the union of kernel intervals over the span from the first kernel to the last
iv = sorted((e.time_range.start, e.time_range.end, e.name) for e in prof.events() if e.device_type.name == "CUDA" and e.time_range.end > e.time_range.start)
iv = iv[len(iv) // 2:]          # the second half of the kernels: steady-state steps, no compilation pauses
busy, cur_s, cur_e, prev = 0.0, None, None, None
gaps = collections.defaultdict(lambda: [0, 0.0])        # idle time by the kernel after it: what the GPU waited for
for a, b, name in iv:
  if cur_e is None or a > cur_e:
    if cur_e is not None:
      busy += cur_e - cur_s
      g = gaps[(prev, name)]; g[0] += 1; g[1] += a - cur_e
    cur_s, cur_e = a, b
  else:
    cur_e = max(cur_e, b)
  prev = name
if cur_e is not None: busy += cur_e - cur_s
span = (iv[-1][1] - iv[0][0]) if iv else 0
kind = {}
for line in open(pathlib.Path(os.environ["UC_PROFILE_SRC"]) / "launches.tsv"):
  h, k, name = line.rstrip("\n").split("\t")
  kind[h] = (k, name)
rows = []
for e in prof.key_averages():
  t = getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)
  if t > 0 and e.device_type.name == "CUDA":
    rows.append((e.key, e.count, t / 1e6))
with open(HERE / "out" / "uc_cupti.csv", "w", newline="") as f:
  w = csv.writer(f); w.writerow(["name", "kind", "program", "launches", "seconds"])
  for n, c, s in rows:
    k, p = kind.get(n, ("?", ""))
    w.writerow([n, k, p, c, f"{s:.6f}"])
role = lambda k: "gemm" if k.startswith("gemm") else "attention" if k.startswith("attention") else "other" if k != "?" else "unmapped"
tot = collections.Counter()
for n, c, s in rows:
  tot[role(kind.get(n, ("?",))[0])] += s
report = []
def say(*a):
  line = " ".join(str(x) for x in a)
  print(line); report.append(line)
say(f"uc GPU seconds per training step, CUPTI ({steps} steps):")
for r in ("gemm", "attention", "other", "unmapped"):
  say(f"  {r:10s} {tot[r] / steps:.4f}")
say(f"  {'total':10s} {sum(tot.values()) / steps:.4f}")
from uc.runtime import cuda as _cuda
if _cuda._LAUNCH_TIMING:
  lt = _cuda.LAUNCH_TIME
  say(f"host time in exec_kernel: {lt[0] / steps * 1e3:.1f} ms per step, {lt[1] / steps:.0f} calls and {lt[2] / steps:.0f} launches per step"
        f" ({lt[0] / max(lt[2], 1) * 1e6:.1f} us per launch); argument-cache misses {lt[3]} of {lt[2]}")
say(f"GPU busy {busy / 1e6:.3f} s of a {span / 1e6:.3f} s span ({busy / max(span, 1):.1%}); over the second half of the run")
idle = sorted(gaps.items(), key=lambda kv: -kv[1][1])
small = sum(v[1] for v in gaps.values() if v[1] / v[0] < 20)
say(f"idle {sum(v[1] for v in gaps.values()) / 1e3:.1f} ms in {sum(v[0] for v in gaps.values())} gaps; gaps under 20 us average: {small / 1e3:.1f} ms")
for (a, b), (c, t) in idle[:12]:
  ka, kb = kind.get(a, ("?", a[:30])), kind.get(b, ("?", b[:30]))
  say(f"  {t / 1e3:7.2f} ms  {c:5d} gaps  {t / c:8.1f} us  {ka[0]}:{ka[1][:24]} -> {kb[0]}:{kb[1][:24]}")
(HERE / "out" / "uc_cupti_report.txt").write_text("\n".join(report) + "\n")       # the whole table, whatever tails stdout
