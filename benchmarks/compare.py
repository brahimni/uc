"""Run full GPT-2 comparisons in fresh directories. See benchmarks/README.md."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

from audit_compare import read

HERE = Path(__file__).resolve().parent
MODES = {"forward": (0, ""), "loss": (1, ""), "graphs": (1, "max-autotune"),
         "autotune": (1, "max-autotune-no-cudagraphs")}
STEPS = 30


def order(r, best):
  return ("uc", best) if r % 2 == 0 else (best, "uc")


def validate(path):
  avg, rate, mfu = read(path, STEPS)
  with path.open() as f:
    rows = list(csv.DictReader(f))
  text = path.with_suffix(".log").read_text()
  vals = re.findall(r"^step (\d+)/30  val (\S+)\s*$", text, re.M)
  if [int(i) for i, _ in vals] != [0, 10, 20, 30]:
    raise ValueError(f"{path}: missing or repeated validation")
  for i, value in vals:
    loss = float(value)
    if not math.isfinite(loss) or loss <= 0 or (int(i) < STEPS and loss != float(rows[int(i)]["val_loss"])):
      raise ValueError(f"{path}: invalid validation at {i}")
  return dict(step_mean=avg, tokens_per_second=rate, mfu=mfu, val=float(vals[-1][1]))


def check_losses(left, right):
  if abs(left["val"] / right["val"] - 1) > .01:
    raise ValueError(f"validation discrepancy exceeds 1%: {left} vs {right}")


def run(root, env, dtype, mode, suffix):
  path = root / f"{dtype}_{mode}_{suffix}.csv"
  loss, setting = MODES.get(mode, (0, ""))
  amp = str(int(dtype == "bf16"))
  args = dict(env, CSV_NAME=str(path), BF16=amp, AMP=amp, COMPILE=str(int(mode != "uc")),
              COMPILE_LOSS=str(loss), COMPILE_MODE=setting)
  script = "train_gpt2.py" if mode == "uc" else "train_gpt2_torch.py"
  print(path.name, flush=True)
  with path.with_suffix(".log").open("x") as f:
    subprocess.run([sys.executable, str(HERE / script)], env=args, stdout=f,
                   stderr=subprocess.STDOUT, check=True, timeout=1800)
  metrics = validate(path)
  print(metrics, flush=True)
  return metrics


def main():
  rounds = int(os.getenv("ROUNDS", "4"))
  prec = os.getenv("PRECISIONS", "bf16,f32").split(",")
  if rounds < 2 or rounds % 2 or len(set(prec)) != len(prec) or not set(prec) <= {"bf16", "f32"}:
    raise ValueError("Use positive even ROUNDS and unique PRECISIONS from bf16,f32")
  parent = HERE / "out" / "comparisons"
  parent.mkdir(parents=True, exist_ok=True)
  root = Path(tempfile.mkdtemp(prefix=os.getenv("SLURM_JOB_ID", "local")+"-", dir=parent)).resolve()
  print(root, flush=True)
  env = dict(os.environ, BATCH="16", SEQ_LEN="1024", GRAD_ACCUM="2", TOTAL_TOKENS=str(32768*STEPS),
             WARMUP_STEPS="10", EVAL_EVERY="10", EVAL_TOKENS="65536", PEAK_TFLOPS="989",
             UC_DEVICE="CUDA", UC_PROFILE="0", SEED="1337")
  for name in ("LR", "MIN_LR", "WEIGHT_DECAY", "GRAD_CLIP"):
    env.pop(name, None)
  env.pop("PROFILE_TRAIN_FROM", None)
  env.setdefault("UC_CACHE_DIR", str(root/"cache"))
  gpu = subprocess.check_output([sys.executable, "-c", """import torch
assert torch.cuda.device_count() == 1, "select one GPU with CUDA_VISIBLE_DEVICES"
p = torch.cuda.get_device_properties(0)
print(p.name, p.uuid, torch.__version__, torch.version.cuda)"""], text=True).strip()
  if "H100 80GB HBM3" not in gpu:
    raise ValueError("989 TFLOP/s normalization requires the target H100")
  source = hashlib.sha256()
  for folder in ("compiler/uc", "tests/ref", "benchmarks"):
    for file in sorted((HERE.parent/folder).rglob("*.py")):
      if "out" in file.parts: continue
      source.update(str(file.relative_to(HERE.parent)).encode() + b"\0" + file.read_bytes())
  info = dict(gpu=gpu, rounds=rounds, precisions=prec, modes=MODES, source_sha256=source.hexdigest(),
              flags={k:v for k,v in env.items() if k.startswith("UC_") and k not in ("UC_SNAP",)})
  (root/"manifest.json").write_text(json.dumps(info, indent=2))
  print(gpu, flush=True)
  report = {}
  for dtype in prec:
    screen = {m:run(root, env, dtype, m, "screen") for m in MODES}
    for x in screen.values():
      check_losses(x, screen["loss"])
    best = max(screen, key=lambda m: screen[m]["tokens_per_second"])
    pairs, gains = [], []
    for r in range(rounds):
      pair = {m:run(root, env, dtype, m, f"r{r+1}") for m in order(r, best)}
      check_losses(pair["uc"], pair[best])
      check_losses(pair[best], screen[best])
      pairs.append(pair)
      gains.append(pair["uc"]["tokens_per_second"]/pair[best]["tokens_per_second"] - 1)
    report[dtype] = dict(screen=screen, best=best, pairs=pairs, gains=gains,
                         mean=statistics.mean(gains), sd=statistics.stdev(gains))
    print(dtype, best, gains, statistics.mean(gains), flush=True)
  (root/"summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
