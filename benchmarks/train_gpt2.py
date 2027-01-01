#!/usr/bin/env python3
"""Week 11: the same run as train_gpt2_torch.py, on YOUR compiler.  Writes benchmarks/out/uc.csv.
f32 by default; BF16=1 runs bf16 autocast with f32 master weights (Tensor.autocast, the same rules as torch.autocast).  Plot benchmarks/out/{uc,torch}.csv together."""
import contextlib, csv, os, sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "compiler"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))
from uc import Tensor, dtypes, optim, sync
from uc.jit import jit
from uc.nn.state import get_parameters, get_state_dict
from uc.models.gpt2 import GPT2
from ref import gpt2_torch, configs
from common import HP, Loader, lr_at, flops_per_token, PEAK_FLOPS

DEV = os.environ.get("UC_DEVICE", "CUDA")
cfg = dict(configs.GPT2_124M, vocab_size=50304)
init = gpt2_torch.init(cfg, seed=HP["seed"])            # identical initialization to the reference run
model = GPT2.from_hf({k: Tensor(v.numpy(), device=DEV) for k, v in init.items()}, cfg)
sd = get_state_dict(model)
params = get_parameters(model)
n_params = sum(v.numel() for k, v in sd.items() if k != "wpe.weight")
# like the reference run: weight decay on matrices only, never on biases and norm weights
opts = [optim.AdamW([p for p in params if p.ndim >= 2], lr=HP["lr"], betas=HP["betas"], weight_decay=HP["weight_decay"]),
        optim.AdamW([p for p in params if p.ndim < 2], lr=HP["lr"], betas=HP["betas"], weight_decay=0.0)]

B, T, A = HP["batch"], HP["seq_len"], HP["grad_accum"]
# BF16=1: the reference run's torch.autocast(bf16), f32 master weights; uc's Tensor.autocast has the same rules
BF16 = os.environ.get("BF16") == "1"
amp = (lambda: Tensor.autocast(dtypes.bf16)) if BF16 else contextlib.nullcontext
def logits(x): return model(x).cast(dtypes.f32).reshape(-1, cfg["vocab_size"])
steps = HP["total_tokens"] // (B * T * A)

# @jit replays kernels; state it writes must come back as return values.  The gradient accumulators go in as
# arguments and come out as results, so every micro-step traces the same graph and replays it.  The first micro-step
# of a step passes none (its own jit signature): no zero-filled accumulators to build.
@jit
def micro_step(x, y, *accs):
  for i, p in enumerate(params): p.grad = accs[i] if accs else None     # backward accumulates into these
  with amp(): loss = logits(x).cross_entropy(y.reshape(-1)) / A
  loss.backward()
  return loss.realize(), [p.grad.realize() for p in params]

@jit
def eval_step(x, y):
  with Tensor.no_grad(), amp(): return logits(x).cross_entropy(y.reshape(-1)).realize()

# clip_grad_norm_ + both AdamW groups as one replayed graph (uc.optim.FusedStep); UC_EAGER_OPT=1: the host loop
update = optim.FusedStep(opts, max_norm=HP["grad_clip"])
slot = {id(p): j for j, p in enumerate(params)}
order = [slot[id(p)] for p in update.params]                 # FusedStep's parameter order -> index in params

def clip_grad_norm(max_norm: float):
  sq = sum((p.grad * p.grad).sum() for p in params if p.grad is not None)
  norm = sq.sqrt().item()
  if norm > max_norm:
    scale = max_norm / (norm + 1e-6)
    for p in params:
      if p.grad is not None: p.grad.assign(p.grad * scale).realize()

train, val = Loader("train", B, T), Loader("val", B, T)
out = pathlib.Path(__file__).parent / "out"; out.mkdir(exist_ok=True)
def dev(a): return Tensor(a, device=DEV)

# Select training steps only for the CUDA event profile. Validation and
# compilation/warmup still run normally, outside the sampled region.
profile_from = os.getenv("PROFILE_TRAIN_FROM")
if profile_from is not None:
  from uc.runtime import cuda
  if not cuda._PROFILING or not 0 <= int(profile_from) < steps:
    raise ValueError("PROFILE_TRAIN_FROM requires UC_PROFILE=1 and a valid step")

with open(out / (os.environ.get("CSV_NAME") or ("uc_bf16.csv" if BF16 else "uc.csv")), "w", newline="") as f:
  log = csv.writer(f); log.writerow(["step", "tokens", "train_loss", "val_loss", "tok_per_s", "mfu"])
  for step in range(steps + 1):
    if profile_from is not None: cuda._PROFILING = False
    vl = ""
    if step % HP["eval_every"] == 0 or step == steps:
      val.i, val.pos = 0, 0
      n = HP["eval_tokens"] // (B * T)
      vl = sum(eval_step(*map(dev, val.next())).item() for _ in range(n)) / n
      print(f"step {step}/{steps}  val {vl:.4f}")
    if step == steps: break
    if profile_from is not None: cuda._PROFILING = step >= int(profile_from)
    sync(DEV); t0 = time.perf_counter()
    for opt in opts: opt.lr = lr_at(step, steps)
    accs, losses = [], []
    for _ in range(A):
      loss, accs = micro_step(*map(dev, train.next()), *accs)
      losses.append(loss)
    if os.environ.get("UC_EAGER_OPT") == "1":
      for p, g in zip(params, accs): p.grad = g
      clip_grad_norm(HP["grad_clip"])
      for opt in opts: opt.step()
    else:
      update([accs[j] for j in order])
    tl = sum(l.item() for l in losses)
    sync(DEV)
    dt = time.perf_counter() - t0
    tps = B * T * A / dt; mfu = tps * flops_per_token(n_params, cfg) / PEAK_FLOPS
    log.writerow([step, (step + 1) * B * T * A, f"{tl:.4f}", vl if vl == "" else f"{vl:.4f}", f"{tps:.0f}", f"{mfu:.3f}"])
    f.flush()
    if step % 10 == 0: print(f"step {step:5d}  loss {tl:.4f}  {tps / 1e3:.0f}k tok/s  MFU {mfu:.1%}")
