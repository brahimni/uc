#!/usr/bin/env python3
"""The PyTorch reference run for week 11.  Same model math as tests/ref/gpt2_torch.py, same data, same schedule.
  python benchmarks/train_gpt2_torch.py            # writes benchmarks/out/torch.csv
Eager mode by default; COMPILE=1 uses torch.compile (report both, compare to eager).
bf16 autocast by default; AMP=0 trains in plain f32 with TF32 off, the same arithmetic as uc's f32 run."""
import csv, os, sys, time, pathlib
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))
from ref import gpt2_torch, configs
from common import HP, Loader, lr_at, flops_per_token, PEAK_FLOPS

torch.manual_seed(HP["seed"])
cfg = dict(configs.GPT2_124M, vocab_size=50304)          # pad the vocab to a multiple of 128
sd = {k: v.cuda().requires_grad_(True) for k, v in gpt2_torch.init(cfg, seed=HP["seed"]).items()}
n_params = sum(v.numel() for k, v in sd.items() if k != "wpe.weight")
decay = [v for k, v in sd.items() if v.ndim >= 2]
no_decay = [v for k, v in sd.items() if v.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": HP["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=HP["lr"], betas=HP["betas"], fused=True)
fwd = gpt2_torch.forward
# COMPILE=1 compiles the model's forward (and, through AOTAutograd, its backward).  COMPILE_LOSS=1 compiles the
# whole loss instead -- forward, the f32 logits and cross-entropy -- so inductor fuses the 50k-wide softmax too.
# COMPILE_MODE: default, max-autotune, max-autotune-no-cudagraphs, reduce-overhead (CUDA graphs).
COMPILE = os.environ.get("COMPILE") == "1"
COMPILE_LOSS = COMPILE and os.environ.get("COMPILE_LOSS") == "1"
MODE = os.environ.get("COMPILE_MODE") or None
if COMPILE and not COMPILE_LOSS: fwd = torch.compile(fwd, mode=MODE)

B, T, A = HP["batch"], HP["seq_len"], HP["grad_accum"]
steps = HP["total_tokens"] // (B * T * A)
train, val = Loader("train", B, T), Loader("val", B, T)
out = pathlib.Path(__file__).parent / "out"; out.mkdir(exist_ok=True)
AMP = os.environ.get("AMP", "1") == "1"
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
csv_name = os.environ.get("CSV_NAME") or (("torch_compile" if COMPILE else "torch") + ("" if AMP else "_f32") + ".csv")

def loss_fn(x, y):
  with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
    logits = fwd(sd, x, cfg)
  return torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
if COMPILE_LOSS: loss_fn = torch.compile(loss_fn, mode=MODE)
# CUDA-graph modes replay into the same output memory: each call starts a new step for the graph trees (without it,
# the gradient accumulated for the tied embedding/lm-head weight is overwritten between replays and the run fails)
GRAPHS = COMPILE and MODE in ("max-autotune", "reduce-overhead")
def step_begin():
  if GRAPHS: torch.compiler.cudagraph_mark_step_begin()
# and the gradients the backward graph returns live in that memory too: the next micro-batch's replay overwrites
# them, so they are summed into buffers of their own (one extra copy of the gradients per step)
params = list(sd.values())
grad_acc = [torch.zeros_like(p) for p in params] if GRAPHS else None

with open(out / csv_name, "w", newline="") as f:
  log = csv.writer(f); log.writerow(["step", "tokens", "train_loss", "val_loss", "tok_per_s", "mfu"])
  for step in range(steps + 1):
    if step % HP["eval_every"] == 0 or step == steps:
      with torch.no_grad():
        val.i, val.pos = 0, 0
        n, vl = HP["eval_tokens"] // (B * T), 0.0
        for _ in range(n):
          step_begin()
          vl += loss_fn(*(torch.from_numpy(a).cuda().long() for a in val.next())).item()
        vl /= n
      print(f"step {step}/{steps}  val {vl:.4f}")
    else: vl = ""
    if step == steps: break
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for g in opt.param_groups: g["lr"] = lr_at(step, steps)
    opt.zero_grad(set_to_none=True)
    tl = 0.0
    for _ in range(A):            # the loss is read once per step, after the last micro-batch (no sync inside)
      x, y = (torch.from_numpy(a).cuda().long() for a in train.next())
      step_begin()
      loss = loss_fn(x, y) / A; loss.backward(); tl = tl + loss.detach()
      if GRAPHS:
        grads = [p.grad for p in params]
        (torch._foreach_copy_ if _ == 0 else torch._foreach_add_)(grad_acc, grads)
        for p in params: p.grad = None
    if GRAPHS:
      for p, g in zip(params, grad_acc): p.grad = g
    torch.nn.utils.clip_grad_norm_(list(sd.values()), HP["grad_clip"])
    opt.step()
    tl = float(tl)                # after the optimizer is queued, as the uc run reads its loss: no idle GPU mid-step
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tps = B * T * A / dt; mfu = tps * flops_per_token(n_params, cfg) / PEAK_FLOPS
    log.writerow([step, (step + 1) * B * T * A, f"{tl:.4f}", vl if vl == "" else f"{vl:.4f}", f"{tps:.0f}", f"{mfu:.3f}"])
    f.flush()
    if step % 10 == 0: print(f"step {step:5d}  loss {tl:.4f}  {tps / 1e3:.0f}k tok/s  MFU {mfu:.1%}")
