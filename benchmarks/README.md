# Benchmarks (weeks 7–11)

These are scripts, not tests. Run them on your machine and keep the numbers in your `REPORT.md`.

| script | week | what it measures |
|---|---|---|
| `roofline.py` | 7–9 | achieved FLOP/s, GB/s, and arithmetic intensity table for a sweep of kernels (CPU or CUDA) |
| `generate.py` | 11 | Qwen2.5-1.5B decode tokens/s at batch 1, as a fraction of the memory-bandwidth bound (`HBM_GBPS`) |
| `train_gpt2.py` | 11 | GPT-2 124M on FineWeb with **your** compiler (writes `benchmarks/out/uc.csv`; scale via `TOTAL_TOKENS`) |
| `train_gpt2_torch.py` | 11 | the same run in PyTorch (`torch.csv`, or `torch_compile.csv` with `COMPILE=1`) |

Targets for week 11 (scale `TOTAL_TOKENS`, `HBM_GBPS`, `PEAK_TFLOPS` to your GPU):

* **Inference:** batch-1 decode ≥ 25% of `bandwidth / bytes_of_weights` tokens/s for v1 (50% stretch on H100).
* **Training:** at equal tokens, your validation loss matches `train_gpt2_torch.py` within 1%; MFU ≥ 25% of PyTorch eager for v1 (50% stretch with bf16 + FlashAttention backward).

## Results (H100 80GB, GPT-2 124M, B=16 x 1024, accum 2, 30 steps; CSVs in `results/`)

Mean tok/s over steps 5-29.  Latest numbers (2027-01-01, commit dada41e; job 332930, log and CSVs in
`results/compare/`).  Each row is the mean of alternating rounds on one GPU (uc, then PyTorch, then uc, ...), so
drift in clocks or temperature hits both sides alike.

| run | rounds | tok/s (mean ± sd) | MFU | val loss @ 30 |
|---|---|---|---|---|
| **uc bf16** (`BF16=1`) | 5 | **419.0k ± 0.7k** | 36.2% | 7.7953-7.8155 |
| `torch.compile` bf16, whole loss, `max-autotune-no-cudagraphs` (the strongest of four modes) | 5 | 411.2k ± 0.8k | 35.6% | 7.8040-7.8147 |
| `torch.compile` bf16, whole loss, `max-autotune` (CUDA graphs) | 1 (12 steps) | 409.5k | 35.4% | |
| `torch.compile` bf16, whole loss, default mode | 1 (12 steps) | 403.5k | 34.9% | |
| `torch.compile` bf16, model forward only (the old, unfair baseline) | 1 (12 steps) | 316.7k | 27.4% | |
| **uc f32** (f32 GEMMs as bf16x6 on tensor cores, fused f32 attention) | 3 | **59.3k ± 0.1k** | 5.1% | 7.8111 |
| `torch.compile` f32, whole loss, `max-autotune-no-cudagraphs` (TF32 off) | 3 | 54.9k ± 0.1k | 4.7% | 7.8113-7.8114 |
| PyTorch eager f32 (TF32 off) | 3 | 52.9k ± 0.0k | 4.6% | 7.8113-7.8114 |

**bf16: uc is 1.9% ahead of the strongest `torch.compile` configuration** (per round +1.7%, +2.0%, +2.0%,
+2.3%, +1.5%; ahead in 5 of 5).  `benchmarks/compare.sh` tries four compile configurations for 12 steps, keeps the
fastest, then alternates 30-step rounds.  The margin is small: it is a lead on this model, batch and GPU, not a
general claim.  **f32: uc is ahead of both PyTorch modes** (3 of 3 rounds; PyTorch with TF32 off; uc's f32 GEMMs
split each operand into three bf16 parts and keep f32-class error).

The val losses at step 30 are 7.815 on both sides except in rounds where one chaotic early step lands
differently (uc rounds 2 and 4, torch round 4, about 7.795-7.804): atomics in the embedding gradient change
summation order between runs.  `UC_DETERMINISTIC=1` makes uc bit-reproducible.

History: uc was 22% behind this baseline in job 331361, 11.5% in job 332047, 0.5-1% in the morning of
2027-01-01; the last steps were the warp-specialized attention forward and staged-row epilogues (attention
forward 160 -> 105 us a layer, faster than FlashAttention-2's 130; backward 450 -> 412 us vs its 383 in three
kernels).  In isolation (CUPTI, `runs/gemm_prof.py`) uc's GEMMs at GPT-2's 11 shapes total 2733 us vs cuBLAS 2851
us, each within -8%..+8% of cuBLAS.  An earlier version of this table compared uc with `torch.compile` of the
model's forward alone, which leaves the 50k-wide cross-entropy eager; that comparison was unfair to PyTorch.

uc's bf16 losses track PyTorch's to about 1e-3; its f32 losses match PyTorch f32 to 1e-4 at every evaluation.
Per-kernel profiling with `UC_PROFILE=1` adds event overhead; `benchmarks/uc_cupti.py` gives exact kernel times.

## Counterbalanced results after the audit (2027-01-01, jobs 333381 and 333382)

`benchmarks/compare.py` (wrapped by `compare.sh`) runs every configuration at full length in a fresh directory,
validates each CSV and log, picks the fastest `torch.compile` mode, then alternates which side starts each round.
Raw data: `results/counterbalanced/`.

| precision | selected torch.compile | uc tok/s | torch tok/s | paired gains |
|---|---|---:|---:|---|
| bf16 | `max-autotune-no-cudagraphs` | 431.1k | 416.6k | +3.69%, +3.30% (mean +3.49%) |
| f32 | `max-autotune` (CUDA graphs) | 59.8k | 55.2k | +8.33%, +8.47% (mean +8.40%) |

What changed since job 332930:

* **Warp-specialized attention backward** (`UC_ATTN_WS_BWD`, default only on the measured Hopper shape): a
  producer warp streams Q, dO and statistics through a 3-stage ring. 370.5 us vs 415 us a layer; fwd+bwd is
  476 us vs FlashAttention-2's 516 us (`runs/green/333439.out`).
* **Vocabulary cross-entropy** (`UC_VOCAB_CE=1`, default): reads one target logit per row and reuses the online
  max/sum in the projection gradient. 11.21 vs 11.47 ms a microbatch (`profile_vocab.py`). Keeping logits in
  registers (`UC_VOCAB_FUSE=1`) and pairing GEMM clusters (`UC_GEMM_CLUSTER=all`) were not faster and stay off.
* **Training-weighted GEMM profile** (`gemm_profile.py` on a `UC_PROFILE_CSV`): 294 GEMMs an update, 36.1 ms.
  The transformer blocks take 26.0 ms, the vocabulary projection 3.56 ms and its dX/dW 3.15/3.35 ms.

## Running a fair comparison

Every setting in `common.py` can be overridden from the environment (`BATCH`, `GRAD_ACCUM`, `TOTAL_TOKENS`,
`EVAL_EVERY`, `EVAL_TOKENS`, `WARMUP_STEPS`, ...). Compare like with like:

| run | arithmetic | command |
|---|---|---|
| uc | f32 | `python benchmarks/train_gpt2.py` → `uc.csv` |
| uc, mixed precision | bf16 autocast, f32 master weights | `BF16=1 python benchmarks/train_gpt2.py` → `uc_bf16.csv` |
| PyTorch eager, same arithmetic | f32, TF32 off | `AMP=0 python benchmarks/train_gpt2_torch.py` → `torch_f32.csv` |
| PyTorch eager, its fast path | bf16 autocast | `python benchmarks/train_gpt2_torch.py` → `torch.csv` |
| PyTorch compiled | bf16 autocast | `COMPILE=1 python benchmarks/train_gpt2_torch.py` → `torch_compile.csv` |

Both scripts start from the same initialization and read the same tokens, so f32 losses must agree step for step.
`UC_PROFILE=1` prints uc's GPU time by kernel kind (gemm, row, map, ...), with achieved TFLOP/s and GB/s.

`BF16=1` uses `Tensor.autocast(dtypes.bf16)`, which follows torch.autocast's rules. Matmuls and attention run in
bf16 on tensor cores; attention is the fused kernel, forward and backward. A bf16 value meeting an f32 one
promotes to f32, so the bias adds, layernorm, GELU, residual stream and loss stay f32, as in the PyTorch run. The
optimizer step (gradient clipping plus both AdamW groups) is one replayed graph, `optim.FusedStep`;
`UC_EAGER_OPT=1` runs the old host loop instead.

Set `UC_DETERMINISTIC=1` for runs you compare. It makes the embedding gradient's scatter-add fixed point (int64)
and routes attention's dQ through the separate kernel that visits keys in a fixed order, instead of the fused
backward's unordered float reductions. `python benchmarks/check_determinism.py` trains twice for 30 steps and
compares SHA-256 hashes of every final parameter (job 333441: both `b631b47e...`, val 7.8148). With tiny batches the noise
matters: at `BATCH=4 GRAD_ACCUM=1`, step 19 of 20 is chaotic. The early layers' gradients there change by 2-3x
for a 1% change in the weights, in PyTorch as well. Identical uc runs without the flag then ended between 8.17
and 8.24 validation loss (PyTorch: 8.161-8.164 across its SDPA backends). Through step 18 both track to 1e-4.

