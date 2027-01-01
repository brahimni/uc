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

Mean tok/s over steps 5-29.  Latest numbers (2027-01-01, commit 479db69; jobs 331887, 332047):

| run | tok/s | MFU | val loss @ 30 |
|---|---|---|---|
| **uc f32** (f32 GEMMs as bf16x6 on tensor cores, fused f32 attention) | **58.5k** | 5.0% | 7.8111 |
| PyTorch eager f32 (TF32 off) | 53.0k | 4.6% | 7.8114 |
| `torch.compile` f32, whole loss, `max-autotune-no-cudagraphs` (TF32 off) | 55.4k | 4.8% | 7.8113 |
| uc bf16 (`BF16=1`), 2 runs | 364.9k | 31.5% | 7.8147-7.8148 |
| PyTorch eager bf16 | 223k | 19.3% | 7.8162 |
| **`torch.compile` bf16, whole loss, `max-autotune-no-cudagraphs`**, 2 runs | **412.2k** | **35.6%** | 7.8155-7.8198 |

**f32: uc is ahead of both PyTorch modes** (one run each, job 331887).  PyTorch runs f32 with TF32 off; uc's f32
GEMMs split each operand into three bf16 parts on the tensor cores and keep f32-class error (losses match to
1e-4), and its f32 attention is one fused kernel forward and one backward.

**bf16: uc is 11.5% behind a well-configured `torch.compile`** (2 alternating rounds, job 332047; it was 22%
behind in job 331361 and 15.2% in job 331887).  `benchmarks/compare.sh` picks the strongest of four compile
configurations, then alternates rounds of uc and that configuration on one GPU.  The CUDA-graphs mode
(`max-autotune`) fails on this script (parameters reused across graph replays), so PyTorch may go higher still.

Where the bf16 gap is, CUPTI per training step (ms; uc includes two evaluation passes, about 3%; PyTorch's Triton
matmul template is counted as a GEMM):

| role | uc | torch.compile |
|---|---|---|
| GEMMs | 38.9 | 33.5 |
| attention (forward + backward) | 16.4 | 12.6 |
| layernorm, softmax, elementwise, loss, optimizer | 34.3 | 29.3 |

An earlier version of this table compared uc with `torch.compile` of the model's forward alone, which leaves the
50k-wide cross-entropy eager.  uc's 318k beat that baseline's 313k, but the comparison was unfair to PyTorch.

uc's bf16 losses track PyTorch's to about 1e-3; its f32 losses match PyTorch f32 to 1e-4 at every evaluation.
Per-kernel profiling with `UC_PROFILE=1` adds event overhead; `benchmarks/uc_cupti.py` gives exact kernel times.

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

Set `UC_DETERMINISTIC=1` for runs you compare: uc's only nondeterministic kernel is the embedding gradient's
float atomic scatter-add, and this makes it bit-reproducible (int64 fixed point). With tiny batches the noise
matters: at `BATCH=4 GRAD_ACCUM=1`, step 19 of 20 is chaotic. The early layers' gradients there change by 2-3x
for a 1% change in the weights, in PyTorch as well. Identical uc runs without the flag then ended between 8.17
and 8.24 validation loss (PyTorch: 8.161-8.164 across its SDPA backends). Through step 18 both track to 1e-4.

