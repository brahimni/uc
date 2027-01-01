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

Mean tok/s over steps 5-29.

| run | tok/s | MFU | val loss @ 30 |
|---|---|---|---|
| uc f32 (f32 GEMMs as bf16x6 on tensor cores) | 32k | 2.7% | 7.8110 |
| PyTorch eager f32 (TF32 off) | 53k | 4.6% | 7.8113 |
| uc bf16 (`BF16=1`), 5 runs | 320k (sd 0.4k) | 27.6% | 7.8046-7.8161 |
| PyTorch eager bf16 | 223k | 19.3% | 7.8162 |
| `torch.compile` of the forward only, default mode | 314k | 27.1% | 7.8017 |
| **`torch.compile` of the whole loss, `max-autotune-no-cudagraphs`**, 5 runs | **411k** (sd 0.9k) | **35.5%** | 7.8133-7.8162 |

**uc is 22% behind a well-configured `torch.compile`** (`benchmarks/compare.sh`, job 331361). That script
picks the strongest of four compile configurations, then alternates 5 rounds of uc and that configuration on one
GPU; uc was behind in every round (-21.9% to -22.4%).

An earlier version of this table compared uc with `torch.compile` of the model's forward alone, which leaves the
50k-wide cross-entropy eager. uc's 318k beat that baseline's 313k, but the comparison was unfair to PyTorch.
Compiling the loss too gives 404k, and `max-autotune` 413k. The CUDA-graphs mode (`max-autotune`) failed on this
script (parameters reused across graph replays) and was not measured, so PyTorch may go higher still.

uc's bf16 losses track PyTorch's to about 1e-3. uc's f32 losses match PyTorch f32 to 1e-4 at every evaluation.

Where uc's bf16 GPU time goes (`UC_PROFILE=1`, job 331283):
- tensor-core GEMMs: 39%, averaging 555 TFLOP/s;
- fused attention: 16% (forward 131 TF/s, dq 180, dkv 158);
- layernorm/softmax/elementwise kernels: 45%, vectorized, at 2-2.4 TB/s.

Per-kernel profiling adds event overhead, so use the profile for proportions and tok/s as the verdict.

f32 GEMMs alone (`runs/f32_bench.py`): 67-86 TF/s at GPT-2's shapes, against cuBLAS SGEMM's 48-50. They are
1.3-1.8x faster, with f32-class error (see `_gemm_f32_split` in `opt_gpu.py`). The f32 gap to PyTorch is
elsewhere: attention in f32 still runs as SIMT GEMMs plus separate softmax kernels.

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

