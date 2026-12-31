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

## Running a fair comparison

Every setting in `common.py` can be overridden from the environment (`BATCH`, `GRAD_ACCUM`, `TOTAL_TOKENS`,
`EVAL_EVERY`, `EVAL_TOKENS`, `WARMUP_STEPS`, ...). Compare like with like:

| run | arithmetic | command |
|---|---|---|
| uc | f32 | `python benchmarks/train_gpt2.py` |
| PyTorch eager, same arithmetic | f32, TF32 off | `AMP=0 python benchmarks/train_gpt2_torch.py` → `torch_f32.csv` |
| PyTorch eager, its fast path | bf16 autocast | `python benchmarks/train_gpt2_torch.py` → `torch.csv` |
| PyTorch compiled | bf16 autocast | `COMPILE=1 python benchmarks/train_gpt2_torch.py` → `torch_compile.csv` |

Both scripts start from the same initialization and read the same tokens, so f32 losses must agree step for step.
`UC_PROFILE=1` prints uc's GPU time by kernel kind (gemm, row, map, ...), with achieved TFLOP/s and GB/s.
