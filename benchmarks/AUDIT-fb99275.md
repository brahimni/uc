# GPT-2 training audit at fb99275

The archived job 332930 tested dada41e. The diff to fb99275 leaves compiler, training code and model reference unchanged. The old GitHub URL redirected to brahimni/uc and git ls-remote returned fb99275eb6c634a010e157b16e6141b5cdb00553 for feat/cpu-compiler. No push was attempted.

## Archived throughput

Run `python benchmarks/audit_compare.py` from the repository root. It checks row counts, step and token sequences and finite metrics for all 23 CSVs. Each update processes 32,768 tokens. The table uses the mean of step rates for steps 5 through 29. The last column instead divides the tokens by the summed step times inferred from the rounded CSV rates, then averages paired gains.

| Comparison | Rounds | uc tok/s | Reference tok/s | Mean paired gain | Gain by elapsed time |
|---|---:|---:|---:|---:|---:|
| BF16 vs compiled | 5 | 419,038 | 411,229 | 1.90% | 1.88% |
| f32 inputs vs compiled | 3 | 59,260 | 54,923 | 7.90% | 7.89% |
| f32 inputs vs eager | 3 | 59,260 | 52,874 | 12.08% | 12.07% |

The original job ran uc first in every round. Its BF16 screen tried four configurations for 12 updates each, retaining seven samples per candidate. Whole-loss max-autotune-no-cudagraphs won at 416,356 tok/s. Whole-loss max-autotune reached 409,546 with an extra gradient copy for graph replay. Only the winner got five long runs. The f32 comparison used that one compile configuration without a separate search. No claim about every torch.compile setup follows. The Slurm request and single-job log support a common H100, though the archive has no UUID.

The benchmark runners share initialization, tied weights, data order, schedule, accumulation, clipping and AdamW grouping. Both synchronize around training, read losses after queuing updates and exclude validation. WARMUP_STEPS controls learning rate. CSV step 29 is the last training row. Validation at step 30 appears only in logs. The largest archived paired BF16 gap was 0.0189 at round 2. The small loss gaps meet the benchmark's 1% criterion. They cannot establish numerical identity or isolate the cause of the variation.

## Precision and proof limits

* Both scripts use benchmarks/common.py's 989 TFLOP/s BF16 denominator, including the f32 rows. Treat these as normalized model throughput. They do not measure native FP32 utilization.
* compiler/uc/opt_gpu.py uses six BF16 products for eligible f32 GEMMs. PyTorch disables TF32. Even with exact summation, take both inputs as 1 + 2^-12 + 2^-23. Their high, middle and low parts are 1, 2^-12 and 2^-23. Rounded to binary32, the six-term square is 1.000488519668579 and the full square is 1.0004886388778687. Part B bounds discarded terms under assumptions. Its stated 3 × 2^-24 relative bound alone cannot imply the docstring's half-ULP claim or bound a full dot product after cancellation.
* formal/gpu.py G passed 27/27. G0 checks source substrings, G1 checks affine indices for six constructed layouts plus two deliberately perturbed strides, G2 enumerates lane coverage, and G3 checks alignment arithmetic. These checks cover the benchmark layouts. They do not execute generated CUDA, establish synchronization safety, prove numerical values or validate all accepted plans.
* formal/tv.py reported 2,872 proved whole simplifications, six trusted, one unknown and 29 containing loops out of 2,908. formal/tv_kernels.py reported 221 exact, 885 unchanged and 802 skipped comparisons. Neither found counterexamples. Renderer plans and large kernels are among the skips.

## Execution and optimization

The .uir fixtures exercise compiler stages. GPT-2 builds UOps from Python. The JIT captures separate signatures with and without existing gradient buffers and resolves current weights at replay (compiler/uc/jit.py). FusedStep supplies learning rate and bias corrections as runtime data. schedule.py pairs attention gradients. opt_gpu.py selects the Hopper forward and expands fused backward into a dQ zero, main kernel and final map. runtime/cuda.py renders and launches the program steps. renderer_cuda.py stages 64 [O | L] rows per compute warpgroup and [dK | dV] per backward block. The dQ reduction is separate from those output copies.

Local profiler job 332916 recorded 104.9 µs forward and 412.5 µs backward versus 128.4 and 381.8 µs across the relevant Flash kernels. Disabling backward row staging gave 449.5 µs. These are isolated measurements. Job 332916 also logged failed assertions about detecting the staged source. The current test uses a dKV-specific marker, and later job 332930 passed. The profile in job 332931 attributed 11.9% of uc kernel time to attention backward and 46.2% to BF16 GEMMs.

Job 332940's default 11-case sum was 2,733 vs 2,851 µs. The LM head alone saved 153.4 µs, exceeding the entire 118 µs advantage. Removing it leaves about 939 vs 904 µs. The sum counts each case once, omits LM-head backward and does not weight the transformer blocks by 12. Profile the actual training mix before attributing the remaining cost to attention alone.

Matching 383 µs from 412.5 across 24 calls saves about 0.71 ms of a 78.2 ms update, roughly 0.9% if fully exposed. Compare a warp-specialized backward against the existing path on whole-step time, including dQ initialization and conversion. Also measure the wide vocabulary projection, backward and loss together. Require gradient checks and counterbalanced timed rounds for each variant.

The shell runners reuse output paths, accept partial screening files and lack fail-fast propagation. Use fresh job directories, explicit precision flags, checked exits, complete CSVs and logged final validation before selection. Repeat the top two modes at full length per precision and alternate which implementation starts.

## Reproducibility finding

Job 333192 ran a fixed-input causal BF16 attention test with UC_DETERMINISTIC=1 on H100 (B4 H12 T1024 D64). In six repeats the output, dK and dV were identical, but 11–20 dQ entries differed per repeat, by up to 0.00048828125. opt_gpu.py:471 switches float scatter accumulation to fixed point. schedule.py:1047 still permits fused attention backward, with multiple floating-point contributions to each dQ row (opt_gpu.py:1285 and renderer_cuda.py:2389).

Job 333193 repeated the 30-update BF16 training twice per setting on one H100. It hashed the raw bytes of every final parameter in parameter order with SHA-256. UC_DETERMINISTIC=1 was enabled throughout.

| UC_ATTN_FUSED_BWD | Validation losses | Final model hash prefixes |
|---|---|---|
| 1 (default) | 7.8017, 7.8038 | 93f28ccc2121, a0635cfec902 |
| 0 | 7.8142, 7.8142 | 4bc4d7fbd8ab, 4bc4d7fbd8ab |

The flag alone fails the bit-reproducibility claim. Disabling fused attention backward as well produced matching parameters in this control. This does not isolate the source of PyTorch's variation. For a deterministic uc mode, route dQ through a fixed-order reduction and add a repeat test comparing bytes. Remeasure that configuration separately from default throughput.

## Fresh checks

* Using the repository virtual environment, weeks 1–7 plus tests/formal had 639 passes, four skips, four deselections and one solver timeout (B3b, 120 seconds). The isolated retry passed unchanged. Weeks 10–11 passed 92/92 after activating the virtual environment to put its clang wrapper on PATH. The first invocation without activation had 12 missing-clang errors.
* Standalone rules.py passed, including 64,010 constant-folding cases. gpu.py passed 130/130. Translation validation coverage is recorded above.
* Job 333192 repeated the archived GPU command for weeks 8, 9, 11/mine and 6. It passed 728 with 20 skipped and seven deselected. This is a mixed test selection, not 728 distinct GPU kernels.

## Independent training replay

Job 333191 used one 700 W H100 80GB HBM3 (GPU-9c4aee8d-0235-08d9-f34c-cd9d8dc5f9da), torch 2.9.1+cu128 and the original 30-step configuration. PyTorch ran first for both pairs in each precision. The screen and eager runs were checked from the archive. The replay compares the selected whole-loss configuration only.

| Precision | uc tok/s | Compiled tok/s | Paired gains | Mean |
|---|---:|---:|---|---:|
| BF16 | 424,515 | 416,212 | 1.87%, 2.12% | 2.00% |
| f32 inputs | 60,185 | 55,371 | 8.52%, 8.87% | 8.69% |

Validation pairs (uc vs PyTorch) were 7.8028 vs 7.8148 and 7.8153 vs 7.8196 for BF16, 7.8111 vs 7.8113 and 7.8110 vs 7.8113 for f32. The last uc process waited on storage before GPU initialization. Its slowest included step still ran at 59,806 tok/s. Run `python benchmarks/audit_compare.py --replay runs/audit-fb99275/333191` for the paired replay statistics.
