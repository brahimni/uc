#!/bin/bash
# uc vs PyTorch on GPT-2 124M (B=16 x 1024, accum 2): one GPU, runs alternated so drift in clocks or temperature
# hits both sides alike.  Stage 1 picks the strongest torch.compile configuration (12 steps each); stage 2 runs
# ROUNDS rounds of {uc bf16, best torch.compile}, 30 steps each.  CSVs -> benchmarks/out/cmp/, summary at the end.
#   sbatch benchmarks/compare.sh      (or bash benchmarks/compare.sh on a GPU node)
#SBATCH -J uc-compare
#SBATCH -p bigTiger
#SBATCH -w itiger01
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o /project/inniang/compilers/runs/%x-%j.out
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f runs/snap.sh ] && source runs/snap.sh || source .venv/bin/activate
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
export UC_CACHE_DIR=/tmp/uc-cache-${SLURM_JOB_ID:-local} PEAK_TFLOPS=989 BATCH=16 GRAD_ACCUM=2 WARMUP_STEPS=10
export EVAL_EVERY=10 EVAL_TOKENS=$((16*1024*4))
ROUNDS=${ROUNDS:-5}
O=benchmarks/out/cmp
mean() { python - "$1" <<'PY'
import csv, sys, statistics as st
v = [float(r["tok_per_s"]) for r in csv.DictReader(open(sys.argv[1])) if int(r["step"]) >= 5]
print(f"{st.mean(v):.0f}")
PY
}
echo "== stage 1: torch.compile configurations, 12 steps"
export TOTAL_TOKENS=$((16*1024*2*12))
best=""; bestv=0
for cfg in "fwd:default" "loss:default" "loss:max-autotune-no-cudagraphs" "loss:max-autotune"; do
  what=${cfg%%:*}; mode=${cfg#*:}; tag=torch_compile_${what}_${mode}
  [ "$mode" = default ] && m="" || m=$mode
  [ "$what" = loss ] && cl=1 || cl=0
  COMPILE=1 COMPILE_LOSS=$cl COMPILE_MODE=$m CSV_NAME=cmp/$tag.csv python benchmarks/train_gpt2_torch.py > $O/$tag.log 2>&1
  if [ -s $O/$tag.csv ] && [ $(wc -l < $O/$tag.csv) -gt 6 ]; then v=$(mean $O/$tag.csv); else v=0; tail -3 $O/$tag.log; fi
  echo "$tag: $v tok/s"
  if [ "$v" -gt "$bestv" ]; then bestv=$v; best=$cfg; fi
done
echo "best: $best ($bestv tok/s)"
what=${best%%:*}; mode=${best#*:}; [ "$mode" = default ] && mode=""; [ "$what" = loss ] && cl=1 || cl=0
echo "== stage 2: $ROUNDS alternating rounds, 30 steps"
export TOTAL_TOKENS=$((16*1024*2*30))
for r in $(seq 1 $ROUNDS); do
  BF16=1 CSV_NAME=cmp/uc_bf16_r$r.csv python benchmarks/train_gpt2.py > $O/uc_bf16_r$r.log 2>&1
  COMPILE=1 COMPILE_LOSS=$cl COMPILE_MODE=$mode CSV_NAME=cmp/torch_best_r$r.csv python benchmarks/train_gpt2_torch.py > $O/torch_best_r$r.log 2>&1
  echo "round $r: uc $(mean $O/uc_bf16_r$r.csv)  torch.compile($best) $(mean $O/torch_best_r$r.csv)  val@30 uc $(grep 'val' $O/uc_bf16_r$r.log | tail -1 | awk '{print $NF}') torch $(grep 'val' $O/torch_best_r$r.log | tail -1 | awk '{print $NF}')"
done
python - "$ROUNDS" "$best" <<'PY'
import csv, sys, statistics as st
R, best = int(sys.argv[1]), sys.argv[2]
def m(p): return st.mean(float(r["tok_per_s"]) for r in csv.DictReader(open(p)) if int(r["step"]) >= 5)
u = [m(f"benchmarks/out/cmp/uc_bf16_r{r}.csv") for r in range(1, R + 1)]
t = [m(f"benchmarks/out/cmp/torch_best_r{r}.csv") for r in range(1, R + 1)]
d = [a / b - 1 for a, b in zip(u, t)]
print(f"uc bf16            mean {st.mean(u)/1e3:.1f}k  sd {st.stdev(u)/1e3:.1f}k  runs {[round(x/1e3,1) for x in u]}")
print(f"torch.compile best mean {st.mean(t)/1e3:.1f}k  sd {st.stdev(t)/1e3:.1f}k  runs {[round(x/1e3,1) for x in t]}  ({best})")
print(f"uc / torch - 1 per round: {[f'{x:+.1%}' for x in d]}  mean {st.mean(d):+.1%}  sd {st.stdev(d):.1%}  uc ahead in {sum(x > 0 for x in d)}/{R}")
PY
