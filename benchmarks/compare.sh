#!/bin/bash
# Full-length selection and counterbalanced pairs. ROUNDS must be even.
# PRECISIONS=bf16,f32 bash benchmarks/compare.sh
#SBATCH -J uc-compare
#SBATCH -p bigTiger
#SBATCH -w itiger01
#SBATCH --gres=gpu:h100_80gb:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o /project/inniang/compilers/runs/%x-%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
if [[ -n "${SLURM_JOB_ID:-}" && -f runs/snap.sh ]]; then
  source runs/snap.sh
elif [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi
exec python benchmarks/compare.py
