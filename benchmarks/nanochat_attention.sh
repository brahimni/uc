#!/bin/bash
#SBATCH -J uc-window
#SBATCH -p bigTiger
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -c 2
#SBATCH --mem=6G
#SBATCH -t 00:05:00
#SBATCH -o /project/inniang/compilers/runs/%x-%j.out
set -eo pipefail
cd /project/inniang/compilers
export PYTHONPATH=compiler OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export UC_LIBNVRTC=/project/inniang/nanochat/.venv/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12
nvidia-smi --query-gpu=name,compute_cap --format=csv
.venv/bin/python -u benchmarks/nanochat_attention.py "$@"
