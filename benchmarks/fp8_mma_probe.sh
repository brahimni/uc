#!/bin/bash
#SBATCH -J uc-fp8-probe
#SBATCH -p bigTiger
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:03:00
#SBATCH -o /project/inniang/compilers/runs/%x-%j.out
set -eo pipefail
cd /project/inniang/compilers
export UC_LIBNVRTC=/project/inniang/nanochat/.venv/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12
nvidia-smi --query-gpu=name,compute_cap --format=csv
PYTHONPATH=compiler .venv/bin/python -u benchmarks/fp8_mma_probe.py --run
