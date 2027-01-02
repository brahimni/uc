#!/bin/bash
#SBATCH -J uc-peer
#SBATCH -p bigTiger
#SBATCH --gres=gpu:rtx_6000:2
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:05:00
#SBATCH -o /project/inniang/compilers/runs/%x-%j.out
set -eo pipefail
cd /project/inniang/compilers
export PYTHONPATH=compiler UC_LIBNVRTC=/project/inniang/nanochat/.venv/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12
nvidia-smi topo -m
.venv/bin/python benchmarks/peer_bandwidth.py --mib 64 --repeat 20
