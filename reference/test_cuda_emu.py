"""The emulator must notice the mistakes GPU kernels make.  Needs no GPU:  pytest reference/test_cuda_emu.py"""
import os, pathlib, signal, subprocess, sys
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
HEAD = 'extern "C" __global__ void kernel(float *a) { __shared__ float s[64]; const int t = threadIdx.x;'
KERNELS = {
  "correct": ("s[t] = t; __syncthreads(); a[t] = s[63 - t]; }", "ok"),
  "missing barrier": ("s[t] = t; a[t] = s[63 - t]; }", "wrong"),
  "write past the end": ("a[t + 1] = t; }", "SIGSEGV"),          # a guard page follows the buffer
  "write before the start": ("a[t - 1] = t; }", "before a"),
  "divergent shuffle": ("a[t] = t & 1 ? __shfl_xor_sync(0xffffffffu, 1.0f, 1) : 0.0f; }", "warp"),
  "divergent barrier": ("if (t < 40) __syncthreads(); a[t] = 63 - t; }", "__syncthreads"),
  "uninitialized output": ("if (t != 5) a[t] = 63 - t; }", "wrong"),
}
RUN = """
import sys; sys.path[:0] = [{compiler!r}, {tests!r}, {reference!r}]
import cuda_emu; cuda_emu.enable()
import numpy as np
from uc.runtime import cuda
dev, buf = cuda.device("CUDA"), cuda.alloc(64, np.float32, "CUDA")
step = cuda._Step(dev.function({src!r}), 1, 64, (0,))
cuda.exec_kernel(cuda.CompiledKernel("k", dev, (step,), (), 0, 0), {{0: buf}})
print("ok" if np.array_equal(cuda.download(buf), 63.0 - np.arange(64)) else "wrong")
"""


@pytest.mark.parametrize("name", KERNELS)
def test_emulator_catches(name):
  body, expect = KERNELS[name]
  code = RUN.format(compiler=str(ROOT / "compiler"), tests=str(ROOT / "tests"), reference=str(ROOT / "reference"), src=HEAD + body)
  r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "UC_EMU_SEED": "1"})
  out = r.stdout + r.stderr + ("SIGSEGV" if r.returncode == -signal.SIGSEGV else "")
  assert expect in out, out
