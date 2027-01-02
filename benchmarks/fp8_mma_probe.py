"""One native SM89 warp per 16x8x32 GEMM. Compile offline or use --run for a numerical check.

A and B are float32 [16,32] and [8,32] matrices. Each lane converts four
consecutive values to FP8, then the warp computes A @ B.T with FP32 accumulators.
This isolates conversion, register packing and MMA from scaling/layout tuning.
"""
import argparse
import json
import numpy as np
from uc.runtime import cuda

PAIRS = (("e4m3", "e4m3"), ("e5m2", "e4m3"), ("e4m3", "e5m2"))


def source(a, b):
    if (a, b) not in PAIRS:
        raise ValueError("unexpected operand types")
    return r"""
#define PACK(NAME,FMT) \
__device__ __forceinline__ unsigned NAME(const float *p) { \
  unsigned short lo, hi; \
  asm("cvt.rn.satfinite." FMT "x2.f32 %0,%1,%2;" : "=h"(lo) : "f"(p[1]),"f"(p[0])); \
  asm("cvt.rn.satfinite." FMT "x2.f32 %0,%1,%2;" : "=h"(hi) : "f"(p[3]),"f"(p[2])); \
  return unsigned(lo) | (unsigned(hi) << 16); \
}
PACK(pa, "TYPEA")
PACK(pb, "TYPEB")
extern "C" __global__ void kernel(const float *A, const float *B, float *C) {
  int row = threadIdx.x / 4, lane = threadIdx.x % 4;
  A += blockIdx.x*512 + row*32 + lane*4;
  B += blockIdx.x*256 + row*32 + lane*4;
  C += blockIdx.x*128 + row*8 + lane*2;
  float x = 0, y = 0, z = 0, w = 0;
  asm("mma.sync.aligned.m16n8k32.row.col.f32.TYPEA.TYPEB.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(x), "+f"(y), "+f"(z), "+f"(w)
      : "r"(pa(A)), "r"(pa(A+256)), "r"(pa(A+16)), "r"(pa(A+272)),
        "r"(pb(B)), "r"(pb(B+16)));
  C[0]=x; C[1]=y; C[64]=z; C[65]=w;
}
""".replace("TYPEA", a).replace("TYPEB", b)


def rounded(x, fmt):
    """Round bounded normal inputs (zero or 0.25 <= abs(x) < 2) to nearest even."""
    bits = 3 if fmt == "e4m3" else 2
    step = np.exp2(np.floor(np.log2(np.maximum(np.abs(x), 0.25))) - bits)
    return np.rint(x / step) * step


def run(a, b):
    dev = cuda.device("CUDA:0")
    if dev.arch < 89:
        raise RuntimeError(f"SM{dev.arch} does not support FP8 MMA")
    tiles = 128
    rng = np.random.default_rng(92)
    def operand(rows):
        # Multiples of 1/128 include exact rounding ties.
        shape = (tiles, rows, 32)
        return (rng.integers(32, 256, shape) * rng.choice([-1, 1], shape)).astype(np.float32) / 128
    x, y = operand(16), operand(8)
    # Six selection tiles isolate conversions on each operand from summation.
    y[:4] = np.eye(32, dtype=np.float32).reshape(4, 8, 32)
    x[4:6] = np.eye(32, dtype=np.float32).reshape(2, 16, 32)
    expected = rounded(x, a) @ rounded(y, b).transpose(0, 2, 1)
    bufs = {0: cuda.upload(x, "CUDA:0"), 1: cuda.upload(y, "CUDA:0"),
            2: cuda.alloc(expected.size, np.float32, "CUDA:0")}
    step = cuda._Step(dev.function(source(a, b)), tiles, 32, (0, 1, 2))
    kernel = cuda.CompiledKernel("fp8_mma", dev, (step,), (), expected.size * 64,
                                 x.nbytes + y.nbytes + expected.nbytes)
    cuda.exec_kernel(kernel, bufs)
    actual = cuda.download(bufs[2]).reshape(expected.shape)
    np.testing.assert_array_equal(actual[:6], expected[:6])
    # A hardware FP8 MMA can differ from ideal FP32 summation. Limit dense
    # errors to two units of the finest E4M3 product grid on this input range.
    np.testing.assert_allclose(actual[6:], expected[6:], atol=2*(1/32)**2, rtol=0)
    return dict(arch=dev.arch, tiles=tiles, outputs=actual.size, exact_selection_outputs=actual[:6].size,
                dense_differences=int(np.count_nonzero(actual[6:] != expected[6:])),
                max_abs_error=float(np.max(abs(actual-expected))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    compiler = cuda.Nvrtc()
    print(json.dumps(dict(nvrtc=compiler.version, target="sm_89", execution=args.run)))
    for a, b in PAIRS:
        binary = compiler.compile(source(a, b), 89)
        if not binary.startswith(b"\x7fELF"):
            raise RuntimeError("expected an SM89 cubin")
        print(json.dumps(dict(a=a, b=b, cubin_bytes=len(binary), result=run(a,b) if args.run else None)))
