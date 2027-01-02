"""Offline d24 operand sizes and Hopper compile smoke test. Run with PYTHONPATH=compiler."""
import json
from uc.runtime.cuda import Nvrtc, SM90A_MARK


def probe(compiler, a, b):
    # Compile only. The two operands are shared-memory descriptors, not pointers.
    src = SM90A_MARK + r"""
extern "C" __global__ void probe(unsigned long long a, unsigned long long b, float *out) {
  float x, y, z, w;
  asm volatile(
    "{ .reg .pred p; setp.eq.s32 p, 0, 1;\n"
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.TYPEA.TYPEB {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned 0; }\n"
    : "=f"(x), "=f"(y), "=f"(z), "=f"(w) : "l"(a), "l"(b) : "memory");
  out[threadIdx.x] = x+y+z+w;
}
"""
    binary = compiler.compile(src.replace("TYPEA", a).replace("TYPEB", b), 90)
    if not binary.startswith(b"\x7fELF"):
        raise RuntimeError("Expected sm_90a cubin. Check NVRTC version and unset UC_PTX.")
    return len(binary)


def storage():
    # Per GPU, individual buffers only. Excludes scales, padding and workspaces.
    m, d, v, layers = 16 * 2048, 1536, 32768, 24
    weights = layers * (4*d*d + 2*d*4*d) + d*v
    return dict(fp8_weight_layout=weights, two_fp8_weight_layouts=2*weights,
                bf16_residual=2*m*d, bf16_mlp_hidden=2*m*4*d,
                fp32_logits=4*m*v, bf16_attention_scores=2*m*12*2048)


if __name__ == "__main__":
    compiler = Nvrtc()
    pairs = [("e4m3", "e4m3"), ("e5m2", "e4m3"), ("e4m3", "e5m2")]
    print(json.dumps(dict(nvrtc=compiler.version, buffer_bytes=storage(),
                          cubin_bytes={a+"_"+b: probe(compiler, a, b) for a,b in pairs})))
