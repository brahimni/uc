"""d24 FP8 workload inventory and optional eager reference benchmark.

Run python benchmarks/nanochat_gemm.py for a CPU-only JSON report. On H100 use
PYTHONPATH=../nanochat ../nanochat/.venv/bin/python benchmarks/nanochat_gemm.py --torch-reference
with nanochat pinned at 92d63d4. Times include scaling, casting and layout copies.
Each sample repeats a single linear's three products eight times with fixed data,
refreshing its weight cache at the start. No optimizer, gradient accumulation,
torch.compile, or UC execution is included.
"""
import argparse
import json
import statistics

TOKENS, WIDTH, LAYERS, ACCUM = 16 * 2048, 1536, 24, 8
# Name, output width, input width, calls per microstep. Q, K, V and O are separate.
LINEARS = (
    ("attention", WIDTH, WIDTH, 4 * LAYERS),
    ("mlp_up", 4 * WIDTH, WIDTH, LAYERS),
    ("mlp_down", WIDTH, 4 * WIDTH, LAYERS),
    ("lm_head", 32768, WIDTH, 1),
)


def inventory():
    rows = []
    for name, n, k, count in LINEARS:
        for direction, m1, n1, k1 in (("forward", TOKENS, n, k), ("dX", TOKENS, k, n), ("dW", n, k, TOKENS)):
            rows.append(dict(linear=name, direction=direction, M=m1, N=n1, K=k1,
                             A="e4m3fn" if direction == "forward" else "e5m2", B="e4m3fn",
                             fast_accum=direction == "forward", calls_per_update=count * ACCUM,
                             flops_per_call=2*m1*n1*k1))
    weight_bytes = sum(n*k*count for _, n, k, count in LINEARS)
    return dict(gemms=rows, flops_per_gpu_update=sum(r["flops_per_call"]*r["calls_per_update"] for r in rows),
                cache_payload_bytes=[0, weight_bytes, 2*weight_bytes], microsteps=ACCUM)


def cycle(x, w, dy, layouts, quantize, col_major, mm):
    """0/1/2 cached layouts. The second layout stores the dX operand."""
    for i in range(ACCUM):
        if not layouts or i == 0:
            w8, sw = quantize(w, "e4m3fn")
        x8, sx = quantize(x, "e4m3fn")
        mm(x8, w8.T, sx, sw, True)
        dy8, sd = quantize(dy, "e5m2")
        if layouts < 2 or i == 0:
            wc = col_major(w8)
        mm(dy8, wc, sd, sw, False)
        mm(dy8.T.contiguous(), col_major(x8), sd, sx, False)
        del x8, dy8
        if layouts < 2:
            del wc
        if not layouts:
            del w8


def reference(samples):
    import torch
    from nanochat.fp8 import _to_col_major, _to_fp8

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        raise RuntimeError("reference benchmark requires a Hopper-class GPU or newer")
    torch.manual_seed(0)

    def quantize(x, kind):
        return _to_fp8(x, getattr(torch, "float8_" + kind))

    def mm(a, b, sa, sb, fast):
        return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, use_fast_accum=fast, out_dtype=torch.bfloat16)

    results = []
    for name, n, k, _ in LINEARS:
        x = torch.randn(TOKENS, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.float32)
        dy = torch.randn(TOKENS, n, device="cuda", dtype=torch.bfloat16)
        for layouts in range(3):
            args = (x, w, dy, layouts, quantize, _to_col_major, mm)
            cycle(*args)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(samples):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                cycle(*args)
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            results.append(dict(linear=name, cached_layouts=layouts, cycle_ms=times,
                                median_cycle_ms=statistics.median(times),
                                peak_allocated_bytes=torch.cuda.max_memory_allocated()))
            del args
        del x, w, dy
    return dict(gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                cuda_version=torch.version.cuda, measurements=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-reference", action="store_true")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    report = inventory()
    report["mode"] = "torch_eager_reference" if args.torch_reference else "inventory_only"
    if args.torch_reference:
        report["reference"] = reference(args.samples)
    print(json.dumps(report))
