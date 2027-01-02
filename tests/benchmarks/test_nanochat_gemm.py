from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from nanochat_gemm import inventory, cycle


def test_d24():
    report = inventory()
    assert report["cache_payload_bytes"] == [0, 696 << 20, 1392 << 20]
    assert report["flops_per_gpu_update"] == 6 * 729808896 * 262144
    for direction in ["forward", "dX", "dW"]:
        rows = [r for r in report["gemms"] if r["direction"] == direction]
        assert sum(r["calls_per_update"] for r in rows) == 145*8
        assert all(r["K"] % 32 == 0 and r["M"] % 64 == 0 and r["N"] % 8 == 0 for r in rows)


class Matrix(np.ndarray):
    def contiguous(self):
        return self.copy(order="C")


@pytest.mark.parametrize("layouts", [0, 1, 2])
def test_cache_and_products(layouts):
    # Stand-ins check orchestration and orientation independently of torch or CUDA.
    x, w, dy = [np.arange(m*n).reshape(m, n).view(Matrix) for m, n in [(5,3), (4,3), (5,4)]]
    conversions, columns, products = [], [], []

    def quantize(t, kind):
        conversions.append((id(t), kind))
        return t, id(t)

    def col_major(t):
        columns.append(id(t))
        return t.copy(order="F")

    def mm(a, b, sa, sb, fast):
        assert a.flags.c_contiguous and b.flags.f_contiguous
        products.append((a @ b, sa, sb, fast))

    cycle(x, w, dy, layouts, quantize, col_major, mm)
    assert conversions.count((id(w), "e4m3fn")) == (1 if layouts else 8)
    assert conversions.count((id(x), "e4m3fn")) == conversions.count((id(dy), "e5m2")) == 8
    assert columns.count(id(w)) == (1 if layouts == 2 else 8)
    expected = [(x @ w.T, id(x), id(w), True), (dy @ w, id(dy), id(w), False),
                (dy.T @ x, id(dy), id(x), False)] * 8
    assert len(products) == len(expected)
    for actual, wanted in zip(products, expected):
        np.testing.assert_array_equal(actual[0], wanted[0])
        assert actual[1:] == wanted[1:]
