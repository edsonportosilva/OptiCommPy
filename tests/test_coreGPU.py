# -*- coding: utf-8 -*-
"""
Tests of the functions shared by the GPU kernels, in optic.dsp.coreGPU.

"""

import numpy as np
import pytest

cp = pytest.importorskip("cupy", reason="CuPy is not installed")

from optic.dsp.coreGPU import (
    THREADS,
    ceilDiv,
    checkGPU,
    halfPrecisionCode,
    launchKernel,
)

if not checkGPU():
    pytest.skip("no GPU available", allow_module_level=True)

INDEX_KERNEL = r"""
extern "C" __global__ void writeIndex(int* out, const int size)
{
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread < size) out[thread] = thread;
}
"""

HALF_KERNEL = r"""
extern "C" __global__ void roundTrip(const float* x, half_t* h, float* y, const int size)
{
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= size) return;
    h[thread] = (half_t)x[thread];
    y[thread] = (float)h[thread];
}
"""


@pytest.mark.parametrize("a, b, expected", [(0, 4, 0), (1, 4, 1), (4, 4, 1), (5, 4, 2)])
def test_ceilDiv(a, b, expected):
    assert ceilDiv(a, b) == expected


@pytest.mark.parametrize("size", [1, THREADS, THREADS + 1, 1000, np.int64(1000)])
def test_launchKernel_runs_all_threads(size):
    out = cp.full(size + 10, -1, dtype=cp.int32)
    kernel = cp.RawModule(code=INDEX_KERNEL).get_function("writeIndex")
    launchKernel(kernel, size, out, size)

    assert np.array_equal(cp.asnumpy(out[:size]), np.arange(size))
    assert np.all(cp.asnumpy(out[size:]) == -1)


def test_half_precision_type_matches_numpy():
    x = np.random.default_rng(0).normal(scale=100, size=5000).astype(np.float32)
    x[:4] = [0, 65504, -65504, 1e-7]
    h = cp.empty(len(x), dtype=cp.float16)
    y = cp.empty(len(x), dtype=cp.float32)
    kernel = cp.RawModule(code=halfPrecisionCode + HALF_KERNEL).get_function("roundTrip")
    launchKernel(kernel, len(x), cp.asarray(x), h, y, len(x))

    assert np.array_equal(cp.asnumpy(h), x.astype(np.float16))
    assert np.array_equal(cp.asnumpy(y), x.astype(np.float16).astype(np.float32))
