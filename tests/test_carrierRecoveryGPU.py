"""Tests of the GPU-based carrier phase recovery."""
import numpy as np
import pytest

pytest.importorskip("cupy", reason="CuPy is not installed")

from optic.comm.modulation import grayMapping, modulateGray
from optic.dsp.carrierRecovery import bps
from optic.dsp.carrierRecoveryGPU import bpsGPU
from optic.dsp.core import pnorm


def test_bps_gpu_matches_the_cpu_version():
    rng = np.random.default_rng(0)
    M, B, Nhalf = 16, 64, 35
    nSymb = 3000

    symb = np.stack(
        [modulateGray(rng.integers(0, 2, 4 * nSymb), M, "qam") for _ in range(2)], axis=1
    )
    phase = np.cumsum(rng.normal(0, 0.01, (nSymb, 2)), axis=0)
    noise = rng.normal(0, 0.03, (nSymb, 2)) + 1j * rng.normal(0, 0.03, (nSymb, 2))
    sig = pnorm(symb) * np.exp(1j * phase) + noise
    constSymb = pnorm(grayMapping(M, "qam"))

    phaseGPU = bpsGPU(sig, Nhalf, constSymb, B)
    phaseCPU = bps(sig, Nhalf, constSymb, B)

    assert phaseGPU.shape == phaseCPU.shape
    # the sums are calculated with different algorithms, so that ties may differ
    assert np.mean(np.isclose(phaseGPU, phaseCPU)) > 0.999
