"""Tests of the GPU-based carrier phase recovery."""
import numpy as np
import pytest

pytest.importorskip("cupy", reason="CuPy is not installed")

import optic.dsp.carrierRecoveryGPU as carrierRecoveryGPU
from optic.comm.modulation import grayMapping
from optic.dsp.carrierRecovery import bps
from optic.dsp.carrierRecoveryGPU import bpsGPU
from optic.dsp.core import pnorm


def noisySignal(nSymbols, nModes, M, constType):
    rng = np.random.default_rng(0)
    constSymb = pnorm(grayMapping(M, constType))

    phase = np.cumsum(rng.normal(0, 0.01, (nSymbols, nModes)), axis=0)
    noise = rng.normal(0, 0.03, (2, nSymbols, nModes))
    symb = constSymb[rng.integers(0, M, (nSymbols, nModes))]

    return symb * np.exp(1j * phase) + noise[0] + 1j * noise[1], constSymb


def assertSamePhases(phaseGPU, phaseCPU):
    assert phaseGPU.shape == phaseCPU.shape
    # the GPU version runs in single precision, so that near ties may differ
    assert np.mean(np.isclose(phaseGPU, phaseCPU)) > 0.999


@pytest.mark.parametrize("M", [4, 16, 64])
def test_bps_gpu_matches_the_cpu_version(M):
    sig, constSymb = noisySignal(3000, 2, M, "qam")

    assertSamePhases(bpsGPU(sig, 35, constSymb, 64), bps(sig, 35, constSymb, 64))


@pytest.mark.parametrize(
    "M, constType", [(16, "qam"), (8, "psk"), (16, "apsk"), (64, "apsk")]
)
def test_bps_gpu_selects_the_smallest_sum_of_distances(M, constType):
    # PSK and APSK constellations have symmetries below pi/2, so that different test
    # phases are equivalent and the selected ones cannot be compared directly
    N, B = 35, 64
    sig, constSymb = noisySignal(1000, 1, M, constType)
    testPhases = np.arange(B) * (np.pi / 2) / B

    padded = np.pad(sig[:, 0], N)
    rotated = padded[:, None] * np.exp(1j * testPhases)
    dmin = np.min(np.abs(rotated[:, :, None] - constSymb) ** 2, axis=2)
    cost = np.array([dmin[k : k + 2 * N + 1].sum(axis=0) for k in range(len(sig))])

    indPhase = np.round(bpsGPU(sig, N, constSymb, B)[:, 0] / testPhases[1]).astype(int)
    selected = cost[np.arange(len(sig)), indPhase]

    assert np.allclose(selected, cost.min(axis=1), rtol=1e-5)


# signals shorter than the window, and not multiple of the sizes of chunks and blocks
@pytest.mark.parametrize("nSymbols", [1, 10, 31, 33, 1000])
@pytest.mark.parametrize("N", [0, 1, 35])
def test_bps_gpu_signal_and_window_lengths(nSymbols, N):
    sig, constSymb = noisySignal(nSymbols, 1, 16, "qam")

    assertSamePhases(bpsGPU(sig, N, constSymb, 32), bps(sig, N, constSymb, 32))


@pytest.mark.parametrize("blockSize", [100, 1000, 2**20])
def test_bps_gpu_does_not_depend_on_the_block_size(monkeypatch, blockSize):
    sig, constSymb = noisySignal(5000, 3, 16, "qam")
    reference = bps(sig, 35, constSymb, 64)
    monkeypatch.setattr(carrierRecoveryGPU, "BLOCK_SIZE", blockSize)

    assertSamePhases(bpsGPU(sig, 35, constSymb, 64), reference)


def test_bps_gpu_memory_does_not_grow_with_the_constellation_distances():
    cp = pytest.importorskip("cupy")
    sig, constSymb = noisySignal(200000, 2, 64, "qam")
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    used = pool.total_bytes()
    bpsGPU(sig, 35, constSymb, 64)

    assert pool.total_bytes() - used < 100e6
