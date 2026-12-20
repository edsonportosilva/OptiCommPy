"""Tests of the carrier phase recovery algorithms."""
import numpy as np
import pytest

from optic.comm.modulation import grayMapping
from optic.dsp.carrierRecovery import cpr, rotationalSymmetry
from optic.dsp.core import pnorm
from optic.utils import parameters


@pytest.mark.parametrize(
    "M, constType, symmetry",
    [
        (4, "qam", 4),
        (16, "qam", 4),
        (256, "qam", 4),
        (4, "pam", 2),
        (2, "psk", 2),
        (8, "psk", 8),
        (16, "psk", 16),
        (16, "apsk", 8),
    ],
)
def test_rotational_symmetry(M, constType, symmetry):
    constSymb = grayMapping(M, constType)

    assert rotationalSymmetry(constSymb) == symmetry
    assert rotationalSymmetry(1e-3 * constSymb * np.exp(0.3j)) == symmetry


def test_rotational_symmetry_of_an_asymmetric_constellation():
    assert rotationalSymmetry(np.array([1, 1j, 0.5])) == 1


@pytest.mark.parametrize("alg", ["bps", "bpsGPU"])
@pytest.mark.parametrize("runFOE", [False, True])
@pytest.mark.parametrize(
    "M, constType, SNR",
    [
        (2, "psk", 15),
        (4, "psk", 18),
        (8, "psk", 24),
        (16, "psk", 30),
        (16, "qam", 26),
        (64, "qam", 32),
        (16, "apsk", 28),
    ],
)
def test_bps_has_no_phase_jumps(alg, runFOE, M, constType, SNR):
    # regression test: with PSK and APSK the phase jumped between equivalent angles
    if alg == "bpsGPU":
        pytest.importorskip("cupy", reason="CuPy is not installed")

    rng = np.random.default_rng(0)
    nSymb = 10000
    constSymb = pnorm(grayMapping(M, constType))
    indTx = rng.integers(0, M, nSymb)

    # the phase crosses the whole circle
    k = np.arange(nSymb)
    phase = 4 * np.pi * k / nSymb + np.cumsum(rng.normal(0, 3e-3, nSymb))
    noise = rng.normal(0, 10 ** (-SNR / 20) / np.sqrt(2), (2, nSymb))
    sig = constSymb[indTx] * np.exp(1j * phase) + noise[0] + 1j * noise[1]

    param = parameters()
    param.alg, param.M, param.constType = alg, M, constType
    param.N, param.runFOE = 61, runFOE
    sigOut = pnorm(cpr(sig, param))[100:-100]

    # remove the constant ambiguity left by the symmetry of the constellation
    nSym = rotationalSymmetry(constSymb)
    rotations = np.exp(2j * np.pi * np.arange(nSym) / nSym)
    errors = []
    for rotation in rotations:
        dist = np.abs((sigOut * rotation)[:, None] - constSymb)
        errors.append(np.mean(np.argmin(dist, axis=1) != indTx[100:-100]))

    assert min(errors) < 1e-3


@pytest.mark.parametrize("pilots", [False, True])
@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("runFOE", [False, True])
def test_ddpll_accepts_1D_signals(runFOE, reference, pilots):
    # regression test: the reference symbols were not converted to 2D with the signal
    if pilots and not reference:
        pytest.skip("pilots require the reference symbols")

    rng = np.random.default_rng(1)
    nSymb = 10000
    constSymb = pnorm(grayMapping(16, "qam"))
    indTx = rng.integers(0, 16, nSymb)
    symbTx = constSymb[indTx]

    phase = 0.1 + np.cumsum(rng.normal(0, 3e-3, nSymb))
    noise = rng.normal(0, 10 ** (-26 / 20) / np.sqrt(2), (2, nSymb))
    sig = symbTx * np.exp(1j * phase) + noise[0] + 1j * noise[1]

    param = parameters()
    param.alg, param.M, param.constType = "ddpll", 16, "qam"
    param.runFOE, param.returnPhases = runFOE, True
    if pilots:
        param.pilotInd = np.arange(0, nSymb, 20)

    ref1D, ref2D = (symbTx, symbTx[:, None]) if reference else (None, None)
    sigOut, phaseEst = cpr(sig, param, ref1D)
    sigOut2D, phaseEst2D = cpr(sig[:, None], param, ref2D)

    # same result of the equivalent 2D signal, with the dimensions of the input
    assert sigOut.shape == phaseEst.shape == sig.shape
    np.testing.assert_array_equal(sigOut, sigOut2D[:, 0])
    np.testing.assert_array_equal(phaseEst, phaseEst2D[:, 0])

    dist = np.abs(sigOut[1000:, None] - constSymb)
    assert np.mean(np.argmin(dist, axis=1) != indTx[1000:]) < 1e-3
