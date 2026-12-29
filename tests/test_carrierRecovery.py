"""Tests of the carrier phase recovery algorithms."""
import numpy as np
import pytest

from optic.comm.modulation import grayMapping, rotationalSymmetry
from optic.dsp.carrierRecovery import bps, cpr, ddpll, ekf, fourthPowerFOE, viterbi
from optic.dsp.core import movingAverage, pnorm
from optic.models.laserDynamics import kalmanLaserModel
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
    nSymbols = 10000
    constSymb = pnorm(grayMapping(M, constType))
    indTx = rng.integers(0, M, nSymbols)

    # the phase crosses the whole circle
    k = np.arange(nSymbols)
    phase = 4 * np.pi * k / nSymbols + np.cumsum(rng.normal(0, 3e-3, nSymbols))
    noise = rng.normal(0, 10 ** (-SNR / 20) / np.sqrt(2), (2, nSymbols))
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
    nSymbols = 10000
    constSymb = pnorm(grayMapping(16, "qam"))
    indTx = rng.integers(0, 16, nSymbols)
    symbTx = constSymb[indTx]

    phase = 0.1 + np.cumsum(rng.normal(0, 3e-3, nSymbols))
    noise = rng.normal(0, 10 ** (-26 / 20) / np.sqrt(2), (2, nSymbols))
    sig = symbTx * np.exp(1j * phase) + noise[0] + 1j * noise[1]

    param = parameters()
    param.alg, param.M, param.constType = "ddpll", 16, "qam"
    param.runFOE, param.returnPhases = runFOE, True
    if pilots:
        param.pilotInd = np.arange(0, nSymbols, 20)

    ref1D, ref2D = (symbTx, symbTx[:, None]) if reference else (None, None)
    sigOut, phaseEst = cpr(sig, param, ref1D)
    sigOut2D, phaseEst2D = cpr(sig[:, None], param, ref2D)

    # same result of the equivalent 2D signal, with the dimensions of the input
    assert sigOut.shape == phaseEst.shape == sig.shape
    np.testing.assert_array_equal(sigOut, sigOut2D[:, 0])
    np.testing.assert_array_equal(phaseEst, phaseEst2D[:, 0])

    dist = np.abs(sigOut[1000:, None] - constSymb)
    assert np.mean(np.argmin(dist, axis=1) != indTx[1000:]) < 1e-3


def _signalWithOffset(nSymbols, foNorm, M=4, constType="qam", dtype=np.complex128):
    """Noisy symbols with the frequency offsets foNorm (relative to the symbol rate)."""
    rng = np.random.default_rng(2)
    shape = (nSymbols, len(foNorm))
    symb = pnorm(grayMapping(M, constType))[rng.integers(0, M, shape)]
    noise = 0.03 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    rotation = np.exp(2j * np.pi * np.outer(np.arange(nSymbols), foNorm))
    return (symb * rotation + noise).astype(dtype)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("nSymbols", [1, 1000, 4096, 5003])  # 5003 is prime
@pytest.mark.parametrize(
    "M, constType, order", [(4, "qam", 4), (2, "psk", 2), (8, "psk", 8)]
)
def test_foe_estimates_and_removes_the_offset(M, constType, order, nSymbols, dtype):
    Fs = 32e9
    foNorm = np.array([0.4, -0.3, 0.0]) / order if nSymbols > 1 else np.zeros(3)
    sig = _signalWithOffset(nSymbols, foNorm, M, constType, dtype)
    sigRef = sig.copy()

    sigOut, fo = fourthPowerFOE(sig, Fs, order)

    assert np.max(np.abs(fo / Fs - foNorm)) <= 0.51 / (order * nSymbols)
    assert sigOut.dtype == dtype
    np.testing.assert_array_equal(sig, sigRef)  # the input is not modified

    t = np.arange(nSymbols) / Fs
    expected = sig * np.exp(-2j * np.pi * np.outer(t, fo))
    atol = 1e-6 if dtype == np.complex64 else 1e-10
    np.testing.assert_allclose(sigOut, expected, atol=atol)


@pytest.mark.parametrize("scale", [1e-6, 1, 1e4])
def test_foe_does_not_depend_on_the_signal_power(scale):
    # high orders would overflow the single precision without normalization
    sig = _signalWithOffset(4096, [0.2 / 16], 16, "psk")

    np.testing.assert_array_equal(
        fourthPowerFOE(scale * sig, 1.0, 16)[1], fourthPowerFOE(sig, 1.0, 16)[1]
    )


def test_foe_accepts_1D_and_null_signals():
    sig = _signalWithOffset(1000, [0.05])
    sigOut, fo = fourthPowerFOE(sig[:, 0], 1.0)
    sigOut2D, fo2D = fourthPowerFOE(sig, 1.0)

    assert fo == fo2D[0]
    np.testing.assert_array_equal(sigOut, sigOut2D[:, 0])

    sigOut, fo = fourthPowerFOE(np.zeros((100, 2), dtype=complex), 1.0)
    assert np.all(sigOut == 0) and np.all(fo == 0)


@pytest.mark.parametrize(
    "M, SNR, foNorm", [(32, 28, 0.04), (64, 32, 0.003), (64, 32, 0.02), (128, 36, 0.02)]
)
def test_cpr_compensates_the_frequency_offset_of_apsk(M, SNR, foNorm):
    # regression test: the offset was estimated with the power M, instead of the order of
    # the symmetry, which failed with noise and with offsets above Fs/(2*M)
    rng = np.random.default_rng(3)
    nSymbols = 8192
    constSymb = pnorm(grayMapping(M, "apsk"))
    indTx = rng.integers(0, M, nSymbols)
    phase = 2 * np.pi * foNorm * np.arange(nSymbols)
    phase += np.cumsum(rng.normal(0, 4e-3, nSymbols))
    noise = rng.normal(0, 10 ** (-SNR / 20) / np.sqrt(2), (2, nSymbols))
    sig = constSymb[indTx] * np.exp(1j * phase) + noise[0] + 1j * noise[1]

    param = parameters()
    param.alg, param.M, param.constType = "bps", M, "apsk"
    param.N, param.runFOE = 61, True
    sigOut = cpr(sig, param)[200:-200]

    # remove the constant ambiguity left by the symmetry of the constellation
    nSym = rotationalSymmetry(constSymb)
    errors = []
    for rotation in np.exp(2j * np.pi * np.arange(nSym) / nSym):
        dist = np.abs((sigOut * rotation)[:, None] - constSymb)
        errors.append(np.mean(np.argmin(dist, axis=1) != indTx[200:-200]))

    assert min(errors) < 5e-3


def test_unknown_algorithm(caplog):
    param = parameters()
    param.alg = "unknown"
    param.runFOE = False

    assert cpr(np.ones((100, 1), dtype=complex), param) is None
    assert "Unknown CPR algorithm: unknown" in caplog.text


@pytest.mark.parametrize("alg", ["bps", "ddpll", "ekf", "viterbi"])
def test_modes_are_processed_independently(alg):
    # the modes are processed in parallel, and should give the same result as one at a time
    rng = np.random.default_rng(7)
    constSymb = pnorm(grayMapping(16, "qam"))
    shape = (2000, 3)
    phase = np.cumsum(0.01 * rng.normal(size=shape), axis=0)
    sig = constSymb[rng.integers(0, 16, shape)] * np.exp(1j * phase)

    def run(x):
        if alg == "bps":
            return bps(x, 10, constSymb, 32)
        if alg == "viterbi":
            return viterbi(x, 11)
        if alg == "ekf":
            model = kalmanLaserModel(parameters(), 1 / 32e9, np.pi / 2)
            noiseVar = np.full(x.shape[1], 0.01)
            return ekf(x, *model, noiseVar, constSymb, x, np.array([0]))[0]
        tau = 1 / (2 * np.pi * 10e6)
        return ddpll(x, 1 / 32e9, 0.1, tau, tau, constSymb, x, np.array([0]))

    separate = np.hstack([run(sig[:, [k]]) for k in range(3)])
    np.testing.assert_allclose(run(sig), separate, atol=1e-10)


@pytest.mark.parametrize("N, M", [(35, 4), (36, 4), (2, 4), (35, 8)])
def test_viterbi_is_the_unwrapped_phase_of_the_moving_average(N, M):
    rng = np.random.default_rng(5)
    shape = (3000, 2)
    phase = np.cumsum(0.03 * rng.normal(size=shape), axis=0)
    noise = 0.05 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    sig = np.exp(2j * np.pi * rng.integers(0, M, shape) / M + 1j * phase) + noise

    average = np.angle(movingAverage(sig**M, N)) / M
    expected = -np.unwrap(average, period=2 * np.pi / M, axis=0) - np.pi / 4

    np.testing.assert_allclose(viterbi(sig, N, M), expected, atol=1e-6)
    np.testing.assert_allclose(viterbi(sig[:, 0], N, M), expected[:, 0], atol=1e-6)


def test_bps_estimates_do_not_depend_on_the_blocks():
    # sequence longer than the blocks processed in parallel
    rng = np.random.default_rng(3)
    constSymb = grayMapping(16, "qam") / np.sqrt(10)
    N = 20
    sig = constSymb[rng.integers(0, 16, (5000, 2))] * np.exp(
        1j * np.cumsum(rng.normal(size=(5000, 2)) * 0.02, axis=0)
    )
    sig += 0.05 * (rng.normal(size=sig.shape) + 1j * rng.normal(size=sig.shape))

    phaseEst = bps(sig, N, constSymb, 32)

    # this segment crosses the boundary between two blocks, but fits in a single one
    segment = bps(sig[1500:3500], N, constSymb, 32)
    np.testing.assert_allclose(segment[N:-N], phaseEst[1500 + N : 3500 - N])
