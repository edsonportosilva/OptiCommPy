"""Tests of the clock recovery algorithms."""

import numpy as np
import pytest

from optic.comm.metrics import fastBERcalc
from optic.comm.modulation import modulateGray
from optic.dsp.clockRecovery import (
    calcClockDrift,
    farrowCubicInterpolator,
    gardnerClockRecovery,
    interpSignal,
    lagrangeInterpolator,
)
from optic.dsp.core import (
    clockSamplingInterp,
    firFilter,
    pnorm,
    pulseShape,
    upsample,
)
from optic.utils import parameters


def signalWithDrift(ppm, nSymbols=60000, nModes=2, SpSout=2):
    """Generate a 16-QAM signal with SpSout samples/symbol and a clock deviation in ppm."""
    rng = np.random.default_rng(0)
    SpS = 16

    bits = rng.integers(0, 2, 4 * nSymbols * nModes)
    symbTx = pnorm(modulateGray(bits, 16, "qam")).reshape(-1, nModes)

    param = parameters()
    param.SpS = SpS
    param.nFilterTaps = 1024
    param.rollOff = 0.05
    param.pulseType = "rc"
    sigTx = firFilter(pulseShape(param), upsample(symbTx, SpS))

    return pnorm(clockSamplingInterp(sigTx, SpS, SpSout * (1 + ppm / 1e6))), symbTx


def test_farrowCubicInterpolator_is_exact_for_cubic_polynomials():
    coeffs = [0.3, -1.2, 0.7, 2.0]
    x = np.polyval(coeffs, np.array([-1.0, 0.0, 1.0, 2.0]))

    for mu in (0.0, 0.25, 0.5, 0.9):
        assert farrowCubicInterpolator(mu, x) == pytest.approx(np.polyval(coeffs, mu))


@pytest.mark.parametrize("N", [2, 4, 6, 8])
def test_lagrangeInterpolator_is_exact_for_polynomials_of_order_N_minus_1(N):
    coeffs = np.random.default_rng(0).normal(size=N) * (1 + 0.5j)
    x = np.polyval(coeffs, np.arange(N) - N // 2 + 1.0)

    for mu in (0.0, 0.25, 0.5, 0.9):
        assert lagrangeInterpolator(mu, x) == pytest.approx(np.polyval(coeffs, mu))
        if N == 4:
            assert lagrangeInterpolator(mu, x) == pytest.approx(farrowCubicInterpolator(mu, x))


@pytest.mark.parametrize("N, gain", [(4, 0.88), (8, 0.98)])
def test_gain_of_the_interpolation_at_the_edge_of_the_spectrum(N, gain):
    # frequency of 0.25 of the sampling rate, halfway between two samples
    x = np.exp(1j * 2 * np.pi * 0.25 * (np.arange(N) - N // 2 + 1))

    assert abs(lagrangeInterpolator(0.5, x)) == pytest.approx(gain, abs=0.006)


def outputSNR(sigRx, symbTx, nTapsInterp=None):
    """SNR of the first mode after the clock recovery [dB]."""
    param = parameters()
    if nTapsInterp is not None:
        param.nTapsInterp = nTapsInterp
    ind = slice(5000, 55000)
    symbRx = gardnerClockRecovery(sigRx, param)[0::2, :1][ind]

    return fastBERcalc(symbRx, symbTx[ind, :1], 16, "qam")[2][0]


@pytest.mark.parametrize("ppm", [-100, 100])
def test_longer_interpolators_improve_the_snr(ppm):
    sigRx, symbTx = signalWithDrift(ppm)

    SNR = {N: outputSNR(sigRx, symbTx, N) for N in (4, 8)}
    assert SNR[8] > SNR[4] + 3
    assert SNR[8] > 33
    assert outputSNR(sigRx, symbTx) == SNR[8]  # default


@pytest.mark.parametrize("nTapsInterp", [0, 5])
def test_invalid_length_of_the_interpolator_is_rejected(nTapsInterp, caplog):
    param = parameters()
    param.nTapsInterp = nTapsInterp

    assert gardnerClockRecovery(np.ones((100, 1), dtype=complex), param) is None
    assert "nTapsInterp" in caplog.text


def test_interpSignal_delays_the_signal():
    n = np.arange(200)
    x = np.exp(1j * 0.1 * n)

    # one delay for all the samples, and one delay per sample
    for mu in (0.3, np.linspace(0, 0.99, len(n))):
        y = interpSignal(x, mu)
        np.testing.assert_allclose(y[1:-2], np.exp(1j * 0.1 * (n + mu))[1:-2], atol=1e-3)

    # integer signals are not truncated
    np.testing.assert_allclose(interpSignal(np.arange(10), 0.5)[1:-2], n[1:8] + 0.5)


@pytest.mark.parametrize("ppm", [-200, 200])
@pytest.mark.parametrize("isNyquist, kp, ki", [(True, 1e-3, 1e-6), (False, 5e-3, 1e-5)])
def test_clock_drift_is_estimated_and_compensated(ppm, isNyquist, kp, ki):
    sigRx, symbTx = signalWithDrift(ppm)

    param = parameters()
    param.isNyquist = isNyquist
    param.kp = kp
    param.ki = ki
    param.returnTiming = True
    sigOut, tNcoValues = gardnerClockRecovery(sigRx, param)

    np.testing.assert_allclose(calcClockDrift(tNcoValues), ppm, rtol=0.01)

    # no output sample is skipped
    assert np.all(sigOut[2:] != 0)
    assert tNcoValues.shape == sigOut.shape

    # the symbols are aligned with the transmitted ones along the whole signal
    ind = slice(5000, 55000)
    symbRx = pnorm(sigOut[0::2, :][ind])
    errorPower = np.mean(np.abs(symbRx - symbTx[ind]) ** 2)
    assert errorPower < 0.02


@pytest.mark.parametrize("SpS", [3, 4])
def test_input_with_more_than_two_samples_per_symbol(SpS):
    sigRx, symbTx = signalWithDrift(100, SpSout=SpS)

    param = parameters()
    param.SpS = SpS
    param.returnTiming = True
    sigOut, tNcoValues = gardnerClockRecovery(sigRx, param)

    np.testing.assert_allclose(calcClockDrift(tNcoValues, SpS), 100, rtol=0.01)

    ind = slice(5000, 55000)
    symbRx = pnorm(sigOut[0::2, :][ind])
    assert np.mean(np.abs(symbRx - symbTx[ind]) ** 2) < 0.02


def test_divergence_of_the_loop_is_reported(caplog):
    sigRx, _ = signalWithDrift(0, nSymbols=5000)

    # the power of the signal is too large for the gains of the loop
    gardnerClockRecovery(100 * sigRx)

    assert "stopped before the end of the signal" in caplog.text


def test_dimensions_of_the_output_follow_the_input():
    sigRx, _ = signalWithDrift(100, nSymbols=20000)

    out2D = gardnerClockRecovery(sigRx[:, :1])
    out1D = gardnerClockRecovery(sigRx[:, 0])

    assert out2D.shape == (len(out1D), 1)
    np.testing.assert_array_equal(out1D, out2D[:, 0])


def test_calcClockDrift_of_a_sawtooth():
    # the delay is wrapped every 5000 samples, i.e. 200 ppm
    tNcoValues = (np.arange(50000) % 5000) / 5000

    assert calcClockDrift(tNcoValues) == pytest.approx([200])
    assert calcClockDrift(-tNcoValues) == pytest.approx([-200])
