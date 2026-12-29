"""Tests of the carrier recovery with the EKF based on the laser rate equations, of M. Piels
et al., JLT, vol. 33, no. 15, pp. 3271-3279, 2015 (the equations and figures cited are from
it)."""
import logging

import numpy as np
import pytest
from scipy.signal import welch

from optic.comm.modulation import grayMapping, rotationalSymmetry
from optic.dsp.carrierRecovery import cpr, ekf
from optic.dsp.core import pnorm
from optic.dsp.estimation import estimateNoiseVar
from optic.models.devices import basicLaserModel, semiconductorLaser
from optic.models.laserDynamics import kalmanLaserModel, laserNoiseSpectra
from optic.utils import parameters

Rs = 28e9  # symbol rate of the experiment of the article
alphaSCL = 3  # default linewidth enhancement factor of semiconductorLaser


def params(**kwargs):
    param = parameters()
    for name, value in kwargs.items():
        setattr(param, name, value)
    return param


def transmit(laser, SNR, nSymbols=50000, nModes=1, M=16, constType="qam", seed=0, **kwargs):
    """Received symbols, transmitted symbols and phase, given by a model of the laser."""
    rng = np.random.default_rng(seed)
    constSymb = pnorm(grayMapping(M, constType))
    symbTx = constSymb[rng.integers(0, M, (nSymbols, nModes))]

    E = laser(params(Fs=Rs, Ns=nSymbols, P=30, seed=seed + 1, **kwargs))  # 1 W
    noise = rng.normal(size=(nSymbols, nModes)) + 1j * rng.normal(size=(nSymbols, nModes))
    sig = symbTx * E[:, None] + 10 ** (-SNR / 20) / np.sqrt(2) * noise

    return sig, symbTx, np.unwrap(np.angle(E))


def performance(sigOut, symbTx, M=16, constType="qam", discard=2000):
    """Symbol error rate of each mode, without the ambiguity of the constellation."""
    constSymb = pnorm(grayMapping(M, constType))
    nSym = rotationalSymmetry(constSymb)
    sigOut = pnorm(sigOut)[discard:].reshape(-1, symbTx.shape[1])
    ser = np.zeros(symbTx.shape[1])

    for m in range(symbTx.shape[1]):
        ref = symbTx[discard:, m]
        errors = []
        for rotation in np.exp(2j * np.pi * np.arange(nSym) / nSym):
            dist = np.abs((sigOut[:, m] * rotation)[:, None] - constSymb)
            decided = constSymb[np.argmin(dist, axis=1)]
            errors.append(np.mean(np.abs(decided - ref) > 1e-6))
        ser[m] = min(errors)

    return ser


def phaseMSE(phaseEst, phase, discard=2000):
    """Mean squared error of the phase, without the ambiguity of pi/2."""
    error = (phaseEst.reshape(len(phase), -1) + phase[:, None])[discard:]
    ambiguity = np.pi / 2 * np.round(np.median(error, axis=0) / (np.pi / 2))
    return np.mean((error - ambiguity) ** 2)


def ekfParam(**kwargs):
    values = {"alg": "ekf", "M": 16, "Ts": 1 / Rs, "runFOE": False, "returnPhases": True}
    return params(**{**values, **kwargs})


# ---------------------------------------------------------------- equations of the filter


@pytest.mark.parametrize("compAmp", [False, True])
@pytest.mark.parametrize("discretization", ["euler", "exact"])
def test_filter_is_equivalent_to_the_one_of_two_identical_lasers(discretization, compAmp):
    sig, _, _ = transmit(semiconductorLaser, 18, nSymbols=2000)
    constSymb = pnorm(grayMapping(16, "qam"))
    A, Q, P0 = kalmanLaserModel(
        ekfParam(alpha=alphaSCL, discretization=discretization), 1 / Rs, np.pi / 2
    )
    assert A.shape == Q.shape == P0.shape == (4, 4)
    noiseVar = np.array([10**-1.8])

    # Model with the states of the two lasers, [Omega, phi, rhoTx, NTx, rhoLO, NLO]. Each one has
    # half of the noise. The phase of the local oscillator is subtracted, and the amplitudes of
    # both are added.
    A2, Q2, P = np.zeros((6, 6)), np.zeros((6, 6)), np.zeros((6, 6))
    A2[:2, :2], Q2[:2, :2], P[:2, :2] = A[:2, :2], Q[:2, :2], P0[:2, :2]
    for sign, ind in ((1, slice(2, 4)), (-1, slice(4, 6))):
        A2[:2, ind], A2[ind, ind] = sign * A[:2, 2:], A[2:, 2:]
        Q2[:2, ind], Q2[ind, :2] = sign * Q[:2, 2:] / 2, sign * Q[2:, :2] / 2
        Q2[ind, ind], P[ind, ind] = Q[2:, 2:] / 2, P0[2:, 2:] / 2

    # Eqs. (14) to (18), with the inverse of the 2x2 matrix
    x, R = np.zeros(6), noiseVar[0] / 2 * np.eye(2)
    expected = np.zeros((len(sig), 2))
    for n, y in enumerate(sig[:, 0]):
        if n > 0:
            x, P = A2 @ x, A2 @ P @ A2.T + Q2
        rotation = np.exp(1j * x[1])
        amp = 1 + x[2] + x[4] if compAmp else 1
        r = constSymb[np.argmin(np.abs(y / rotation - amp * constSymb))]
        H = np.zeros((2, 6))
        H[:, 1] = (1j * amp * r * rotation).real, (1j * amp * r * rotation).imag
        if compAmp:
            H[:, [2, 4]] = np.array([[(r * rotation).real], [(r * rotation).imag]])
        Kn = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
        innovation = y - amp * r * rotation
        x = x + Kn @ np.array([innovation.real, innovation.imag])
        P = (np.eye(6) - Kn @ H) @ P
        expected[n] = -x[1], 1 + x[2] + x[4]

    noPilots = np.array([len(sig)])
    estimates = ekf(sig, A, Q, P0, noiseVar, constSymb, sig, noPilots, compAmp)
    np.testing.assert_allclose(np.hstack(estimates), expected, atol=1e-8)


def test_damping_is_increased_to_have_a_stable_filter(caplog):
    # "A stable SCL Kalman filter cannot be formulated for a laser with these parameters, so
    # K was set to 1.4 ns" (1.41 ns plus the margin given by the eigenvalue of 0.999)
    with caplog.at_level(logging.INFO):
        A, _, _ = kalmanLaserModel(ekfParam(alpha=alphaSCL, K=0.1e-9), 1 / Rs, np.pi / 2)
    assert "1.47 ns" in caplog.text
    np.testing.assert_allclose(np.abs(np.linalg.eigvals(A[2:, 2:])), 0.999)

    # nothing is changed if the filter is already stable
    caplog.clear()
    with caplog.at_level(logging.INFO):
        for values in ({"K": 2e-9}, {"K": 0.1e-9, "discretization": "exact"}):
            kalmanLaserModel(ekfParam(alpha=alphaSCL, **values), 1 / Rs, np.pi / 2)
    assert caplog.text == ""


@pytest.mark.parametrize("M, constType", [(4, "qam"), (16, "qam"), (64, "qam"), (8, "psk")])
@pytest.mark.parametrize("SNR", [10, 20])
def test_snr_estimate(M, constType, SNR):
    sig, _, _ = transmit(basicLaserModel, SNR, nModes=2, M=M, constType=constType, lw=1e6)
    sig = sig * np.array([0.1, 30])  # the modes can have different powers
    constSymb = pnorm(grayMapping(M, constType))

    sigOut, noiseVar = estimateNoiseVar(sig, constSymb, np.full(M, 1 / M))

    np.testing.assert_allclose(-10 * np.log10(noiseVar), SNR, atol=1.5)
    np.testing.assert_allclose(np.mean(np.abs(sigOut) ** 2, axis=0), 1 + noiseVar)


# ---------------------------------------------------------------- lasers with SCL noise


@pytest.mark.parametrize("discretization", ["euler", "exact"])
def test_ekf_outperforms_the_algorithms_for_lorentzian_lasers(discretization):
    # laser of Fig. 8: 500 kHz, 1 GHz, 0.1 ns, with 16-QAM at 28 GBd
    laser = {"lw": 500e3, "alpha": 3, "fR": 1e9, "K": 0.1e-9}
    sig, symbTx, phase = transmit(semiconductorLaser, 20, nSymbols=100000, **laser)

    def run(**kwargs):
        sigOut, phaseEst = cpr(sig, ekfParam(**kwargs))
        return performance(sigOut, symbTx)[0], phaseMSE(phaseEst, phase)

    serEKF, mseEKF = run(discretization=discretization, **laser)
    serLorentzian, mseLorentzian = run(**{**laser, "alpha": 0})
    serPLL, msePLL = run(alg="ddpll")
    serBPS, _ = run(alg="bps", N=35)

    assert mseEKF < 1.5e-3
    assert mseLorentzian > 5 * mseEKF and msePLL > 5 * mseEKF
    assert serEKF < 1e-3
    assert min(serLorentzian, serPLL, serBPS) > 5e-3


def test_ekf_recovers_the_resonance_peak_of_the_frequency_noise():
    # Fig. 9(a): the DDPLL underestimates the peak by about one order of magnitude
    laser = {"lw": 500e3, "alpha": 3, "fR": 1e9, "K": 0.1e-9}
    sig, _, _ = transmit(semiconductorLaser, 20, nSymbols=2**17, **laser)

    peak = {}
    for alg in ("ekf", "ddpll"):
        _, phaseEst = cpr(sig, ekfParam(alg=alg, **laser))
        f, psd = welch(np.diff(phaseEst, axis=0) * Rs / (2 * np.pi), Rs, nperseg=2**12, axis=0)
        band = (f > 0.95e9) & (f < 1.05e9)
        theory = np.mean(laserNoiseSpectra(f[band], params(**laser))[0])
        peak[alg] = np.mean(psd[band]) / theory

    assert peak["ekf"] == pytest.approx(1, abs=0.25)
    assert peak["ddpll"] < 0.4


# ---------------------------------------------------------------- amplitude noise


@pytest.mark.parametrize("discretization", ["euler", "exact"])
@pytest.mark.parametrize("tx, lo", [(250e3, 250e3), (500e3, 0), (0, 500e3)])
def test_compensation_of_the_amplitude_noise(discretization, tx, lo):
    # linewidth of each laser. The equivalent laser is always the same.
    laser = {"alpha": 3, "fR": 1e9, "K": 0.1e-9}
    sig, symbTx, _ = transmit(semiconductorLaser, 24, nModes=2, M=64, lw=0)
    ETx, ELO = [
        semiconductorLaser(params(Fs=Rs, Ns=len(sig), P=30, seed=seed, lw=lw, **laser))
        for seed, lw in ((1, tx), (2, lo))
    ]
    carrier = ETx * np.conj(ELO)
    sig = sig + symbTx * (carrier - 1)[:, None]
    ampNoise = (np.abs(carrier) - np.mean(np.abs(carrier)))[2000:, None]

    ser = {}
    for compAmp in (False, True):
        param = ekfParam(M=64, compAmp=compAmp, returnAmp=True,
                         discretization=discretization, lw=500e3, **laser)
        sigOut, _, ampEst = cpr(sig, param)
        ser[compAmp] = performance(sigOut, symbTx, M=64)
        assert ampEst.shape == sig.shape
        assert compAmp or np.all(ampEst == 1)

    # with a single noisy laser, the correlation between the phase and the amplitude is not used
    limit = 0.5 if tx == lo else 0.75
    assert np.all(ser[True] < limit * ser[False])
    # the error of the estimate is smaller than the amplitude noise
    assert np.all(np.std(ampEst[2000:] - ampNoise, axis=0) < 0.6 * np.std(ampNoise))


def test_compensation_of_the_amplitude_is_harmless_without_amplitude_noise():
    sig, symbTx, _ = transmit(basicLaserModel, 22, M=64, lw=100e3)
    ser = [performance(cpr(sig, ekfParam(M=64, lw=100e3, compAmp=compAmp))[0], symbTx, M=64)
           for compAmp in (False, True)]
    assert ser[1] < 1.1 * ser[0]


def test_outputs_with_the_estimated_amplitude():
    sig, _, _ = transmit(semiconductorLaser, 22, nSymbols=5000)
    param = ekfParam(alpha=alphaSCL, compAmp=True, returnAmp=True)
    sigOut, phaseEst, ampEst = cpr(sig[:, 0], param)

    assert sigOut.shape == phaseEst.shape == ampEst.shape == (5000,)
    np.testing.assert_allclose(sigOut, pnorm(sig[:, 0] * np.exp(1j * phaseEst) / ampEst))

    param.returnPhases = False
    assert len(cpr(sig, param)) == 2
    param.returnAmp = False
    np.testing.assert_allclose(cpr(sig, param)[:, 0], sigOut)
    # the other algorithms do not estimate the amplitude
    assert cpr(sig, ekfParam(alg="bps", returnPhases=False, returnAmp=True)).shape == sig.shape


# ---------------------------------------------------------------- general operation


@pytest.mark.parametrize("model", [basicLaserModel, semiconductorLaser])
@pytest.mark.parametrize("nModes", [1, 2])
@pytest.mark.parametrize(
    "M, constType, SNR",
    [(4, "qam", 14), (16, "qam", 22), (64, "qam", 28), (8, "psk", 22), (16, "apsk", 24)],
)
def test_ekf_tracks_both_laser_models(model, nModes, M, constType, SNR):
    # damping of a typical laser
    laser = {"lw": 100e3, "alpha": 3, "fR": 3e9, "K": 0.3e-9}
    sig, symbTx, _ = transmit(model, SNR, nModes=nModes, M=M, constType=constType, **laser)
    if model is basicLaserModel:
        laser["alpha"] = 0

    param = ekfParam(M=M, constType=constType, **laser)
    sigOut, phaseEst = cpr(sig, param)
    serBPS = performance(cpr(sig, ekfParam(alg="bps", N=35, M=M, constType=constType))[0],
                         symbTx, M, constType)
    ser = performance(sigOut, symbTx, M, constType)

    assert sigOut.shape == phaseEst.shape == sig.shape
    assert np.all(ser < 2e-3)
    assert np.all(ser < 1.5 * serBPS + 5e-4)


def test_lorentzian_laser_is_the_default():
    sig, _, _ = transmit(basicLaserModel, 18, nSymbols=5000)
    expected = cpr(sig, ekfParam(alpha=0))[1]

    np.testing.assert_array_equal(cpr(sig, ekfParam())[1], expected)
    # the parameters of the relaxation oscillations are not relevant
    for values in ({"fR": 5e9, "K": 1e-9}, {"discretization": "exact"}):
        np.testing.assert_allclose(cpr(sig, ekfParam(**values))[1], expected, atol=1e-9)


@pytest.mark.parametrize("Rs", [1e9, 32e9])
def test_lorentzian_model_is_a_random_walk_for_any_symbol_rate(Rs, caplog):
    with caplog.at_level(logging.INFO):
        A, Q, _ = kalmanLaserModel(ekfParam(lw=500e3, fCross=0), 1 / Rs, np.pi / 2)

    assert caplog.text == ""  # the K factor is not changed
    np.testing.assert_allclose(A[1], [1 / Rs, 1, 0, 0], atol=1e-15)
    np.testing.assert_allclose(Q[1], [0, 2 * np.pi * 500e3 / Rs, 0, 0], atol=1e-15)


def test_ekf_with_lorentzian_laser_is_not_worse_than_the_ddpll():
    sig, _, phase = transmit(basicLaserModel, 18, nSymbols=200000, lw=500e3)
    mse = {}
    for alg in ("ekf", "ddpll"):
        mse[alg] = phaseMSE(cpr(sig, ekfParam(alg=alg, lw=500e3, alpha=0))[1], phase)

    # error of the steady-state solution of the Riccati equation of a random walk
    q, R = 2 * np.pi * 500e3 / Rs, 10**-1.8 / 2
    optimal = (-q + np.sqrt(q**2 + 4 * q * R)) / 2
    assert mse["ekf"] < mse["ddpll"]
    assert mse["ekf"] == pytest.approx(optimal, rel=0.35)


@pytest.mark.parametrize("discretization", ["euler", "exact"])
def test_ekf_is_stable_for_long_signals(discretization):
    # rounding errors of recursive filters can cause a divergence after many symbols
    sig, symbTx, _ = transmit(semiconductorLaser, 22, nSymbols=600000, nModes=1)
    sigOut, phaseEst = cpr(sig, ekfParam(alpha=alphaSCL, discretization=discretization))

    assert np.all(np.isfinite(phaseEst))
    for block in np.split(np.arange(len(sig)), 6):
        assert performance(sigOut[block], symbTx[block]) < 1e-3


@pytest.mark.parametrize("offset", [-50e6, 20e6, 100e6])
def test_ekf_tracks_the_frequency_offset(offset):
    # frequency and phase are recovered in a single stage, without previous FOE
    sig, symbTx, _ = transmit(semiconductorLaser, 22, freqShift=offset)
    sigOut, phaseEst = cpr(sig, ekfParam(alpha=alphaSCL, foStd=50e6))

    slope = np.polyfit(np.arange(len(sig)) / Rs, phaseEst[:, 0], 1)[0]
    assert -slope / (2 * np.pi) == pytest.approx(offset, abs=1e6)
    assert performance(sigOut, symbTx) < 1e-3


def test_ekf_after_the_frequency_offset_estimation():
    sig, symbTx, _ = transmit(semiconductorLaser, 22, nModes=2, freqShift=1.5e9)
    sigOut, _ = cpr(sig, ekfParam(alpha=alphaSCL, runFOE=True))
    assert np.all(performance(sigOut, symbTx) < 1e-3)


def test_pilots_remove_the_phase_ambiguity():
    sig, symbTx, _ = transmit(semiconductorLaser, 22, nModes=2)
    sig = 1j * sig
    pilotInd = np.arange(0, len(sig), 32)
    sigOut, _ = cpr(sig, ekfParam(alpha=alphaSCL, pilotInd=pilotInd), symbTx)

    # small errors without any correction of the phase of the output
    assert np.mean(np.abs(sigOut - symbTx)[2000:] ** 2) < 0.02
    assert np.mean(np.abs(cpr(sig, ekfParam(alpha=alphaSCL))[0] - symbTx)[2000:] ** 2) > 0.5


def test_ekf_accepts_1D_signals_scaling_and_single_precision():
    sig, _, _ = transmit(semiconductorLaser, 22, nSymbols=5000)
    sigOut, phaseEst = cpr(sig, ekfParam())
    sigOut1D, phaseEst1D = cpr(sig[:, 0], ekfParam())
    np.testing.assert_array_equal(sigOut1D, sigOut[:, 0])
    np.testing.assert_array_equal(phaseEst1D, phaseEst[:, 0])

    for other in (1e-3 * sig, sig.astype(np.complex64)):
        np.testing.assert_allclose(cpr(other, ekfParam())[1], phaseEst, atol=1e-4)

    assert cpr(sig, ekfParam(returnPhases=False, SNR=22)).shape == sig.shape


@pytest.mark.parametrize(
    "values, message",
    [
        ({"fR": -1}, "fR"),
        ({"K": 0}, "K factor"),
        ({"lw": -1}, "linewidth"),
        ({"discretization": "rk4"}, "discretization"),
        ({"alpha": alphaSCL, "fR": 12e9}, "unstable"),  # above Rs/pi
    ],
)
def test_invalid_parameters(values, message, caplog):
    sig = np.ones(100, dtype=complex)
    assert cpr(sig, ekfParam(**values)) is None
    assert message in caplog.text
