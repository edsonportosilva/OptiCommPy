"""Tests of the estimation of the laser equivalent to the beating of the transmitter laser and
of the local oscillator, and of the carrier recovery with the estimated model."""
import numpy as np
import pytest
from scipy.signal import csd, welch

from optic.comm.modulation import grayMapping
from optic.dsp.carrierRecovery import cpr
from optic.dsp.core import movingAverage, pnorm
from optic.dsp.estimation import estimateLaserModel
from optic.models.devices import basicLaserModel, semiconductorLaser
from optic.models.laserDynamics import (
    carrierNoiseSpectra,
    kalmanLaserModel,
)
from optic.utils import parameters

Rs = 28e9
laserA = {"lw": 500e3, "alpha": 3, "fR": 1e9, "K": 0.1e-9}
laserB = {"lw": 300e3, "alpha": 4, "fR": 2.2e9, "K": 0.3e-9}


def params(**kwargs):
    param = parameters()
    for name, value in kwargs.items():
        setattr(param, name, value)
    return param


def field(laser, nSymbols, seed):
    """Normalized field of a laser, which is ideal if laser is None."""
    if laser is None:
        return np.ones(nSymbols)
    model = semiconductorLaser if "fR" in laser else basicLaserModel
    return model(params(Fs=Rs, Ns=nSymbols, P=30, seed=seed, **laser))


def transmit(tx, lo, SNR=24, nSymbols=60000, M=64):
    """Received and transmitted symbols of two polarizations, for given lasers."""
    rng = np.random.default_rng(3)
    symbTx = pnorm(grayMapping(M, "qam"))[rng.integers(0, M, (nSymbols, 2))]
    noise = rng.normal(size=(nSymbols, 2)) + 1j * rng.normal(size=(nSymbols, 2))
    carrier = field(tx, nSymbols, 1) * np.conj(field(lo, nSymbols, 2))
    return symbTx * carrier[:, None] + 10 ** (-SNR / 20) / np.sqrt(2) * noise, symbTx


def errorRate(sigOut, symbTx, M=64, discard=8192):
    """Symbol error rate, without the cycle slips."""
    sigOut, symbTx = sigOut[discard:], symbTx[discard:]
    slips = np.round(np.angle(movingAverage(sigOut * np.conj(symbTx), 51)) / (np.pi / 2))
    sigOut = (sigOut * np.exp(-0.5j * np.pi * slips)).ravel()
    constSymb = pnorm(grayMapping(M, "qam"))
    decided = constSymb[np.argmin(np.abs(sigOut[:, None] - constSymb), axis=1)]
    return np.mean(np.abs(decided - symbTx.ravel()) > 1e-6)


def ekfParam(**kwargs):
    return params(**{"alg": "ekf", "M": 64, "Ts": 1 / Rs, "runFOE": False, **kwargs})


def laserModel(laser, **kwargs):
    """Model of an equivalent laser."""
    return params(**{**laser, **kwargs})


def carrierSpectra(f, model):
    """Spectra of the phase and amplitude noise given by an equivalent laser."""
    return carrierNoiseSpectra(f, model.lw, model.alpha, model.fR, model.K, 1 / Rs)


def spectraOfTheBeating(f, *lasers):
    """Sum of the spectra of independent lasers."""
    spectra = [carrierSpectra(f, laserModel(laser)) for laser in lasers]
    return np.sum(spectra, axis=0)


# ------------------------------------------------------------------------ equivalent model


def test_lorentzian_laser_does_not_have_amplitude_noise():
    laser = params(lw=200e3, alpha=0, fR=1e9, K=0.1e-9, fCross=0)
    _, Q, P0 = kalmanLaserModel(laser, 1 / Rs, np.pi / 2)
    expected = np.zeros((4, 4))
    expected[1, 1] = 2 * np.pi * 200e3 / Rs
    np.testing.assert_allclose(Q, expected, atol=1e-12 * expected[1, 1])
    assert np.all(P0[2:, 2:] == 0)

    f = np.linspace(50e6, 3e9, 200)
    Sphi, Srho = carrierSpectra(f, laser)
    np.testing.assert_allclose(Sphi, expected[1, 1] * np.sinc(f / Rs) ** 2)
    assert np.all(Srho == 0)


def test_spectra_of_the_simulated_beating():
    # two identical lasers are equivalent to a single one, with the sum of the linewidths
    carrier = field(laserA, 2**19, 1) * np.conj(field(laserA, 2**19, 2))
    increments, rho = np.diff(np.unwrap(np.angle(carrier))), np.abs(carrier)[:-1]
    f, Sphi = welch(increments, Rs, nperseg=2**13, return_onesided=False)
    _, Srho = welch(rho, Rs, nperseg=2**13, return_onesided=False)
    _, Scross = csd(rho, increments, Rs, nperseg=2**13, return_onesided=False)

    band = (f > 0.9e9) & (f < 1.1e9)
    theory = carrierSpectra(f[band], laserModel(laserA, lw=1e6))
    for S, ref in zip((Sphi, Srho), theory):
        assert np.sum(S[band]) * Rs == pytest.approx(np.sum(ref), rel=0.15)

    # the phase and the amplitude are not correlated
    coherence = np.abs(np.sum(Scross[band])) ** 2 / (np.sum(Sphi[band]) * np.sum(Srho[band]))
    assert coherence < 0.05


# ------------------------------------------------------------------------ estimation


@pytest.mark.parametrize("position", ["tx", "lo"])
@pytest.mark.parametrize("M, SNR", [(4, 12), (16, 18), (64, 24)])
def test_parameters_of_one_laser(position, M, SNR):
    lasers = (laserA, None) if position == "tx" else (None, laserA)
    sig, symbTx = transmit(*lasers, SNR=SNR, M=M, nSymbols=16384)
    model = estimateLaserModel(sig, symbTx, 1 / Rs)

    assert model.alpha == pytest.approx(3, rel=0.25)
    assert model.fR == pytest.approx(1e9, rel=0.02)
    assert model.lw == pytest.approx(500e3, rel=0.3)
    np.testing.assert_allclose(-10 * np.log10(model.noiseVar), SNR, atol=0.5)


@pytest.mark.parametrize("lw", [250e3, 500e3])
def test_identical_lasers(lw):
    laser = {**laserA, "lw": lw}
    sig, symbTx = transmit(laser, laser, nSymbols=2**16)
    model = estimateLaserModel(sig, symbTx, 1 / Rs)

    assert model.lw == pytest.approx(2 * lw, rel=0.15)
    assert model.alpha == pytest.approx(3, rel=0.15)
    assert model.fR == pytest.approx(1e9, rel=0.01)
    assert model.K == pytest.approx(0.1e-9, rel=0.4)

    # power of the phase and of the amplitude noise around the resonance
    f = np.linspace(0.8e9, 1.2e9, 400)
    estimated = carrierSpectra(f, model)
    for S, ref in zip(estimated, spectraOfTheBeating(f, laser, laser)):
        assert np.sum(S) == pytest.approx(np.sum(ref), rel=0.25)


def test_lorentzian_lasers():
    sig, symbTx = transmit({"lw": 100e3}, {"lw": 100e3}, nSymbols=16384)
    model = estimateLaserModel(sig, symbTx, 1 / Rs)
    assert model.alpha == 0
    assert model.lw == pytest.approx(200e3, rel=0.3)


def test_estimate_does_not_depend_on_scale_phase_and_frequency_offset():
    sig, symbTx = transmit(laserA, None, nSymbols=8192)
    ref = estimateLaserModel(sig, symbTx, 1 / Rs)
    sigOffset = sig * np.exp(2j * np.pi * 200e6 / Rs * np.arange(8192))[:, None]
    model = estimateLaserModel(0.01j * sigOffset, 5 * symbTx, 1 / Rs)

    for name in ("alpha", "fR", "noiseVar"):
        np.testing.assert_allclose(getattr(model, name), getattr(ref, name), rtol=0.02)


def test_noise_of_each_mode():
    sig, symbTx = transmit(laserA, None, SNR=60, nSymbols=16384)
    noise = np.random.default_rng(9).normal(size=(*sig.shape, 2)) @ [1, 1j] / np.sqrt(2)
    model = estimateLaserModel(sig + noise * 10 ** (-np.array([18, 24]) / 20), symbTx, 1 / Rs)
    np.testing.assert_allclose(-10 * np.log10(model.noiseVar), [18, 24], atol=0.7)


# ------------------------------------------------------------------------ carrier recovery


@pytest.mark.parametrize(
    "tx, lo, limit",
    [(laserA, None, 2.2), (None, laserA, 2.2), (laserA, laserA, 0.5), (laserA, laserB, 1.5)],
)
def test_ekf_with_estimated_model(tx, lo, limit):
    sig, symbTx = transmit(tx, lo)
    # best result with the exact parameters of the laser A. With a single noisy laser, the
    # reference also uses the correlation between the phase and the amplitude noise
    reference = errorRate(cpr(sig, ekfParam(compAmp=True, **laserA)), symbTx)
    ser = errorRate(cpr(sig, ekfParam(compAmp=True, nTrain=8192), symbTx), symbTx)
    assert ser < limit * reference


@pytest.mark.parametrize("compAmp", [False, True])
@pytest.mark.parametrize("tx, lo", [(laserA, laserA), (laserA, None), (None, laserA)])
def test_estimated_equivalent_laser_performs_as_the_exact_one(tx, lo, compAmp):
    sig, symbTx = transmit(tx, lo)
    param = ekfParam(compAmp=compAmp, nTrain=8192)
    ser = errorRate(cpr(sig, param, symbTx), symbTx)

    lw = sum(laser["lw"] for laser in (tx, lo) if laser is not None)
    param.laserModel = laserModel(laserA, lw=lw, noiseVar=np.full(2, 10**-2.4))
    assert ser < 1.4 * errorRate(cpr(sig, param, symbTx), symbTx)


def test_training_symbols_are_the_only_ones_used():
    sig, symbTx = transmit(laserA, None, nSymbols=20000)
    sig = 1j * sig
    param = ekfParam(compAmp=True, nTrain=4096, returnPhases=True, returnAmp=True)
    sigOut, phaseEst, ampEst = cpr(sig, param, symbTx)
    assert sigOut.shape == phaseEst.shape == ampEst.shape == sig.shape

    np.testing.assert_array_equal(cpr(sig, param, symbTx[:4096])[0], sigOut)
    # the training sequence removes the phase ambiguity
    assert np.mean(np.abs(sigOut - symbTx)[1000:] ** 2) < 0.01

    # a model that was already estimated can be used in other signals, without training
    param.laserModel = estimateLaserModel(sig[:4096], symbTx[:4096], 1 / Rs)
    np.testing.assert_array_equal(cpr(sig, param, symbTx)[0], sigOut)
    param.nTrain = 0
    assert errorRate(cpr(sig, param)[0], symbTx) < 2e-2


@pytest.mark.parametrize("tx, lo", [(None, laserA), (laserA, laserA)])
def test_semi_blind_estimation(tx, lo, monkeypatch):
    # models estimated by cpr
    models = []

    def estimate(*args):
        models.append(estimateLaserModel(*args))
        return models[-1]

    monkeypatch.setattr("optic.dsp.carrierRecovery.estimateLaserModel", estimate)

    sig, symbTx = transmit(tx, lo)
    options = {"compAmp": True, "nTrain": 256}
    train = errorRate(cpr(sig, ekfParam(**options), symbTx), symbTx, discard=16384)
    assert len(models) == 1

    # only the training symbols are known
    param = ekfParam(**options, nSemiBlind=16384)
    semiBlind = errorRate(cpr(sig, param, symbTx[:256]), symbTx, discard=16384)
    assert len(models) == 6

    # same performance of a training sequence with all the symbols
    model = estimateLaserModel(sig[:16384], symbTx[:16384], 1 / Rs)
    param = ekfParam(compAmp=True, nTrain=256, laserModel=model)
    ideal = errorRate(cpr(sig, param, symbTx), symbTx, discard=16384)

    assert semiBlind < 0.8 * train
    assert semiBlind < 1.25 * ideal
    assert models[-1].fR == pytest.approx(model.fR, rel=0.05)


@pytest.mark.parametrize("compAmp", [False, True])
def test_training_sequence_gives_the_initial_phase(compAmp):
    # a phase of pi is an unstable equilibrium point of the filter
    sig, symbTx = transmit(None, laserA, nSymbols=4096)
    model = estimateLaserModel(sig, symbTx, 1 / Rs)
    param = ekfParam(compAmp=compAmp, nTrain=512, laserModel=model)

    expected = cpr(sig, param, symbTx)
    assert np.mean(np.abs(expected - symbTx) ** 2) < 0.01
    for phase in np.pi * np.arange(-3, 5) / 4:
        # the modes can have different phases
        rotation = np.exp(1j * np.array([phase, 1]))
        np.testing.assert_allclose(cpr(sig * rotation, param, symbTx), expected, atol=1e-6)


def test_semi_blind_estimation_from_a_previous_model():
    sig, symbTx = transmit(None, laserA, nSymbols=40000)
    # the initial model does not have relaxation oscillations, and there is no training
    model = params(lw=1e6, alpha=0, fR=1e9, K=1e-10, noiseVar=np.full(2, 10**-2.4))
    param = ekfParam(compAmp=True, laserModel=model)
    initial = errorRate(cpr(sig, param), symbTx, discard=16384)
    param.nSemiBlind = 16384
    assert errorRate(cpr(sig, param), symbTx, discard=16384) < 0.5 * initial
    assert param.laserModel is model and param.nSemiBlind == 16384  # not changed


def test_semi_blind_estimation_without_initial_model(caplog):
    sig, _ = transmit(None, laserA, nSymbols=2000)
    assert cpr(sig, ekfParam(nSemiBlind=2000)) is None
    assert "requires nTrain" in caplog.text


def test_invalid_training_sequences(caplog):
    sig, symbTx = transmit(None, None, nSymbols=2000)
    assert cpr(sig, ekfParam(nTrain=1500)) is None  # symbTx not provided
    assert "equal to zero" in caplog.text
    assert cpr(sig, ekfParam(nTrain=3000), symbTx) is None
    assert "longer than" in caplog.text
    assert cpr(sig, ekfParam(nTrain=200), symbTx) is None
    assert "at least 256" in caplog.text
