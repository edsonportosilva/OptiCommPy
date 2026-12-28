"""Tests of the semiconductor laser model, based on the rate equations of M. Piels et al.,
JLT, vol. 33, no. 15, pp. 3271-3279, 2015 (the equations and figures cited are from it)."""
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm
from scipy.signal import welch

from optic.models.devices import (
    basicLaserModel,
    coherentReceiver,
    pdmCoherentReceiver,
    semiconductorLaser,
)
from optic.models.laserDynamics import (
    covarianceSqrt,
    discretizeStateSpace,
    laserNoiseSpectra,
    laserStateSpace,
    minStableDamping,
)
from optic.utils import dBm2W, parameters

# laser of the transmission experiment of the article: 500 kHz, 1 GHz and 0.1 ns
LASER = {"lw": 500e3, "alpha": 3, "fR": 1e9, "K": 0.1e-9}


def laserParam(**kwargs):
    param = parameters()
    values = {"P": 10, "Fs": 32e9, "Ns": 2**20, "seed": 1, **LASER, **kwargs}
    for name, value in values.items():
        setattr(param, name, value)
    return param


def rateEquationsParam(**kwargs):
    """Parameters of the rate equations of the laser."""
    param = parameters()
    for name, value in {**LASER, **kwargs}.items():
        setattr(param, name, value)
    return param


def frequencyNoise(E, Fs):
    """Samples of the instantaneous frequency [Hz]."""
    return np.angle(E[1:] * np.conj(E[:-1])) * Fs / (2 * np.pi)


# ---------------------------------------------------------------- state-space model


@pytest.mark.parametrize("gammaI", [0, 2e7])
def test_state_space_follows_the_definitions_of_fR_and_K(gammaI):
    F, _ = laserStateSpace(rateEquationsParam(gammaI=gammaI))
    relaxation = F[2:, 2:]

    # Eqs. (6) and (7): determinant and trace of the matrix of rho and N
    assert np.linalg.det(relaxation) == pytest.approx((2 * np.pi * 1e9) ** 2)
    assert -np.trace(relaxation) == pytest.approx(0.1e-9 * 1e9**2)


@pytest.mark.parametrize("fR, K", [(1e9, 0.1e-9), (2e9, 1.2e-9), (1e9, 15e-9)])
def test_eigenvalues_of_the_euler_discretization(fR, K):
    Ts = 1 / 28e9
    F, S = laserStateSpace(rateEquationsParam(fR=fR, K=K))
    A, _ = discretizeStateSpace(F, S, Ts, "euler")

    # Eq. (11)
    root = np.sqrt((K * fR / 2) ** 2 - (2 * np.pi) ** 2 + 0j)
    expected = 1 - Ts * K * fR**2 / 2 + Ts * fR * root * np.array([1, -1])

    np.testing.assert_allclose(
        np.sort_complex(np.linalg.eigvals(A[2:, 2:])), np.sort_complex(expected)
    )


def test_smallest_stable_damping_at_28GBd():
    Ts = 1 / 28e9

    # "K > 1.4 ns at 28 GBd" (Fig. 4), independently of fR
    assert minStableDamping(1e9, Ts, 1) == pytest.approx(1.41e-9, rel=1e-3)
    assert minStableDamping(5e9, Ts, 1) == pytest.approx(1.41e-9, rel=1e-3)

    # with the margin of the article, the largest eigenvalue has magnitude 0.999
    F, S = laserStateSpace(rateEquationsParam(K=minStableDamping(1e9, Ts)))
    A, _ = discretizeStateSpace(F, S, Ts, "euler")
    np.testing.assert_allclose(np.abs(np.linalg.eigvals(A[2:, 2:])), 0.999)


@pytest.mark.parametrize("Ts", [1e-13, 3e-11, 1e-9, 1e-7])
def test_exact_discretization(Ts):
    F, S = laserStateSpace(rateEquationsParam(fCross=1e6))
    A, Q = discretizeStateSpace(F, S, Ts)

    np.testing.assert_allclose(A[2:, 2:], expm(F * Ts)[2:, 2:], atol=1e-9)

    # definition of the covariance, integrated numerically over pieces of the period
    edges = np.linspace(0, Ts, max(2, int(Ts * 2e9) + 2))
    Qref = sum(
        quad_vec(lambda t: expm(F * t) @ S @ expm(F * t).T, a, b, epsrel=1e-9)[0]
        for a, b in zip(edges[:-1], edges[1:])
    )
    std = np.sqrt(np.diag(Qref))
    np.testing.assert_allclose(Q / np.outer(std, std), Qref / np.outer(std, std), atol=1e-6)


def test_euler_discretization_converges_to_the_exact_one():
    F, S = laserStateSpace(rateEquationsParam())
    errors = []
    for Ts in (1e-13, 1e-14):
        A, Q = discretizeStateSpace(F, S, Ts)
        Ae, Qe = discretizeStateSpace(F, S, Ts, "euler")
        errors.append(np.linalg.norm((A - Ae)[1:, 1:]))
        np.testing.assert_allclose(Q[1, 1], Qe[1, 1], rtol=1e-3)

    assert errors[1] == pytest.approx(errors[0] / 100, rel=0.01)  # second-order error


# ---------------------------------------------------------------- noise spectra


@pytest.mark.parametrize("gammaI, fCross", [(0, 0), (3e7, 0), (0, 10e6), (3e7, 10e6)])
def test_spectra_agree_with_the_state_space_model(gammaI, fCross):
    f = np.geomspace(1e5, 20e9, 200)
    param = rateEquationsParam(gammaI=gammaI, fCross=fCross)
    F, S = laserStateSpace(param)
    Sf, RIN = laserNoiseSpectra(f, param)

    # transfer matrix of the linear system from the noise terms to the state
    H = np.linalg.inv(2j * np.pi * f[:, None, None] * np.eye(4) - F)
    Sx = np.einsum("fij,jj,fij->fi", H, S, np.conj(H)).real  # two-sided spectra

    np.testing.assert_allclose(Sf, 2 * f**2 * Sx[:, 1], rtol=1e-6)
    np.testing.assert_allclose(RIN, 2 * 4 * Sx[:, 2], rtol=1e-6)


def test_frequency_noise_has_the_shape_of_the_article():
    lw, alpha, fR, K = LASER.values()
    f = np.geomspace(1e5, 100e9, 2000)
    Sf, _ = laserNoiseSpectra(f, rateEquationsParam())

    # term between brackets in Eq. (13)
    D = (fR**2 - f**2) ** 2 + (K / (2 * np.pi) * fR**2) ** 2 * f**2
    np.testing.assert_allclose(Sf / Sf[-1], 1 + alpha**2 * fR**4 / D, rtol=1e-5)

    # plateau at the linewidth, reduction by 1 + alpha² above fR, and peak at fR (Fig. 1)
    assert Sf[0] == pytest.approx(lw / np.pi, rel=1e-4)
    assert Sf[0] / Sf[-1] == pytest.approx(1 + alpha**2, rel=1e-4)
    assert f[np.argmax(Sf)] == pytest.approx(fR, rel=0.01)

    # the two noise processes have the same spectral density at fCross
    total, _ = laserNoiseSpectra(np.array([1e6]), rateEquationsParam(fCross=1e6))
    assert total[0] == pytest.approx(2 * lw / np.pi, rel=1e-4)


@pytest.mark.parametrize(
    "laser",
    [
        {},
        {"K": 1.2e-9, "fR": 2e9, "lw": 10e6},  # similar to the laser of Fig. 2
        {"alpha": 0},
        {"gammaI": 5e7},
        {"fCross": 100e6, "K": 1e-9},
    ],
)
def test_simulated_spectra_agree_with_theory(laser):
    param = laserParam(Ns=2**21, Fs=64e9, **laser)
    E = semiconductorLaser(param)

    # bands around the plateau, the resonance and the region above it
    bands = [(20e6, 100e6), (0.8e9, 1.2e9), (3e9, 6e9)]
    intensity = np.abs(E) ** 2
    signals = (frequencyNoise(E, param.Fs), intensity / np.mean(intensity))

    for ind, signal in enumerate(signals):
        f, psd = welch(signal, param.Fs, nperseg=2**14)
        # the bins close to DC are affected by the subtraction of the mean
        theory = laserNoiseSpectra(np.maximum(f, 1), param)[ind]
        for fMin, fMax in bands:
            band = (f >= fMin) & (f <= fMax)
            assert np.mean(psd[band]) == pytest.approx(np.mean(theory[band]), rel=0.12)


def test_relaxation_oscillations_in_the_intensity():
    param = laserParam(Fs=20e9, Ns=2**21)
    intensity = np.abs(semiconductorLaser(param)) ** 2
    x = intensity - np.mean(intensity)

    # the autocorrelation is a cosine with frequency fR and decay rate K*fR²/2
    lags = np.arange(0, 400)
    corr = np.array([np.mean(x[: len(x) - lag] * x[lag:]) for lag in lags])
    t = lags / param.Fs
    expected = np.exp(-param.K * param.fR**2 / 2 * t) * np.cos(2 * np.pi * param.fR * t)

    np.testing.assert_allclose(corr / corr[0], expected, atol=0.06)


# ---------------------------------------------------------------- optical signal


@pytest.mark.parametrize("Fs", [5e9, 32e9, 512e9])
def test_steady_state_does_not_depend_on_the_sampling_rate(Fs):
    # at 32 GSa/s, the Euler-Maruyama method would be unstable for this laser
    param = laserParam(Fs=Fs, Ns=2**21, P=3)
    E = semiconductorLaser(param)
    varAmp = np.pi * param.lw / ((1 + param.alpha**2) * param.K * param.fR**2)

    assert np.mean(np.abs(E) ** 2) == pytest.approx(dBm2W(3), rel=0.01)
    assert np.var(np.abs(E)) / dBm2W(3) == pytest.approx(varAmp, rel=0.12)


def test_statistics_are_stationary_from_the_first_sample():
    amplitude = [np.abs(semiconductorLaser(laserParam(Ns=4, seed=s))) for s in range(3000)]
    varAmp = np.pi * 500e3 / (10 * 1e8)

    np.testing.assert_allclose(np.var(amplitude, axis=0) / 1e-2, varAmp, rtol=0.1)


def test_output_is_compatible_with_the_basic_model():
    param = laserParam(Ns=5000, freqShift=1e9)
    E, Eref = semiconductorLaser(param), basicLaserModel(param)

    assert E.shape == Eref.shape
    assert E.dtype == Eref.dtype == np.complex128
    assert np.angle(E[0]) == pytest.approx(0, abs=1e-6)
    assert np.mean(np.abs(E) ** 2) == pytest.approx(np.mean(np.abs(Eref) ** 2), rel=0.05)
    np.testing.assert_array_equal(E, semiconductorLaser(param))  # same seed
    assert not np.allclose(E, semiconductorLaser(laserParam(Ns=5000, freqShift=1e9, seed=2)))


def test_frequency_shift():
    E = semiconductorLaser(laserParam(Ns=1000))
    Eshift = semiconductorLaser(laserParam(Ns=1000, freqShift=-2e9))

    rotation = np.exp(-2j * np.pi * 2e9 * np.arange(1000) / 32e9)
    np.testing.assert_allclose(Eshift, E * rotation, atol=1e-12)


def test_without_alpha_the_phase_noise_is_the_one_of_the_basic_model():
    param = laserParam(alpha=0)
    var = 2 * np.pi * param.lw / param.Fs

    for model in (basicLaserModel, semiconductorLaser):
        E = model(param)
        steps = np.angle(E[1:] * np.conj(E[:-1]))
        assert np.var(steps) == pytest.approx(var, rel=0.01)
        # the increments are independent
        assert abs(np.mean(steps[1:] * steps[:-1])) < 0.01 * var


@pytest.mark.parametrize("lag, equal", [(4, False), (2**12, True)])
def test_phase_noise_is_the_one_of_the_basic_model_for_long_intervals(lag, equal):
    # the relaxation oscillations are damped in 20 ns, and 2^12 samples last 128 ns
    param = laserParam(Ns=2**22)
    var = 2 * np.pi * param.lw * lag / param.Fs
    ratio = {}
    for model in (basicLaserModel, semiconductorLaser):
        phase = np.unwrap(np.angle(model(param)))
        ratio[model] = np.mean((phase[lag:] - phase[:-lag]) ** 2) / var

    assert ratio[basicLaserModel] == pytest.approx(1, abs=0.1)
    if equal:
        assert ratio[semiconductorLaser] == pytest.approx(1, abs=0.15)
    else:
        assert ratio[semiconductorLaser] > 2


def test_laser_without_noise():
    E = semiconductorLaser(laserParam(lw=0, Ns=100, P=0))
    np.testing.assert_allclose(E, np.sqrt(1e-3))


def test_laser_as_local_oscillator():
    # the photocurrents are the same of the basic model if there is no noise
    param = laserParam(lw=0, RIN_var=0, Ns=256)
    Es = 1e-2 * np.exp(2j * np.pi * np.arange(256) / 16)
    paramPD = parameters()
    paramPD.Fs, paramPD.ideal = param.Fs, True

    reference = coherentReceiver(Es, basicLaserModel(param), paramPD=paramPD)
    current = coherentReceiver(Es, semiconductorLaser(param), paramPD=paramPD)
    np.testing.assert_allclose(current, reference, atol=1e-12)

    paramFE = parameters()
    paramFE.Fs = param.Fs
    pdm = pdmCoherentReceiver(
        np.stack([Es, Es], axis=1), semiconductorLaser(param), paramFE, paramPD
    )
    assert pdm.shape == (256, 2)


@pytest.mark.parametrize(
    "values, message",
    [
        ({"Fs": None}, "Fs"),
        ({"lw": -1}, "linewidth"),
        ({"fCross": -1}, "fCross"),
        ({"fR": 0}, "fR"),
        ({"K": 0}, "K factor"),
        ({"gammaI": 2e8}, "gammaI"),
        ({"gammaI": -1}, "gammaI"),
    ],
)
def test_invalid_parameters(values, message, caplog):
    assert semiconductorLaser(laserParam(**values)) is None
    assert message in caplog.text


def test_covariance_sqrt_of_a_singular_matrix():
    # variables with very different magnitudes, one of them without noise
    L = np.array([[1e6, 0.0, 0.0], [1e-3, 2e-3, 0.0], [0.0, 0.0, 0.0]])
    C = L @ L.T
    root = covarianceSqrt(C)
    std = np.array([1e6, np.sqrt(5) * 1e-3, 1])
    np.testing.assert_allclose((root @ root.T - C) / np.outer(std, std), 0, atol=1e-12)


def test_missing_parameters_and_unknown_method(caplog):
    assert semiconductorLaser() is None
    assert discretizeStateSpace(np.eye(2), np.eye(2), 1, "rk4") == (None, None)
    assert laserNoiseSpectra(np.ones(1), rateEquationsParam(fR=0)) == (None, None)
    assert "Fs" in caplog.text and "discretization" in caplog.text


def test_warning_with_large_intensity_noise(caplog):
    assert semiconductorLaser(laserParam(lw=100e6, Ns=10)) is not None
    assert "small-signal" in caplog.text
