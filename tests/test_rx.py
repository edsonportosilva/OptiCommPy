"""Tests of the receiver models."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from optic.dsp.core import gaussianComplexNoise
from optic.models.channels import linearFiberChannel
from optic.models.devices import balancedPD, coherentReceiver, opticalHybrid2x4
from optic.models.rx import coherentRxParameters, coherentWDMRx
from optic.models.tx import simpleWDMTx
from optic.utils import parameters


def _transmit(M=16, constType="qam", SNR=20, **kwargs):
    """Three WDM channels after 800 km of a linear and dispersive fiber, with noise."""
    paramTx = parameters()
    paramTx.M, paramTx.constType = M, constType
    paramTx.SpS, paramTx.nChannels, paramTx.nPolModes = 8, 3, 2
    paramTx.wdmGridSpacing, paramTx.laserLinewidth = 37.5e9, 100e3
    paramTx.nBits = 20000 * int(np.log2(M))
    paramTx.seed, paramTx.prgsBar = 1, False
    paramTx.__dict__.update(kwargs)
    sigTx, symbTx, paramTx = simpleWDMTx(paramTx)

    paramCh = parameters()
    paramCh.L = paramCh.Ltotal = 800
    paramCh.D, paramCh.alpha, paramCh.Fc = 16, 0, paramTx.Fc
    paramCh.Fs = paramTx.Rs * paramTx.SpS
    sigRx = linearFiberChannel(sigTx, paramCh)

    # noise with the given SNR within the bandwidth of the matched filter
    Ppol = 1e-3 * 10 ** (paramTx.powerPerChannel / 10) / 2
    sigma2 = Ppol * paramTx.SpS * 10 ** (-SNR / 10)
    sigRx = sigRx + gaussianComplexNoise(sigRx.shape, sigma2, 5)

    return sigRx, symbTx, paramTx, paramCh


@pytest.mark.parametrize(
    "M, constType, SNR, kwargs",
    [
        (4, "qam", 13, {}),
        (8, "psk", 18, {}),
        (16, "qam", 20, {}),
        (16, "qam", 20, {"probDist": "maxwell-boltzmann", "shapingFactor": 0.1}),
        (64, "qam", 25, {}),
    ],
)
def test_receiver_recovers_the_constellation(M, constType, SNR, kwargs):
    sigRx, symbTx, paramTx, paramCh = _transmit(M, constType, SNR, **kwargs)
    param = coherentRxParameters(
        paramTx,
        paramCh,
        seed=3,
        LO={"freqOffset": -128e6},
        FE={"polRotation": np.pi / 3, "polDelay": 3 / paramTx.Rs},
    )
    results = coherentWDMRx(sigRx, symbTx, param)

    # the penalty includes the other impairments and the adaptation of the equalizer
    assert np.all(results.SNR > SNR - 2)
    assert np.all(results.SNR < SNR + 0.5)
    assert np.all(results.BER < 2e-3)
    assert np.all(results.NGMI > 0.99)
    np.testing.assert_allclose(results.EVM, 100 * 10 ** (-results.SNR / 20), rtol=0.05)


@pytest.mark.parametrize("chIndex", [0, 1, 2])
def test_receiver_demodulates_any_channel(chIndex):
    # regression: the channels at the edges are delayed by the dispersion
    sigRx, symbTx, paramTx, paramCh = _transmit()
    param = coherentRxParameters(paramTx, paramCh, chIndex=chIndex, seed=3)
    results = coherentWDMRx(sigRx, symbTx, param)
    results2D = coherentWDMRx(sigRx, symbTx[:, :, chIndex], param)

    assert np.all(results.BER < 1e-3)
    np.testing.assert_array_equal(results.SNR, results2D.SNR)
    assert len(results.symbRx) == len(results.symbTx) == 0.9 * len(symbTx)


def test_default_parameters_follow_the_signal_and_the_user():
    _, _, paramTx, paramCh = _transmit()
    param = coherentRxParameters(paramTx, paramCh, EQ={"nTaps": 101}, SpSdsp=4)

    assert param.chIndex == 1
    assert param.MF.SpS == paramTx.SpS
    assert param.EDC.L == 800
    assert param.EDC.Fs == 4 * paramTx.Rs
    assert param.EQ.nTaps == 101
    assert param.EQ.Nfft == 256
    assert param.EQ.alg == ["da-rde", "rde"]
    assert param.CPR.M == paramTx.M
    assert not hasattr(param.LO, "seed")

    # constant modulus formats and a single algorithm
    assert coherentRxParameters(M=8, constType="psk").EQ.alg == ["cma", "cma"]
    assert len(coherentRxParameters(EQ={"alg": "nlms"}).EQ.mu) == 1


def test_receiver_does_not_modify_the_inputs():
    sigRx, symbTx, paramTx, paramCh = _transmit()
    sigRef, symbRef = sigRx.copy(), symbTx.copy()

    param = parameters()
    for name in ("M", "Rs", "SpS", "wdmFreqGrid"):
        setattr(param, name, getattr(paramTx, name))
    param.Ltotal = paramCh.Ltotal
    param.EQ = parameters()
    param.EQ.nTaps = 25
    results = coherentWDMRx(sigRx, symbTx, param)

    np.testing.assert_array_equal(sigRx, sigRef)
    np.testing.assert_array_equal(symbTx, symbRef)
    assert not hasattr(param, "CPR")
    assert list(vars(param.EQ)) == ["nTaps"]
    assert results.param.EQ.nTaps == 25


def test_receiver_plots_the_selected_constellations(caplog):
    sigRx, symbTx, paramTx, paramCh = _transmit()
    param = coherentRxParameters(paramTx, paramCh, plots=["EDC", "CPR"])

    assert set(coherentWDMRx(sigRx, symbTx, param).figs) == {"EDC", "CPR"}
    param.plots = True
    assert len(coherentWDMRx(sigRx, symbTx, param).figs) == 5
    param.plots = ["xyz"]
    assert coherentWDMRx(sigRx, symbTx, param) is None
    assert "param.plots" in caplog.text
    plt.close("all")


def test_blocks_can_be_bypassed():
    # back-to-back transmission with ideal lasers and aligned polarizations
    sigRx, symbTx, paramTx, _ = _transmit(SNR=20, laserLinewidth=0)
    paramCh = parameters()
    paramCh.L, paramCh.D, paramCh.alpha = 800, -16, 0
    paramCh.Fc, paramCh.Fs = paramTx.Fc, paramTx.Rs * paramTx.SpS
    sigRx = linearFiberChannel(sigRx, paramCh)  # undo the dispersion

    off = {"enable": False}
    param = coherentRxParameters(paramTx, LO={"lw": 0}, EDC=off, EQ=off, CPR=off)
    results = coherentWDMRx(sigRx, symbTx, param)

    assert np.all(results.SNR > 18.5)
    assert np.all(results.BER < 1e-3)


def test_invalid_signals_are_logged(caplog):
    sigRx, symbTx, paramTx, paramCh = _transmit()
    param = coherentRxParameters(paramTx, paramCh)

    assert coherentWDMRx(sigRx[:, 0], symbTx, param) is None
    assert "two polarizations" in caplog.text
    assert coherentWDMRx(sigRx[:-8], symbTx, param) is None
    assert "length" in caplog.text


@pytest.mark.parametrize("polRotation", [0, np.pi / 4, np.pi / 3, np.pi / 2])
def test_receiver_converges_for_any_delay_and_rotation(polRotation):
    # regression: the training sequences could be shifted by one symbol, or be the same
    # for both polarizations
    sigRx, symbTx, paramTx, paramCh = _transmit()

    for delay in (0, 0.25, 0.5, 0.75, 1.25, 1.5):
        param = coherentRxParameters(
            paramTx,
            paramCh,
            seed=3,
            LO={"freqOffset": -128e6},
            FE={"polRotation": polRotation, "polDelay": delay / paramTx.Rs},
        )
        results = coherentWDMRx(sigRx, symbTx, param)
        assert np.all(results.SNR > 18), (delay, results.SNR)


def test_equalizer_domain_does_not_change_the_results():
    sigRx, symbTx, paramTx, paramCh = _transmit()
    param = coherentRxParameters(paramTx, paramCh, seed=3)
    paramFD = coherentRxParameters(paramTx, paramCh, seed=3, EQ={"domain": "freq"})

    # short filters are applied in the time domain, with the same blocks
    assert (param.EQ.domain, param.EQ.blockSize) == ("time", (128 - 35 + 1) // 2)
    assert coherentRxParameters(EQ={"nTaps": 101}).EQ.domain == "freq"
    assert not hasattr(coherentRxParameters(EQ={"domain": "time"}).EQ, "blockSize")

    results = coherentWDMRx(sigRx, symbTx, param)
    resultsFD = coherentWDMRx(sigRx, symbTx, paramFD)
    np.testing.assert_allclose(results.SNR, resultsFD.SNR, atol=1e-2)
    np.testing.assert_allclose(results.BER, resultsFD.BER, atol=1e-4)


def test_ideal_photodiodes_match_the_optical_hybrid():
    rng = np.random.default_rng(1)
    Es, Elo = rng.normal(size=(2, 1000)) + 1j * rng.normal(size=(2, 1000))
    paramFE, paramPD = parameters(), parameters()
    paramFE.Fs = paramPD.Fs = 100e9
    paramPD.ideal, paramPD.R = True, 0.8

    Eo = opticalHybrid2x4(Es, Elo)
    ref = balancedPD(Eo[1], Eo[0], paramPD) + 1j * balancedPD(Eo[2], Eo[3], paramPD)
    np.testing.assert_allclose(
        coherentReceiver(Es, Elo, paramFE, paramPD), ref, atol=1e-12
    )
