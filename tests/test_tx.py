# -*- coding: utf-8 -*-
"""
Test functions in the optic.models.tx module.

"""

import numpy as np
import pytest

from optic.comm.metrics import calcLLR, calcTDECQ
from optic.comm.modulation import grayBitMap, unitPowerConst
from optic.comm.shaping import decodePAS, demapPAS
from optic.comm.sources import ssprq
from optic.dsp.core import firFilter, phaseNoise, pulseShape, upsample
from optic.models.devices import iqm
from optic.models.tx import pamTransmitter, simpleWDMTx
from optic.utils import dBm2W, parameters


def pamParams(**kwargs):
    """Parameters of a 53.125 GBd 4-PAM transmitter with NRZ pulses."""
    param = parameters()
    param.M = 4
    param.Rs = 53.125e9
    param.SpS = 8
    param.seed = 123
    param.nBits = 2 * 2**13
    param.pulseType = "nrz"
    param.power = 0
    param.mzmScale = 0.4
    for key, value in kwargs.items():
        setattr(param, key, value)
    return param


def highFrequencyPowerFraction(sigTxo, param, f0):
    """Fraction of the power of |E|^2 (without DC) above the frequency f0."""
    P = np.abs(sigTxo) ** 2
    S = np.abs(np.fft.rfft(P - P.mean())) ** 2
    f = np.fft.rfftfreq(P.size, d=1 / (param.SpS * param.Rs))
    return np.sum(S[f > f0]) / np.sum(S)


class TestPamTransmitter:
    def test_without_bandwidth_limitation_by_default(self):
        sigDefault, symbDefault = pamTransmitter(pamParams())
        sigNone, symbNone = pamTransmitter(pamParams(txBW=None))

        assert np.array_equal(sigDefault, sigNone)
        assert np.array_equal(symbDefault, symbNone)

    def test_bandwidth_limitation_keeps_symbols_and_power(self):
        _, symbRef = pamTransmitter(pamParams())
        sigTxo, symbTx = pamTransmitter(pamParams(txBW=20e9))

        assert np.array_equal(symbTx, symbRef)
        assert np.mean(np.abs(sigTxo) ** 2) == pytest.approx(dBm2W(0))

    def test_bandwidth_limitation_removes_high_frequency_content(self):
        param = pamParams()
        sigFull, _ = pamTransmitter(param)
        sigLimited, _ = pamTransmitter(pamParams(txBW=15e9))

        f0 = 30e9
        assert highFrequencyPowerFraction(sigLimited, param, f0) < 0.1 * highFrequencyPowerFraction(sigFull, param, f0)

    def test_tdecq_increases_as_the_transmitter_bandwidth_decreases(self):
        paramTDECQ = parameters()
        paramTDECQ.SpS = 8
        paramTDECQ.Rs = 53.125e9

        tdecq = []
        for txBW in [30e9, 20e9, 15e9]:
            sigTxo, symbTx = pamTransmitter(pamParams(txBW=txBW))
            tdecq.append(calcTDECQ(sigTxo, symbTx, paramTDECQ)[0])

        assert np.all(np.diff(tdecq) > 0)

    @pytest.mark.parametrize("txFilterType", ["bessel", "gauss"])
    def test_filter_types_from_lowPassFIR_are_accepted(self, txFilterType):
        param = pamParams(txBW=20e9, txFilterType=txFilterType)
        sigTxo, _ = pamTransmitter(param)

        assert sigTxo.shape == (param.nBits // 2 * param.SpS,)
        assert param.txFilterTaps == 16 * param.SpS + 1

    def test_ssprq_pattern_repeats_the_ieee_test_pattern(self):
        param = pamParams(pattern="ssprq", nBits=2 * (2 * 65535 + 100))
        _, symbTx = pamTransmitter(param)
        np.testing.assert_allclose(symbTx[:, 0], np.resize(ssprq(), 2 * 65535 + 100))

    def test_ssprq_pattern_defaults_to_one_period(self):
        param = parameters()
        param.pattern = "ssprq"
        param.SpS = 4
        sigTxo, symbTx = pamTransmitter(param)
        assert symbTx.shape == (65535, 1)
        assert sigTxo.shape == (65535 * 4,)

    def test_tdecq_of_an_ssprq_transmitter_uses_the_prescribed_outer_runs(self, caplog):
        param = pamParams(pattern="ssprq", nBits=2 * 65535, txBW=21e9)
        sigTxo, symbTx = pamTransmitter(param)
        paramTDECQ = parameters()
        paramTDECQ.SpS = param.SpS
        paramTDECQ.Rs = param.Rs
        with caplog.at_level("WARNING"):
            TDECQ = calcTDECQ(sigTxo, symbTx.ravel(), paramTDECQ)[0]
        assert "longest runs" not in caplog.text
        assert 1 < TDECQ < 4

    @pytest.mark.parametrize("kwargs", [dict(pattern="prbs"), dict(pattern="ssprq", M=8, nBits=3 * 1000)])
    def test_invalid_patterns_are_logged(self, kwargs, caplog):
        assert pamTransmitter(pamParams(**kwargs)) is None
        assert "pattern" in caplog.text


def wdmParams(**kwargs):
    """Parameters of a short WDM signal with two polarizations."""
    param = parameters()
    param.SpS = 8
    param.nBits = 4 * 2000
    param.nFilterTaps = 256
    param.nPolModes = 2
    param.laserLinewidth = 100e3
    param.seed = 123
    param.prgsBar = False
    for key, value in kwargs.items():
        setattr(param, key, value)
    return param


class TestSimpleWDMTx:
    @pytest.mark.parametrize("nChannels", [1, 2, 3])
    def test_signal_is_the_sum_of_the_modulated_channels(self, nChannels):
        power = [-3 + k for k in range(nChannels)]
        sigWDM, symbTx, param = simpleWDMTx(
            wdmParams(nChannels=nChannels, powerPerChannel=power)
        )

        paramPulse = parameters()
        paramPulse.SpS = param.SpS
        paramPulse.nFilterTaps = param.nFilterTaps
        paramPulse.rollOff = param.pulseRollOff
        pulse = pulseShape(paramPulse)

        # direct implementation of the model, for one channel and one mode at a time
        Fs = param.Rs * param.SpS
        t = np.arange(len(sigWDM)) / Fs
        expected = np.zeros_like(sigWDM)
        for indCh, f in enumerate(param.wdmFreqGrid[:nChannels]):
            seed = param.seed if indCh == 0 else None  # seeded only once
            phase = phaseNoise(param.laserLinewidth, len(t), 1 / Fs, seed=seed)
            laser = np.exp(1j * (phase + 2 * np.pi * f * t))
            for indMode in range(param.nPolModes):
                sig = firFilter(pulse, upsample(symbTx[:, indMode, indCh], param.SpS))
                sig = iqm(laser, param.mzmScale * sig / np.max(np.abs(sig)))
                P = dBm2W(power[indCh]) / param.nPolModes
                expected[:, indMode] += np.sqrt(P / np.mean(np.abs(sig) ** 2)) * sig

        np.testing.assert_allclose(
            sigWDM, expected, rtol=0, atol=1e-8 * np.max(np.abs(expected))
        )

    def test_seed_makes_the_signal_reproducible(self):
        sig1, symb1, _ = simpleWDMTx(wdmParams(nChannels=2))
        sig2, symb2, _ = simpleWDMTx(wdmParams(nChannels=2))
        sig3, symb3, _ = simpleWDMTx(wdmParams(nChannels=2, seed=None))

        np.testing.assert_array_equal(symb1, symb2)
        np.testing.assert_allclose(sig1, sig2, rtol=0, atol=1e-12)
        assert not np.array_equal(symb1, symb3)
        # each channel and mode has its own symbols
        assert not np.array_equal(symb1[:, 0, 0], symb1[:, 1, 0])
        assert not np.array_equal(symb1[:, 0, 0], symb1[:, 0, 1])

    def test_lasers_are_independent_and_reproducible(self):
        def laserPhases(nChannels, **kwargs):
            # only one channel is modulated in each call, since the others have no power
            phases = []
            for indCh in range(nChannels):
                power = [-np.inf] * nChannels
                power[indCh] = 0
                config = dict(nChannels=nChannels, powerPerChannel=power, **kwargs)
                sig, _, param = simpleWDMTx(wdmParams(laserLinewidth=1e6, **config))
                ref, _, _ = simpleWDMTx(wdmParams(laserLinewidth=0, **config))
                # the signals without phase noise have the same symbols and carriers
                phases.append(np.unwrap(np.angle(np.sum(sig * ref.conj(), axis=1))))
            return np.array(phases)

        phases = laserPhases(3)
        steps = np.diff(phases, axis=1)
        correlation = np.corrcoef(steps)

        assert np.all(np.abs(correlation[~np.eye(3, dtype=bool)]) < 0.05)
        # variance of the increments of the phase, 2*pi*linewidth*Ts
        np.testing.assert_allclose(
            np.var(steps, axis=1), 2 * np.pi * 1e6 / (8 * 32e9), rtol=0.1
        )
        np.testing.assert_allclose(laserPhases(3), phases, atol=1e-9)
        # the lasers do not depend on the number of channels, only on the seed
        np.testing.assert_allclose(laserPhases(2), phases[:2], atol=1e-9)
        assert not np.allclose(laserPhases(2, seed=124), phases[:2], atol=1e-3)

    @pytest.mark.parametrize("nPolModes", [1, 2])
    def test_power_of_the_signal(self, nPolModes):
        sig, _, _ = simpleWDMTx(
            wdmParams(nChannels=1, nPolModes=nPolModes, powerPerChannel=2)
        )
        powerPerMode = np.mean(np.abs(sig) ** 2, axis=0)
        np.testing.assert_allclose(powerPerMode, dBm2W(2) / nPolModes)

    @pytest.mark.parametrize(
        "constType, kwargs",
        [
            ("qam", {}),
            ("psk", {}),
            ("qam", dict(probDist="maxwell-boltzmann", shapingFactor=0.1)),
            ("qam", dict(probDist="maxwell-boltzmann", entropy=3.6)),
            ("qam", dict(interleaving=True)),
        ],
    )
    def test_coded_symbols(self, constType, kwargs):
        paramFEC = parameters()
        paramFEC.mode, paramFEC.n, paramFEC.R = "IEEE_802.11nD2", 648, "5/6"
        kwargs = dict(kwargs)
        if "entropy" in kwargs:
            paramFEC.entropy = kwargs.pop("entropy")
        paramFEC.interleaving = kwargs.pop("interleaving", False)
        config = dict(M=16, constType=constType, nChannels=3, codedSource=True, paramFEC=paramFEC, **kwargs)

        sig, symbTx, param = simpleWDMTx(wdmParams(**config))
        sig2, _, param2 = simpleWDMTx(wdmParams(**config))
        dec = param.paramDec

        nSymbols = 13 * 648 // 4  # 8000 bits per mode are rounded up to 13 codewords
        assert param.nBits == 13 * 648
        assert symbTx.shape == (nSymbols, 2, 3)
        assert sig.shape == (nSymbols * param.SpS, 2)
        assert param.infoBits.shape == (dec.k, 13, 2, 3)
        assert param.codedBits.shape == (648, 13, 2, 3)
        assert (dec.nWords, dec.nSymbols) == (13, nSymbols)

        # the seed makes the signal reproducible
        np.testing.assert_array_equal(param.infoBits, param2.infoBits)
        np.testing.assert_allclose(sig, sig2, rtol=0, atol=1e-12)

        # the bits of each mode correspond to its symbols
        constSymb, px, _ = unitPowerConst(16, constType, param.pmf)
        for indCh in range(3):
            for indMode in range(2):
                symb = symbTx[:, indMode, indCh]
                if dec.interleaver is not None:
                    symb = symb.reshape(-1, 162)[:, np.argsort(dec.interleaver)].ravel()
                llrs = calcLLR(symb, 0.01, constSymb, grayBitMap(16), px)
                if param.probDist == "uniform":
                    bits = (llrs < 0).reshape(dec.nWords, -1).T
                    bitsRx = bits[: dec.k, :]
                else:
                    bits = demapPAS(llrs, dec) < 0
                    bitsRx = decodePAS(bits, dec)[0]
                np.testing.assert_array_equal(bits, param.codedBits[:, :, indMode, indCh])
                np.testing.assert_array_equal(bitsRx, param.infoBits[:, :, indMode, indCh])

        assert not np.array_equal(symbTx[:, 0, 0], symbTx[:, 1, 0])
        assert not np.array_equal(symbTx[:, 0, 0], symbTx[:, 0, 1])

    def test_invalid_coded_source_is_logged(self, caplog):
        config = dict(M=16, constType="psk", probDist="maxwell-boltzmann", codedSource=True)
        assert simpleWDMTx(wdmParams(**config)) is None
        assert "PAS is implemented for" in caplog.text


def test_firFilter_processes_the_columns_independently():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 6)) + 1j * rng.normal(size=(3000, 6))
    h = np.hanning(65)
    separate = np.stack([firFilter(h, x[:, k]) for k in range(6)], axis=1)
    np.testing.assert_array_equal(firFilter(h, x), separate)
