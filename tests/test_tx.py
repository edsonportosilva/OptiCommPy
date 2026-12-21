# -*- coding: utf-8 -*-
"""
Test functions in the optic.models.tx module.

"""

import numpy as np
import pytest

from optic.comm.metrics import calcTDECQ
from optic.comm.sources import ssprq
from optic.models.tx import pamTransmitter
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
