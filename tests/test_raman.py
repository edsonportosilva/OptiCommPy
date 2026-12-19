# -*- coding: utf-8 -*-
"""
Test the models of distributed Raman amplification and lumped extra losses.

"""

import numpy as np
import pytest

from optic.dsp.core import signalPower
from optic.models.raman import (
    calcRamanPumpPower,
    calcStepAttenuation,
    ramanPowerProfile,
)
from optic.utils import parameters


def ramanParams(config="backward"):
    param = parameters()
    param.L = 80
    param.alphaSignal = 0.2
    param.alphaPump = 0.3
    param.gr = 0.6
    param.step = 0.5
    param.Pin = 0
    param.config = config
    param.ratio = 0.5

    return param


class TestRamanPowerProfile:
    def test_negligible_pump_gives_fiber_loss_and_no_noise(self):
        param = ramanParams()
        param.totalPumpPower = -100
        Pz, Nase, z = ramanPowerProfile(param)

        assert z[-1] == pytest.approx(80)
        assert np.allclose(Pz, -0.2 * z, atol=1e-6)
        assert np.all(Nase < 1e-28)

    @pytest.mark.parametrize("config", ["backward", "forward", "bidirectional"])
    @pytest.mark.parametrize("gain", [5, 10])
    def test_pump_power_achieves_the_requested_gain(self, config, gain):
        param = ramanParams(config)
        param.totalPumpPower = calcRamanPumpPower(gain, param)
        Pz, Nase, _ = ramanPowerProfile(param)

        assert Pz[-1] - (Pz[0] - 0.2 * 80) == pytest.approx(gain, abs=0.05)
        assert Nase[-1] > 0

    def test_step_attenuation_is_the_slope_of_the_profile(self):
        z = np.arange(0, 80.5, 0.5)

        assert calcStepAttenuation(10.3, 10.0, z, -0.2 * z) == pytest.approx(0.2)


class TestGPUChannel:
    @staticmethod
    def channel():
        param = parameters()
        param.Ltotal, param.Lspan = 160, 80
        param.alpha, param.gamma = 0.2, 1e-9
        param.Fs = 64e9
        param.nlprMethod, param.hz = False, 1.0
        param.prgsBar, param.seed = False, 1

        return param

    @staticmethod
    def field():
        rng = np.random.default_rng(0)
        sig = rng.normal(size=(4096, 2)) + 1j * rng.normal(size=(4096, 2))

        return sig * np.sqrt(1e-3 / signalPower(sig))

    @pytest.mark.parametrize("extraLoss", [0, 4])
    def test_default_edfa_gain_compensates_the_span_loss(self, extraLoss):
        pytest.importorskip("cupy", reason="CuPy is not installed")
        from optic.models.modelsGPU import manakovSSF

        Ei = self.field()
        param = self.channel()
        param.extraLoss = extraLoss
        Eo = manakovSSF(Ei, param)

        assert signalPower(Eo) == pytest.approx(signalPower(Ei), rel=0.02)

    def test_raman_and_edfa_gains_compensate_the_losses(self):
        pytest.importorskip("cupy", reason="CuPy is not installed")
        from optic.models.modelsGPU import manakovSSFwRaman

        Ei = self.field()
        param = self.channel()
        param.ramanGain, param.edfaGain, param.extraLoss = 10, 8, 2
        Eo = manakovSSFwRaman(Ei, param)

        assert signalPower(Eo) == pytest.approx(signalPower(Ei), rel=0.05)
