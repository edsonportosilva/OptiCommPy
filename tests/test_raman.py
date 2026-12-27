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
    calcStepNoise,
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

    def test_pump_power_calculation_does_not_modify_the_input(self):
        param = ramanParams()
        param.totalPumpPower = 1
        calcRamanPumpPower(5, param)

        assert param.totalPumpPower == 1

    def test_step_attenuation_is_the_slope_of_the_profile(self):
        z = np.arange(0, 80.5, 0.5)

        assert calcStepAttenuation(10.3, 10.0, z, -0.2 * z) == pytest.approx(0.2)

    @pytest.mark.parametrize("config", ["backward", "forward"])
    @pytest.mark.parametrize("hz", [0.17, 2.3])
    def test_step_noise_accumulates_to_the_noise_profile(self, config, hz):
        # regression test: the noise must be propagated with the net gain of
        # each step, including the Raman gain
        param = ramanParams(config)
        param.totalPumpPower = calcRamanPumpPower(14, param)
        Pz, Nase, zValues = ramanPowerProfile(param)

        N = 0
        z = np.append(np.arange(0, 80, hz), 80.0)
        for zCurrent, zNext in zip(z[:-1], z[1:]):
            alpha = calcStepAttenuation(zNext, zCurrent, zValues, Pz) / 4.342944819
            N = N * np.exp(-alpha * (zNext - zCurrent))
            N += calcStepNoise(zNext, zCurrent, zValues, Nase, alpha)

        assert N == pytest.approx(Nase[-1], rel=0.01)

    def test_noise_profile_converges_with_the_step_size(self):
        param = ramanParams()
        param.totalPumpPower = calcRamanPumpPower(14, param)
        coarse = ramanPowerProfile(param)[1][-1]
        param.step = 0.05

        assert coarse == pytest.approx(ramanPowerProfile(param)[1][-1], rel=0.005)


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

    @pytest.mark.parametrize("edfaGain", [None, 8])
    def test_raman_and_edfa_gains_compensate_the_losses(self, edfaGain):
        pytest.importorskip("cupy", reason="CuPy is not installed")
        from optic.models.modelsGPU import manakovSSFwRaman

        Ei = self.field()
        param = self.channel()
        param.ramanGain, param.edfaGain, param.extraLoss = 10, edfaGain, 2
        Eo = manakovSSFwRaman(Ei, param)

        assert signalPower(Eo) == pytest.approx(signalPower(Ei), rel=0.05)

    def test_dbp_inverts_the_propagation(self):
        pytest.importorskip("cupy", reason="CuPy is not installed")
        from optic.models.modelsGPU import manakovDBP, manakovSSF

        Ei = self.field()
        param = self.channel()
        param.amp, param.gamma, param.hz = "ideal", 1.3, 0.1
        Eo = manakovSSF(Ei, param)

        assert not np.allclose(Eo, Ei, atol=1e-2 * np.abs(Ei).max())
        assert np.allclose(manakovDBP(Eo, param), Ei, atol=1e-4 * np.abs(Ei).max())

    def test_raman_noise_matches_the_model_and_depends_on_the_seed(self):
        pytest.importorskip("cupy", reason="CuPy is not installed")
        from optic.models.modelsGPU import manakovSSFwRaman

        Ei = np.full((2**15, 2), 1e-12, dtype=complex)
        param = self.channel()
        param.Ltotal, param.amp, param.ramanGain = 80, None, 14
        param.Fc = 230e12
        Eo = manakovSSFwRaman(Ei, param)

        paramRaman = ramanParams()
        paramRaman.Fc = param.Fc
        paramRaman.totalPumpPower = calcRamanPumpPower(14, paramRaman)
        Nase = ramanPowerProfile(paramRaman)[1][-1]

        assert signalPower(Eo) / 2 == pytest.approx(Nase * param.Fs, rel=0.03)
        assert np.array_equal(Eo, manakovSSFwRaman(Ei, param))
        param.seed = 2
        assert not np.allclose(Eo, manakovSSFwRaman(Ei, param), atol=0)

    def test_seeded_noise_is_independent_between_polarizations_and_spans(self):
        pytest.importorskip("cupy", reason="CuPy is not installed")
        from optic.models.modelsGPU import manakovSSF

        Ei = np.full((2**15, 2), 1e-12, dtype=complex)
        param = self.channel()
        param.Ltotal, param.saveSpanN = 800, [1, 10]
        Eo = manakovSSF(Ei, param)
        x, y = Eo[:, 0], Eo[:, 1]
        corr = np.abs(np.vdot(x, y)) / (np.linalg.norm(x) * np.linalg.norm(y))

        assert corr < 0.05
        assert signalPower(Eo[:, 2:]) / signalPower(Eo[:, :2]) == pytest.approx(
            10, rel=0.05
        )
