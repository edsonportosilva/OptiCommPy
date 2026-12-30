# -*- coding: utf-8 -*-
"""
Test functions in the optic.models.channels module.

"""

import numpy as np
import pytest

from optic.dsp.core import (
    finddelay,
    firFilter,
    pulseShape,
    signalPower,
    upsample,
)
from optic.dsp.equalization import edc, manakovDBP
from optic.models.channels import awgn, linearFiberChannel, manakovSSF, ssfm
from optic.utils import parameters


def awgnParams(snrdB, seed=0, complexNoise=True):
    param = parameters()
    param.snr = snrdB
    param.Fs = 1
    param.B = 1
    param.seed = seed
    param.complexNoise = complexNoise

    return param


class TestAWGN:
    @pytest.mark.parametrize("snrdB", [5, 10, 20, 30])
    def test_output_snr_matches_the_requested_value(self, snrdB):
        # regression test: awgn() reads its configuration through
        # getattr(param, "snr", 20), so it must be given a parameters object
        rng = np.random.default_rng(0)
        sig = rng.normal(size=200000) + 1j * rng.normal(size=200000)

        noise = awgn(sig, awgnParams(snrdB)) - sig
        measured = 10 * np.log10(signalPower(sig) / signalPower(noise))

        assert measured == pytest.approx(snrdB, abs=0.1)

    def test_noise_power_scales_with_the_oversampling_ratio(self):
        rng = np.random.default_rng(1)
        sig = rng.normal(size=100000) + 1j * rng.normal(size=100000)

        param = awgnParams(20)
        param.Fs, param.B = 4, 1

        noise = awgn(sig, param) - sig
        expected = 4 * signalPower(sig) / 10 ** (20 / 10)

        assert signalPower(noise) == pytest.approx(expected, rel=0.02)

    def test_is_reproducible_with_a_fixed_seed(self):
        rng = np.random.default_rng(2)
        sig = rng.normal(size=1000) + 1j * rng.normal(size=1000)

        np.testing.assert_array_equal(
            awgn(sig, awgnParams(15, seed=3)), awgn(sig, awgnParams(15, seed=3))
        )

    def test_real_valued_noise_leaves_a_real_signal_real(self):
        rng = np.random.default_rng(4)
        sig = rng.normal(size=10000)

        out = awgn(sig, awgnParams(20, complexNoise=False))

        assert np.isrealobj(out) or np.allclose(np.imag(out), 0.0)


class TestLinearFiberChannel:
    @pytest.mark.parametrize("L, alpha", [(50, 0.2), (100, 0.2), (80, 0.25)])
    def test_attenuation_follows_the_fiber_loss_coefficient(self, L, alpha):
        rng = np.random.default_rng(5)
        sig = rng.normal(size=8192) + 1j * rng.normal(size=8192)

        param = parameters()
        param.L = L
        param.alpha = alpha
        param.D = 0  # isolate the loss from the dispersion
        param.Fs = 64e9

        out = linearFiberChannel(sig, param)
        lossdB = 10 * np.log10(signalPower(sig) / signalPower(out))

        assert lossdB == pytest.approx(alpha * L, rel=1e-6)

    def test_dispersion_is_energy_preserving(self):
        rng = np.random.default_rng(6)
        sig = rng.normal(size=8192) + 1j * rng.normal(size=8192)

        param = parameters()
        param.L = 200
        param.alpha = 0  # lossless, so only the dispersion acts
        param.D = 16
        param.Fs = 64e9

        assert signalPower(linearFiberChannel(sig, param)) == pytest.approx(
            signalPower(sig), rel=1e-9
        )

    @pytest.mark.parametrize("L", [100, 400])
    def test_chromatic_dispersion_is_undone_by_edc(self, L):
        SpS, Rs = 4, 32e9
        Fs = SpS * Rs

        rng = np.random.default_rng(7)
        symbols = rng.choice([-1 - 1j, -1 + 1j, 1 - 1j, 1 + 1j], size=8192)

        paramPulse = parameters()
        paramPulse.pulseType = "rrc"
        paramPulse.SpS = SpS
        paramPulse.nFilterTaps = 1024
        paramPulse.rollOff = 0.1
        sig = firFilter(pulseShape(paramPulse), upsample(symbols, SpS))

        paramCh = parameters()
        paramCh.L = L
        paramCh.alpha = 0
        paramCh.D = 16
        paramCh.Fc = 193.1e12
        paramCh.Fs = Fs

        paramEDC = parameters()
        paramEDC.L = L
        paramEDC.D = paramCh.D
        paramEDC.Fc = paramCh.Fc
        paramEDC.Fs = Fs
        paramEDC.Rs = Rs

        dispersed = linearFiberChannel(sig, paramCh)
        recovered = edc(dispersed, paramEDC)

        # realign before comparing: the block-wise FFT convolution used by edc()
        # currently leaves a residual delay of a few samples
        recovered = np.roll(recovered, finddelay(np.abs(sig), np.abs(recovered)))

        guard = 2000
        residual = signalPower(
            recovered[guard:-guard] - sig[guard:-guard]
        ) / signalPower(sig[guard:-guard])
        uncompensated = signalPower(
            dispersed[guard:-guard] - sig[guard:-guard]
        ) / signalPower(sig[guard:-guard])

        assert residual < 0.02
        assert residual < uncompensated / 100


class TestSSFM:
    def test_reduces_to_the_linear_channel_when_the_nonlinearity_is_off(self):
        rng = np.random.default_rng(8)
        sig = 1e-3 * (rng.normal(size=4096) + 1j * rng.normal(size=4096))

        paramSSFM = parameters()
        paramSSFM.Ltotal = 80
        paramSSFM.Lspan = 80
        paramSSFM.hz = 1
        paramSSFM.alpha = 0.2
        paramSSFM.D = 16
        paramSSFM.gamma = 0  # switch the Kerr nonlinearity off
        paramSSFM.Fc = 193.1e12
        paramSSFM.Fs = 64e9
        paramSSFM.amp = None
        paramSSFM.prgsBar = False

        paramLin = parameters()
        paramLin.L = paramSSFM.Ltotal
        paramLin.alpha = paramSSFM.alpha
        paramLin.D = paramSSFM.D
        paramLin.Fc = paramSSFM.Fc
        paramLin.Fs = paramSSFM.Fs

        np.testing.assert_allclose(
            ssfm(sig, paramSSFM), linearFiberChannel(sig, paramLin), atol=1e-12
        )

    def test_nonlinearity_broadens_the_signal_spectrum(self):
        # self-phase modulation generates new spectral components
        rng = np.random.default_rng(9)
        sig = rng.normal(size=4096) + 1j * rng.normal(size=4096)

        param = parameters()
        param.Ltotal = 80
        param.Lspan = 80
        param.hz = 1
        param.alpha = 0
        param.D = 0  # isolate the SPM from the dispersion
        param.Fc = 193.1e12
        param.Fs = 64e9
        param.amp = None
        param.prgsBar = False

        param.gamma = 0
        spectrumLinear = np.abs(np.fft.fft(ssfm(sig, param)))

        param.gamma = 1.3
        spectrumNonlinear = np.abs(np.fft.fft(ssfm(sig, param)))

        assert not np.allclose(spectrumLinear, spectrumNonlinear)

    def test_preserves_the_signal_power_without_loss_or_amplification(self):
        rng = np.random.default_rng(10)
        sig = rng.normal(size=4096) + 1j * rng.normal(size=4096)

        param = parameters()
        param.Ltotal = 80
        param.Lspan = 80
        param.hz = 1
        param.alpha = 0
        param.D = 16
        param.gamma = 1.3
        param.Fc = 193.1e12
        param.Fs = 64e9
        param.amp = None
        param.prgsBar = False

        assert signalPower(ssfm(sig, param)) == pytest.approx(
            signalPower(sig), rel=1e-9
        )


@pytest.mark.parametrize("nSpans", [1, 3])
def test_ssfmGPU_parameters_can_be_reused_with_another_distance(nSpans):
    pytest.importorskip("cupy", reason="CuPy is not installed")
    from optic.models.modelsGPU import ssfm as ssfmGPU

    rng = np.random.default_rng(0)
    Ei = 0.03 * (rng.normal(size=1024) + 1j * rng.normal(size=1024))
    param = parameters()
    param.Lspan, param.Ltotal, param.hz = 80, 160, 10
    param.Fs, param.amp, param.prgsBar = 64e9, "ideal", False
    ssfmGPU(Ei, param)
    param.Ltotal = 80 * nSpans

    np.testing.assert_allclose(ssfmGPU(Ei, param), ssfm(Ei, param), atol=1e-10)


def noiseOnlyLink(channel, nSpans, nModes):
    param = parameters()
    param.Lspan, param.Ltotal = 80, 80 * nSpans
    param.gamma, param.hz = 0, 40
    param.Fs = 64e9
    param.nlprMethod, param.prgsBar = False, False
    param.saveSpanN = [nSpans]
    param.seed = 1

    # negligible input, only the ASE noise of the EDFAs is left
    Ei = np.full((2**14, nModes), 1e-12, dtype=complex)

    return channel(Ei if nModes > 1 else Ei[:, 0], param)


@pytest.mark.parametrize("device", ["CPU", "GPU"])
def test_ssfm_does_not_lose_a_span_due_to_rounding_errors(device):
    channel = ssfm
    if device == "GPU":
        pytest.importorskip("cupy", reason="CuPy is not installed")
        from optic.models.modelsGPU import ssfm as channel

    Ei = np.full(1024, 1e-2, dtype=complex)
    param = manakovParams(Lspan=83.7, Ltotal=7 * 83.7, hz=83.7 / 2, amp=None)
    loss = -10 * np.log10(signalPower(channel(Ei, param)) / signalPower(Ei))
    assert loss == pytest.approx(7 * 83.7 * 0.2, abs=1e-6)


class TestSeededAmplifierNoise:
    # regression tests: the same noise realization used to be added to both
    # polarizations and to all spans when a seed was given
    @pytest.mark.parametrize("channel, nModes", [(ssfm, 1), (manakovSSF, 2)])
    def test_noise_power_grows_linearly_with_the_number_of_spans(self, channel, nModes):
        ratio = signalPower(noiseOnlyLink(channel, 10, nModes)) / signalPower(
            noiseOnlyLink(channel, 1, nModes)
        )
        assert ratio == pytest.approx(10, rel=0.05)

    def test_noise_is_independent_between_polarizations(self):
        x, y = noiseOnlyLink(manakovSSF, 1, 2).T
        corr = np.abs(np.vdot(x, y)) / (np.linalg.norm(x) * np.linalg.norm(y))
        assert corr < 0.05

    @pytest.mark.parametrize("channel, nModes", [(ssfm, 1), (manakovSSF, 2)])
    def test_is_reproducible_with_a_fixed_seed(self, channel, nModes):
        assert np.array_equal(
            noiseOnlyLink(channel, 3, nModes), noiseOnlyLink(channel, 3, nModes)
        )


def manakovParams(**kwargs):
    param = parameters()
    param.Ltotal, param.Lspan = 160, 80
    param.Fs = 64e9
    param.nlprMethod, param.hz = False, 2
    param.prgsBar, param.seed = False, 1

    for name, value in kwargs.items():
        setattr(param, name, value)

    return param


def randomField(nModes, power=2e-3):
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(2048, nModes)) + 1j * rng.normal(size=(2048, nModes))

    return sig * np.sqrt(power / signalPower(sig))


def manakovModels(device):
    if device == "GPU":
        pytest.importorskip("cupy", reason="CuPy is not installed")
        from optic.models.modelsGPU import manakovDBP as dbp
        from optic.models.modelsGPU import manakovSSF as ssf

        return ssf, dbp

    return manakovSSF, manakovDBP


@pytest.mark.parametrize("device", ["CPU", "GPU"])
class TestManakovModels:
    @pytest.mark.parametrize("amp", ["edfa", "ideal"])
    @pytest.mark.parametrize("extraLoss", [0, 4])
    def test_default_gain_compensates_the_span_loss(self, device, amp, extraLoss):
        ssf, _ = manakovModels(device)
        Ei = randomField(2)
        Eo = ssf(Ei, manakovParams(amp=amp, extraLoss=extraLoss))

        assert signalPower(Eo) == pytest.approx(signalPower(Ei), rel=0.02)

    def test_net_gain_follows_edfaGain_and_extraLoss(self, device):
        ssf, _ = manakovModels(device)
        Ei = randomField(2)
        Eo = ssf(Ei, manakovParams(edfaGain=18, extraLoss=1))

        # 2 spans with net gain of 18 - 16 - 1 = 1 dB
        gain = 10 * np.log10(signalPower(Eo) / signalPower(Ei))
        assert gain == pytest.approx(2, abs=0.1)

    def test_extra_loss_is_not_compensated_without_amplifier(self, device):
        ssf, _ = manakovModels(device)
        Ei = randomField(2)
        Eo = ssf(Ei, manakovParams(amp=None, extraLoss=3))

        gain = 10 * np.log10(signalPower(Eo) / signalPower(Ei))
        assert gain == pytest.approx(-2 * (16 + 3), abs=1e-6)

    @pytest.mark.parametrize("model", ["SSF", "DBP"])
    def test_spans_of_parallel_signals_are_saved(self, device, model):
        # regression test: saving more than one pair of polarizations failed
        channel = dict(zip(["SSF", "DBP"], manakovModels(device)))[model]
        Ei = randomField(4)
        Eo = channel(Ei, manakovParams(amp="ideal", saveSpanN=[1, 2]))
        assert Eo.shape == (len(Ei), 8)

        # each pair of polarizations propagates independently of the others
        for pair in range(2):
            cols = [2 * pair, 2 * pair + 1]
            ref = channel(Ei[:, cols], manakovParams(amp="ideal", saveSpanN=[1, 2]))
            assert np.allclose(Eo[:, cols], ref[:, :2], atol=1e-6 * np.abs(Ei).max())
            assert np.allclose(
                Eo[:, [4 + c for c in cols]], ref[:, 2:], atol=1e-6 * np.abs(Ei).max()
            )

    @pytest.mark.parametrize("model", ["SSF", "DBP"])
    def test_no_span_is_lost_due_to_rounding_errors(self, device, model):
        channel = dict(zip(["SSF", "DBP"], manakovModels(device)))[model]
        Ei = randomField(2)
        # 7 spans, with lengths whose ratio is rounded to less than 7 by / or by //
        for Lspan, Ltotal in [(83.7, 7 * 83.7), (0.1, 0.7)]:
            assert Ltotal // Lspan < 7
            link = {"Lspan": Lspan, "hz": Lspan / 2, "amp": "ideal"}
            Eo = channel(Ei, manakovParams(Ltotal=Ltotal, **link))
            ref = channel(Ei, manakovParams(Ltotal=7.5 * Lspan, saveSpanN=[7], **link))
            assert np.any(Eo)
            assert np.array_equal(Eo, ref)

    @pytest.mark.parametrize("model", ["SSF", "DBP"])
    @pytest.mark.parametrize("nSpans", [1, 3])
    def test_parameters_can_be_reused_with_another_distance(self, device, model, nSpans):
        # regression test: the index of the last span of the first call was stored in the
        # parameters, and the output of a shorter link was null
        channel = dict(zip(["SSF", "DBP"], manakovModels(device)))[model]
        Ei = randomField(2)
        param = manakovParams(Ltotal=160, amp="ideal")
        channel(Ei, param)
        param.Ltotal = 80 * nSpans
        Eo = channel(Ei, param)

        assert np.any(Eo)
        assert np.array_equal(Eo, channel(Ei, manakovParams(Ltotal=80 * nSpans, amp="ideal")))

    def test_dbp_inverts_the_propagation(self, device):
        ssf, dbp = manakovModels(device)
        Ei = randomField(2)
        Eo = ssf(Ei, manakovParams(amp="ideal", hz=0.2))

        assert not np.allclose(Eo, Ei, atol=1e-2 * np.abs(Ei).max())
        assert np.allclose(
            dbp(Eo, manakovParams(amp="ideal", hz=0.2)), Ei, atol=1e-4 * np.abs(Ei).max()
        )


@pytest.mark.parametrize("device", ["CPU", "GPU"])
@pytest.mark.parametrize("model", ["SSF", "DBP"])
def test_adaptive_step_without_nonlinearity(device, model):
    # regression test: the adaptive step-size was divided by zero with gamma = 0
    channel = dict(zip(["SSF", "DBP"], manakovModels(device)))[model]
    Ei = randomField(2)
    adaptive = channel(Ei, manakovParams(amp="ideal", gamma=0, nlprMethod=True))
    fixed = channel(Ei, manakovParams(amp="ideal", gamma=0, nlprMethod=False))

    # the linear propagation does not depend on the step-size
    assert np.allclose(adaptive, fixed, atol=1e-6 * np.abs(Ei).max())
    assert not np.allclose(adaptive, Ei, atol=1e-2 * np.abs(Ei).max())


def test_cpu_and_gpu_manakov_models_agree():
    Ei = randomField(4)
    kwargs = {"amp": "ideal", "nlprMethod": True, "extraLoss": 2}
    cpu, gpu = (manakovModels(d)[0](Ei, manakovParams(**kwargs)) for d in ("CPU", "GPU"))

    assert np.allclose(cpu, gpu, atol=1e-9 * np.abs(cpu).max())
