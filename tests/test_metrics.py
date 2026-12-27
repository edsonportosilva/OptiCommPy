# -*- coding: utf-8 -*-
"""
Test functions in the optic.comm.metrics module.

"""

import numpy as np
import pytest
import scipy.constants as const
from scipy.special import erfcinv

from optic.comm import metrics
from optic.comm.metrics import (
    Qfunc,
    calcEVM,
    calcLinOSNR,
    calcLLR,
    _tdecqEyeClosure,
    _tdecqMMSEtaps,
    _tdecqNoiseEnhancement,
    _tdecqOuterOMA,
    calcOSNRfromPSD,
    calcTDECQ,
    fastBERcalc,
    EGNmodelNyquistWDM,
    GNmodelNyquistWDM,
    GNmodelOSNR,
    monteCarloGMI,
    monteCarloMI,
    theoryBER,
    theoryMI,
)
from optic.comm.modulation import grayMapping, modulateGray
from optic.dsp.core import firFilter, lowPassFIR, pnorm
from optic.models.channels import awgn
from optic.utils import dec2bitarray, parameters


def awgnSymbols(M, snrdB, nSymbols=100000, constType="qam", seed=0):
    """Generate a reference symbol sequence and its noisy version."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, int(np.log2(M)) * nSymbols)
    symbTx = pnorm(modulateGray(bits, M, constType))

    param = parameters()
    param.snr = snrdB
    param.Fs = 1
    param.B = 1
    param.seed = seed

    return symbTx, awgn(symbTx, param)


class TestFastBERcalc:
    @pytest.mark.parametrize("M", [4, 16, 64])
    def test_noiseless_transmission_gives_no_errors(self, M):
        symbTx, _ = awgnSymbols(M, snrdB=40, nSymbols=10000)

        with np.errstate(divide="ignore"):
            BER, SER, SNR = fastBERcalc(symbTx, symbTx, M, "qam")

        assert BER[0] == 0.0
        assert SER[0] == 0.0
        assert SNR[0] > 100  # infinite up to floating-point round-off

    @pytest.mark.parametrize(
        "M, EbN0dB", [(4, 6), (16, 10), (64, 14)]
    )
    def test_measured_ber_follows_the_theoretical_curve(self, M, EbN0dB):
        # awgn() reads its configuration from a parameters object; passing a
        # bare float silently falls back to the default 20 dB SNR
        snrdB = EbN0dB + 10 * np.log10(np.log2(M))
        symbTx, symbRx = awgnSymbols(M, snrdB, nSymbols=100000, seed=M)

        BER = fastBERcalc(symbRx, symbTx, M, "qam")[0][0]

        assert BER == pytest.approx(theoryBER(M, EbN0dB, "qam"), rel=0.2)

    @pytest.mark.parametrize("M", [4, 16])
    def test_ber_decreases_monotonically_with_the_snr(self, M):
        BER = [
            fastBERcalc(*reversed(awgnSymbols(M, snrdB, 50000, seed=1)), M, "qam")[0][0]
            for snrdB in [8, 11, 14, 17]
        ]

        assert np.all(np.diff(BER) <= 0)

    @pytest.mark.parametrize("snrdB", [10, 15, 20])
    def test_estimated_snr_matches_the_channel_snr(self, snrdB):
        # the estimate carries a small positive bias at low SNR, since the
        # received symbols are power-normalized and phase-corrected first
        symbTx, symbRx = awgnSymbols(16, snrdB, nSymbols=100000, seed=7)

        SNR = fastBERcalc(symbRx, symbTx, 16, "qam")[2][0]

        assert SNR == pytest.approx(snrdB, abs=0.5)


class TestTheoryBER:
    @pytest.mark.parametrize("constType", ["qam", "psk", "pam"])
    @pytest.mark.parametrize("M", [4, 16])
    def test_theoretical_ber_decreases_with_the_snr_per_bit(self, M, constType):
        BER = [theoryBER(M, EbN0dB, constType) for EbN0dB in range(2, 16, 2)]

        assert np.all(np.diff(BER) < 0)
        assert np.all(np.array(BER) >= 0)

    def test_higher_order_qam_needs_more_energy_per_bit(self):
        assert theoryBER(4, 10, "qam") < theoryBER(16, 10, "qam")
        assert theoryBER(16, 10, "qam") < theoryBER(64, 10, "qam")

    @pytest.mark.parametrize("EbN0dB", [2, 6])
    def test_bpsk_matches_qfunc_for_scalar_snr(self, EbN0dB):
        expected = Qfunc(np.sqrt(2 * 10 ** (EbN0dB / 10)))

        assert theoryBER(2, EbN0dB, "psk") == pytest.approx(
            expected, rel=1e-12, abs=0
        )

    def test_bpsk_matches_qfunc_for_array_snr(self):
        EbN0dB = np.array([2, 6])
        expected = Qfunc(np.sqrt(2 * 10 ** (EbN0dB / 10)))

        np.testing.assert_allclose(
            theoryBER(2, EbN0dB, "psk"), expected, rtol=1e-12, atol=0
        )


class TestQfunc:
    def test_reference_values(self):
        assert Qfunc(0) == pytest.approx(0.5)
        assert Qfunc(1) == pytest.approx(0.158655, abs=1e-6)
        assert Qfunc(3) == pytest.approx(1.349898e-3, rel=1e-5)
        assert Qfunc(10) == pytest.approx(7.61985302416047e-24, rel=1e-12, abs=0)

    def test_is_symmetric_about_zero(self):
        for x in [0.5, 1.0, 2.0, 4.0]:
            assert Qfunc(x) + Qfunc(-x) == pytest.approx(1.0)


class TestCalcEVM:
    def test_evm_of_a_perfect_signal_is_zero(self):
        symbTx, _ = awgnSymbols(16, snrdB=40, nSymbols=10000)

        np.testing.assert_allclose(calcEVM(symbTx, 16, "qam", symbTx), 0.0, atol=1e-12)

    @pytest.mark.parametrize("snrdB", [15, 20, 25])
    def test_evm_tracks_the_error_to_signal_power_ratio(self, snrdB):
        # calcEVM returns mean(|error|^2)/mean(|reference|^2), i.e. the squared
        # error vector magnitude, which equals 1/SNR for an AWGN channel
        symbTx, symbRx = awgnSymbols(16, snrdB, nSymbols=100000, seed=3)

        EVM = calcEVM(symbRx, 16, "qam", symbTx)[0]

        assert EVM == pytest.approx(10 ** (-snrdB / 10), rel=0.1)


class TestInformationRates:
    @pytest.mark.parametrize("M", [4, 16])
    def test_gmi_approaches_the_number_of_bits_per_symbol_at_high_snr(self, M):
        symbTx, symbRx = awgnSymbols(M, snrdB=30, nSymbols=50000, seed=5)

        GMI, NGMI = monteCarloGMI(symbRx, symbTx, M, "qam")

        assert GMI[0] == pytest.approx(np.log2(M), rel=1e-3)
        assert NGMI[0] == pytest.approx(1.0, rel=1e-3)

    @pytest.mark.parametrize("M", [4, 16])
    def test_gmi_and_mi_agree_for_gray_mapped_constellations(self, M):
        symbTx, symbRx = awgnSymbols(M, snrdB=18, nSymbols=50000, seed=6)

        GMI = monteCarloGMI(symbRx, symbTx, M, "qam")[0][0]
        MI = monteCarloMI(symbRx, symbTx, M, "qam")[0]

        assert GMI == pytest.approx(MI, abs=0.1)

    @pytest.mark.parametrize("M", [4, 16])
    def test_information_rates_increase_with_the_snr(self, M):
        GMI = [
            monteCarloGMI(*reversed(awgnSymbols(M, snrdB, 20000, seed=8)), M, "qam")[0][
                0
            ]
            for snrdB in [5, 10, 15, 20]
        ]

        assert np.all(np.diff(GMI) > 0)


    @pytest.mark.parametrize("metric", [monteCarloGMI, monteCarloMI])
    def test_the_symbols_are_not_modified(self, metric):
        symbTx, symbRx = awgnSymbols(16, snrdB=15, nSymbols=1000)
        symbTx, symbRx = 2 * symbTx.reshape(-1, 1), 3 * symbRx.reshape(-1, 1)
        tx, rx = symbTx.copy(), symbRx.copy()
        metric(symbRx, symbTx, 16, "qam")
        assert np.array_equal(symbTx, tx) and np.array_equal(symbRx, rx)

    def test_mi_accepts_probabilities_in_single_precision(self):
        symbTx, symbRx = awgnSymbols(16, snrdB=15, nSymbols=1000)
        px = np.ones(16, dtype=np.float32) / 16
        MI = monteCarloMI(symbRx, symbTx, 16, "qam", px)
        assert MI == pytest.approx(monteCarloMI(symbRx, symbTx, 16, "qam"))


    @pytest.mark.parametrize("uniform", [True, False])
    def test_theoretical_mi_does_not_depend_on_the_symmetry_option(self, uniform):
        # regression test: 5+5j and 7+1j have the same magnitude, but are not equivalent
        M = 64 if uniform else 16
        pX = np.ones(M) if uniform else 1.0 + np.arange(M)
        pX = pX / np.sum(pX)
        MI = [
            theoryMI(M, "qam", 10, pX, symmetry=symmetry, lim=4, tol=1e-5)
            for symmetry in (True, False)
        ]
        assert MI[0] == pytest.approx(MI[1], abs=1e-3)


class TestCalcLLR:
    def test_llr_sign_follows_the_log_p0_over_p1_convention(self):
        M = 4
        const = grayMapping(M, "qam").flatten()
        bitMap = dec2bitarray(np.arange(M), int(np.log2(M)))
        px = np.ones(M) / M

        for indSymb in range(M):
            llr = calcLLR(np.array([const[indSymb]]), 0.01, const, bitMap, px)

            # a positive LLR means the bit is more likely to be 0
            np.testing.assert_array_equal(llr < 0, bitMap[indSymb].astype(bool))

    def test_llr_magnitude_grows_as_the_noise_decreases(self):
        M = 4
        const = grayMapping(M, "qam").flatten()
        bitMap = dec2bitarray(np.arange(M), int(np.log2(M)))
        px = np.ones(M) / M

        reliability = [
            np.mean(np.abs(calcLLR(const[:1], sigma2, const, bitMap, px)))
            for sigma2 in [1.0, 0.5, 0.1, 0.01]
        ]

        assert np.all(np.diff(reliability) > 0)

    @pytest.mark.parametrize("maxLog", [False, True])
    def test_llrs_follow_the_definition(self, maxLog):
        rng = np.random.default_rng(6)
        M, sigma2 = 16, 2.0
        const = grayMapping(M, "qam").astype(complex)
        bitMap = dec2bitarray(np.arange(M), 4).reshape(-1, 4)
        px = np.exp(-0.1 * np.abs(const) ** 2)
        px = px / np.sum(px)
        rx = const[rng.integers(0, M, 200)] + rng.normal(size=200)

        # sum (or maximum) of the probabilities of the symbols with each bit equal to 0 and 1
        prob = np.exp(-np.abs(rx[:, None] - const) ** 2 / sigma2) * px
        combine = np.max if maxLog else np.sum
        expected = [
            np.log(combine(prob[:, bit == 0], axis=1) / combine(prob[:, bit == 1], axis=1))
            for bit in bitMap.T
        ]

        np.testing.assert_allclose(
            calcLLR(rx, sigma2, const, bitMap, px, maxLog), np.array(expected).T.ravel(), atol=1e-6
        )


def pam4OpticalField(nSymbols=8192, SpS=8, Rs=53.125e9, bw=None, noise=0.0, seed=0):
    """Generate an optical 4-PAM field and its symbols, with optional Tx bandwidth limitation and noise."""
    rng = np.random.default_rng(seed)
    symb = rng.integers(0, 4, nSymbols)
    x = np.repeat(symb, SpS) / 3
    if bw is not None:
        x = firFilter(lowPassFIR(bw * Rs, SpS * Rs, 8 * SpS + 1, typeF="gauss"), x)
    Pmin = 10 ** (-6 / 10)  # extinction ratio of 6 dB
    P = Pmin + (1 - Pmin) * x + noise * rng.normal(size=x.size)
    return np.sqrt(np.clip(P, 0, None)), 2.0 * symb - 3


def opticalFieldFromSymbols(symb, SpS=8):
    """Ideal optical field (6 dB extinction ratio) of a sequence of 4-PAM symbols in {-3, -1, 1, 3}."""
    Pmin = 10 ** (-6 / 10)
    P = Pmin + (1 - Pmin) * np.repeat((np.asarray(symb) + 3) / 6, SpS)
    return np.sqrt(P)


def tdecqParams(SpS=8, opticalInput=True):
    param = parameters()
    param.SpS = SpS
    param.Rs = 53.125e9
    param.opticalInput = opticalInput
    return param


def eyeClosureArgs(eye, labels, sigmaMin=1e-4, sigmaMax=0.5, targetSER=4.8e-4):
    """Arguments of _tdecqEyeClosure for a unit-power 4-PAM eye (identity equalizer)."""
    Qt = np.sqrt(2) * erfcinv(2 * (2 / 3) * targetSER)
    return (eye, labels, 6 / np.sqrt(5), 1.0, Qt, targetSER, 25, 3.2, sigmaMin, sigmaMax)


def noisyEye(nSymbols=4000, nSamples=5, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, nSymbols)
    levels = np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(5)
    return levels[labels][:, None] + noise * rng.normal(size=(nSymbols, nSamples)), labels


class TestCalcTDECQ:
    def test_ideal_eye_has_tdecq_close_to_zero(self):
        field, symb = pam4OpticalField()
        TDECQ, heq, Ceq, sigRxEQ = calcTDECQ(field, symb, tdecqParams())
        # residual ISI of the reference receiver (Bessel-Thomson filter at Rs/2)
        assert 0 <= TDECQ < 0.5
        assert np.isclose(np.sum(heq), 1)
        assert len(heq) == 5
        assert sigRxEQ.shape == field.shape

    def test_tdecq_increases_as_the_bandwidth_decreases(self):
        tdecq = [
            calcTDECQ(*pam4OpticalField(bw=bw), tdecqParams())[0] for bw in [0.5, 0.35, 0.25]
        ]
        assert np.all(np.diff(tdecq) > 0)

    def test_tdecq_increases_with_noise(self):
        clean = calcTDECQ(*pam4OpticalField(bw=0.35), tdecqParams())[0]
        noisy = calcTDECQ(*pam4OpticalField(bw=0.35, noise=0.03), tdecqParams())[0]
        assert noisy > clean + 0.3

    def test_samples_outside_the_histogram_window_are_not_dropped(self):
        # 1% of the level-0 symbols displaced by one level spacing: a SER of 2.5e-3,
        # above the target SER, from samples outside the histogram window of level 0
        field, symb = pam4OpticalField(nSymbols=2**14)
        P = np.abs(field).reshape(-1, 8) ** 2
        lvl0 = np.flatnonzero(symb == -3)
        displaced = np.random.default_rng(1).choice(lvl0, lvl0.size // 100, replace=False)
        P[displaced] += (P.max() - P.min()) / 3

        param = tdecqParams(opticalInput=False)
        clean = calcTDECQ(np.abs(field) ** 2, symb, param)[0]
        closed = calcTDECQ(P.ravel(), symb, param)[0]
        assert 0 <= clean < 0.5
        assert closed > 10

    def test_optical_and_photodetected_inputs_agree(self):
        field, symb = pam4OpticalField(bw=0.35)
        optical = calcTDECQ(field, symb, tdecqParams())[0]
        electrical = calcTDECQ(np.abs(field) ** 2, symb, tdecqParams(opticalInput=False))[0]
        assert np.isclose(optical, electrical)

    def test_reference_as_symbols_or_waveform_gives_the_same_result(self):
        field, symb = pam4OpticalField(bw=0.35)
        fromSymbols = calcTDECQ(field, symb, tdecqParams())[0]
        fromWaveform = calcTDECQ(field, np.repeat(symb, 8), tdecqParams())[0]
        assert np.isclose(fromSymbols, fromWaveform)

    def test_is_insensitive_to_a_time_shift_of_the_received_signal(self):
        field, symb = pam4OpticalField(bw=0.35)
        reference = calcTDECQ(field, symb, tdecqParams())[0]
        shifted = calcTDECQ(np.roll(field, 1237), symb, tdecqParams())[0]
        assert np.isclose(reference, shifted, atol=0.05)

    @pytest.mark.parametrize("nRot", [1500, 4000])
    def test_is_invariant_to_a_cyclic_rotation_of_the_captured_pattern(self, nRot):
        # rotations larger than discard (1000 symbols) bring the capture boundary
        # into the analyzed interval after the alignment of the pattern
        field, symb = pam4OpticalField(bw=0.35)
        reference = calcTDECQ(field, symb, tdecqParams())[0]
        rotated = calcTDECQ(np.roll(field, nRot * 8), symb, tdecqParams())[0]
        assert np.isclose(reference, rotated, atol=1e-6)

    def test_more_equalizer_taps_do_not_increase_tdecq(self):
        field, symb = pam4OpticalField(bw=0.3)
        param = tdecqParams()
        param.nTaps = 5
        TDECQ5 = calcTDECQ(field, symb, param)[0]
        param.nTaps = 15
        TDECQ15, heq15, _, _ = calcTDECQ(field, symb, param)
        assert len(heq15) == 15
        assert TDECQ15 <= TDECQ5 + 0.05

    def test_reference_of_wrong_length_is_logged(self, caplog):
        field, symb = pam4OpticalField(nSymbols=2048)
        assert calcTDECQ(field, symb[:1000], tdecqParams()) is None
        assert "sigTx must be" in caplog.text

    def test_identity_equalizer_has_unit_noise_enhancement(self):
        SpS, Rs = 8, 53.125e9
        hBT = lowPassFIR(0.5 * Rs, SpS * Rs, 16 * SpS + 1, typeF="bessel", order=4)
        identity = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
        assert _tdecqNoiseEnhancement(identity, Rs, hBT, SpS * Rs) == pytest.approx(1.0)
        assert _tdecqNoiseEnhancement(identity, Rs) == pytest.approx(1.0)
        # a peaking equalizer enhances the noise
        assert _tdecqNoiseEnhancement(np.array([0.0, -0.2, 1.4, -0.2, 0.0]), Rs, hBT, SpS * Rs) > 1

    def test_reference_without_both_outer_transitions_is_logged(self, caplog):
        symb = np.tile([-3, -1, 1, 3], 2048)  # no transition from the lowest to the highest level
        assert calcTDECQ(opticalFieldFromSymbols(symb), symb, tdecqParams()) is None
        assert "transitions" in caplog.text

    def test_levels_with_unequal_probabilities_are_labeled_correctly(self):
        # 49% of the symbols on each inner level and 1% on each outer level
        rng = np.random.default_rng(0)
        symb = rng.choice([-3, -1, 1, 3], 8192, p=[0.01, 0.49, 0.49, 0.01])
        # transitions between the outer levels and runs of 6 lowest / 7 highest levels (outer OMA)
        symb[4000:4019] = [-3] * 6 + [3] * 7 + [-3] * 6
        TDECQ = calcTDECQ(opticalFieldFromSymbols(symb), symb, tdecqParams())[0]
        assert np.isfinite(TDECQ)
        assert 0 <= TDECQ < 0.5

    def test_cyclic_alignment_does_not_lock_to_a_negated_pattern(self):
        # second half of the pattern negates the first half; the capture starts at the second half
        half = np.random.default_rng(2).choice([-3, -1, 1, 3], 2048)
        symb = np.concatenate([half, -half])
        field = opticalFieldFromSymbols(np.roll(symb, 2048))
        reference = calcTDECQ(opticalFieldFromSymbols(symb), symb, tdecqParams())[0]
        rotated = calcTDECQ(field, symb, tdecqParams())[0]
        assert 0 <= reference < 0.5
        assert rotated == pytest.approx(reference, abs=0.05)

    def test_level_occurring_only_in_the_discarded_ends_is_logged(self, caplog):
        rng = np.random.default_rng(3)
        symb = rng.choice([-1, 1, 3], 8192)
        symb[100:120] = [-3] * 6 + [3] * 7 + [-3] * 7  # lowest level only within discard
        assert calcTDECQ(opticalFieldFromSymbols(symb), symb, tdecqParams()) is None
        assert "analyzed interval" in caplog.text

    def test_outer_oma_is_measured_on_the_settled_outer_levels(self):
        # outer levels reach -/+3 only in long runs; isolated outer symbols are compressed by ISI
        labels = np.array([0] * 6 + [3] * 7 + [1, 0, 2, 3, 1, 0, 3, 2] * 10)
        W = np.repeat(np.array([-3.0, -1.0, 1.0, 3.0])[labels][:, None], 100, axis=1)
        W[13:] *= 0.8
        OMA, exact = _tdecqOuterOMA(W, labels)
        assert exact
        assert OMA == pytest.approx(6.0)

    def test_outer_oma_uses_the_longest_runs_if_the_prescribed_ones_are_missing(self):
        labels = np.array([0, 0, 3, 3, 3] + [1, 0, 2, 3] * 10)
        W = np.repeat(np.array([-3.0, -1.0, 1.0, 3.0])[labels][:, None], 100, axis=1)
        W[5:] *= 0.8
        OMA, exact = _tdecqOuterOMA(W, labels)
        assert not exact
        # the 2-UI window spans the whole run of 2 symbols, so the boundary samples of
        # the neighboring symbols contribute with half a sample
        assert OMA == pytest.approx(6.0, abs=0.02)

    @pytest.mark.parametrize("nPhases", [100, 16, 7])
    def test_outer_oma_window_is_centered_in_the_runs(self, nPhases):
        # the highest level is still settling (linear ramp) along its run of 7 symbols:
        # the central 2 UI [2.5, 4.5) of the run average to the value at 3.5 UI
        labels = np.array([1, 2] + [0] * 6 + [1, 2] + [3] * 7 + [1, 2])
        t = np.arange(labels.size * nPhases) / nPhases  # sample instants (UI)
        W = np.array([-3.0, -1.0, 1.0, 3.0])[labels].repeat(nPhases)
        start = 10  # first UI of the run of the highest level
        inRun = (t >= start) & (t < start + 7)
        W[inRun] = 2 + 0.2 * (t[inRun] - start)  # P3(t) = 2 + 0.2 t
        OMA, exact = _tdecqOuterOMA(W.reshape(-1, nPhases), labels)
        assert exact
        assert OMA == pytest.approx((2 + 0.2 * 3.5) - (-3.0), abs=1e-9)

    def test_warns_if_the_pattern_has_no_long_outer_runs(self, caplog):
        symb = np.tile([-3, 3, -1, 1, 3, -3, 1, -1], 1024)
        with caplog.at_level("WARNING"):
            calcTDECQ(opticalFieldFromSymbols(symb), symb, tdecqParams())
        assert "longest runs" in caplog.text

    def test_eye_closure_does_not_depend_on_the_initial_search_interval(self):
        eye, labels = noisyEye()
        ref = _tdecqEyeClosure(*eyeClosureArgs(eye, labels))
        assert np.isfinite(ref)
        for sigmaMin, sigmaMax in [(0.3, 0.31), (1e-9, 1e-8), (5.0, 10.0)]:
            args = eyeClosureArgs(eye, labels, sigmaMin, sigmaMax)
            assert _tdecqEyeClosure(*args) == pytest.approx(ref, abs=1e-9)

    def test_eye_closure_is_infinite_if_the_error_floor_exceeds_the_target(self):
        # 10% of the symbols of level 1 are received on level 3: SER floor = 0.1/4
        eye, labels = noisyEye()
        wrong = (labels == 1) & (np.arange(labels.size) % 10 == 0)
        eye[wrong] = 3 / np.sqrt(5)
        assert _tdecqEyeClosure(*eyeClosureArgs(eye, labels)) == np.inf

    @pytest.mark.parametrize("OMA", [0.0, -1e-17, -0.5])
    def test_eye_closure_is_infinite_without_a_positive_outer_oma(self, OMA):
        eye, labels = noisyEye()
        args = list(eyeClosureArgs(eye, labels))
        args[2] = OMA
        assert _tdecqEyeClosure(*args) == np.inf

    def test_eye_closure_memory_does_not_grow_with_outlier_excursion(self):
        # a single sample 1e9 OMAs away would need ~1e10 dense bins
        eye, labels = noisyEye()
        eye[0, 0] += 1e9
        TDECQ = _tdecqEyeClosure(*eyeClosureArgs(eye, labels))
        assert TDECQ > 0  # finite or inf (the outlier also shifts the mean of its level)

    def test_far_outliers_keep_their_probability_mass(self):
        # 1% of the samples of each level are moved 20 OMAs away: SER floor = 0.01 > target
        eye, labels = noisyEye(nSamples=1)
        eye[::100, 0] += 20 * 6 / np.sqrt(5)
        assert _tdecqEyeClosure(*eyeClosureArgs(eye, labels)) == np.inf

    def test_mmse_taps_with_singular_correlation(self):
        x = np.tile([1.0, -1.0], 500)
        heq = _tdecqMMSEtaps(x, np.random.default_rng(0).normal(size=1000), 5, 0.0)
        assert np.all(np.isfinite(heq))

    def test_closed_eye_gives_infinite_tdecq(self, caplog):
        # the received signal alternates between two levels, regardless of the symbols
        symb = np.random.default_rng(1).integers(0, 4, 8192) * 2 - 3.0
        sigRx = np.sqrt(0.5 + 0.4 * np.repeat(np.tile([1.0, -1.0], 4096), 8))
        with caplog.at_level("WARNING"):
            TDECQ, heq, Ceq, _ = calcTDECQ(sigRx, symb, tdecqParams())
        assert TDECQ == np.inf
        assert heq.shape == (5,)
        assert "cannot be attained" in caplog.text

    @pytest.mark.parametrize("targetSER", [0.0, 0.75, 1.0])
    def test_invalid_target_ser_is_logged(self, targetSER, caplog):
        sigTx, symb = pam4OpticalField(nSymbols=4096)
        param = tdecqParams()
        param.targetSER = targetSER
        assert calcTDECQ(sigTx, symb, param) is None
        assert "targetSER must be" in caplog.text

    def test_non_finite_input_is_logged(self, caplog):
        sigTx, symb = pam4OpticalField(nSymbols=4096)
        sigTx = sigTx.astype(complex)
        sigTx[10] = np.nan
        assert calcTDECQ(sigTx, symb, tdecqParams()) is None
        assert "finite values" in caplog.text


class TestOSNR:
    def test_calcLinOSNR_accepts_positional_frequency_and_bandwidth(self):
        # regression test: the extra losses must not shift NF, Fc and Bref
        OSNR = calcLinOSNR(10, 0, 0.2, 80, 35, 4.5, 193.1e12, 12.5e9)
        assert np.allclose(OSNR, calcLinOSNR(10, 0, 0.2, 80, 35))

    def test_extra_losses_reduce_the_osnr(self):
        ref = calcLinOSNR(10, 0, 0.2, 80, 35)
        assert np.all(calcLinOSNR(10, 0, 0.2, 80, 35, lossIn=3)[1:] < ref[1:])
        assert np.all(calcLinOSNR(10, 0, 0.2, 80, 35, lossOut=3)[1:] < ref[1:])

    def test_recursive_osnr_matches_the_closed_form(self):
        Ns, Pin, OSNRin, NF, lossOut = 10, 0, 35, 4.5, 3
        OSNR = calcLinOSNR(Ns, Pin, 0.2, 80, OSNRin, NF, lossIn=2, lossOut=lossOut)
        G = 10 ** ((0.2 * 80 + 2 + lossOut) / 10)
        Pase = (G * 10 ** (NF / 10) - 1) * const.h * 193.1e12 * 12.5e9 / 1e-3
        Pn = Ns * Pase + 10 ** ((Pin - OSNRin + lossOut) / 10)
        assert OSNR[-1] == pytest.approx(Pin + lossOut - 10 * np.log10(Pn))

    def test_gn_model_is_ase_limited_at_low_power(self):
        param = parameters()
        param.Ltotal, param.Lspan = 800, 80
        OSNR, _, _ = GNmodelOSNR(32e9, 11, 37.5e9, np.array([-20.0]), param)
        expected = calcLinOSNR(10, -20, 0.2, 80, np.inf)[-1]
        assert 10 * np.log10(OSNR[0]) == pytest.approx(expected, abs=0.01)

    @pytest.mark.parametrize(
        "Ns, Ptx, expected",
        [(1, 0, -35.97), (5, 0, -28.37), (10, 0, -25.06), (5, 2, -22.37)],
    )
    def test_gn_model_matches_the_split_step_simulation(self, Ns, Ptx, expected):
        # expected: NLI power [dBm] in 12.5 GHz of the central channel, obtained
        # with the GPU manakovSSF for 5 channels with Gaussian symbols and
        # rectangular spectrum, ideal amplification, EDC and matched filtering
        Pnli = GNmodelNyquistWDM(
            32e9, 5, 37.5e9, 0.2, 1.3, 80, Ns, Ptx, 16, 12.5e9, 193.1e12
        )
        assert 10 * np.log10(Pnli / 1e-3) == pytest.approx(expected, abs=0.4)

    @pytest.mark.parametrize("Nch, wdmGridSpacing", [(1, 50e9), (5, 37.5e9), (9, 33.6e9)])
    def test_gn_model_matches_the_sum_over_the_channels(self, Nch, wdmGridSpacing):
        # P. Poggiolini et al., JLT 32(4), 2014, Eq. (38): single span, with the
        # contribution of each channel. The compact formula differs by about 0.1 dB
        Bch, alphadB, gamma, Ls, D, Fc = 32e9, 0.2, 1.3, 100, 16.7, 193.1e12
        c_kms = const.c / 1e3
        beta2 = D * (c_kms / Fc) ** 2 / (2 * np.pi * c_kms)
        alpha = alphadB * np.log(10) / 10
        Leff, LeffAsymp = (1 - np.exp(-alpha * Ls)) / alpha, 1 / alpha
        k = np.arange(1, (Nch - 1) // 2 + 1)
        arg = np.pi**2 * beta2 * LeffAsymp * Bch
        total = np.arcsinh(arg * Bch / 2) + 2 * np.sum(
            np.arcsinh(arg * (k * wdmGridSpacing + Bch / 2))
            - np.arcsinh(arg * (k * wdmGridSpacing - Bch / 2))
        )
        psdTx = 1e-3 / Bch
        psdNLI = (2 / 3) ** 3 * gamma**2 * psdTx**3 * Leff**2 * total
        psdNLI /= np.pi * beta2 * LeffAsymp
        Pnli = GNmodelNyquistWDM(
            Bch, Nch, wdmGridSpacing, alphadB, gamma, Ls, 1, 0, D, 12.5e9, Fc
        )
        assert 10 * np.log10(Pnli / (psdNLI * 12.5e9)) == pytest.approx(0, abs=0.15)

    @pytest.mark.parametrize(
        "Nch, wdmGridSpacing, Ls, Ns, expected",
        [(5, 37.5e9, 80, 1, -36.04), (5, 37.5e9, 80, 20, -21.58), (9, 33.6e9, 100, 5, -27.06)],
    )
    def test_gn_model_matches_the_numerical_integration(
        self, Nch, wdmGridSpacing, Ls, Ns, expected
    ):
        # expected: NLI power [dBm] in 12.5 GHz from the numerical integration of the
        # reference formula (P. Poggiolini et al., JLT 32(4), 2014, Eqs. (2), (6) and (8))
        Pnli = GNmodelNyquistWDM(
            32e9, Nch, wdmGridSpacing, 0.2, 1.3, Ls, Ns, 0, 16, 12.5e9, 193.1e12
        )
        assert 10 * np.log10(Pnli / 1e-3) == pytest.approx(expected, abs=0.25)

    def test_gn_model_accepts_scalar_and_array_launch_powers(self):
        Ptx = np.array([-3.0, 0.0, 3.0])
        curves = GNmodelOSNR(32e9, 11, 37.5e9, Ptx)
        points = [GNmodelOSNR(32e9, 11, 37.5e9, P) for P in Ptx]
        assert np.shape(curves) == (3, 3)
        assert np.allclose(curves, np.transpose(points), rtol=1e-12)

    def test_gn_model_nli_limited_osnr_is_independent_of_the_output_loss(self):
        param = parameters()
        param.Ltotal, param.Lspan = 800, 80
        Ptx = np.array([30.0])
        ref = GNmodelOSNR(32e9, 11, 37.5e9, Ptx, param)[0]
        OSNR = GNmodelOSNR(32e9, 11, 37.5e9, Ptx, param, lossOut=5)[0]
        assert OSNR[0] == pytest.approx(ref[0], rel=1e-3)

    @pytest.mark.parametrize(
        "M, Ns, expected",
        [(4, 5, -27.16), (4, 10, -23.38), (16, 5, -26.10), (16, 10, -22.48)],
    )
    def test_egn_model_matches_the_split_step_simulation(self, M, Ns, expected):
        # expected: NLI-to-signal ratio [dB] in the band of the central channel, obtained
        # with the GPU manakovSSF for 5 channels with rectangular spectrum and 0 dBm,
        # ideal amplification, EDC and matched filtering, without phase recovery
        Pnli = EGNmodelNyquistWDM(
            32e9, 5, 37.5e9, 0.2, 1.3, 80, Ns, 0, 16, 32e9, 193.1e12, M=M
        )
        assert 10 * np.log10(Pnli / 1e-3) == pytest.approx(expected, abs=0.15)

    @pytest.mark.parametrize(
        "Nch, Ns, expected", [(1, 1, 18.2), (3, 10, 33.2), (9, 50, 43.3)]
    )
    def test_egn_model_matches_the_reference(self, Nch, Ns, expected):
        # A. Carena et al., Opt. Express 22(13), 2014, Figs. 1(a), 6(a) and 8(a): normalized
        # NLI [dB(1/W²)] of QPSK, read from the figures (without SCI for Nch > 1)
        link = (33.6e9, 0.22, 1.3, 100, Ns, 30, 16.7, 32e9, 193.4e12)
        eta = EGNmodelNyquistWDM(32e9, Nch, *link, M=4)
        if Nch > 1:
            eta -= EGNmodelNyquistWDM(32e9, 1, *link, M=4)
        assert 10 * np.log10(eta) == pytest.approx(expected, abs=0.4)

    def test_egn_model_with_gaussian_symbols_agrees_with_the_gn_model(self):
        # the closed form uses the maximum of the spectrum, hence it is slightly higher
        link = (32e9, 11, 37.5e9, 0.2, 1.3, 80, np.array([1, 5, 10]), 0, 16, 12.5e9, 193.1e12)
        ratio = GNmodelNyquistWDM(*link) / EGNmodelNyquistWDM(*link, constType="gaussian")
        assert np.all((10 * np.log10(ratio) > 0) & (10 * np.log10(ratio) < 0.5))

    def test_egn_model_without_dispersion(self):
        # all the beatings are phase matched: the NLI of a single channel is known
        gamma, Ls, Bch = 1.3, 80, 32e9
        alpha = 0.2 * np.log(10) / 10
        Leff = (1 - np.exp(-alpha * Ls)) / alpha
        # ∬ over the hexagon of f1, f2 and f3 in the band, averaged over the band
        expected = (16 / 27) * (3 * gamma * Leff) ** 2 * 1e-9 * (2 / 3)
        Pnli = EGNmodelNyquistWDM(
            Bch, 1, 50e9, 0.2, gamma, Ls, 3, 0, 0, Bch, 193.1e12, constType="gaussian"
        )
        assert Pnli == pytest.approx(expected, rel=1e-3)

    def test_gn_model_osnr_accepts_the_egn_model(self):
        param = parameters()
        param.Ltotal, param.Lspan = 800, 80
        Ptx = np.array([-3.0, 0.0, 3.0])
        gn = GNmodelOSNR(32e9, 5, 37.5e9, Ptx, param)
        qpsk = GNmodelOSNR(32e9, 5, 37.5e9, Ptx, param, model="EGN", M=4)
        qam = GNmodelOSNR(32e9, 5, 37.5e9, Ptx, param, model="EGN", M=16)
        assert np.shape(qam) == (3, 3)
        assert np.all((qpsk[0] > qam[0]) & (qam[0] > gn[0]))
        assert np.allclose(qam[2], gn[2])  # same ASE
        assert np.allclose(qam[1], qam[1][1] * 10 ** (3 * Ptx / 10))  # cubic with the power

    def test_egn_model_invalid_inputs(self):
        with pytest.raises(ValueError, match="'GN' or 'EGN'"):
            GNmodelOSNR(32e9, 5, 37.5e9, 0, model="other")
        with pytest.raises(ValueError, match="order M"):
            GNmodelOSNR(32e9, 5, 37.5e9, 0, model="EGN")
        with pytest.raises(ValueError, match="spacing"):
            GNmodelOSNR(32e9, 5, 30e9, 0, model="EGN", M=4)

    def test_previous_names_still_work(self):
        assert metrics.GN_Model_NyquistWDM is GNmodelNyquistWDM
        assert metrics.ASE_NyquistWDM is metrics.aseNyquistWDM
        assert metrics.GNmodel_OSNR is GNmodelOSNR

    @pytest.mark.parametrize("OSNR", [15, 30])
    def test_calcOSNRfromPSD_recovers_the_osnr_of_a_flat_spectrum(self, OSNR, caplog):
        Fc = 193.1e12
        freqs = Fc + np.arange(-100e9, 100e9, 10e6)
        N0 = 1e-17
        Psd = np.full(len(freqs), N0)
        Psig = 10 ** (OSNR / 10) * N0 * 12.5e9
        Psd[(freqs >= Fc - 16e9) & (freqs < Fc + 16e9)] += Psig / 32e9
        inBand = calcOSNRfromPSD(Psd, Fc, freqs, 34e9, 50e9)
        outOfBand = calcOSNRfromPSD(
            Psd, Fc, freqs, 34e9, noiseBand=(Fc + 30e9, Fc + 60e9)
        )
        assert inBand == pytest.approx(OSNR, abs=0.01)
        assert outOfBand == pytest.approx(OSNR, abs=0.01)
        assert calcOSNRfromPSD(Psd, Fc, freqs, 34e9, 33e9) is None
        assert "noiseBand" in caplog.text
