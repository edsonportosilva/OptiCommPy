# -*- coding: utf-8 -*-
"""
Test functions in the optic.comm.metrics module.

"""

import numpy as np
import pytest
import scipy.constants as const

from optic.comm.metrics import (
    GN_Model_NyquistWDM,
    GNmodel_OSNR,
    Qfunc,
    calcEVM,
    calcLinOSNR,
    calcLLR,
    calcOSNRfromPSD,
    calcTDECQ,
    fastBERcalc,
    monteCarloGMI,
    monteCarloMI,
    theoryBER,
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
            np.mean(np.abs(calcLLR(const[:1], σ2, const, bitMap, px)))
            for σ2 in [1.0, 0.5, 0.1, 0.01]
        ]

        assert np.all(np.diff(reliability) > 0)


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


def tdecqParams(SpS=8, opticalInput=True):
    param = parameters()
    param.SpS = SpS
    param.Rs = 53.125e9
    param.opticalInput = opticalInput
    return param


class TestCalcTDECQ:
    def test_ideal_eye_has_tdecq_close_to_zero(self):
        field, symb = pam4OpticalField()
        TDECQ, heq, Ceq, sigRxEQ = calcTDECQ(field, symb, tdecqParams())
        assert abs(TDECQ) < 0.3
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

    def test_more_equalizer_taps_do_not_increase_tdecq(self):
        field, symb = pam4OpticalField(bw=0.3)
        param = tdecqParams()
        param.nTaps = 5
        TDECQ5 = calcTDECQ(field, symb, param)[0]
        param.nTaps = 15
        TDECQ15, heq15, _, _ = calcTDECQ(field, symb, param)
        assert len(heq15) == 15
        assert TDECQ15 <= TDECQ5 + 0.05

    def test_raises_for_a_reference_of_wrong_length(self):
        field, symb = pam4OpticalField(nSymbols=2048)
        with pytest.raises(ValueError):
            calcTDECQ(field, symb[:1000], tdecqParams())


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
        OSNR, _, _ = GNmodel_OSNR(32e9, 11, 37.5e9, np.array([-20.0]), param)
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
        P_nli = GN_Model_NyquistWDM(
            32e9, 5, 37.5e9, 0.2, 1.3, 80, Ns, Ptx, 16, 12.5e9, 193.1e12
        )
        assert 10 * np.log10(P_nli / 1e-3) == pytest.approx(expected, abs=0.4)

    def test_gn_model_nli_limited_osnr_is_independent_of_the_output_loss(self):
        param = parameters()
        param.Ltotal, param.Lspan = 800, 80
        Ptx = np.array([30.0])
        ref = GNmodel_OSNR(32e9, 11, 37.5e9, Ptx, param)[0]
        OSNR = GNmodel_OSNR(32e9, 11, 37.5e9, Ptx, param, lossOut=5)[0]
        assert OSNR[0] == pytest.approx(ref[0], rel=1e-3)

    @pytest.mark.parametrize("OSNR", [15, 30])
    def test_calcOSNRfromPSD_recovers_the_osnr_of_a_flat_spectrum(self, OSNR):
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
        with pytest.raises(ValueError):
            calcOSNRfromPSD(Psd, Fc, freqs, 34e9, 33e9)
