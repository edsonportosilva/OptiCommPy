# -*- coding: utf-8 -*-
"""
Test functions in the optic.comm.sources module.

"""

import numpy as np
import pytest

from optic.comm.fec import decodeLDPC, encodeLDPC
from optic.comm.metrics import calcLLR
from optic.comm.modulation import grayBitMap, pamConst, unitPowerConst
from optic.comm.shaping import decodePAS, demapPAS
from optic.comm.sources import (
    cazacSequence,
    codedSequenceLength,
    codedSymbolSource,
    prbsGenerator,
    ssprq,
)
from optic.models.channels import awgn
from optic.utils import parameters


class TestPrbsGenerator:
    @pytest.mark.parametrize("order", [7, 9, 11, 13, 15])
    def test_prbs_is_a_maximal_length_sequence(self, order):
        period = 2**order - 1
        bits = prbsGenerator(order, period, seed=1)

        # an m-sequence has 2^(n-1) ones per period...
        assert bits.sum() == 2 ** (order - 1)

        # ...and a two-valued periodic autocorrelation (period at zero lag, -1 elsewhere)
        s = 1 - 2 * bits
        S = np.fft.fft(s)
        autocorr = np.real(np.fft.ifft(S * np.conj(S)))
        np.testing.assert_allclose(autocorr[0], period)
        np.testing.assert_allclose(autocorr[1:], -1, atol=1e-6)

    def test_prbs7_satisfies_its_generator_polynomial_recursion(self):
        # g(x) = x^7 + x^6 + 1  ->  b[k] = b[k-7] xor b[k-6]
        bits = prbsGenerator(7, 500, seed=1)

        np.testing.assert_array_equal(bits[7:], bits[:-7] ^ bits[1:-6])


class TestCazacSequence:
    @pytest.mark.parametrize("N, M", [(63, 1), (139, 5), (64, 1), (64, 3), (256, 7)])
    def test_cazac_has_constant_amplitude_and_zero_autocorrelation(self, N, M):
        x = cazacSequence(N, M)

        np.testing.assert_allclose(np.abs(x), 1.0)

        # ideal periodic autocorrelation: N at zero lag, zero elsewhere
        autocorr = np.fft.ifft(np.abs(np.fft.fft(x)) ** 2)
        np.testing.assert_allclose(autocorr[0], N)
        np.testing.assert_allclose(autocorr[1:], 0, atol=1e-8)


def outerRuns(labels, level):
    """Lengths of the runs of consecutive symbols of a given level."""
    x = np.diff(np.concatenate(([0], (labels == level).astype(int), [0])))
    return np.flatnonzero(x == -1) - np.flatnonzero(x == 1)


class TestSSPRQ:
    def test_one_period_of_4pam_symbols(self):
        pattern = ssprq()
        assert pattern.shape == (65535,)
        np.testing.assert_allclose(np.unique(pattern), pamConst(4) / np.sqrt(5))
        assert np.mean(pattern**2) == pytest.approx(1, abs=1e-3)

    def test_is_deterministic(self):
        np.testing.assert_array_equal(ssprq(), ssprq())

    def test_sections_start_from_the_prbs31_seeds_as_generator_state(self):
        # the first section is the PRBS31 output after the seed 0x00000002 (state), i.e.,
        # the bits following the 31 seed bits, Gray coded into symbols
        bits = prbsGenerator(31, 31 + 64, 0x00000002)[31:]
        symbols = np.array([0, 1, 3, 2])[2 * bits[0::2] + bits[1::2]]
        levels = pamConst(4) / np.sqrt(5)
        np.testing.assert_allclose(ssprq()[:32], levels[np.array([2, 1, 0, 3])[symbols]])

    def test_level_statistics_regression(self):
        labels = np.digitize(ssprq(), np.array([-2, 0, 2]) / np.sqrt(5))
        np.testing.assert_array_equal(np.bincount(labels), [15215, 15215, 17553, 17552])

    def test_has_the_outer_level_runs_used_to_measure_the_outer_oma(self):
        labels = np.digitize(ssprq(), np.array([-2, 0, 2]) / np.sqrt(5))
        assert np.any(outerRuns(labels, 0) >= 6)
        assert np.any(outerRuns(labels, 3) >= 7)

    def test_second_block_exchanges_levels_0_1_and_2_3(self):
        # structure of the pattern recovered from measurements of commercial equipment:
        # the second block is the first one with the first bit of each Gray pair
        # inverted, i.e., levels 0 <-> 1 and 2 <-> 3 (not an amplitude inversion)
        labels = np.digitize(ssprq(), np.array([-2, 0, 2]) / np.sqrt(5))
        np.testing.assert_array_equal(labels[16384:32768], labels[:16384] ^ 1)


def codedParams(**kwargs):
    """Parameters of a source with a short LDPC code."""
    param = parameters()
    param.mode = "IEEE_802.11nD2"
    param.n = 648
    param.R = "5/6"
    param.nSymbols = 2000
    param.seed = 123
    for key, value in kwargs.items():
        setattr(param, key, value)
    return param


def receiver(symbRx, noiseVar, param):
    """Return the LLRs of the codewords and the information bits after the decoder."""
    if param.interleaver is not None:
        blocks = symbRx.reshape(-1, len(param.interleaver))
        symbRx = blocks[:, np.argsort(param.interleaver)].ravel()

    constSymb, px, _ = unitPowerConst(param.M, param.constType, param.pmf)
    llrs = calcLLR(symbRx, noiseVar, constSymb, grayBitMap(param.M), px)

    if param.dist == "uniform":
        llrs = llrs.reshape(param.nWords, -1).T
        return llrs, decodeLDPC(llrs, param)[0][: param.k, :]

    llrs = demapPAS(llrs, param)
    return llrs, decodePAS(decodeLDPC(llrs, param)[0], param)[0]


class TestCodedSymbolSource:
    @pytest.mark.parametrize(
        "M, constType, kwargs",
        [
            (2, "ook", {}),
            (2, "psk", {}),
            (8, "psk", {}),
            (4, "pam", {}),
            (4, "qam", {}),
            (64, "qam", {}),
            (16, "apsk", {}),
            (32, "apsk", {}),  # log2(M) does not divide n
            (64, "qam", dict(mode="AR4JA", n=1536, R="2/3")),
            (64, "qam", dict(dist="maxwell-boltzmann", entropy=5)),
            (64, "qam", dict(dist="maxwell-boltzmann", shapingFactor=0.05, nDM=54)),
            (8, "pam", dict(dist="maxwell-boltzmann", entropy=2.5)),
            (64, "qam", dict(interleaving=True)),
            (32, "apsk", dict(interleaving=True)),
            (64, "qam", dict(interleaving=True, dist="maxwell-boltzmann", entropy=5)),
        ],
    )
    def test_receiver_recovers_the_bits(self, M, constType, kwargs):
        symb, infoBits, codedBits, param = codedSymbolSource(
            codedParams(M=M, constType=constType, **kwargs)
        )
        m = np.log2(M)

        assert symb.shape == (param.nSymbols,)
        assert param.nSymbols >= 2000
        assert param.nSymbols * m == param.nWords * param.n
        assert infoBits.shape == (param.k, param.nWords)
        assert codedBits.shape == (param.n, param.nWords)
        assert param.netRate == pytest.approx(infoBits.size / symb.size)

        # distribution and power of the constellation
        constSymb, px, _ = unitPowerConst(M, constType, param.pmf)
        assert np.all(np.min(np.abs(symb[:, None] - constSymb), axis=1) < 1e-6)
        assert np.mean(np.abs(symb) ** 2) == pytest.approx(1, abs=0.05)
        assert param.entropy == pytest.approx(-np.sum(px * np.log2(px)))
        if param.dist == "uniform":
            assert param.entropy == m

        # noise with some errors before the decoder, and none after it
        dMin = np.min(np.abs(constSymb[:, None] - constSymb)[~np.eye(M, dtype=bool)])
        paramCh = parameters()
        paramCh.snr = 20 * np.log10(2.1 / (dMin / np.sqrt(2))) + 3
        paramCh.seed = 1
        symbRx = awgn(symb.astype(complex), paramCh)
        llrs, bitsRx = receiver(symbRx, 10 ** (-paramCh.snr / 10), param)

        assert np.mean((llrs < 0) != codedBits) < 0.05
        np.testing.assert_array_equal(bitsRx, infoBits)

    def test_default_is_a_uniform_constellation(self):
        param = parameters()
        symb, _, _, paramOut = codedSymbolSource(param)

        assert symb.shape == (32400,)  # one codeword of 64800 bits with 4-QAM
        np.testing.assert_allclose(paramOut.pmf, 0.25)
        assert (paramOut.dist, paramOut.R, paramOut.nWords) == ("uniform", "4/5", 1)
        assert vars(param) == {}  # the input is not modified

    @pytest.mark.parametrize("kwargs", [{}, dict(dist="maxwell-boltzmann", entropy=3.6)])
    def test_seed_makes_the_sequences_reproducible(self, kwargs):
        out1, out2, out3 = [
            codedSymbolSource(codedParams(M=16, seed=seed, **kwargs))[:3] for seed in (5, 5, 6)
        ]
        for a, b, c in zip(out1, out2, out3):
            np.testing.assert_array_equal(a, b)
            assert not np.array_equal(a, c)

    @pytest.mark.parametrize("M, constType, length", [(16, "qam", 162), (32, "apsk", 648)])
    def test_interleaver_permutes_the_symbols_of_each_codeword(self, M, constType, length):
        config = dict(M=M, constType=constType)
        ref, infoBits, codedBits, paramRef = codedSymbolSource(codedParams(**config))
        out = codedSymbolSource(codedParams(interleaving=True, **config))
        symb, param = out[0], out[3]

        assert paramRef.interleaver is None
        assert len(param.interleaver) == length  # symbols per codeword, or per 5 codewords for M = 32
        np.testing.assert_array_equal(np.sort(param.interleaver), np.arange(length))
        for start in range(0, len(ref), length):
            np.testing.assert_array_equal(symb[start : start + length], ref[start + param.interleaver])

        # the bits do not change, and the seed defines the interleaver
        np.testing.assert_array_equal(out[1], infoBits)
        np.testing.assert_array_equal(out[2], codedBits)
        same, other = [
            codedSymbolSource(codedParams(interleaving=True, **{**config, "seed": seed}))[3].interleaver
            for seed in (123, 124)
        ]
        np.testing.assert_array_equal(same, param.interleaver)
        assert not np.array_equal(other, param.interleaver)

    def test_output_parameters_can_be_used_to_encode_again(self):
        # this code uses the matrices P1 and P2, stored in the first call
        _, infoBits, codedBits, param = codedSymbolSource(codedParams(n=1296))
        assert hasattr(param, "P1")
        np.testing.assert_array_equal(encodeLDPC(infoBits, param), codedBits)

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            (dict(constType="fsk"), "Invalid modulation"),
            (dict(M=32), "Invalid modulation"),
            (dict(M=6, constType="psk"), "Invalid modulation"),
            (dict(dist="gaussian"), "Invalid distribution"),
            (dict(M=16, constType="apsk", dist="maxwell-boltzmann"), "PAS is implemented for"),
            (dict(M=4, dist="maxwell-boltzmann"), "Invalid modulation order"),
            (dict(M=64, R="1/2", dist="maxwell-boltzmann"), "code rate should be at least"),
            (dict(n=650), "not found"),
        ],
    )
    def test_invalid_parameters_are_logged(self, kwargs, message, caplog):
        assert codedSymbolSource(codedParams(**kwargs)) is None
        assert message in caplog.text

    @pytest.mark.parametrize(
        "nSymbols, n, M, expected", [(1, 648, 64, 108), (108, 648, 64, 108), (109, 648, 64, 216), (1, 648, 32, 648)]
    )
    def test_length_of_the_sequence(self, nSymbols, n, M, expected):
        assert codedSequenceLength(nSymbols, n, M) == expected
