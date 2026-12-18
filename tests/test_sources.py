# -*- coding: utf-8 -*-
"""
Test functions in the optic.comm.sources module.

"""

import numpy as np
import pytest

from optic.comm.modulation import pamConst
from optic.comm.sources import cazacSequence, prbsGenerator, ssprq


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
