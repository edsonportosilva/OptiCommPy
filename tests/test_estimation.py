# -*- coding: utf-8 -*-
"""
Test functions in the optic.dsp.estimation module.

"""

import numpy as np
import pytest

from optic.comm.modulation import modulateGray
from optic.dsp.core import firFilter, iqMixing, pnorm, pulseShape, upsample
from optic.dsp.equalization import mimoAdaptEqualizer
from optic.dsp.estimation import (
    estimateIQImbalanceBlind,
    estimateIQImbalanceWL,
    wlIdentifiabilityIndex,
)
from optic.utils import parameters

M, SpS, Rs = 16, 2, 32e9
TRUE_RX_IQ = [(0.8, np.deg2rad(5.0), 6e-12), (-0.5, np.deg2rad(-3.0), -4e-12)]


def pdmSignal(Nsymb=2**15, conjPol=False, FO=0.0, seed=1):
    """PDM-16QAM signal with polarization rotation, frequency offset and receiver IQ impairments."""
    rng = np.random.default_rng(seed)
    Fs = SpS * Rs

    bits = rng.integers(0, 2, (int(np.log2(M)) * Nsymb, 2))
    symb = pnorm(
        np.stack([modulateGray(bits[:, k], M, "qam") for k in range(2)], axis=1)
    )
    if conjPol:  # same symbols in both polarizations, up to complex conjugation
        symb[:, 1] = np.conj(symb[:, 0])

    p = parameters()
    p.pulseType = "rrc"
    p.SpS = SpS
    p.nFilterTaps = 1024
    p.rollOff = 0.1
    pulse = pulseShape(p)
    pulse = pulse / np.max(np.abs(pulse))
    sig = np.stack(
        [firFilter(pulse, upsample(symb[:, k], SpS)) for k in range(2)], axis=1
    )

    # polarization rotation (the estimates must not depend on it)
    th, ph = 0.6, 1.1
    R = np.array(
        [
            [np.cos(th), -np.sin(th) * np.exp(-1j * ph)],
            [np.sin(th) * np.exp(1j * ph), np.cos(th)],
        ]
    )
    sig = sig @ R.T

    # frequency offset between transmitter laser and LO (before the front-end)
    t = np.arange(sig.shape[0]) / Fs
    sig = sig * np.exp(1j * 2 * np.pi * FO * t)[:, None]

    for k, (a, phi, tau) in enumerate(TRUE_RX_IQ):
        q = parameters()
        q.ampImb = a
        q.phaseImb = phi
        q.timeSkew = tau
        q.Fs = Fs
        sig[:, k] = iqMixing(sig[:, k], q)

    sig = sig + np.sqrt(10 ** (-25 / 10) / 2) * (
        rng.normal(size=sig.shape) + 1j * rng.normal(size=sig.shape)
    )
    return sig, symb


def estimateParams():
    pi = parameters()
    pi.SpS = SpS
    pi.Rs = Rs
    pi.printResults = False
    return pi


class TestEstimateIQImbalanceWL:
    def test_no_conjugate_taps_means_no_imbalance(self):
        H = np.zeros((4, 15), dtype=complex)
        H[0, 7] = H[3, 7] = 1
        param = parameters()
        param.printResults = False

        ampImb, phaseImb, timeSkew = estimateIQImbalanceWL(H, np.zeros_like(H), param)

        assert np.allclose(ampImb, 0)
        assert np.allclose(phaseImb, 0)
        assert np.allclose(timeSkew, 0)

    def test_estimates_receiver_iq_impairments_of_a_pdm_signal(self):
        sig, symb = pdmSignal()

        pe = parameters()
        pe.nTaps = 31
        pe.SpS = SpS
        pe.mu = [5e-3]
        pe.numIter = 5
        pe.alg = ["nlms"]
        pe.M = M
        pe.runWL = True
        pe.returnResults = True
        pe.prgsBar = False
        _, H, H_, _, _ = mimoAdaptEqualizer(pnorm(sig), pe, symb)

        ampImb, phaseImb, timeSkew = estimateIQImbalanceWL(H, H_, estimateParams())

        for k, (a, phi, tau) in enumerate(TRUE_RX_IQ):
            assert ampImb[k] == pytest.approx(a, abs=0.05)
            assert np.rad2deg(phaseImb[k]) == pytest.approx(np.rad2deg(phi), abs=0.3)
            assert timeSkew[k] == pytest.approx(tau, abs=0.3e-12)


class TestWLIdentifiabilityIndex:
    def test_independent_polarizations_are_identifiable(self):
        sig, _ = pdmSignal()
        param = parameters()
        param.printResults = False

        assert wlIdentifiabilityIndex(sig, param) > 0.3

    def test_conjugate_polarizations_without_frequency_offset_are_not(self):
        sig, _ = pdmSignal(conjPol=True)
        param = parameters()
        param.printResults = False

        assert wlIdentifiabilityIndex(sig, param) < 0.05

    def test_frequency_offset_restores_identifiability(self):
        sig, _ = pdmSignal(conjPol=True, FO=300e6)
        param = parameters()
        param.printResults = False
        param.blockLen = 4000

        assert wlIdentifiabilityIndex(sig, param) > 0.3


class TestEstimateIQImbalanceBlind:
    def test_conjugate_polarizations_with_frequency_offset(self):
        sig, _ = pdmSignal(Nsymb=2**16, conjPol=True, FO=1e9)

        ampImb, phaseImb, timeSkew = estimateIQImbalanceBlind(sig, estimateParams())

        for k, (a, phi, tau) in enumerate(TRUE_RX_IQ):
            assert ampImb[k] == pytest.approx(a, abs=0.05)
            assert np.rad2deg(phaseImb[k]) == pytest.approx(np.rad2deg(phi), abs=0.5)
            assert timeSkew[k] == pytest.approx(tau, abs=1e-12)

    def test_amplitude_imbalance_without_frequency_offset(self):
        sig, _ = pdmSignal()

        ampImb, _, _ = estimateIQImbalanceBlind(sig, estimateParams())

        for k, (a, _, _) in enumerate(TRUE_RX_IQ):
            assert ampImb[k] == pytest.approx(a, abs=0.05)

    def test_accepts_a_single_mode(self):
        sig, _ = pdmSignal(Nsymb=2**14, FO=1e9)

        ampImb, phaseImb, timeSkew = estimateIQImbalanceBlind(
            sig[:, 0], estimateParams()
        )

        assert ampImb.shape == phaseImb.shape == timeSkew.shape == (1,)
