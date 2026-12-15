# -*- coding: utf-8 -*-
"""
Test functions in the optic.dsp.estimation module.

"""

import numpy as np
import pytest

from optic.comm.modulation import modulateGray
from optic.dsp.core import firFilter, iqMixing, pnorm, pulseShape, upsample
from optic.dsp.equalization import mimoAdaptEqualizer
from optic.dsp.estimation import estimateIQImbalanceWL
from optic.utils import parameters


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
        rng = np.random.default_rng(1)
        M, SpS, Rs = 16, 2, 32e9
        Fs = SpS * Rs
        Nsymb = 2**15

        bits = rng.integers(0, 2, (int(np.log2(M)) * Nsymb, 2))
        symb = pnorm(
            np.stack([modulateGray(bits[:, k], M, "qam") for k in range(2)], axis=1)
        )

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

        # polarization rotation (the estimate must not depend on it)
        th, ph = 0.6, 1.1
        R = np.array(
            [
                [np.cos(th), -np.sin(th) * np.exp(-1j * ph)],
                [np.sin(th) * np.exp(1j * ph), np.cos(th)],
            ]
        )
        sig = sig @ R.T

        true = [(0.8, np.deg2rad(5.0), 6e-12), (-0.5, np.deg2rad(-3.0), -4e-12)]
        for k, (a, phi, tau) in enumerate(true):
            q = parameters()
            q.ampImb = a
            q.phaseImb = phi
            q.timeSkew = tau
            q.Fs = Fs
            sig[:, k] = iqMixing(sig[:, k], q)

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

        pi = parameters()
        pi.SpS = SpS
        pi.Rs = Rs
        pi.printResults = False
        ampImb, phaseImb, timeSkew = estimateIQImbalanceWL(H, H_, pi)

        for k, (a, phi, tau) in enumerate(true):
            assert ampImb[k] == pytest.approx(a, abs=0.05)
            assert np.rad2deg(phaseImb[k]) == pytest.approx(np.rad2deg(phi), abs=0.3)
            assert timeSkew[k] == pytest.approx(tau, abs=0.3e-12)
