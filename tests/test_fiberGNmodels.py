# -*- coding: utf-8 -*-
"""
Test functions in the optic.models.fiberGNmodels module.

"""

import numpy as np
import pytest
import scipy.constants as const

from optic.comm.metrics import calcLinOSNR
from optic.models.fiberGNmodels import (
    EGNmodelNyquistWDM,
    GNmodelNyquistWDM,
    GNmodelOSNR,
)
from optic.utils import parameters


class TestGNmodel:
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
