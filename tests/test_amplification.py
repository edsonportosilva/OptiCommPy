# -*- coding: utf-8 -*-
"""
Test functions in the optic.models.amplification module.

"""

from pathlib import Path

import numpy as np
import pytest
import scipy.constants as const

from optic.models import amplification
from optic.models.amplification import edfaArgs, edfaSM, edfParams
from optic.utils import parameters

GILES_FILE = Path(amplification.__file__).parent / "ampParams" / "giles_MP980.dat"


def edfa(**kwargs):
    param = parameters()
    param.file = str(GILES_FILE)
    for name, value in kwargs.items():
        setattr(param, name, value)
    return edfaArgs(param)


class TestEdfParams:
    @pytest.mark.parametrize("unit, scale", [("Hz", 1), ("THz", 1e12)])
    @pytest.mark.parametrize("order", [1, -1])
    def test_frequency_units_of_the_giles_file(self, unit, scale, order, tmp_path):
        table = np.loadtxt(GILES_FILE)
        reference = edfParams(edfa())

        table[:, 0] = const.c / (table[:, 0] * 1e-9) / scale
        np.savetxt(tmp_path / "giles.dat", table[::order], fmt="%.12e")
        param_edf = edfParams(edfa(file=str(tmp_path / "giles.dat"), fileunit=unit))

        np.testing.assert_allclose(param_edf.lbFl, reference.lbFl, rtol=1e-9)
        np.testing.assert_allclose(param_edf.absCross, reference.absCross, rtol=1e-6)

    @pytest.mark.parametrize("gmtc", ["LP01", "Marcuse"])
    def test_field_profile_is_consistent_with_the_overlap_factor(self, gmtc):
        # fraction of the mode power inside the doped region (b = a)
        param_edf = edfParams(edfa(gmtc=gmtc, algo="Giles_spatial", longSteps=2000))
        i_k = np.array(param_edf.i_k)
        assert i_k.shape == (len(param_edf.r), len(param_edf.lbFl))

        power = np.sum(2 * np.pi * param_edf.r[:, None] * i_k, axis=0) * param_edf.dr
        np.testing.assert_allclose(power, param_edf.gamma, rtol=2e-3)


class TestEdfaSM:
    @pytest.mark.parametrize("gmtc", ["LP01", "Marcuse"])
    def test_spatial_and_spectral_giles_algorithms_agree(self, gmtc):
        sig = np.zeros((1024, 2), dtype=complex)
        sig[:, 0] = np.sqrt(1e-5)  # -20 dBm

        gain = []
        for algo in ("Giles_spectrum", "Giles_spatial"):
            np.random.seed(1)
            param = edfa(algo=algo, gmtc=gmtc, type="none")
            out = edfaSM(sig.copy(), 1e12, 193.4e12, param)[0]
            gain.append(10 * np.log10(np.sum(np.abs(out) ** 2) / np.sum(np.abs(sig) ** 2)))

        assert gain[0] > 20
        assert gain[1] == pytest.approx(gain[0], abs=1.5)
