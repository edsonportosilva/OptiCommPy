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
CROSS_FILE = GILES_FILE.with_name("EDF.dat")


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
        paramEdf = edfParams(edfa(file=str(tmp_path / "giles.dat"), fileunit=unit))

        np.testing.assert_allclose(paramEdf.lbFl, reference.lbFl, rtol=1e-9)
        np.testing.assert_allclose(paramEdf.absCross, reference.absCross, rtol=1e-6)

    @pytest.mark.parametrize("gmtc", ["LP01", "Marcuse"])
    def test_files_with_coefficients_and_cross_sections_are_equivalent(self, gmtc, tmp_path):
        reference = edfParams(edfa(gmtc=gmtc))
        table = np.column_stack(
            [reference.lbFl * 1e9, reference.absCross, reference.emiCross]
        )
        np.savetxt(tmp_path / "cross.dat", table, fmt="%.12e")
        paramEdf = edfParams(edfa(gmtc=gmtc, file=str(tmp_path / "cross.dat")))

        np.testing.assert_allclose(paramEdf.absCoef, reference.absCoef, rtol=1e-9)
        np.testing.assert_allclose(paramEdf.gainCoef, reference.gainCoef, rtol=1e-9)

    @pytest.mark.parametrize("gmtc", ["LP01", "Marcuse"])
    def test_field_profile_is_consistent_with_the_overlap_factor(self, gmtc):
        # fraction of the mode power inside the doped region (b = a)
        paramEdf = edfParams(edfa(gmtc=gmtc, algo="Giles_spatial", longSteps=2000))
        i_k = np.array(paramEdf.i_k)
        assert i_k.shape == (len(paramEdf.r), len(paramEdf.lbFl))

        power = np.sum(2 * np.pi * paramEdf.r[:, None] * i_k, axis=0) * paramEdf.dr
        np.testing.assert_allclose(power, paramEdf.gamma, rtol=2e-3)


class TestEdfaSM:
    @pytest.mark.parametrize(
        "gmtc, file", [("LP01", GILES_FILE), ("Marcuse", GILES_FILE), ("LP01", CROSS_FILE)]
    )
    def test_spatial_and_spectral_giles_algorithms_agree(self, gmtc, file):
        sig = np.zeros((1024, 2), dtype=complex)
        sig[:, 0] = np.sqrt(1e-5)  # -20 dBm

        gain = []
        for algo in ("Giles_spectrum", "Giles_spatial"):
            np.random.seed(1)
            param = edfa(algo=algo, gmtc=gmtc, type="none", file=str(file))
            out = edfaSM(sig.copy(), 1e12, 193.4e12, param)[0]
            gain.append(10 * np.log10(np.sum(np.abs(out) ** 2) / np.sum(np.abs(sig) ** 2)))

        assert gain[0] > 20
        assert gain[1] == pytest.approx(gain[0], abs=1.5)
