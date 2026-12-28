# -*- coding: utf-8 -*-
"""
Test functions in the optic.models.devices module.

"""

import numpy as np

from optic.models.devices import adc
from optic.utils import parameters


def adcParams(**kwargs):
    """Parameters of an ideal-resolution ADC without resampling or filtering."""
    param = parameters()
    param.inFs = 1
    param.outFs = 1
    param.jitter = 0
    param.nBits = 16
    param.ENOB = 16
    param.Vmax = 1.0
    param.Vmin = -1.0
    param.AAF = False
    for key, value in kwargs.items():
        setattr(param, key, value)
    return param


class TestAdc:
    def test_clips_iq_components_independently(self):
        sigIn = np.array(
            [1.5 + 0.2j, -1.5 + 0.3j, 0.5 + 1.5j, 1.5 - 1.5j, 0.2 - 0.4j]
        )
        expected = np.clip(sigIn.real, -1.0, 1.0) + 1j * np.clip(
            sigIn.imag, -1.0, 1.0
        )

        sigOut = adc(sigIn, adcParams())

        assert sigOut.shape == sigIn.shape
        np.testing.assert_allclose(sigOut, expected, atol=1e-3)

    def test_clips_iq_components_independently_multichannel(self):
        sigIn = np.array(
            [
                [1.5 + 0.2j, -1.5 - 0.3j],
                [-1.5 + 0.3j, 0.4 - 1.5j],
                [0.5 + 1.5j, 1.5 - 1.5j],
                [0.2 - 0.4j, -0.2 + 0.4j],
            ]
        )
        expected = np.clip(sigIn.real, -1.0, 1.0) + 1j * np.clip(
            sigIn.imag, -1.0, 1.0
        )

        sigOut = adc(sigIn, adcParams())

        assert sigOut.shape == sigIn.shape
        np.testing.assert_allclose(sigOut, expected, atol=1e-3)

    def test_clips_real_input(self):
        sigIn = np.array([-1.5, -0.5, 0.0, 0.5, 1.5])
        expected = np.clip(sigIn, -1.0, 1.0)

        sigOut = adc(sigIn, adcParams())

        assert sigOut.shape == sigIn.shape
        np.testing.assert_allclose(sigOut, expected, atol=1e-3)
