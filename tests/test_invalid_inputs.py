# -*- coding: utf-8 -*-
"""
Invalid inputs are reported with logging and the functions return None.

"""

from pathlib import Path

import numpy as np
import pytest

from optic.comm.fec import encodeHamming, encodeLDPC, hammingParityCheckMatrix
from optic.comm.metrics import theoryBER
from optic.comm.ofdm import demodulateOFDM, modulateOFDM
from optic.models import amplification
from optic.models.amplification import edfaArgs, edfaSM, edfParams, getModeRadius
from optic.models.tx import simpleWDMTx
from optic.utils import parameters

GILES_FILE = str(Path(amplification.__file__).parent / "ampParams" / "giles_MP980.dat")


def params(**kwargs):
    param = parameters()
    for name, value in kwargs.items():
        setattr(param, name, value)
    return param


def edfa(**kwargs):
    return params(**{"file": GILES_FILE, **kwargs})


bits = np.zeros((4, 1), dtype=int)
field = np.ones((16, 2), dtype=complex)
pumps = {"pump_signal": np.array([0.1, 0.1]), "pump_lambda": np.array([980e-9])}


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: hammingParityCheckMatrix(0), "m must be"),
        (lambda: hammingParityCheckMatrix(2.5), "standard Hamming"),
        (lambda: hammingParityCheckMatrix(2.5, extended=True), "extended Hamming"),
        (lambda: encodeHamming(bits, params(m=0)), "m must be"),
        (lambda: encodeLDPC(bits, params(mode="DVBS2", n=1, R="1/2", path="")), "H is None"),
        (lambda: theoryBER(4, 10, "apsk"), "constType must be"),
        (lambda: modulateOFDM(np.ones(7, dtype=complex)), "not divisible"),
        (lambda: demodulateOFDM(np.ones(7, dtype=complex)), "not divisible"),
        (lambda: getModeRadius("LP99", 1, 2, 1, 1), "model invalid"),
        (lambda: edfaArgs(edfa(type="gain")), "edfaSM.type"),
        (lambda: edfaArgs(edfa(file="missing.dat")), "doesn't exist"),
        (lambda: edfaArgs(edfa(algo="Desurvire")), "edfaSM.algo"),
        (lambda: edfaSM(field, 1e12, 193e12, edfa(algo="Saleh")), "edfaSM.algo"),
        (lambda: edfParams(edfaArgs(edfa(fileunit="km"))), "edfaSM.fileunit"),
        (lambda: edfParams(edfaArgs(edfa(gmtc="LP99"))), "model invalid"),
        (lambda: edfaSM(field, 1e12, 193e12, edfa(type="gain")), "edfaSM.type"),
        (lambda: edfaSM(field, 1e12, 193e12, edfa(fileunit="km")), "edfaSM.fileunit"),
        (lambda: edfaSM(field, 1e12, 193e12, edfa(forPump=pumps)), "edfaSM.forPump"),
        (lambda: edfaSM(field, 1e12, 193e12, edfa(bckPump=pumps)), "edfaSM.bckPump"),
        (lambda: simpleWDMTx(params(probDist="normal")), "probability distribution"),
    ],
)
def test_error_is_logged_and_none_is_returned(call, message, caplog):
    assert call() is None
    assert message in caplog.text
