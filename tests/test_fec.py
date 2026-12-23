"""Tests of the forward error correction functions."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import optic.comm.fec as fec
from optic.utils import parameters


@pytest.mark.parametrize("R, suffix", [("4/5", "R45"), ("9/10", "R910")])
def test_encoder_reads_the_alist_file_of_the_code_rate(tmp_path, R, suffix):
    # small code with the staircase structure of the DVB-S2 codes
    H = np.array([[1, 0, 1, 1, 0], [0, 1, 1, 1, 1]], dtype=np.uint8)
    fec.writeAlist(csr_matrix(H), tmp_path / f"LDPC_DVBS2_5b_{suffix}.txt")

    param = parameters()
    param.mode, param.n, param.R = "DVBS2", 5, R
    param.path = f"{tmp_path}/"
    codewords = fec.encodeLDPC(np.eye(3, dtype=np.uint8), param)

    assert np.array_equal(param.H.toarray(), H)
    assert not np.any((H @ codewords) % 2)
