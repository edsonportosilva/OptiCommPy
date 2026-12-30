"""Tests of the forward error correction functions."""
import os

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


@pytest.mark.parametrize("device", ["CPU", "GPU"])
@pytest.mark.parametrize("alg", ["SPA", "MSA"])
@pytest.mark.parametrize("magnitude", [8, 200])
def test_decoder_corrects_wrong_bits_with_high_llrs(device, alg, magnitude):
    # regression test: the messages of the check nodes could not correct these bits
    decodeLDPC = fec.decodeLDPC
    if device == "GPU":
        pytest.importorskip("cupy", reason="CuPy is not installed")
        from optic.comm.fecGPU import decodeLDPC

    param = parameters()
    param.mode, param.n, param.R = "IEEE_802.11nD2", 648, "1/2"
    param.path = os.path.join(os.path.dirname(fec.__file__), "ALIST", "")
    rng = np.random.default_rng(0)
    codewords = fec.encodeLDPC(rng.integers(0, 2, (324, 40), dtype=np.uint8), param)
    if codewords is None:
        pytest.skip("ALIST files are not available")

    # LLRs of a channel with low noise, except for one bit of each codeword
    llrs = magnitude * (1 - 2.0 * codewords)
    bits, words = rng.integers(0, 648, 40), np.arange(40)
    llrs[bits, words] = -200 * np.sign(llrs[bits, words])

    param.alg, param.maxIter = alg, 50
    decodedBits, _, frameErrors = decodeLDPC(llrs, param)

    assert not np.any(frameErrors)
    assert np.array_equal(decodedBits, codewords)
