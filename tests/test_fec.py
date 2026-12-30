"""Tests of the forward error correction functions."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix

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
    rng = np.random.default_rng(0)
    codewords = fec.encodeLDPC(rng.integers(0, 2, (324, 40), dtype=np.uint8), param)

    # LLRs of a channel with low noise, except for one bit of each codeword
    llrs = magnitude * (1 - 2.0 * codewords)
    bits, words = rng.integers(0, 648, 40), np.arange(40)
    llrs[bits, words] = -200 * np.sign(llrs[bits, words])

    param.alg, param.maxIter = alg, 50
    decodedBits, _, frameErrors = decodeLDPC(llrs, param)

    assert not np.any(frameErrors)
    assert np.array_equal(decodedBits, codewords)


@pytest.mark.parametrize("matrixType", [np.array, csr_matrix, csc_matrix, coo_matrix])
def test_compressed_alist_files(tmp_path, matrixType):
    # column 2 has more elements than the others, so their lists are padded with zeros
    reference = np.array([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]], dtype=np.uint8)
    H = matrixType(reference)
    fec.writeAlist(H, tmp_path / "H1.txt")
    fec.writeAlist(H, tmp_path / "H2.txt.xz")

    # H2.txt is found in the compressed file
    for name in ["H1.txt", "H2.txt.xz", "H2.txt"]:
        assert np.array_equal(fec.readAlist(tmp_path / name).toarray(), reference)
        info = fec.parseAlist(tmp_path / name)
        assert (info["n"], info["m"], info["max_col_w"], info["max_row_w"]) == (5, 2, 2, 3)

    with fec.openAlist(tmp_path / "H1.txt") as f1, fec.openAlist(tmp_path / "H2.txt.xz") as f2:
        assert f1.read() == f2.read()
    with pytest.raises(FileNotFoundError):
        fec.readAlist(tmp_path / "H3.txt")


@pytest.mark.parametrize(
    "mode, n, R", [("DVBS2", 64800, "9/10"), ("IEEE_802.11nD2", 648, "1/2"), ("AR4JA", 1280, "4/5")]
)
def test_codes_are_installed_with_the_package(mode, n, R):
    param = parameters()
    param.mode, param.n, param.R = mode, n, R
    num, den = map(int, R.split("/"))
    bits = np.random.default_rng(0).integers(0, 2, (n * num // den, 2), dtype=np.uint8)
    codewords = fec.encodeLDPC(bits, param)

    assert codewords.shape == (n, 2)
    assert np.array_equal(codewords[: len(bits)], bits)


def test_summary_of_the_installed_codes(capsys):
    fec.summarizeAlistFolder()
    summary = capsys.readouterr().out

    assert "LDPC_DVBS2_64800b_R45.txt.xz" in summary
    assert "Failed" not in summary
