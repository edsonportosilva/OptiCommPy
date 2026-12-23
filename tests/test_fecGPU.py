"""Tests of the GPU-based forward error correction."""
import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy", reason="CuPy is not installed")

from scipy.sparse import csr_matrix

import optic.comm.fec as fec
import optic.comm.fecGPU as fecGPU
from optic.utils import parameters

ALIST_FOLDER = os.path.join(os.path.dirname(fec.__file__), "ALIST", "")


def codeParameters(mode, n, R):
    param = parameters()
    param.mode, param.n, param.R, param.path = mode, n, R, ALIST_FOLDER

    if not os.path.isfile(f"{ALIST_FOLDER}LDPC_{mode}_{n}b_R{R[0]}{R[2]}.txt"):
        pytest.skip("ALIST files are not available")
    return param


def staircaseParameters(k=100, m=75):
    """Parameters of a small code with the structure of the DVB-S2 codes."""
    rng = np.random.default_rng(3)
    A = np.zeros((m, k), dtype=np.uint8)
    for col in range(k):
        A[rng.choice(m, 3, replace=False), col] = 1
    B = np.eye(m, dtype=np.uint8) + np.eye(m, k=-1, dtype=np.uint8)

    param = parameters()
    param.mode, param.n, param.H = "DVBS2", k + m, csr_matrix(np.hstack((A, B)))
    return param


def randomBits(k, N):
    return np.random.default_rng(0).integers(0, 2, (k, N))


def noisyLLRs(codewords, noiseVar):
    noise = np.random.default_rng(1).normal(0, np.sqrt(noiseVar), codewords.shape)
    return 2 * (1 - 2.0 * codewords + noise) / noiseVar


CODES = [
    ("IEEE_802.11nD2", 648, "1/2", 324),  # not triangularizable
    ("IEEE_802.11nD2", 648, "5/6", 540),
    ("AR4JA", 1280, "4/5", 1024),  # punctured
]


# numbers of codewords below, equal to and above multiples of the word size
@pytest.mark.parametrize("N", [1, 32, 45])
@pytest.mark.parametrize("mode, n, R, k", CODES)
def test_encoding_matches_the_cpu_version(mode, n, R, k, N):
    paramCPU, paramGPU = codeParameters(mode, n, R), codeParameters(mode, n, R)
    bits = randomBits(k, N)

    reference = fec.encodeLDPC(bits, paramCPU)
    # the second call uses the matrices stored in param
    for _ in range(2):
        assert np.array_equal(fecGPU.encodeLDPC(bits, paramGPU), reference)
    assert (paramCPU.H != paramGPU.H).nnz == 0


@pytest.mark.parametrize("k, m", [(100, 75), (40, 300), (64, 128)])
@pytest.mark.parametrize("N", [1, 32, 45])
def test_staircase_encoding_matches_the_cpu_version(k, m, N):
    param = staircaseParameters(k, m)
    bits = randomBits(k, N)

    codewords = fecGPU.encodeLDPC(bits, param)

    assert np.array_equal(codewords, fec.encodeLDPC(bits, param))
    assert not np.any((param.H.astype(int) @ codewords) % 2)


def test_encoding_uses_a_new_generator_matrix():
    rng = np.random.default_rng(0)
    bits = randomBits(40, 10)
    param = parameters()
    param.mode, param.n, param.H = "AR4JA", 100, csr_matrix((60, 100))

    for _ in range(2):
        P = rng.integers(0, 2, (40, 60), dtype=np.uint8)
        param.G = np.hstack((np.eye(40, dtype=np.uint8), P))
        expected = (param.G.T.astype(int) @ bits) % 2
        assert np.array_equal(fecGPU.encodeLDPC(bits, param), expected)


@pytest.mark.parametrize("k, n", [(5, 9), (33, 70), (64, 200)])
def test_encoder_with_general_generator_matrix(k, n):
    G = np.random.default_rng(2).integers(0, 2, (k, n), dtype=np.uint8)
    bits = randomBits(k, 40)

    expected = (G.T.astype(int) @ bits) % 2
    assert np.array_equal(fecGPU.encoder(G, bits, systematic=False), expected)


@pytest.mark.parametrize("m, n", [(1, 5), (20, 33), (50, 50), (70, 40), (40, 130)])
def test_gauss_elimination_matches_the_cpu_version(m, n):
    rng = np.random.default_rng(0)
    M = rng.integers(0, 2, (m, n), dtype=np.uint8)
    M[-1] = M[0]  # rank-deficient matrix, if m > 1
    M[:, 1] = 0  # column without pivot

    assert np.array_equal(fecGPU.gaussElim(M), fec.gaussElim(M))


@pytest.mark.parametrize("alg", ["SPA", "MSA"])
@pytest.mark.parametrize(
    "mode, n, R, k, noiseVar", [(*CODES[0], 0.6), (*CODES[1], 0.22), (*CODES[2], 0.33)]
)
def test_decoding_matches_the_cpu_version(mode, n, R, k, noiseVar, alg):
    param = codeParameters(mode, n, R)
    codewords = fec.encodeLDPC(randomBits(k, 60), param)
    llrs = noisyLLRs(codewords, noiseVar)
    param.alg, param.maxIter = alg, 20

    bitsCPU, llrsCPU, errorsCPU = fec.decodeLDPC(llrs, param)
    bitsGPU, llrsGPU, errorsGPU = fecGPU.decodeLDPC(llrs, param)
    decoded = errorsCPU == 0

    assert np.any(decoded)
    assert np.array_equal(errorsGPU, errorsCPU)
    assert np.array_equal(bitsGPU[:, decoded], bitsCPU[:, decoded])
    # equal LLRs also imply that both decoders stopped at the same iteration
    assert np.allclose(llrsGPU[:, decoded], llrsCPU[:, decoded], rtol=0.02, atol=0.05)
    assert bitsGPU.dtype == bitsCPU.dtype and llrsGPU.dtype == llrsCPU.dtype


@pytest.mark.parametrize("alg", ["SPA", "MSA"])
def test_decoding_does_not_depend_on_the_batches(alg):
    param = codeParameters(*CODES[0][:3])
    codewords = fecGPU.encodeLDPC(randomBits(324, 100), param)
    llrs = noisyLLRs(codewords, 0.65)
    param.alg, param.maxIter = alg, 30
    reference = fecGPU.decodeLDPC(llrs, param)

    assert 0 < np.sum(reference[2]) < 100  # there are decoded and failed codewords
    for batchSize in [1, 33, 100]:
        param.batchSize = batchSize
        for result, expected in zip(fecGPU.decodeLDPC(llrs, param), reference):
            assert np.array_equal(result, expected)


def test_decoding_does_not_depend_on_the_removal_of_decoded_codewords(monkeypatch):
    param = codeParameters(*CODES[0][:3])
    llrs = noisyLLRs(fecGPU.encodeLDPC(randomBits(324, 100), param), 0.65)
    reference = fecGPU.decodeLDPC(llrs, param)

    for ratio in [0, 1]:  # never, and as soon as possible
        monkeypatch.setattr(fecGPU, "COMPACT_RATIO", ratio)
        for result, expected in zip(fecGPU.decodeLDPC(llrs, param), reference):
            assert np.array_equal(result, expected)


@pytest.mark.parametrize("prec", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("alg", ["SPA", "MSA"])
def test_decoding_precisions(prec, alg):
    param = codeParameters(*CODES[0][:3])
    codewords = fecGPU.encodeLDPC(randomBits(324, 50), param)
    param.alg, param.prec = alg, prec

    decodedBits, llrs, frameErrors = fecGPU.decodeLDPC(noisyLLRs(codewords, 0.4), param)

    assert llrs.dtype == prec
    assert np.all(np.isfinite(llrs))
    assert not np.any(frameErrors)
    assert np.array_equal(decodedBits, codewords)


@pytest.mark.parametrize("prec", [np.float16, np.float32])
def test_min_sum_messages_do_not_overflow(prec):
    # the magnitude of the messages grows along the iterations if the decoding fails
    param = codeParameters(*CODES[0][:3])
    llrs = 200 * np.random.default_rng(0).choice([-1.0, 1.0], (648, 20))
    param.H, param.alg = fec.readAlist(ALIST_FOLDER + "LDPC_IEEE_802.11nD2_648b_R12.txt"), "MSA"
    param.prec, param.maxIter = prec, 200

    _, outputLLRs, frameErrors = fecGPU.decodeLDPC(llrs, param)

    assert np.all(frameErrors == 1)
    assert np.all(np.isfinite(outputLLRs))


def test_arrays_in_the_gpu_are_kept_in_the_gpu():
    param = codeParameters(*CODES[0][:3])
    bits = randomBits(324, 40)
    codewords = fecGPU.encodeLDPC(cp.asarray(bits), param)
    llrs = noisyLLRs(cp.asnumpy(codewords), 0.6)
    outputs = fecGPU.decodeLDPC(cp.asarray(llrs), param)

    assert isinstance(codewords, cp.ndarray)
    assert np.array_equal(cp.asnumpy(codewords), fecGPU.encodeLDPC(bits, param))
    for output, expected in zip(outputs, fecGPU.decodeLDPC(llrs, param)):
        assert isinstance(output, cp.ndarray)
        assert np.array_equal(cp.asnumpy(output), expected)


# the extended code has a check node connected to all bits
@pytest.mark.parametrize("m, extended", [(3, False), (4, True), (7, True)])
def test_hamming_codes(m, extended):
    paramCPU, paramGPU = parameters(), parameters()
    paramCPU.m = paramGPU.m = m
    paramCPU.extended = paramGPU.extended = extended
    bits = randomBits(2**m - m - 1, 20)

    codewords = fecGPU.encodeHamming(bits, paramGPU)
    assert np.array_equal(codewords, fec.encodeHamming(bits, paramCPU))

    llrs = 5 * (1 - 2.0 * codewords)
    llrs[2] *= -0.1  # one unreliable error per codeword
    for alg in ["SPA", "MSA"]:
        paramGPU.alg = alg
        decodedBits, _, frameErrors = fecGPU.decodeLDPC(llrs, paramGPU)
        assert not np.any(frameErrors)
        assert np.array_equal(decodedBits, codewords)


@pytest.mark.parametrize("name, value", [("alg", "XYZ"), ("prec", np.int32), ("H", None)])
def test_decoder_invalid_parameters(name, value):
    param = staircaseParameters()
    setattr(param, name, value)

    assert fecGPU.decodeLDPC(np.ones((175, 2)), param) == (None, None, None)


def test_encoder_invalid_parameters():
    param = parameters()
    param.mode = "XYZ"
    assert fecGPU.encodeLDPC(randomBits(10, 2), param) is None

    param.mode, param.path = "DVBS2", "missing/"
    assert fecGPU.encodeLDPC(randomBits(10, 2), param) is None
