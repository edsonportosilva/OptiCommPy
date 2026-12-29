"""Tests of the GPU-based probabilistic constellation shaping."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy", reason="CuPy is not installed")

import optic.comm.shaping as shaping
import optic.comm.shapingGPU as shapingGPU
from optic.utils import parameters


def randomBits(k, N, seed=0):
    return np.random.default_rng(seed).integers(0, 2, (k, N)).astype(np.uint8)


def int2bits(d, k):
    """Bits of an integer, with the most significant one first."""
    return [(d >> j) & 1 for j in range(k - 1, -1, -1)]


COMPOSITIONS = [
    [5],  # single sequence, i.e. no bits
    [1, 1],
    [2, 1],
    [0, 3, 0, 1],  # symbols that are not used
    [4, 4, 4, 4],
    [30, 18, 9, 3],
    [18, 104, 617, 341],
    [1500, 1200, 300],
    list(range(16)),
]


@pytest.mark.parametrize("composition", COMPOSITIONS)
@pytest.mark.parametrize("N", [1, 150])
def test_matcher_gives_the_results_of_the_cpu_version(composition, N):
    composition = np.array(composition)
    bits = randomBits(shaping.numBitsCCDM(composition), N)

    symbInd = shapingGPU.encodeCCDM(bits, composition)
    assert np.array_equal(symbInd, shaping.encodeCCDM(bits, composition))

    bitsRx, blockErrors = shapingGPU.decodeCCDM(symbInd, composition)
    assert np.array_equal(bitsRx, bits)
    assert not np.any(blockErrors)


@pytest.mark.parametrize("composition", [[18, 104, 617, 341], [300, 1, 200], [64, 64, 64, 64]])
def test_sequences_at_the_limits_of_the_intervals(composition):
    # positions r next to W*C/c, where the symbol cannot be chosen with floating-point numbers
    composition = np.array(composition)
    nSeq, n = shaping.numSequences(composition), int(np.sum(composition))
    k = shaping.numBitsCCDM(composition)

    values = [0, 2**k - 1]
    for smaller in np.cumsum(composition)[:-1]:
        r = nSeq * int(smaller) // n
        d = -((-r << k) // nSeq)
        values += [v for v in (d - 1, d, d + 1) if 0 <= v < 2**k]

    bits = np.array([int2bits(d, k) for d in values], dtype=np.uint8).T
    symbInd = shapingGPU.encodeCCDM(bits, composition)
    assert np.array_equal(symbInd, shaping.encodeCCDM(bits, composition))
    assert len(np.unique(symbInd[0])) == len(composition)
    assert np.array_equal(shapingGPU.decodeCCDM(symbInd, composition)[0], bits)


@pytest.mark.parametrize("composition", [[2, 1], [3, 2, 2], [18, 104, 617, 341]])
def test_detected_errors_are_the_ones_of_the_cpu_version(composition):
    composition = np.array(composition)
    N = 200
    rng = np.random.default_rng(1)
    # random orders of the symbols, some of which are not outputs of the encoder
    symbInd = np.array([rng.permutation(np.repeat(np.arange(len(composition)), composition)) for _ in range(N)]).T
    symbInd[0, :50] = rng.integers(-1, len(composition) + 1, 50)  # wrong or invalid symbols

    bits, blockErrors = shaping.decodeCCDM(symbInd, composition)
    bitsGPU, blockErrorsGPU = shapingGPU.decodeCCDM(symbInd, composition)

    assert 0 < np.sum(blockErrors) < N
    assert np.array_equal(blockErrorsGPU, blockErrors)
    assert np.array_equal(bitsGPU, bits)


def test_batches_and_launches_do_not_change_the_results(monkeypatch):
    composition = np.array([40, 30, 20, 10])
    bits = randomBits(shaping.numBitsCCDM(composition), 150)
    reference = shaping.encodeCCDM(bits, composition)

    monkeypatch.setattr(shapingGPU, "BATCH_SYMBOLS", 1000)
    monkeypatch.setattr(shapingGPU, "LAUNCH_WORK", 50)

    symbInd = shapingGPU.encodeCCDM(bits, composition)
    assert np.array_equal(symbInd, reference)
    assert np.array_equal(shapingGPU.decodeCCDM(symbInd, composition)[0], bits)


@pytest.mark.parametrize(
    "M, constType, n, R, nDM",
    [(16, "qam", 1296, "1/2", None), (64, "qam", 648, "5/6", 54), (1024, "qam", 64800, "9/10", 1080), (8, "pam", 1944, "2/3", 81)],
)
@pytest.mark.parametrize("xp", [np, cp])
def test_pas_gives_the_results_of_the_cpu_version(M, constType, n, R, nDM, xp):
    param = parameters()
    param.M, param.constType, param.n, param.R, param.nDM = M, constType, n, R, nDM
    param.entropy = 0.85 * np.log2(M)
    param = shaping.setupPAS(param)

    N = 3
    bits = randomBits(param.kPAS, N)
    codewords = np.vstack((shaping.encodePAS(bits, param), randomBits(n - param.kFEC, N)))
    llrs = np.random.default_rng(2).normal(size=n * N)

    infoBits = shapingGPU.encodePAS(xp.asarray(bits), param)
    symb = shapingGPU.mapPAS(xp.asarray(codewords), param)
    ordered = shapingGPU.demapPAS(xp.asarray(llrs), param)

    # the outputs are in the same memory as the inputs
    for output in (infoBits, symb, ordered):
        assert isinstance(output, xp.ndarray)

    assert np.array_equal(cp.asnumpy(infoBits), codewords[: param.kFEC])
    assert np.array_equal(cp.asnumpy(symb), shaping.mapPAS(codewords, param))
    assert np.array_equal(cp.asnumpy(ordered), shaping.demapPAS(llrs, param))

    codewords[5, 0] ^= 1  # error in a block of the first codeword
    for decoded in (codewords, codewords[: param.kFEC]):
        outputs = shapingGPU.decodePAS(xp.asarray(decoded), param)
        for output, reference in zip(outputs, shaping.decodePAS(decoded, param)):
            assert isinstance(output, xp.ndarray)
            assert np.array_equal(cp.asnumpy(output), reference)


def test_invalid_inputs_are_logged(caplog):
    param = parameters()
    param.M, param.n, param.R = 64, 648, "5/6"
    param = shaping.setupPAS(param)
    wrong = np.zeros((7, 2), dtype=np.uint8)

    assert shapingGPU.encodeCCDM(wrong, np.array([2, 1])) is None
    assert shapingGPU.decodeCCDM(wrong, np.array([2, 1])) is None
    assert shapingGPU.encodePAS(wrong, param) is None
    assert shapingGPU.mapPAS(wrong, param) is None
    assert shapingGPU.demapPAS(wrong, param) is None
    assert shapingGPU.decodePAS(wrong, param) is None
    assert len(caplog.records) == 6
