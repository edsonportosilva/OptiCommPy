"""Tests of the probabilistic constellation shaping functions."""
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import optic.comm.fec as fec
from optic.comm.metrics import calcLLR, calcMetrics, monteCarloGMI, theoryGMI
from optic.comm.modulation import grayBitMap, grayMapping, unitPowerConst
from optic.comm.shaping import (
    decodeCCDM,
    decodePAS,
    demapPAS,
    encodeCCDM,
    encodePAS,
    entropy2shapingFactor,
    indexes2sequences,
    int2limbs,
    limbs2int,
    mapPAS,
    maxwellBoltzmann,
    numBitsCCDM,
    numSequences,
    pmf2composition,
    sequences2indexes,
    setupPAS,
)
from optic.models.channels import awgn
from optic.utils import parameters

# the LDPC tables are not installed with the package, so the ones of the repository are used
ALIST_FOLDER = f"{(Path(__file__).resolve().parents[1] / 'optic' / 'comm' / 'ALIST').as_posix()}/"


def params(**kwargs):
    param = parameters()
    for name, value in kwargs.items():
        setattr(param, name, value)
    return param


def entropy(pmf):
    pmf = pmf[pmf > 0]
    return -np.sum(pmf * np.log2(pmf))


def randomBits(shape, seed=0):
    return np.random.default_rng(seed).integers(0, 2, size=shape, dtype=np.uint8)


@pytest.mark.parametrize("scale", [1e-3, 1, 50])
@pytest.mark.parametrize("M, constType, H", [(4, "pam", 1.2), (8, "pam", 2.6), (64, "qam", 2.1), (64, "qam", 5.99)])
def test_shaping_factor_gives_the_entropy(M, constType, H, scale):
    constSymb = scale * grayMapping(M, constType)
    pmf = maxwellBoltzmann(constSymb, entropy2shapingFactor(constSymb, H))

    assert np.sum(pmf) == pytest.approx(1)
    assert entropy(pmf) == pytest.approx(H, abs=1e-6)


def test_uniform_distribution_has_zero_shaping_factor():
    assert entropy2shapingFactor(grayMapping(16, "qam"), 4) == 0


def test_composition_is_the_closest_to_the_distribution():
    pmf, n = np.array([0.5, 0.33, 0.12, 0.05]), 13
    divergences = {}
    for c in product(range(n + 1), repeat=3):
        if sum(c) <= n:
            q = np.array([*c, n - sum(c)]) / n
            divergences[(*c, n - sum(c))] = np.sum(q[q > 0] * np.log(q[q > 0] / pmf[q > 0]))

    assert tuple(pmf2composition(pmf, n)) == min(divergences, key=divergences.get)


@pytest.mark.parametrize("composition", [(2, 1), (3, 2, 2), (1, 4, 0, 2), (4,)])
def test_all_the_blocks_of_a_small_matcher(composition):
    k, n = numBitsCCDM(composition), sum(composition)
    bits = np.array(list(product([0, 1], repeat=k)), dtype=int).reshape(2**k, k).T
    symbInd = encodeCCDM(bits, composition)

    assert 2**k <= numSequences(composition) < 2 ** (k + 1)
    assert len(np.unique(symbInd, axis=1).T) == 2**k
    assert all(np.array_equal(np.bincount(s, minlength=len(composition)), composition) for s in symbInd.T)

    decoded, blockErrors = decodeCCDM(symbInd, composition)
    assert np.array_equal(decoded, bits)
    assert not np.any(blockErrors)

    # all the other sequences of symbols are detected
    allSeq = np.array(list(product(range(len(composition)), repeat=n))).T
    _, blockErrors = decodeCCDM(allSeq, composition)
    assert np.sum(blockErrors == 0) == 2**k


def test_long_blocks_are_inverted_exactly():
    composition = pmf2composition(maxwellBoltzmann(np.arange(-7, 8, 2), 0.03), 5000)
    k = numBitsCCDM(composition)
    bits = randomBits((k, 4))
    bits[:, 0], bits[:, 1] = 0, 1  # limits of the interval

    decoded, blockErrors = decodeCCDM(encodeCCDM(bits, composition), composition)

    assert np.array_equal(decoded, bits)
    assert not np.any(blockErrors)
    # the rate loss is positive and small
    assert 0 < entropy(composition / 5000) - k / 5000 < 0.02


def sequenceFromIndex(r, composition):
    """Reference of indexes2sequences, with Python integers."""
    remaining, W, sequence = [int(c) for c in composition], numSequences(composition), []
    for c in range(sum(remaining), 0, -1):
        for symb, count in enumerate(remaining):
            Wi = W * count // c
            if r < Wi:
                break
            r -= Wi
        sequence.append(symb)
        remaining[symb] -= 1
        W = Wi
    return sequence


@pytest.mark.parametrize("composition", [(20, 12), (1, 0, 63), (18, 104, 617, 341), (300, 1, 200, 7, 90, 0, 45, 3)])
def test_compiled_matcher_is_exact(composition):
    composition = np.array(composition)
    nSeq = numSequences(composition)
    nLimbs = nSeq.bit_length() // 32 + 1

    # first and last sequences, limits of the 32-bit limbs and random positions
    rng = np.random.default_rng(0)
    limits = [2**b + delta for b in range(32, nSeq.bit_length(), 32) for delta in (-1, 0, 1)]
    randomInd = [int.from_bytes(rng.bytes(4 * nLimbs), "little") % nSeq for _ in range(20)]
    indexes = [r for r in [0, 1, nSeq - 1, nSeq // 2, *limits, *randomInd] if r < nSeq]
    limbs = np.array([int2limbs(r, nLimbs) for r in indexes])

    symbInd = indexes2sequences(limbs, int2limbs(nSeq, nLimbs), composition)
    assert symbInd.T.tolist() == [sequenceFromIndex(r, composition) for r in indexes]

    recovered, blockErrors = sequences2indexes(symbInd, int2limbs(nSeq, nLimbs), composition)
    assert [limbs2int(limb) for limb in recovered] == indexes
    assert not np.any(blockErrors)


def test_invalid_symbols_are_detected():
    symbInd = np.array([[0, 0, 0], [0, 0, -1], [1, 5, 1]])
    assert decodeCCDM(symbInd, [2, 1])[1].tolist() == [0, 1, 1]


def test_wrong_symbol_is_detected():
    composition = np.array([50, 30, 20])
    symbInd = encodeCCDM(randomBits((numBitsCCDM(composition), 2)), composition)
    symbInd[10, 1] = (symbInd[10, 1] + 1) % 3

    assert decodeCCDM(symbInd, composition)[1].tolist() == [0, 1]


@pytest.mark.parametrize(
    "mode, n, R, M, constType",
    [
        ("IEEE_802.11nD2", 648, "5/6", 64, "qam"),
        ("IEEE_802.11nD2", 1944, "2/3", 8, "pam"),
        ("IEEE_802.11nD2", 1296, "1/2", 16, "qam"),
        ("IEEE_802.11nD2", 1296, "3/4", 256, "qam"),
        ("AR4JA", 1280, "4/5", 4, "pam"),
        ("AR4JA", 1280, "4/5", 16, "pam"),
        ("DVBS2", 64800, "5/6", 64, "qam"),
    ],
)
def test_transmission_with_ldpc_codes(mode, n, R, M, constType):
    m = int(np.log2(M))
    param = params(mode=mode, n=n, R=R, path=ALIST_FOLDER, M=M, constType=constType)
    param.entropy = 0.85 * m
    param.nDM = n // (m // 2 if constType == "qam" else m) // 2
    assert setupPAS(param) is param

    nWords = 3
    bits = randomBits((param.kPAS, nWords))
    infoBits = encodePAS(bits, param)
    codewords = fec.encodeLDPC(infoBits, param)
    symbTx = mapPAS(codewords, param)

    assert infoBits.shape == (param.kFEC, nWords)
    assert np.array_equal(codewords[: param.kFEC], infoBits)  # systematic code
    assert symbTx.size == nWords * n // m
    assert param.netRate == pytest.approx(param.kPAS * nWords / symbTx.size)

    # the amplitudes of each block have exactly the desired composition
    quadratures = np.stack((symbTx.real, symbTx.imag)) if constType == "qam" else symbTx
    levels = grayMapping(len(param.composition) * 2, "pam")[: len(param.composition)]
    counts = [np.sum(np.isclose(np.abs(quadratures), abs(level))) for level in levels]
    assert np.array_equal(counts, param.composition * param.nBlocksDM * nWords)

    # channel with low noise
    constSymb, pmf, Es = unitPowerConst(M, constType, param.pmf)
    paramCh = params(snr=6.02 * m / (1 if constType == "qam" else 0.5) + 3, seed=1)
    paramCh.complexNoise = constType == "qam"
    symbRx = awgn(symbTx / np.sqrt(Es), paramCh)
    noiseVar = 10 ** (-paramCh.snr / 10) * (1 if constType == "qam" else 2)

    llrs = demapPAS(calcLLR(symbRx, noiseVar, constSymb, grayBitMap(M), pmf), param)
    assert np.mean((llrs < 0) != codewords) < 0.02

    decodedBits, _, frameErrors = fec.decodeLDPC(llrs, param)
    for decoded in (decodedBits, decodedBits[: param.kFEC]):
        bitsRx, blockErrors = decodePAS(decoded, param)
        assert np.array_equal(bitsRx, bits)
        assert blockErrors.shape == (param.nBlocksDM, nWords)
        assert not np.any(blockErrors)


def test_transmission_with_hamming_code():
    param = params(m=4, extended=True)  # (16, 11) code
    fec.encodeHamming(np.zeros((11, 1), dtype=np.uint8), param)
    param.M, param.constType, param.entropy = 4, "pam", 1.8
    setupPAS(param)

    bits = randomBits((param.kPAS, 20))
    codewords = fec.encodeHamming(encodePAS(bits, param), param)
    symbTx = mapPAS(codewords, param)
    llrs = calcLLR(symbTx, 0.1, grayMapping(4, "pam"), grayBitMap(4), param.pmf)

    assert np.array_equal(demapPAS(llrs, param) < 0, codewords)
    assert np.array_equal(decodePAS(codewords, param)[0], bits)


@pytest.mark.parametrize("M, constType", [(8, "pam"), (64, "qam")])
def test_probabilities_and_gmi_of_the_symbols(M, constType):
    param = setupPAS(params(M=M, constType=constType, entropy=0.8 * np.log2(M), nDM=2160))
    # the signs of the parity bits are replaced by random ones
    codewords = randomBits((param.n, 4))
    codewords[: param.kFEC] = encodePAS(randomBits((param.kPAS, 4), 1), param)
    symbTx = mapPAS(codewords, param)

    constSymb, pmf, Es = unitPowerConst(M, constType, param.pmf)
    freqs = [np.mean(np.isclose(symbTx, symb)) for symb in grayMapping(M, constType)]
    assert np.allclose(freqs, pmf, atol=0.005)
    assert entropy(pmf) == pytest.approx(param.entropy)
    assert param.entropy == pytest.approx(0.8 * np.log2(M), abs=0.01)

    snr = 14
    symbRx = awgn(symbTx / np.sqrt(Es), params(snr=snr, complexNoise=constType == "qam", seed=2))
    GMI, NGMI = monteCarloGMI(symbRx, symbTx, M, constType, pmf)

    if constType == "pam":
        assert GMI[0] == pytest.approx(theoryGMI(M, constType, snr, pX=pmf), abs=0.02)
    assert NGMI[0] == pytest.approx(1 - (param.entropy - GMI[0]) / np.log2(M))

    # calcMetrics uses the same definition, for the measured and for the theoretical values
    results = calcMetrics(symbRx, symbTx / np.sqrt(Es), params(M=M, constType=constType, pmf=pmf, metrics=["GMI", "NGMI"]))
    assert results["NGMI"][0] == pytest.approx(NGMI[0], abs=1e-3)
    assert results["theory"]["NGMI"][0] == pytest.approx(NGMI[0], abs=5e-3)


def test_net_rate_without_rate_loss():
    param = setupPAS(params(M=64, entropy=5, n=64800, R="5/6"))
    assert param.netRate == pytest.approx(5 - 6 * (1 - 5 / 6), abs=0.01)
    assert param.netRate < param.entropy - 1


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: entropy2shapingFactor(grayMapping(16, "qam"), 2), "entropy should be"),
        (lambda: entropy2shapingFactor(grayMapping(16, "qam"), 4.5), "entropy should be"),
        (lambda: encodeCCDM(np.zeros((3, 1), dtype=int), [2, 1]), "bits should have"),
        (lambda: decodeCCDM(np.zeros((4, 1), dtype=int), [2, 1]), "symbols should have"),
        (lambda: setupPAS(params(constType="psk")), "Invalid constType"),
        (lambda: setupPAS(params(M=32)), "Invalid modulation order"),
        (lambda: setupPAS(params(M=2, constType="pam")), "Invalid modulation order"),
        (lambda: setupPAS(params(n=1280, R="4/5")), "multiple of log2(M)"),
        (lambda: setupPAS(params(R="1/2")), "at least 2/3"),
        (lambda: setupPAS(params(nDM=1001)), "nDM = 1001"),
        (lambda: setupPAS(params(entropy=7)), "entropy should be"),
        (lambda: encodePAS(np.zeros((3, 1)), setupPAS(params())), "data bits should"),
        (lambda: mapPAS(np.zeros((3, 1)), setupPAS(params())), "codewords should"),
        (lambda: demapPAS(np.zeros(3), setupPAS(params())), "number of LLRs"),
        (lambda: decodePAS(np.zeros((3, 1)), setupPAS(params())), "decoded bits should"),
    ],
)
def test_error_is_logged_and_none_is_returned(call, message, caplog):
    assert call() is None
    assert message in caplog.text
