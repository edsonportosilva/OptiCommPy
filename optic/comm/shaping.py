"""
===============================================================
Probabilistic constellation shaping (:mod:`optic.comm.shaping`)
===============================================================

.. autosummary::
   :toctree: generated/

   maxwellBoltzmann         -- Maxwell-Boltzmann distribution of the symbols of a constellation.
   entropy2shapingFactor    -- Shaping factor of the Maxwell-Boltzmann distribution with a given entropy.
   pmf2composition          -- Quantize a distribution to the number of occurrences of each symbol in a block.
   numSequences             -- Number of distinct sequences with a given composition.
   numBitsCCDM              -- Number of bits transmitted per block of a CCDM.
   encodeCCDM               -- Direct distribution matcher: map uniform bits to shaped symbols.
   decodeCCDM               -- Inverse distribution matcher: recover the bits from the shaped symbols.
   int2limbs                -- Represent a large integer by an array of 32-bit digits.
   limbs2int                -- Convert an array of 32-bit digits to a Python integer.
   divideLimbs              -- Divide a large integer by a small one.
   indexes2sequences        -- Find the sequences of symbols with given positions in the lexicographic order.
   sequences2indexes        -- Find the positions of sequences of symbols in the lexicographic order.
   setupPAS                 -- Calculate the parameters of a PAS system from the ones of the FEC code.
   encodePAS                -- Map data bits to the information bits of the FEC encoder of a PAS system.
   mapPAS                   -- Map FEC codewords to PAM or QAM symbols with shaped amplitudes.
   demapPAS                 -- Reorder the LLRs of the received symbols into FEC codewords.
   decodePAS                -- Recover the data bits from the bits decoded by the FEC of a PAS system.
"""

"""Probabilistic constellation shaping."""
import logging as logg
from math import factorial

import numpy as np
from numba import njit, prange

from optic.comm.modulation import demap, grayBitMap, grayMapping, modulateGray
from optic.utils import bitarray2dec


def maxwellBoltzmann(constSymb, shapingFactor):
    r"""
    Calculate the Maxwell-Boltzmann distribution of the symbols of a constellation.

    Parameters
    ----------
    constSymb : np.array
        Constellation symbols.
    shapingFactor : float
        Shaping factor, :math:`\lambda \geq 0`. It depends on the scale of `constSymb`.

    Returns
    -------
    np.array
        Probabilities of the symbols, in the order of `constSymb`.

    Notes
    -----
    The probability of each symbol decreases exponentially with its energy,

    .. math::
        p(x) = \frac{e^{-\lambda|x|^2}}{\sum_{x' \in \mathcal{X}} e^{-\lambda|x'|^2}}. \tag{1}

    Among all the distributions with the same entropy, it is the one with the lowest average
    energy. The case :math:`\lambda = 0` is the uniform distribution.

    Examples
    --------
    >>> maxwellBoltzmann(np.array([1, 3]), 0.1).round(3)
    array([0.69, 0.31])

    References
    ----------
    [1] F. R. Kschischang and S. Pasupathy, "Optimal nonuniform signaling for Gaussian channels," IEEE Transactions on Information Theory, vol. 39, no. 3, pp. 913-929, May 1993.
    """
    energy = np.abs(np.asarray(constSymb).ravel()).astype(np.float64) ** 2
    # the lowest energy is subtracted to avoid the underflow of all the exponentials
    weights = np.exp(-shapingFactor * (energy - np.min(energy)))

    return weights / np.sum(weights)


def entropy2shapingFactor(constSymb, entropy, tol=1e-10):
    r"""
    Find the shaping factor of the Maxwell-Boltzmann distribution with a given entropy.

    Parameters
    ----------
    constSymb : np.array
        Constellation symbols.
    entropy : float
        Entropy of the symbols in bits.
    tol : float, optional
        Relative tolerance of the shaping factor. The default is 1e-10.

    Returns
    -------
    float
        Shaping factor (see :func:`maxwellBoltzmann`), or None if the entropy cannot be obtained
        (the error is logged).

    Notes
    -----
    The entropy :math:`H(\lambda) = -\sum_x p(x)\log_2 p(x)` decreases monotonically with the
    shaping factor :math:`\lambda`, from :math:`\log_2 M` (uniform distribution) to
    :math:`\log_2 M_0`, where :math:`M_0` is the number of symbols with the lowest energy, e.g.
    2 for pulse amplitude modulation (PAM) and 4 for quadrature amplitude modulation (QAM).
    Hence, the solution is unique and is found by bisection: the interval that contains it is
    divided by two in each iteration.
    """
    energy = np.abs(np.asarray(constSymb).ravel()).astype(np.float64) ** 2
    maxEntropy = np.log2(energy.size)
    minEntropy = np.log2(np.sum(np.isclose(energy, np.min(energy))))

    if np.isclose(entropy, maxEntropy, rtol=0, atol=1e-9):
        return 0.0
    if not minEntropy < entropy < maxEntropy:
        logg.error(
            f"The entropy should be between {minEntropy:.2f} and {maxEntropy:.2f} bits, but it is {entropy}."
        )
        return None

    low, high = 0.0, 1 / np.max(energy)
    bracketed = False  # is the solution between low and high?

    while not bracketed or high - low > tol * high:
        middle = (low + high) / 2 if bracketed else high
        pmf = maxwellBoltzmann(constSymb, middle)
        pmf = pmf[pmf > 0]

        if -np.sum(pmf * np.log2(pmf)) > entropy:
            low = middle  # not enough shaping
            high = high if bracketed else 2 * high
        else:
            high = middle
            bracketed = True

    return (low + high) / 2


@njit(cache=True)
def pmf2composition(pmf, n):
    r"""
    Quantize a distribution to the number of occurrences of each symbol in a block.

    Parameters
    ----------
    pmf : np.array of float
        Probabilities of the symbols.
    n : int
        Number of symbols of the block.

    Returns
    -------
    composition : np.array of int
        Number of occurrences :math:`n_i` of each symbol, whose sum is `n`.

    Notes
    -----
    The composition minimizes the Kullback-Leibler divergence between the distribution of the
    symbols of the block, :math:`n_i/n`, and the desired one, :math:`p_i`,

    .. math::
        D = \sum_i \frac{n_i}{n}\log\frac{n_i/n}{p_i}
        = \frac{1}{n}\sum_i\left(n_i\log n_i - n_i\log p_i\right) - \log n. \tag{1}

    Each term of the sum is a convex function of :math:`n_i`. Hence, the optimum is found by a
    greedy algorithm: starting from an empty block, the :math:`n` symbols are added one at a
    time, always choosing the one that causes the smallest increase of the sum,

    .. math::
        \Delta_i = (n_i + 1)\log(n_i + 1) - n_i\log n_i - \log p_i. \tag{2}

    Examples
    --------
    >>> pmf2composition(np.array([0.69, 0.31]), 10)
    array([7, 3])

    References
    ----------
    [1] G. Böcherer and B. C. Geiger, "Optimal Quantization for Distribution Synthesis," IEEE Transactions on Information Theory, vol. 62, no. 11, pp. 6162-6172, Nov. 2016.
    """
    composition = np.zeros(pmf.size, dtype=np.int64)

    for _ in range(n):
        minIncrease = np.inf
        best = 0
        for i in range(pmf.size):
            if pmf[i] > 0:
                c = composition[i]
                increase = (c + 1) * np.log(c + 1.0) - np.log(pmf[i])
                if c > 0:
                    increase -= c * np.log(float(c))
                if increase < minIncrease:
                    minIncrease = increase
                    best = i
        composition[best] += 1

    return composition


def numSequences(composition):
    r"""
    Calculate the number of distinct sequences with a given composition.

    Parameters
    ----------
    composition : np.array of int
        Number of occurrences :math:`n_i` of each symbol in the sequence.

    Returns
    -------
    int
        Exact number of sequences, as a Python integer of arbitrary size.

    Notes
    -----
    It is the multinomial coefficient

    .. math::
        N_{seq} = \frac{n!}{\prod_i n_i!}, \qquad n = \sum_i n_i. \tag{1}

    For example, the composition (2, 1) has the 3 sequences 001, 010 and 100.
    """
    composition = [int(c) for c in composition]
    count = factorial(sum(composition))
    for c in composition:
        count //= factorial(c)

    return count


def numBitsCCDM(composition):
    r"""
    Calculate the number of bits per block of a constant composition distribution matcher.

    Parameters
    ----------
    composition : np.array of int
        Number of occurrences :math:`n_i` of each symbol in the block.

    Returns
    -------
    int
        Number of bits per block, :math:`k`.

    Notes
    -----
    A constant composition distribution matcher (CCDM) associates each sequence of :math:`k`
    bits with a distinct sequence of the composition. Hence, :math:`2^k` cannot be larger than
    the number of sequences (see :func:`numSequences`), and

    .. math::
        k = \left\lfloor \log_2 \frac{n!}{\prod_i n_i!} \right\rfloor. \tag{1}

    The rate :math:`k/n` is lower than the entropy :math:`H` of the distribution :math:`n_i/n`.
    The difference, :math:`H - k/n`, is the rate loss, which tends to zero as :math:`n`
    increases.

    References
    ----------
    [1] P. Schulte and G. Böcherer, "Constant Composition Distribution Matching," IEEE Transactions on Information Theory, vol. 62, no. 1, pp. 430-434, Jan. 2016.
    """
    return numSequences(composition).bit_length() - 1


def int2limbs(x, nLimbs):
    r"""
    Represent a large non-negative integer by an array of 32-bit digits (limbs).

    Parameters
    ----------
    x : int
        Integer, smaller than :math:`2^{32\,nLimbs}`.
    nLimbs : int
        Number of limbs.

    Returns
    -------
    np.array of uint64, of shape (nLimbs,)
        Limbs of the integer, with the least significant one first.

    Notes
    -----
    Numba only has integers of up to 64 bits. Larger ones are represented by their digits in the
    base :math:`B = 2^{32}`,

    .. math::
        x = \sum_{i} x_i\,B^i, \qquad 0 \leq x_i < B, \tag{1}

    and the operations are performed digit by digit, as in the calculations by hand. Each digit
    of 32 bits is stored in a variable of 64 bits, so that the product of two digits, plus a
    carry, does not overflow.

    Examples
    --------
    >>> int2limbs(2**32 + 5, 3).tolist()
    [5, 1, 0]
    """
    return np.frombuffer(x.to_bytes(4 * nLimbs, "little"), dtype="<u4").astype(np.uint64)


def limbs2int(limbs):
    """
    Convert an array of 32-bit digits (limbs) to a Python integer.

    Parameters
    ----------
    limbs : np.array of uint64
        Limbs of the integer, with the least significant one first (see :func:`int2limbs`).

    Returns
    -------
    int
        Integer represented by the limbs.
    """
    return int.from_bytes(limbs.astype("<u4").tobytes(), "little")


@njit(cache=True)
def divideLimbs(x, divisor, quotient, size):
    r"""
    Divide a large integer by a small one.

    Parameters
    ----------
    x : np.array of uint64
        Limbs of the dividend, with the least significant one first (see :func:`int2limbs`).
    divisor : np.uint64
        Divisor, smaller than :math:`2^{32}`.
    quotient : np.array of uint64
        Array where the limbs of the quotient are written.
    size : int
        Number of limbs of `x` that are used. The other ones are assumed to be zero.

    Returns
    -------
    remainder : np.uint64
        Remainder of the division.

    Notes
    -----
    This is the long division: starting from the most significant digit, the remainder of each
    step is put before the next digit. As the remainder is smaller than the divisor, the partial
    dividend has at most 64 bits.
    """
    shift = np.uint64(32)
    remainder = np.uint64(0)

    for i in range(size - 1, -1, -1):
        partial = (remainder << shift) | x[i]
        quotient[i] = partial // divisor
        remainder = partial - quotient[i] * divisor

    return remainder


@njit(parallel=True, cache=True)
def indexes2sequences(indexes, nSeq, composition):
    r"""
    Find the sequences of symbols with given positions in the lexicographic order.

    Parameters
    ----------
    indexes : np.array of uint64, of shape (N, nLimbs)
        Limbs of the position :math:`r` of each sequence, from 0 to :math:`N_{seq} - 1` (see
        :func:`int2limbs`).
    nSeq : np.array of uint64, of shape (nLimbs,)
        Limbs of the number of sequences with the composition, :math:`N_{seq}`.
    composition : np.array of int64, of shape (A,)
        Number of occurrences of each symbol.

    Returns
    -------
    symbInd : np.array of int64, of shape (n, N)
        Indexes of the symbols. Each column is a sequence.

    Notes
    -----
    This is the main loop of :func:`encodeCCDM`, where the algorithm and the notation are
    described. The sequences are processed in parallel.

    **Single division per symbol.** The number of sequences whose next symbol is :math:`i` is
    :math:`W_i = W c_i/c`. The division is the slowest operation, and it is not repeated for each
    symbol: with :math:`W = Q\,c + \rho`, where :math:`Q` is the quotient and :math:`\rho` the
    remainder,

    .. math::
        W_i = Q\,c_i + \frac{\rho\,c_i}{c}. \tag{1}

    Since :math:`W_i` is an integer, the second term is also an integer. It is smaller than
    :math:`c`, i.e. it fits in 64 bits.

    **Decreasing size.** The number of sequences :math:`W` decreases with each symbol, and
    :math:`r < W`. Hence, the most significant limbs become zero, and are discarded.
    """
    nBlocks, nLimbs = indexes.shape
    n = np.sum(composition)
    symbInd = np.zeros((n, nBlocks), dtype=np.int64)
    shift, mask = np.uint64(32), np.uint64(0xFFFFFFFF)

    for indBlock in prange(nBlocks):
        r = indexes[indBlock].copy()
        W = nSeq.copy()  # sequences compatible with the symbols already chosen
        Q = np.zeros(nLimbs, dtype=np.uint64)
        Wi = np.zeros(nLimbs, dtype=np.uint64)
        remaining = composition.copy()  # symbols not used yet
        size = nLimbs

        for pos in range(n):
            while size > 1 and W[size - 1] == 0:
                size -= 1

            c = np.uint64(n - pos)
            remainder = divideLimbs(W, c, Q, size)

            for symb in range(composition.size):
                count = np.uint64(remaining[symb])
                if count == 0:
                    continue

                # Wi = Q*count + remainder*count/c, Eq. (1)
                carry = remainder * count // c
                for i in range(size):
                    carry += Q[i] * count
                    Wi[i] = carry & mask
                    carry >>= shift

                # compare r and Wi, from the most significant limb
                i = size - 1
                while i > 0 and r[i] == Wi[i]:
                    i -= 1
                if r[i] < Wi[i]:
                    symbInd[pos, indBlock] = symb
                    remaining[symb] -= 1
                    W[:size] = Wi[:size]
                    break

                # skip the sequences whose next symbol is symb: r = r - Wi
                borrow = np.uint64(0)
                for i in range(size):
                    subtrahend = Wi[i] + borrow
                    borrow = np.uint64(1) if r[i] < subtrahend else np.uint64(0)
                    r[i] = (r[i] + (borrow << shift)) - subtrahend

    return symbInd


@njit(parallel=True, cache=True)
def sequences2indexes(symbInd, nSeq, composition):
    r"""
    Find the positions of sequences of symbols in the lexicographic order.

    Parameters
    ----------
    symbInd : np.array of int64, of shape (n, N)
        Indexes of the symbols. Each column is a sequence.
    nSeq : np.array of uint64, of shape (nLimbs,)
        Limbs of the number of sequences with the composition (see :func:`int2limbs`).
    composition : np.array of int64, of shape (A,)
        Number of occurrences of each symbol.

    Returns
    -------
    indexes : np.array of uint64, of shape (N, nLimbs)
        Limbs of the position :math:`r` of each sequence.
    blockErrors : np.array of int64, of shape (N,)
        Flags of the sequences that do not have the composition (1), whose positions are not
        valid.

    Notes
    -----
    This is the inverse of :func:`indexes2sequences`, and the main loop of :func:`decodeCCDM`.
    For each symbol :math:`s`, the sequences that have a smaller symbol in the same position are
    counted. With :math:`W = Q\,c + \rho` and :math:`C_s = \sum_{i<s} c_i`, their number is

    .. math::
        W\,\frac{C_s}{c} = Q\,C_s + \frac{\rho\,C_s}{c}, \tag{1}

    which is added to :math:`r`. Then, :math:`W` is updated to :math:`Q c_s + \rho c_s/c`.
    """
    n, nBlocks = symbInd.shape
    nLimbs = nSeq.size
    indexes = np.zeros((nBlocks, nLimbs), dtype=np.uint64)
    blockErrors = np.zeros(nBlocks, dtype=np.int64)
    shift, mask = np.uint64(32), np.uint64(0xFFFFFFFF)

    for indBlock in prange(nBlocks):
        r = np.zeros(nLimbs, dtype=np.uint64)
        W = nSeq.copy()
        Q = np.zeros(nLimbs, dtype=np.uint64)
        remaining = composition.copy()
        size = nLimbs

        for pos in range(n):
            symb = symbInd[pos, indBlock]
            if symb < 0 or symb >= composition.size or remaining[symb] == 0:
                blockErrors[indBlock] = 1  # more occurrences than the ones of the composition
                break

            while size > 1 and W[size - 1] == 0:
                size -= 1

            c = np.uint64(n - pos)
            remainder = divideLimbs(W, c, Q, size)
            count = np.uint64(remaining[symb])
            smaller = np.uint64(np.sum(remaining[:symb]))

            # r = r + Q*smaller + remainder*smaller/c, Eq. (1), and W = Q*count + remainder*count/c
            carryR = remainder * smaller // c
            carryW = remainder * count // c
            for i in range(size):
                carryR += Q[i] * smaller + r[i]
                r[i] = carryR & mask
                carryR >>= shift
                carryW += Q[i] * count
                W[i] = carryW & mask
                carryW >>= shift
            i = size
            while carryR > 0 and i < nLimbs:  # the sum may change the limbs that W does not use
                carryR += r[i]
                r[i] = carryR & mask
                carryR >>= shift
                i += 1

            remaining[symb] -= 1

        indexes[indBlock] = r

    return indexes, blockErrors


def encodeCCDM(bits, composition):
    r"""
    Map uniform bits to shaped symbols with a constant composition distribution matcher.

    Parameters
    ----------
    bits : np.array of shape (k, N)
        Uniformly distributed bits. Each column is a block of :math:`k` bits, given by
        :func:`numBitsCCDM`.
    composition : np.array of int, of shape (A,)
        Number of occurrences of each one of the A symbols in all the output blocks.

    Returns
    -------
    symbInd : np.array of shape (n, N)
        Indexes of the symbols, from 0 to A - 1. Each column is a block of
        :math:`n = \sum_i n_i` symbols. None if the input is invalid (the error is logged).

    Notes
    -----
    In the constant composition distribution matcher (CCDM), the symbol :math:`i` occurs exactly
    :math:`n_i` times in every block. Only the order of the symbols depends on the bits.

    **Encoding.** There are :math:`N_{seq}` sequences with this composition, and a table with all
    of them would be too large. Instead, the CCDM uses arithmetic coding. The sequences are
    numbered from 0 to :math:`N_{seq} - 1` in lexicographic order, and the integer :math:`d`
    represented by the :math:`k` bits selects the sequence of number

    .. math::
        r = \left\lfloor \frac{d\,N_{seq}}{2^k} \right\rfloor. \tag{1}

    Since :math:`N_{seq} \geq 2^k`, two different values of :math:`d` never select the same
    sequence. The symbols are then obtained one at a time. If there are :math:`W` sequences
    compatible with the symbols already chosen, and :math:`c_i` of the :math:`c` remaining
    symbols are equal to :math:`i`, the number of these sequences whose next symbol is
    :math:`i` is

    .. math::
        W_i = W\,\frac{c_i}{c}, \tag{2}

    which is always an integer. The next symbol is the one whose interval, of length
    :math:`W_i`, contains :math:`r`.

    **Example.** For the composition (2, 1), the sequences are 001, 010 and 100, numbered 0, 1
    and 2, and :math:`k = 1`. The bit 1 selects :math:`r = \lfloor 3/2 \rfloor = 1`. The first
    symbol is 0 for :math:`3 \cdot 2/3 = 2` sequences (numbers 0 and 1), so it is chosen. Among
    these :math:`W = 2` sequences, the second symbol is 0 for :math:`2 \cdot 1/2 = 1` of them
    (number 0). Hence, the second symbol is 1, the last one is 0, and the output is 010.

    **Precision.** The numbers have about :math:`k` bits (hundreds or thousands), and the
    calculation is exact for any block length. Eq. (1) is calculated with Python integers, which
    have arbitrary size. The symbols are obtained by :func:`indexes2sequences`, which is compiled
    with Numba and represents the integers by arrays of 32-bit digits (see :func:`int2limbs`).

    Examples
    --------
    >>> encodeCCDM(np.array([[0, 1]]), np.array([2, 1])).T  # blocks of one bit: 0 and 1
    array([[0, 0, 1],
           [0, 1, 0]])

    References
    ----------
    [1] P. Schulte and G. Böcherer, "Constant Composition Distribution Matching," IEEE Transactions on Information Theory, vol. 62, no. 1, pp. 430-434, Jan. 2016.
    """
    composition = np.asarray(composition, dtype=np.int64)
    n = int(np.sum(composition))
    nSeq = numSequences(composition)
    k = nSeq.bit_length() - 1  # see numBitsCCDM
    nLimbs = nSeq.bit_length() // 32 + 1

    if bits.ndim != 2 or bits.shape[0] != k:
        logg.error(f"The bits should have shape ({k}, N) for this composition, but it is {bits.shape}.")
        return None

    # Python integers d represented by the bits. The zeros on the left complete the first byte
    bitsBytes = np.packbits(np.pad(bits.astype(np.uint8), ((-k % 8, 0), (0, 0))), axis=0).T
    indexes = np.zeros((bits.shape[1], nLimbs), dtype=np.uint64)

    for indBlock, blockBytes in enumerate(bitsBytes):
        # number of the sequence selected by the bits, Eq. (1)
        d = int.from_bytes(blockBytes.tobytes(), "big")
        indexes[indBlock] = int2limbs((d * nSeq) >> k, nLimbs)

    return indexes2sequences(indexes, int2limbs(nSeq, nLimbs), composition)


def decodeCCDM(symbInd, composition):
    r"""
    Recover the bits from the symbols of a constant composition distribution matcher.

    Parameters
    ----------
    symbInd : np.array of shape (n, N)
        Indexes of the symbols, from 0 to A - 1. Each column is a block of :math:`n` symbols.
    composition : np.array of int, of shape (A,)
        Number of occurrences of each symbol, as used in :func:`encodeCCDM`.

    Returns
    -------
    bits : np.array of shape (k, N)
        Recovered bits. The bits of the blocks with detected errors are equal to 0.
    blockErrors : np.array of shape (N,)
        Flags of the blocks that cannot be an output of the encoder (1), which certainly have
        errors, or 0 otherwise. If the input is invalid, None is returned (the error is logged).

    Notes
    -----
    This is the inverse of :func:`encodeCCDM`, where the notation is defined. The number
    :math:`r` of the sequence is obtained by counting the sequences that precede it: for each
    symbol :math:`s` of the block, the ones that have a smaller symbol in the same position,

    .. math::
        r = \sum_{j=1}^{n} W^{(j)}\,\frac{\sum_{i<s_j} c_i^{(j)}}{c^{(j)}}. \tag{1}

    The bits are the binary representation of the integer

    .. math::
        d = \left\lceil \frac{r\,2^k}{N_{seq}} \right\rceil. \tag{2}

    **Error propagation.** The inverse matcher requires blocks without errors. A single wrong
    symbol changes :math:`r`, and about half of the bits of the block are wrong. However, it
    usually changes the composition of the block as well, which is detected and indicated in
    `blockErrors`. The errors that preserve the composition, e.g. two symbols that are exchanged,
    are in general not detected. For this reason, the inverse matcher should come after the
    decoder of the forward error correction (FEC) code, as in :func:`decodePAS`.

    Examples
    --------
    >>> bits, blockErrors = decodeCCDM(np.array([[0, 0], [1, 1], [0, 1]]), np.array([2, 1]))
    >>> bits, blockErrors  # the second block, 011, does not have the composition (2, 1)
    (array([[1, 0]], dtype=uint8), array([0, 1]))

    References
    ----------
    [1] P. Schulte and G. Böcherer, "Constant Composition Distribution Matching," IEEE Transactions on Information Theory, vol. 62, no. 1, pp. 430-434, Jan. 2016.
    """
    composition = np.asarray(composition, dtype=np.int64)
    n = int(np.sum(composition))
    nSeq = numSequences(composition)
    k = nSeq.bit_length() - 1  # see numBitsCCDM
    nLimbs = nSeq.bit_length() // 32 + 1

    if symbInd.ndim != 2 or symbInd.shape[0] != n:
        logg.error(f"The symbols should have shape ({n}, N) for this composition, but it is {symbInd.shape}.")
        return None

    symbInd = np.ascontiguousarray(symbInd, dtype=np.int64)
    indexes, blockErrors = sequences2indexes(symbInd, int2limbs(nSeq, nLimbs), composition)  # Eq. (1)

    nBytes = (k + 7) // 8
    bitsBytes = np.zeros((symbInd.shape[1], nBytes), dtype=np.uint8)

    for indBlock in np.flatnonzero(blockErrors == 0):
        r = limbs2int(indexes[indBlock])
        d = -((-r << k) // nSeq)  # ceiling, Eq. (2)

        if d >> k or (d * nSeq) >> k != r:
            blockErrors[indBlock] = 1  # sequence that is not selected by any block of bits
        else:
            bitsBytes[indBlock] = np.frombuffer(d.to_bytes(nBytes, "big"), dtype=np.uint8)

    # the first bits only complete the first byte
    bits = np.unpackbits(bitsBytes.T, axis=0)[8 * nBytes - k :, :]

    return bits, blockErrors


def setupPAS(param):
    r"""
    Calculate the parameters of a probabilistic amplitude shaping system.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters of the system. The same object can be used in
        :func:`optic.comm.fec.encodeLDPC` and :func:`optic.comm.fec.decodeLDPC`.

        - param.M : int. Modulation order. For 'qam', it should be a perfect square. [default: 64]

        - param.constType : str. Modulation type: 'qam' or 'pam'. [default: 'qam']

        - param.n : int. Codeword length of the FEC code. [default: 64800]

        - param.R : str or float. Code rate of the FEC code. [default: '5/6']

        - param.entropy : float. Entropy of the constellation in bits per symbol. If None, param.shapingFactor is used. [default: None]

        - param.shapingFactor : float. Shaping factor of the constellation without normalization. [default: 0]

        - param.nDM : int. Block length of the matcher, in amplitudes. It should divide the number of amplitudes per codeword. If None, there is one block per codeword. [default: None]

    Returns
    -------
    param : optic.utils.parameters object
        The same object of the input, with the attributes below, or None if the parameters are
        invalid (the error is logged).

        - param.shapingFactor : shaping factor of the constellation.

        - param.composition : number of occurrences of each amplitude per block of the matcher, in the order of the Gray mapping, e.g. 7, 5, 1 and 3 for 8-PAM.

        - param.pmf : probabilities of the symbols, in the order of :func:`optic.comm.modulation.grayMapping`.

        - param.entropy : entropy of the symbols with the probabilities `param.pmf`.

        - param.kDM : number of bits per block of the matcher.

        - param.nBlocksDM : number of blocks of the matcher per codeword.

        - param.kFEC : number of information bits of the FEC code per codeword.

        - param.kPAS : number of data bits per codeword.

        - param.netRate : net rate in bits per symbol.

    Notes
    -----
    Probabilistic amplitude shaping (PAS) [1] combines a distribution matcher with a systematic
    forward error correction (FEC) code. The matcher comes before the FEC encoder:

    .. code-block:: text

        data bits -> encodePAS -> FEC encoder -> mapPAS -> channel
                                                             |
        data bits <- decodePAS <- FEC decoder <- demapPAS <- LLRs

    **Principle.** A symbol of the pulse amplitude modulation (PAM) with :math:`L` levels is the
    product of a sign and an amplitude, :math:`x = s\,a`, with
    :math:`a \in \{1, 3, \ldots, L-1\}`. For symmetric distributions, both are independent and
    the sign is uniform. In the Gray mapping, the first of the :math:`m = \log_2 L` bits of the
    symbol gives the sign, and the other :math:`m - 1` give the amplitude. Hence:

    - the bits of the amplitudes, generated by the matcher, are information bits of the code. As
      the encoder is systematic, they are not changed and the distribution is preserved;
    - the parity bits, which are approximately uniform, are the bits of the signs.

    A square quadrature amplitude modulation (QAM) symbol consists of two independent PAM
    symbols, one in each quadrature, with :math:`L = \sqrt{M}`.

    **Bits per codeword.** The :math:`n` bits of a codeword correspond to :math:`n/m` PAM symbols,
    with :math:`(m-1)n/m` bits of amplitude and :math:`n/m` bits of sign. The
    :math:`n(1-R)` parity bits have to fit in the signs, which requires

    .. math::
        R \geq \frac{m-1}{m}, \tag{1}

    e.g. :math:`R \geq 2/3` for 64-QAM and 8-PAM. If the rate is higher than the limit, the
    remaining signs carry :math:`Rn - (m-1)n/m` data bits that are not processed by the matcher.
    The number of data bits per codeword is

    .. math::
        k_{PAS} = N_{b}\,k_{DM} + Rn - \frac{m-1}{m}n, \tag{2}

    where :math:`N_b` is the number of blocks of the matcher per codeword and :math:`k_{DM}` the
    number of bits of each block.

    **Net rate.** Without rate loss in the matcher, the net rate per QAM or PAM symbol, with
    entropy :math:`H(X)`, is

    .. math::
        R_{net} = H(X) - (1-R)\log_2 M. \tag{3}

    Hence, the entropy adjusts the net rate without changing the code or the constellation.

    References
    ----------
    [1] G. Böcherer, F. Steiner, and P. Schulte, "Bandwidth Efficient and Rate-Matched Low-Density Parity-Check Coded Modulation," IEEE Transactions on Communications, vol. 63, no. 12, pp. 4651-4665, Dec. 2015.

    [2] Junho Cho and Peter J. Winzer, "Probabilistic Constellation Shaping for Optical Fiber Communications," J. Lightwave Technol. 37, 1590-1607 (2019).
    """
    M = getattr(param, "M", 64)
    constType = getattr(param, "constType", "qam")
    n = getattr(param, "n", 64800)
    R = getattr(param, "R", "5/6")
    entropy = getattr(param, "entropy", None)
    shapingFactor = getattr(param, "shapingFactor", 0)
    nDM = getattr(param, "nDM", None)

    if constType not in ["qam", "pam"]:
        logg.error(f"Invalid constType: {constType}. PAS is implemented for 'qam' and 'pam'.")
        return None

    # levels of the PAM constellation of each quadrature
    nQuad = 2 if constType == "qam" else 1
    L = int(round(M ** (1 / nQuad)))
    m = int(round(np.log2(L)))
    if L**nQuad != M or 2**m != L or L < 4:
        logg.error(f"Invalid modulation order: {M}-{constType.upper()}. Each quadrature should have 4, 8, 16... levels.")
        return None

    # information bits of the FEC code
    if isinstance(R, str):
        rateNum, rateDen = map(int, R.split("/"))
        kFEC = (n * rateNum) // rateDen
    else:
        kFEC = int(round(n * R))

    if n % (nQuad * m) != 0:
        logg.error(f"The codeword length n = {n} should be a multiple of log2(M) = {nQuad * m}.")
        return None

    nAmp = n // m  # amplitudes per codeword
    nSignBits = kFEC - nAmp * (m - 1)  # data bits transmitted in the signs
    if nSignBits < 0:
        logg.error(f"The code rate should be at least {m - 1}/{m} for PAS with {M}-{constType.upper()}.")
        return None

    nDM = nAmp if nDM is None else nDM
    if nDM < 1 or nAmp % nDM != 0:
        logg.error(f"The block length nDM = {nDM} should divide the number of amplitudes per codeword, {nAmp}.")
        return None

    if entropy is not None:
        shapingFactor = entropy2shapingFactor(grayMapping(M, constType), entropy)
        if shapingFactor is None:
            return None

    # The symbols j and L/2 + j of the Gray mapping differ only in the sign, and the last m-1 bits
    # of both are the binary representation of j. Hence, j is used as the index of the amplitude
    amplitudes = np.abs(grayMapping(L, "pam")[: L // 2])
    composition = pmf2composition(maxwellBoltzmann(amplitudes, shapingFactor), nDM)

    # the signs are equiprobable and the quadratures are independent
    pmfPAM = np.tile(composition / nDM, 2) / 2
    pmf = np.kron(pmfPAM, pmfPAM) if constType == "qam" else pmfPAM

    param.M = M
    param.constType = constType
    param.n = n
    param.R = R
    param.nDM = nDM
    param.shapingFactor = shapingFactor
    param.composition = composition
    param.pmf = pmf
    param.entropy = float(-np.sum(pmf[pmf > 0] * np.log2(pmf[pmf > 0])))
    param.kDM = numBitsCCDM(composition)
    param.nBlocksDM = nAmp // nDM
    param.kFEC = kFEC
    param.kPAS = param.nBlocksDM * param.kDM + nSignBits
    param.netRate = param.kPAS / (n / (nQuad * m))

    return param


def encodePAS(bits, param):
    r"""
    Map data bits to the information bits of the FEC encoder of a PAS system.

    Parameters
    ----------
    bits : np.array of shape (kPAS, N)
        Data bits. Each column has the bits of one codeword.
    param : optic.utils.parameters object
        Parameters of the system, calculated by :func:`setupPAS`.

    Returns
    -------
    infoBits : np.array of shape (kFEC, N)
        Information bits of the FEC encoder, e.g. :func:`optic.comm.fec.encodeLDPC`, or None if
        the input is invalid (the error is logged).

    Notes
    -----
    This function has the distribution matcher of the probabilistic amplitude shaping (PAS)
    scheme. The first :math:`N_b k_{DM}` data bits of each codeword are converted into
    amplitudes by the constant composition distribution matcher (CCDM, see
    :func:`encodeCCDM`), which are represented by their bits in the Gray mapping. The remaining
    data bits are not changed, and will be transmitted in the signs of the symbols:

    .. code-block:: text

        data bits:          [ bits of the matcher  | sign bits ]
                                      |                  |
        information bits:   [ bits of the amplitudes | sign bits ]   (kFEC bits)

    The encoder of the forward error correction (FEC) code has to be systematic, with the
    information bits at the beginning of the codeword, as the ones of :mod:`optic.comm.fec`.

    References
    ----------
    [1] G. Böcherer, F. Steiner, and P. Schulte, "Bandwidth Efficient and Rate-Matched Low-Density Parity-Check Coded Modulation," IEEE Transactions on Communications, vol. 63, no. 12, pp. 4651-4665, Dec. 2015.
    """
    if bits.ndim != 2 or bits.shape[0] != param.kPAS:
        logg.error(f"The data bits should have shape ({param.kPAS}, N), but it is {bits.shape}.")
        return None

    nWords = bits.shape[1]
    nBitsDM = param.nBlocksDM * param.kDM  # input bits of the matcher per codeword

    # the blocks of the first codeword come first, followed by the ones of the second...
    blocks = bits[:nBitsDM, :].T.reshape(nWords * param.nBlocksDM, param.kDM).T
    ampInd = encodeCCDM(blocks, param.composition)

    ampBits = demap(ampInd.T.ravel(), grayBitMap(len(param.composition)))
    ampBits = ampBits.reshape(nWords, -1).T

    return np.vstack((ampBits, bits[nBitsDM:, :])).astype(np.uint8)


def mapPAS(codewords, param):
    r"""
    Map FEC codewords to PAM or QAM symbols with shaped amplitudes.

    Parameters
    ----------
    codewords : np.array of shape (n, N)
        Codewords of the systematic FEC code, whose information bits are given by
        :func:`encodePAS`.
    param : optic.utils.parameters object
        Parameters of the system, calculated by :func:`setupPAS`.

    Returns
    -------
    symb : np.array
        Transmitted symbols, codeword by codeword. As in
        :func:`optic.comm.modulation.modulateGray`, they are not normalized. None if the input is
        invalid (the error is logged).

    Notes
    -----
    Each codeword of the forward error correction (FEC) code has the :math:`m-1` bits of each
    amplitude followed by the bits of the signs, which are the remaining data bits and the parity
    bits. The label of each pulse amplitude modulation (PAM) symbol has one bit of sign and the
    bits of one amplitude. For example, for 8-PAM (:math:`m = 3`) and :math:`n = 6`,

    .. code-block:: text

        codeword: [a1 a2 | b1 b2 | s1 | s2]   ->   labels: [s1 a1 a2], [s2 b1 b2]

    For quadrature amplitude modulation (QAM), the label of each symbol consists of the labels
    of two consecutive PAM symbols.
    """
    if codewords.ndim != 2 or codewords.shape[0] != param.n:
        logg.error(f"The codewords should have shape ({param.n}, N), but it is {codewords.shape}.")
        return None

    nWords = codewords.shape[1]
    nAmp = param.nBlocksDM * param.nDM
    nAmpBits = param.n - nAmp

    ampBits = codewords[:nAmpBits, :].T.reshape(nWords * nAmp, -1)
    signBits = codewords[nAmpBits:, :].T.reshape(nWords * nAmp, 1)
    labels = np.hstack((signBits, ampBits)).astype(np.int64)

    return modulateGray(labels.ravel(), param.M, param.constType)


def demapPAS(llrs, param):
    r"""
    Reorder the LLRs of the received symbols into the codewords of the FEC code.

    Parameters
    ----------
    llrs : np.array
        Log-likelihood ratios (LLRs) of the bits of the received symbols, in the order of
        :func:`optic.comm.metrics.calcLLR`, which has to be calculated with the probabilities
        `param.pmf`.
    param : optic.utils.parameters object
        Parameters of the system, calculated by :func:`setupPAS`.

    Returns
    -------
    np.array of shape (n, N)
        LLRs of the codewords, to be used by the FEC decoder, e.g.
        :func:`optic.comm.fec.decodeLDPC`. None if the input is invalid (the error is logged).

    Notes
    -----
    This is the inverse of the reordering of the bits performed by :func:`mapPAS`, and can also
    be applied to hard decisions of the bits.

    The LLRs include the prior information about the bits, given by the probabilities of the
    symbols. The bits of the amplitudes are not equiprobable, so their LLRs are not zero even
    without any information from the channel.
    """
    nAmp = param.nBlocksDM * param.nDM
    llrs = np.asarray(llrs)

    if llrs.size % param.n != 0:
        logg.error(f"The number of LLRs should be a multiple of n = {param.n}, but it is {llrs.size}.")
        return None

    # one row per PAM symbol: [sign, amplitude]
    llrs = llrs.reshape(-1, param.n // nAmp)
    nWords = llrs.shape[0] // nAmp

    signLLRs = llrs[:, 0].reshape(nWords, -1).T
    ampLLRs = llrs[:, 1:].reshape(nWords, -1).T

    return np.vstack((ampLLRs, signLLRs))


def decodePAS(decodedBits, param):
    r"""
    Recover the data bits from the bits decoded by the FEC of a PAS system.

    Parameters
    ----------
    decodedBits : np.array of shape (n, N) or (kFEC, N)
        Codewords decoded by the FEC, or only their information bits.
    param : optic.utils.parameters object
        Parameters of the system, calculated by :func:`setupPAS`.

    Returns
    -------
    bits : np.array of shape (kPAS, N)
        Recovered data bits.
    blockErrors : np.array of shape (nBlocksDM, N)
        Flags of the blocks of the matcher with detected errors (1), whose bits are equal to 0
        (see :func:`decodeCCDM`). If the input is invalid, None is returned (the error is logged).

    Notes
    -----
    This is the inverse of :func:`encodePAS`. The bits of the amplitudes are converted into
    the indexes of the amplitudes, which are processed by the inverse distribution matcher. Since
    it comes after the decoder of the forward error correction (FEC) code, its input is
    practically free of errors, which avoids the error propagation described in
    :func:`decodeCCDM`.
    """
    if decodedBits.ndim != 2 or decodedBits.shape[0] not in [param.n, param.kFEC]:
        logg.error(
            f"The decoded bits should have {param.n} or {param.kFEC} rows, but the shape is {decodedBits.shape}."
        )
        return None

    nWords = decodedBits.shape[1]
    nAmp = param.nBlocksDM * param.nDM
    nAmpBits = param.n - nAmp

    ampBits = decodedBits[:nAmpBits, :].T.reshape(nWords * nAmp, -1).astype(np.int64)
    ampInd = bitarray2dec(ampBits.T).reshape(-1, param.nDM).T

    bitsDM, blockErrors = decodeCCDM(ampInd, param.composition)
    bitsDM = bitsDM.T.reshape(nWords, param.nBlocksDM * param.kDM).T
    signBits = decodedBits[nAmpBits : param.kFEC, :].astype(np.uint8)

    return np.vstack((bitsDM, signBits)), blockErrors.reshape(nWords, -1).T
