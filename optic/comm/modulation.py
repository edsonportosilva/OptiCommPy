"""
===========================================================
Digital modulation utilities (:mod:`optic.comm.modulation`)
===========================================================

.. autosummary::
   :toctree: generated/

   grayCode                 -- Gray code generator
   grayMapping              -- Gray Mapping for digital modulations
   pamConst                 -- Generate a Pulse Amplitude Modulation (PAM) constellation
   qamConst                 -- Generate a Quadrature Amplitude Modulation (QAM) constellation
   pskConst                 -- Generate a Phase Shift Keying (PSK) constellation
   apskConst                -- Generate an Amplitude-Phase Shift Keying (APSK) constellation
   squaredDistance          -- Calculate the squared Euclidean distance between two symbols
   minEuclid                -- Find minimum Euclidean distance
   demap                    -- Constellation symbol index to bit sequence demapping
   modulateGray             -- Modulate bit sequences to constellation symbol sequences (w/ Gray mapping)
   demodulateGray           -- Demodulate symbol sequences (minEuclid + hard decisions) to bit sequences (assuming Gray mapping)
   detector                 -- Perform symbol detection using either the MAP (Maximum A Posteriori) or ML (Maximum Likelihood) rule
   softMapper               -- Map LLRs to soft estimates of constellation symbols with Gray mapping
   softEstimator            -- Estimate the mean and variance of the received symbols based on LLRs and a given bit mapping
   mlse                     -- Perform Maximum Likelihood Sequence Estimation (MLSE) using the Viterbi algorithm
   rotationalSymmetry       -- Calculate the order of the rotational symmetry of a constellation
   symmetryGroups           -- Group the symbols of a constellation that are equivalent by symmetry
   unitPowerConst           -- Generate a Gray-mapped constellation normalized to unit average power
   excessMoments            -- Calculate the deviation of the moments of a constellation from the ones of Gaussian symbols
   grayBitMap               -- Generate the bits of each symbol of a Gray-mapped constellation
"""

"""Digital modulation utilities."""
import logging as logg

import numpy as np
from numba import njit, prange

from optic.dsp.core import pnorm
from optic.utils import bitarray2dec, dec2bitarray, llr2bitProb


def grayCode(n):
    r"""
    Generate a Gray code.

    Parameters
    ----------
    n : int
        Length of the codeword in bits.

    Returns
    -------
    code : list
        List of binary strings of the gray code.

    Notes
    -----
    In a Gray code, the binary words assigned to consecutive integers differ in a
    single bit. The :math:`i`-th codeword is obtained from the binary representation
    of :math:`i` as

    .. math::
        g_i = i \oplus \left\lfloor i/2 \right\rfloor, \tag{1}

    where :math:`\oplus` denotes the bitwise exclusive OR. When the codewords are
    assigned to neighboring constellation points (Gray mapping), the most likely
    symbol errors, i.e. those between nearest neighbors, cause a single bit error.
    """
    code = []

    for i in range(1 << n):
        # Generating the decimal
        # values of gray code then using
        # bitset to convert them to binary form
        val = i ^ (i >> 1)

        # Converting to binary string
        s = bin(val)[2::]
        code.append(s.zfill(n))
    return code


def grayMapping(M, constType):
    r"""
    Generate the constellation symbols of digital modulations with Gray mapping.

    Parameters
    ----------
    M : int
        Modulation order.
    constType : str
        Type of constellation: 'qam', 'psk', 'apsk', 'pam' or 'ook'.

    Returns
    -------
    const : np.array
        Constellation symbols, sorted according to their corresponding Gray bit sequence as
        integer decimal.

    Notes
    -----
    The points of the constellation (see :func:`qamConst`, :func:`pskConst`, :func:`apskConst`
    and :func:`pamConst`), ordered such that consecutive points are neighbors, are associated
    with the codewords of a Gray code (see :func:`grayCode`),

    .. math::
        x_i \longleftrightarrow g_i = i \oplus \left\lfloor i/2 \right\rfloor,
        \qquad i = 0, \ldots, M - 1. \tag{1}

    The output is ordered by codeword, i.e. ``const[k]`` is the symbol that transmits the
    binary representation of :math:`k`, of :math:`\log_2 M` bits. The constellation is not
    normalized (see :func:`optic.dsp.core.pnorm`).

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.
    """
    if M != 2 and constType == "ook":
        logg.warning("OOK has only 2 symbols, but M != 2. Changing M to 2.")
        M = 2

    bitsSymb = int(np.log2(M))

    code = grayCode(bitsSymb)
    if constType == "ook":
        const = np.arange(0, 2)
    elif constType == "pam":
        const = pamConst(M)
    elif constType == "qam":
        const = qamConst(M)
    elif constType == "psk":
        const = pskConst(M)
    elif constType == "apsk":
        const = apskConst(M)

    const = const.reshape(M, 1)

    if constType in ["pam", "ook"]:
        const_ = np.zeros((M, 2), dtype=np.float32)
    else:
        const_ = np.zeros((M, 2), dtype=np.complex64)

    for ind in range(M):
        const_[ind, 0] = const[ind, 0]  # complex constellation symbol
        const_[ind, 1] = int(code[ind], 2)  # mapped bit sequence (as integer decimal)

    # sort complex symbols column according to their mapped bit sequence (as integer decimal)
    const = const_[const_[:, 1].real.argsort()]
    const = const[:, 0]

    return const


def pamConst(M):
    r"""
    Generate a Pulse Amplitude Modulation (PAM) constellation.

    Parameters
    ----------
    M : int
        Number of symbols in the constellation. It must be an integer.

    Returns
    -------
    np.array
        1D PAM constellation.

    Notes
    -----
    The :math:`M` points of the pulse amplitude modulation (PAM) constellation are
    equally spaced and symmetric around zero,

    .. math::
        \mathcal{X} = \left\{-(M-1), \ldots, -3, -1, 1, 3, \ldots, M-1\right\}, \tag{1}

    with minimum distance :math:`d_{min} = 2` and, for equiprobable symbols, average
    energy :math:`E_s = (M^2 - 1)/3`.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.
    """
    L = int(M - 1)
    return np.arange(-L, L + 1, 2)


def qamConst(M):
    r"""
    Generate a Quadrature Amplitude Modulation (QAM) constellation.

    Parameters
    ----------
    M : int
        Number of symbols in the constellation. It must be a perfect square.

    Returns
    -------
    const : np.array
        Complex square M-QAM constellation.

    Notes
    -----
    A square :math:`M`-ary quadrature amplitude modulation (QAM) constellation is the Cartesian
    product of two :math:`L`-level pulse amplitude modulation (PAM) constellations,
    :math:`L = \sqrt{M}`, one in the in-phase and one in the quadrature component,

    .. math::
        \mathcal{X} = \left\{x_I + jx_Q \;:\; x_I, x_Q \in
        \{-(L-1), \ldots, -1, 1, \ldots, L-1\}\right\}, \tag{1}

    with minimum distance :math:`d_{min} = 2` and, for equiprobable symbols, average
    energy :math:`E_s = 2(M-1)/3`.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.
    """
    L = int(np.sqrt(M) - 1)

    # generate 1D PAM constellation
    PAM = np.arange(-L, L + 1, 2)
    PAM = np.array([PAM])

    # generate complex square M-QAM constellation
    const = np.tile(PAM, (L + 1, 1))
    const = const + 1j * np.flipud(const.T)

    for ind in np.arange(1, L + 1, 2):
        const[ind] = np.flip(const[ind], 0)

    return const


def pskConst(M):
    r"""
    Generate a Phase Shift Keying (PSK) constellation.

    Parameters
    ----------
    M : int
        Number of symbols in the constellation. It must be a power of 2 positive integer.

    Returns
    -------
    np.array
        Complex M-PSK constellation.

    Notes
    -----
    The :math:`M` points of the phase shift keying (PSK) constellation lie on the
    unit circle, equally spaced in phase,

    .. math::
        x_m = e^{j2\pi m/M}, \qquad m = 0, 1, \ldots, M-1, \tag{1}

    so that all symbols have unit energy and the minimum distance is
    :math:`d_{min} = 2\sin(\pi/M)`.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.
    """
    # generate complex M-PSK constellation
    pskPhases = np.arange(0, 2 * np.pi, 2 * np.pi / M)
    return np.exp(1j * pskPhases)


def apskConst(M, m1=None, phaseOffset=None):
    r"""
    Generate an Amplitude-Phase Shift Keying (APSK) constellation.

    Parameters
    ----------
    M : int
        Constellation order.
    m1 : int, optional
        Number of bits used to index the radii of the constellation.
    phaseOffset : float, optional
        Phase offset applied to each ring of the constellation [rad].
        The default is pi / symbolsPerRing.

    Returns
    -------
    const : np.array
        Complex APSK constellation.

    Notes
    -----
    The constellation has :math:`2^{m_1}` rings with :math:`2^{m_2}` symbols each, where
    :math:`m_1` is the number of bits used to index the rings and :math:`m_2 = \log_2 M - m_1`.
    The symbols are

    .. math::
        x_{i,l} = r_i\,e^{j\left(2\pi l/2^{m_2} + \phi_0\right)}, \qquad
        r_i = \sqrt{-\ln\left[1 - \left(i - \tfrac{1}{2}\right)2^{-m_1}\right]}, \tag{1}

    with :math:`i = 1, \ldots, 2^{m_1}`, :math:`l = 0, \ldots, 2^{m_2} - 1` and the phase offset
    :math:`\phi_0`. The radii are chosen such that the distribution of the amplitudes
    approximates the one of a circular Gaussian variable, which reduces the shaping loss of the
    constellation.

    If :math:`m_1` is not provided, it is set based on M according to references [1] and [2].

    References
    ----------
    [1] Z. Liu, et al "APSK Constellation with Gray Mapping," IEEE Communications Letters, vol. 15, no. 12, pp. 1271-1273, 2011.

    [2] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.
    """
    if m1 is None:
        if M == 16:
            m1 = 1
        elif M == 32:
            m1 = 2
        elif M == 64:
            m1 = 2
        elif M == 128:
            m1 = 3
        elif M == 256:
            m1 = 3
        elif M == 512:
            m1 = 4
        elif M == 1024:
            m1 = 4

    nRings = int(2**m1)  # bits that index the rings
    m2 = int(np.log2(M) - m1)  # bits that index the symbols per ring

    symbolsPerRing = int(2**m2)

    const = np.zeros((M,), dtype=np.complex64)

    if phaseOffset is None:
        phaseOffset = np.pi / symbolsPerRing

    for idx in range(nRings):
        radius = np.sqrt(-np.log(1 - ((idx + 1) - 0.5) * symbolsPerRing / M))

        if (idx + 1) % 2 == 1:
            const[idx * symbolsPerRing : (idx + 1) * symbolsPerRing] = radius * np.flip(
                pskConst(symbolsPerRing)
            )
        else:
            const[idx * symbolsPerRing : (idx + 1) * symbolsPerRing] = (
                radius * pskConst(symbolsPerRing)
            )

    return const * np.exp(1j * phaseOffset)


@njit(cache=True)
def squaredDistance(a, b):
    r"""
    Calculate the squared Euclidean distance between two symbols in the complex plane.

    Parameters
    ----------
    a, b : scalar
        Real or complex-valued symbols.

    Returns
    -------
    float
        Squared distance, :math:`|a - b|^2`.

    Notes
    -----
    The squared distance is calculated without the square root of :math:`|a - b|`, i.e.

    .. math::
        |a - b|^2 = \left(a_I - b_I\right)^2 + \left(a_Q - b_Q\right)^2.

    For example, the squared distance between :math:`1 + j` and :math:`-1 + j` is 4.
    """
    return (a.real - b.real) ** 2 + (a.imag - b.imag) ** 2


@njit(parallel=True, cache=True)
def minEuclid(symb, const):
    r"""
    Find minimum Euclidean distance.

    Find closest constellation symbol w.r.t the Euclidean distance in the
    complex plane.

    Parameters
    ----------
    symb : np.array
        Received constellation symbols.
    const : np.array
        Reference constellation.

    Returns
    -------
    np.array of int
        indexes of the closest constellation symbols.

    Notes
    -----
    Each received symbol :math:`y` is associated with the closest point of the
    constellation :math:`\mathcal{X} = \{x_0, \ldots, x_{M-1}\}` in the Euclidean
    sense,

    .. math::
        \hat{m} = \arg\min_{m}\, |y - x_m|^2. \tag{1}

    For equiprobable symbols and additive white Gaussian noise, this is the maximum
    likelihood (ML) decision rule.

    The symbols are processed in parallel. For each one, the search keeps only the smallest
    distance found so far, so that no array with the :math:`M` distances is created.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.

    """
    ind = np.zeros(symb.size, dtype=np.int64)

    for ii in prange(symb.size):
        minDist = np.inf
        for m in range(const.size):
            dist = squaredDistance(symb[ii], const[m])
            if dist < minDist:
                minDist = dist
                # the index is stored directly in the output, since some versions of LLVM
                # fail to compile this loop if it is kept in a local variable
                ind[ii] = m

    return ind


@njit(parallel=True, cache=True)
def demap(indSymb, bitMap):
    """
    Map constellation symbol indexes to bit sequences.

    Parameters
    ----------
    indSymb : np.array of ints
        Indexes of received symbol sequence.
    bitMap : (M, log2(M)) np.array
        Bit-to-symbol mapping.

    Returns
    -------
    decBits : np.array
        Sequence of demapped bits.

    Notes
    -----
    Each index selects a row of `bitMap`, which contains the bits of the corresponding symbol,
    and the bits of all the symbols are concatenated in a single sequence.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.
    """
    M = bitMap.shape[0]
    b = int(np.log2(M))

    decBits = np.zeros(len(indSymb) * b, dtype="int")

    for i in prange(len(indSymb)):
        decBits[i * b : i * b + b] = bitMap[indSymb[i], :]
    return decBits


def modulateGray(bits, M, constType):
    r"""
    Modulate bit sequences to constellation symbol sequences (w/ Gray mapping).

    Parameters
    ----------
    bits : np.array of int
        Sequence of data bits.
    M : int
        Order of the modulation format.
    constType : string
        Type of constellation: 'qam', 'psk', 'apsk', 'pam' or 'ook'.

    Returns
    -------
    np.array
        Sequence of modulated symbols.

    Notes
    -----
    The sequence is divided into blocks of :math:`\log_2 M` bits, and each block is mapped to
    the constellation symbol whose index is the integer represented by its bits, with the most
    significant bit first (see :func:`grayMapping`). The symbols are not normalized.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.
    """
    if M != 2 and constType == "ook":
        logg.warn("OOK has only 2 symbols, but M != 2. Changing M to 2.")
        M = 2
    bitsSymb = int(np.log2(M))
    const = grayMapping(M, constType)

    symb = bits.reshape(-1, bitsSymb).T
    symbInd = bitarray2dec(symb)

    return const[symbInd]


def demodulateGray(symb, M, constType):
    r"""
    Demodulate symbol sequences to bit sequences (w/ Gray mapping).

    Parameters
    ----------
    symb : np.array
        Sequence of constellation symbols to be demodulated.
    M : int
        Order of the modulation format.
    constType : string
        Type of constellation: 'qam', 'psk', 'apsk', 'pam' or 'ook'.

    Returns
    -------
    np.array of int
        Sequence of demodulated bits.

    Notes
    -----
    The demodulation is based on hard decisions: each received symbol is replaced by the
    closest symbol of the constellation in the Euclidean sense (see :func:`minEuclid`), which
    is mapped to its :math:`\log_2 M` bits. The received symbols should have the same scale of
    the constellation, which is not normalized (see :func:`grayMapping`).

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.
    """
    if M != 2 and constType == "ook":
        logg.warn("OOK has only 2 symbols, but M != 2. Changing M to 2.")
        M = 2
    const = grayMapping(M, constType)

    # get bit to symbol mapping
    bitMap = grayBitMap(M)

    # demodulate received symbol sequence
    indrx = minEuclid(symb, const)

    return demap(indrx, bitMap)


@njit(parallel=True, cache=True)
def detector(r, sigma2, constSymb, px=None, rule="MAP"):
    r"""
    Perform symbol detection using either the MAP (Maximum A Posteriori) or ML (Maximum Likelihood) rule.

    Parameters
    ----------
    r : np.array
        The received signal.
    sigma2 : float
        The noise variance.
    constSymb : np.array
        The constellation symbols.
    px : np.array, optional
        The prior probabilities of each symbol. If None, uniform priors are assumed.
    rule : str, optional
        The detection rule to use. Either 'MAP' (default) or 'ML'.

    Returns
    -------
    tuple
        A tuple containing:
            - np.array: The detected symbols.
            - np.array: The indices of the detected symbols in the constellation.

    Notes
    -----
    If `px` is None or `rule` is 'ML', uniform priors are assumed.

    Given the received sample :math:`y = x + n`, where :math:`n` is circular Gaussian
    noise with variance :math:`\sigma^2`, the maximum a posteriori (MAP) rule chooses
    the symbol with the largest posterior probability,

    .. math::
        \hat{x}_{MAP} = \arg\max_{x \in \mathcal{X}}\, p(x \mid y)
        = \arg\max_{x \in \mathcal{X}}\left[-\frac{|y - x|^2}{\sigma^2}
        + \ln p(x)\right], \tag{1}

    which minimizes the symbol error probability. For equiprobable symbols, the prior
    term :math:`\ln p(x)` is constant and the MAP rule reduces to the maximum
    likelihood (ML) rule, i.e. the minimum Euclidean distance decision,

    .. math::
        \hat{x}_{ML} = \arg\min_{x \in \mathcal{X}}\, |y - x|^2. \tag{2}

    For non-uniform priors, as in probabilistically shaped constellations, the MAP
    decision regions shrink around the less likely symbols.

    The ML decisions are calculated by :func:`minEuclid`. In the MAP rule, the received samples
    are processed in parallel, and :math:`\ln p(x)` is calculated only once.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.
    """
    if px is None or rule == "ML":
        px = 1 / constSymb.size * np.ones(constSymb.size)

    decided = np.zeros(r.size, dtype=r.dtype)
    indDec = np.zeros(r.size, dtype=np.int64)

    if rule == "MAP":
        logPx = np.log(px)

        for ii in prange(r.size):  # for each received symbol
            # find the constellation symbol with the largest metric, given by
            # log(P(sm|r)) = log(p(r|sm)*P(sm)) + constant, for m = 1,2,...,M
            maxMetric = -np.inf
            for m in range(constSymb.size):
                metric = -squaredDistance(r[ii], constSymb[m]) / sigma2 + logPx[m]
                if metric > maxMetric:
                    maxMetric = metric
                    indDec[ii] = m  # stored as in minEuclid

            # make the decision in favor of the symbol with the largest metric
            decided[ii] = constSymb[indDec[ii]]

    elif rule == "ML":
        # make the decision in favor of the closest symbol
        indDec = minEuclid(r, constSymb)
        decided[:] = constSymb[indDec]
    else:
        print("Detection rule should be either MAP or ML")

    return decided, indDec


def softMapper(llr, M, constType, prec=np.float32):
    r"""
    Map LLRs to soft estimates of constellation symbols with Gray mapping.

    Parameters
    ----------
    llr : np.array
        Log-likelihood ratios (LLRs) of the bits.
    M : int
        Modulation order.
    constType : str
        Type of constellation ('qam', 'psk', 'pam', 'apsk', or 'ook').
    prec : data type, optional
        Precision of the bit mapping matrix (default is np.float32).

    Returns
    -------
    softMean : np.array
        Soft mean of the symbols.
    softVar : np.array
        Soft variance of the symbols.

    Notes
    -----
    The soft mapper is used in iterative receivers to convert the information provided by the
    decoder into estimates of the transmitted symbols :math:`x_k`, given by their mean and
    variance,

    .. math::
        \bar{x}_k = \sum_{m=1}^{M} s_m\,P(x_k = s_m), \qquad
        v_k = \sum_{m=1}^{M} |s_m|^2\,P(x_k = s_m) - |\bar{x}_k|^2, \tag{1}

    where, for independent bits, the probability of each symbol is the product of the
    probabilities of the bits :math:`b_{m,i}` of its label,

    .. math::
        P(x_k = s_m) = \prod_{i=1}^{\log_2 M} P\left(b_{k,i} = b_{m,i}\right), \qquad
        P(b_{k,i} = 1) = \frac{1}{1 + e^{\Lambda_{k,i}}}, \tag{2}

    and :math:`\Lambda_{k,i} = \ln[P(b_{k,i} = 0)/P(b_{k,i} = 1)]` are the log-likelihood ratios
    (LLRs) of the bits (see :func:`optic.utils.llr2bitProb`). The constellation :math:`\{s_m\}`
    is normalized to unit power. The calculation is performed by :func:`softEstimator`.

    References
    ----------
    [1] M. Tüchler, R. Koetter, e A. C. Singer, “Turbo equalization: principles and new results”, IEEE Transactions on Communications, vol. 50, nº 5, p. 754–767, maio 2002, doi: 10.1109/TCOMM.2002.1006557.
    """
    b = int(np.log2(M))
    constSymb = grayMapping(M, constType)
    constSymb = pnorm(constSymb)

    # get bit to symbol mapping
    indMap = np.arange(len(constSymb))
    bitMap = dec2bitarray(indMap, b)
    bitMap = bitMap.reshape(-1, b).astype(prec)

    llr = llr.reshape(-1, b)  # shape: (num_symbols, bits_per_symbol)

    return softEstimator(llr, bitMap, constSymb)


@njit(parallel=True, cache=True)
def softEstimator(llr, bitMap, constSymb):
    r"""
    Estimate the mean and variance of the symbols based on the LLRs and on the bit mapping.

    Parameters
    ----------
    llr : np.array of shape (numSymb, numBits)
        Log-likelihood ratios of each bit of the symbols. Values out of the interval
        [-300, 300] are limited in place.
    bitMap : np.array of shape (M, numBits)
        Bit mapping of the constellation points (binary matrix).
    constSymb : np.array of shape (M,)
        Complex-valued constellation symbols.

    Returns
    -------
    softMean : np.array of shape (numSymb,)
        Soft mean of the symbols.
    softVar : np.array of shape (numSymb,)
        Soft variance of the symbols.

    Notes
    -----
    The mean and the variance of the symbol :math:`x_k`, given the log-likelihood ratios (LLRs)
    of its bits, are

    .. math::
        \bar{x}_k = \sum_{m=1}^{M} s_m\,P(x_k = s_m), \qquad
        v_k = \sum_{m=1}^{M} |s_m|^2\,P(x_k = s_m) - |\bar{x}_k|^2, \tag{1}

    where, for independent bits, the probability of each symbol is the product of the
    probabilities of the bits :math:`b_{m,i}` of its label,

    .. math::
        P(x_k = s_m) = \prod_{i=1}^{\log_2 M} P\left(b_{k,i} = b_{m,i}\right), \qquad
        P(b_{k,i} = 1) = \frac{1}{1 + e^{\Lambda_{k,i}}}, \tag{2}

    and :math:`\Lambda_{k,i} = \ln[P(b_{k,i} = 0)/P(b_{k,i} = 1)]` are the LLRs of the bits (see
    :func:`optic.utils.llr2bitProb`). If the bits are known with certainty, the mean is the
    transmitted symbol and the variance is zero. If there is no information about the bits
    (:math:`\Lambda = 0`), the mean and the variance are those of the constellation.

    References
    ----------
    [1] M. Tüchler, R. Koetter, e A. C. Singer, “Turbo equalization: principles and new results”, IEEE Transactions on Communications, vol. 50, nº 5, p. 754–767, maio 2002, doi: 10.1109/TCOMM.2002.1006557.
    """
    numSymb, numBits = llr.shape
    M = constSymb.shape[0]

    softMean = np.zeros(numSymb, dtype=np.complex64)
    softVar = np.zeros(numSymb, dtype=np.float32)
    absConst2 = np.abs(constSymb) ** 2

    # Compute bit probabilities
    Pb1 = llr2bitProb(llr)
    Pb0 = 1.0 - Pb1

    for i in prange(numSymb):
        # Clip LLRs
        for k in range(numBits):
            if llr[i, k] < -300:
                llr[i, k] = -300
            elif llr[i, k] > 300:
                llr[i, k] = 300

        # Compute symbol probabilities
        probSymbs = np.empty(M, dtype=np.float32)
        for m in range(M):
            prob = 1.0
            for b in range(numBits):
                prob *= Pb1[i, b] if bitMap[m, b] else Pb0[i, b]
            probSymbs[m] = prob

        # Compute soft mean and variance
        accMean = 0.0 + 0.0j
        accVar = 0.0
        for m in range(M):
            accMean += constSymb[m] * probSymbs[m]
            accVar += absConst2[m] * probSymbs[m]

        softMean[i] = accMean
        softVar[i] = accVar - np.abs(accMean) ** 2

    return softMean, softVar


@njit(fastmath=True, cache=True)
def mlse(y, h, constSymb):
    r"""
    Perform maximum likelihood sequence estimation (MLSE) using the Viterbi algorithm.

    Parameters
    ----------
    y : np.array
        Received signal sequence, at one sample per symbol.
    h : np.array
        Channel impulse response, at one sample per symbol.
    constSymb : np.array
        Constellation symbols, with the same scale of the received signal.

    Returns
    -------
    yMLSE : np.array
        Decided sequence of symbols.

    Notes
    -----
    For a channel with impulse response :math:`h`, of :math:`L + 1` coefficients, and additive
    white Gaussian noise, the received signal is

    .. math::
        y[n] = \sum_{i=0}^{L} h[i]\,x[n - i] + w[n], \tag{1}

    and the sequence of symbols with the maximum likelihood is the one that minimizes the
    Euclidean distance

    .. math::
        \hat{\mathbf{x}} = \arg\min_{\mathbf{x}}\sum_{n}
        \left|y[n] - \sum_{i=0}^{L} h[i]\,x[n - i]\right|^2. \tag{2}

    The minimization is performed recursively over a trellis with :math:`M^L` states, given by
    the last :math:`L` symbols. For each state :math:`s'` reached from the states :math:`s` with
    the symbol :math:`x`, only the path with the smallest metric is kept,

    .. math::
        \Gamma_n(s') = \min_{s \to s'}\left[\Gamma_{n-1}(s)
        + \left|y[n] - \hat{y}(s, x)\right|^2\right], \tag{3}

    where :math:`\hat{y}(s, x)` is the noiseless output of the channel. At the end, the sequence
    is obtained by tracing back the path with the smallest metric. All the initial states are
    equally likely. The complexity is :math:`\mathcal{O}(M^{L+1})` per symbol.

    References
    ----------
    [1] J. G. Proakis e M. Salehi, Digital Communications, 5th Edition. McGraw-Hill Education, 2008.

    [2] G. D. Forney, “Maximum-likelihood sequence estimation of digital sequences in the presence of intersymbol interference”, IEEE Transactions on Information Theory, vol. 18, nº 3, p. 363–378, maio 1972, doi: 10.1109/TIT.1972.1054829.

    [3] A. J. Viterbi, “Error bounds for convolutional codes and an asymptotically optimum decoding algorithm”, IEEE Transactions on Information Theory, vol. 13, nº 2, p. 260–269, abr. 1967, doi: 10.1109/TIT.1967.1054010.
    """
    N = len(y)
    M = len(constSymb)
    taps = len(h)  # Channel memory length (filter taps)

    # Trellis preparation: Calculate expected outputs for each state and input symbol
    L = taps - 1  # Channel memory (past symbols)
    if L == 0:
        numStates = 1
    else:
        numStates = M**L

    # Expected outputs for each state and input symbol (numStates x M)
    yExpected = np.zeros((numStates, M), dtype=y.dtype)

    for s in range(numStates):
        for k in range(M):
            # the output depends on the current symbol (k) and the memory of the state (s)
            chOut = h[0] * constSymb[k]
            temp = s
            for i in range(1, taps):
                indSymb = temp % M
                chOut += h[i] * constSymb[indSymb]
                temp = temp // M
            yExpected[s, k] = chOut

    # Initialize metrics and pointers for Viterbi algorithm
    pathMetrics = np.zeros(numStates, dtype=np.float64)
    pointers = np.zeros((N, numStates), dtype=np.int32)
    decisions = np.zeros((N, numStates), dtype=np.int32)

    for n in range(N):
        newPathMetrics = np.full(numStates, np.inf, dtype=np.float64)
        newPointers = np.zeros(numStates, dtype=np.int32)
        newDecisions = np.zeros(numStates, dtype=np.int32)

        for s in range(numStates):
            if pathMetrics[s] == np.inf:
                continue

            for k in range(M):
                # Euclidean distance (Branch Metric)
                pm = pathMetrics[s] + np.abs(y[n] - yExpected[s, k]) ** 2

                # Determine the next state in the trellis
                if L == 0:
                    nextState = 0
                else:
                    nextState = k + (s % (M ** (L - 1))) * M

                # Save the surviving path with the lowest metric
                if pm < newPathMetrics[nextState]:
                    newPathMetrics[nextState] = pm
                    newPointers[nextState] = s
                    newDecisions[nextState] = k

        for s in range(numStates):
            pathMetrics[s] = newPathMetrics[s]
            pointers[n, s] = newPointers[s]
            decisions[n, s] = newDecisions[s]

    # Traceback: Reconstruct the optimal sequence
    bestState = 0
    minPathMetric = np.inf
    for s in range(numStates):
        if pathMetrics[s] < minPathMetric:
            minPathMetric = pathMetrics[s]
            bestState = s

    currentState = bestState

    yMLSE = np.zeros(N, dtype=y.dtype)
    for n in range(N - 1, -1, -1):
        k = decisions[n, currentState]
        yMLSE[n] = constSymb[k]
        currentState = pointers[n, currentState]

    return yMLSE


def rotationalSymmetry(constSymb, tol=1e-5):
    r"""
    Calculate the order of the rotational symmetry of a constellation.

    Parameters
    ----------
    constSymb : complex-valued np.array
        Constellation symbols.
    tol : float, optional
        Tolerance of the comparison between the symbols, relative to the largest
        amplitude of the constellation. [default: 1e-5]

    Returns
    -------
    int
        Largest integer :math:`k` for which a rotation of :math:`2\pi/k` maps the
        constellation onto itself, e.g. 4 for square QAM and :math:`M` for M-PSK.

    Notes
    -----
    The constellation :math:`\mathcal{X}` has rotational symmetry of order :math:`k` if

    .. math::
        \left\{x\,e^{j2\pi/k} : x \in \mathcal{X}\right\} = \mathcal{X}. \tag{1}

    Blind carrier recovery algorithms cannot distinguish phases that differ by multiples of
    :math:`2\pi/k`. The condition is tested for :math:`k = M, M - 1, \ldots, 2`, where :math:`M`
    is the number of symbols, and 1 is returned if there is no symmetry.
    """
    constSymb = np.asarray(constSymb).flatten()
    tol = tol * np.max(np.abs(constSymb))

    for k in range(len(constSymb), 1, -1):
        rotated = constSymb * np.exp(2j * np.pi / k)
        dist = np.abs(rotated[:, None] - constSymb[None, :])

        if np.all(np.min(dist, axis=1) < tol):
            return k

    return 1


def symmetryGroups(constSymb, px=None, tol=1e-5):
    r"""
    Group the symbols of a constellation that are equivalent by symmetry.

    Parameters
    ----------
    constSymb : complex-valued np.array
        Constellation symbols.
    px : np.array, optional
        Probabilities of the symbols. If None, a uniform distribution is used.
    tol : float, optional
        Tolerance of the comparison between the symbols, relative to the largest
        amplitude of the constellation, and between the probabilities, relative to the
        largest one. [default: 1e-5]

    Returns
    -------
    groups : list of np.array
        Indexes of the symbols of each group. Each symbol belongs to a single group.

    Notes
    -----
    Two symbols are equivalent if one is mapped to the other by a rotation, or by a complex
    conjugation followed by a rotation, that maps the whole constellation onto itself and
    preserves the probabilities of the symbols. The neighborhoods of equivalent symbols are
    identical, and so are, for example, their error probabilities in the additive white Gaussian
    noise (AWGN) channel.

    Symbols with the same magnitude are not necessarily equivalent. In 64-ary quadrature
    amplitude modulation (64-QAM), for example, :math:`|5 + 5j| = |7 + 1j|`, but the first is an
    inner symbol, with 8 neighbors, and the second is at the edge of the constellation.

    Examples
    --------
    The 16-QAM constellation has 3 groups: the 4 corners, the 8 symbols at the edges and the
    4 inner symbols.

    >>> [len(group) for group in symmetryGroups(grayMapping(16, 'qam'))]
    [4, 8, 4]
    """
    constSymb = np.asarray(constSymb).flatten()
    M = len(constSymb)
    px = np.ones(M) / M if px is None else np.asarray(px).flatten()
    distTol = tol * np.max(np.abs(constSymb))

    # equivalent[i, j] is True if some symmetry maps the symbol i to the symbol j
    equivalent = np.eye(M, dtype=bool)
    k = rotationalSymmetry(constSymb, tol)

    for symb in (constSymb, np.conj(constSymb)):
        for n in range(k):
            dist = np.abs(symb[:, None] * np.exp(2j * np.pi * n / k) - constSymb[None, :])
            image = np.argmin(dist, axis=1)  # symbol to which each one is mapped

            sameConst = np.all(np.min(dist, axis=1) < distTol)
            sameProb = np.allclose(px[image], px, rtol=0, atol=tol * np.max(px))
            if sameConst and sameProb:
                equivalent[np.arange(M), image] = True

    # the rows of equivalent symbols are equal: keep the one of the first symbol of each group
    firstSymb = np.argmax(equivalent, axis=1)
    return [np.flatnonzero(equivalent[ind]) for ind in np.unique(firstSymb)]


def unitPowerConst(M, constType, px=None):
    """
    Gray-mapped constellation normalized to unit average power.

    Parameters
    ----------
    M : int
        Modulation order.
    constType : string
        Modulation type (see :func:`optic.comm.modulation.grayMapping`).
    px : np.array, optional
        Probabilities of the symbols. If None or empty, a uniform distribution is used.

    Returns
    -------
    constSymb : np.array of shape (M,)
        Constellation with unit average power.
    px : np.array of shape (M,)
        Probabilities of the symbols, in double precision.
    Es : float
        Average power of the constellation before the normalization.
    """
    if px is None or len(px) == 0:
        px = np.ones(M) / M
    px = np.asarray(px, dtype=np.float64).ravel()

    constSymb = grayMapping(M, constType)
    Es = np.sum(np.abs(constSymb) ** 2 * px)

    return constSymb / np.sqrt(Es), px, Es


def excessMoments(constSymb, px=None):
    r"""
    Calculate the deviation of the moments of a constellation from the ones of Gaussian symbols.

    Parameters
    ----------
    constSymb : np.array
        Constellation symbols, with zero mean.
    px : np.array, optional
        Probabilities of the symbols. If None or empty, a uniform distribution is used.

    Returns
    -------
    excessM4 : float
        Excess of the fourth-order moment, :math:`\Phi`.
    excessM6 : float
        Excess of the sixth-order moment, :math:`\Psi`.

    Notes
    -----
    For symbols :math:`a`, the coefficients are ([1], Eq. (6))

    .. math::
        \Phi = \frac{E\{|a|^4\}}{E^2\{|a|^2\}} - 2, \qquad
        \Psi = \frac{E\{|a|^6\}}{E^3\{|a|^2\}} - 9\frac{E\{|a|^4\}}{E^2\{|a|^2\}} + 12.

    Both are zero for circular complex Gaussian symbols, for which the normalized moments are 2 and 6. They
    are used in the enhanced Gaussian noise (EGN) model of the nonlinear interference in optical
    fibers (see :func:`optic.models.fiberGNmodels.EGNmodelNyquistWDM`).

    Examples
    --------
    The symbols of QPSK have constant magnitude, so that all the normalized moments are equal to
    1. The higher the order of the QAM constellation, the closer it is to a Gaussian distribution:

    >>> [float(np.round(v, 3)) for v in excessMoments(grayMapping(4, "qam"))]
    [-1.0, 4.0]
    >>> [float(np.round(v, 3)) for v in excessMoments(grayMapping(16, "qam"))]
    [-0.68, 2.08]

    References
    ----------
    [1] A. Carena, G. Bosco, V. Curri, Y. Jiang, P. Poggiolini, e F. Forghieri, “EGN model of non-linear fiber propagation”, Optics Express, vol. 22, nº 13, p. 16335–16362, jun. 2014, doi: 10.1364/OE.22.016335.
    """
    constSymb = np.asarray(constSymb).ravel()
    if px is None or len(px) == 0:
        px = np.ones(constSymb.size)
    px = np.asarray(px, dtype=np.float64).ravel()
    px = px / np.sum(px)

    power = np.abs(constSymb) ** 2
    Es = np.sum(power * px)
    if np.abs(np.sum(constSymb * px)) > 1e-6 * np.sqrt(Es):
        raise ValueError("The constellation should have zero mean.")

    m4 = np.sum(power**2 * px) / Es**2  # normalized fourth-order moment
    m6 = np.sum(power**3 * px) / Es**3  # normalized sixth-order moment

    return m4 - 2, m6 - 9 * m4 + 12


def grayBitMap(M):
    """
    Bits of each symbol of the constellations generated by `grayMapping`.

    Parameters
    ----------
    M : int
        Modulation order.

    Returns
    -------
    np.array of shape (M, log2(M))
        Row m has the bits of the m-th symbol, with the most significant bit first.

    Examples
    --------
    >>> grayBitMap(4)
    array([[0, 0],
           [0, 1],
           [1, 0],
           [1, 1]])
    """
    b = int(np.log2(M))
    return dec2bitarray(np.arange(M), b).reshape(-1, b)
