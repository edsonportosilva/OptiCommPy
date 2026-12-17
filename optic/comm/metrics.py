"""
================================================================================
Metrics for signal and performance characterization (:mod:`optic.comm.metrics`)
================================================================================

.. autosummary::
   :toctree: generated/

   bert                     -- Calculate BER and Q-factor for optical communication using On-Off Keying (OOK).
   fastBERcalc              -- Monte Carlo BER/SER/SNR calculation
   calcLLR                  -- LLR calculation assuming a circular AGWN channel model
   calcExtrLLR              -- Calculate the extrinsic bit LLRs assuming an auxiliary Gaussian channel model
   monteCarloGMI            -- Monte Carlo based generalized mutual information (GMI) estimation
   monteCarloMI             -- Monte Carlo based mutual information (MI) estimation
   calcMI                   -- Mutual information (MI) calculation for AWGN channels
   Qfunc                    -- Calculate function :math:`Q(x)`
   calcEVM                  -- Calculate error vector magnitude (EVM) metrics
   theoryBER                -- Theoretical bit error probability for PAM/QAM/PSK in AWGN channel
   theoryMI                 -- Calculate mutual information for the DCMC AWGN channel
   theoryGMI                -- Calculate generalized mutual information for the DCMC AWGN channel
   calcLinOSNR              -- Calculate the OSNR evolution in a multi-span fiber transmission system
"""

"""Metrics for signal and performance characterization."""
import logging as logg
import math
from collections import defaultdict

import numpy as np
import scipy.constants as const
from numba import njit, prange
from scipy.integrate import dblquad, quad
from scipy.special import erfc

from optic.comm.modulation import demodulateGray, grayMapping, minEuclid
from optic.dsp.core import pnorm, signalPower
from optic.utils import dB2lin, dec2bitarray, llr2bitProb


def bert(Irx, bitsTx=None, seed=123):
    r"""
    Calculate Bit Error Rate (BER) and Q-factor for optical communication using On-Off Keying (OOK).

    Parameters
    ----------
    Irx : np.array
        Received signal intensity values.

    bitsTx : np.array, optional
        Transmitted bit sequence. If not provided, a random bit sequence is generated.

    seed : int, optional
        Random seed for bit sequence generation when bitsTx is not provided.

    Returns
    -------
    BER : float
        Bit Error Rate, a measure of the number of erroneous bits relative to the total bits.

    Q : float
        Q-factor, a measure of signal quality in the communication system.

    Notes
    -----
    This function calculates the BER and Q-factor for an optical communication system using On-Off Keying (OOK) modulation.
    The received signal intensity `Irx` and an optional transmitted bit sequence `bitsTx` are required. If `bitsTx` is not provided,
    a random bit sequence is generated using the specified `seed`.

    The following statistics are calculated for the received signal:
    - :math:`I_1`: The average value of the signal when the transmitted bit is 1.
    - :math:`I_0`: The average value of the signal when the transmitted bit is 0.
    - :math:`\sigma_1`: The standard deviation of the signal when the transmitted bit is 1.
    - :math:`\sigma_0`: The standard deviation of the signal when the transmitted bit is 0.

    The optimal decision threshold `Id` and the Q-factor are calculated based on the signal statistics.

    The function then applies the optimal decision rule to estimate the received bit sequence `bitsRx`. The Bit Error Rate (BER) is calculated
    by comparing `bitsRx` to `bitsTx`.

    Assuming that the received signal, conditioned on each transmitted bit, is
    Gaussian distributed with mean :math:`I_b` and standard deviation
    :math:`\sigma_b`, :math:`b \in \{0, 1\}`, the decision threshold that minimizes
    the bit error rate is well approximated by

    .. math::
        I_D = \frac{\sigma_0 I_1 + \sigma_1 I_0}{\sigma_0 + \sigma_1}, \tag{1}

    for which the error probabilities of the two symbols are equal. The quality of
    the signal is summarized by the Q-factor,

    .. math::
        Q = \frac{I_1 - I_0}{\sigma_1 + \sigma_0}, \tag{2}

    which is related to the bit error probability by

    .. math::
        P_b = \frac{1}{2}\,\mathrm{erfc}\left(\frac{Q}{\sqrt{2}}\right)
        \approx \frac{e^{-Q^2/2}}{Q\sqrt{2\pi}}. \tag{3}

    For example, :math:`Q = 6` corresponds to :math:`P_b \approx 10^{-9}`.

    References
    ----------
    [1] Agrawal, Govind P. Fiber-optic communication systems. John Wiley & Sons, 2012.

    """
    if bitsTx is None:
        np.random.seed(seed=seed)  # fixing the seed

        # generate reference pseudo-random bit sequence
        bitsTx = np.random.randint(2, size=Irx.size)

    # get received signal statistics
    I1 = np.mean(Irx[bitsTx == 1])  # average value of I1
    I0 = np.mean(Irx[bitsTx == 0])  # average value of I0

    std1 = np.std(Irx[bitsTx == 1])  # standard deviation std1 of I1
    std0 = np.std(Irx[bitsTx == 0])  # standard deviation std0 of I0

    Id = (std1 * I0 + std0 * I1) / (std1 + std0)  # optimal decision threshold
    Q = (I1 - I0) / (std1 + std0)  # Qfactor

    # apply the optimal decision rule
    bitsRx = np.empty(bitsTx.size)
    bitsRx[Irx > Id] = 1
    bitsRx[Irx <= Id] = 0

    # calculate the BER
    err = np.logical_xor(bitsRx, bitsTx)

    BER = np.mean(err)

    return BER, Q


def fastBERcalc(rx, tx, M, constType, px=None):
    r"""
    Monte Carlo BER/SER/SNR calculation.

    Parameters
    ----------
    rx : np.array
        Received symbol sequence.
    tx : np.array
        Transmitted symbol sequence.
    M : int
        Modulation order.
    constType : string
        Modulation type: 'qam', 'psk', 'pam' or 'ook'.
    px : (M, 1) np.array
        Prior symbol probabilities.

    Returns
    -------
    BER : np.array
        Bit-error-rate.
    SER : np.array
        Symbol-error-rate.
    SNR : np.array
        Estimated SNR from the received constellation.

    Notes
    -----
    Before the error counting, the received symbols :math:`y[k]` are aligned with the
    transmitted ones :math:`x[k]`: for QAM and PSK, a constant complex gain
    :math:`\hat{h} = \frac{1}{N}\sum_k x[k]/y[k]` compensates a residual amplitude
    scaling and phase rotation, and both sequences are normalized to unit power. The
    signal-to-noise ratio is then estimated as

    .. math::
        \widehat{\mathrm{SNR}} = \frac{\sum_k |x[k]|^2}{\sum_k |y[k] - x[k]|^2}. \tag{1}

    The received symbols are demodulated by minimum Euclidean distance hard decisions
    and Gray demapping, and the error rates are estimated by counting,

    .. math::
        \mathrm{BER} = \frac{N_{b,err}}{N\log_2 M}, \qquad
        \mathrm{SER} = \frac{N_{s,err}}{N}, \tag{2}

    where :math:`N_{b,err}` is the number of wrong bits and :math:`N_{s,err}` is the
    number of symbols with at least one wrong bit.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.

    """
    if M != 2 and constType == "ook":
        logg.warning("OOK has only 2 symbols, but M != 2. Changing M to 2.")
        M = 2

    # constellation parameters
    if px is None:
        px = []
    if len(px) == 0:  # if px is not defined
        px = 1 / M * np.ones(M)  # assume uniform distribution

    # constellation parameters
    constSymb = grayMapping(M, constType)
    Es = np.sum(np.abs(constSymb) ** 2 * px)

    # make copies of inputs
    tx = tx.copy()
    rx = rx.copy()

    # We want all the signal sequences to be disposed in columns:
    try:
        if rx.shape[1] > rx.shape[0]:
            rx = rx.T
    except IndexError:
        rx = rx.reshape(len(rx), 1)
    try:
        if tx.shape[1] > tx.shape[0]:
            tx = tx.T
    except IndexError:
        tx = tx.reshape(len(tx), 1)
    nModes = int(tx.shape[1])  # number of sinal modes
    SNR = np.zeros(nModes)
    BER = np.zeros(nModes)
    SER = np.zeros(nModes)

    # pre-processing
    for k in range(nModes):
        if constType in ["qam", "psk"]:
            # correct (possible) phase ambiguity
            rot = np.mean(tx[:, k] / rx[:, k])
            rx[:, k] = rot * rx[:, k]
        # symbol normalization
        rx[:, k] = pnorm(rx[:, k])
        tx[:, k] = pnorm(tx[:, k])

        # estimate SNR of the received constellation
        SNR[k] = 10 * np.log10(signalPower(tx[:, k]) / signalPower(rx[:, k] - tx[:, k]))
    for k in range(nModes):
        brx = demodulateGray(np.sqrt(Es) * rx[:, k], M, constType)
        btx = demodulateGray(np.sqrt(Es) * tx[:, k], M, constType)

        err = np.logical_xor(brx, btx)
        BER[k] = np.mean(err)
        SER[k] = np.mean(np.sum(err.reshape(-1, int(np.log2(M))), axis=1) > 0)
    return BER, SER, SNR


@njit(parallel=True, cache=True)
def calcLLR(rxSymb, σ2, constSymb, bitMap, px, maxLog=False):
    r"""
    LLR calculation assuming a circular AGWN channel model.

    Parameters
    ----------
    rxSymb : np.array
        Received symbol sequence.
    σ2 : scalar
        Noise variance.
    constSymb : (M, 1) np.array
        Constellation symbols.
    bitMap : (M, log2(M)) np.array
            Bit-to-symbol mapping.
    px : (M, 1) np.array
        Prior symbol probabilities.
    maxLog : bool, optional
        If True, use the Max-Log approximation for LLR calculation.

    Returns
    -------
    LLRs : np.array
        sequence of calculated LLRs.

    Notes
    -----
    For a transmitted symbol :math:`x` drawn from the constellation
    :math:`\mathcal{X}` with probability :math:`p(x)`, and an additive circular
    Gaussian noise with variance :math:`\sigma^2`, the log-likelihood ratio (LLR) of
    the :math:`i`-th bit of the symbol, given the received sample :math:`y`, is

    .. math::
        \Lambda_i(y) = \ln\frac{P(b_i = 0 \mid y)}{P(b_i = 1 \mid y)}
        = \ln\frac{\sum_{x \in \mathcal{X}_i^0} p(x)\,
        \exp\left(-|y-x|^2/\sigma^2\right)}
        {\sum_{x \in \mathcal{X}_i^1} p(x)\,\exp\left(-|y-x|^2/\sigma^2\right)}, \tag{1}

    where :math:`\mathcal{X}_i^b` is the subset of constellation points whose
    :math:`i`-th bit is :math:`b`. The max-log approximation replaces each sum by its
    largest term,

    .. math::
        \Lambda_i(y) \approx
        \max_{x \in \mathcal{X}_i^0}\left[-\frac{|y-x|^2}{\sigma^2} + \ln p(x)\right]
        - \max_{x \in \mathcal{X}_i^1}\left[-\frac{|y-x|^2}{\sigma^2} + \ln p(x)\right], \tag{2}

    which avoids the evaluation of exponentials and logarithms at the cost of a small
    loss of accuracy at low SNR. Positive LLRs favor the bit value 0.

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.

    """
    M = len(constSymb)
    b = int(np.log2(M))

    LLRs = np.zeros(len(rxSymb) * b)

    if maxLog:
        # Pre-compute log-priors (adding a small epsilon to avoid log(0) if any px is 0)
        logPx = np.log(px + 1e-12)

        for i in prange(len(rxSymb)):
            # Calculate the log-domain metric for all M symbols
            # metric = -|y - s|^2 / sigma^2 + ln(P(x))
            metric = -(np.abs(rxSymb[i] - constSymb) ** 2) / σ2 + logPx

            for indBit in range(b):
                # Find the maximum metric for bits 0 and 1 (Max-Log approximation)
                max0 = np.max(metric[bitMap[:, indBit] == 0])
                max1 = np.max(metric[bitMap[:, indBit] == 1])

                # LLR = max(metric_0) - max(metric_1)
                LLRs[i * b + indBit] = max0 - max1
    else:
        for i in prange(len(rxSymb)):
            # Calculate the probability of each symbol
            prob = np.exp((-np.abs(rxSymb[i] - constSymb) ** 2) / σ2) * px

            for indBit in range(b):
                p0 = np.sum(prob[bitMap[:, indBit] == 0])
                p1 = np.sum(prob[bitMap[:, indBit] == 1])

                LLRs[i * b + indBit] = np.log(p0) - np.log(p1)
    return LLRs


@njit(parallel=True, cache=True)
def calcExtrLLR(bitLLR, x, xMu, xNu, M, constSymb, bitMap, px=None, prec=np.float32):
    """
    Calculate the extrinsic LLRs assuming an auxiliary Gaussian channel model.

    Parameters
    -----------
    bitLLR : np.array of shape (q*numSymb,)
        received bit LLRs
    x : np.array of shape (numSymb,)
        received symbols
    xMu : np.array of shape (numSymb,)
        mean of the received symbols
    xNu : np.array of shape (numSymb,)
        variance of the received symbols
    M : int
        modulation order
    constSymb : np.array of shape (M,)
        constellation symbols
    bitMap : np.array of shape (M, q)
        bit mapping of the constellation symbols
    px : np.array of shape (M,), optional
        prior probabilities of the constellation symbols, if None, uniform distribution is used

    Returns
    -------
    LLRe : np.array of shape (q*numSymb,)
        extrinsic LLRs for each bit
    """
    numFloor = 1e-3  # minimum variance to avoid division by zero
    probFloor = 1e-4  # minimum probability to avoid log(0)

    q = int(np.log2(M))
    numSymb = len(x)

    if px is None:
        px = np.ones(M, dtype=prec) / M

    LLRe = np.zeros((numSymb, q), dtype=prec)
    constBits1 = bitMap.astype(prec)
    constBits0 = 1.0 - constBits1

    Pb1 = llr2bitProb(bitLLR.reshape((numSymb, q))).astype(prec)
    Pb1 = np.clip(Pb1, probFloor, 1 - probFloor)
    Pb0 = 1.0 - Pb1

    for indSymb in prange(numSymb):
        mu = xMu[indSymb]
        var = max(xNu[indSymb], numFloor)

        # Gaussian likelihood
        psi_gsi = np.empty(M, dtype=prec)
        for m in range(M):
            diff_real = x[indSymb].real - (mu * constSymb[m]).real
            diff_imag = x[indSymb].imag - (mu * constSymb[m]).imag
            diff_abs2 = diff_real**2 + diff_imag**2
            psi_gsi[m] = (1.0 / (np.pi * var)) * np.exp(-diff_abs2 / var) * px[m]

        # Compute symbol prior from bit probabilities
        priorProbSymb = np.ones(M, dtype=prec)
        probProd = np.empty((M, q), dtype=prec)
        for m in range(M):
            for b in range(q):
                probProd[m, b] = (
                    Pb1[indSymb, b] * constBits1[m, b]
                    + Pb0[indSymb, b] * constBits0[m, b]
                )
                priorProbSymb[m] *= probProd[m, b]

        # Compute extrinsic LLRs
        for b in range(q):
            Pe1 = 0.0
            Pe0 = 0.0
            for m in range(M):
                extrPrior = priorProbSymb[m] / probProd[m, b]
                if bitMap[m, b] == 1:
                    Pe1 += psi_gsi[m] * extrPrior
                else:
                    Pe0 += psi_gsi[m] * extrPrior

            Pe1 = min(max(Pe1, probFloor), 1 - probFloor)
            Pe0 = min(max(Pe0, probFloor), 1 - probFloor)
            LLRe[indSymb, b] = np.log(Pe0 / Pe1)

    return LLRe.flatten()


def monteCarloGMI(rx, tx, M, constType, px=None, bitMap=None):
    r"""
    Monte Carlo based generalized mutual information (GMI) estimation.

    Parameters
    ----------
    rx : np.array
        Received symbol sequence.
    tx : np.array
        Transmitted symbol sequence.
    M : int
        Modulation order.
    constType : string
        Modulation type: 'qam' or 'psk'
    px : (M, 1) np.array
        Prior symbol probabilities. The default is [].
    bitMap : (M, b) np.array
        Bit mapping matrix. The default is None.

    Returns
    -------
    GMI : np.array
        Generalized mutual information values.
    NGMI : np.array
        Normalized mutual information.

    Notes
    -----
    The generalized mutual information (GMI) is an achievable rate, in bits per
    symbol, for systems with bit-wise decoding, where a binary FEC decoder processes
    the bit LLRs independently. For a constellation with :math:`m = \log_2 M` bits per
    symbol, it is estimated from :math:`N` transmitted symbols as

    .. math::
        \mathrm{GMI} \approx H(X) - \sum_{i=1}^{m}\frac{1}{N}\sum_{k=1}^{N}
        \log_2\left(1 + e^{(2b_{k,i} - 1)\Lambda_{k,i}}\right), \tag{1}

    where :math:`H(X) = -\sum_x p(x)\log_2 p(x)` is the entropy of the transmitted
    symbols, :math:`b_{k,i}` is the :math:`i`-th bit of the :math:`k`-th symbol and
    :math:`\Lambda_{k,i}` is its LLR (see :func:`calcLLR`), computed assuming an
    AWGN channel whose noise variance is estimated from the data. Each term of the
    inner sum is equal to :math:`-\log_2 P(b_{k,i} \mid y_k)`, the information that
    is still missing about the transmitted bit after the observation of
    :math:`y_k`. The normalized GMI,

    .. math::
        \mathrm{NGMI} = \frac{\mathrm{GMI}}{H(X)}, \tag{2}

    is the fraction of the transmitted information that is recovered, and is
    commonly used as a threshold for soft-decision FEC decoders.

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.

    """
    if px is None:
        px = []
    # constellation parameters
    constSymb = grayMapping(M, constType)
    b = int(np.log2(M))

    # if bitMap is not provided, consider Gray mapping
    if bitMap is None:
        bitMap = dec2bitarray(np.arange(len(constSymb)), b)
        bitMap = bitMap.reshape(-1, b)

    # We want all the signal sequences to be disposed in columns:
    try:
        if rx.shape[1] > rx.shape[0]:
            rx = rx.T
    except IndexError:
        rx = rx.reshape(len(rx), 1)
    try:
        if tx.shape[1] > tx.shape[0]:
            tx = tx.T
    except IndexError:
        tx = tx.reshape(len(tx), 1)
    nModes = int(tx.shape[1])  # number of sinal modes
    GMI = np.zeros(nModes)
    NGMI = np.zeros(nModes)

    if len(px) == 0:  # if px is not defined, assume uniform distribution
        px = 1 / M * np.ones(constSymb.shape)

    # Normalize constellation
    Es = np.sum(np.abs(constSymb) ** 2 * px)
    constSymb = constSymb / np.sqrt(Es)

    # Calculate source entropy
    H = np.sum(-px * np.log2(px))

    # symbol normalization
    for k in range(nModes):
        if constType in ["qam", "psk"]:
            # correct (possible) phase ambiguity
            rot = np.mean(tx[:, k] / rx[:, k])
            rx[:, k] = rot * rx[:, k]
        # symbol normalization
        rx[:, k] = pnorm(rx[:, k])
        tx[:, k] = pnorm(tx[:, k])
    for k in range(nModes):
        # set the noise variance
        noiseVar = np.var(rx[:, k] - tx[:, k], axis=0)

        if constType in ["pam", "ook"]:
            noiseVar *= 2

        # demodulate transmitted symbol sequence
        btx = demodulateGray(np.sqrt(Es) * tx[:, k], M, constType)

        # soft demodulation of the received symbols
        LLRs = calcLLR(rx[:, k], noiseVar, constSymb, bitMap, px)

        # LLR clipping
        LLRs[LLRs == np.inf] = 500
        LLRs[LLRs == -np.inf] = -500

        # Compute bitwise MIs and their sum
        MIperBitPosition = np.zeros(b)

        for n in range(b):
            MIperBitPosition[n] = H / b - np.mean(
                np.log2(1 + np.exp((2 * btx[n::b] - 1) * LLRs[n::b]))
            )
        GMI[k] = np.sum(MIperBitPosition)
        NGMI[k] = GMI[k] / H
    return GMI, NGMI


def monteCarloMI(rx, tx, M, constType, px=None):
    r"""
    Monte Carlo based mutual information (MI) estimation.

    Parameters
    ----------
    rx : np.array
        Received symbol sequence.
    tx : np.array
        Transmitted symbol sequence.
    M : int
        Modulation order.
    constType : string
        Modulation type: 'qam' or 'psk'
    px : (M, 1) np.array
        p.m.f. of the constellation symbols. The default is [].

    Returns
    -------
    MI : np.array
        Estimated MI values.

    Notes
    -----
    The mutual information :math:`I(X;Y)` between the transmitted and the received
    symbols is the maximum achievable rate, in bits per symbol, for a given input
    distribution :math:`p(x)` with symbol-wise decoding. After aligning and
    normalizing the received symbols with respect to the transmitted ones, the noise
    variance :math:`\sigma^2` is estimated from the data, and :math:`I(X;Y)` is
    estimated by assuming an AWGN channel with this noise variance (see
    :func:`calcMI`).

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.

    """
    if px is None:
        px = []
    if len(px) == 0:  # if px is not defined
        px = 1 / M * np.ones(M)  # assume uniform distribution
    # constellation parameters
    constSymb = grayMapping(M, constType)
    Es = np.sum(np.abs(constSymb) ** 2 * px)
    constSymb = constSymb / np.sqrt(Es)

    # We want all the signal sequences to be disposed in columns:
    try:
        if rx.shape[1] > rx.shape[0]:
            rx = rx.T
    except IndexError:
        rx = rx.reshape(len(rx), 1)
    try:
        if tx.shape[1] > tx.shape[0]:
            tx = tx.T
    except IndexError:
        tx = tx.reshape(len(tx), 1)
    nModes = int(rx.shape[1])  # number of sinal modes
    MI = np.zeros(nModes)

    for k in range(nModes):
        if constType in ["qam", "psk"]:
            # correct (possible) phase ambiguity
            rot = np.mean(tx[:, k] / rx[:, k])
            rx[:, k] = rot * rx[:, k]
        # symbol normalization
        rx[:, k] = pnorm(rx[:, k])
        tx[:, k] = pnorm(tx[:, k])

    # Estimate noise variance from the data
    noiseVar = np.var(rx - tx, axis=0)

    for k in range(nModes):
        σ2 = noiseVar[k]
        MI[k] = calcMI(rx[:, k], tx[:, k], σ2, constSymb, px)
    return MI


@njit(cache=True)
def calcMI(rx, tx, σ2, constSymb, pX):
    r"""
    Mutual information (MI) calculation for AWGN channels.

    Parameters
    ----------
    rx : np.array
        Received symbol sequence.
    tx : np.array
        Transmitted symbol sequence.
    σ2 : scalar
        Noise variance.
    constSymb : (M,) np.array
        Constellation symbols.
    pX : (M,) np.array
        Prob. mass function (p.m.f.) of the constellation symbols.

    Returns
    -------
    scalar
        Estimated mutual information.

    Notes
    -----
    The mutual information is computed as

    .. math::
        I(X;Y) = H(X) - H(X \mid Y), \qquad
        H(X) = -\sum_{x \in \mathcal{X}} p(x)\log_2 p(x), \tag{1}

    where the conditional entropy is estimated by Monte Carlo averaging over the
    :math:`N` pairs of transmitted and received symbols :math:`(x_k, y_k)`,

    .. math::
        H(X \mid Y) \approx -\frac{1}{N}\sum_{k=1}^{N}
        \log_2\frac{p(y_k \mid x_k)\,p(x_k)}
        {\sum_{x \in \mathcal{X}} p(y_k \mid x)\,p(x)}. \tag{2}

    The channel transition probability is that of the AWGN channel with noise
    variance :math:`\sigma^2`, i.e.
    :math:`p(y \mid x) \propto \exp\left(-|y-x|^2/\sigma^2\right)` for complex
    symbols and :math:`p(y \mid x) \propto \exp\left[-(y-x)^2/(2\sigma^2)\right]` for
    real symbols (the normalization constants cancel out in Eq. (2)). When the
    actual channel is not AWGN, the result is a lower bound on the mutual information
    of the channel, achievable by a receiver designed for the AWGN channel.
    """
    N = len(rx)
    H_XgY = 0.0

    # Unconditional Entropy H(X)
    H_X = np.sum(-pX * np.log2(np.maximum(pX, 1e-50)))

    # Dimensionality Toggle: Adjust variance scale based on data type
    is_real = not (np.iscomplexobj(rx) or np.iscomplexobj(constSymb))
    var_scale = 2.0 * σ2 if is_real else σ2

    for k in range(N):
        # Index of the actually transmitted symbol
        indSymb = np.argmin(np.abs(tx[k] - constSymb))

        # log2 p(Y|X) for the transmitted symbol
        log2_pYgX = -(1.0 / var_scale) * np.abs(rx[k] - tx[k]) ** 2 * np.log2(np.exp(1))

        # p(Y) = sum_x( p(Y|X=x)*p(X=x) ) over all constellation points
        pXY = np.exp(-(1.0 / var_scale) * np.abs(rx[k] - constSymb) ** 2) * pX
        pY = np.sum(pXY)

        # H(X|Y) Accumulation: -( log2(p(Y|X)) + log2(p(X)) - log2(p(Y)) )
        # Using max() to prevent log2(0) underflow at very high SNRs
        H_XgY -= log2_pYgX + np.log2(pX[indSymb]) - np.log2(max(pY, 1e-300))

    H_XgY = H_XgY / N

    return H_X - H_XgY


def Qfunc(x):
    r"""
    Calculate function Q(x).

    Parameters
    ----------
    x : scalar
        function input.

    Returns
    -------
    scalar
        value of Q(x).

    Notes
    -----
    The Gaussian Q-function is the tail probability of the standard normal
    distribution,

    .. math::
        Q(x) = \frac{1}{\sqrt{2\pi}}\int_{x}^{\infty} e^{-u^2/2}\,du
        = \frac{1}{2}\,\mathrm{erfc}\left(\frac{x}{\sqrt{2}}\right). \tag{1}

    It gives the probability that a zero-mean Gaussian random variable with unit
    variance exceeds :math:`x`, and appears in most error probability expressions for
    AWGN channels.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.

    """
    return 0.5 * erfc(x / np.sqrt(2))


def calcEVM(symb, M, constType, symbTx=None):
    r"""
    Calculate error vector magnitude (EVM) metrics.

    Parameters
    ----------
    symb : np.array
        Sequence of noisy symbols.
    M : int
        Constellation order.
    constType : string
        Modulation type: 'pam', 'qam' or 'psk'
    symbTx : np.array, optional
        Sequence of transmitted symbols (noiseless). The default is [].

    Returns
    -------
    EVM : np.array
        Squared error vector magnitude per signal dimension, i.e. the ratio
        between the power of the error vector and the power of the reference
        symbols (linear scale). The rms EVM in percent is ``100*np.sqrt(EVM)``,
        and ``10*np.log10(EVM)`` gives the EVM in dB.

    Notes
    -----
    The error vector magnitude (EVM) measures the deviation of the received symbols
    :math:`y[k]` from their references :math:`x[k]`. Both are normalized to unit
    average power, and the value returned for each signal dimension is the ratio of
    the power of the error vector to the power of the reference symbols,

    .. math::
        \mathrm{EVM}^2 = \frac{\sum_k |y[k] - x[k]|^2}{\sum_k |x[k]|^2}. \tag{1}

    If the transmitted symbols are provided, they are used as references (after a
    constant complex gain alignment for QAM and PSK); otherwise, the references are
    the closest constellation points (data-aided or decision-directed EVM). The rms
    EVM in percent is :math:`100\sqrt{\mathrm{EVM}^2}`, and, for an AWGN channel with
    data-aided references, :math:`\mathrm{EVM}^2 \approx 1/\mathrm{SNR}`.

    References
    ----------
    [1] R. A. Shafik, et al, “On the error vector magnitude as a performance metric and comparative analysis”, em 2006 International Conference on Emerging Technologies, 2006, p. 27–31. doi: 10.1109/ICET.2006.335992.

    [2] H. A. Mahmoud e H. Arslan, “Error vector magnitude to SNR conversion for nondata-aided receivers”, IEEE Transactions on Wireless Communications, vol. 8, nº 5, p. 2694–2704, 2009, doi: 10.1109/TWC.2009.080862.

    """
    if symbTx is None:
        symbTx = []
    symb = pnorm(symb)

    # We want all the signal sequences to be disposed in columns:
    try:
        if symb.shape[1] > symb.shape[0]:
            symb = symb.T
    except IndexError:
        symb = symb.reshape(len(symb), 1)
    if len(symbTx):  # if symbTx is provided
        try:
            if symbTx.shape[1] > symbTx.shape[0]:
                symbTx = symbTx.T
        except IndexError:
            symbTx = symbTx.reshape(len(symbTx), 1)
        symbTx = pnorm(symbTx)
    # constellation parameters
    constSymb = grayMapping(M, constType)
    constSymb = pnorm(constSymb)

    EVM = np.zeros(symb.shape[1])

    for ii in range(symb.shape[1]):
        if not len(symbTx):
            decided = np.zeros(symb.shape[0], dtype="complex")
            ind = minEuclid(symb[:, ii], constSymb)  # min. dist. decision
            decided = constSymb[ind]
        else:
            if constType in ["qam", "psk"]:
                # Erasures cannot estimate the complex gain, but they still
                # contribute to the error against the full reference sequence.
                nonzero = symb[:, ii] != 0
                if np.any(nonzero):
                    rot = np.mean(symbTx[nonzero, ii] / symb[nonzero, ii])
                    symb[:, ii] = rot * symb[:, ii]
            decided = symbTx[:, ii]

        EVM[ii] = np.mean(np.abs(symb[:, ii] - decided) ** 2) / np.mean(
            np.abs(decided) ** 2
        )
    return EVM


def theoryBER(M, EbN0, constType):
    r"""
    Theoretical bit error probability for PAM/QAM/PSK in AWGN channel.

    Parameters
    ----------
    M : int
        Modulation order.
    EbN0 : scalar or np.array
        Signal-to-noise ratio (SNR) per bit in dB.
    constType : string
        Modulation type: 'pam', 'qam' or 'psk'

    Returns
    -------
    Pb : scalar or np.array
        Theoretical probability of bit error, with the same shape as `EbN0`.

    Notes
    -----
    All expressions are exact for every SNR and assume constellations labeled with
    the binary reflected Gray code, as generated by :func:`optic.comm.modulation.grayMapping`.
    QAM constellations must be square.

    For an average energy per bit to noise power spectral density ratio
    :math:`E_b/N_0` and :math:`k = \log_2 M` bits per symbol, the expressions
    used are:

    - Square M-QAM, with :math:`L = \sqrt{M}` and
      :math:`x = \sqrt{\frac{3k}{M-1}\frac{E_b}{N_0}}` (exact expressions [2]):

      .. math::
          P_s = 1 - \left[1 - 2\left(1 - \frac{1}{L}\right)Q(x)\right]^2, \tag{1a}

      .. math::
          P_b = \frac{2}{L\log_2 L}\sum_{b=1}^{\log_2 L}
          \sum_{i=0}^{(1-2^{-b})L-1} (-1)^{\left\lfloor \frac{i2^{b-1}}{L}\right\rfloor}
          \left(2^{b-1} - \left\lfloor \frac{i2^{b-1}}{L} + \frac{1}{2}\right\rfloor\right)
          Q\big((2i+1)\,x\big). \tag{1b}

    - M-PSK, with :math:`E_s/N_0 = kE_b/N_0` and the probability that the phase
      error :math:`\phi` exceeds :math:`\psi \in [0, \pi]` [3]

      .. math::
          F(\psi) = P(\psi < \phi < \pi) = \frac{1}{2\pi}\int_0^{\pi-\psi}
          \exp\left(-\frac{E_s}{N_0}\frac{\sin^2\psi}{\sin^2\theta}\right)d\theta, \tag{2a}

      the symbol error probability is

      .. math::
          P_s = 2F\left(\frac{\pi}{M}\right) = \frac{1}{\pi}\int_0^{\frac{(M-1)\pi}{M}}
          \exp\left(-\frac{kE_b}{N_0}\frac{\sin^2(\pi/M)}{\sin^2\theta}\right)d\theta. \tag{2b}

      The probability of detecting the symbol :math:`m` positions away from the
      transmitted one is :math:`P_m = F\left(\frac{(2m-1)\pi}{M}\right) -
      F\left(\frac{(2m+1)\pi}{M}\right)` for :math:`1 \le m < M/2`,
      :math:`P_{M/2} = 2F\left(\frac{(M-1)\pi}{M}\right)` and :math:`P_{M-m} = P_m`.
      The bit error probability is then

      .. math::
          P_b = \frac{1}{k}\sum_{m=1}^{M-1}\bar{d}_m P_m, \qquad
          \bar{d}_m = \frac{1}{M}\sum_{i=0}^{M-1} w_H\left(g_i \oplus g_{(i+m)\bmod M}\right), \tag{2c}

      where :math:`g_i` is the Gray label of the :math:`i`-th point and :math:`w_H(\cdot)`
      is the Hamming weight.

    - M-PAM, with :math:`x = \sqrt{\frac{6k}{M^2-1}\frac{E_b}{N_0}}` [2]:

      .. math::
          P_s = 2\left(1 - \frac{1}{M}\right)Q(x), \tag{3a}

      .. math::
          P_b = \frac{2}{M\log_2 M}\sum_{b=1}^{\log_2 M}
          \sum_{i=0}^{(1-2^{-b})M-1} (-1)^{\left\lfloor \frac{i2^{b-1}}{M}\right\rfloor}
          \left(2^{b-1} - \left\lfloor \frac{i2^{b-1}}{M} + \frac{1}{2}\right\rfloor\right)
          Q\big((2i+1)\,x\big). \tag{3b}

    Here :math:`Q(\cdot)` is the Gaussian Q-function (see :func:`Qfunc`). Square
    M-QAM is the product of two independent :math:`\sqrt{M}`-PAM signals, so (1b) is
    (3b) evaluated for :math:`\sqrt{M}`-PAM.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.

    [2] Cho, K., & Yoon, D. On the general BER expression of one- and two-dimensional amplitude modulations. IEEE Transactions on Communications, 50(7), 1074-1080, 2002.

    [3] Pawula, R. F., Rice, S. O., & Roberts, J. H. Distribution of the phase angle between two vectors perturbed by Gaussian noise. IEEE Transactions on Communications, 30(8), 1828-1841, 1982.

    """
    M = int(M)
    k = np.log2(M)
    EbN0lin = 10 ** (np.asarray(EbN0, dtype=np.float64) / 10)
    snr = EbN0lin.ravel()

    Ps = np.zeros(snr.size)
    Pb = np.zeros(snr.size)

    if constType == "qam":
        L = int(np.round(np.sqrt(M)))
        for ind in range(snr.size):
            x = np.sqrt(3 * k * snr[ind] / (M - 1))
            PsPAM, Pb[ind] = grayPAMErrProb(L, x)
            Ps[ind] = 1 - (1 - PsPAM) ** 2
    elif constType == "psk":
        nodes, weights = np.polynomial.legendre.leggauss(256)
        dH = grayHammingProfile(M)
        for ind in range(snr.size):
            Ps[ind], Pb[ind] = grayPSKErrProb(M, k * snr[ind], dH, nodes, weights)
    elif constType == "pam":
        for ind in range(snr.size):
            x = np.sqrt(6 * k * snr[ind] / (M**2 - 1))
            Ps[ind], Pb[ind] = grayPAMErrProb(M, x)
    else:
        raise ValueError("constType must be 'qam', 'psk', or 'pam'.")

    return Pb.reshape(EbN0lin.shape)[()]


@njit(cache=True)
def QfuncScalar(x):
    r"""
    Calculate the Gaussian Q-function for a scalar input (numba compatible).

    Parameters
    ----------
    x : float
        function input.

    Returns
    -------
    float
        value of :math:`Q(x) = \frac{1}{2}\mathrm{erfc}(x/\sqrt{2})`.
    """
    return 0.5 * math.erfc(x / math.sqrt(2.0))


@njit(cache=True)
def grayPAMErrProb(L, x):
    r"""
    Exact symbol and bit error probabilities of Gray-mapped L-PAM in AWGN.

    Parameters
    ----------
    L : int
        Number of PAM levels (power of 2).
    x : float
        Ratio between half the minimum distance and the noise standard deviation,
        :math:`x = d_{min}/(2\sigma)`.

    Returns
    -------
    Ps : float
        Symbol error probability.
    Pb : float
        Bit error probability.

    Notes
    -----
    Implements eqs. (3a) and (3b) of :func:`theoryBER`, following [1].

    References
    ----------
    [1] Cho, K., & Yoon, D. On the general BER expression of one- and two-dimensional amplitude modulations. IEEE Transactions on Communications, 50(7), 1074-1080, 2002.
    """
    m = int(np.log2(L))
    Ps = 2 * (1 - 1 / L) * QfuncScalar(x)

    Pb = 0.0
    for b in range(1, m + 1):
        p = 2 ** (b - 1)
        for i in range(int((1 - 2.0 ** (-b)) * L)):
            sign = 1.0 - 2.0 * (((i * p) // L) % 2)
            w = sign * (p - math.floor(i * p / L + 0.5))
            Pb += 2 * w * QfuncScalar((2 * i + 1) * x)

    return Ps, Pb / (L * m)


@njit(cache=True)
def grayHammingProfile(M):
    r"""
    Average Hamming distance between Gray labels of M-PSK symbols m positions apart.

    Parameters
    ----------
    M : int
        Modulation order.

    Returns
    -------
    dH : np.array
        Array of length :math:`M` with :math:`\bar{d}_m`, :math:`m = 0, \ldots, M-1`
        (eq. (2c) of :func:`theoryBER`), for the binary reflected Gray code
        :math:`g_i = i \oplus \lfloor i/2 \rfloor`.
    """
    dH = np.zeros(M)
    for m in range(1, M):
        total = 0
        for i in range(M):
            j = (i + m) % M
            v = (i ^ (i >> 1)) ^ (j ^ (j >> 1))
            while v:
                total += v & 1
                v >>= 1
        dH[m] = total / M
    return dH


@njit(cache=True)
def pskPhaseTail(ψ, EsN0, nodes, weights):
    r"""
    Probability that the M-PSK phase error falls in :math:`(\psi, \pi)`.

    Parameters
    ----------
    ψ : float
        Phase threshold in :math:`[0, \pi]`.
    EsN0 : float
        Signal-to-noise ratio per symbol (linear).
    nodes, weights : np.array
        Gauss-Legendre quadrature nodes and weights on :math:`[-1, 1]`.

    Returns
    -------
    float
        :math:`F(\psi)` from eq. (2a) of :func:`theoryBER` [1].

    References
    ----------
    [1] Pawula, R. F., Rice, S. O., & Roberts, J. H. Distribution of the phase angle between two vectors perturbed by Gaussian noise. IEEE Transactions on Communications, 30(8), 1828-1841, 1982.
    """
    b = np.pi - ψ
    if b <= 0:
        return 0.0

    a = EsN0 * math.sin(ψ) ** 2
    acc = 0.0
    for n in range(nodes.size):
        θ = 0.5 * b * (nodes[n] + 1)
        acc += weights[n] * math.exp(-a / math.sin(θ) ** 2)

    return 0.5 * b * acc / (2 * np.pi)


@njit(cache=True)
def grayPSKErrProb(M, EsN0, dH, nodes, weights):
    r"""
    Exact symbol and bit error probabilities of Gray-mapped M-PSK in AWGN.

    Parameters
    ----------
    M : int
        Modulation order.
    EsN0 : float
        Signal-to-noise ratio per symbol (linear).
    dH : np.array
        Average Hamming distances from :func:`grayHammingProfile`.
    nodes, weights : np.array
        Gauss-Legendre quadrature nodes and weights on :math:`[-1, 1]`.

    Returns
    -------
    Ps : float
        Symbol error probability.
    Pb : float
        Bit error probability.

    Notes
    -----
    Implements eqs. (2b) and (2c) of :func:`theoryBER`.
    """
    Δ = np.pi / M
    half = max(M // 2, 1)

    # F((2j+1)π/M) at the decision boundaries, j = 0, ..., M/2 - 1
    tail = np.zeros(half)
    for j in range(half):
        tail[j] = pskPhaseTail((2 * j + 1) * Δ, EsN0, nodes, weights)

    Ps = 2 * tail[0]

    Pb = 0.0
    for m in range(1, M):
        mf = min(m, M - m)
        if 2 * mf == M:
            Pm = 2 * tail[mf - 1]
        else:
            Pm = tail[mf - 1] - tail[mf]
        Pb += dH[m] * Pm

    return Ps, Pb / np.log2(M)


@njit(cache=True, fastmath=True)
def condEntropy(yI, yQ, const, pX, ind, σ):
    """
    Calculate conditional entropy :math:`H(X|Y=y)` for the DCMC AWGN channel.

    Parameters
    ----------
    yI, yQ : float
        Real and imaginary parts of the received signal Y.
    const : array_like
        Constellation of complex-valued transmitted symbols.
    pX : array_like
        Probability of each transmitted symbol.
    ind : int
        Index of the transmitted symbol.
    σ : float
        Standard deviation of the Gaussian noise.

    Returns
    -------
    float
        conditional entropy :math:`H(X|Y=y)` for the DCMC AWGN channel.

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.
    """
    π = np.pi
    prob = 0
    M = len(const)

    for ii in prange(len(const)):
        xI = const[ii].real
        xQ = const[ii].imag
        prob += (
            1
            / (2 * π * σ**2)
            * np.exp(-((yI - xI) ** 2 + (yQ - xQ) ** 2) / (2 * σ**2))
            * pX[ii]
        )

    log2pY = np.log2(max([prob, 1e-50]))

    xI = const[ind].real
    xQ = const[ind].imag

    expTerm = (
        1 / (2 * π * σ**2) * np.exp(-((yI - xI) ** 2 + (yQ - xQ) ** 2) / (2 * σ**2))
    )

    int1 = expTerm * np.log2(max(expTerm, 1e-50))  # p(Y|X)*log2(p(Y|X))

    int2 = expTerm * np.log2(pX[ind])  # p(Y|X)*log2(p(X))

    int3 = expTerm * log2pY  # p(Y|X)*log2(p(Y))

    return (
        -(int1 + int2 - int3) * pX[ind]
    )  # integral of p(Y,X)*log2(p(Y|X)p(X)/p(Y)) = H(X|Y)


@njit(cache=True)
def minR(R, x):
    """
    Find the index of the minimum absolute difference between an array R and a value x.

    Parameters
    ----------
    R : array_like
        Array of values.
    x : float
        Value for comparison.

    Returns
    -------
    int
        Index of the minimum absolute difference.
    """
    return np.argmin(np.abs(R - np.abs(x)))


def theoryMI(M, constType, SNR, pX=None, symmetry=True, lim=np.inf, tol=1e-3):
    r"""
    Calculate mutual information for discrete input continuous output the memoryless AWGN channel (DCMC).

    Parameters
    ----------
    M : int
        Number of symbols in the constellation.
    constType : str
        Type of constellation ('qam', 'psk').
    SNR : float
        Signal-to-noise ratio in dB.
    pX : array_like, optional
        Probability of each transmitted symbol (default is None).
    symmetry : bool, optional
        Flag to exploit rotational symmetry of the constellation (default is True).
    lim : int, optional
        Limit for numerical integration (default is np.inf).
    tol : float, optional
        Tolerance for numerical integration error (default is 1e-3).

    Returns
    -------
    float
        Mutual information for the given parameters.

    Notes
    -----
    For a discrete-input continuous-output memoryless channel (DCMC) with additive
    white Gaussian noise, the mutual information is

    .. math::
        I(X;Y) = H(X) - \sum_{x \in \mathcal{X}} p(x)\int p(y \mid x)
        \log_2\frac{p(y)}{p(y \mid x)\,p(x)}\,dy, \tag{1}

    with :math:`p(y) = \sum_{x} p(y \mid x)\,p(x)` and, for complex constellations
    normalized to unit average energy,

    .. math::
        p(y \mid x) = \frac{1}{2\pi\sigma^2}
        \exp\left(-\frac{|y-x|^2}{2\sigma^2}\right), \qquad
        \sigma^2 = \frac{1}{2\,\mathrm{SNR}}, \tag{2}

    where :math:`\sigma^2` is the noise variance per real dimension (for PAM, a
    real-valued Gaussian with :math:`\sigma^2 = 1/\mathrm{SNR}` is used). The integral
    in Eq. (1) is evaluated numerically. Since the integrand of constellation points
    with the same magnitude is identical for rotationally symmetric constellations,
    the integral may be computed once for each group of such points
    (``symmetry=True``).

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.
    """
    if pX is None:
        pX = 1 / M * np.ones(M)

    constSymb = grayMapping(M, constType)  # get constellation
    Es = np.sum(np.abs(constSymb) ** 2 * pX)  # calculate average symbol energy
    constSymb = constSymb / np.sqrt(Es)  # normalize average symbol energy

    if constType in ["pam", "ook"]:
        σ = np.sqrt(1 / dB2lin(SNR))  # noise std per dimension
    else:
        σ = np.sqrt((1 / 2) * 1 / dB2lin(SNR))  # noise std per dimension

    MI = -np.sum(pX * np.log2(pX))

    if symmetry:
        # Exploit rotational symmetry of the constellation to speed up calculations
        groups = defaultdict(list)
        for i, x in enumerate(constSymb):
            key = round(abs(x) / 1e-14) * 1e-14
            groups[key].append(i)

        for key, indices in groups.items():
            # Choose a representative index for the group
            rep_index = indices[0]
            # Number of elements sharing the same |constSymb|
            count = len(indices)
            MI -= (
                dblquad(
                    condEntropy,
                    -lim,
                    lim,
                    -lim,
                    lim,
                    args=(constSymb, pX, rep_index, σ),
                    epsabs=tol,
                )[0]
                * count
            )

    else:
        for ind in range(len(constSymb)):
            MI -= dblquad(
                condEntropy,
                -lim,
                lim,
                -lim,
                lim,
                args=(constSymb, pX, ind, σ),
                epsabs=tol,
            )[0]

    return MI


def theoryGMI(M, constType, SNR, bitMap=None, pX=None, lim=None, tol=1e-3):
    r"""
    Calculate generalized mutual information (GMI) for discrete input continuous output the memoryless AWGN channel (DCMC).

    Parameters
    ----------
    M : int
        Number of symbols in the constellation.
    constType : str
        Type of constellation ('qam', 'psk').
    SNR : float
        Signal-to-noise ratio in dB.
    bitMap : array_like
        Bit mapping of the constellation symbols (shape: M x log2(M)).
    pX : array_like, optional
        Probability of each transmitted symbol (default is None).
    lim : float, optional
        Limit for numerical integration (default is np.inf).
    tol : float, optional
        Tolerance for numerical integration error (default is 1e-3).

    Returns
    -------
    float
        Theoretical GMI for the given parameters.

    Notes
    -----
    The generalized mutual information of a bit-interleaved coded modulation (BICM)
    system with :math:`m = \log_2 M` bits per symbol is the sum of the mutual
    informations between each bit :math:`B_i` of the symbol and the channel output,

    .. math::
        \mathrm{GMI} = \sum_{i=1}^{m} I(B_i; Y)
        = \sum_{i=1}^{m}\left[H(B_i) - H(B_i \mid Y)\right], \tag{1}

    where the channel law of each bit is the mixture of the AWGN transition
    probabilities of the constellation points that carry it,

    .. math::
        p(y \mid B_i = b) = \frac{1}{P(B_i = b)}
        \sum_{x \in \mathcal{X}_i^b} p(x)\,p(y \mid x). \tag{2}

    The conditional entropies :math:`H(B_i \mid Y)` are evaluated by numerical
    integration. The GMI depends on the bit mapping and is upper bounded by the
    mutual information of the constellation (see :func:`theoryMI`), being close to it
    for Gray mapping.

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.
    """
    # if pX is not provided, assume uniform distribution
    if pX is None:
        pX = np.ones(M) / M

    constSymb = grayMapping(M, constType)
    b = int(np.log2(M))

    # if bitMap is not provided, consider Gray mapping
    if bitMap is None:
        bitMap = dec2bitarray(np.arange(len(constSymb)), b)
        bitMap = bitMap.reshape(-1, b)

    Es = np.sum(np.abs(constSymb) ** 2 * pX)
    constSymb = constSymb / np.sqrt(Es)

    if constType in ["pam", "ook"]:
        σ = np.sqrt(1 / dB2lin(SNR))
    else:
        σ = np.sqrt((1 / 2) * 1 / dB2lin(SNR))

    if lim is None:
        lim = np.max(np.abs(constSymb)) + 6 * σ

    GMI = 0.0

    if constType in ["pam", "ook"]:
        is1D = True
    else:
        is1D = False

    # Iterate over each parallel bit channel
    for i in range(b):
        #  Marginal bit probabilities P(B_i = 0) and P(B_i = 1)
        pB0 = np.sum(pX[bitMap[:, i] == 0])
        pB1 = np.sum(pX[bitMap[:, i] == 1])

        # Bit entropy H(B_i)
        Hb = 0.0
        if pB0 > 0:
            Hb -= pB0 * np.log2(max(pB0, 1e-50))
        if pB1 > 0:
            Hb -= pB1 * np.log2(max(pB1, 1e-50))

        if is1D:
            # Conditional entropy H(B_i | Y) via numerical integration (1D case)
            H_b_y = quad(
                condEntropyBit1D,
                -lim,
                lim,
                args=(constSymb.real, bitMap, pX, i, σ),
                epsabs=tol,
            )[0]
        else:
            # Conditional entropy H(B_i | Y) via numerical integration
            H_b_y = dblquad(
                condEntropyBit2D,
                -lim,
                lim,
                -lim,
                lim,
                args=(constSymb, bitMap, pX, i, σ),
                epsabs=tol,
            )[0]

        # Accumulate I(B_i; Y)
        GMI += Hb - H_b_y

    return GMI


@njit(cache=True)
def condEntropyBit2D(yI, yQ, const, bitMap, pX, i, σ):
    """
    Calculate conditional bit entropy :math:`H(B_i|Y=y)` for the DCMC AWGN channel

    Parameters
    ----------
    yI, yQ : float
        Real and imaginary parts of the received signal Y.
    const : array_like
        Constellation of complex-valued transmitted symbols.
    bitMap : array_like
        Bit mapping matrix of shape (M, q).
    pX : array_like
        Probability of each transmitted symbol.
    i : int
        Index of the bit channel being evaluated.
    σ : float
        Standard deviation of the Gaussian noise.

    Returns
    -------
    float
        conditional bit entropy :math:`H(B_i|Y=y)` for the given bit channel.
    """
    π = np.pi
    M = len(const)

    # Accumulate joint probabilities for B_i = 0 and B_i = 1
    p_y_b0 = 0.0
    p_y_b1 = 0.0
    pB0 = 0.0
    pB1 = 0.0

    for ii in prange(M):
        xI = const[ii].real
        xQ = const[ii].imag

        # Joint probability p(y, x) = p(y|x) * p(x)
        p_y_x = (
            1
            / (2 * π * σ**2)
            * np.exp(-((yI - xI) ** 2 + (yQ - xQ) ** 2) / (2 * σ**2))
            * pX[ii]
        )

        if bitMap[ii, i] == 0:
            p_y_b0 += p_y_x
            pB0 += pX[ii]
        else:
            p_y_b1 += p_y_x
            pB1 += pX[ii]

    # Total probability p(y)
    p_y = p_y_b0 + p_y_b1
    log2pY = np.log2(max([p_y, 1e-50]))

    entropy = 0.0

    # Compute integrand for B_i = 0
    if pB0 > 0:
        expTermB0 = p_y_b0 / pB0  # p(Y | B_i=0)

        int1_b0 = expTermB0 * np.log2(
            max([expTermB0, 1e-50])
        )  # p(Y|B_0)*log2(p(Y|B_0))
        int2_b0 = expTermB0 * np.log2(pB0)  # p(Y|B_0)*log2(p(B_0))
        int3_b0 = expTermB0 * log2pY  # p(Y|B_0)*log2(p(Y))

        entropy += -(int1_b0 + int2_b0 - int3_b0) * pB0

    # Compute integrand for B_i = 1
    if pB1 > 0:
        expTermB1 = p_y_b1 / pB1  # p(Y | B_i=1)

        int1_b1 = expTermB1 * np.log2(
            max([expTermB1, 1e-50])
        )  # p(Y|B_1)*log2(p(Y|B_1))
        int2_b1 = expTermB1 * np.log2(pB1)  # p(Y|B_1)*log2(p(B_1))
        int3_b1 = expTermB1 * log2pY  # p(Y|B_1)*log2(p(Y))

        entropy += -(int1_b1 + int2_b1 - int3_b1) * pB1

    return entropy  # sum over bits of p(Y, B_i) * log2(p(Y|B_i)p(B_i)/p(Y))


@njit(cache=True)
def condEntropyBit1D(y, const, bitMap, pX, i, σ):
    """
    Calculate conditional bit entropy :math:`H(B_i|Y=y)` for the DCMC AWGN channel (1D case).

    Parameters
    ----------
    y : float
        Received signal Y (real).
    const : array_like
        Constellation of transmitted symbols.
    bitMap : array_like
        Bit mapping matrix of shape (M, q).
    pX : array_like
        Probability of each transmitted symbol.
    i : int
        Index of the bit channel being evaluated.
    σ : float
        Standard deviation of the Gaussian noise.

    Returns
    -------
    float
        conditional bit entropy :math:`H(B_i|Y=y)` for the given bit channel (1D case).
    """
    π = np.pi
    M = len(const)

    p_y_b0 = 0.0
    p_y_b1 = 0.0
    pB0 = 0.0
    pB1 = 0.0

    # Normalization factor for the Gaussian PDF
    normFactor = 1.0 / np.sqrt(2 * π * σ**2)

    for ii in prange(M):
        x = const[ii]

        # PDF Gaussiana 1D
        p_y_x = normFactor * np.exp(-((y - x) ** 2) / (2 * σ**2)) * pX[ii]

        if bitMap[ii, i] == 0:
            p_y_b0 += p_y_x
            pB0 += pX[ii]
        else:
            p_y_b1 += p_y_x
            pB1 += pX[ii]

    p_y = p_y_b0 + p_y_b1
    log2pY = np.log2(max(p_y, 1e-50))
    entropy = 0.0

    if pB0 > 0:
        expTermB0 = p_y_b0 / pB0
        int1_b0 = expTermB0 * np.log2(max(expTermB0, 1e-50))
        int2_b0 = expTermB0 * np.log2(pB0)
        int3_b0 = expTermB0 * log2pY
        entropy += -(int1_b0 + int2_b0 - int3_b0) * pB0

    if pB1 > 0:
        expTermB1 = p_y_b1 / pB1
        int1_b1 = expTermB1 * np.log2(max(expTermB1, 1e-50))
        int2_b1 = expTermB1 * np.log2(pB1)
        int3_b1 = expTermB1 * log2pY
        entropy += -(int1_b1 + int2_b1 - int3_b1) * pB1

    return entropy


def GN_Model_NyquistWDM(Rs, Nch, Δf, α, γ, Ls, Ns, Ptx_dBm, D, Bref, Fc):
    """
    Calculate the NLIN variance of a Nyquist WDM link with the GN model.

    Parameters
    ----------
    Rs : scalar
        Symbol rate of each channel [baud].
    Nch : int
        Number of WDM channels.
    Δf : scalar
        Channel spacing [Hz].
    α : scalar
        Fiber attenuation coefficient [dB/km].
    γ : scalar
        Fiber nonlinear coefficient [1/W/km].
    Ls : scalar
        Span length [km].
    Ns : int
        Number of spans.
    Ptx_dBm : scalar
        Launch power per channel [dBm].
    D : scalar
        Fiber dispersion parameter [ps/nm/km].
    Bref : scalar
        Reference noise bandwidth [Hz].
    Fc : scalar
        Central optical frequency [Hz].

    Returns
    -------
    var_NLI : scalar
        Power of the nonlinear interference noise [W] in the bandwidth Bref,
        accumulated over Ns spans.

    References
    ----------
    [1] P. Poggiolini, "The GN Model of Non-Linear Propagation in Uncompensated
    Coherent Optical Systems," J. Lightwave Technol., vol. 30, no. 24,
    pp. 3857-3879, 2012.
    """
    # Reference: [1] P. Poggiolini, "The GN Model of Non-Linear Propagation in
    # Uncompensated Coherent Optical Systems," in Journal of Lightwave
    # Technology, vol. 30, no. 24, pp. 3857-3879, Dec.15, 2012,
    # doi: 10.1109/JLT.2012.2217729.

    # Channel parameters:
    λ = const.c / Fc * 1e-3  # wavelength km
    # λ = λ * 1e-3  # wavelength km
    c = const.c / 1.5 * 1e-3  # speed of light km/s
    α = α / (10 * np.log10(np.exp(1)))  # fiber attenuation coefficient
    Leff = (1 - np.exp(-2 * α * Ls)) / (2 * α)  # fiber effective length
    Leffa = 1 / (2 * α)  # the asymptotic effective length [km]
    Ptx = 10 ** (Ptx_dBm / 10) * 1e-3  # input power per channel dBm to W
    β2 = -D * λ**2 / (2 * np.pi * c)

    # Calculate NLIN variance using the GN-Model (see reference):
    # [1], Eq.(15)
    var_NLI = (
        (8 / 27)
        * (γ**2)
        * Leff**2
        * (Ptx / Rs) ** 3
        * (
            np.arcsinh(
                (np.pi**2) / 2 * np.abs(β2) * Leffa * Nch ** (2 * Rs / Δf) * Rs**2
            )
        )
        / (np.pi * np.abs(β2) * Leffa)
        * Bref
    )

    epsilon = (3 / 10) * np.log(
        1
        + 6
        / Ls
        * Leffa
        / np.arcsinh(
            (np.pi**2 / 2) * np.abs(β2) * Leffa * (Nch**2) ** (2 * Rs / Δf) * Rs**2
        )
    )
    # epsilon = 0.1
    # epsilon = 0;
    var_NLI = 2 * (Ns ** (1 + epsilon)) * var_NLI  # FIXME: is there a
    # multiplication by two here? without the multiplication by two, var_NLI
    # does not match the split-step simulation.

    return var_NLI


def ASE_NyquistWDM(α, Ls, Ns, NF, Bref, Fc):
    """
    Calculate the accumulated ASE noise power in a multi-span EDFA link.

    Parameters
    ----------
    α : scalar
        Fiber attenuation coefficient [dB/km].
    Ls : scalar
        Span length [km].
    Ns : int
        Number of spans.
    NF : scalar
        Amplifier noise figure [dB].
    Bref : scalar
        Reference noise bandwidth [Hz].
    Fc : scalar
        Central optical frequency [Hz].

    Returns
    -------
    N_ase : scalar
        ASE noise power [W] in the bandwidth Bref, in two polarizations,
        accumulated over Ns spans.

    References
    ----------
    [1] R.-J. Essiambre et al., "Capacity Limits of Optical Fiber Networks,"
    J. Lightwave Technol., vol. 28, no. 4, pp. 662-701, 2010, Eq. (54).
    """
    # ASE noise power calculation:
    G = α * Ls  # amplifier gain (dB)

    NF_lin = 10 ** (NF / 10)  # amplifier noise figure (linear)
    G_lin = 10 ** (G / 10)  # amplifier gain (linear)
    nsp = (G_lin * NF_lin - 1) / (2 * (G_lin - 1))

    # ASE noise power calculation:
    # Ref. Eq.(54) of R. -J. Essiambre,et al, "Capacity Limits of Optical Fiber
    # Networks," in Journal of Lightwave Technology, vol. 28, no. 4,
    # pp. 662-701, Feb.15, 2010, doi: 10.1109/JLT.2009.2039464.
    N_ase = Ns * (G_lin - 1) * nsp * const.h * Fc
    return 2 * N_ase * Bref


def GNmodel_OSNR(Rs, Nch, Δf, Ptx, paramCh=None, Bref=12.5e9):
    """
    Calculate the OSNR of a Nyquist WDM link as a function of launch power.

    Parameters
    ----------
    Rs : scalar
        Symbol rate of each channel [baud].
    Nch : int
        Number of WDM channels.
    Δf : scalar
        Channel spacing [Hz].
    Ptx : np.array
        Launch powers per channel [dBm].
    paramCh : core.parameters, optional
        Channel parameters:

        - paramCh.Ltotal: total link length [km]. The default is 800.
        - paramCh.Lspan: span length [km]. The default is 50.
        - paramCh.alpha: fiber attenuation [dB/km]. The default is 0.2.
        - paramCh.D: dispersion parameter [ps/nm/km]. The default is 16.
        - paramCh.gamma: nonlinear coefficient [1/W/km]. The default is 1.3.
        - paramCh.Fc: central optical frequency [Hz]. The default is 193.1e12.
        - paramCh.NF: amplifier noise figure [dB]. The default is 4.5.
    Bref : scalar, optional
        Reference noise bandwidth [Hz]. The default is 12.5e9.

    Returns
    -------
    OSNR : np.array
        Linear OSNR for each launch power in Ptx.
    P_nli : np.array
        Nonlinear interference noise power [W] for each launch power.
    P_ase : np.array
        ASE noise power [W] for each launch power.
    """
    if paramCh is None:
        paramCh = []
    # check input parameters
    Ltotal = getattr(paramCh, "Ltotal", 800)
    Ls = getattr(paramCh, "Lspan", 50)
    α = getattr(paramCh, "alpha", 0.2)
    D = getattr(paramCh, "D", 16)
    γ = getattr(paramCh, "gamma", 1.3)
    Fc = getattr(paramCh, "Fc", 193.1e12)
    NF = getattr(paramCh, "NF", 4.5)

    Ns = Ltotal // Ls

    OSNR = np.zeros(len(Ptx))
    P_nli = np.zeros(len(Ptx))
    P_ase = np.zeros(len(Ptx))

    for k, Ptx_dBm in enumerate(Ptx):
        P_nli[k] = GN_Model_NyquistWDM(Rs, Nch, Δf, α, γ, Ls, Ns, Ptx_dBm, D, Bref, Fc)
        P_ase[k] = ASE_NyquistWDM(α, Ls, Ns, NF, Bref, Fc)
        OSNR[k] = 10 ** (Ptx_dBm / 10) * 1e-3 / (P_nli[k] + P_ase[k])
    return OSNR, P_nli, P_ase


def calcLinOSNR(Ns, Pin, α, Ls, OSNRin, NF=4.5, Fc=193.1e12, Bref=12.5e9):
    r"""
    Calculate the OSNR evolution in a multi-span fiber transmission system.

    Parameters
    ----------
    Ns : int
        Number of spans of fiber + EDFA.
    Pin : scalar
        Fiber launch power.
    α : scalar
        Fiber attenuation coefficient in dB/km.
    Ls : scalar
        Length of fiber spans in km.
    OSNRin : scalar
        OSNR at the input of the first span.
    NF : scalar, optional
        Noise figure of the EDFA amplifiers. The default is 4.5.
    Fc : scalar, optional
        Optical central frequency. The default is 193.1e12.
    Bref : scalar, optional
        Reference bandwidth for OSNR measurement. The default is 12.5e9.

    Returns
    -------
    OSNR : np.array
        OSNR values in dB at the output of each fiber span.

    Notes
    -----
    In a chain of :math:`N_s` fiber spans of length :math:`L_s`, each one followed by
    an EDFA whose gain :math:`G = \alpha L_s` (in dB) compensates the span loss, the
    signal power at the output of each amplifier is equal to the launch power
    :math:`P_{in}`, whereas the ASE noise accumulates. Each amplifier adds the ASE
    noise power

    .. math::
        P_{ASE} = 2N_{ASE}B_{ref}, \qquad N_{ASE} = (G-1)\,n_{sp}\,h\nu, \tag{1}

    in both polarizations, within the reference bandwidth :math:`B_{ref}` (usually
    12.5 GHz, i.e. 0.1 nm at 1550 nm), where :math:`n_{sp} = (G\cdot NF -
    1)/[2(G-1)]` is obtained from the noise figure :math:`NF` (see
    :func:`optic.models.devices.edfa`). Since the gain of each amplifier compensates
    exactly the loss of the preceding span, the noise power at the output of the
    :math:`k`-th amplifier is

    .. math::
        P_{n,k} = G\,\frac{P_{n,k-1}}{G} + P_{ASE} = P_{n,k-1} + P_{ASE},
        \qquad P_{n,0} = \frac{P_{in}}{\mathrm{OSNR}_{in}}, \tag{2}

    where :math:`P_{n,0}` is the noise at the input of the link, given by the input
    OSNR. Hence, :math:`P_{n,k} = P_{n,0} + kP_{ASE}` and the OSNR after the
    :math:`k`-th span is

    .. math::
        \mathrm{OSNR}_k = \frac{P_{in}}{P_{n,0} + kP_{ASE}}. \tag{3}

    For a negligible input noise, the OSNR decreases by 3 dB each time the number of
    spans doubles.

    References
    ----------
    [1] J. G. Proakis; M. Salehi, Communication Systems Engineering, 2nd Edition. Pearson, 2002.

    [2] R. -J. Essiambre, et al, "Capacity Limits of Optical Fiber Networks,"  Journal of Lightwave Technology, vol. 28, no. 4, p. 662-701, 2010, doi: 10.1109/JLT.2009.2039464.

    [3] R. Schober, P. Bayvel, e F. D. Pasquale, “Analytical model for the calculation of the optical signal-to-noise ratio (SNR) of WDM EDFA chains”, Optical and Quantum Electronics, vol. 31, no 3, p. 237–241. 1999, doi: 10.1023/A:1006948826091.

    """
    G = α * Ls
    NF_lin = 10 ** (NF / 10)  # amplifier noise figure (linear)
    G_lin = 10 ** (G / 10)  # amplifier gain (linear)
    nsp = (G_lin * NF_lin - 1) / (2 * (G_lin - 1))

    # ASE noise power calculation:
    # Ref. Eq.(54) of R. -J. Essiambre,et al, "Capacity Limits of Optical Fiber
    # Networks," in Journal of Lightwave Technology, vol. 28, no. 4,
    # pp. 662-701, Feb.15, 2010, doi: 10.1109/JLT.2009.2039464.
    N_ase = (G_lin - 1) * nsp * const.h * Fc
    P_ase = (2 * N_ase * Bref) / 1e-3  # in mW

    P_ase_dBm = 10 * np.log10(P_ase)  # ASE power in dBm generated per EDFA

    Pn_in_edfa = (Pin - OSNRin) - α * Ls  # ASE power sent to the 1st EDFA
    OSNR = np.zeros(Ns + 1)
    OSNR[0] = OSNRin

    # Calculate OSNR at the output of each span
    for spanN in range(1, Ns + 1):
        Pn_out_edfa = 10 * np.log10(
            10 ** ((Pn_in_edfa + G) / 10) + 10 ** (P_ase_dBm / 10)
        )  # Total ASE power at the output of the spanN-th EDFA
        OSNR[spanN] = Pin - Pn_out_edfa  # current OSNR
        Pn_in_edfa = Pn_out_edfa - α * Ls  # ASE power sent to the next EDFA

    return OSNR
