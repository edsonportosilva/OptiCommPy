"""
================================================================================
Metrics for signal and performance characterization (:mod:`optic.comm.metrics`)
================================================================================

.. autosummary::
   :toctree: generated/

   bert                     -- Calculate BER and Q-factor for optical communication using On-Off Keying (OOK).
   fastBERcalc              -- Monte Carlo BER/SER/SNR calculation
   calcLLR                  -- LLR calculation assuming a circular AWGN channel model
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
   calcOSNRfromPSD          -- Calculate the OSNR from power spectral density (PSD) data
   GNmodelNyquistWDM        -- Calculate the nonlinear interference power of a Nyquist WDM link with the GN model
   EGNmodelNyquistWDM       -- Calculate the nonlinear interference power of a Nyquist WDM link with the EGN model
   aseNyquistWDM            -- Calculate the accumulated ASE noise power in a multi-span EDFA link
   GNmodelOSNR              -- Calculate the OSNR of a Nyquist WDM link as a function of the launch power
   calcTDECQ                -- Calculate the TDECQ (transmitter and dispersion eye closure quaternary) of a 4-PAM signal
"""

"""Metrics for signal and performance characterization."""
import logging as logg
import math

import numpy as np
import scipy.constants as const
from numba import njit, prange
from scipy import signal
from scipy.integrate import dblquad, quad
from scipy.linalg import toeplitz
from scipy.special import erfc, erfcinv

from optic.comm.modulation import (
    demodulateGray,
    excessMoments,
    grayBitMap,
    grayMapping,
    minEuclid,
    squaredDistance,
    symmetryGroups,
    unitPowerConst,
)
from optic.dsp.core import (
    alignSymbols,
    bandPower,
    compensateGain,
    firFilter,
    lowPassFIR,
    pnorm,
    signalPower,
    toColumns,
)
from optic.models.egnModel import EGNmodelSpectrum
from optic.utils import dB2lin, dBm2W, lin2dB, llr2bitProb, parameters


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

    bitsRx = Irx > Id  # apply the optimal decision rule
    BER = np.mean(np.logical_xor(bitsRx, bitsTx))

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

    _, _, Es = unitPowerConst(M, constType, px)
    rx, tx = alignSymbols(rx, tx, constType)

    nModes = tx.shape[1]  # number of signal modes
    SNR = np.zeros(nModes)
    BER = np.zeros(nModes)
    SER = np.zeros(nModes)

    for k in range(nModes):
        # estimate SNR of the received constellation
        SNR[k] = lin2dB(signalPower(tx[:, k]) / signalPower(rx[:, k] - tx[:, k]))

        # hard decisions, with the symbols in the scale of the constellation
        brx = demodulateGray(np.sqrt(Es) * rx[:, k], M, constType)
        btx = demodulateGray(np.sqrt(Es) * tx[:, k], M, constType)

        err = np.logical_xor(brx, btx)
        BER[k] = np.mean(err)
        SER[k] = np.mean(np.any(err.reshape(-1, int(np.log2(M))), axis=1))

    return BER, SER, SNR


@njit(parallel=True, cache=True)
def calcLLR(rxSymb, sigma2, constSymb, bitMap, px, maxLog=False):
    r"""
    Calculate the bit log-likelihood ratios (LLRs) assuming a circular AWGN channel model.

    Parameters
    ----------
    rxSymb : np.array
        Received symbol sequence.
    sigma2 : scalar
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
        Sequence of calculated LLRs.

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

    The received samples are processed in parallel. The metric of each constellation symbol is
    calculated once and accumulated, for each bit of its label, in the sum (or maximum) of the
    subset :math:`\mathcal{X}_i^0` or :math:`\mathcal{X}_i^1`. For example, the metric of the
    symbol labeled 10 is added to :math:`\mathcal{X}_1^1` and to :math:`\mathcal{X}_2^0`.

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
            # Maximum metric for bits 0 and 1 (Max-Log approximation)
            max0 = np.full(b, -np.inf)
            max1 = np.full(b, -np.inf)

            for m in range(M):
                # metric = -|y - s|^2 / sigma^2 + ln(P(x))
                metric = -squaredDistance(rxSymb[i], constSymb[m]) / sigma2 + logPx[m]

                for indBit in range(b):
                    if bitMap[m, indBit] == 0:
                        max0[indBit] = max(max0[indBit], metric)
                    else:
                        max1[indBit] = max(max1[indBit], metric)

            for indBit in range(b):
                LLRs[i * b + indBit] = max0[indBit] - max1[indBit]
    else:
        for i in prange(len(rxSymb)):
            # Probabilities of bits 0 and 1 (except for a common factor)
            p0 = np.zeros(b)
            p1 = np.zeros(b)

            for m in range(M):
                # Calculate the probability of the symbol
                prob = np.exp(-squaredDistance(rxSymb[i], constSymb[m]) / sigma2) * px[m]

                for indBit in range(b):
                    if bitMap[m, indBit] == 0:
                        p0[indBit] += prob
                    else:
                        p1[indBit] += prob

            for indBit in range(b):
                LLRs[i * b + indBit] = np.log(p0[indBit]) - np.log(p1[indBit])
    return LLRs


@njit(parallel=True, cache=True)
def calcExtrLLR(bitLLR, x, xMu, xNu, M, constSymb, bitMap, px=None, prec=np.float32):
    r"""
    Calculate the extrinsic LLRs assuming an auxiliary Gaussian channel model.

    Parameters
    ----------
    bitLLR : np.array of shape (q*numSymb,)
        A priori LLRs of the bits.
    x : np.array of shape (numSymb,)
        Estimates of the transmitted symbols.
    xMu : np.array of shape (numSymb,)
        Gain of the auxiliary channel of each symbol.
    xNu : np.array of shape (numSymb,)
        Noise variance of the auxiliary channel of each symbol.
    M : int
        Modulation order.
    constSymb : np.array of shape (M,)
        Constellation symbols.
    bitMap : np.array of shape (M, q)
        Bit mapping of the constellation symbols.
    px : np.array of shape (M,), optional
        Prior probabilities of the constellation symbols. If None, a uniform distribution is
        used.
    prec : data type, optional
        Precision of the calculations. The default is np.float32.

    Returns
    -------
    LLRe : np.array of shape (q*numSymb,)
        Extrinsic LLRs of each bit.

    Notes
    -----
    In iterative (turbo) receivers, the estimate :math:`\hat{x}` of each symbol at the output
    of the equalizer is modeled as the output of an auxiliary Gaussian channel,
    :math:`\hat{x} = \mu s + n`, where :math:`s` is the transmitted symbol and :math:`n` is
    circular Gaussian noise of variance :math:`\nu`. The likelihood of each constellation
    symbol :math:`s_m` is

    .. math::
        p(\hat{x} \mid s_m) = \frac{1}{\pi\nu}
        \exp\left(-\frac{|\hat{x} - \mu s_m|^2}{\nu}\right). \tag{1}

    The extrinsic LLR of the :math:`i`-th bit uses the a priori information of all the other
    bits of the symbol, but not its own,

    .. math::
        \Lambda_i^e = \ln\frac{\sum_{s_m \in \mathcal{X}_i^0} p(\hat{x} \mid s_m)\,p(s_m)
        \prod_{l \neq i} P\left(b_l = b_{m,l}\right)}
        {\sum_{s_m \in \mathcal{X}_i^1} p(\hat{x} \mid s_m)\,p(s_m)
        \prod_{l \neq i} P\left(b_l = b_{m,l}\right)}, \tag{2}

    where :math:`\mathcal{X}_i^b` is the subset of symbols whose :math:`i`-th bit is :math:`b`,
    :math:`b_{m,l}` is the :math:`l`-th bit of the label of :math:`s_m`, and the bit
    probabilities are calculated from the a priori LLRs (see :func:`optic.utils.llr2bitProb`).
    The probabilities are limited to the interval :math:`[10^{-4}, 1 - 10^{-4}]` for numerical
    stability, which also bounds the magnitude of the LLRs.

    References
    ----------
    [1] X. Wang e H. V. Poor, “Iterative (turbo) soft interference cancellation and decoding for coded CDMA”, IEEE Transactions on Communications, vol. 47, nº 7, p. 1046–1061, jul. 1999, doi: 10.1109/26.774855.

    [2] M. Tüchler, R. Koetter, e A. C. Singer, “Turbo equalization: principles and new results”, IEEE Transactions on Communications, vol. 50, nº 5, p. 754–767, maio 2002, doi: 10.1109/TCOMM.2002.1006557.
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
        likelihood = np.empty(M, dtype=prec)
        for m in range(M):
            diffReal = x[indSymb].real - (mu * constSymb[m]).real
            diffImag = x[indSymb].imag - (mu * constSymb[m]).imag
            diffAbs2 = diffReal**2 + diffImag**2
            likelihood[m] = (1.0 / (np.pi * var)) * np.exp(-diffAbs2 / var) * px[m]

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
                    Pe1 += likelihood[m] * extrPrior
                else:
                    Pe0 += likelihood[m] * extrPrior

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
        Prior symbol probabilities. The default is None (uniform
        distribution).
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
    constSymb, px, Es = unitPowerConst(M, constType, px)
    b = int(np.log2(M))

    # if bitMap is not provided, consider Gray mapping
    if bitMap is None:
        bitMap = grayBitMap(M)

    rx, tx = alignSymbols(rx, tx, constType)

    nModes = tx.shape[1]  # number of signal modes
    GMI = np.zeros(nModes)

    # Calculate source entropy
    H = np.sum(-px * np.log2(px))

    for k in range(nModes):
        # set the noise variance
        noiseVar = np.var(rx[:, k] - tx[:, k])

        # calcLLR assumes complex noise, with half of the variance in each dimension
        if constType in ["pam", "ook"]:
            noiseVar *= 2

        # demodulate transmitted symbol sequence
        btx = demodulateGray(np.sqrt(Es) * tx[:, k], M, constType)

        # soft demodulation of the received symbols
        LLRs = calcLLR(rx[:, k], noiseVar, constSymb, bitMap, px)

        # LLR clipping
        LLRs[LLRs == np.inf] = 500
        LLRs[LLRs == -np.inf] = -500

        # information missing about each bit position, Eq. (1)
        missingInfo = np.log2(1 + np.exp((2 * btx - 1) * LLRs)).reshape(-1, b)
        GMI[k] = H - np.sum(np.mean(missingInfo, axis=0))

    return GMI, GMI / H


def monteCarloMI(rx, tx, M, constType, px=None):
    r"""
    Estimate the mutual information (MI) with the Monte Carlo method.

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
        p.m.f. of the constellation symbols. The default is None (uniform
        distribution).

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
    estimated by assuming an AWGN channel with this noise variance,

    .. math::
        I(X;Y) \approx H(X) + \frac{1}{N}\sum_{k=1}^{N}
        \log_2\frac{p(y_k \mid x_k)\,p(x_k)}
        {\sum_{x \in \mathcal{X}} p(y_k \mid x)\,p(x)}, \tag{1}

    where :math:`H(X)` is the entropy of the constellation :math:`\mathcal{X}` and
    :math:`(x_k, y_k)` are the :math:`N` pairs of transmitted and received symbols (see
    :func:`calcMI`).

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.
    """
    constSymb, px, _ = unitPowerConst(M, constType, px)
    rx, tx = alignSymbols(rx, tx, constType)

    nModes = tx.shape[1]  # number of signal modes
    MI = np.zeros(nModes)

    for k in range(nModes):
        noiseVar = np.var(rx[:, k] - tx[:, k])  # estimated from the data
        MI[k] = calcMI(rx[:, k], tx[:, k], noiseVar, constSymb, px)

    return MI


@njit(cache=True)
def calcMI(rx, tx, sigma2, constSymb, pX):
    r"""
    Mutual information (MI) calculation for AWGN channels.

    Parameters
    ----------
    rx : np.array
        Received symbol sequence.
    tx : np.array
        Transmitted symbol sequence.
    sigma2 : scalar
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
    HXgY = 0.0

    # Unconditional Entropy H(X)
    HX = np.sum(-pX * np.log2(np.maximum(pX, 1e-50)))

    # Dimensionality Toggle: Adjust variance scale based on data type
    isReal = not (np.iscomplexobj(rx) or np.iscomplexobj(constSymb))
    varScale = 2.0 * sigma2 if isReal else sigma2

    for k in range(N):
        # Index of the actually transmitted symbol
        indSymb = np.argmin(np.abs(tx[k] - constSymb))

        # log2 p(Y|X) for the transmitted symbol
        log2pYgX = -(1.0 / varScale) * np.abs(rx[k] - tx[k]) ** 2 * np.log2(np.exp(1))

        # p(Y) = sum_x( p(Y|X=x)*p(X=x) ) over all constellation points
        pXY = np.exp(-(1.0 / varScale) * np.abs(rx[k] - constSymb) ** 2) * pX
        pY = np.sum(pXY)

        # H(X|Y) Accumulation: -( log2(p(Y|X)) + log2(p(X)) - log2(p(Y)) )
        # Using max() to prevent log2(0) underflow at very high SNRs
        HXgY -= log2pYgX + np.log2(pX[indSymb]) - np.log2(max(pY, 1e-300))

    HXgY = HXgY / N

    return HX - HXgY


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
        Sequence of transmitted symbols (noiseless). The default is None.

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
    symb = toColumns(pnorm(symb))
    constSymb = pnorm(grayMapping(M, constType))

    dataAided = symbTx is not None and len(symbTx) > 0
    if dataAided:
        symbTx = toColumns(pnorm(symbTx))

    nModes = symb.shape[1]  # number of signal modes
    EVM = np.zeros(nModes)

    for k in range(nModes):
        rx = symb[:, k]
        if dataAided:
            ref = symbTx[:, k]
            if constType in ["qam", "psk"]:
                rx = compensateGain(rx, ref)
        else:
            ref = constSymb[minEuclid(rx, constSymb)]  # min. dist. decision

        EVM[k] = np.mean(np.abs(rx - ref) ** 2) / np.mean(np.abs(ref) ** 2)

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
        logg.error("constType must be 'qam', 'psk', or 'pam'.")
        return None

    return Pb.reshape(EbN0lin.shape)[()]


@njit(cache=True)
def QfuncScalar(x):
    r"""
    Calculate the Gaussian Q-function for a scalar input (numba compatible).

    Parameters
    ----------
    x : float
        Function input.

    Returns
    -------
    float
        Value of :math:`Q(x) = \frac{1}{2}\mathrm{erfc}(x/\sqrt{2})`.
    """
    return 0.5 * math.erfc(x / math.sqrt(2.0))


@njit(cache=True)
def grayPAMErrProb(L, x):
    r"""
    Calculate the exact symbol and bit error probabilities of Gray-mapped L-PAM in AWGN.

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
    This function implements Eqs. (3a) and (3b) of :func:`theoryBER`, following [1].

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
    Calculate the average Hamming distance between Gray labels of M-PSK symbols m positions apart.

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
def pskPhaseTail(psi, EsN0, nodes, weights):
    r"""
    Calculate the probability that the M-PSK phase error falls in :math:`(\psi, \pi)`.

    Parameters
    ----------
    psi : float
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
    b = np.pi - psi
    if b <= 0:
        return 0.0

    a = EsN0 * math.sin(psi) ** 2
    acc = 0.0
    for n in range(nodes.size):
        theta = 0.5 * b * (nodes[n] + 1)
        acc += weights[n] * math.exp(-a / math.sin(theta) ** 2)

    return 0.5 * b * acc / (2 * np.pi)


@njit(cache=True)
def grayPSKErrProb(M, EsN0, dH, nodes, weights):
    """
    Calculate the exact symbol and bit error probabilities of Gray-mapped M-PSK in AWGN.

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
    This function implements Eqs. (2b) and (2c) of :func:`theoryBER`.
    """
    delta = np.pi / M
    half = max(M // 2, 1)

    # F((2j+1)*pi/M) at the decision boundaries, j = 0, ..., M/2 - 1
    tail = np.zeros(half)
    for j in range(half):
        tail[j] = pskPhaseTail((2 * j + 1) * delta, EsN0, nodes, weights)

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


@njit(cache=True)
def _gaussianPDF(dist2, sigma, nDims):
    r"""
    Probability density of circular Gaussian noise.

    Parameters
    ----------
    dist2 : float
        Squared distance to the mean, :math:`|y - x|^2`.
    sigma : float
        Standard deviation of the noise per real dimension.
    nDims : int
        Number of real dimensions (1 for real and 2 for complex signals).

    Returns
    -------
    float
        :math:`(2\pi\sigma^2)^{-n/2}\exp\left[-|y - x|^2/(2\sigma^2)\right]`, where :math:`n`
        is the number of dimensions.
    """
    return np.exp(-dist2 / (2 * sigma**2)) / (2 * np.pi * sigma**2) ** (nDims / 2)


@njit(cache=True, fastmath=True)
def condEntropy(yI, yQ, const, pX, ind, sigma):
    r"""
    Calculate the integrand of the conditional entropy :math:`H(X|Y)` for the DCMC AWGN channel.

    Parameters
    ----------
    yI, yQ : float
        Real and imaginary parts of the received signal Y.
    const : np.array
        Constellation of complex-valued transmitted symbols.
    pX : np.array
        Probability of each transmitted symbol.
    ind : int
        Index of the transmitted symbol.
    sigma : float
        Standard deviation of the Gaussian noise.

    Returns
    -------
    float
        Integrand of the conditional entropy :math:`H(X|Y)` for the DCMC AWGN channel.

    Notes
    -----
    The conditional entropy is the sum of the integrals of this function over the complex plane,
    for all the symbols :math:`x_m` of the constellation,

    .. math::
        H(X \mid Y) = -\sum_{m} p(x_m)\int p(y \mid x_m)
        \log_2\frac{p(y \mid x_m)\,p(x_m)}{p(y)}\,dy, \qquad
        p(y) = \sum_{m} p(y \mid x_m)\,p(x_m), \tag{1}

    where, for the AWGN channel with noise variance :math:`\sigma^2` per real dimension,

    .. math::
        p(y \mid x) = \frac{1}{2\pi\sigma^2}
        \exp\left(-\frac{|y - x|^2}{2\sigma^2}\right). \tag{2}

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.
    """
    pY = 0.0  # p(Y)
    for ii in range(len(const)):
        dist2 = (yI - const[ii].real) ** 2 + (yQ - const[ii].imag) ** 2
        pY += _gaussianPDF(dist2, sigma, 2) * pX[ii]

    # p(Y|X) of the transmitted symbol
    dist2 = (yI - const[ind].real) ** 2 + (yQ - const[ind].imag) ** 2
    pYgX = _gaussianPDF(dist2, sigma, 2)

    # -p(Y,X)*log2(p(Y|X)p(X)/p(Y)), where 1e-50 prevents log2(0)
    return (
        -pYgX
        * pX[ind]
        * (np.log2(max(pYgX, 1e-50)) + np.log2(pX[ind]) - np.log2(max(pY, 1e-50)))
    )


def _noiseStd(SNR, constType):
    r"""
    Standard deviation of the noise, per real dimension, for signals with unit power.

    Parameters
    ----------
    SNR : float
        Signal-to-noise ratio in dB.
    constType : str
        Type of constellation. The noise of 'pam' and 'ook' has a single real dimension.

    Returns
    -------
    float
        :math:`\sqrt{1/\mathrm{SNR}}` for real constellations and
        :math:`\sqrt{1/(2\,\mathrm{SNR})}` for complex ones.
    """
    nDims = 1 if constType in ["pam", "ook"] else 2
    return np.sqrt(1 / (nDims * dB2lin(SNR)))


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
    pX : np.array, optional
        Probability of each transmitted symbol (default is None).
    symmetry : bool, optional
        Flag to exploit the symmetries of the constellation (default is True).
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
    in Eq. (1) is evaluated numerically. The integral is the same for the constellation
    points that are mapped to each other by a rotation or a reflection that preserves the
    constellation and the probabilities of its symbols. Hence, it may be computed once for
    each group of such points (``symmetry=True``, see
    :func:`optic.comm.modulation.symmetryGroups`).

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.
    """
    constSymb, pX, _ = unitPowerConst(M, constType, pX)
    sigma = _noiseStd(SNR, constType)

    # groups of symbols for which the integral is calculated only once
    if symmetry:
        groups = symmetryGroups(constSymb, pX)
    else:
        groups = [[ind] for ind in range(M)]

    MI = -np.sum(pX * np.log2(pX))

    for group in groups:
        integral = dblquad(
            condEntropy,
            -lim,
            lim,
            -lim,
            lim,
            args=(constSymb, pX, group[0], sigma),
            epsabs=tol,
        )[0]
        MI -= len(group) * integral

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
    bitMap : np.array
        Bit mapping of the constellation symbols (shape: M x log2(M)).
    pX : np.array, optional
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
    constSymb, pX, _ = unitPowerConst(M, constType, pX)
    sigma = _noiseStd(SNR, constType)
    is1D = constType in ["pam", "ook"]

    # if bitMap is not provided, consider Gray mapping
    if bitMap is None:
        bitMap = grayBitMap(M)

    if lim is None:
        lim = np.max(np.abs(constSymb)) + 6 * sigma

    GMI = 0.0

    # Iterate over each parallel bit channel
    for i in range(int(np.log2(M))):
        # Bit entropy H(B_i), from the marginal probabilities P(B_i = 0) and P(B_i = 1)
        Hb = 0.0
        for bit in (0, 1):
            pB = np.sum(pX[bitMap[:, i] == bit])
            if pB > 0:
                Hb -= pB * np.log2(pB)

        # Conditional entropy H(B_i | Y) via numerical integration
        if is1D:
            args = (constSymb.real, bitMap, pX, i, sigma)
            HbgY = quad(condEntropyBit1D, -lim, lim, args=args, epsabs=tol)[0]
        else:
            args = (constSymb, bitMap, pX, i, sigma)
            HbgY = dblquad(
                condEntropyBit2D, -lim, lim, -lim, lim, args=args, epsabs=tol
            )[0]

        # Accumulate I(B_i; Y)
        GMI += Hb - HbgY

    return GMI


@njit(cache=True)
def _condEntropyBit(yI, yQ, const, bitMap, pX, i, sigma, nDims):
    """
    Calculate the integrand of the conditional bit entropy for real or complex signals.

    Parameters
    ----------
    yI, yQ : float
        Real and imaginary parts of the received signal Y.
    const, bitMap, pX, i, sigma
        See :func:`condEntropyBit2D`.
    nDims : int
        Number of real dimensions of the noise (1 for real and 2 for complex signals).

    Returns
    -------
    float
        Integrand of Eq. (1) of :func:`condEntropyBit2D`.
    """
    pB = np.zeros(2)  # P(B_i = b)
    pYB = np.zeros(2)  # joint probability p(Y, B_i = b)

    for ii in range(len(const)):
        dist2 = (yI - const[ii].real) ** 2 + (yQ - const[ii].imag) ** 2
        bit = int(bitMap[ii, i])
        pB[bit] += pX[ii]
        pYB[bit] += _gaussianPDF(dist2, sigma, nDims) * pX[ii]

    log2pY = np.log2(max(pYB[0] + pYB[1], 1e-50))  # 1e-50 prevents log2(0)

    entropy = 0.0
    for bit in range(2):
        if pB[bit] > 0:
            pYgB = pYB[bit] / pB[bit]  # p(Y | B_i = b)
            entropy -= pYB[bit] * (
                np.log2(max(pYgB, 1e-50)) + np.log2(pB[bit]) - log2pY
            )

    return entropy


@njit(cache=True)
def condEntropyBit2D(yI, yQ, const, bitMap, pX, i, sigma):
    r"""
    Calculate the integrand of the conditional bit entropy :math:`H(B_i|Y)` for the DCMC AWGN channel (2D case).

    Parameters
    ----------
    yI, yQ : float
        Real and imaginary parts of the received signal Y.
    const : np.array
        Constellation of complex-valued transmitted symbols.
    bitMap : np.array
        Bit mapping matrix of shape (M, q).
    pX : np.array
        Probability of each transmitted symbol.
    i : int
        Index of the bit channel being evaluated.
    sigma : float
        Standard deviation of the Gaussian noise.

    Returns
    -------
    float
        Integrand of the conditional bit entropy :math:`H(B_i|Y)` for the given bit channel.

    Notes
    -----
    The conditional entropy of the :math:`i`-th bit is the integral of this function over the
    complex plane,

    .. math::
        H(B_i \mid Y) = -\sum_{b \in \{0, 1\}} P(b)\int p(y \mid B_i = b)
        \log_2\frac{p(y \mid B_i = b)\,P(b)}{p(y)}\,dy, \tag{1}

    where

    .. math::
        P(b) = \sum_{x \in \mathcal{X}_i^b} p(x), \qquad
        p(y \mid B_i = b) = \frac{1}{P(b)}\sum_{x \in \mathcal{X}_i^b} p(y \mid x)\,p(x), \tag{2}

    :math:`\mathcal{X}_i^b` is the subset of symbols whose :math:`i`-th bit is :math:`b` and
    :math:`p(y \mid x)` is a circular Gaussian distribution of mean :math:`x` and variance
    :math:`\sigma^2` per real dimension.

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.
    """
    return _condEntropyBit(yI, yQ, const, bitMap, pX, i, sigma, 2)


@njit(cache=True)
def condEntropyBit1D(y, const, bitMap, pX, i, sigma):
    r"""
    Calculate the integrand of the conditional bit entropy :math:`H(B_i|Y)` for the DCMC AWGN channel (1D case).

    Parameters
    ----------
    y : float
        Received signal Y (real).
    const : np.array
        Constellation of transmitted symbols.
    bitMap : np.array
        Bit mapping matrix of shape (M, q).
    pX : np.array
        Probability of each transmitted symbol.
    i : int
        Index of the bit channel being evaluated.
    sigma : float
        Standard deviation of the Gaussian noise.

    Returns
    -------
    float
        Integrand of the conditional bit entropy :math:`H(B_i|Y)` for the given bit channel (1D case).

    Notes
    -----
    The conditional entropy of the :math:`i`-th bit is the integral of this function over the
    real line,

    .. math::
        H(B_i \mid Y) = -\sum_{b \in \{0, 1\}} P(b)\int p(y \mid B_i = b)
        \log_2\frac{p(y \mid B_i = b)\,P(b)}{p(y)}\,dy, \tag{1}

    where

    .. math::
        P(b) = \sum_{x \in \mathcal{X}_i^b} p(x), \qquad
        p(y \mid B_i = b) = \frac{1}{P(b)}\sum_{x \in \mathcal{X}_i^b} p(y \mid x)\,p(x), \tag{2}

    :math:`\mathcal{X}_i^b` is the subset of symbols whose :math:`i`-th bit is :math:`b` and
    :math:`p(y \mid x)` is a real-valued Gaussian distribution of mean :math:`x` and variance
    :math:`\sigma^2`.

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.
    """
    return _condEntropyBit(y, 0.0, const, bitMap, pX, i, sigma, 1)


def GNmodelNyquistWDM(Bch, Nch, wdmGridSpacing, alpha, gamma, Ls, Ns, Ptx, D, Bref, Fc):
    r"""
    Calculate the nonlinear interference power of a Nyquist WDM link with the GN model.

    Parameters
    ----------
    Bch : scalar
        Bandwidth of each channel [Hz] (equal to the symbol rate for Nyquist pulses).
    Nch : int
        Number of WDM channels.
    wdmGridSpacing : scalar
        Channel spacing [Hz].
    alpha : scalar
        Fiber attenuation coefficient [dB/km].
    gamma : scalar
        Fiber nonlinear coefficient [1/W/km].
    Ls : scalar
        Span length [km].
    Ns : int or np.array
        Number of spans.
    Ptx : scalar or np.array
        Launch power per channel [dBm].
    D : scalar
        Fiber dispersion parameter [ps/nm/km].
    Bref : scalar
        Reference noise bandwidth [Hz].
    Fc : scalar
        Central optical frequency [Hz].

    Returns
    -------
    Pnli : scalar or np.array
        Power of the nonlinear interference noise [W] in the bandwidth Bref,
        accumulated over Ns spans.

    Notes
    -----
    In uncompensated links, the nonlinear interference (NLI) behaves approximately as additive
    Gaussian noise. For :math:`N_{ch}` channels with rectangular spectra of bandwidth
    :math:`B_{ch}`, launch power :math:`P` and spacing :math:`\Delta f`, the power of the NLI
    generated in one span, in the center channel and in the bandwidth :math:`B_{ref}`, is
    ([1], Eqs. (26) and (39))

    .. math::
        P_{NLI}^{(1)} = \frac{8}{27}\gamma^2L_{eff}^2\left(\frac{P}{B_{ch}}\right)^3
        \frac{\mathrm{asinh}\left(\frac{\pi^2}{2}|\beta_2|L_{eff,a}B_{ch}^2
        N_{ch}^{2B_{ch}/\Delta f}\right)}{\pi|\beta_2|L_{eff,a}}B_{ref}, \tag{1}

    where, with the power attenuation coefficient :math:`\alpha` in 1/km ([1] uses the field
    attenuation coefficient, which is half of this value),

    .. math::
        L_{eff} = \frac{1 - e^{-\alpha L_s}}{\alpha}, \qquad
        L_{eff,a} = \frac{1}{\alpha}, \qquad
        \beta_2 = -\frac{D\lambda^2}{2\pi c}. \tag{2}

    The NLI accumulates along the :math:`N_s` spans as ([1], Eq. (16) and Section VI-C)

    .. math::
        P_{NLI} = N_s^{1 + \epsilon}P_{NLI}^{(1)}, \qquad
        \epsilon = \frac{3}{10}\ln\left[1 + \frac{6}{L_s}\frac{L_{eff,a}}
        {\mathrm{asinh}\left(\frac{\pi^2}{2}|\beta_2|L_{eff,a}B_{ch}^2
        N_{ch}^{2B_{ch}/\Delta f}\right)}\right], \tag{3}

    where the exponent :math:`\epsilon` takes into account the partially coherent accumulation of
    the NLI generated in the different spans.

    These closed-form expressions approximate the integral of the GN model for identical spans,
    whose loss is exactly compensated by EDFAs, and channels with :math:`B_{ch}` above 25 GHz.
    The loss of the spans should be greater than about 10 dB and the dispersion should not be
    very low. The NLI is evaluated at the center of the channel and assumed to be white within
    it. Compared with the numerical integration of [1], Eq. (2), the error is below 0.4 dB for
    spans of 80 and 100 km, and the NLI is underestimated by about 0.6 dB for spans of 50 km
    with 0.2 dB/km. The model assumes signals with Gaussian statistics, and overestimates the
    NLI of the QAM formats, mainly in the first spans. The EGN model
    (:func:`EGNmodelNyquistWDM`) removes this assumption.

    Examples
    --------
    NLI power, in dBm, of a link with 10 spans of 80 km and 11 channels of 32 GBd, for the
    launch powers of 0 and 1 dBm per channel. The NLI increases by 3 dB per dB:

    >>> Pnli = GNmodelNyquistWDM(32e9, 11, 37.5e9, 0.2, 1.3, 80, 10, np.array([0, 1]),
    ...                          16, 12.5e9, 193.1e12)
    >>> np.round(10 * np.log10(Pnli / 1e-3), 2)
    array([-23.88, -20.88])

    References
    ----------
    [1] P. Poggiolini, G. Bosco, A. Carena, V. Curri, Y. Jiang, e F. Forghieri, “The GN-Model of Fiber Non-Linear Propagation and its Applications”, Journal of Lightwave Technology, vol. 32, nº 4, p. 694–721, fev. 2014, doi: 10.1109/JLT.2013.2295208.

    [2] P. Poggiolini, “The GN Model of Non-Linear Propagation in Uncompensated Coherent Optical Systems”, Journal of Lightwave Technology, vol. 30, nº 24, p. 3857–3879, dez. 2012, doi: 10.1109/JLT.2012.2217729.
    """
    # The lengths are in km and the frequencies in Hz. With the wavelength in km and c in
    # km/s, the value of D in ps/nm/km is the same in s/km², so that beta2 is given in s²/km.
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    wavelength = c_kms / Fc  # in km
    beta2 = -(D * wavelength**2) / (2 * np.pi * c_kms)
    alpha = alpha / (10 * np.log10(np.e))  # power attenuation coefficient in 1/km
    # ([1] uses the field attenuation coefficient, i.e. alpha/2)

    Leff = (1 - np.exp(-alpha * Ls)) / alpha  # effective length of the span
    LeffAsymp = 1 / alpha  # asymptotic effective length (infinitely long span)

    # factor in common between Eqs. (1) and (3)
    asinhTerm = np.arcsinh(
        (np.pi**2 / 2)
        * np.abs(beta2)
        * LeffAsymp
        * Bch**2
        * Nch ** (2 * Bch / wdmGridSpacing)
    )

    # power spectral density of the NLI generated in one span, Eq. (1)
    psdTx = dBm2W(Ptx) / Bch  # power spectral density of the channels [W/Hz]
    psdNLI = (
        (8 / 27)
        * gamma**2
        * Leff**2
        * psdTx**3
        * asinhTerm
        / (np.pi * np.abs(beta2) * LeffAsymp)
    )

    # coherent accumulation of the NLI along the link, Eq. (3)
    epsilon = (3 / 10) * np.log(1 + (6 / Ls) * LeffAsymp / asinhTerm)

    return Ns ** (1 + epsilon) * psdNLI * Bref


def EGNmodelNyquistWDM(
    Bch,
    Nch,
    wdmGridSpacing,
    alpha,
    gamma,
    Ls,
    Ns,
    Ptx,
    D,
    Bref,
    Fc,
    M=None,
    constType="qam",
    px=None,
):
    r"""
    Calculate the nonlinear interference power of a Nyquist WDM link with the EGN model.

    Parameters
    ----------
    Bch : scalar
        Bandwidth of each channel [Hz] (equal to the symbol rate for Nyquist pulses).
    Nch : int
        Number of WDM channels.
    wdmGridSpacing : scalar
        Channel spacing [Hz], not lower than Bch.
    alpha : scalar
        Fiber attenuation coefficient [dB/km].
    gamma : scalar
        Fiber nonlinear coefficient [1/W/km].
    Ls : scalar
        Span length [km].
    Ns : int or np.array
        Number of spans.
    Ptx : scalar or np.array
        Launch power per channel [dBm].
    D : scalar
        Fiber dispersion parameter [ps/nm/km].
    Bref : scalar
        Reference noise bandwidth [Hz].
    Fc : scalar
        Central optical frequency [Hz].
    M : int, optional
        Order of the modulation format of the channels. It is required, unless constType is 'gaussian'.
    constType : string, optional
        Modulation type (see :func:`optic.comm.modulation.grayMapping`), or 'gaussian' for symbols with
        Gaussian distribution. The default is 'qam'.
    px : np.array, optional
        Probabilities of the symbols. If None, a uniform distribution is used.

    Returns
    -------
    Pnli : scalar or np.array
        Power of the nonlinear interference noise [W] in the bandwidth Bref,
        accumulated over Ns spans.

    Notes
    -----
    The GN model assumes that the signal has Gaussian statistics, and overestimates the nonlinear
    interference (NLI) of the QAM formats. The enhanced GN (EGN) model removes this assumption
    with a correction that depends on the constellation ([1], Eqs. (1) and (5)). For channels with
    launch power :math:`P`, the power of the NLI in the center channel is

    .. math::
        P_{NLI} = P^3\frac{B_{ref}}{B_{ch}}\int_{-B_{ch}/2}^{B_{ch}/2}\left[\kappa_{GN}(f)
        + \Phi\,\kappa_\Phi(f) + \Psi\,\kappa_\Psi(f)\right]df, \tag{1}

    where :math:`\Phi` and :math:`\Psi` are given by :func:`optic.comm.modulation.excessMoments`, and
    the functions :math:`\kappa(f)`, which include the self-, cross- and multi-channel interference,
    are integrated numerically by :func:`optic.models.egnModel.EGNmodelSpectrum`.

    Differently from :func:`GNmodelNyquistWDM`, which uses closed-form expressions and the power spectral
    density at the center of the channel, the NLI is averaged over the bandwidth of the channel, as it is
    by a matched filter. With constType = 'gaussian', the result is the numerical integration of the GN model.

    The model assumes identical spans, whose loss is exactly compensated by EDFAs, two
    polarizations with independent symbols and channels with rectangular spectra, equal powers and equal modulation
    formats. The accuracy is lower in the first spans. The power of the NLI includes the nonlinear
    phase noise, part of which can be compensated by the carrier phase recovery of the receiver. In
    this case, the NLI after the DSP is lower than the prediction (by less than 1 dB in
    simulations of the link of the example below with 16-QAM).

    Examples
    --------
    NLI power, in dBm, of a link with 10 spans of 80 km and 11 channels of 32 GBd, with launch power of
    0 dBm per channel, for QPSK, 64-QAM and Gaussian symbols:

    >>> link = (32e9, 11, 37.5e9, 0.2, 1.3, 80, 10, 0, 16, 12.5e9, 193.1e12)
    >>> Pnli = [EGNmodelNyquistWDM(*link, M=4), EGNmodelNyquistWDM(*link, M=64),
    ...         EGNmodelNyquistWDM(*link, constType="gaussian")]
    >>> np.round(10 * np.log10(np.array(Pnli) / 1e-3), 1)
    array([-26.5, -25.5, -24.1])

    References
    ----------
    [1] A. Carena, G. Bosco, V. Curri, Y. Jiang, P. Poggiolini, e F. Forghieri, “EGN model of non-linear fiber propagation”, Optics Express, vol. 22, nº 13, p. 16335–16362, jun. 2014, doi: 10.1364/OE.22.016335.
    """
    if wdmGridSpacing < Bch:
        raise ValueError("The channel spacing should not be lower than the channel bandwidth.")

    if constType.lower() == "gaussian":
        excessM4, excessM6 = 0, 0
    elif M is None:
        raise ValueError("The EGN model requires the order M of the modulation format.")
    else:
        excessM4, excessM6 = excessMoments(grayMapping(M, constType), px)

    # with the wavelength in km and c in km/s, beta2 is given in s²/km
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    wavelength = c_kms / Fc  # in km
    beta2 = -(D * wavelength**2) / (2 * np.pi * c_kms)
    alpha = alpha / (10 * np.log10(np.e))  # power attenuation coefficient in 1/km

    # average over the bandwidth of the channel, with Gauss-Legendre quadrature
    nodes, weights = np.polynomial.legendre.leggauss(12)

    # power spectral density of the NLI for a launch power of 1 W
    psdNLI = np.zeros(np.shape(Ns))
    for indSpan, nSpans in np.ndenumerate(Ns):
        coeffGN, coeffM4, coeffM6 = EGNmodelSpectrum(
            nodes * Bch / 2, Bch, Nch, wdmGridSpacing, alpha, beta2, gamma, Ls, int(nSpans)
        )
        coeffEGN = coeffGN + excessM4 * coeffM4 + excessM6 * coeffM6
        psdNLI[indSpan] = np.sum(weights * coeffEGN) / 2

    return psdNLI[()] * dBm2W(Ptx) ** 3 * Bref


def aseNyquistWDM(alpha, Ls, Ns, NF, Bref, Fc, lossIn=0, lossOut=0):
    r"""
    Calculate the accumulated ASE noise power in a multi-span EDFA link.

    Parameters
    ----------
    alpha : scalar
        Fiber attenuation coefficient [dB/km].
    Ls : scalar
        Span length [km].
    Ns : int or np.array
        Number of spans.
    NF : scalar
        Amplifier noise figure [dB].
    Bref : scalar
        Reference noise bandwidth [Hz].
    Fc : scalar
        Central optical frequency [Hz].
    lossIn : scalar, optional
        Extra loss before the EDFA [dB]. The default is 0.
    lossOut : scalar, optional
        Extra loss after the EDFA [dB]. The default is 0.

    Returns
    -------
    Pase : scalar or np.array
        ASE noise power [W] in the bandwidth Bref, in two polarizations,
        accumulated over Ns spans.

    Notes
    -----
    The gain of each amplifier compensates the losses of the span and the extra losses, i.e.
    :math:`G_{dB} = \alpha L_s + A_{in} + A_{out}`. The total noise power, in the two
    polarizations and in the bandwidth :math:`B_{ref}`, is ([1], Eq. (54))

    .. math::
        P_{ASE} = 2N_s(G - 1)n_{sp}h\nu B_{ref}, \qquad
        n_{sp} = \frac{G\,NF - 1}{2(G - 1)}, \tag{1}

    where :math:`G` and :math:`NF` are the gain and the noise figure in linear scale,
    :math:`n_{sp}` is the spontaneous emission factor and :math:`h\nu` is the energy of the
    photon at the frequency `Fc`.

    References
    ----------
    [1] R.-J. Essiambre, G. Kramer, P. J. Winzer, G. J. Foschini, e B. Goebel, “Capacity Limits of Optical Fiber Networks”, Journal of Lightwave Technology, vol. 28, nº 4, p. 662–701, fev. 2010, doi: 10.1109/JLT.2009.2039464.
    """
    G = dB2lin(alpha * Ls + lossIn + lossOut)  # gain of the amplifiers (linear)
    nsp = (G * dB2lin(NF) - 1) / (2 * (G - 1))  # spontaneous emission factor

    # ASE power spectral density of one amplifier, per polarization, [1], Eq. (54)
    psdASE = (G - 1) * nsp * const.h * Fc

    return 2 * Ns * psdASE * Bref


def GNmodelOSNR(
    Bch,
    Nch,
    wdmGridSpacing,
    Ptx,
    paramCh=None,
    Bref=12.5e9,
    OSNRstart=np.inf,
    lossIn=0,
    lossOut=0,
    model="GN",
    M=None,
    constType="qam",
    px=None,
):
    r"""
    Calculate the OSNR of a Nyquist WDM link as a function of launch power.

    Parameters
    ----------
    Bch : scalar
        Bandwidth of each channel [Hz] (equal to the symbol rate for Nyquist pulses).
    Nch : int
        Number of WDM channels.
    wdmGridSpacing : scalar
        Channel spacing [Hz].
    Ptx : scalar or np.array
        Launch powers per channel [dBm].
    paramCh : optic.utils.parameters object, optional
        Channel parameters:

        - paramCh.Ltotal : total link length [km][default: 800 km]
        - paramCh.Lspan : span length [km][default: 50 km]
        - paramCh.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - paramCh.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km]
        - paramCh.gamma : fiber nonlinear parameter [1/W/km][default: 1.3 1/W/km]
        - paramCh.Fc : central optical frequency [Hz][default: 193.1e12 Hz]
        - paramCh.NF : amplifier noise figure [dB][default: 4.5 dB]
    Bref : scalar, optional
        Reference noise bandwidth [Hz]. The default is 12.5e9.
    OSNRstart : scalar, optional
        OSNR at the input of the link [dB]. The default is np.inf (noiseless input).
    lossIn : scalar, optional
        Extra loss before each EDFA [dB]. The default is 0.
    lossOut : scalar, optional
        Extra loss after each EDFA [dB]. The default is 0.
    model : string, optional
        Model of the nonlinear interference: 'GN' (closed-form expressions, independent
        of the modulation format) or 'EGN' (numerical integration, with the statistics of the
        modulation format). The default is 'GN'.
    M : int, optional
        Order of the modulation format. Required by the EGN model.
    constType : string, optional
        Modulation type, used by the EGN model. The default is 'qam'.
    px : np.array, optional
        Probabilities of the symbols, used by the EGN model. If None, a uniform distribution is used.

    Returns
    -------
    OSNR : np.array
        Linear OSNR for each launch power in Ptx.
    Pnli : np.array
        Nonlinear interference noise power [W] for each launch power.
    Pase : np.array
        ASE noise power [W] for each launch power.

    Notes
    -----
    The amplified spontaneous emission (ASE) and the nonlinear interference (NLI) are treated
    as independent additive Gaussian noise sources ([1], Eq. (22)). The OSNR at the output of the last
    amplifier is

    .. math::
        \mathrm{OSNR} = \frac{A_{out}P}{A_{out}P_{NLI} + P_{ASE}
        + A_{out}P/\mathrm{OSNR}_0}, \tag{1}

    where :math:`P` is the launch power per channel, :math:`P_{NLI}` is given by
    :func:`GNmodelNyquistWDM` or :func:`EGNmodelNyquistWDM`, :math:`P_{ASE}` is given by :func:`aseNyquistWDM`,
    :math:`\mathrm{OSNR}_0` is the OSNR at the input of the link and :math:`A_{out}` is the
    extra loss after the amplifiers (`lossOut`), in linear scale. As :math:`P_{NLI} \propto P^3`,
    the OSNR has a maximum at the launch power for which :math:`P_{ASE} = 2A_{out}P_{NLI}`
    ([1], Eq. (29)), if the noise at the input of the link is negligible or proportional to the
    launch power.

    The SNR of the symbols after a matched filter, in dB, is
    :math:`\mathrm{SNR} = \mathrm{OSNR} - 10\log_{10}(B_{ch}/B_{ref})`.

    Examples
    --------
    SNR, in dB, of a link with 10 spans of 80 km, 11 channels of 32 GBd and launch power of 0 dBm per
    channel, with the GN model and with the EGN model for 16-QAM:

    >>> paramCh = parameters()
    >>> paramCh.Ltotal, paramCh.Lspan = 800, 80
    >>> OSNRgn, _, _ = GNmodelOSNR(32e9, 11, 37.5e9, 0, paramCh)
    >>> OSNRegn, _, _ = GNmodelOSNR(32e9, 11, 37.5e9, 0, paramCh, model="EGN", M=16)
    >>> np.round(10 * np.log10(np.array([OSNRgn, OSNRegn]) * 12.5e9 / 32e9), 1)
    array([18.2, 19.4])

    References
    ----------
    [1] P. Poggiolini, G. Bosco, A. Carena, V. Curri, Y. Jiang, e F. Forghieri, “The GN-Model of Fiber Non-Linear Propagation and its Applications”, Journal of Lightwave Technology, vol. 32, nº 4, p. 694–721, fev. 2014, doi: 10.1109/JLT.2013.2295208.

    [2] R.-J. Essiambre, G. Kramer, P. J. Winzer, G. J. Foschini, e B. Goebel, “Capacity Limits of Optical Fiber Networks”, Journal of Lightwave Technology, vol. 28, nº 4, p. 662–701, fev. 2010, doi: 10.1109/JLT.2009.2039464.
    """
    if paramCh is None:
        paramCh = parameters()

    # check input parameters
    Ltotal = getattr(paramCh, "Ltotal", 800)
    Ls = getattr(paramCh, "Lspan", 50)
    alpha = getattr(paramCh, "alpha", 0.2)
    D = getattr(paramCh, "D", 16)
    gamma = getattr(paramCh, "gamma", 1.3)
    Fc = getattr(paramCh, "Fc", 193.1e12)
    NF = getattr(paramCh, "NF", 4.5)

    Ns = Ltotal // Ls  # number of spans
    Ptx = np.asarray(Ptx, dtype=np.float64)

    # powers at the input of the fiber: signal, noise at the input of the link and NLI
    Psig = dBm2W(Ptx)
    PnoiseIn = Psig / dB2lin(OSNRstart)
    link = (Bch, Nch, wdmGridSpacing, alpha, gamma, Ls, Ns, Ptx, D, Bref, Fc)
    if model.upper() == "GN":
        Pnli = GNmodelNyquistWDM(*link)
    elif model.upper() == "EGN":
        Pnli = EGNmodelNyquistWDM(*link, M, constType, px)
    else:
        raise ValueError("The model should be 'GN' or 'EGN'.")

    # power at the output of the EDFA (it does not depend on the launch power)
    Pase = aseNyquistWDM(alpha, Ls, Ns, NF, Bref, Fc, lossIn, lossOut) * np.ones_like(Ptx)

    # OSNR at the output of the last EDFA, Eq. (1): the launch power is measured after
    # the output loss, hence the powers at the output of the EDFA are Aout times higher
    Aout = dB2lin(lossOut)
    OSNR = Aout * Psig / (Aout * (Pnli + PnoiseIn) + Pase)

    return OSNR, Pnli, Pase


def calcLinOSNR(
    Ns,
    Pin,
    alpha,
    Ls,
    OSNRin,
    NF=4.5,
    Fc=193.1e12,
    Bref=12.5e9,
    lossIn=0,
    lossOut=0,
):
    r"""
    Calculate the OSNR evolution in a multi-span fiber transmission system.

    Parameters
    ----------
    Ns : int
        Number of spans of fiber + EDFA.
    Pin : scalar
        Fiber launch power [dBm].
    alpha : scalar
        Fiber attenuation coefficient in dB/km.
    Ls : scalar
        Length of fiber spans in km.
    OSNRin : scalar
        OSNR at the input of the first span [dB].
    NF : scalar, optional
        Noise figure of the EDFA amplifiers [dB]. The default is 4.5.
    Fc : scalar, optional
        Optical central frequency. The default is 193.1e12.
    Bref : scalar, optional
        Reference bandwidth for OSNR measurement. The default is 12.5e9.
    lossIn : scalar, optional
        Extra loss before each EDFA in dB. The default is 0.
    lossOut : scalar, optional
        Extra loss after each EDFA in dB. The default is 0.

    Returns
    -------
    OSNR : np.array
        OSNR values in dB at the input of the link and after each span (Ns + 1 values).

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

    Extra losses before (:math:`L_{in}`) and after (:math:`L_{out}`) each amplifier
    are compensated by the amplifiers, i.e. :math:`G = \alpha L_s + L_{in} + L_{out}`
    (in dB), so that (3) holds with :math:`P_{ASE}` attenuated by :math:`L_{out}`. The
    ASE noise power is calculated with :func:`aseNyquistWDM`.

    For a negligible input noise, the OSNR decreases by 3 dB each time the number of
    spans doubles.

    References
    ----------
    [1] J. G. Proakis; M. Salehi, Communication Systems Engineering, 2nd Edition. Pearson, 2002.

    [2] R. -J. Essiambre, et al, "Capacity Limits of Optical Fiber Networks,"  Journal of Lightwave Technology, vol. 28, no. 4, p. 662-701, 2010, doi: 10.1109/JLT.2009.2039464.

    [3] R. Schober, P. Bayvel, e F. D. Pasquale, “Analytical model for the calculation of the optical signal-to-noise ratio (SNR) of WDM EDFA chains”, Optical and Quantum Electronics, vol. 31, no 3, p. 237–241. 1999, doi: 10.1023/A:1006948826091.

    """
    Psig = dBm2W(Pin)
    PnoiseIn = Psig / dB2lin(OSNRin)  # noise at the input of the link

    # ASE noise accumulated after each span, referred to the input of the fiber
    spans = np.arange(1, Ns + 1)
    Pase = aseNyquistWDM(alpha, Ls, spans, NF, Bref, Fc, lossIn, lossOut) / dB2lin(lossOut)

    OSNR = np.zeros(Ns + 1)
    OSNR[0] = OSNRin
    OSNR[1:] = lin2dB(Psig / (PnoiseIn + Pase))  # Eq. (3)

    return OSNR


def calcOSNRfromPSD(Psd, Fc, freqs, Bsig, BWDM=None, noiseBand=None):
    r"""
    Calculate the optical signal-to-noise ratio (OSNR) from power spectral density (PSD) data.

    Parameters
    ----------
    Psd : np.array
        PSD [W/Hz] at each frequency in freqs, summed over the polarizations.
    Fc : scalar
        Central frequency of the channel [Hz].
    freqs : np.array
        Uniformly spaced and increasing frequencies of the PSD samples [Hz].
    Bsig : scalar
        Bandwidth of the channel [Hz].
    BWDM : scalar, optional
        Bandwidth of the WDM slot [Hz]. The noise is measured within the slot,
        outside the bandwidth of the channel. Required if noiseBand is None.
    noiseBand : tuple of scalars, optional
        Lower and upper limits [Hz] of a frequency interval containing only noise,
        e.g. outside the WDM spectrum. It should be used if the spacing between the
        channels is too small to measure the noise within the slot.

    Returns
    -------
    OSNR : scalar
        OSNR in dB, for the reference bandwidth of 12.5 GHz (0.1 nm), or None if no
        frequency interval is available to measure the noise (the error is logged).

    Notes
    -----
    The noise PSD :math:`N_0` is assumed constant and the noise power within the
    channel is subtracted from the measured power :math:`P`,

    .. math::
        \mathrm{OSNR} = \frac{P - N_0B_{sig}}{N_0B_{ref}}. \tag{1}

    """
    Bref = 12.5e9

    P = bandPower(Psd, freqs, Fc - Bsig / 2, Fc + Bsig / 2)

    # noise power spectral density
    if noiseBand is not None:
        N0 = bandPower(Psd, freqs, *noiseBand) / (noiseBand[1] - noiseBand[0])
    elif BWDM is not None and BWDM > Bsig:
        Pslot = bandPower(Psd, freqs, Fc - BWDM / 2, Fc + BWDM / 2)
        N0 = (Pslot - P) / (BWDM - Bsig)
    else:
        logg.error("Provide either noiseBand or a BWDM larger than Bsig.")
        return None

    return lin2dB((P - N0 * Bsig) / (N0 * Bref))


def _tdecqMMSEtaps(symbRx, symbTx, nTaps, sigma):
    r"""
    Symbol-spaced MMSE equalizer used by the TDECQ reference receiver.

    Parameters
    ----------
    symbRx : np.array
        Received symbols (one sample per symbol), unit power and zero mean.
    symbTx : np.array
        Transmitted symbols aligned with `symbRx`, unit power and zero mean.
    nTaps : int
        Number of equalizer taps.
    sigma : float
        Standard deviation of the noise assumed at the equalizer input. It regularizes
        the solution, :math:`\mathbf{R} + \sigma^2\mathbf{I}`.

    Returns
    -------
    np.array
        Equalizer taps, normalized so that their sum is equal to one.
    """
    N = len(symbRx)

    # unbiased autocorrelation of the input
    r = np.array([np.dot(symbRx[: N - k], symbRx[k:]) / (N - k) for k in range(nTaps)])
    R = toeplitz(r) + sigma**2 * np.eye(nTaps)

    # cross-correlation with the (delayed) reference: the main tap stays in the middle
    d = np.roll(symbTx, nTaps // 2)
    p = np.array(
        [np.dot(symbRx[nTaps - k : N - k], d[nTaps:N]) / (N - nTaps) for k in range(nTaps)]
    )

    try:
        heq = np.linalg.solve(R, p)
    except np.linalg.LinAlgError:
        # singular correlation matrix (e.g., unregularized trial with a received
        # signal of rank-deficient autocorrelation): minimum-norm least-squares taps
        heq = np.linalg.lstsq(R, p, rcond=None)[0]

    return heq / np.sum(heq)


def _tdecqNoiseEnhancement(heq, Rs, hRx=None, Fs=None, nPoints=4096):
    r"""
    Noise enhancement coefficient :math:`C_{eq}` of the TDECQ reference equalizer.

    Parameters
    ----------
    heq : np.array
        Symbol-spaced equalizer taps (sum of the taps equal to one).
    Rs : float
        Symbol rate in baud.
    hRx : np.array, optional
        Coefficients of the reference receiver filter (Bessel-Thomson), sampled at `Fs`.
        If None, the noise is assumed white within the Nyquist band :math:`[0, R_s/2)`.
    Fs : float, optional
        Sampling frequency of `hRx`.
    nPoints : int, optional
        Number of frequency points in the integration band.

    Returns
    -------
    float
        :math:`C_{eq}` (linear).

    Notes
    -----
    :math:`C_{eq}` is the ratio between the RMS noise at the output of the equalizer and
    the RMS noise at the output of the receiver filter alone (white noise at the input
    of the reference receiver),

    .. math::
        C_{eq}^2 = \frac{\int_0^{F_s/2} |H_{rx}(f)|^2\,|H_{eq}(f)|^2\,df}
        {\int_0^{F_s/2} |H_{rx}(f)|^2\,df},

    where :math:`H_{eq}(f)` is the (periodic) response of the T-spaced equalizer. The
    integrals cover the whole sampled band, since the response of the receiver filter
    extends above :math:`R_s/2` and the equalizer also acts on that noise. With identity
    taps, :math:`C_{eq} = 1`.
    """
    if hRx is None:
        f = np.arange(nPoints) * (Rs / 2) / nPoints
        Hrx2 = np.ones(nPoints)
    else:
        f = np.arange(nPoints) * (Fs / 2) / nPoints
        _, Hrx = signal.freqz(hRx, 1, worN=f, fs=Fs)
        Hrx2 = np.abs(Hrx) ** 2
    _, Heq = signal.freqz(heq, 1, worN=f, fs=Rs)

    return np.sqrt(np.sum(Hrx2 * np.abs(Heq) ** 2) / np.sum(Hrx2))


@njit(cache=True)
def _tdecqSER(yi, prob, lvl, L, sigma):
    r"""
    Average SER of a 4-PAM eye from the histograms of its levels plus Gaussian noise.

    Parameters
    ----------
    yi : np.array
        Centers of the non-empty histogram bins.
    prob : np.array
        Probabilities of the bins (normalized within each level).
    lvl : np.array
        Level (0 to 3) of each bin.
    L : np.array
        Decision thresholds [L0, L1, L2].
    sigma : float
        Standard deviation of the Gaussian noise.

    Returns
    -------
    float
        Average symbol error rate.
    """
    ser = 0.0
    for b in range(yi.size):
        y, k = yi[b], lvl[b]
        e = 0.0
        if k > 0:  # error towards the level below
            e += QfuncScalar((y - L[k - 1]) / sigma)
        if k < 3:  # error towards the level above
            e += QfuncScalar((L[k] - y) / sigma)
        ser += prob[b] * e
    return ser / 4


@njit(cache=True)
def _tdecqLogSER(logSigma, yi, prob, lvl, L, Ceq):
    """
    Logarithm of the average SER as a function of the logarithm of the added noise.

    Parameters
    ----------
    logSigma : float
        Natural logarithm of the standard deviation of the noise at the equalizer input.
    yi, prob, lvl, L : np.array
        Histograms of the eye and decision thresholds (see :func:`_tdecqSER`).
    Ceq : float
        Noise enhancement coefficient of the equalizer (linear).

    Returns
    -------
    float
        Natural logarithm of the average SER.
    """
    return np.log(_tdecqSER(yi, prob, lvl, L, Ceq * np.exp(logSigma)) + 1e-300)


@njit(cache=True)
def _tdecqEyeClosure(
    eye, labels, OMA, Ceq, Qt, targetSER, bins, histRange, sigmaMin, sigmaMax
):
    r"""
    TDECQ of a 4-PAM eye from the vertical histograms of one sampling window.

    Parameters
    ----------
    eye : np.array
        Samples of the equalized signal, shape (nSymbols, nSamples): row k holds the
        samples of symbol k within the histogram window.
    labels : np.array
        Index (0 to 3) of the transmitted 4-PAM level of each symbol.
    OMA : float
        Outer OMA, in the units of `eye`, measured on the settled outer levels.
    Ceq : float
        Noise enhancement coefficient of the equalizer (linear).
    Qt : float
        Q-factor associated with the target SER.
    targetSER : float
        Target SER.
    bins : int
        Number of histogram bins per level in the window :math:`m_k \pm \mathrm{OMA}/\mathrm{histRange}`.
    histRange : float
        Each histogram window covers :math:`m_k \pm \mathrm{OMA}/\mathrm{histRange}`; bins of
        the same width are added outside it to hold all the samples.
    sigmaMin, sigmaMax : float
        Initial search interval of :math:`\sigma_G`, expanded if it does not contain
        the solution.

    Returns
    -------
    float
        TDECQ in dB, or ``np.inf`` if the target SER cannot be attained (error floor of
        the eye without noise above the target SER, or `OMA` not positive).
    """
    # closed eye: the outer levels are not separated (OMA zero, up to rounding errors)
    if OMA <= 0:
        return np.inf

    nSymb, nSamp = eye.shape

    # mean of each level and decision thresholds
    m = np.zeros(4)
    count = np.zeros(4)
    for k in range(nSymb):
        for n in range(nSamp):
            m[labels[k]] += eye[k, n]
        count[labels[k]] += nSamp
    m = m / count
    L = (m[1:] + m[:-1]) / 2

    # histograms over m_k -/+ OMA/histRange (right edge included, as in np.histogram).
    # Samples outside this window are not dropped: they fall in bins of the same width
    # beyond the window, so that their probability mass (and the errors they cause) is
    # kept in the SER. Only the non-empty bins are stored (sorted bin indexes of each
    # level), so the memory does not depend on how far the outliers are.
    delta = OMA / histRange
    width = 2 * delta / bins
    maxIdx = 2.0**52  # bins farther than this are equivalent for the SER
    nTot = nSymb * nSamp
    keys = np.empty(nTot, dtype=np.int64)
    lvlOf = np.empty(nTot, dtype=np.int64)
    for k in range(nSymb):
        for n in range(nSamp):
            p = (eye[k, n] - m[labels[k]] + delta) / width
            p = min(max(p, -maxIdx), maxIdx)
            keys[k * nSamp + n] = bins - 1 if p == bins else int(np.floor(p))
            lvlOf[k * nSamp + n] = labels[k]
    yi = np.empty(nTot)
    prob = np.empty(nTot)
    lvl = np.empty(nTot, dtype=np.int64)
    nb = 0
    for k in range(4):
        idx = np.sort(keys[lvlOf == k])
        j = 0
        while j < idx.size:
            j1 = j
            while j1 < idx.size and idx[j1] == idx[j]:
                j1 += 1
            yi[nb] = m[k] - delta + (idx[j] + 0.5) * width
            prob[nb] = (j1 - j) / idx.size
            lvl[nb] = k
            nb += 1
            j = j1
    yi, prob, lvl = yi[:nb], prob[:nb], lvl[:nb]

    # sigmaG such that the noise Ceq*sigmaG at the decision gives the target SER: bisection on
    # log(sigma) (the SER increases monotonically with sigma, from the error floor of the eye
    # at sigma -> 0 to 3/4 at sigma -> ∞). The search interval is expanded until it brackets
    # the solution; if the error floor already exceeds the target, the target cannot
    # be attained and the TDECQ is infinite.
    logTarget = np.log(targetSER)
    lo, hi = np.log(sigmaMin), np.log(sigmaMax)
    attainable = False
    for _ in range(200):  # lower bound (down to sigma ~ 1e-87 sigmaMin)
        if _tdecqLogSER(lo, yi, prob, lvl, L, Ceq) < logTarget:
            attainable = True
            break
        lo -= 1.0
    if not attainable:
        return np.inf
    for _ in range(200):  # upper bound (the SER tends to 3/4 > targetSER)
        if _tdecqLogSER(hi, yi, prob, lvl, L, Ceq) > logTarget:
            break
        hi += 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _tdecqLogSER(mid, yi, prob, lvl, L, Ceq) < logTarget:
            lo = mid
        else:
            hi = mid
    sigmaG = np.exp((lo + hi) / 2)

    return 10 * np.log10(OMA / (6 * Qt * sigmaG))


@njit(cache=True, parallel=True)
def _tdecqEqualize(X, heq):
    r"""
    Apply a T-spaced equalizer to every sampling phase of a signal.

    Parameters
    ----------
    X : np.array
        Signal arranged by symbol, shape (nSymbols, nPhases): X[k, j] is the sample of
        symbol k at phase j/nPhases UI.
    heq : np.array
        Equalizer taps, with the main tap in the middle.

    Returns
    -------
    np.array
        Equalized signal, :math:`Y[k, j] = \sum_i h_i X[k + \lfloor N/2 \rfloor - i, j]`
        (cyclic in k), with the same shape of X.
    """
    nSymb, nPhases = X.shape
    center = len(heq) // 2
    Y = np.zeros_like(X)
    for k in prange(nSymb):
        for i in range(len(heq)):
            row = (k + center - i) % nSymb
            for j in range(nPhases):
                Y[k, j] += heq[i] * X[row, j]
    return Y


def _tdecqOuterOMA(W, labels, minRuns=(6, 7)):
    r"""
    Outer OMA measured on the settled outer levels (runs of consecutive outer symbols).

    Parameters
    ----------
    W : np.array
        Signal before equalization, shape (nSymbols, nPhases): row k holds the samples
        of the UI of symbol k, i.e., the samples at the instants
        :math:`k + j/n_{phases}` UI, :math:`j = 0, \ldots, n_{phases} - 1`, measured
        from the start of the UI of symbol 0.
    labels : np.array
        Index (0 to 3) of the transmitted 4-PAM level of each symbol.
    minRuns : tuple of int, optional
        Minimum lengths of the runs of the lowest and of the highest level (6 and 7).

    Returns
    -------
    OMA : float
        Difference between the mean levels of the central 2 UI of the runs of the
        highest level and of the runs of the lowest level.
    exact : bool
        False if, for some outer level, there is no run of the prescribed length and
        the longest runs available were used instead.

    Notes
    -----
    As in IEEE 802.3, :math:`\mathrm{OMA}_{outer} = P_3 - P_0`, where :math:`P_3`
    and :math:`P_0` are the mean levels of the central 2 UI of the runs of (at least)
    7 consecutive symbols of the highest level and 6 of the lowest level. The central
    2 UI of a run of :math:`n` symbols starting at the UI :math:`a` is the interval
    :math:`[a + n/2 - 1, a + n/2 + 1)` (e.g. [2.5, 4.5) UI for a run of 7 symbols),
    and the waveform is integrated over it, with fractional weights for the samples at
    its edges. As done by measurement equipment, the longest runs available are used
    when the pattern does not contain such runs (for runs of a single symbol, the
    window is reduced to the UI of the symbol).
    """
    nPhases = W.shape[1]
    w = W.ravel()  # sample i (instant i/nPhases UI) represents [i - 1/2, i + 1/2)/nPhases UI
    P = []
    exact = True
    for lvl, minRun in zip((0, 3), minRuns):
        isLvl = np.concatenate(([0], (labels == lvl).astype(int), [0]))
        edges = np.diff(isLvl)
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        lengths = stops - starts
        if not np.any(lengths >= minRun):
            exact = False
            minRun = np.max(lengths)
        total, weight = 0.0, 0.0
        for a, n in zip(starts[lengths >= minRun], lengths[lengths >= minRun]):
            width = min(2, n)  # central 2 UI of the run (1 UI for single symbols)
            t0 = (a + n / 2 - width / 2) * nPhases + 0.5  # window, in units of samples
            # (shifted by 1/2 sample: sample i covers [i, i + 1) in these units)
            t1 = t0 + width * nPhases
            i0, i1 = int(np.floor(t0)), int(np.ceil(t1))
            weights = np.ones(i1 - i0)
            weights[0] -= t0 - i0
            weights[-1] -= i1 - t1
            weights = weights[: w.size - i0]  # run at the end of the analyzed interval
            total += np.sum(weights * w[i0:i1])
            weight += np.sum(weights)
        P.append(total / weight)
    return P[1] - P[0], exact


def _tdecqCyclicLag(x, y):
    r"""
    Lag of the cyclic sequence `x` with respect to `y` (signed circular correlation).

    Parameters
    ----------
    x, y : np.array
        Real sequences with the same length.

    Returns
    -------
    int
        Lag :math:`l` that maximizes :math:`\sum_k x[(k + l) \bmod N]\, y[k]`, so that
        ``np.roll(x, -l)`` is aligned with `y`.
    """
    corr = np.fft.irfft(np.fft.rfft(x) * np.conj(np.fft.rfft(y)), n=len(x))
    return int(np.argmax(corr))


def _tdecqEyeSamples(X, phases):
    r"""
    Samples of each symbol at extended phases spanning three UIs.

    Parameters
    ----------
    X : np.array
        Signal arranged by symbol, shape (nSymbols, nPhases).
    phases : np.array of int
        Extended phases u in [0, 3 nPhases), in units of 1/nPhases UI: u is phase
        u mod nPhases of symbol k + u // nPhases - 1 (one UI before to one UI after
        the symbol).

    Returns
    -------
    np.array
        Samples, shape (nSymbols, len(phases)).
    """
    nPhases = X.shape[1]
    return np.stack(
        [np.roll(X[:, u % nPhases], 1 - u // nPhases) for u in np.atleast_1d(phases)], axis=1
    )


def _tdecqTimeCenter(X, symbTx, labels):
    r"""
    Extended phase of the time center of the eye.

    Parameters
    ----------
    X : np.array
        Signal arranged by symbol, shape (nSymbols, nPhases), aligned with `symbTx`.
    symbTx : np.array
        Transmitted symbols.
    labels : np.array
        Index (0 to 3) of the transmitted 4-PAM level of each symbol.

    Returns
    -------
    float
        Extended phase (see `_tdecqEyeSamples`) of the time center of the eye, located
        half a UI before the mean crossing time of the averaged 0-to-3 and 3-to-0
        transitions. The crossings are searched around the end of the UI given by the
        maximum correlation with the NRZ transmitted signal. None if the reference has no
        such transitions.
    """
    nSymb, nPhases = X.shape
    for start, stop in [(0, 3), (3, 0)]:
        if not np.any((labels == start) & (np.roll(labels, -1) == stop)):
            logg.error(
                "The reference pattern must contain transitions between the outer levels "
                "in both directions (lowest to highest and highest to lowest)."
            )
            return None

    # coarse center: middle of the one-UI window of maximum correlation with the NRZ
    # Tx signal (sum_k a_k X[k + s, j] = sum_k a_{k - s} X[k, j], s = -1, 0, 1)
    corr = np.concatenate([np.roll(symbTx, s) @ X for s in (-1, 0, 1)])
    coarse = np.argmax(np.convolve(corr, np.ones(nPhases), mode="valid")) + nPhases // 2

    # fine center: crossings of the averaged outer transitions (symbol k -> k + 1)
    crossings = []
    for start, stop in [(0, 3), (3, 0)]:
        k = np.flatnonzero((labels == start) & (np.roll(labels, -1) == stop))
        # averaged transition at extended phases 0 to 4*nPhases (symbols k - 1 to k + 2)
        edge = np.concatenate([X[(k + s) % nSymb].mean(axis=0) for s in (-1, 0, 1, 2)])
        # crossing at the midpoint between the levels of symbols k and k + 1
        level = (edge[coarse] + edge[coarse + nPhases]) / 2
        above = (edge - level) * np.sign(stop - start) > 0
        n = np.flatnonzero(~above[:-1] & above[1:])
        n = n[np.argmin(np.abs(n - coarse - nPhases / 2))]  # closest to the end of the UI
        crossings.append(n + (level - edge[n]) / (edge[n + 1] - edge[n]))  # linear interpolation

    return np.mean(crossings) - nPhases / 2


def _tdecqReference(sigTx, nSymb, SpS):
    """
    Transmitted symbols and 4-PAM levels of the reference signal.

    Parameters
    ----------
    sigTx : np.array
        Reference signal: waveform with `SpS` samples per symbol or sequence of symbols.
    nSymb : int
        Number of symbols of the received signal.
    SpS : int
        Samples per symbol of the received signal.

    Returns
    -------
    symbTx : np.array
        Transmitted symbols, with zero mean and unit power.
    labels : np.array
        Index (0 to 3) of the 4-PAM level of each symbol.
    txPhase : float
        Position of the symbols within the UI, in samples.

    Notes
    -----
    If the reference is not valid, the error is logged and None is returned.
    """
    # transmitted symbols (the reference waveform is sampled at its maximum variance phase)
    if len(sigTx) == nSymb:
        symbTx = sigTx
        txPhase = (SpS - 1) / 2  # center of the UI of the NRZ waveform np.repeat(symbTx, SpS)
    elif len(sigTx) >= nSymb * SpS:
        sigTx = sigTx[: nSymb * SpS]
        txPhase = np.argmax(np.var(sigTx.reshape(-1, SpS), axis=0))
        symbTx = sigTx[txPhase::SpS]
    else:
        logg.error(
            "sigTx must be a waveform with the length of sigRx or a sequence of len(sigRx)//SpS symbols."
        )
        return None

    # 4-PAM levels of the reference: thresholds placed between its extreme amplitudes
    # (independent of the probabilities of the levels)
    span = np.max(symbTx) - np.min(symbTx)
    if span <= 0:
        logg.error("sigTx must be a 4-PAM reference with four distinct levels.")
        return None
    labels = np.digitize(6 * (symbTx - np.min(symbTx)) / span - 3, [-2, 0, 2])
    if np.any(np.bincount(labels, minlength=4) == 0):
        logg.error("sigTx must be a 4-PAM reference with four distinct levels.")
        return None

    return pnorm(symbTx - np.mean(symbTx)), labels, txPhase


def calcTDECQ(sigRx, sigTx, param=None):
    r"""
    Calculate the transmitter and dispersion eye closure quaternary (TDECQ) of a 4-PAM signal.

    Parameters
    ----------
    sigRx : np.array
        Received 4-PAM signal with `param.SpS` samples per symbol. By default it is
        the optical field (the signal is detected as :math:`|E(t)|^2` by the reference
        receiver). Set `param.opticalInput = False` to provide the photodetected
        (electrical) signal instead.
    sigTx : np.array
        Reference transmitted 4-PAM signal. It can be either a waveform with the same
        length of `sigRx` (`param.SpS` samples per symbol) or the sequence of transmitted
        symbols (one sample per symbol), which is converted to an NRZ waveform. The
        received signal is assumed to be a (cyclic) repetition of the test pattern, so
        `sigTx` and `sigRx` may be misaligned in time.
    param : optic.utils.parameters object, optional
        Parameters of the TDECQ calculation.

        - param.SpS : samples per symbol of `sigRx` [default: 8].
        - param.Rs : symbol rate in baud [default: 53.125e9].
        - param.opticalInput : if True, `sigRx` is the optical field [default: True].
        - param.applyBessel : apply the 4th-order Bessel-Thomson reference receiver filter [default: True].
        - param.fcBessel : 3 dB bandwidth of the Bessel-Thomson filter normalized to `Rs` [default: 0.5].
        - param.nTaps : number of taps of the reference T-spaced equalizer [default: 5].
        - param.targetSER : target symbol error rate [default: 4.8e-4].
        - param.SpSeye : samples per symbol used to analyze the eye diagram. It sets the
          resolution (1/SpSeye UI) of the eye analysis [default: 100].
        - param.histWindow : width (in UI) of the window of each vertical histogram, as
          specified by IEEE 802.3. If 0, a single sampling instant is used [default: 0.04].
        - param.bins : number of histogram bins per 4-PAM level [default: 25].
        - param.histRange : the histogram bins are defined in :math:`m_k \pm \mathrm{OMA}/\mathrm{histRange}`; samples outside this window are kept in bins of the same width [default: 3.2].
        - param.minSigmaG : initial lower bound in the search of :math:`\sigma_G` (expanded if needed) [default: 1e-4].
        - param.maxSigmaG : initial upper bound in the search of :math:`\sigma_G` (expanded if needed) [default: 0.5].
        - param.maxIter : maximum number of equalizer regularization trials [default: 20].
        - param.sigmaStep : step of the regularization noise between trials [default: 0.05].
        - param.discard : number of symbols discarded at each end of the sequence [default: 1000].
        - param.printResults : print the results of each trial [default: False].

    Returns
    -------
    TDECQ : float
        TDECQ in dB, or ``np.inf`` if the target SER cannot be attained by any trial
        (the error floor of the equalized eye without noise exceeds the target SER, or
        the outer OMA is not positive).
    heq : np.array
        Taps of the reference equalizer that minimizes the TDECQ (sum equal to one).
    Ceq : float
        Noise enhancement coefficient of `heq` in dB.
    sigRxEQ : np.array
        Received signal after the reference receiver (Bessel-Thomson filter and `heq`),
        normalized to zero mean and unit standard deviation, with `param.SpS` samples per
        symbol and aligned in time with `sigTx` (the time center of the eye of symbol k
        lies on the sample of `sigTx` used as reference for that symbol).

    Notes
    -----
    The signal is processed by the reference receiver: photodetection (for optical
    inputs), the 4th-order Bessel-Thomson filter with 3 dB bandwidth
    :math:`f_c R_s` and a T-spaced feed-forward equalizer with :math:`N_{taps}` taps,
    optimized in the MMSE sense. Since the equalizer is T-spaced, the filtered signal is
    interpolated only once (band-limited FFT interpolation) to `SpSeye` phases per
    symbol, and each equalizer setting is applied directly to every phase of the eye.
    The time center of the eye is placed half a UI before the mean crossing time of the
    averaged 0-to-3 and 3-to-0 transitions, and the vertical histograms are taken in
    windows of `histWindow` UI (0.04 UI by default) centered at -/+ 0.05 UI around it.
    The time center is varied by -/+ 0.05 UI (in steps of 1/`SpSeye` UI) to find the
    position that minimizes the TDECQ. For each instant, the histograms of the four levels are used to find the standard deviation
    :math:`\sigma_G` of the Gaussian noise that, added at the input of the receiver,
    yields the target SER (found by bisection on :math:`\log\sigma_G`),

    .. math::
        \mathrm{SER}_t = \frac{1}{4}\sum_{k=0}^{3}\sum_{i} p_k(y_i)
        \left[Q\left(\frac{y_i - L_{k-1}}{C_{eq}\sigma_G}\right)
        + Q\left(\frac{L_k - y_i}{C_{eq}\sigma_G}\right)\right], \tag{1}

    where :math:`p_k(y_i)` is the histogram of level :math:`k`, :math:`L_k` are the
    decision thresholds (the outer terms are absent for the outer levels) and
    :math:`C_{eq}` is the noise enhancement coefficient of the equalizer. The TDECQ is
    then

    .. math::
        \mathrm{TDECQ} = 10\log_{10}\left(\frac{\mathrm{OMA}_{outer}}{6\,Q_t\,\sigma_G}\right), \tag{2}

    where :math:`\mathrm{OMA}_{outer}` is measured before the equalizer, as the
    difference between the mean levels of the central 2 UI of the runs of 7
    consecutive symbols of the highest level and 6 of the lowest level (the longest
    runs available are used, with a warning, if the pattern has no such runs), and
    :math:`Q_t = Q^{-1}(2\,\mathrm{SER}_t/3)` (3.414 for
    :math:`\mathrm{SER}_t = 4.8\times10^{-4}`). The final value is the worst case
    between the sampling instants at the best time center. The equalizer is
    recalculated with increasing regularization (noise of standard deviation
    `sigmaStep` per trial), and the setting with the lowest TDECQ is kept.

    Typical settings defined by the IEEE 802.3 standards are:

    - 100G/lane (:math:`R_s` = 53.125 GBd): `targetSER` = 4.8e-4, `fcBessel` = 0.5
      (3 dB bandwidth of 26.5625 GHz), `nTaps` = 5.
    - 200G/lane (:math:`R_s` = 106.25 GBd): `targetSER` = 9.6e-3, `fcBessel` = 0.534
      (3 dB bandwidth of 56.72 GHz), `nTaps` = 15.

    `fcBessel` is the actual 3 dB bandwidth of the filter (magnitude normalization),
    not the cutoff of the phase-normalized Bessel prototype.

    References
    ----------
    [1] IEEE Standard for Ethernet, IEEE Std 802.3-2022, Clause 121.8.5 (TDECQ).

    [2] IEEE P802.3dj, Clause 180.9.5 (TDECQ for 200 Gb/s per lane).
    """
    if param is None:
        param = parameters()

    SpS = int(getattr(param, "SpS", 8))
    Rs = getattr(param, "Rs", 53.125e9)
    opticalInput = getattr(param, "opticalInput", True)
    applyBessel = getattr(param, "applyBessel", True)
    fcBessel = getattr(param, "fcBessel", 0.5)
    nTaps = int(getattr(param, "nTaps", 5))
    targetSER = getattr(param, "targetSER", 4.8e-4)
    SpSeye = int(getattr(param, "SpSeye", 100))
    histWindow = getattr(param, "histWindow", 0.04)
    bins = int(getattr(param, "bins", 25))
    histRange = getattr(param, "histRange", 3.2)
    sigmaMin = getattr(param, "minSigmaG", 1e-4)
    sigmaMax = getattr(param, "maxSigmaG", 0.5)
    maxIter = int(getattr(param, "maxIter", 20))
    sigmaStep = getattr(param, "sigmaStep", 0.05)
    discard = int(getattr(param, "discard", 1000))
    printResults = getattr(param, "printResults", False)

    sigRx = np.asarray(sigRx).flatten()
    sigTx = np.asarray(sigTx).real.astype(float).flatten()
    if not (np.all(np.isfinite(sigRx)) and np.all(np.isfinite(sigTx))):
        logg.error("sigRx and sigTx must contain only finite values.")
        return None
    if not 0 < targetSER < 0.75:
        logg.error("targetSER must be in the interval (0, 0.75).")
        return None

    # photodetection (reference receiver)
    sigIn = np.abs(sigRx) ** 2 if opticalInput else sigRx.real.astype(float)
    nSymb = len(sigIn) // SpS
    sigIn = sigIn[: nSymb * SpS] - np.mean(sigIn[: nSymb * SpS])

    # transmitted symbols and their levels
    reference = _tdecqReference(sigTx, nSymb, SpS)
    if reference is None:
        return None
    symbTx, labels, txPhase = reference

    # 4th-order Bessel-Thomson reference receiver filter (group delay compensated);
    # the capture is a cyclic pattern, so it is filtered by circular convolution
    hBT = None
    if applyBessel:
        hBT = lowPassFIR(fcBessel * Rs, SpS * Rs, 16 * SpS + 1, typeF="bessel", order=4)
        pad = len(hBT) // 2
        sigIn = firFilter(hBT, np.pad(sigIn, (pad, pad), mode="wrap"))[pad:-pad]

    # band-limited (FFT) interpolation to SpSeye phases per symbol: X[k, j] is the
    # sample of symbol k at j/SpSeye UI, aligned with the transmitted symbols
    X = signal.resample(sigIn, nSymb * SpSeye).reshape(nSymb, SpSeye)
    phases = np.arange(0, SpSeye, max(SpSeye // 8, 1))
    lag = _tdecqCyclicLag(X[:, phases[np.argmax(np.var(X[:, phases], axis=0))]], symbTx)
    X = np.roll(X, -lag, axis=0)

    # symbol-spaced sequence used to design the equalizer (phase of maximum correlation)
    if discard < 0:
        logg.error("discard must be nonnegative.")
        return None
    if nSymb - 2 * discard <= nTaps:
        logg.error(
            "Too few symbols remain for equalization; reduce discard or provide a longer capture."
        )
        return None
    valid = slice(discard, nSymb - discard)
    if np.any(np.bincount(labels[valid], minlength=4) == 0):
        logg.error(
            "All four 4-PAM levels must occur in the analyzed interval (after discarding "
            "`discard` symbols at each end); reduce discard or provide a longer capture."
        )
        return None
    timeCenter = _tdecqTimeCenter(X, symbTx, labels)
    if timeCenter is None:
        return None
    phaseEq = int(round(timeCenter))
    symbRx = _tdecqEyeSamples(X, phaseEq)[:, 0]
    symbRx = pnorm(symbRx - np.mean(symbRx))

    # outer OMA from the settled outer levels, before equalization (mean over the UI
    # of each symbol, centered at the time center of the eye). The equalizer has unit
    # DC gain, so this OMA is reused in every trial, scaled by its normalization.
    W = _tdecqEyeSamples(X, phaseEq - SpSeye // 2 + np.arange(SpSeye))  # UI of each symbol
    OMAouter, exactRuns = _tdecqOuterOMA(W[valid], labels[valid])
    if not exactRuns:
        logg.warning(
            "calcTDECQ: the pattern has no runs of 6 lowest and 7 highest levels; the "
            "outer OMA was measured on the longest runs available."
        )

    Qt = np.sqrt(2) * erfcinv(2 * (2 / 3) * targetSER)
    shifts = np.arange(-round(0.05 * SpSeye), round(0.05 * SpSeye) + 1)  # time centers
    halfSpacing = round(0.05 * SpSeye)  # histograms at center -/+ 0.05 UI
    window = np.arange(-int(round(histWindow * SpSeye) // 2), int(round(histWindow * SpSeye) // 2) + 1)

    TDECQbest, heqBest = np.inf, None
    for nTrial in range(maxIter):
        # reference equalizer (regularized MMSE)
        heq = _tdecqMMSEtaps(symbRx[valid], symbTx[valid], nTaps, nTrial * sigmaStep)
        Ceq = _tdecqNoiseEnhancement(heq, Rs, hBT, SpS * Rs)

        # equalized eye, normalized to zero mean and unit standard deviation
        Y = _tdecqEqualize(X, heq)
        scale = np.std(Y)
        Y = (Y - np.mean(Y)) / scale
        center = int(round(_tdecqTimeCenter(Y, symbTx, labels)))

        # best time center (within -/+ 0.05 UI), worst of the two histogram positions
        TDECQ = np.zeros((len(shifts), 2))
        for indShift, shift in enumerate(shifts):
            for indSide, side in enumerate([-halfSpacing, halfSpacing]):
                eye = _tdecqEyeSamples(Y, center + shift + side + window)[valid]
                TDECQ[indShift, indSide] = _tdecqEyeClosure(
                    eye,
                    labels[valid],
                    OMAouter / scale,
                    Ceq,
                    Qt,
                    targetSER,
                    bins,
                    histRange,
                    sigmaMin,
                    sigmaMax,
                )
        TDECQtrial = np.min(np.max(TDECQ, axis=1))

        if printResults:
            print(f"iter {nTrial}: Ceq = {10*np.log10(Ceq):.3f} dB, TDECQ = {TDECQtrial:.3f} dB")

        # trials with an unattainable target SER (TDECQ = inf) are kept only if no trial
        # attains it
        if TDECQtrial < TDECQbest or heqBest is None:
            TDECQbest, heqBest, CeqBest, centerBest = TDECQtrial, heq, 10 * np.log10(Ceq), center
        elif np.isfinite(TDECQbest) and TDECQtrial - TDECQbest > 0.25:
            break

    if np.isinf(TDECQbest):
        logg.warning(
            "calcTDECQ: the target SER cannot be attained (the error floor of the "
            "equalized eye without noise exceeds the target SER, or the outer OMA is not "
            "positive): TDECQ = inf."
        )
    if printResults:
        print(f"TDECQ = {TDECQbest:.2f} dB, Ceq = {CeqBest:.2f} dB")

    # equalized waveform (SpS samples per symbol), aligned with the Tx reference:
    # the center of the UI of symbol k is moved to sample txPhase + k*SpS
    sigRxEQ = sum(
        h * np.roll(sigIn, -(nTaps // 2 - i) * SpS) for i, h in enumerate(heqBest)
    )
    delay = (lag + centerBest / SpSeye - 1) * SpS - txPhase
    sigRxEQ = np.roll(sigRxEQ, -int(round(delay)))
    sigRxEQ = (sigRxEQ - np.mean(sigRxEQ)) / np.std(sigRxEQ)

    return TDECQbest, heqBest, CeqBest, sigRxEQ


# previous names, kept for backward compatibility
GN_Model_NyquistWDM = GNmodelNyquistWDM
ASE_NyquistWDM = aseNyquistWDM
GNmodel_OSNR = GNmodelOSNR
