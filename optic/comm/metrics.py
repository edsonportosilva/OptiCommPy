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
   calcTDECQ                -- Calculate the TDECQ (transmitter and dispersion eye closure quaternary) of a 4-PAM signal
   calcMetrics              -- Calculate the performance metrics of the received symbols and their theoretical references
"""

"""Metrics for signal and performance characterization."""
import logging as logg
import math

import numpy as np
import scipy.constants as const
from numba import njit, prange
from prettytable import PrettyTable
from scipy import signal
from scipy.integrate import dblquad, quad
from scipy.linalg import toeplitz
from scipy.special import erfc, erfcinv

from optic.comm.modulation import (
    demodulateGray,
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
    toColumns,
)
from optic.models.fiberGNmodels import aseNyquistWDM
from optic.utils import ber2Qfactor, dB2lin, dBm2W, lin2dB, llr2bitProb, parameters

# metrics calculated by calcMetrics: label and format of the values
METRICS_TABLE = {
    "SNR": ("SNR [dB]", ".2f"),
    "EbN0": ("Eb/N0 [dB]", ".2f"),
    "EVM": ("EVM [%]", ".2f"),
    "BER": ("BER", ".2e"),
    "SER": ("SER", ".2e"),
    "Q": ("Q-factor [dB]", ".2f"),
    "MI": ("MI [bits/symbol]", ".3f"),
    "GMI": ("GMI [bits/symbol]", ".3f"),
    "NGMI": ("NGMI", ".3f"),
}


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
    This function calculates the bit error rate (BER) and Q-factor for an optical communication
    system using on-off keying (OOK) modulation. The received signal intensity `Irx` and an
    optional transmitted bit sequence `bitsTx` are required. If `bitsTx` is not provided, a
    random bit sequence is generated using the specified `seed`.

    The following statistics are calculated for the received signal:
    - :math:`I_1`: The average value of the signal when the transmitted bit is 1.
    - :math:`I_0`: The average value of the signal when the transmitted bit is 0.
    - :math:`\sigma_1`: The standard deviation of the signal when the transmitted bit is 1.
    - :math:`\sigma_0`: The standard deviation of the signal when the transmitted bit is 0.

    The optimal decision threshold `Id` and the Q-factor are calculated based on the signal statistics.

    The function then applies the optimal decision rule to estimate the received bit sequence
    `bitsRx`. The BER is calculated by comparing `bitsRx` to `bitsTx`.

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


def _modesSNR(rx, tx):
    r"""
    Estimate the SNR of the received symbols of each mode, without the bias caused by their normalization.

    Parameters
    ----------
    rx, tx : np.array
        Received and transmitted symbols (see :func:`optic.dsp.core.toColumns` for the accepted
        shapes).

    Returns
    -------
    np.array
        Signal-to-noise ratio of each mode in dB. It is infinite without noise.

    Notes
    -----
    For the model :math:`y[k] = h\,x[k] + n[k]`, the gain is given by the least squares method, and
    the noise is what remains of the received symbols:

    .. math::
        \hat{h} = \frac{\sum_k x^*[k]\,y[k]}{\sum_k |x[k]|^2}, \qquad
        \widehat{\mathrm{SNR}} = \frac{\sum_k |\hat{h}\,x[k]|^2}{\sum_k |y[k] - \hat{h}\,x[k]|^2}. \tag{1}

    The estimate does not depend on a constant gain or phase rotation of the received symbols. The
    symbols should not be normalized to unit power and compared directly with the transmitted ones:
    the power of the received symbols includes the noise, so that the normalization makes the signal
    smaller than its reference, and part of the noise is canceled by this difference. In this case,
    the signal-to-noise ratio (SNR) would be overestimated, e.g. by 0.3 dB for an SNR of 10 dB
    and by 0.7 dB for 6 dB.
    """
    rx, tx = toColumns(rx), toColumns(tx)

    # least squares estimate of the gain of each mode, Eq. (1)
    gain = np.sum(np.conj(tx) * rx, axis=0) / np.sum(np.abs(tx) ** 2, axis=0)
    signalRx = gain * tx
    signalPow = np.mean(np.abs(signalRx) ** 2, axis=0)
    noisePow = np.mean(np.abs(rx - signalRx) ** 2, axis=0)

    with np.errstate(divide="ignore"):  # infinite SNR without noise
        return lin2dB(signalPow / noisePow)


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
        Estimated SNR from the received constellation, in dB.

    Notes
    -----
    The signal-to-noise ratio (SNR) is estimated for the model :math:`y[k] = h\,x[k] + n[k]`, where
    :math:`x[k]` are the transmitted and :math:`y[k]` the received symbols, and the complex gain
    :math:`h` is estimated by the least squares method,

    .. math::
        \hat{h} = \frac{\sum_k x^*[k]\,y[k]}{\sum_k |x[k]|^2}, \qquad
        \widehat{\mathrm{SNR}} = \frac{\sum_k |\hat{h}\,x[k]|^2}{\sum_k |y[k] - \hat{h}\,x[k]|^2}. \tag{1}

    Hence, the SNR does not depend on a constant scaling or phase rotation of the received symbols.

    Before the error counting, the received symbols are aligned with the transmitted ones: for
    quadrature amplitude modulation (QAM) and phase shift keying (PSK), a constant complex gain
    :math:`\frac{1}{N}\sum_k x[k]/y[k]` compensates a residual amplitude scaling and phase
    rotation, and both sequences are normalized to unit power.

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
    SNR = _modesSNR(rx, tx)
    rx, tx = alignSymbols(rx, tx, constType)

    nModes = tx.shape[1]  # number of signal modes
    BER = np.zeros(nModes)
    SER = np.zeros(nModes)

    for k in range(nModes):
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
    loss of accuracy at low signal-to-noise ratio (SNR). Positive LLRs favor the bit value 0.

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

    The extrinsic log-likelihood ratio (LLR) of the :math:`i`-th bit uses the a priori
    information of all the other bits of the symbol, but not its own,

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


def _alignedWithNoise(rx, tx, constType):
    r"""
    Align the received with the transmitted symbols, for which the noise is purely additive.

    Parameters
    ----------
    rx, tx : np.array
        Received and transmitted symbols.
    constType : string
        Modulation type.

    Returns
    -------
    rx, tx : np.array
        Aligned symbols, with shape (nSymbols, nModes). The transmitted symbols have unit power in
        each mode, and the received ones follow the model :math:`y[k] = x[k] + n[k]`.
    noiseVar : np.array
        Variance of the noise of each mode.

    Notes
    -----
    The function :func:`optic.dsp.core.alignSymbols` normalizes the received symbols, including the
    noise, to unit power. Hence, the transmitted symbols appear in them with a gain
    :math:`h = 1/\sqrt{1 + 1/\mathrm{SNR}} < 1`, which is not negligible for low signal-to-noise
    ratio (SNR), e.g. 0.93 for 8 dB. As the information rates are calculated with the additive
    white Gaussian noise (AWGN) channel model, for which :math:`h = 1`, they would be
    underestimated. The gain is estimated by the least squares method and removed.
    """
    rx, tx = alignSymbols(rx, tx, constType)
    gain = np.abs(np.mean(np.conj(tx) * rx, axis=0)) / np.mean(np.abs(tx) ** 2, axis=0)
    rx = rx / gain

    return rx, tx, np.var(rx - tx, axis=0)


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
        Normalized generalized mutual information.

    Notes
    -----
    The generalized mutual information (GMI) is an achievable rate, in bits per
    symbol, for systems with bit-wise decoding, where a binary forward error correction (FEC)
    decoder processes the bit log-likelihood ratios (LLRs) independently. For a constellation
    with :math:`m = \log_2 M` bits per symbol, it is estimated from :math:`N` transmitted
    symbols as

    .. math::
        \mathrm{GMI} \approx H(X) - \sum_{i=1}^{m}\frac{1}{N}\sum_{k=1}^{N}
        \log_2\left(1 + e^{(2b_{k,i} - 1)\Lambda_{k,i}}\right), \tag{1}

    where :math:`H(X) = -\sum_x p(x)\log_2 p(x)` is the entropy of the transmitted
    symbols, :math:`b_{k,i}` is the :math:`i`-th bit of the :math:`k`-th symbol and
    :math:`\Lambda_{k,i}` is its LLR (see :func:`calcLLR`), computed assuming an
    additive white Gaussian noise (AWGN) channel whose noise variance is estimated from the
    data. Each term of the inner sum is equal to :math:`-\log_2 P(b_{k,i} \mid y_k)`, the
    information that is still missing about the transmitted bit after the observation of
    :math:`y_k`. The normalized GMI (NGMI) is [2]

    .. math::
        \mathrm{NGMI} = 1 - \frac{H(X) - \mathrm{GMI}}{\log_2 M}, \tag{2}

    i.e. one minus the average information that is missing per bit. It is the highest rate of an
    ideal binary code that corrects all the errors, so it can be compared directly with the code
    rate :math:`R`, and is commonly used as a threshold for soft-decision FEC decoders. This is
    valid for uniform symbols and for the ones with probabilistic amplitude shaping (PAS), where
    the condition :math:`\mathrm{NGMI} \geq R` is equivalent to
    :math:`H(X) - (1 - R)\log_2 M \leq \mathrm{GMI}`.

    For uniform symbols, :math:`H(X) = \log_2 M` and Eq. (2) is reduced to
    :math:`\mathrm{GMI}/\log_2 M`. With shaping, it is different from :math:`\mathrm{GMI}/H(X)`,
    which is not comparable to the code rate. For example, with 64-QAM, :math:`H(X) = 4.82` and
    :math:`\mathrm{GMI} = 4.26` bits per symbol, the NGMI is :math:`1 - 0.56/6 = 0.907`.

    References
    ----------
    [1] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.

    [2] J. Cho and P. J. Winzer, "Probabilistic Constellation Shaping for Optical Fiber Communications," Journal of Lightwave Technology, vol. 37, no. 6, pp. 1590-1607, 2019, doi: 10.1109/JLT.2019.2898855.

    """
    constSymb, px, Es = unitPowerConst(M, constType, px)
    b = int(np.log2(M))

    # if bitMap is not provided, consider Gray mapping
    if bitMap is None:
        bitMap = grayBitMap(M)

    rx, tx, noiseVar = _alignedWithNoise(rx, tx, constType)

    nModes = tx.shape[1]  # number of signal modes
    GMI = np.zeros(nModes)

    # calcLLR assumes complex noise, with half of the variance in each dimension
    if constType in ["pam", "ook"]:
        noiseVar = 2 * noiseVar

    # Calculate source entropy (symbols with zero probability do not contribute)
    H = -np.sum(px[px > 0] * np.log2(px[px > 0]))

    for k in range(nModes):
        # demodulate transmitted symbol sequence
        btx = demodulateGray(np.sqrt(Es) * tx[:, k], M, constType)

        # soft demodulation of the received symbols
        LLRs = calcLLR(rx[:, k], noiseVar[k], constSymb, bitMap, px)

        # LLR clipping
        LLRs[LLRs == np.inf] = 500
        LLRs[LLRs == -np.inf] = -500

        # information missing about each bit position, Eq. (1)
        missingInfo = np.log2(1 + np.exp((2 * btx - 1) * LLRs)).reshape(-1, b)
        GMI[k] = H - np.sum(np.mean(missingInfo, axis=0))

    return GMI, 1 - (H - GMI) / b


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
    estimated by assuming an additive white Gaussian noise (AWGN) channel with this noise variance,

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
    rx, tx, noiseVar = _alignedWithNoise(rx, tx, constType)

    nModes = tx.shape[1]  # number of signal modes
    MI = np.zeros(nModes)

    for k in range(nModes):
        MI[k] = calcMI(rx[:, k], tx[:, k], noiseVar[k], constSymb, px)

    return MI


@njit(parallel=True, cache=True)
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

    The channel transition probability is that of the additive white Gaussian noise (AWGN)
    channel with noise variance :math:`\sigma^2`, i.e.
    :math:`p(y \mid x) \propto \exp\left(-|y-x|^2/\sigma^2\right)` for complex symbols and
    :math:`p(y \mid x) \propto \exp\left[-(y-x)^2/(2\sigma^2)\right]` for real symbols (the
    normalization constants cancel out in Eq. (2)). The argument of the logarithm is the
    probability :math:`p(x_k \mid y_k)`, which is never larger than one, so that
    :math:`I(X;Y) \le H(X)`. For this, :math:`x_k` has to be exactly one of the symbols of
    :math:`\mathcal{X}`. Hence, the symbol of ``constSymb`` closest to ``tx[k]`` is used, since
    the normalization of the transmitted symbols makes them slightly different. When the actual
    channel is not AWGN, the result is a lower bound on the mutual information of the channel,
    achievable by a receiver designed for the AWGN channel.

    The terms of the sum in Eq. (2) are calculated in parallel.
    """
    N = len(rx)
    HXgY = 0.0

    # Unconditional Entropy H(X)
    HX = np.sum(-pX * np.log2(np.maximum(pX, 1e-50)))

    # Dimensionality Toggle: Adjust variance scale based on data type
    isReal = not (np.iscomplexobj(rx) or np.iscomplexobj(constSymb))
    varScale = 2.0 * sigma2 if isReal else sigma2

    # Indexes of the actually transmitted symbols. They are found before the parallel loop, since
    # some versions of Numba fail to compile it if it includes the search
    indTx = minEuclid(tx, constSymb)

    for k in prange(N):
        # squared distance to the transmitted symbol
        distTx = squaredDistance(rx[k], constSymb[indTx[k]])

        # sum_x( p(Y|X=x)*p(X=x) ) / ( p(Y|X)*p(X) ) = 1/p(X|Y) for the transmitted symbol.
        # The exponents are relative to the one of p(Y|X), which prevents a division 0/0
        total = 0.0
        for m in range(len(constSymb)):
            dist = squaredDistance(rx[k], constSymb[m])
            total += np.exp((distTx - dist) / varScale) * pX[m]

        # H(X|Y) accumulation: -log2( p(X|Y) ) >= 0
        HXgY += np.log2(total / pX[indTx[k]])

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
    additive white Gaussian noise (AWGN) channels.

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
    constant complex gain alignment for quadrature amplitude modulation (QAM) and phase shift
    keying (PSK)); otherwise, the references are the closest constellation points (data-aided or
    decision-directed EVM). The rms EVM in percent is :math:`100\sqrt{\mathrm{EVM}^2}`, and, for
    an additive white Gaussian noise (AWGN) channel with data-aided references,
    :math:`\mathrm{EVM}^2 \approx 1/\mathrm{SNR}`.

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
    All expressions are exact for every signal-to-noise ratio (SNR) and assume constellations
    labeled with the binary reflected Gray code, as generated by
    :func:`optic.comm.modulation.grayMapping`. Quadrature amplitude modulation (QAM)
    constellations must be square.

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

    - M-ary phase shift keying (M-PSK), with :math:`E_s/N_0 = kE_b/N_0` and the probability that
      the phase error :math:`\phi` exceeds :math:`\psi \in [0, \pi]` [3]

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

    - M-level pulse amplitude modulation (M-PAM), with
      :math:`x = \sqrt{\frac{6k}{M^2-1}\frac{E_b}{N_0}}` [2]:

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
    return _theoryErrorProb(M, EbN0, constType)[1]


def _theoryErrorProb(M, EbN0, constType):
    """
    Theoretical symbol and bit error probabilities for PAM/QAM/PSK in AWGN channel.

    Parameters
    ----------
    M, EbN0, constType
        See :func:`theoryBER`.

    Returns
    -------
    Ps, Pb : scalar or np.array
        Symbol and bit error probabilities, given by the equations of :func:`theoryBER`, with
        the same shape as `EbN0`, or None if the constellation is not supported.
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
        return None, None

    return Ps.reshape(EbN0lin.shape)[()], Pb.reshape(EbN0lin.shape)[()]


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

    where, for the additive white Gaussian noise (AWGN) channel with noise variance
    :math:`\sigma^2` per real dimension,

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

    where :math:`\sigma^2` is the noise variance per real dimension (for pulse amplitude
    modulation (PAM), a real-valued Gaussian with :math:`\sigma^2 = 1/\mathrm{SNR}` is used).
    The integral in Eq. (1) is evaluated numerically. The integral is the same for the
    constellation points that are mapped to each other by a rotation or a reflection that
    preserves the constellation and the probabilities of its symbols. Hence, it may be computed
    once for each group of such points (``symmetry=True``, see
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

    # symbols with zero probability do not contribute
    MI = -np.sum(pX[pX > 0] * np.log2(pX[pX > 0]))

    for group in groups:
        if pX[group[0]] == 0:
            continue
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
    The generalized mutual information (GMI) of a bit-interleaved coded modulation (BICM)
    system with :math:`m = \log_2 M` bits per symbol is the entropy of the transmitted
    symbols minus the information that is missing about each bit :math:`B_i` after the
    observation of the channel output,

    .. math::
        \mathrm{GMI} = H(X) - \sum_{i=1}^{m} H(B_i \mid Y), \qquad
        H(X) = -\sum_{x \in \mathcal{X}} p(x)\log_2 p(x), \tag{1}

    as in :func:`monteCarloGMI`. If the bits of the symbols are independent, e.g. for
    equiprobable symbols, :math:`H(X) = \sum_i H(B_i)`, and the GMI is the sum of the mutual
    informations :math:`I(B_i; Y)` of the bits. With probabilistic shaping, the bits are in
    general dependent and :math:`H(X) < \sum_i H(B_i)`, so that this sum would exceed the
    achievable rate. The channel law of each bit is the mixture of the additive white Gaussian
    noise (AWGN) transition probabilities of the constellation points that carry it,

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

    # source entropy H(X)
    GMI = -np.sum(pX[pX > 0] * np.log2(pX[pX > 0]))

    # Iterate over each parallel bit channel
    for i in range(int(np.log2(M))):
        # Conditional entropy H(B_i | Y) via numerical integration
        if is1D:
            args = (constSymb.real, bitMap, pX, i, sigma)
            HbgY = quad(condEntropyBit1D, -lim, lim, args=args, epsabs=tol)[0]
        else:
            args = (constSymb, bitMap, pX, i, sigma)
            HbgY = dblquad(
                condEntropyBit2D, -lim, lim, -lim, lim, args=args, epsabs=tol
            )[0]

        # information missing about the bit, Eq. (1)
        GMI -= HbgY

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


def calcLinOSNR(Ptx, param=None):
    r"""
    Calculate the OSNR evolution in a multi-span fiber transmission system.

    Parameters
    ----------
    Ptx : scalar
        Launch power per channel [dBm].
    param : optic.utils.parameters object, optional
        Parameters of the link, with the same names of :func:`optic.models.fiberGNmodels.GNmodelOSNR`:

        - param.Ltotal : total link length [km][default: 800 km]
        - param.Lspan : span length [km][default: 50 km]
        - param.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.NF : amplifier noise figure [dB][default: 4.5 dB]
        - param.Fc : central optical frequency [Hz][default: 193.1e12 Hz]
        - param.Bref : reference bandwidth of the OSNR [Hz][default: 12.5e9 Hz]
        - param.OSNRstart : OSNR at the input of the link [dB][default: np.inf, noiseless input]
        - param.lossIn : extra loss before each EDFA [dB][default: 0 dB]
        - param.lossOut : extra loss after each EDFA [dB][default: 0 dB]

    Returns
    -------
    OSNR : np.array
        OSNR values in dB at the input of the link and after each span (:math:`N_s + 1` values,
        with :math:`N_s = \lfloor L_{total}/L_s\rfloor`).

    Notes
    -----
    In a chain of :math:`N_s` fiber spans of length :math:`L_s`, each one followed by
    an erbium-doped fiber amplifier (EDFA) whose gain :math:`G = \alpha L_s` (in dB) compensates
    the span loss, the signal power at the output of each amplifier is equal to the launch power
    :math:`P_{in}`, whereas the amplified spontaneous emission (ASE) noise accumulates. Each
    amplifier adds the ASE noise power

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
    optical signal-to-noise ratio (OSNR). Hence, :math:`P_{n,k} = P_{n,0} + kP_{ASE}` and the
    OSNR after the :math:`k`-th span is

    .. math::
        \mathrm{OSNR}_k = \frac{P_{in}}{P_{n,0} + kP_{ASE}}. \tag{3}

    Extra losses before (:math:`L_{in}`) and after (:math:`L_{out}`) each amplifier
    are compensated by the amplifiers, i.e. :math:`G = \alpha L_s + L_{in} + L_{out}`
    (in dB), so that (3) holds with :math:`P_{ASE}` attenuated by :math:`L_{out}`. The
    ASE noise power is calculated with :func:`optic.models.fiberGNmodels.aseNyquistWDM`.

    For a negligible input noise, the OSNR decreases by 3 dB each time the number of
    spans doubles.

    Examples
    --------
    OSNR at the input of a link with 4 spans of 80 km, and after each one of them:

    >>> param = parameters()
    >>> param.Ltotal, param.Lspan, param.OSNRstart = 320, 80, 35
    >>> np.round(calcLinOSNR(0, param), 1)
    array([35. , 33.1, 31.7, 30.7, 29.9])

    References
    ----------
    [1] J. G. Proakis; M. Salehi, Communication Systems Engineering, 2nd Edition. Pearson, 2002.

    [2] R. -J. Essiambre, et al, "Capacity Limits of Optical Fiber Networks,"  Journal of Lightwave Technology, vol. 28, no. 4, p. 662-701, 2010, doi: 10.1109/JLT.2009.2039464.

    [3] R. Schober, P. Bayvel, e F. D. Pasquale, “Analytical model for the calculation of the optical signal-to-noise ratio (SNR) of WDM EDFA chains”, Optical and Quantum Electronics, vol. 31, no 3, p. 237–241. 1999, doi: 10.1023/A:1006948826091.

    """
    if param is None:
        param = parameters()

    # check input parameters
    Ltotal = getattr(param, "Ltotal", 800)
    Ls = getattr(param, "Lspan", 50)
    OSNRstart = getattr(param, "OSNRstart", np.inf)
    lossOut = getattr(param, "lossOut", 0)

    # number of spans (the tolerance avoids the loss of a span due to rounding errors)
    Ns = int(np.floor(Ltotal / Ls + 1e-9))

    Psig = dBm2W(Ptx)
    PnoiseIn = Psig / dB2lin(OSNRstart)  # noise at the input of the link

    # ASE noise accumulated after each span, referred to the input of the fiber
    paramSpan = param.copy()
    paramSpan.Ltotal = paramSpan.Lspan = Ls  # link with a single span
    Pase = np.arange(1, Ns + 1) * aseNyquistWDM(paramSpan) / dB2lin(lossOut)

    OSNR = np.zeros(Ns + 1)
    OSNR[0] = OSNRstart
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
    The noise power spectral density (PSD) :math:`N_0` is assumed constant and the noise power
    within the channel is subtracted from the measured power :math:`P`,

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
    :math:`C_{eq}` is the ratio between the root mean square (RMS) noise at the output of the
    equalizer and the RMS noise at the output of the receiver filter alone (white noise at the
    input of the reference receiver),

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
    and :math:`P_0` are the mean levels of the central 2 unit intervals (UI) of the runs of (at
    least) 7 consecutive symbols of the highest level and 6 of the lowest level. The central 2
    UI of a run of :math:`n` symbols starting at the UI :math:`a` is the interval
    :math:`[a + n/2 - 1, a + n/2 + 1)` (e.g. [2.5, 4.5) UI for a run of 7 symbols), and the
    waveform is integrated over it, with fractional weights for the samples at its edges. As
    done by measurement equipment, the longest runs available are used when the pattern does not
    contain such runs (for runs of a single symbol, the window is reduced to the UI of the
    symbol).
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
    optimized in the minimum mean square error (MMSE) sense. Since the equalizer is T-spaced,
    the filtered signal is interpolated only once (band-limited fast Fourier transform (FFT)
    interpolation) to `SpSeye` phases per symbol, and each equalizer setting is applied directly
    to every phase of the eye. The time center of the eye is placed half a unit interval (UI)
    before the mean crossing time of the averaged 0-to-3 and 3-to-0 transitions, and the
    vertical histograms are taken in windows of `histWindow` UI (0.04 UI by default) centered at
    -/+ 0.05 UI around it. The time center is varied by -/+ 0.05 UI (in steps of 1/`SpSeye` UI)
    to find the position that minimizes the transmitter and dispersion eye closure quaternary
    (TDECQ). For each instant, the histograms of the four levels are used to find the standard
    deviation :math:`\sigma_G` of the Gaussian noise that, added at the input of the receiver,
    yields the target symbol error rate (SER) (found by bisection on :math:`\log\sigma_G`),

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


def _bitsPerNoiseDim(M, constType):
    r"""
    Ratio between the SNR and :math:`E_b/N_0`.

    The noise power of complex symbols is :math:`N_0`, so that
    :math:`\mathrm{SNR} = \log_2(M) E_b/N_0`. In real symbols ('pam' and 'ook'), it is
    :math:`N_0/2`, and the ratio is two times larger.
    """
    return np.log2(M) * (2 if constType in ["pam", "ook"] else 1)


def _theoryInfoRate(theoryRate, M, constType, SNR, px):
    r"""
    Theoretical MI or GMI, using the separability of square QAM to reduce the calculation time.

    Parameters
    ----------
    theoryRate : callable
        Function that calculates the rate: :func:`theoryMI` or :func:`theoryGMI`.
    M, constType, SNR
        See :func:`theoryMI`.
    px : np.array
        Probabilities of the symbols.

    Returns
    -------
    float
        Theoretical rate in bits per symbol.

    Notes
    -----
    A square M-ary quadrature amplitude modulation (M-QAM) with equiprobable symbols and Gray
    mapping is the product of two independent :math:`\sqrt{M}`-level pulse amplitude modulation
    (PAM) signals with the same signal-to-noise ratio (SNR). Hence, its mutual information (MI)
    and generalized mutual information (GMI) are two times the ones of the PAM, which only
    require integrals over one dimension.
    """
    SNR = min(SNR, 60)  # the rates are already saturated, and the integrands are too narrow above it
    L = int(np.round(np.sqrt(M)))

    if constType == "qam" and M > 2 and L**2 == M and np.allclose(px, 1 / M):
        return 2 * theoryRate(L, "pam", SNR, tol=1e-4)

    return theoryRate(M, constType, SNR, pX=px)


def _theoryMetrics(names, M, constType, SNR, px):
    r"""
    Theoretical values of the metrics of :func:`calcMetrics` for the AWGN channel.

    Parameters
    ----------
    names : list of str
        Names of the metrics (keys of `METRICS_TABLE`).
    M : int
        Modulation order.
    constType : str
        Modulation type.
    SNR : float
        Signal-to-noise ratio in dB.
    px : np.array
        Probabilities of the symbols.

    Returns
    -------
    dict
        Theoretical value of each metric. The ones without a theoretical expression are not included.
    """
    theory = {}
    entropy = -np.sum(px[px > 0] * np.log2(px[px > 0]))

    if "EVM" in names:
        theory["EVM"] = 100 / np.sqrt(dB2lin(SNR))

    if {"BER", "SER", "Q"} & set(names) and np.allclose(px, 1 / M):
        EbN0 = SNR - lin2dB(_bitsPerNoiseDim(M, constType))
        if constType == "ook":
            # half of the power of the OOK is in its mean value, which does not carry information
            theory["SER"], theory["BER"] = _theoryErrorProb(2, EbN0 - lin2dB(2), "pam")
        elif constType in ["qam", "psk", "pam"]:
            theory["SER"], theory["BER"] = _theoryErrorProb(M, EbN0, constType)

        if "BER" in theory:
            theory["Q"] = ber2Qfactor(theory["BER"])

    if "MI" in names:
        theory["MI"] = _theoryInfoRate(theoryMI, M, constType, SNR, px)

    if {"GMI", "NGMI"} & set(names):
        theory["GMI"] = _theoryInfoRate(theoryGMI, M, constType, SNR, px)
        theory["NGMI"] = 1 - (entropy - theory["GMI"]) / np.log2(M)

    return theory


def _measuredMetrics(names, rx, tx, M, constType, px):
    """
    Metrics of :func:`calcMetrics` calculated from the received symbols.

    Parameters
    ----------
    names : list of str
        Names of the metrics (keys of `METRICS_TABLE`). Only the required ones are calculated.
    rx, tx : np.array
        Received and transmitted symbols, with shape (nSymbols, nModes).
    M, constType, px
        See :func:`fastBERcalc`.

    Returns
    -------
    dict
        Array with the values of each metric for all the modes. The SNR is always included.
    """
    names = set(names)
    SNR = _modesSNR(rx, tx)
    values = {"SNR": SNR, "EbN0": SNR - lin2dB(_bitsPerNoiseDim(M, constType))}

    if "EVM" in names:
        values["EVM"] = 100 * np.sqrt(calcEVM(rx, M, constType, tx))

    if {"BER", "SER", "Q"} & names:
        with np.errstate(divide="ignore"):
            values["BER"], values["SER"], _ = fastBERcalc(rx, tx, M, constType, px)
            values["Q"] = ber2Qfactor(values["BER"])

    # the noise variance cannot be zero in the calculation of the information rates. In the modes
    # without noise, except for rounding errors, they are equal to the entropy of the symbols
    entropy = -np.sum(px[px > 0] * np.log2(px[px > 0]))
    noisy = SNR < 150

    if "MI" in names:
        values["MI"] = np.full(len(SNR), entropy)
        if np.any(noisy):
            values["MI"][noisy] = monteCarloMI(rx[:, noisy], tx[:, noisy], M, constType, px)

    if {"GMI", "NGMI"} & names:
        values["GMI"] = np.full(len(SNR), entropy)
        if np.any(noisy):
            values["GMI"][noisy] = monteCarloGMI(rx[:, noisy], tx[:, noisy], M, constType, px)[0]
        values["NGMI"] = 1 - (entropy - values["GMI"]) / np.log2(M)

    return values


def _formatMetric(name, value, nSymbols=None, M=None):
    """
    Text of the value of a metric in the table of :func:`calcMetrics`.

    Parameters
    ----------
    name : str
        Name of the metric (key of `METRICS_TABLE`).
    value : float or None
        Value of the metric. If it is None or not a number, the text is "-".
    nSymbols, M : int, optional
        Number of received symbols and modulation order, for the metrics obtained by counting
        errors. Without errors, the BER and the SER are 0, and the text of the Q-factor is the
        limit given by a single error.

    Returns
    -------
    str
        Formatted value.

    Examples
    --------
    >>> _formatMetric("BER", 1.234e-3), _formatMetric("SER", 0.0, nSymbols=1000, M=4)
    ('1.23e-03', '0')
    """
    if value is None or np.isnan(value):
        return "-"

    fmt = METRICS_TABLE[name][1]

    if nSymbols is not None:
        if name in ["BER", "SER"] and value == 0:  # no errors
            return "0"
        if name == "Q" and value == np.inf:
            minBER = 1 / (nSymbols * np.log2(M))  # BER of a single error
            return f"> {ber2Qfactor(minBER):{fmt}}"

    return f"{value:{fmt}}"


def calcMetrics(symbRx, symbTx, param):
    r"""
    Calculate the performance metrics of the received symbols and their theoretical references.

    Parameters
    ----------
    symbRx : np.array
        Received symbols, one column per signal mode.
    symbTx : np.array
        Transmitted symbols synchronized with `symbRx`, with the same shape.
    param : optic.utils.parameters object
        Parameters of the function. The object is not modified.

        - param.M : int. Modulation order. Required.

        - param.constType : str. Modulation type: 'qam', 'psk', 'apsk', 'pam' or 'ook'. [default: 'qam']

        - param.pmf : np.array. Probabilities of the symbols. If None, they are equiprobable. [default: None]

        - param.metrics : str or list of str. Metrics calculated, in the given order. If None, all of them are calculated. [default: None]

          The options are 'SNR', 'EbN0', 'EVM', 'BER', 'SER', 'Q', 'MI', 'GMI' and 'NGMI'.

        - param.theory : bool. Calculate the theoretical references. [default: True]

        - param.printTable : bool. Print a table with the values of the metrics. [default: False]

    Returns
    -------
    results : dict
        Values of the calculated metrics, or None if the inputs are invalid (the error is logged). Each key is the name
        of a metric (e.g. ``results["BER"]``), whose value is an array with one element per mode. If
        ``param.theory = True``, the theoretical references are in the dictionary
        ``results["theory"]``, with the same keys, and are NaN if there is no reference.

    Notes
    -----
    The metrics are the signal-to-noise ratio (SNR), the error vector magnitude (EVM), the bit
    error rate (BER), the symbol error rate (SER), the Q-factor, the mutual information (MI), the
    generalized mutual information (GMI) and the normalized GMI (NGMI).

    The theoretical references are the values of the metrics in an additive white Gaussian noise
    (AWGN) channel with the SNR estimated from the received symbols of each mode. If the
    measured metrics are worse than them, the impairments of the received symbols are not only
    additive Gaussian noise (e.g. residual phase noise, intersymbol interference or nonlinear
    distortions).

    ======== ==================================================== ================================
    Metric   Measured value                                       Theoretical reference
    ======== ==================================================== ================================
    SNR      :func:`fastBERcalc`                                  (none, it is the condition)
    EbN0     SNR per bit                                          (none)
    EVM      rms value, :func:`calcEVM`                           :math:`100/\sqrt{\mathrm{SNR}}`
    BER, SER error counting, :func:`fastBERcalc`                  :func:`theoryBER`
    Q        Q-factor equivalent to the measured BER              from the theoretical BER
    MI       :func:`monteCarloMI`                                 :func:`theoryMI`
    GMI      :func:`monteCarloGMI`                                :func:`theoryGMI`
    NGMI     from the GMI, Eq. (2) of :func:`monteCarloGMI`       from the theoretical GMI
    ======== ==================================================== ================================

    The received symbols are modeled as :math:`y[k] = h\,x[k] + n[k]`, where the gain :math:`h` is
    estimated by the least squares method, and

    .. math::
        \mathrm{SNR} = \frac{|h|^2 E\{|x|^2\}}{E\{|n|^2\}}, \qquad
        \frac{E_b}{N_0} = \frac{\mathrm{SNR}}{d\,\log_2 M}, \tag{1}

    with :math:`d = 1` for complex and :math:`d = 2` for real constellations ('pam' and 'ook'), whose
    noise has a single dimension.

    The reference of the EVM is accurate for moderate and high SNR. For very low SNR (e.g. below
    6 dB), it is higher than the EVM of :func:`calcEVM`, due to the normalization of the symbols.

    There are no theoretical BER, SER and Q-factor for 'apsk' and for constellations with
    probabilistic shaping.

    If there are no errors, the BER and the SER are 0, and the table shows the limit of the
    Q-factor corresponding to a single error, e.g. ``> 12.60``. The BER is only reliable if a significant number of errors is counted (about
    100 for a relative standard deviation of 10%).

    Examples
    --------
    >>> param = parameters()
    >>> param.M = 16
    >>> param.constType = "qam"
    >>> results = calcMetrics(symbRx, symbTx, param)  # all the metrics
    >>> results["BER"], results["theory"]["BER"]  # measured and theoretical values of each mode
    >>> param.metrics = ["BER", "GMI"]
    >>> param.printTable = True
    >>> results = calcMetrics(symbRx, symbTx, param)  # only the selected ones, printed in a table

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. Digital Communications (5th Edition). McGraw-Hill Education, 2008.

    [2] A. Alvarado, T. Fehenberger, B. Chen, e F. M. J. Willems, “Achievable Information Rates for Fiber Optics: Applications and Computations”, Journal of Lightwave Technology, vol. 36, nº 2, p. 424–439, jan. 2018, doi: 10.1109/JLT.2017.2786351.
    """
    M = getattr(param, "M", None)
    constType = getattr(param, "constType", "qam")
    px = getattr(param, "pmf", None)
    names = getattr(param, "metrics", None)
    showTheory = getattr(param, "theory", True)
    printTable = getattr(param, "printTable", False)

    if M is None:
        logg.error("The modulation order param.M is required.")
        return None

    if names is None:
        names = list(METRICS_TABLE)
    elif isinstance(names, str):
        names = [names]

    invalid = [name for name in names if name not in METRICS_TABLE]
    if invalid:
        logg.error(f"Invalid metrics: {invalid}. The options are {list(METRICS_TABLE)}.")
        return None

    rx, tx = toColumns(symbRx), toColumns(symbTx)
    if rx.shape != tx.shape:
        logg.error("The received and the transmitted symbols should have the same shape.")
        return None

    if constType == "ook":
        M = 2
    if constType in ["pam", "ook"]:  # there is no information in the imaginary part
        rx, tx = rx.real, tx.real

    _, px, _ = unitPowerConst(M, constType, px)
    nSymbols, nModes = tx.shape

    measured = _measuredMetrics(names, rx, tx, M, constType, px)
    if showTheory:
        theory = [_theoryMetrics(names, M, constType, SNR, px) for SNR in measured["SNR"]]

    if printTable:
        # table with one line per metric and, for each mode, the measured and the theoretical values
        table = PrettyTable()
        table.title = f"OOK, {nSymbols} symbols" if constType == "ook" else f"{M}-{constType.upper()}, {nSymbols} symbols"
        table.add_column("Metric", [METRICS_TABLE[name][0] for name in names], align="l")

        for k in range(nModes):
            mode = f" (mode {k})" if nModes > 1 else ""
            column = [_formatMetric(name, measured[name][k], nSymbols, M) for name in names]
            table.add_column("Measured" + mode, column, align="r")

            if showTheory:
                column = [_formatMetric(name, theory[k].get(name)) for name in names]
                table.add_column("Theory" + mode, column, align="r")

        print(table)

    results = {name: measured[name] for name in names}

    if showTheory:
        results["theory"] = {
            name: np.array([ref.get(name, np.nan) for ref in theory]) for name in names
        }

    return results
