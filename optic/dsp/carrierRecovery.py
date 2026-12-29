"""
==========================================================================================
DSP algorithms for carrier phase and frequency recovery (:mod:`optic.dsp.carrierRecovery`)
==========================================================================================

.. autosummary::
   :toctree: generated/
   :nosignatures:

   bps                -- Blind phase search (BPS) carrier phase recovery algorithm.
   ddpll              -- Decision-directed phase-locked loop (DD-PLL) carrier phase recovery algorithm.
   ekf                -- Extended Kalman filter (EKF) based on the laser rate equations.
   viterbi            -- Viterbi & Viterbi carrier phase recovery algorithm.
   fourthPowerFOE     -- Frequency offset (FO) estimation and compensation with the 4th-power method.
   cpr                -- General function to call and configure any of the CPR algorithms in this module.
"""

import logging as logg

import numpy as np
from numba import njit, prange
from scipy.fft import fft, next_fast_len

from optic.comm.modulation import grayMapping, minEuclid, rotationalSymmetry
from optic.dsp.core import (
    freqShift,
    mthPower,
    pnorm,
    spectralPeak,
)
from optic.dsp.estimation import estimateLaserModel, estimateNoiseVar
from optic.models.laserDynamics import kalmanLaserModel

try:
    from optic.dsp.coreGPU import checkGPU

    if checkGPU():
        from optic.dsp.carrierRecoveryGPU import bpsGPU
    else:
        pass
except ImportError:
    pass


def cpr(sigIn, param=None, symbTx=None):
    r"""
    Recover the carrier phase (CPR) and, optionally, the frequency offset of the received symbols.

    Parameters
    ----------
    sigIn : complex-valued np.array
        Received constellation symbols.
    param : optic.utils.parameters object, optional
        Configuration parameters [default: None].

        - param.alg : CPR algorithm to be used ['bps', 'bpsGPU', 'ddpll', 'ekf', or 'viterbi'] [default: 'bps'].
        - param.shapingFactor : shaping factor, for probabilistic shaped QAM with MB distribution. [default: 0]
        - param.constType : constellation type ['qam', 'psk', or 'apsk']. [default: 'qam']
        - param.M : constellation order. [default: 4]
        - param.returnPhases : whether to return the estimated phase shifts along with the output signal. [default: False]
        - param.runFOE : whether to run the Mth-power frequency offset estimation and compensation before CPR. [default: True]

        BPS params:

        - param.N : length of the BPS moving average window. [default: 35]
        - param.B : number of BPS test phases. [default: 64]

        DDPLL params:

        - param.tau1 : DDPLL loop filter param. 1. [default: 1/(2*pi*10e6)]
        - param.tau2 : DDPLL loop filter param. 2. [default: 1/(2*pi*10e6)]
        - param.Kv : DDPLL loop filter gain. [default: 0.1]
        - param.Ts : symbol period. [default: 1/32e9]
        - param.pilotInd : indexes of pilot-symbol locations.

        EKF params. The ones of the laser, described in :func:`optic.models.devices.semiconductorLaser`, are the ones of the equivalent laser, i.e., the one that has the combined noise of the transmitter laser and of the local oscillator, assumed to be identical (see :func:`ekf`):

        - param.lw : linewidth of the equivalent laser, i.e., the sum of the ones of the two lasers [Hz]. [default: 500 kHz]
        - param.alpha : linewidth enhancement factor, whose sign is not relevant. If zero, the filter is designed for lasers with Lorentzian lineshape, without amplitude noise. For semiconductor lasers with relaxation oscillations, use the value of the laser, e.g. 3. [default: 0]
        - param.fR : relaxation resonance frequency [Hz], only relevant if alpha is not zero. [default: 1 GHz]
        - param.K : K factor of the laser [s], only relevant if alpha is not zero. With the Euler discretization, it is increased if necessary to have a stable filter. [default: 0.1 ns]
        - param.fCross : crossing frequency of the low-frequency noise, which allows the filter to track variations of the frequency offset [Hz]. [default: 100 kHz]
        - param.foStd : standard deviation of the initial frequency offset [Hz]. [default: 10 MHz]
        - param.SNR : signal-to-noise ratio per symbol [dB]. [default: None, i.e. estimated from the received symbols]
        - param.discretization : discretization of the rate equations ['euler', as in the reference, or 'exact'], only relevant if alpha is not zero. [default: 'euler']
        - param.compAmp : whether to compensate the amplitude noise of the lasers along with the phase noise. The amplitude noise is assumed to be the one given by the rate equations, so there is no effect if alpha is zero. [default: False]
        - param.nTrain : number of symbols at the beginning of `symbTx` used as a training sequence to estimate the equivalent laser and the SNR (see :func:`optic.dsp.estimation.estimateLaserModel`). These symbols are also used as pilots and to estimate the initial phase. If larger than zero, lw, alpha, fR, K and SNR are replaced by the estimated values, and the exact discretization is used. It is recommended to use compAmp, since the estimated SNR does not include the amplitude noise. [default: 0]
        - param.nSemiBlind : number of symbols at the beginning of the signal, including the training sequence, used in the semi-blind estimation of the equivalent laser, e.g. 16384. It is limited to the length of the signal. If it is not larger than nTrain, the semi-blind estimation is not done. Requires nTrain or laserModel. [default: 0]
        - param.laserModel : equivalent laser previously given by :func:`optic.dsp.estimation.estimateLaserModel`, used instead of the estimation from the training sequence. As with nTrain, it replaces lw, alpha, fR, K, SNR and discretization. [default: None]
        - param.returnAmp : whether to return the estimated amplitude along with the output signal. It is equal to one if compAmp is False or if alpha is zero. [default: False]
        - param.Ts : symbol period. [default: 1/32e9]
        - param.pilotInd : indexes of pilot-symbol locations.

        Viterbi params:

        - param.N : length of the moving average window. [default: 35]

    symbTx : complex-valued np.array, optional
        Transmitted symbol sequence, required if nTrain is larger than zero or if pilotInd is
        provided. [default: None]

    Returns
    -------
    sigOut : complex-valued np.array
        Phase-compensated signal, normalized to unit power. If compAmp is True, the amplitude noise
        is also compensated.
    phaseEst : real-valued np.array
        Time-varying estimated phase-shifts [rad]. Only returned if param.returnPhases is
        True.
    ampEst : real-valued np.array
        Time-varying estimated amplitude of the carrier, with an average close to one.
        Only returned, as the last output, if param.returnAmp is True and the EKF is used.

    If the algorithm is unknown, or if the parameters or the training sequence of the EKF are
    invalid, an error is logged and None is returned.

    Notes
    -----
    After the equalization, the received symbols are modeled as

    .. math::
        y[k] = s[k]\,e^{j\left(2\pi\Delta f kT_s + \phi[k]\right)} + n[k], \tag{1}

    where :math:`s` are the transmitted symbols, :math:`\Delta f` is the frequency offset
    between the transmitter laser and the local oscillator, :math:`T_s` is the symbol period,
    :math:`\phi` is the phase noise of the lasers, and :math:`n` is the additive noise. The phase
    noise is a Wiener process for lasers with Lorentzian lineshape. The extended Kalman filter (EKF)
    can also consider the relaxation oscillations of semiconductor lasers and their amplitude noise,
    which multiplies :math:`s[k]` by :math:`1 + \rho[k]` (see :func:`ekf`). The carrier is recovered
    in two steps:

    1. If `runFOE` is True, :math:`\Delta f` is estimated and compensated with
       :func:`fourthPowerFOE`. The signal is raised to the power given by the rotational
       symmetry of the constellation for phase shift keying (PSK) and amplitude-phase shift
       keying (APSK), and to the 4th power otherwise.
    2. The phase :math:`\theta[k]` that compensates :math:`\phi[k]` is estimated with the
       algorithm selected in `alg` (see :func:`bps`, :func:`ddpll`, :func:`ekf` and :func:`viterbi`),
       and the output, normalized to unit power, is

    .. math::
        \hat{s}[k] = y'[k]\,e^{j\theta[k]}, \tag{2}

    where :math:`y'` is the signal after the compensation of the frequency offset. If the
    EKF is used with `compAmp`, :math:`y'[k]` is also divided by the estimated amplitude of the
    carrier, :math:`1 + \hat{\rho}[k]`.

    A constellation with rotational symmetry of order :math:`S` (see
    :func:`optic.comm.modulation.rotationalSymmetry`) is invariant to rotations of
    :math:`2\pi/S`. Thus, blind algorithms estimate the phase with an ambiguity of multiples of
    :math:`2\pi/S`, which has to be removed later, for instance, by comparison with known symbols.
    The :func:`ddpll` and the :func:`ekf` do not have this ambiguity if there are pilot symbols at
    the beginning of the signal, as the training sequence of the EKF. The estimated phase is
    unwrapped assuming that it varies by less than :math:`\pi/S` between symbols, with
    :math:`S = 4` for all the algorithms except the blind phase search (BPS).

    The linewidth :math:`\Delta\nu` that is logged is calculated from the variance of the phase
    increments, :math:`\sigma^2 = 2\pi\Delta\nu T_s`, valid for a Wiener process. With relaxation
    oscillations, it is larger than the linewidth of the equivalent laser.

    **Semi-blind estimation of the equivalent laser**

    A short training sequence gives a poor estimate of the model used by the EKF, and may not
    be enough to detect the relaxation oscillations. If `nSemiBlind` is larger than `nTrain`, the
    data symbols are also used:

    1. The model is estimated from the `nTrain` training symbols, unless `laserModel` is provided.
    2. The first `nSemiBlind` symbols are recovered by the EKF with this model, always with the
       compensation of the amplitude noise, and decided.
    3. The model is estimated again, as if the decided symbols were a training sequence.

    Steps 2 and 3 are done four times, since a better model gives fewer decision errors, and the
    first model can be far from the correct one. For example, with 256 training symbols and
    `nSemiBlind = 16384`, the model is estimated with 64 times more symbols, without additional
    overhead. A cycle slip does not impair the estimation, because the decided symbols are rotated
    along with the phase, but the symbol error rate should not be too high, as the wrong decisions
    act as additional noise.

    References
    ----------
    [1] T. Pfau, S. Hoffmann, e R. Noé, “Hardware-efficient coherent digital receiver concept with feedforward carrier recovery for M-QAM constellations”, Journal of Lightwave Technology, vol. 27, nº 8, p. 989–999, 2009, doi: 10.1109/JLT.2008.2010511.

    [2] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.

    [3] H. Meyer, Digital Communication Receivers: Synchronization, Channel estimation, and Signal Processing, Wiley 1998. Section 5.8 and 5.9.

    [4] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.
    """
    if symbTx is None:
        symbTx = np.zeros(sigIn.shape)
    if param is None:
        param = []

    # check input parameters
    alg = getattr(param, "alg", "bps")
    M = getattr(param, "M", 4)
    constType = getattr(param, "constType", "qam")
    shapingFactor = getattr(param, "shapingFactor", 0)
    B = getattr(param, "B", 64)
    N = getattr(param, "N", 35)
    Kv = getattr(param, "Kv", 0.1)
    tau1 = getattr(param, "tau1", 1 / (2 * np.pi * 10e6))
    tau2 = getattr(param, "tau2", 1 / (2 * np.pi * 10e6))
    Ts = getattr(param, "Ts", 1 / 32e9)
    pilotInd = getattr(param, "pilotInd", np.array([len(sigIn) + 1]))
    runFOE = getattr(param, "runFOE", True)
    returnPhases = getattr(param, "returnPhases", False)
    compAmp = getattr(param, "compAmp", False)
    returnAmp = getattr(param, "returnAmp", False) and alg == "ekf"

    try:
        sigIn.shape[1]
        input1D = False
    except IndexError:
        sigIn = sigIn.reshape(len(sigIn), 1)
        input1D = True

    if symbTx.ndim == 1:
        symbTx = symbTx.reshape(-1, 1)

    # constellation parameters
    constSymb = grayMapping(M, constType)
    px = np.exp(-shapingFactor * np.abs(constSymb) ** 2)
    px = px / np.sum(px)
    constSymb /= np.sqrt(np.sum(np.abs(constSymb) ** 2 * px))

    # order of the phase ambiguity used to unwrap the estimated phases
    constSymmetry = rotationalSymmetry(constSymb)
    symmetry = constSymmetry if alg in {"bps", "bpsGPU"} else 4

    # Mth-power frequency offset estimation/compensation
    if runFOE:
        logg.info(f"Running frequency offset compensation...")
        # lowest power that removes the modulation. Higher ones only amplify the phase
        # noise and reduce the estimation range.
        order = constSymmetry if constType in ["psk", "apsk"] else 4
        sigIn, fo = fourthPowerFOE(sigIn, 1 / Ts, order)
        sigIn = pnorm(sigIn)
        logg.info(f"Estimated frequency offset (MHz): {np.round(fo/1e6, 3)}")

    if alg == "ddpll":
        logg.info(f"Running DDPLL carrier phase recovery...")
        phaseEst = ddpll(sigIn, Ts, Kv, tau1, tau2, constSymb, symbTx, pilotInd)
    elif alg == "ekf":
        logg.info(f"Running EKF carrier phase recovery...")
        ambiguity = 2 * np.pi / constSymmetry
        SNR = getattr(param, "SNR", None)
        nTrain = getattr(param, "nTrain", 0)
        phaseInit = np.zeros(sigIn.shape[1])
        nSemiBlind = min(getattr(param, "nSemiBlind", 0), len(sigIn))
        laserModel = getattr(param, "laserModel", None)

        if nTrain > 0:
            if symbTx.shape[1] != sigIn.shape[1] or nTrain > min(len(symbTx), len(sigIn)):
                logg.error("The training sequence is longer than the signal or than symbTx.")
                return None
            # the training symbols are also used as pilots
            pilotInd = np.union1d(pilotInd, np.arange(nTrain))
            # initial phase, given by the first symbols. The EKF assumes small phase errors,
            # and would not converge if the phase of the signal were close to pi.
            phaseInit = np.angle(np.sum(sigIn[:9] * np.conj(symbTx[:nTrain][:9]), axis=0))
            if laserModel is None:
                laserModel = estimateLaserModel(sigIn[:nTrain], symbTx[:nTrain], Ts)
                if laserModel is None:
                    return None

        if nSemiBlind > nTrain:
            if laserModel is None:
                logg.error("The semi-blind estimation requires nTrain or laserModel.")
                return None

            # recover the symbols with the current model, decide them, and estimate the model
            # again with the decided symbols
            paramData = param.copy()
            paramData.nSemiBlind = 0
            paramData.compAmp = True
            paramData.runFOE = paramData.returnPhases = paramData.returnAmp = False

            for _ in range(4):
                paramData.laserModel = laserModel
                symbRx = cpr(sigIn[:nSemiBlind], paramData, symbTx)
                decided = constSymb[minEuclid(symbRx.ravel(), constSymb)]
                decided = decided.reshape(symbRx.shape)
                decided[:nTrain] = symbTx[:nTrain]
                laserModel = estimateLaserModel(sigIn[:nSemiBlind], decided, Ts)
                if laserModel is None:
                    return None

        if laserModel is None:
            paramLaser = param
        else:
            # use the estimated parameters, instead of the ones of param
            SNR = -10 * np.log10(laserModel.noiseVar)
            paramLaser = param.copy()
            paramLaser.discretization = "exact"
            for name in ("lw", "alpha", "fR", "K"):
                setattr(paramLaser, name, getattr(laserModel, name))
        model = kalmanLaserModel(paramLaser, Ts, ambiguity)
        if model is None:
            return None

        sigNorm, noiseVar = estimateNoiseVar(sigIn, constSymb, px, SNR)

        phaseEst, ampEst = ekf(
            sigNorm * np.exp(-1j * phaseInit),
            *model,
            noiseVar,
            constSymb,
            symbTx,
            pilotInd,
            compAmp,
        )
        phaseEst = phaseEst - phaseInit
        if compAmp:
            sigIn = sigIn / ampEst
    elif alg == "bps":
        logg.info(f"Running BPS carrier phase recovery...")
        phaseEst = bps(sigIn, N // 2, constSymb, B, symmetry)
    elif alg == "bpsGPU":
        try:
            logg.info("Running GPU-based BPS carrier phase recovery...")
            phaseEst = bpsGPU(sigIn, N // 2, constSymb, B, symmetry)
        except NameError:
            logg.warning("GPU unavailable, switching to CPU processing...")
            phaseEst = bps(sigIn, N // 2, constSymb, B, symmetry)
    elif alg == "viterbi":
        logg.info(f"Running Viterbi&Viterbi carrier phase recovery...")
        if constType in ["psk"]:
            phaseEst = viterbi(sigIn, N, M) + np.pi / 4
        else:
            phaseEst = viterbi(sigIn, N)
    else:
        logg.error(
            "Unknown CPR algorithm: %s. Use 'bps', 'bpsGPU', 'ddpll', 'ekf' or 'viterbi'.",
            alg,
        )
        return None
    phaseEst = np.unwrap(symmetry * phaseEst, axis=0) / symmetry

    discard = (
        phaseEst.shape[0] // 4
    )  # discard 1/4 of the symbols at the beginning and end
    varPhase = np.mean(np.var(np.diff(phaseEst[discard:-discard, :], axis=0), axis=0))
    logg.info(f"Estimated linewidth: {varPhase/(2 * np.pi* Ts)/1e3:.3f} kHz")

    sigOut = pnorm(sigIn * np.exp(1j * phaseEst))

    if input1D:
        # If input was 1D, return a 1D array
        sigOut = sigOut.flatten()
        phaseEst = phaseEst.flatten()

    outputs = (sigOut,)
    if returnPhases:
        outputs += (phaseEst,)
    if returnAmp:
        outputs += (ampEst.flatten() if input1D else ampEst,)

    return outputs if len(outputs) > 1 else sigOut


@njit(parallel=True, fastmath=True, cache=True)
def bps(sigIn, N, constSymb, B, symmetry=4):
    r"""
    Blind phase search (BPS) algorithm

    Parameters
    ----------
    sigIn : complex-valued np.array
        Received constellation symbols.
    N : int
        Half of the 2*N+1 average window.
    constSymb : complex-valued np.array
        Complex-valued constellation.
    B : int
        number of test phases.
    symmetry : int, optional
        order of the rotational symmetry of the constellation (see
        :func:`optic.comm.modulation.rotationalSymmetry`). [default: 4]

    Returns
    -------
    phaseEst : real-valued np.array
        Time-varying estimated phase-shifts.

    Notes
    -----
    The blind phase search (BPS) algorithm is a feedforward carrier phase estimator
    that works with any constellation. Due to the rotational symmetry of square quadrature
    amplitude modulation (QAM) constellations, the phase is only identifiable modulo
    :math:`\pi/2`. In general, for a constellation with rotational symmetry of order :math:`k`,
    it is identifiable modulo :math:`2\pi/k`, so :math:`B` test phases are distributed within
    this interval,

    .. math::
        \varphi_b = \frac{b}{B}\,\frac{2\pi}{k}, \qquad b = 0, 1, \ldots, B-1. \tag{1}

    If the test phases covered a larger interval, different ones would be equivalent
    and the estimate would jump randomly between them.

    For each received symbol :math:`y[k]` and test phase, the squared distance
    between the rotated symbol and the closest constellation point is computed,

    .. math::
        d_b[k] = \min_{x \in \mathcal{X}}\left|y[k]e^{j\varphi_b} - x\right|^2. \tag{2}

    To reduce the influence of the noise, the distances are summed over a window of
    :math:`2N+1` consecutive symbols, and the test phase with the smallest sum is
    selected,

    .. math::
        \hat{\varphi}[k] = \arg\min_{\varphi_b} \sum_{n=-N}^{N} d_b[k+n]. \tag{3}

    The phase-corrected symbols are :math:`y[k]e^{j\hat{\varphi}[k]}`. The
    :math:`2\pi/k` ambiguity of the estimates is removed later by phase unwrapping
    (see :func:`cpr`).

    The sum of Eq. (3) is updated recursively, by adding the newest distance of the window and
    subtracting the oldest one. The sequence of each mode is divided into blocks of symbols, which
    are processed in parallel. For this, each block also includes the :math:`N` symbols before and
    after it, required by the windows of its first and last estimates.

    References
    ----------
    [1] T. Pfau, S. Hoffmann, e R. Noé, “Hardware-efficient coherent digital receiver concept with feedforward carrier recovery for M-QAM constellations”, Journal of Lightwave Technology, vol. 27, nº 8, p. 989–999, 2009, doi: 10.1109/JLT.2008.2010511.
    """
    nSymbols, nModes = sigIn.shape
    windowLen = 2 * N + 1

    testPhases = np.arange(0, B) * (2 * np.pi / symmetry) / B  # test phases
    rotations = np.exp(1j * testPhases)

    constReal = constSymb.real.copy()
    constImag = constSymb.imag.copy()

    phaseEst = np.zeros(sigIn.shape, dtype="float")

    zeroPad = np.zeros((N, nModes), dtype="complex")
    x = np.concatenate(
        (zeroPad, sigIn, zeroPad)
    )  # pad start and end of the signal with zeros

    # the blocks are much longer than the 2N symbols shared by consecutive ones
    blockLen = max(2048, 16 * N)
    nBlocks = int(np.ceil(nSymbols / blockLen))

    for ind in prange(nBlocks * nModes):
        indMode, start = ind % nModes, (ind // nModes) * blockLen
        end = min(start + blockLen, nSymbols)

        # circular buffer with the min. distances inside the averaging window
        dmin = np.zeros((windowLen, B), dtype="float")
        sumDmin = np.zeros(B, dtype="float")  # running sum over the window

        for k in range(end - start + 2 * N):
            slot = k % windowLen
            for indPhase in range(B):
                xRot = x[start + k, indMode] * rotations[indPhase]

                # squared distance to the closest constellation symbol
                dminNew = np.inf
                for indSymb in range(constReal.shape[0]):
                    dist = (xRot.real - constReal[indSymb]) ** 2 + (
                        xRot.imag - constImag[indSymb]
                    ) ** 2
                    if dist < dminNew:
                        dminNew = dist

                # replace the oldest distance in the window by the newest one
                sumDmin[indPhase] += dminNew - dmin[slot, indPhase]
                dmin[slot, indPhase] = dminNew

            if k >= 2 * N:
                indRot = np.argmin(sumDmin)
                phaseEst[start + k - 2 * N, indMode] = testPhases[indRot]

    return phaseEst


@njit(parallel=True, fastmath=True, cache=True)
def ddpll(sigIn, Ts, Kv, tau1, tau2, constSymb, symbTx, pilotInd):
    r"""
    Decision-directed Phase-locked Loop (DDPLL) algorithm

    Parameters
    ----------
    sigIn : complex-valued np.array
        Received constellation symbols.
    Ts : float scalar
        Symbol period.
    Kv : float scalar
        Loop filter gain.
    tau1 : float scalar
        Loop filter parameter 1.
    tau2 : float scalar
        Loop filter parameter 2.
    constSymb : complex-valued np.array
        Complex-valued ideal constellation symbols.
    symbTx : complex-valued np.array
        Transmitted symbol sequence.
    pilotInd : int np.array
        Indexes of pilot-symbol locations.

    Returns
    -------
    phaseEst : real-valued np.array
        Time-varying estimated phase-shifts.

    Notes
    -----
    The decision-directed phase-locked loop (DD-PLL) tracks the carrier phase
    symbol by symbol. The received symbol :math:`y[k]` is first corrected by the
    current phase estimate :math:`\hat{\theta}[k]`, and a phase error signal is
    generated by comparing it with the decided symbol :math:`\hat{x}[k]` (or with the
    known pilot symbol, at pilot positions),

    .. math::
        u_d[k] = \mathrm{Im}\left\{y[k]e^{j\hat{\theta}[k]}\,\hat{x}^*[k]\right\}
        \approx |\hat{x}[k]|^2 \sin\left(\theta[k] + \hat{\theta}[k]\right), \tag{1}

    which, for small errors, is proportional to the residual phase error. The error
    signal is smoothed by a second-order (proportional-integral) loop filter,

    .. math::
        u_f[k] = u_f[k-1] + b_1 u_d[k-1] + b_2 u_d[k], \tag{2}

    with :math:`b_{1,2} = \frac{T_s}{2\tau_1}\left[1 \mp
    \cot\left(\frac{T_s}{2\tau_2}\right)\right]`, given by the loop filter
    time constants :math:`\tau_1` and :math:`\tau_2`, and the phase estimate for the next symbol is updated as

    .. math::
        \hat{\theta}[k+1] = \hat{\theta}[k] - K_v u_f[k], \tag{3}

    where :math:`K_v` is the loop gain. The modes are independent and are processed in parallel.

    References
    ----------
    [1] H. Meyer, Digital Communication Receivers: Synchronization, Channel estimation, and Signal Processing, Wiley 1998. Section 5.8 and 5.9.
    """
    nSymbols, nModes = sigIn.shape

    phaseEst = np.zeros((nSymbols, nModes), dtype=np.float64)

    # Loop filter coefficients
    b1 = Ts / (2 * tau1) * (1 - 1 / np.tan(Ts / (2 * tau2)))
    b2 = Ts / (2 * tau1) * (1 + 1 / np.tan(Ts / (2 * tau2)))

    # Boolean mask of pilot-symbol locations (O(1) lookup inside the loop)
    isPilot = np.zeros(nSymbols, dtype=np.bool_)
    for ind in pilotInd:
        if 0 <= ind < nSymbols:
            isPilot[int(ind)] = True

    for indMode in prange(nModes):
        error = 0.0  # output of the phase detector, u_d in Eq. (1)
        errorFilt = 0.0  # output of the loop filter, u_f in Eq. (2)

        for k in range(nSymbols):
            errorPrev = error

            # Remove estimate of phase error from input symbol
            sigOut = sigIn[k, indMode] * np.exp(1j * phaseEst[k, indMode])

            # Slicer (perform hard decision on symbol)
            if isPilot[k]:
                # phase estimation with pilot symbol
                decided = symbTx[k, indMode]
            else:
                # find closest constellation symbol
                decided = constSymb[np.argmin(np.abs(sigOut - constSymb))]

            # Generate phase error signal (also called x_n (Meyer))
            error = np.imag(sigOut * np.conj(decided))

            # Pass phase error signal in Loop Filter (also called e_n (Meyer))
            errorFilt = errorFilt + b1 * errorPrev + b2 * error

            # Estimate the phase error for the next symbol
            if k < nSymbols - 1:
                phaseEst[k + 1, indMode] = phaseEst[k, indMode] - Kv * errorFilt
    return phaseEst


@njit(parallel=True, fastmath=True, cache=True)
def ekf(sigIn, A, Q, P0, noiseVar, constSymb, symbTx, pilotInd, compAmp=False):
    r"""
    Extended Kalman filter (EKF) based on the rate equations of semiconductor lasers

    Parameters
    ----------
    sigIn : complex-valued np.array
        Received constellation symbols, in which the signal has unit power.
    A : real-valued np.array
        State transition matrix of the equivalent laser, with shape (4, 4) (see
        :func:`optic.models.laserDynamics.kalmanLaserModel`).
    Q : real-valued np.array
        Covariance matrix of the process noise, with shape (4, 4).
    P0 : real-valued np.array
        Covariance matrix of the initial state, with shape (4, 4).
    noiseVar : real-valued np.array
        Variance of the complex additive noise of each mode.
    constSymb : complex-valued np.array
        Complex-valued ideal constellation symbols, with unit average power.
    symbTx : complex-valued np.array
        Transmitted symbol sequence.
    pilotInd : int np.array
        Indexes of pilot-symbol locations.
    compAmp : bool, optional
        Whether the amplitude of the carrier is also measured and compensated. [default: False]

    Returns
    -------
    phaseEst : real-valued np.array
        Time-varying estimated phase-shifts.
    ampEst : real-valued np.array
        Time-varying estimated amplitude of the carrier, :math:`1 + \hat{\rho}`, or 1 if
        `compAmp` is False.

    Notes
    -----
    The filter tracks the state of the laser :math:`\mathbf{x} = [\Omega, \phi, \rho,
    N]^T`, formed by the frequency offset, the phase, and the perturbations of the amplitude
    and of the carrier concentration. The last two describe the relaxation oscillations,
    so the filter is able to predict the oscillations of the phase caused by them, which
    the filters designed for a Lorentzian lineshape cannot follow. The state and the
    received symbols are modeled as

    .. math::
        \mathbf{x}_n = \mathbf{A}\mathbf{x}_{n-1} + \mathbf{w}_{n-1}, \qquad
        y_n = r_n e^{j\phi_n} + v_n, \tag{1}

    where :math:`r_n` is the transmitted symbol, :math:`\mathbf{w}_n` is the process noise,
    with covariance :math:`\mathbf{Q}`, and :math:`v_n` is the additive noise, with variance
    :math:`\sigma_v^2`. For each symbol, the algorithm has the following steps:

    1. Prediction of the state and of the covariance matrix of its error:

    .. math::
        \hat{\mathbf{x}}_n^- = \mathbf{A}\hat{\mathbf{x}}_{n-1}, \qquad
        \mathbf{P}_n^- = \mathbf{A}\mathbf{P}_{n-1}\mathbf{A}^T + \mathbf{Q}. \tag{2}

    2. Decision of the transmitted symbol after the compensation of the predicted phase,
       :math:`z_n = y_n e^{-j\hat{\phi}_n^-}`. At the pilot positions, the known symbol is
       used.

    .. math::
        \hat{r}_n = \arg\min_{x \in \mathcal{X}} |z_n - x|. \tag{3}

    3. Correction of the state, with the Kalman gain :math:`\mathbf{K}_n`:

    .. math::
        :nowrap:

        \begin{equation}
            \begin{aligned}
            \mathbf{K}_n &= \mathbf{P}_n^-\mathbf{H}_n^T
            \left[\mathbf{H}_n\mathbf{P}_n^-\mathbf{H}_n^T + \mathbf{R}\right]^{-1}, \\
            \hat{\mathbf{x}}_n &= \hat{\mathbf{x}}_n^- + \mathbf{K}_n(\mathbf{y}_n -
            \hat{\mathbf{y}}_n^-), \\
            \mathbf{P}_n &= (\mathbf{I} - \mathbf{K}_n\mathbf{H}_n)\mathbf{P}_n^-.
            \end{aligned} \tag{4}
        \end{equation}

    In (4), :math:`\mathbf{y}_n` has the real and imaginary parts of the symbol,
    :math:`\mathbf{R} = (\sigma_v^2/2)\mathbf{I}`, and :math:`\mathbf{H}_n` is the Jacobian of
    the measurement function. As only the phase affects the measurement, the
    second column of :math:`\mathbf{H}_n`, with the real and imaginary parts of
    :math:`\partial y/\partial\phi = j\hat{r}_ne^{j\hat{\phi}_n^-}`, is the only one that is
    not null. The matrix inversion lemma reduces (4) to scalar operations:

    .. math::
        :nowrap:

        \begin{equation}
            \begin{aligned}
            \mathbf{g}_n &= \frac{\mathbf{p}_n}{|\hat{r}_n|^2 p_{\phi} + \sigma_v^2/2}, \\
            \hat{\mathbf{x}}_n &= \hat{\mathbf{x}}_n^- + \mathbf{g}_n\,
            \mathrm{Im}\{z_n\hat{r}_n^*\}, \\
            \mathbf{P}_n &= \mathbf{P}_n^- - |\hat{r}_n|^2\mathbf{g}_n\mathbf{p}_n^T,
            \end{aligned} \tag{5}
        \end{equation}

    where :math:`\mathbf{p}_n` is the column of :math:`\mathbf{P}_n^-` that corresponds to the
    phase, and :math:`p_\phi` is the variance of the phase. The error signal is the same
    of the :func:`ddpll`. The differences are the gain, which is optimized for each symbol,
    and the model of the laser, which replaces the loop filter.

    In [1], the frequency offset appears in the state equation (Eq. (4)) and also in the
    measurement function, as :math:`\Omega_n n` (Eqs. (8) and (18)). As the same rotation
    would be counted twice, here it is included only in the state equation. The modes are
    independent and are processed in parallel.

    **Equivalent laser**

    The received signal is proportional to the field of the transmitter laser (Tx) and to the
    conjugate of the field of the local oscillator (LO). Therefore, the phase noise of the carrier
    is the difference between the ones of the two lasers, and its amplitude noise is their sum,

    .. math::
        \phi = \phi_{Tx} - \phi_{LO}, \qquad \rho = \rho_{Tx} + \rho_{LO}. \tag{6}

    The two lasers are assumed to be independent and identical. As their rate equations are the
    same, both the difference and the sum of their states follow these equations, with the noise
    of the two lasers added. Hence, a single laser, with two times the linewidth of each one, gives
    :math:`\mathbf{A}` and :math:`\mathbf{Q}`: the equivalent laser. The filter only depends on
    its parameters, which can be estimated from the received signal (see
    :func:`optic.dsp.estimation.estimateLaserModel`).

    In the state :math:`\mathbf{x}`, :math:`\rho` and :math:`N` are the differences between the
    ones of the two lasers. They describe the oscillations of the phase, but are not the amplitude
    of the carrier.

    **Joint compensation of the phase and amplitude noise**

    In [1], the measurement depends only on the phase. If `compAmp` is True, this function also
    tracks the amplitude of the carrier, given by the sums of (6),

    .. math::
        y_n = (1 + \rho_n)r_n e^{j\phi_n} + v_n. \tag{7}

    For identical lasers, the difference and the sum of their states are uncorrelated, i.e., the
    phase does not give any information about the amplitude, and vice versa. In addition, the phase
    moves the symbol in the tangential direction, and the amplitude in the radial one, in which the
    additive noises are independent. Thus, the amplitude is tracked by a second and independent
    filter, whose state :math:`\mathbf{a} = [\rho, N]^T` follows the last two rate equations.
    Its matrices are the lower-right blocks of :math:`\mathbf{A}` and :math:`\mathbf{Q}`, with
    shape (2, 2), and no other parameter is required.

    With the predicted amplitude :math:`g_n = 1 + \hat{\rho}_n^-`, the decision (3) uses
    :math:`z_n/g_n`, and the gain and the error signal of the phase are

    .. math::
        \mathbf{g}_n = \frac{g_n\,\mathbf{p}_n}{g_n^2|\hat{r}_n|^2 p_{\phi} +
        \sigma_v^2/2}, \qquad
        \epsilon_n = \mathrm{Im}\{z_n\hat{r}_n^*\}. \tag{8}

    The ones of the amplitude, where :math:`\mathbf{p}_n'` is the column of the covariance matrix
    of :math:`\mathbf{a}` that corresponds to :math:`\rho`, and :math:`p_\rho'` is the variance
    of :math:`\rho`, are

    .. math::
        \mathbf{g}_n' = \frac{\mathbf{p}_n'}{|\hat{r}_n|^2 p_{\rho}' +
        \sigma_v^2/2}, \qquad
        \epsilon_n' = \mathrm{Re}\{z_n\hat{r}_n^*\} - (1 + \hat{\rho}_n^-)|\hat{r}_n|^2.
        \tag{9}

    For example, if the received symbol has the angle of the decided one, but is 5% larger,
    :math:`\epsilon_n = 0` and :math:`\epsilon_n' = 0.05|\hat{r}_n|^2` for
    :math:`\hat{\rho}_n' = 0`. Only a fraction of the 5%, given by the gain, is attributed to
    the laser, and the rest to the additive noise.

    The estimates at the instant :math:`n` already include the decision of the symbol
    :math:`n`, which moves the output slightly towards the decided symbol. Thus, the
    signal-to-noise ratio (SNR) measured from the output is somewhat optimistic, mainly if
    `compAmp` is True, and the error rate or the generalized mutual information (GMI) should be
    used to compare algorithms.

    With :math:`\alpha = 0` in the model of the laser, the phase does not depend on the
    relaxation oscillations, and the algorithm is the extended Kalman filter (EKF) for lasers
    with Lorentzian lineshape.

    References
    ----------
    [1] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.

    [2] W.-T. Lin and D.-C. Chang, "Adaptive carrier synchronization using decision-aided Kalman filtering algorithms," IEEE Transactions on Consumer Electronics, vol. 53, no. 4, pp. 1260-1267, 2007.
    """
    nSymbols, nModes = sigIn.shape
    phaseEst = np.zeros((nSymbols, nModes), dtype=np.float64)
    ampEst = np.ones((nSymbols, nModes), dtype=np.float64)

    # equations of the relaxation oscillations, [rho, N], used to track the amplitude
    Aamp, Qamp = A[2:, 2:].copy(), Q[2:, 2:].copy()

    # Boolean mask of pilot-symbol locations (O(1) lookup inside the loop)
    isPilot = np.zeros(nSymbols, dtype=np.bool_)
    for ind in pilotInd:
        if 0 <= ind < nSymbols:
            isPilot[int(ind)] = True

    for indMode in prange(nModes):
        # difference between the states of the lasers, [Omega, phi, rho, N], and covariance of
        # its error
        x, P = np.zeros(4), P0.copy()
        # sum of the states of the lasers, [rho, N], and covariance of its error
        xAmp, Pamp = np.zeros(2), P0[2:, 2:].copy()
        R = noiseVar[indMode] / 2  # variance of the noise in each quadrature

        for k in range(nSymbols):
            # Predict the state and the covariance of its error
            if k > 0:
                x = A @ x
                P = A @ P @ A.T + Q

                # Rounding errors make P asymmetric, which would grow at each iteration
                # until the filter diverges
                P = (P + P.T) / 2

                if compAmp:
                    xAmp = Aamp @ xAmp
                    Pamp = Aamp @ Pamp @ Aamp.T + Qamp
                    Pamp = (Pamp + Pamp.T) / 2

            # Predicted amplitude of the carrier, which is 1 without compAmp
            amp = 1 + xAmp[0]

            # Remove the predicted phase from the received symbol
            z = sigIn[k, indMode] * np.exp(-1j * x[1])

            # Slicer (perform hard decision on symbol)
            if isPilot[k]:
                decided = symbTx[k, indMode] + 0j
            else:
                decided = constSymb[np.argmin(np.abs(z / amp - constSymb))]
            energy = decided.real**2 + decided.imag**2

            # Kalman gain and phase error signal
            pPhi = P[:, 1].copy()
            gain = amp * pPhi / (amp**2 * energy * pPhi[1] + R)
            error = np.imag(z * np.conj(decided))

            # Correct the state and the covariance of its error
            x = x + gain * error
            P = P - amp * energy * np.outer(gain, pPhi)

            if compAmp:
                # The error in the radial direction corrects the amplitude
                pRho = Pamp[:, 0].copy()
                gainAmp = pRho / (energy * pRho[0] + R)
                errorAmp = np.real(z * np.conj(decided)) - amp * energy
                xAmp = xAmp + gainAmp * errorAmp
                Pamp = Pamp - energy * np.outer(gainAmp, pRho)

            phaseEst[k, indMode] = -x[1]  # phase-shift that compensates phi
            ampEst[k, indMode] = 1 + xAmp[0]

    return phaseEst, ampEst


@njit(cache=True)
def viterbi(sigIn, N=35, M=4):
    r"""
    Viterbi & Viterbi carrier phase recovery algorithm.

    Parameters
    ----------
    sigIn : np.array
        Input signal.
    N : int, optional
        Size of the moving average window.
    M : int, optional
        M-th power order.

    Returns
    -------
    np.array, float
        Estimated phase error.

    Notes
    -----
    The Viterbi & Viterbi algorithm is a feedforward carrier phase estimator for
    constellations with :math:`M`-fold rotational symmetry. Raising the received
    symbols :math:`y[k] = x[k]e^{j\theta[k]} + n[k]` to the :math:`M`-th power
    removes the phase modulation, since :math:`x^M[k]` has a constant argument (for
    quadrature phase shift keying (QPSK) with points at :math:`\pm\pi/4` and :math:`\pm 3\pi/4`,
    :math:`x^4 = -1`), leaving :math:`M\theta[k]`. The noise is reduced by averaging over a
    window of :math:`N` symbols, and the phase correction returned is

    .. math::
        \hat{\varphi}[k] = -\frac{1}{M}\arg\left\{\sum_{n} y^M[k+n]\right\}
        - \frac{\pi}{4}, \tag{1}

    which is unwrapped with period :math:`2\pi/M` along the sequence. The corrected
    symbols :math:`y[k]e^{j\hat{\varphi}[k]}` are aligned with the constellation up
    to the :math:`2\pi/M` ambiguity inherent to its rotational symmetry. For square
    quadrature amplitude modulation (QAM) constellations, the fourth power is used as well,
    since the average of :math:`x^4` is also a negative real number (e.g. :math:`-0.68E_s^2` for
    16-QAM).

    The sum of Eq. (1) is updated recursively, by adding the newest symbol of the window and
    subtracting the oldest one. The symbols outside the signal are assumed to be null.

    References
    ----------
    [1] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.
    """
    x = np.ascontiguousarray(sigIn).reshape(len(sigIn), -1) + 0j
    nSymbols, nModes = x.shape
    sigPow = mthPower(x, M, nSymbols)  # its normalization does not change the phase
    phaseEst = np.zeros((nSymbols, nModes), dtype=np.float64)
    period = 2 * np.pi / M
    first, last = -(N // 2), N - 1 - N // 2  # limits of the window

    for indMode in range(nModes):
        # sum of the window of k = -1, in double precision
        windowSum = 0j
        for k in range(min(max(last, 0), nSymbols)):
            windowSum += sigPow[indMode, k]

        for k in range(nSymbols):
            # include the newest symbol in the window and remove the oldest one
            if 0 <= k + last < nSymbols:
                windowSum += sigPow[indMode, k + last]
            if k + first - 1 >= 0:
                windowSum -= sigPow[indMode, k + first - 1]

            phase = np.angle(windowSum) / M
            if k > 0:
                # unwrap the phase, using the multiple of the period closest to the last one
                phase -= period * np.round((phase - phaseEst[k - 1, indMode]) / period)
            phaseEst[k, indMode] = phase

    return (-phaseEst - np.pi / 4).reshape(sigIn.shape)


def fourthPowerFOE(sigIn, Fs, M=4):
    r"""
    Estimate the frequency offset (FO) with the 4th-power method.

    Parameters
    ----------
    sigIn : np.array
        Input signal.
    Fs : float
        Sampling frequency.
    M : int, optional
        M-th power order. For PSK and APSK constellations, use the order of the
        rotational symmetry (see :func:`optic.comm.modulation.rotationalSymmetry`), which can be smaller than
        the number of symbols, e.g. 16 for 64-APSK. Default is 4.

    Returns
    -------
    np.array, float
        - The output signal after applying frequency offset correction.
        - The estimated frequency offset.

    Notes
    -----
    A frequency offset :math:`\Delta f` between the transmitter laser and the local oscillator
    rotates the received symbols as :math:`y[k] = x[k]e^{j2\pi\Delta f kT_s}`. Raising the
    signal to the :math:`M`-th power (:math:`M = 4` for quadrature phase shift keying (QPSK) and
    square quadrature amplitude modulation (QAM)) largely removes the modulation, producing a
    strong spectral line at :math:`M\Delta f`. The frequency offset is estimated from the
    location of the peak of the spectrum of :math:`y^M[k]`,

    .. math::
        \Delta\hat{f} = \frac{1}{M}\arg\max_{f}
        \left|\mathrm{DFT}\left\{y^M[k]\right\}(f)\right|, \tag{1}

    and compensated as

    .. math::
        y_c[k] = y[k]\,e^{-j2\pi\Delta\hat{f}\,kT_s}. \tag{2}

    Since the phase noise of :math:`y^M[k]` is :math:`M` times larger than the one of
    the signal, :math:`M` should be the smallest order that removes the modulation.

    The estimation range is :math:`|\Delta f| < F_s/(2M)`, and the resolution is
    :math:`F_s/(MN)`, where :math:`F_s` is the sampling rate and :math:`N` the length
    of the discrete Fourier transform (DFT). The DFT has the length of the signal, unless it has
    large prime factors. In this case, the signal is padded with zeros up to the next length
    with a fast transform. The spectrum is calculated in single precision, since only the
    location of its peak is used.

    References
    ----------
    [1] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.
    """
    input1D = sigIn.ndim == 1
    if input1D:
        sigIn = sigIn.reshape(-1, 1)
    if not np.iscomplexobj(sigIn):
        sigIn = sigIn.astype(np.complex128)

    Nfft = next_fast_len(sigIn.shape[0])

    spectrum = fft(mthPower(sigIn, int(M), Nfft), axis=1, overwrite_x=True)
    indFO = spectralPeak(spectrum)
    indFO[indFO >= (Nfft + 1) // 2] -= Nfft  # negative frequencies

    fo = indFO * Fs / (Nfft * M)

    sigOut = np.empty_like(sigIn)
    for indMode in range(sigIn.shape[1]):
        sigOut[:, indMode] = freqShift(sigIn[:, indMode], -fo[indMode], Fs)

    return (sigOut[:, 0], fo[0]) if input1D else (sigOut, fo)
