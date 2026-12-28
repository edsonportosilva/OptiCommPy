"""
===============================================================
DSP algorithms for equalization (:mod:`optic.dsp.equalization`)
===============================================================

.. autosummary::
   :toctree: generated/

   edc                 -- Electronic chromatic dispersion compensation (EDC).
   iqOrthogonalization -- Blind estimation and compensation of receiver IQ imbalance (GSOP, Löwdin and ellipse fitting).
   mimoAdaptEqualizer  -- General :math:`N \\times N` MIMO adaptive equalizer with several adaptive filtering algorithms available.
   manakovDBP          -- Manakov SSF digital backpropagation (DBP) algorithm.
   dfe                 -- Decision feedback adaptive equalizer (DFE) for SISO receivers.
   ffe                 -- Decision-directed feedforward adaptive equalizer (FFE) for SISO receivers.
   volterra            -- Decision-directed Volterra equalizer implementation up to 3rd order for SISO receivers.
"""

"""Functions for adaptive and static equalization."""
import logging as logg

import numpy as np
import scipy.constants as const
from numpy.fft import fft, fftfreq, ifft
from tqdm.auto import tqdm

from optic.comm.modulation import grayMapping
from optic.dsp.adaptiveFiltering import (
    _matchModes,
    complexValuedDFECore,
    complexValuedFFECore,    
    coreAdaptEqBlockTD,
    coreAdaptEqBlockFD,
    realValuedDFECore,
    realValuedFFECore,
    volterraCore,
)
from optic.dsp.core import anorm, blockwiseFFTConv, pnorm
from optic.dsp.estimation import _iqCovariance, _iqEllipseFit, _zToIQParams
from optic.models.manakovCore import backpropagateManakov

# try:
#     from optic.dsp.coreGPU import blockwiseFFTConv
# except ImportError:
#     from optic.dsp.core import blockwiseFFTConv


def edc(sigIn, param):
    r"""
    Electronic chromatic dispersion compensation (EDC).

    Parameters
    ----------
    sigIn : np.array
        Dispersed input signal.
    param : optic.utils.parameters object
        Parameters of the optical channel.

        - param.L : total fiber length [km][default: 50 km]
        - param.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km]
        - param.Fc : carrier frequency [Hz] [default: 193.1e12 Hz]
        - param.Fs : sampling frequency [Hz] [default: []]
        - param.Rs : symbol rate [baud], used to calculate the number of filter coefficients [default: 32e9]
        - param.NfilterCoeffs : number of filter coefficients [default: []]
        - param.Nfft : FFT size [default: []]

    Returns
    -------
    sigOut : np.array
        Dispersion compensated output signal.

    Notes
    -----
    Chromatic dispersion is a linear effect, described in the frequency domain by
    the all-pass transfer function
    :math:`H_{CD}(\omega) = \exp\left(j\frac{\beta_2}{2}\omega^2 L\right)` (see
    :func:`optic.models.channels.linearFiberChannel`), where :math:`\beta_2 =
    -D\lambda^2/(2\pi c)` and :math:`L` is the fiber length. It is compensated by the
    inverse filter,

    .. math::
        H_{EDC}(\omega) = \exp\left(-j\frac{\beta_2}{2}\omega^2 L\right), \tag{1}

    which is applied by blockwise fast Fourier transform (FFT) convolution (see
    :func:`optic.dsp.core.blockwiseFFTConv`). The dispersion broadens the impulse
    response of the channel proportionally to :math:`|\beta_2|L` and to the signal
    bandwidth; the default number of filter coefficients follows the rule

    .. math::
        N_{taps} = 2\left\lceil 6.67\,|\beta_2|\,L\,R_s^2\,\frac{F_s}{R_s}\right\rceil,
        \tag{2}

    where :math:`R_s` is the symbol rate and :math:`F_s` the sampling rate.

    References
    ----------

    [1] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.

    [2] K. Kikuchi, “Fundamentals of Coherent Optical Fiber Communications”, J. Lightwave Technol., JLT, vol. 34, nº 1, p. 157–179, jan. 2016.

    """
    try:
        Fs = param.Fs
    except AttributeError:
        logg.error("Simulation sampling frequency (Fs) not provided.")

    try:
        nModes = sigIn.shape[1]
        input1D = False
    except IndexError:
        nModes = 1
        sigIn = sigIn.reshape(sigIn.size, nModes)
        input1D = True

    # check input parameters
    L = getattr(param, "L", 50)
    D = getattr(param, "D", 16)
    Fc = getattr(param, "Fc", 193.1e12)
    Rs = getattr(param, "Rs", 32e9)
    NfilterCoeffs = getattr(param, "NfilterCoeffs", None)
    Nfft = getattr(param, "Nfft", None)

    # c  = 299792458   # speed of light [m/s](vacuum)
    c_kms = const.c / 1e3
    wavelength = c_kms / Fc
    beta2 = -(D * wavelength**2) / (2 * np.pi * c_kms)

    # If number of filter coefficients is not provided, calculate it
    # based on the dispersion parameter, the fiber length and the symbol rate
    if NfilterCoeffs is None:
        if not hasattr(param, "Rs"):
            logg.warning(
                "EDC: symbol rate (Rs) not provided, the filter length is calculated for 32 GBd."
            )
        NfilterCoeffs = int(2 * np.ceil(6.67 * np.abs(beta2) * L * Rs**2 * (Fs / Rs)))

    # If FFT size is not provided, calculate it based on the number of filter coefficients
    if Nfft is None:
        Nfft = 2 ** int(np.ceil(np.log2(NfilterCoeffs)))

    omega = 2 * np.pi * Fs * fftfreq(NfilterCoeffs)  # angular frequency vector

    H = np.exp(-1j * (beta2 / 2) * (omega**2) * L)  # frequency response of the CD filter

    logg.info(f"Running CD compensation...")
    logg.info(f"CD filter length: {NfilterCoeffs} taps, FFT size: {Nfft}")

    sigOut = np.zeros(sigIn.shape, dtype=sigIn.dtype)

    # Apply CD compensation to each mode
    for indMode in range(nModes):
        sigOut[:, indMode] = blockwiseFFTConv(
            sigIn[:, indMode], H, NFFT=Nfft, freqDomainFilter=True
        )

    if input1D:
        # If the input was 1D, return a 1D array
        sigOut = sigOut.flatten()

    return sigOut


def iqOrthogonalization(sigIn, param=None):
    r"""
    Estimate and compensate the receiver IQ imbalance of each mode by orthogonalization of its I and Q components.

    Parameters
    ----------
    sigIn : np.array
        Received complex-valued signal, with shape (nSamples,) or (nSamples, nModes),
        taken at the output of the receiver front-end, *before* chromatic dispersion
        compensation, equalization, frequency offset and phase compensation.
    param : optic.utils.parameters object, optional
        Parameter object containing the following attributes:

        - param.alg : str, orthogonalization algorithm ('gsop', 'lowdin' or 'ellipse') [default: 'gsop']
        - param.removeDC : bool, remove the DC component of I and Q [default: True]
        - param.returnResults : bool, flag indicating whether to return the estimated parameters [default: False]

    Returns
    -------
    sigOut : np.array
        Signal with orthogonal I and Q components of the same power. The shape and the
        average power of each mode (excluding the DC component, if removed) are preserved.
    ampImb : np.array
        Only if param.returnResults is True: amplitude imbalance of each mode [dB].
    phaseImb : np.array
        Only if param.returnResults is True: phase imbalance of each mode [rad].

    Notes
    -----
    The estimated parameters follow the convention of :func:`optic.dsp.core.iqMixing`.
    If the I and Q components of the ideal signal are uncorrelated and have the same
    power, the ones of the received signal, :math:`r_I` and :math:`r_Q`, satisfy

    .. math::
        \frac{\sigma_Q}{\sigma_I} = \frac{1+\epsilon}{1-\epsilon}, \qquad
        \rho = \frac{\mathbb{E}[r_I r_Q]}{\sigma_I\sigma_Q} = -\sin\phi, \tag{1}

    where :math:`\epsilon` and :math:`\phi` are the amplitude and the phase imbalances,
    and :math:`\sigma_I^2` and :math:`\sigma_Q^2` are the powers of :math:`r_I` and
    :math:`r_Q`. The algorithms available are:

    - 'gsop': Gram-Schmidt orthogonalization procedure [1]. The I component is taken as
      reference and its projection is removed from the Q component,

      .. math::
          y_I = \frac{r_I}{\sigma_I}, \qquad
          y_Q = \frac{1}{\sqrt{1-\rho^2}}\left(\frac{r_Q}{\sigma_Q} - \rho\frac{r_I}{\sigma_I}\right). \tag{2}

    - 'lowdin': Löwdin symmetric orthogonalization [2],
      :math:`\mathbf{y} = \mathbf{R}^{-1/2}\mathbf{r}`, where :math:`\mathbf{R}` is the
      covariance matrix of :math:`\mathbf{r} = [r_I, r_Q]^T`. The output is the
      orthogonal set closest to the input in the least-squares sense, so that the
      quantization noise is evenly distributed between I and Q.

    - 'ellipse': ellipse fitting [3]. The in-phase/quadrature (IQ) imbalance transforms circles
      of the complex plane into ellipses. The conic
      :math:`a r_I^2 + b r_I r_Q + c r_Q^2 + d r_I + e r_Q = 1` is fitted to the samples in the
      least-squares sense, its parameters replace the second-order statistics in (1), and the
      ellipse is mapped back into a circle by means of (2).

    The compensation is exact except for a constant phase rotation (of the order of
    :math:`\phi/2`), which is removed by the carrier phase recovery.

    The algorithms are blind and process each mode independently, requiring the ideal
    signal to be circular. That is the case for quadrature amplitude modulation (QAM) signals,
    or for any format in the presence of enough phase rotation (frequency offset or phase
    noise). As opposed to 'gsop' and 'lowdin', 'ellipse' requires the samples to be spread over
    the IQ plane, which is not the case, e.g., for quadrature phase shift keying (QPSK) at one
    sample per symbol with constant phase.

    If the imbalance of a mode cannot be estimated (e.g. linearly dependent I and Q
    components), an error is logged, the mode is returned without compensation and its
    estimated parameters are set to NaN.

    The time skew between I and Q is neither estimated nor compensated. If present, it
    should be removed first (see :func:`optic.dsp.core.compensateIQSkew` and
    :func:`optic.dsp.estimation.estimateIQSkewRef`).

    References
    ----------
    [1] I. Fatadin, S. J. Savory, e D. Ives, “Compensation of quadrature imbalance in an optical QPSK coherent receiver”, IEEE Photonics Technology Letters, vol. 20, nº 20, p. 1733–1735, 2008.

    [2] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.

    [3] A. Fitzgibbon, M. Pilu, e R. B. Fisher, “Direct least square fitting of ellipses”, IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 21, nº 5, p. 476–480, 1999.
    """
    if param is None:
        param = []

    # check input parameters
    alg = getattr(param, "alg", "gsop")
    removeDC = getattr(param, "removeDC", True)
    returnResults = getattr(param, "returnResults", False)

    if alg not in ("gsop", "lowdin", "ellipse"):
        logg.error("param.alg should be 'gsop', 'lowdin' or 'ellipse'.")
        return None
    if not np.iscomplexobj(sigIn):
        logg.error("sigIn should be a complex-valued signal.")
        return None

    input1D = sigIn.ndim == 1
    if input1D:
        sigIn = sigIn.reshape(-1, 1)
    nModes = sigIn.shape[1]

    sigOut = np.zeros(sigIn.shape, dtype=sigIn.dtype)
    ampImb = np.zeros(nModes)
    phaseImb = np.zeros(nModes)

    for indMode in range(nModes):
        x = sigIn[:, indMode]

        # second-order statistics of the I and Q components
        center, R = _iqEllipseFit(x) if alg == "ellipse" else _iqCovariance(x)
        sigmaI, sigmaQ = np.sqrt(np.diag(R))
        rho = R[0, 1] / (sigmaI * sigmaQ) if sigmaI * sigmaQ > 0 else 1
        if 1 - rho**2 < 1e-9:
            logg.error(
                f"{alg} - mode {indMode} was not compensated: its I and Q components are "
                "linearly dependent or do not describe an ellipse."
            )
            sigOut[:, indMode] = x
            ampImb[indMode] = phaseImb[indMode] = np.nan
            continue

        # parameters of the IQ imbalance
        ampImb[indMode], phaseImb[indMode] = _zToIQParams(sigmaQ / sigmaI, -np.arcsin(rho))

        # orthogonalization matrix
        if alg == "lowdin":
            eigVal, V = np.linalg.eigh(R)
            W = (V / np.sqrt(eigVal)) @ V.T
        else:
            c = np.sqrt(1 - rho**2)
            W = np.array([[1 / sigmaI, 0], [-rho / (c * sigmaI), 1 / (c * sigmaQ)]])

        if not removeDC:
            center = np.zeros(2)
        xI, xQ = x.real - center[0], x.imag - center[1]
        y = (W[0, 0] * xI + W[0, 1] * xQ) + 1j * (W[1, 0] * xI + W[1, 1] * xQ)

        # preserve the average power of the mode
        sigOut[:, indMode] = y * np.sqrt(np.mean(xI**2 + xQ**2) / np.mean(np.abs(y) ** 2))

        logg.info(
            f"{alg} - mode {indMode}: amplitude imbalance = {ampImb[indMode]:.3f} dB, "
            f"phase imbalance = {np.rad2deg(phaseImb[indMode]):.3f} deg."
        )

    if input1D:
        # If the input was 1D, return a 1D array
        sigOut = sigOut.flatten()

    return (sigOut, ampImb, phaseImb) if returnResults else sigOut


def mimoAdaptEqualizer(sigIn, param=None, symbRef=None):
    r"""
    Run a general :math:`N \times N` MIMO adaptive equalizer, with several adaptive filtering algorithms available.

    Parameters
    ----------
    sigIn : np.array
        Input signal array.
    symbRef : np.array, optional
        Reference symbol sequence synchronized to sigIn. Required by the data-aided
        algorithms ('nlms', 'da-rde' and 'rls'). It should have the same average power of
        the normalized reference constellation (i.e. unitary).
    param : optic.utils.parameters object, optional
        Parameter object containing the following attributes:

        - param.numIter : int, number of pre-convergence iterations [default: 1]
        - param.nTaps : int, number of filter taps [default: 15]
        - param.mu : float or list of floats, step size parameter(s) [default: [1e-3]]
        - param.lambdaRLS : float, RLS forgetting factor [default: 0.99]
        - param.SpS : int, samples per symbol [default: 2]
        - param.H : np.array, initial coefficient matrix [default: central spike initialization]
        - param.L : int or list of ints, length of the output of the training section [default: []]
        - param.Hiter : list, history of coefficient matrices [default: []]
        - param.storeCoeff : bool, flag indicating whether to store coefficient matrices [default: False]
        - param.runWL : bool, flag indicating whether to run the equalizer in the widely-linear mode [default: False]
        - param.alg : str or list of strs, specifying the equalizer algorithm(s) [default: ['nlms']]
        - param.constType : str, constellation type [default: 'qam']
        - param.M : int, modulation order [default: 4]
        - param.prgsBar : bool, flag indicating whether to display progress bar [default: True]
        - param.returnResults : bool, flag indicating whether to return all results [default: False]
        - param.prec : data type, precision of the computations [default: np.complex64]
        - param.domain : str, domain of the equalizer ('time' or 'freq') [default: 'freq']
        - param.Nfft : int, FFT size for frequency domain equalization [default: 128]
        - param.blockSize : int, block size for time domain equalization [default: 1]

    Returns
    -------
    sigOut : np.array
        Equalized output array. The other outputs are only returned if param.returnResults
        is True. In the widely-linear mode, the augmented coefficient matrix is returned
        after H.
    H : np.array
        Coefficient matrix.
    errSq : np.array
        Squared absolute error array.
    Hiter : np.array
        History of coefficient matrices.

    Notes
    -----
    The equalizer compensates the residual linear impairments of the channel, such as
    polarization mixing, polarization mode dispersion and residual chromatic dispersion, and
    decimates the signal to one sample per symbol. Its output is

    .. math::
        y_m[k] = \sum_{n=1}^{N}\left(\mathbf{h}_{mn}^T\,\mathbf{x}_n[k]
        + \bar{\mathbf{h}}_{mn}^T\,\mathbf{x}_n^*[k]\right), \tag{1}

    where :math:`\mathbf{x}_n[k]` has the `nTaps` samples of the input mode :math:`n` centered at
    the symbol :math:`k`, and the filters :math:`\bar{\mathbf{h}}_{mn}` are only used in the
    widely-linear mode, which also compensates in-phase/quadrature (IQ) impairments of the
    receiver [4]. The algorithms of the least mean squares (LMS) family update the coefficients
    as

    .. math::
        \mathbf{h}_{mn} \leftarrow \mathbf{h}_{mn}
        + \mu\,\epsilon_m[k]\,\mathbf{x}_n^*[k], \tag{2}

    where the error term :math:`\epsilon_m` depends on the algorithm:

    - 'nlms' : :math:`(d_m - y_m)/\|\mathbf{x}_n\|^2`, with the reference symbols :math:`d_m`.
    - 'dd-lms' : :math:`\hat{s}_m - y_m`, with the constellation symbols :math:`\hat{s}_m` closest to :math:`y_m`.
    - 'cma' : :math:`(R_2 - |y_m|^2)y_m`, with :math:`R_2 = \mathbb{E}[|s|^4]/\mathbb{E}[|s|^2]`.
    - 'rde' : :math:`(\hat{R}_m^2 - |y_m|^2)y_m`, with the amplitude of the constellation :math:`\hat{R}_m` closest to :math:`|y_m|`.
    - 'da-rde' : :math:`(|d_m|^2 - |y_m|^2)y_m`.

    The algorithms 'rls' and 'dd-rls' minimize the exponentially weighted sum of the squared
    errors, with the forgetting factor `lambdaRLS`. They converge faster, with a higher
    computational cost. In 'static', the coefficients are not updated. The algorithms are
    described in :mod:`optic.dsp.adaptiveFiltering`.

    If `alg` is a list, the algorithms are applied in sequence, each one to the number of
    symbols given in `L`, starting with the coefficients obtained by the previous one. The
    coefficients are updated once per block of symbols, whose length is `blockSize` in the
    time domain and ``(Nfft - nTaps + 1) // SpS`` in the frequency domain.

    Although data-aided, the cost function of 'da-rde' depends only on the squared modulus of
    the equalizer output. Therefore, as in 'cma' and 'rde', it is not convex, and the algorithm
    may be trapped in a local minimum if the output of a given mode is initially dominated by a
    tributary different from the one in the corresponding column of symbRef. To avoid that, if
    param.H is not provided and the first stage is 'da-rde', the modes are permuted in the
    initialization of the filters according to the correlation between sigIn and symbRef.

    The widely-linear mode (param.runWL) is not implemented for 'rls' and 'dd-rls'.

    References
    ----------
    [1] P. S. R. Diniz, Adaptive Filtering: Algorithms and Practical Implementation. Springer US, 2012.

    [2] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.

    [3] K. Kikuchi, “Fundamentals of Coherent Optical Fiber Communications”, J. Lightwave Technol., JLT, vol. 34, nº 1, p. 157–179, jan. 2016.

    [4] E. P. Da Silva e D. Zibar, “Widely Linear Equalization for IQ Imbalance and Skew Compensation in Optical Coherent Receivers”, Journal of Lightwave Technology, vol. 34, nº 15, p. 3577–3586, ago. 2016, doi: 10.1109/JLT.2016.2577716.
    """
    if symbRef is None:
        symbRef = []
    if param is None:
        param = []

    # check input parameters
    numIter = getattr(param, "numIter", 1)
    nTaps = getattr(param, "nTaps", 15)
    mu = getattr(param, "mu", [1e-3])
    lambdaRLS = getattr(param, "lambdaRLS", 0.99)
    SpS = getattr(param, "SpS", 2)
    H = getattr(param, "H", [])
    H_ = getattr(param, "H_", [])
    L = getattr(param, "L", [])
    Hiter = getattr(param, "Hiter", [])
    storeCoeff = getattr(param, "storeCoeff", False)
    runWL = getattr(param, "runWL", False)
    alg = getattr(param, "alg", ["nlms"])
    constType = getattr(param, "constType", "qam")
    M = getattr(param, "M", 4)
    shapingFactor = getattr(param, "shapingFactor", 0)
    prgsBar = getattr(param, "prgsBar", True)
    returnResults = getattr(param, "returnResults", False)
    prec = getattr(param, "prec", np.complex64)
    domain = getattr(param, "domain", "freq")
    Nfft = getattr(param, "Nfft", 128)
    blockSize = getattr(param, "blockSize", 1)

    # single-stage parameters may be passed as scalars
    alg = [alg] if isinstance(alg, str) else list(alg)
    L = [L] if np.ndim(L) == 0 else list(L)
    mu = np.full(len(alg), mu) if np.ndim(mu) == 0 else mu

    if domain not in ("time", "freq"):
        logg.error("param.domain should be 'time' or 'freq'.")
        return None
    if domain == "freq" and Nfft < nTaps:
        logg.error("param.Nfft should be greater than or equal to param.nTaps.")
        return None

    supported = ("cma", "rde", "nlms", "dd-lms", "da-rde", "rls", "dd-rls", "static")
    if any(a not in supported for a in alg):
        logg.error(f"Invalid param.alg: {alg}. Supported algorithms are: {supported}.")
        return None

    dataAided = [a for a in alg if a in ("nlms", "da-rde", "rls")]
    if not len(symbRef):
        if dataAided:
            logg.error(f"symbRef is required by the algorithm(s) {dataAided}.")
            return None
        symbRef = sigIn.copy()

    # We want all the signal sequences to be disposed in columns:
    try:
        if sigIn.shape[1] > sigIn.shape[0]:
            sigIn = sigIn.T
        input1D = False
    except IndexError:
        sigIn = sigIn.reshape(len(sigIn), 1)
        input1D = True
    try:
        if symbRef.shape[1] > symbRef.shape[0]:
            symbRef = symbRef.T
    except IndexError:
        symbRef = symbRef.reshape(len(symbRef), 1)
    nModes = int(sigIn.shape[1])  # number of signal modes (order of the MIMO equalizer)

    symbRef = symbRef.astype(prec)
    sigIn = sigIn.astype(prec)
    mu = np.array(mu).astype(np.float32)
    lambdaRLS = np.array([lambdaRLS]).astype(prec)[0]

    Lpad = int(np.floor(nTaps / 2))
    sigIn = np.pad(
        sigIn, ((Lpad, nTaps - 1 - Lpad), (0, 0))
    )  # pad start and end of the signal with zeros

    # Defining training parameters:
    constSymb = grayMapping(M, constType).astype(prec)  # constellation

    # Calculate MB distribution
    px = np.exp(-shapingFactor * np.abs(constSymb) ** 2)
    px = px / np.sum(px)

    # normalize reference constellation accouting for the probability mass function
    constSymb /= np.sqrt(np.sum(np.abs(constSymb) ** 2 * px))
    totalNumSymb = int(np.fix((len(sigIn) - nTaps) / SpS + 1))

    if not L:  # if L is not defined
        L = [
            totalNumSymb
        ]  # Length of the output (1 sample/symbol) of the training section
    if len(L) < len(alg) or len(mu) < len(alg):
        logg.error("param.L and param.mu should have one value per algorithm.")
        return None
    if H is None or len(H) == 0:  # if H is not defined
        H = np.zeros((nModes**2, nTaps), dtype=prec)
        outMode = np.arange(nModes)
        if alg[0] == "da-rde":
            outMode = _matchModes(sigIn, symbRef[: L[0], :], SpS, nTaps)
        for inMode in range(nModes):  # central spike initialization
            H[outMode[inMode] + inMode * nModes, nTaps // 2] = 1
    if H_ is None or len(H_) == 0:  # if H_ is not defined
        H_ = np.zeros((nModes**2, nTaps), dtype=prec)

    if dataAided:
        refPower = np.mean(np.abs(symbRef) ** 2, axis=0)
        if np.any(np.abs(refPower - 1) > 0.1):
            logg.warning(
                "The average power of symbRef differs from the one of the reference constellation (unitary)."
            )
    if runWL and any(a in ("rls", "dd-rls") for a in alg):
        logg.warning("Widely-linear mode is not implemented for 'rls' and 'dd-rls'.")

    logg.info(f"Running adaptive equalizer...")
    # Equalizer training:
    sigOut = np.zeros((totalNumSymb, nModes), dtype=prec)
    errSq = np.zeros((nModes, totalNumSymb))

    if domain == "freq":
        coreAdaptEq, blockParam = coreAdaptEqBlockFD, Nfft
    else:
        coreAdaptEq, blockParam = coreAdaptEqBlockTD, blockSize

    nStart = 0
    for indstage, runAlg in enumerate(alg):
        logg.info(f"{runAlg} - training stage #%d", indstage)

        nEnd = nStart + L[indstage]
        nIter = numIter if indstage == 0 else 1  # pre-convergence only in the first stage

        for indIter in tqdm(range(nIter), disable=not (prgsBar and indstage == 0)):
            logg.info(f"{runAlg} training iteration #%d", indIter)
            sigOut[nStart:nEnd, :], H, H_, errSq[:, nStart:nEnd], Hiter = coreAdaptEq(
                sigIn[nStart * SpS : (nEnd + 2 * Lpad) * SpS, :],
                symbRef[nStart:nEnd, :],
                SpS,
                H,
                H_,
                L[indstage],
                mu[indstage],
                lambdaRLS,
                nTaps,
                storeCoeff,
                runWL,
                runAlg,
                constSymb,
                prec,
                blockParam,
                px,
            )
            logg.info(f"{runAlg} MSE = %.6f.", np.nanmean(errSq[:, nStart:nEnd]))
        nStart = nEnd

    if input1D:
        # If the input was 1D, return a 1D array
        sigOut = sigOut.flatten()

    if returnResults:
        if runWL:
            return sigOut, H, H_, errSq, Hiter
        else:
            return sigOut, H, errSq, Hiter
    else:
        return sigOut


def manakovDBP(Ei, param):
    r"""
    Run the Manakov SSF digital backpropagation (symmetric, dual-pol.).

    Parameters
    ----------
    Ei : np.array
        Input optical signal field.
    param : optic.utils.parameters object
        Physical/simulation parameters of the optical channel.

        - param.Ltotal : total fiber length [km][default: 400 km]
        - param.Lspan : span length [km][default: 80 km]
        - param.hz : step-size for the split-step Fourier method [km][default: 0.5 km]
        - param.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km]
        - param.gamma : fiber nonlinear parameter [1/W/km][default: 1.3 1/W/km]
        - param.Fc : carrier frequency [Hz] [default: 193.1e12 Hz]
        - param.Fs : simulation sampling frequency [samples/second][default: None]
        - param.prec : numerical precision [default: np.complex128]
        - param.amp : 'edfa', 'ideal', or None. [default:'edfa']
        - param.maxIter : max number of iter. in the trap. integration [default: 10]
        - param.tol : convergence tol. of the trap. integration.[default: 1e-5]
        - param.nlprMethod : adap step-size based on nonl. phase rot. [default: True]
        - param.maxNlinPhaseRot : max nonl. phase rot. tolerance [rad][default: 2e-2]
        - param.prgsBar : display progress bar? boolean variable [default:True]
        - param.saveSpanN : specify the span indexes to be outputted [default: last span]
        - param.returnParameters : bool, return channel parameters [default: False]


    Returns
    -------
    Ech : np.array
        Optical signal after nonlinear backward propagation.
    param : optic.utils.parameters object
        Object with physical/simulation parameters used in the split-step alg.

    Notes
    -----
    Digital backpropagation (DBP) compensates the deterministic linear and nonlinear
    impairments of the fiber by numerically solving the Manakov equations (see
    :func:`optic.models.channels.manakovSSF`) in the reverse direction, i.e. with
    the signs of the attenuation, dispersion and nonlinear parameters inverted,

    .. math::
        \frac{\partial A_{x,y}}{\partial z} = +\frac{\alpha}{2}A_{x,y}
        + j\frac{\beta_2}{2}\frac{\partial^2 A_{x,y}}{\partial t^2}
        - j\frac{8}{9}\gamma\left(|A_x|^2 + |A_y|^2\right)A_{x,y}, \tag{1}

    starting from the received field and propagating it back to the transmitter
    over the same spans, with the split-step Fourier method. Since the amplified spontaneous
    emission (ASE) noise added along the link is not deterministic, it cannot be removed, which
    limits the performance gain of DBP.

    References
    ----------
    [1] E. Ip e J. M. Kahn, “Compensation of dispersion and nonlinear impairments using digital backpropagation”, Journal of Lightwave Technology, vol. 26, nº 20, p. 3416–3425, 2008, doi: 10.1109/JLT.2008.927791.

    [2] E. Ip, “Nonlinear compensation using backpropagation for polarization-multiplexed transmission”, Journal of Lightwave Technology, vol. 28, nº 6, p. 939–951, mar. 2010, doi: 10.1109/JLT.2010.2040135.
    """
    Ech = backpropagateManakov(Ei, param)

    return (Ech, param) if param.returnParameters else Ech


def dfe(sigIn, symbRef, param):
    r"""
    Equalize a signal with an adaptive decision feedback equalizer (DFE) for SISO receivers.

    Parameters
    ----------
    sigIn : np.array
        Input signal to be equalized.
    symbRef : np.array
        Desired (reference) signal.
    param : optic.utils.parameters object
        DFE parameters:

        - param.nTapsFF : number of feedforward taps [default: 5]
        - param.nTapsFB : number of feedback taps [default: 5]
        - param.SpS : samples per symbol [default: 1]
        - param.mu : step size [default: 0.0001]
        - param.nTrain : number of training symbols [default: 1000]
        - param.prec : precision [default: data type of sigIn]
        - param.M : modulation order [default: 4]
        - param.constType : constellation type ('pam', 'qam', etc.) [default: 'pam']
        - param.f : initial feedforward coeffs [default: None]
        - param.b : initial feedback coeffs [default: None]
        - param.trainingMode : operation mode ('data-aided', 'fulltime') [default: 'data-aided']
        - param.preconvIters : number of pre-convergence iterations [default: 1]

    Returns
    -------
    sigOut : np.array
        Equalized output signal.
    f : np.array
        Final feedforward filter coefficients.
    b : np.array
        Final feedback filter coefficients.
    mse : np.array
        Squared error of each symbol.

    Notes
    -----
    The output of the equalizer is the sum of a feedforward filter :math:`\mathbf{f}`, applied to
    the received samples, and of a feedback filter :math:`\mathbf{b}`, applied to the previous
    decisions, which cancels the intersymbol interference caused by the past symbols without
    enhancing the noise,

    .. math::
        y[k] = \mathbf{f}^T\mathbf{x}[k] + \mathbf{b}^T\mathbf{d}[k], \tag{1}

    where :math:`\mathbf{x}[k]` has the `nTapsFF` samples around the symbol :math:`k` and
    :math:`\mathbf{d}[k] = \left[d[k-1], \ldots, d[k-N_{FB}]\right]^T`. The coefficients are
    updated with the least mean squares (LMS) algorithm,

    .. math::
        e[k] = d[k] - y[k], \qquad
        \mathbf{f} \leftarrow \mathbf{f} + \mu\,e[k]\,\mathbf{x}^*[k], \qquad
        \mathbf{b} \leftarrow \mathbf{b} + \mu\,e[k]\,\mathbf{d}^*[k], \tag{2}

    where :math:`d[k]` is the reference symbol during the training and the constellation symbol
    closest to :math:`y[k]` afterwards. For real-valued signals
    (`constType` = 'pam'), the conjugations are omitted.

    The received signal and the reference are normalized to unit average power.

    - Training mode 'data-aided' uses the known training symbols for adaptation, while 'fulltime' continues to adapt using decision-directed mode even after the training phase.
    - Pre-convergence iterations can help the algorithm to converge better by restarting the adaptation process after the initial training phase.

    References
    ----------
    [1] J. G. Proakis e M. Salehi, Digital Communications, 5th Edition. McGraw-Hill Education, 2008.
    """
    nTapsFF = getattr(param, "nTapsFF", 5)  # number of feedforward taps
    nTapsFB = getattr(param, "nTapsFB", 5)  # number of feedback taps
    SpS = getattr(param, "SpS", 1)  # samples per symbol
    mu = getattr(param, "mu", 0.0001)  # step size
    nTrain = getattr(param, "nTrain", 1000)  # number of training symbols
    prec = getattr(param, "prec", None)  # precision
    M = getattr(param, "M", 4)  # modulation order
    constType = getattr(param, "constType", "pam")  # constellation type
    f = getattr(param, "f", None)  # initial feedforward coeffs
    b = getattr(param, "b", None)  # initial feedback coeffs
    trainingMode = getattr(param, "trainingMode", "data-aided")  # operation mode
    preconvIters = getattr(param, "preconvIters", 1)  # pre-convergence iterations

    if prec is None:
        prec = sigIn.dtype  # infer precision from input signal if not provided

    constSymb = grayMapping(M, constType).astype(prec)  # constellation
    constSymb = pnorm(constSymb)  # power-normalize constellation

    # Make copies to avoid modifying original arrays
    sigIn = sigIn.copy()
    symbRef = symbRef.copy()

    # normalize input signal
    sigIn = pnorm(sigIn)  # power-normalize input signal
    symbRef = pnorm(symbRef)  # power-normalize desired signal

    # Ensure correct data types
    sigIn = sigIn.astype(prec)
    symbRef = symbRef.astype(prec)
    symbRef = symbRef.flatten()

    # Initialize filters (center the main tap roughly in the middle of FF)
    if f is None:
        f = np.zeros(nTapsFF, dtype=prec)
        f[nTapsFF // 2] = 1.0

    if b is None:
        b = np.zeros(nTapsFB, dtype=prec)

    sigIn = np.pad(
        sigIn, (nTapsFF // 2, nTapsFF // 2), "constant", constant_values=(0, 0)
    )

    if constType == "pam":
        sigOut, f, b, mse = realValuedDFECore(
            sigIn,
            symbRef,
            nTapsFF,
            nTapsFB,
            SpS,
            mu,
            nTrain,
            prec,
            constSymb,
            f,
            b,
            trainingMode,
            preconvIters,
        )
    else:
        sigOut, f, b, mse = complexValuedDFECore(
            sigIn,
            symbRef,
            nTapsFF,
            nTapsFB,
            SpS,
            mu,
            nTrain,
            prec,
            constSymb,
            f,
            b,
            trainingMode,
            preconvIters,
        )

    return sigOut, f, b, mse


def ffe(sigIn, symbRef, param):
    r"""
    Equalize a signal with an adaptive feedforward equalizer (FFE) for SISO receivers.

    Parameters
    ----------
    sigIn : np.array
        Input signal to be equalized.
    symbRef : np.array
        Desired (reference) signal.
    param : optic.utils.parameters object
        FFE parameters:

        - param.nTaps : number of feedforward taps [default: 5]
        - param.mu : step size [default: 0.0001]
        - param.SpS : samples per symbol [default: 1]
        - param.nTrain : number of training symbols [default: 1000]
        - param.prec : precision [default: data type of sigIn]
        - param.M : modulation order [default: 4]
        - param.constType : constellation type ('pam', 'qam', etc.) [default: 'pam']
        - param.f : initial feedforward coeffs [default: None]
        - param.trainingMode : operation mode ('data-aided', 'fulltime') [default: 'data-aided']
        - param.preconvIters : number of pre-convergence iterations [default: 1]

    Returns
    -------
    sigOut : np.array
        Equalized output signal.
    f : np.array
        Final feedforward filter coefficients.
    mse : np.array
        Squared error of each symbol.

    Notes
    -----
    The output of the equalizer is

    .. math::
        y[k] = \mathbf{f}^T\mathbf{x}[k], \tag{1}

    where :math:`\mathbf{x}[k]` has the `nTaps` samples around the symbol :math:`k`. The
    coefficients are updated with the least mean squares (LMS) algorithm,

    .. math::
        e[k] = d[k] - y[k], \qquad
        \mathbf{f} \leftarrow \mathbf{f} + \mu\,e[k]\,\mathbf{x}^*[k], \tag{2}

    where :math:`d[k]` is the reference symbol during the training and the constellation symbol
    closest to :math:`y[k]` afterwards. For real-valued signals
    (`constType` = 'pam'), the conjugations are omitted.

    The received signal and the reference are normalized to unit average power.

    - Training mode 'data-aided' uses the known training symbols for adaptation, while 'fulltime' continues to adapt using decision-directed mode even after the training phase.
    - Pre-convergence iterations can help the algorithm to converge better by restarting the adaptation process after the initial training phase.

    References
    ----------
    [1] S. Haykin, "Adaptive Filter Theory," 5th ed., Pearson, 2013.
    """
    nTaps = getattr(param, "nTaps", 5)  # number of feedforward taps
    mu = getattr(param, "mu", 0.0001)  # step size
    SpS = getattr(param, "SpS", 1)  # samples per symbol
    nTrain = getattr(param, "nTrain", 1000)  # number of training symbols
    prec = getattr(param, "prec", None)  # precision
    M = getattr(param, "M", 4)  # modulation order
    constType = getattr(param, "constType", "pam")  # constellation type
    f = getattr(param, "f", None)  # initial feedforward coeffs
    trainingMode = getattr(param, "trainingMode", "data-aided")  # operation mode
    preconvIters = getattr(param, "preconvIters", 1)  # pre-convergence iterations

    if prec is None:
        prec = sigIn.dtype  # infer precision from input signal if not provided

    constSymb = grayMapping(M, constType).astype(prec)  # constellation
    constSymb = pnorm(constSymb)  # power-normalize constellation

    # Make copies to avoid modifying original arrays
    sigIn = sigIn.copy()
    symbRef = symbRef.copy()

    # normalize input signal
    sigIn = pnorm(sigIn)  # power-normalize input signal
    symbRef = pnorm(symbRef)  # power-normalize desired signal

    # Ensure correct data types
    sigIn = sigIn.astype(prec)
    symbRef = symbRef.astype(prec)
    symbRef = symbRef.flatten()

    sigIn = np.pad(sigIn, (nTaps // 2, nTaps // 2), "constant", constant_values=(0, 0))

    if f is None:
        # Initialize filter (center the main tap roughly in the middle)
        f = np.zeros(nTaps, dtype=prec)
        f[nTaps // 2] = 1.0

    if constType == "pam":
        sigOut, f, mse = realValuedFFECore(
            sigIn,
            symbRef,
            nTaps,
            SpS,
            mu,
            nTrain,
            prec,
            constSymb,
            f,
            trainingMode,
            preconvIters,
        )
    else:
        sigOut, f, mse = complexValuedFFECore(
            sigIn,
            symbRef,
            nTaps,
            SpS,
            mu,
            nTrain,
            prec,
            constSymb,
            f,
            trainingMode,
            preconvIters,
        )

    return sigOut, f, mse


def volterra(sigIn, symbRef, param):
    r"""
    Equalize a signal with an adaptive Volterra equalizer up to the 3rd order for SISO receivers.

    Parameters
    ----------
    sigIn : np.array
        Input signal to be equalized.
    symbRef : np.array
        Desired (reference) signal.
    param : optic.utils.parameters object
        Volterra equalizer parameters:

        - param.n1Taps : number of taps of linear part [default: 5]
        - param.n2Taps : number of taps of quadratic part [default: 3]
        - param.n3Taps : number of taps of cubic part [default: 2]
        - param.h : list of initial filter coefficients [default: None]
        - param.SpS : samples per symbol [default: 1]
        - param.mu : step size [default: 0.001]
        - param.nTrain : number of training symbols [default: 1000]
        - param.order : Volterra series order (2 for quadratic) [default: 2]
        - param.prec : precision [default: np.float32]
        - param.M : modulation order [default: 4]
        - param.constType : constellation type ('pam', 'qam', etc.) [default: 'pam']
        - param.trainingMode : operation mode ('data-aided', 'fulltime') [default: 'data-aided']
        - param.preconvIters : number of pre-convergence iterations [default: 1]

    Returns
    -------
    sigOut : np.array
        Equalized output signal.
    h : list of np.array
        Final Volterra filter coefficients [h1, h2, h3].
    mse : np.array
        Squared error of each symbol.

    Notes
    -----
    The Volterra series describes nonlinear systems with memory. The output of the
    equalizer is the sum of a linear, a quadratic and (if `order` is 3) a cubic filter,

    .. math::
        y[k] = \sum_i h_1[i]\,x_i + \sum_{i,j} h_2[i,j]\,x_ix_j
        + \sum_{i,j,l} h_3[i,j,l]\,x_ix_jx_l, \tag{1}

    where :math:`x_i` are the received samples around the symbol :math:`k`. The coefficients
    are updated with the least mean squares (LMS) algorithm, with a smaller step size in the
    nonlinear terms,

    .. math::
        :nowrap:

        \begin{equation}
            \begin{aligned}
                h_1[i] &\leftarrow h_1[i] + \mu\,e[k]\,x_i, \\
                h_2[i,j] &\leftarrow h_2[i,j] + \frac{\mu}{2}e[k]\,x_ix_j, \\
                h_3[i,j,l] &\leftarrow h_3[i,j,l] + \frac{\mu}{7}e[k]\,x_ix_jx_l,
            \end{aligned} \tag{2}
        \end{equation}

    with the error :math:`e[k] = d[k] - y[k]`,
    where :math:`d[k]` is the reference symbol during the training and the constellation symbol
    closest to :math:`y[k]` afterwards.

    The received signal is normalized to unit peak amplitude, and the reference and the
    output to unit average power.

    - Training mode 'data-aided' uses the known training symbols for adaptation, while 'fulltime' continues to adapt using decision-directed mode even after the training phase.
    - Pre-convergence iterations can help the algorithm to converge better by restarting the adaptation process after the initial training phase.

    References
    ----------
    [1] P. S. R. Diniz, Adaptive Filtering: Algorithms and Practical Implementation. Springer US, 2012.
    """
    n1Taps = getattr(param, "n1Taps", 5)  # number of taps of linear part
    n2Taps = getattr(param, "n2Taps", 3)  # number of taps of quadratic part
    n3Taps = getattr(param, "n3Taps", 2)  # number of taps of cubic part
    h = getattr(param, "h", None)  # initial filter coeffs
    SpS = getattr(param, "SpS", 1)  # samples per symbol
    mu = getattr(param, "mu", 0.001)  # step size
    nTrain = getattr(param, "nTrain", 1000)  # number of training symbols
    order = getattr(param, "order", 2)  # Volterra series order
    prec = getattr(param, "prec", np.float32)  # precision
    M = getattr(param, "M", 4)  # modulation order
    constType = getattr(param, "constType", "pam")  # constellation type
    trainingMode = getattr(param, "trainingMode", "data-aided")  # operation mode
    preconvIters = getattr(param, "preconvIters", 1)  # pre-convergence iterations

    if n1Taps < n2Taps or n1Taps < n3Taps:
        logg.error("n1Taps must be greater than or equal to n2Taps and n3Taps.")

    if h is None:
        # Initialize filters (center the main tap roughly in the middle)
        h1 = np.zeros(n1Taps, dtype=prec)
        h1[n1Taps // 2] = 1.0

        h2 = np.zeros((n2Taps, n2Taps), dtype=prec)
        h3 = np.zeros((n3Taps, n3Taps, n3Taps), dtype=prec)
    else:
        h1 = h[0]
        h2 = h[1]
        h3 = h[2]

    constSymb = grayMapping(M, constType).astype(prec)  # constellation
    constSymb = pnorm(constSymb)  # amplitude-normalize constellation

    # Make copies to avoid modifying original arrays
    sigIn = sigIn.copy()
    symbRef = symbRef.copy()

    # normalize input signal
    sigIn = pnorm(sigIn)  # power-normalize input signal
    symbRef = pnorm(symbRef)  # power-normalize desired signal

    # Ensure correct data types
    sigIn = sigIn.astype(prec)
    symbRef = symbRef.astype(prec)
    symbRef = symbRef.flatten()

    nTaps = max(n1Taps, n2Taps, n3Taps)

    sigIn = anorm(sigIn)

    sigIn = np.pad(sigIn, (nTaps // 2, nTaps // 2), "constant", constant_values=(0, 0))

    sigOut, h1, h2, h3, mse = volterraCore(
        sigIn,
        symbRef,
        order,
        SpS,
        mu,
        nTrain,
        h1,
        h2,
        h3,
        prec,
        constSymb,
        trainingMode,
        preconvIters,
    )

    h = [h1, h2, h3]

    sigOut = pnorm(sigOut)

    return sigOut, h, mse
