"""
=======================================================================================
Perturbation models for fiber nonlinear interference (:mod:`optic.models.perturbation`)
=======================================================================================

.. autosummary::
   :toctree: generated/

   calcPertCoeffMatrix                 -- Calculate the coefficients for the intrachannel nonlinear first-order perturbation model.
   calcPertCoeffRRC                    -- Calculate the coefficients of the first-order perturbation model for root-raised cosine pulses.
   calcNLINperturbation                -- Fast calculation of the first-order perturbation model.
   calcNLINperturbationSimplified      -- Fast calculation of the first-order perturbation model with reduced number of coefficients.
   calcNLINneighborTerms               -- Calculate the perturbation terms of Nyquist pulses that are not in the model of Gaussian pulses.
   perturbationNLIN                    -- Calculate the intrachannel NLIN via first-order perturbation models.

"""

"""Perturbation models for NLIN calculation."""
import logging

import numpy as np
from numba import njit, prange
from scipy.constants import c as c_light
from scipy.fft import fft, ifft, ifft2, next_fast_len
from scipy.integrate import quad
from scipy.special import exp1

from optic.dsp.core import pnorm
from optic.utils import dBm2W


def calcPertCoeffMatrix(param):
    r"""
    Calculate the coefficients for the intrachannel nonlinear first-order perturbation model.

    Parameters
    ----------
    param : optic.utils.parameters object
        Object with physical/simulation parameters of the optical channel.

        - param.D : chromatic dispersion parameter [ps/nm/km] [default: 17 ps/nm/km]
        - param.alpha : fiber attenuation parameter [dB/km] [default: 0.2 dB/km]
        - param.lspan : span length [km] [default: 50 km]
        - param.length : total fiber length [km] [default: 800 km]
        - param.pulseWidth : pulse width (fraction of symbol period) [default: 0.5]
        - param.gamma : fiber nonlinear coefficient [1/W/km] [default: 1.3 1/W/km]
        - param.Fc : carrier frequency [Hz] [default: 193.1e12 Hz]
        - param.powerWeighted : power-weighted coefficient calculation? Boolean variable [default: False]
        - param.Rs : symbol rate [baud] [default: 32e9 baud]
        - param.matrixOrder : nonlinear memory matrix order [default: 25]

    Returns
    -------
    C : np.array of shape (2L+1, 2L+1)
        Matrix of perturbation coefficients for nonlinear impairments.
    C_ifwm : np.array of shape (2L+1, 2L+1)
        Nonlinear coefficient matrix for intrachannel four-wave mixing (IFWM).
    C_ixpm : np.array of shape (2L+1, 2L+1)
        Nonlinear coefficient matrix for intrachannel cross-phase modulation (IXPM).
    C_ispm : complex
        Scalar nonlinear coefficient for intrachannel self-phase modulation (SPM).

    Notes
    -----
    In the first-order perturbation theory, the nonlinear interference is a small term added
    to the solution of the linear propagation. For Gaussian pulses of width :math:`\tau` and
    symbol period :math:`T`, transmitted over a link of length :math:`L_t` with
    :math:`L_{span}` km per span and without inline dispersion compensation, the
    coefficients of the interaction between the symbols with offsets :math:`m`, :math:`n`
    and :math:`m + n` are

    .. math::
        C_{ifwm}[m,n] = j\kappa\,E_1\left(-\frac{jmnT^2}{\beta_2L_t}\right), \qquad
        mn \neq 0, \tag{1}

    .. math::
        C_{ixpm}[m,n] = \frac{j\kappa}{2}\,
        E_1\left(\frac{(n-m)^2T^2\tau^2}{3\beta_2^2L_t^2}\right), \qquad
        mn = 0,\; m \neq n, \tag{2}

    .. math::
        C_{ispm} = j\kappa\int_0^{L_t}\frac{dz}{\sqrt{z^2 + \tau^4/(3\beta_2^2)}}, \tag{3}

    where :math:`E_1` is the exponential integral function,
    :math:`\beta_2 = -D\lambda^2/(2\pi c)` and

    .. math::
        \kappa = \frac{8}{9}\frac{\gamma\tau^2}{\sqrt{3}|\beta_2|}\frac{L_{eff}}{L_{span}},
        \qquad L_{eff} = \frac{1 - e^{-\alpha L_{span}}}{\alpha}. \tag{4}

    Eqs. (1) to (3) are derived in [1] for a fiber without loss. The factor
    :math:`L_{eff}/L_{span}` in Eq. (4), which is not in [1], replaces the power variation due to
    the fiber loss by its average over the span. These equations also assume that the pulses
    are strongly dispersed, i.e. that most of the nonlinear interference is generated at
    distances :math:`z` much longer than the dispersion length :math:`\tau^2/|\beta_2|`
    (e.g. 11 km for 32 GBd, :math:`\tau = 0.5T` and :math:`D = 17` ps/nm/km).

    With ``param.powerWeighted = True``, neither approximation is used. All the coefficients
    are calculated by numerical integration of the exact expression for Gaussian pulses,
    Eq. (6) of [1], weighted by the power profile :math:`e^{-\alpha(z - z_s)}` of each span,

    .. math::
        C[m,n] = j\frac{8}{9}\gamma\int_0^{L_t}\frac{e^{-\alpha(z - z_s)}}{\sqrt{d}}
        \exp\left\{-\frac{T^2}{\tau^2}\left[\frac{3mn}{1 + 3jq}
        + \frac{(m-n)^2}{d}\right]\right\}dz, \tag{5}

    where :math:`z_s` is the beginning of the span, :math:`q = \beta_2z/\tau^2` is the
    normalized accumulated dispersion and :math:`d = 1 + 2jq + 3q^2`.

    The IFWM, IXPM and ISPM coefficients are the values of Eq. (5) for :math:`mn \neq 0`, for
    :math:`mn = 0` (except :math:`m = n = 0`) and for :math:`m = n = 0`, respectively. This
    calculation is more accurate mainly for short links, where the first kilometers, in which
    the power is high and the dispersion is still small, are a large part of the link.
    The IXPM and ISPM coefficients of Eqs. (2) and (3) are imaginary, i.e. they only rotate the
    phase of the symbols. The ones of Eq. (5) also have a small real part, whose effect on the
    amplitude of the symbols is not included in Eq. (2) of :func:`calcNLINperturbation`.

    In the matrices, the coefficient at the row :math:`i` and column :math:`j`
    corresponds to the symbol offsets :math:`n = L - i` and :math:`m = j - L`
    (:math:`L` is ``param.matrixOrder``), see :func:`calcNLINperturbation`. In both
    calculations :math:`C_{ifwm}[m,n] = C_{ifwm}[n,m]`, and the IXPM coefficients are non-zero only in the
    column :math:`m = 0` and in the row :math:`n = 0`.

    References
    ----------
    [1] Z. Tao, et al., "Analytical Intrachannel Nonlinear Models to Predict the Nonlinear Noise Waveform," Journal of Lightwave Technology, vol. 33, no. 10, pp. 2111-2119, 2015.
    """
    D = getattr(param, "D", 17)  # Dispersion parameter (ps/nm/km)
    alpha = getattr(param, "alpha", 0.2)  # Attenuation (dB/km)
    lspan = getattr(param, "lspan", 50)  # Span length (km)
    length = getattr(param, "length", 800)  # Total length (km)
    pulseWidth = getattr(
        param, "pulseWidth", 0.5
    )  # Pulse width (fraction of symbol period)
    gamma = getattr(param, "gamma", 1.3)  # Nonlinear coefficient (1/W/km)
    Fc = getattr(param, "Fc", 193.1e12)  # Carrier frequency (Hz)
    powerWeighted = getattr(
        param, "powerWeighted", False
    )  # Power-weighted calculation (bool)
    Rs = getattr(param, "Rs", 32e9)  # Symbol rate (baud)
    matrixOrder = getattr(param, "matrixOrder", 25)  # Matrix order (int)

    # Setup logging
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger()
    c_kms = c_light / 1e3
    # signal parameters
    symbolPeriod = 1 / Rs  # Symbol period (s)
    pulseWidth = pulseWidth * symbolPeriod  # Pulse width (s)

    # Link parameters
    λ = c_kms / Fc
    alpha = alpha / (10 * np.log10(np.e))
    beta2 = -D * λ**2 / (2 * np.pi * c_kms)

    # Matrix indices
    mValues = np.arange(-matrixOrder, matrixOrder + 1)
    M, N = np.meshgrid(mValues, mValues[::-1])

    # the IFWM terms have mn != 0, and the IXPM terms have mn = 0, except m = n = 0
    isIFWM = M * N != 0
    isIXPM = (M * N == 0) & (M != N)

    if powerWeighted:
        log.info("Calculating matrix of perturbation coefficients (power-weighted)...")
        integral = _powerWeightedIntegral(
            matrixOrder, symbolPeriod, pulseWidth, beta2, alpha, lspan, length
        )
        scaleFactor = 1j * (8 / 9) * gamma
        C_ifwm, C_ixpm = integral.copy(), integral.copy()
        C_ispm = integral[matrixOrder, matrixOrder]
    else:
        log.info("Calculating matrix of perturbation coefficients (standard)...")
        Leff = (1 - np.exp(-alpha * lspan)) / alpha
        scaleFactor = (
            1j
            * (8 / 9)
            * gamma
            * pulseWidth**2
            / (np.sqrt(3) * np.abs(beta2))
            * Leff
            / lspan
        )
        C_ifwm = exp1(-1j * M * N * symbolPeriod**2 / (beta2 * length))
        C_ixpm = 0.5 * exp1(
            (N - M) ** 2
            * symbolPeriod**2
            * pulseWidth**2
            / (3 * np.abs(beta2) ** 2 * length**2)
        )
        constantIntegral = pulseWidth**4 / (3 * beta2**2)
        C_ispm, _ = quad(_ispmIntegrand, 0, length, args=(constantIntegral,))

    C_ifwm[~isIFWM] = 0
    C_ixpm[~isIXPM] = 0

    # Scale the matrices
    C_ifwm = scaleFactor * C_ifwm
    C_ixpm = scaleFactor * C_ixpm
    C_ispm = scaleFactor * C_ispm

    # Combine results
    C = C_ifwm + C_ixpm
    C[matrixOrder, matrixOrder] = C_ispm

    log.info(
        "Matrix of perturbation coefficients calculated. Dimensions: %d x %d",
        2 * matrixOrder + 1,
        2 * matrixOrder + 1,
    )

    return C, C_ifwm, C_ixpm, C_ispm


def _powerWeightedIntegral(L, T, tau, beta2, alpha, lspan, length):
    r"""
    Calculate the integral of the power-weighted perturbation coefficients.

    Parameters
    ----------
    L : int
        Matrix order.
    T : float
        Symbol period [s].
    tau : float
        Width of the Gaussian pulses [s].
    beta2 : float
        Dispersion parameter [s²/km].
    alpha : float
        Fiber attenuation coefficient [1/km].
    lspan : float
        Span length [km].
    length : float
        Total length of the link [km].

    Returns
    -------
    np.array of complex, of shape (2L+1, 2L+1)
        Integral in Eq. (5) of :func:`calcPertCoeffMatrix` [km], with the offsets
        :math:`(m, n)` at the row :math:`L - n` and column :math:`m + L`.

    Notes
    -----
    Eq. (5) does not change if :math:`m` and :math:`n` are exchanged, nor if the signs of both
    are changed. Therefore, the integral is calculated only for :math:`m \geq |n|`, which is
    about 1/4 of the matrix, and the result is copied to the other positions. For
    example, the value calculated for (3, 1) is also the one of (1, 3), (-3, -1) and (-1, -3).
    """
    dispersionLength = tau**2 / np.abs(beta2)
    maxPhaseCoeff = L**2 * T**2 / np.abs(beta2)  # for m = n = L
    z, weights = _linkQuadrature(length, lspan, alpha, dispersionLength, maxPhaseCoeff)

    offsets = np.arange(-L, L + 1)
    m, n = (k.flatten() for k in np.meshgrid(offsets, offsets))
    calculated = m >= np.abs(n)
    m, n = m[calculated], n[calculated]

    values = _gaussianPulseKernel(m, n, beta2 * z / tau**2, weights, (T / tau) ** 2)

    integral = np.zeros((2 * L + 1, 2 * L + 1), dtype=complex)
    for mSym, nSym in ((m, n), (n, m), (-m, -n), (-n, -m)):
        integral[L - nSym, mSym + L] = values

    return integral


def _linkQuadrature(
    length, lspan, alpha, dispersionLength, maxPhaseCoeff, nNodes=16, maxPhase=10, maxStep=10
):
    r"""
    Calculate the positions and weights of the numerical integration along the link.

    Parameters
    ----------
    length : float
        Total length of the link [km].
    lspan : float
        Span length [km].
    alpha : float
        Fiber attenuation coefficient [1/km].
    dispersionLength : float
        Dispersion length of the pulses, :math:`L_D = \tau^2/|\beta_2|` [km].
    maxPhaseCoeff : float
        Largest value of :math:`x = |mn|T^2/|\beta_2|` [km].
    nNodes : int, optional
        Number of points of the quadrature in each interval. [default: 16]
    maxPhase : float, optional
        Maximum phase variation of the integrand in the long intervals [rad]. [default: 10]
    maxStep : float, optional
        Maximum size of the intervals [km]. [default: 10]

    Returns
    -------
    z : np.array
        Positions along the link [km].
    weights : np.array
        Weights of the positions, which include the power profile of the spans [km].

    Notes
    -----
    The integral of a function :math:`f(z)` weighted by the power profile is approximated by

    .. math::
        \int_0^{L_t}e^{-\alpha(z - z_s)}f(z)dz \approx \sum_k w_kf(z_k).

    Each span is divided in intervals, and the Gauss-Legendre quadrature is applied to each
    one. Since the power has a discontinuity at the amplifiers, no interval crosses the end of
    a span. The size of the intervals follows the variation of the integrand:

    - near the transmitter, the pulses change over distances of the order of the dispersion
      length, and the intervals have :math:`L_D/4`;
    - far from the transmitter, the phase of the integrand tends to :math:`x/z`, which varies
      :math:`x\Delta z/z^2` in an interval of size :math:`\Delta z`. The intervals have
      :math:`\Delta z = \phi_{max}z^2/x`, where :math:`\phi_{max}` is `maxPhase`, i.e. they
      become longer along the link.

    For example, with :math:`L_D = 11` km, :math:`x = 3\times10^4` km and
    :math:`\phi_{max} = 10` rad, the intervals have 2.8 km up to :math:`z \approx 90` km, and
    reach the maximum of 10 km at :math:`z \approx 170` km.
    """
    nodes, nodeWeights = np.polynomial.legendre.leggauss(nNodes)  # quadrature in [-1, 1]
    nSpans = int(np.ceil(length / lspan - 1e-9))  # the last span may be shorter
    z, weights = [], []

    for span in range(nSpans):
        zSpan = span * lspan
        zEnd = min(zSpan + lspan, length)
        start = zSpan
        while start < zEnd:
            step = max(dispersionLength / 4, maxPhase * start**2 / maxPhaseCoeff)
            end = min(start + min(step, maxStep), zEnd)
            halfSize = (end - start) / 2
            zInterval = start + halfSize * (nodes + 1)

            z.append(zInterval)
            weights.append(halfSize * nodeWeights * np.exp(-alpha * (zInterval - zSpan)))
            start = end

    return np.concatenate(z), np.concatenate(weights)


@njit(parallel=True, fastmath=True, cache=True)
def _gaussianPulseKernel(m, n, q, weights, widthRatio, minExponent=-40.0):
    r"""
    Integrate the nonlinear interaction of dispersed Gaussian pulses along the link.

    Parameters
    ----------
    m, n : np.array of int
        Symbol offsets of the coefficients.
    q : np.array
        Normalized accumulated dispersion, :math:`q = \beta_2z/\tau^2`, at each position of the
        link.
    weights : np.array
        Weights of the numerical integration (see :func:`_linkQuadrature`).
    widthRatio : float
        Square of the ratio between the symbol period and the pulse width,
        :math:`(T/\tau)^2`.
    minExponent : float, optional
        Values of the integrand with magnitude below :math:`e^{minExponent}` are neglected.
        [default: -40, i.e. 4e-18]

    Returns
    -------
    np.array of complex
        Integral for each pair of offsets.

    Notes
    -----
    For each pair of offsets, the kernel calculates

    .. math::
        \sum_k\frac{w_k}{\sqrt{d_k}}\exp\left\{-\frac{T^2}{\tau^2}\left[
        \frac{3mn}{1 + 3jq_k} + \frac{(m-n)^2}{d_k}\right]\right\},

    where :math:`d_k = 1 + 2jq_k + 3q_k^2`.

    At the transmitter (:math:`q = 0`), the integrand is
    :math:`\exp[-(m^2 + mn + n^2)T^2/\tau^2]`: only close pulses overlap. As the pulses
    are broadened by the dispersion, distant ones start to interact, and more
    coefficients become significant. Most of the exponentials are negligible in the beginning of
    the link, and they are not calculated.
    """
    integral = np.zeros(len(m), dtype=np.complex128)

    for i in prange(len(m)):
        a = 3.0 * widthRatio * m[i] * n[i]
        b = widthRatio * (m[i] - n[i]) ** 2
        total = 0j
        for k in range(len(q)):
            d = 1 + 2j * q[k] + 3 * q[k] ** 2
            exponent = -a / (1 + 3j * q[k]) - b / d
            if exponent.real > minExponent:
                total += weights[k] * np.exp(exponent) / np.sqrt(d)
        integral[i] = total

    return integral


def _ispmIntegrand(z, a):
    r"""
    Integrand of the coefficient of intrachannel self-phase modulation (ISPM).

    Parameters
    ----------
    z : float
        Position along the link [km].
    a : float
        Constant given by the pulse width and by the dispersion of the fiber [km²].

    Returns
    -------
    float
        Value of :math:`1/\sqrt{a + z^2}`.
    """
    return 1.0 / np.sqrt(a + z**2)


def calcPertCoeffRRC(param):
    r"""
    Calculate the coefficients of the first-order perturbation model for root-raised cosine pulses.

    Parameters
    ----------
    param : optic.utils.parameters object
        Object with physical/simulation parameters of the optical channel.

        - param.D : chromatic dispersion parameter [ps/nm/km] [default: 17 ps/nm/km]
        - param.alpha : fiber attenuation parameter [dB/km] [default: 0.2 dB/km]
        - param.lspan : span length [km] [default: 50 km]
        - param.length : total fiber length [km] [default: 800 km]
        - param.gamma : fiber nonlinear coefficient [1/W/km] [default: 1.3 1/W/km]
        - param.Fc : carrier frequency [Hz] [default: 193.1e12 Hz]
        - param.Rs : symbol rate [baud] [default: 32e9 baud]
        - param.rollOff : roll-off factor of the pulses, between 0 and 1 [default: 0.01]
        - param.matrixOrder : nonlinear memory matrix order [default: 25]
        - param.nNeighbors : maximum value of :math:`|p|` in Eq. (1) [default: 3]

    Returns
    -------
    C : np.array of shape (2P+1, 2L+1, 2L+1)
        Perturbation coefficients, where :math:`P` is ``param.nNeighbors`` and :math:`L` is
        ``param.matrixOrder``. The coefficient :math:`C_p[m,n]` is ``C[p + P, L - n, m + L]``,
        i.e. each matrix is organized as the ones of :func:`calcPertCoeffMatrix`.

    Notes
    -----
    In the first-order perturbation theory, the interference in the symbol :math:`t = 0` is a
    sum of products of three symbols, :math:`x_mx_nx^*_k`, with coefficients given by the
    overlap of the dispersed pulses along the link. With :math:`k = m + n + p`,

    .. math::
        C_p[m,n] = j\frac{8}{9}\gamma\int_0^{L_t}e^{-\alpha(z - z_s)}\int
        g_0^*\,g_m\,g_n\,g_{m+n+p}^*\,dt\,dz, \tag{1}

    where :math:`g_k(z,t)` is the pulse of the symbol :math:`k` at the position :math:`z`, and
    :math:`z_s` is the beginning of the span. The model of Gaussian pulses only has the terms
    with :math:`p = 0`, which are the ones that add up along the link. The spectrum of Nyquist
    pulses is almost rectangular, and the terms with small :math:`p \neq 0` are also
    significant (see :func:`calcNLINneighborTerms`).

    Eq. (1) is calculated in the frequency domain. For pulses with a real spectrum
    :math:`G(f)`, and with the time in units of the symbol period :math:`T`,

    .. math::
        C_p[m,n] = j\frac{8}{9}\gamma\iint S_p(f_1,f_2)\,\eta(f_1f_2)\,
        e^{j2\pi[(n+p)f_1 + (m+p)f_2]}\,df_1df_2, \tag{2}

    .. math::
        S_p(f_1,f_2) = \int G(f)G(f+f_1)G(f+f_2)G(f+f_1+f_2)\,e^{j2\pi pf}df, \tag{3}

    .. math::
        \eta(f_1f_2) = \int_0^{L_t}e^{-\alpha(z - z_s)}
        e^{-j4\pi^2\beta_2f_1f_2z/T^2}dz. \tag{4}

    The function :math:`\eta` is the efficiency of the four-wave mixing between the
    frequencies :math:`f+f_1`, :math:`f+f_2`, :math:`f+f_1+f_2` and :math:`f`, and has a closed
    form. In this way, the integration along the link is not performed numerically, and
    all the coefficients with the same :math:`p` are given by a single two-dimensional FFT
    (see :func:`_rrcPulseIntegral`).

    References
    ----------
    [1] Z. Tao, et al., "Analytical Intrachannel Nonlinear Models to Predict the Nonlinear Noise Waveform," Journal of Lightwave Technology, vol. 33, no. 10, pp. 2111-2119, 2015.

    [2] A. Mecozzi and R.-J. Essiambre, "Nonlinear Shannon Limit in Pseudolinear Coherent Systems," Journal of Lightwave Technology, vol. 30, no. 12, pp. 2011-2024, 2012.
    """
    D = getattr(param, "D", 17)  # Dispersion parameter (ps/nm/km)
    alpha = getattr(param, "alpha", 0.2)  # Attenuation (dB/km)
    lspan = getattr(param, "lspan", 50)  # Span length (km)
    length = getattr(param, "length", 800)  # Total length (km)
    gamma = getattr(param, "gamma", 1.3)  # Nonlinear coefficient (1/W/km)
    Fc = getattr(param, "Fc", 193.1e12)  # Carrier frequency (Hz)
    Rs = getattr(param, "Rs", 32e9)  # Symbol rate (baud)
    rollOff = getattr(param, "rollOff", 0.01)  # Roll-off factor of the pulses
    matrixOrder = getattr(param, "matrixOrder", 25)  # Matrix order (int)
    nNeighbors = getattr(param, "nNeighbors", 3)  # Maximum |p| (int)

    c_kms = c_light / 1e3
    alpha = alpha / (10 * np.log10(np.e))
    beta2 = -D * (c_kms / Fc) ** 2 / (2 * np.pi * c_kms)

    logging.info("Calculating matrices of perturbation coefficients (RRC pulses)...")
    integral = _rrcPulseIntegral(
        matrixOrder, nNeighbors, rollOff, beta2 * Rs**2, alpha, lspan, length
    )

    return 1j * (8 / 9) * gamma * integral


def _splitCoefficients(C):
    """
    Split a matrix of perturbation coefficients in the IFWM, IXPM and ISPM terms.

    Parameters
    ----------
    C : np.array of shape (2L+1, 2L+1)
        Matrix of perturbation coefficients.

    Returns
    -------
    C_ifwm : np.array of shape (2L+1, 2L+1)
        Coefficients with m and n different from zero.
    C_ixpm : np.array of shape (2L+1, 2L+1)
        Coefficients with either m or n equal to zero.
    C_ispm : complex
        Coefficient with m = n = 0.
    """
    L = (C.shape[0] - 1) // 2
    C_ispm = C[L, L]

    C_ifwm = C.copy()
    C_ifwm[L, :] = 0
    C_ifwm[:, L] = 0
    C_ixpm = C - C_ifwm
    C_ixpm[L, L] = 0

    return C_ifwm, C_ixpm, C_ispm


def _rrcPulseIntegral(L, P, rollOff, beta2, alpha, lspan, length, minWindow=1024, nRows=128):
    r"""
    Calculate the double integral of the perturbation coefficients of RRC pulses.

    Parameters
    ----------
    L : int
        Matrix order.
    P : int
        Maximum value of :math:`|p|`.
    rollOff : float
        Roll-off factor of the pulses.
    beta2 : float
        Dispersion parameter, normalized by the square of the symbol period [1/km].
    alpha : float
        Fiber attenuation coefficient [1/km].
    lspan : float
        Span length [km].
    length : float
        Total length of the link [km].
    minWindow : int, optional
        Minimum number of symbols of the time window. [default: 1024]
    nRows : int, optional
        Number of values of :math:`f_1` processed at a time. [default: 128]

    Returns
    -------
    np.array of complex, of shape (2P+1, 2L+1, 2L+1)
        Integrals in Eq. (2) of :func:`calcPertCoeffRRC` [km], organized as its output.

    Notes
    -----
    The frequencies are multiples of :math:`1/W`, where :math:`W` is the time window in symbol
    periods. The window has to contain the pulses broadened by the dispersion, over
    :math:`2\pi|\beta_2|L_t/T^2` symbols (e.g. 280 symbols for 2000 km at 32 GBd).

    The function :math:`S_p(f_1,f_2)` is, for each :math:`f_1`, the correlation over :math:`f`

    .. math::
        S_p(f_1,f_2) = \int\left[Q(f)e^{j2\pi pf}\right]Q(f + f_2)\,df,
        \qquad Q(f) = G(f)G(f + f_1),

    which is calculated with FFTs. Since only integer values of :math:`m` and :math:`n` are
    necessary, frequencies that differ by an integer have the same exponential in Eq. (2).
    Their contributions are added in a matrix of size :math:`W \times W` (the spectrum is
    folded) before the two-dimensional FFT.

    The matrices with :math:`p < 0` are obtained from the symmetry
    :math:`C_{-p}[m,n] = C_p[-m,-n]`.
    """
    spread = 2 * np.pi * np.abs(beta2) * length
    W = next_fast_len(max(minWindow, int(np.ceil(1.5 * spread)) + 2 * (L + P)))

    # spectrum of the pulse, at frequencies (i + 1/2) / W that cover its whole band
    halfBand = int(np.ceil(W * (1 + rollOff) / 2))
    f = (np.arange(-halfBand, halfBand) + 0.5) / W
    G = _rrcSpectrum(f, rollOff)
    nf = len(f)
    nfft = next_fast_len(2 * nf)
    pValues = np.arange(P + 1)
    phases = np.exp(-2j * np.pi * np.outer(pValues, f))

    shifts = np.arange(-nf + 1, nf)  # f1 * W and f2 * W
    folded = np.zeros((P + 1, W, W), dtype=complex)

    for start in range(0, len(shifts), nRows):
        rows = shifts[start : start + nRows]

        # Q(f) = G(f) G(f + f1), one row for each f1
        ind = np.arange(nf) + rows[:, None]
        Q = G * np.where((ind >= 0) & (ind < nf), G[np.clip(ind, 0, nf - 1)], 0)
        Qf = fft(Q, nfft, axis=1, workers=-1)

        phaseRate = -4 * np.pi**2 * beta2 * np.outer(rows, shifts) / W**2
        efficiency = _fwmEfficiency(phaseRate, alpha, lspan, length)

        for p in pValues:
            Qp = fft(Q * phases[p], nfft, axis=1, workers=-1)
            S = ifft(Qp.conj() * Qf, axis=1, workers=-1)[:, shifts]
            S *= efficiency

            # fold the frequencies f2 (columns) and f1 (rows)
            for first in range(0, len(shifts), W):
                block = S[:, first : first + W]
                columns = shifts[first : first + W] % W
                folded[p][np.ix_(rows % W, columns)] += block

    integral = np.zeros((2 * P + 1, 2 * L + 1, 2 * L + 1), dtype=complex)
    offsets = np.arange(-L, L + 1)
    for p in pValues:
        # sum with weights df * df1 * df2 = 1 / W^3 (the inverse FFT includes 1 / W^2)
        C = ifft2(folded[p], workers=-1) / W
        C = C[np.ix_((offsets[::-1] + p) % W, (offsets + p) % W)]
        C = (C + C[::-1, ::-1].T) / 2  # C[m, n] = C[n, m], without rounding errors
        integral[P - p] = C[::-1, ::-1]
        integral[P + p] = C

    return integral


def _rrcSpectrum(f, rollOff):
    r"""
    Calculate the spectrum of the root-raised cosine pulse.

    Parameters
    ----------
    f : np.array
        Frequencies, normalized by the symbol rate.
    rollOff : float
        Roll-off factor :math:`\beta`.

    Returns
    -------
    np.array
        Spectrum :math:`G(f)`: one for :math:`|f| \leq (1-\beta)/2`, zero for
        :math:`|f| \geq (1+\beta)/2`, and :math:`\cos\left[\frac{\pi}{2\beta}\left(|f| -
        \frac{1-\beta}{2}\right)\right]` between them. The energy of the pulse is one.
    """
    if rollOff == 0:
        return (np.abs(f) <= 0.5).astype(float)

    transition = np.clip((np.abs(f) - (1 - rollOff) / 2) / rollOff, 0, 1)

    return np.cos(np.pi / 2 * transition)


def _fwmEfficiency(phaseRate, alpha, lspan, length):
    r"""
    Integrate the power profile and the phase mismatch of four-wave mixing along the link.

    Parameters
    ----------
    phaseRate : np.array
        Phase mismatch :math:`\psi` [rad/km].
    alpha : float
        Fiber attenuation coefficient [1/km].
    lspan : float
        Span length [km].
    length : float
        Total length of the link [km]. The last span may be shorter than the other ones.

    Returns
    -------
    np.array of complex
        Integral for each value of `phaseRate` [km].

    Notes
    -----
    For :math:`N_s` spans of length :math:`L_s`, the integral is the one of a single span
    multiplied by a sum of phases (the phased-array factor):

    .. math::
        \int_0^{N_sL_s}e^{-\alpha(z - z_s)}e^{j\psi z}dz =
        \frac{e^{(-\alpha + j\psi)L_s} - 1}{-\alpha + j\psi}\sum_{s=0}^{N_s-1}e^{j\psi sL_s}.

    The sum is calculated with the Horner's method, which avoids the division by zero of the
    closed form of the geometric series.
    """
    nSpans = int(length / lspan + 1e-9)
    lastSpan = length - nSpans * lspan

    spanPhase = np.exp(1j * phaseRate * lspan)
    arrayFactor = np.zeros_like(spanPhase)
    for _ in range(nSpans):
        arrayFactor = arrayFactor * spanPhase + 1
    efficiency = arrayFactor * _spanIntegral(phaseRate, alpha, lspan)

    if lastSpan > 1e-9 * lspan:
        phase = np.exp(1j * phaseRate * nSpans * lspan)
        efficiency += phase * _spanIntegral(phaseRate, alpha, lastSpan)

    return efficiency


def _spanIntegral(phaseRate, alpha, lspan):
    r"""
    Integrate :math:`e^{(-\alpha + j\psi)z}` over a span.

    Parameters
    ----------
    phaseRate : np.array
        Phase mismatch :math:`\psi` [rad/km].
    alpha : float
        Fiber attenuation coefficient [1/km].
    lspan : float
        Span length [km].

    Returns
    -------
    np.array of complex
        Integral for each value of `phaseRate` [km].
    """
    rate = -alpha + 1j * phaseRate
    isZero = rate == 0  # fiber without loss and without phase mismatch
    rate = np.where(isZero, 1, rate)

    return np.where(isZero, lspan, (np.exp(rate * lspan) - 1) / rate)


def _pairTerms(Cf, ii, jj, L):
    r"""
    Split the FWM coefficients at the positions (ii, jj) into symmetric and ordered terms.

    Parameters
    ----------
    Cf : np.array of shape (2L+1, 2L+1)
        Matrix of FWM coefficients.
    ii, jj : np.array of int
        Rows and columns of the coefficients used in the calculation.
    L : int
        Memory of the model.

    Returns
    -------
    sym : tuple of np.array
        (m, n, coefficient) of the symmetric terms, with :math:`m \le n` (the
        coefficient of the diagonal terms is halved, since they are counted twice).
    ordered : tuple of np.array
        (m, n, coefficient) of the terms whose partner is absent or different.

    Notes
    -----
    The coefficient of the four-wave mixing term :math:`x_{t+m}x_{t+n}x^*_{t+m+n}`
    is stored at the row :math:`i = L - n` and column :math:`j = m + L`. When the
    coefficients of :math:`(m, n)` and :math:`(n, m)` are equal (which is the case of
    the complete model, where they depend on the product :math:`mn`), the two terms
    are evaluated together, with half of the memory accesses.
    """
    n_ = 2 * L + 1
    W = np.zeros((n_, n_), dtype=Cf.dtype)
    W[ii, jj] = Cf[ii, jj]

    partner = W[::-1, ::-1].T  # coefficient of (n, m) at the position of (m, n)
    paired = (W != 0) & (W == partner)
    ordered = (W != 0) & ~paired

    iGrid, jGrid = np.indices((n_, n_))
    canonical = paired & (iGrid + jGrid <= 2 * L)  # m <= n

    weight = np.where(iGrid + jGrid == 2 * L, 0.5, 1.0)  # diagonal: m == n

    return _selectTerms(W * weight, canonical, L), _selectTerms(W, ordered, L)


def _selectTerms(W, mask, L):
    """
    List the terms of the perturbation model at the selected positions of the matrix.

    Parameters
    ----------
    W : np.array of shape (2L+1, 2L+1)
        Matrix of coefficients.
    mask : np.array of bool, of shape (2L+1, 2L+1)
        Positions of the terms.
    L : int
        Memory of the model.

    Returns
    -------
    tuple of np.array
        Indexes m and n and coefficient of each term (see :func:`_pairTerms`).
    """
    i, j = np.nonzero(mask)

    return j - L, L - i, W[i, j]


@njit(parallel=True, fastmath=True, cache=True)
def _fwmKernel(
    xr, xi, yr, yi, symM, symN, symR, symI, ordM, ordN, ordR, ordI, D, N, block
):
    r"""
    Calculate the four-wave mixing sums of the first-order perturbation model.

    Parameters
    ----------
    xr, xi, yr, yi : np.array
        Real and imaginary parts of the signals of the two polarizations, zero-padded
        with D samples at each end.
    symM, symN, symR, symI : np.array
        Offsets m and n, and real and imaginary parts of the coefficients of the symmetric
        terms (see :func:`_pairTerms`).
    ordM, ordN, ordR, ordI : np.array
        The same for the ordered terms.
    D : int
        Number of zeros at each end of the signals.
    N : int
        Number of symbols.
    block : int
        Number of symbols of the blocks processed in parallel.

    Returns
    -------
    dxr, dxi, dyr, dyi : np.array
        Real and imaginary parts of the perturbations of the two polarizations.

    Notes
    -----
    For each ordered term :math:`(m, n)`, of coefficient :math:`c`, the kernel accumulates

    .. math::
        \delta_x[t] \leftarrow \delta_x[t] + c\left(x_{t+n}x^*_{t+m+n}
        + y_{t+n}y^*_{t+m+n}\right)x_{t+m}, \tag{1}

    and the same with :math:`y_{t+m}` for the polarization Y. The symmetric terms accumulate
    the sum of the terms :math:`(m, n)` and :math:`(n, m)`. The loops over the time samples
    are innermost, and are performed on blocks that fit in the L1 cache.
    """
    dxr = np.zeros(N, dtype=xr.dtype)
    dxi = np.zeros(N, dtype=xr.dtype)
    dyr = np.zeros(N, dtype=xr.dtype)
    dyi = np.zeros(N, dtype=xr.dtype)
    nBlocks = (N + block - 1) // block

    for b in prange(nBlocks):
        t0 = b * block
        nt = min(N - t0, block)
        axr = np.zeros(nt, dtype=xr.dtype)
        axi = np.zeros(nt, dtype=xr.dtype)
        ayr = np.zeros(nt, dtype=xr.dtype)
        ayi = np.zeros(nt, dtype=xr.dtype)

        # symmetric terms: (m, n) + (n, m)
        for k in range(len(symM)):
            om = t0 + D + symM[k]
            on = t0 + D + symN[k]
            os_ = t0 + D + symM[k] + symN[k]
            cr = symR[k]
            ci = symI[k]
            for t in range(nt):
                xmr = xr[om + t]
                xmi = xi[om + t]
                xnr = xr[on + t]
                xni = xi[on + t]
                ymr = yr[om + t]
                ymi = yi[om + t]
                ynr = yr[on + t]
                yni = yi[on + t]
                xsr = xr[os_ + t]
                xsi = -xi[os_ + t]  # conjugate
                ysr = yr[os_ + t]
                ysi = -yi[os_ + t]

                pr = xmr * xnr - xmi * xni  # p = xm * xn
                pi = xmr * xni + xmi * xnr
                qr = ymr * ynr - ymi * yni  # q = ym * yn
                qi = ymr * yni + ymi * ynr
                wr = (xmr * ynr - xmi * yni) + (
                    xnr * ymr - xni * ymi
                )  # w = xm*yn + xn*ym
                wi = (xmr * yni + xmi * ynr) + (xnr * ymi + xni * ymr)

                # A = 2 p conj(xs) + w conj(ys),  B = w conj(xs) + 2 q conj(ys)
                # (the factors 2 are additions: an integer literal would promote
                # single-precision arrays to double precision)
                p2r = pr + pr
                p2i = pi + pi
                q2r = qr + qr
                q2i = qi + qi
                ar = (p2r * xsr - p2i * xsi) + (wr * ysr - wi * ysi)
                ai = (p2r * xsi + p2i * xsr) + (wr * ysi + wi * ysr)
                br = (wr * xsr - wi * xsi) + (q2r * ysr - q2i * ysi)
                bi = (wr * xsi + wi * xsr) + (q2r * ysi + q2i * ysr)

                axr[t] += cr * ar - ci * ai
                axi[t] += cr * ai + ci * ar
                ayr[t] += cr * br - ci * bi
                ayi[t] += cr * bi + ci * br

        # ordered terms
        for k in range(len(ordM)):
            om = t0 + D + ordM[k]
            on = t0 + D + ordN[k]
            os_ = t0 + D + ordM[k] + ordN[k]
            cr = ordR[k]
            ci = ordI[k]
            for t in range(nt):
                xnr = xr[on + t]
                xni = xi[on + t]
                ynr = yr[on + t]
                yni = yi[on + t]
                xsr = xr[os_ + t]
                xsi = -xi[os_ + t]
                ysr = yr[os_ + t]
                ysi = -yi[os_ + t]

                sr = (xnr * xsr - xni * xsi) + (ynr * ysr - yni * ysi)
                si = (xnr * xsi + xni * xsr) + (ynr * ysi + yni * ysr)
                tr = cr * sr - ci * si
                ti = cr * si + ci * sr

                xmr = xr[om + t]
                xmi = xi[om + t]
                ymr = yr[om + t]
                ymi = yi[om + t]
                axr[t] += tr * xmr - ti * xmi
                axi[t] += tr * xmi + ti * xmr
                ayr[t] += tr * ymr - ti * ymi
                ayi[t] += tr * ymi + ti * ymr

        for t in range(nt):
            dxr[t0 + t] = axr[t]
            dxi[t0 + t] = axi[t]
            dyr[t0 + t] = ayr[t]
            dyi[t0 + t] = ayi[t]

    return dxr, dxi, dyr, dyi


@njit(parallel=True, fastmath=True, cache=True)
def _xpmKernel(xr, xi, yr, yi, m, cr, ci, spmI, D, N):
    r"""
    Calculate the cross-phase and self-phase modulation terms of the perturbation model.

    Parameters
    ----------
    xr, xi, yr, yi : np.array
        Real and imaginary parts of the signals of the two polarizations, zero-padded
        with D samples at each end.
    m, cr, ci : np.array
        Offsets and real and imaginary parts of the coefficients :math:`C_{ixpm}[m, 0]`.
    spmI : float
        Imaginary part of the self-phase modulation coefficient.
    D : int
        Number of zeros at each end of the signals.
    N : int
        Number of symbols.

    Returns
    -------
    phiX, phiY : np.array
        Phase rotations of the two polarizations [rad].
    dxr, dxi, dyr, dyi : np.array
        Real and imaginary parts of the additive terms of the two polarizations.

    Notes
    -----
    The terms are defined in :func:`calcNLINperturbation`. The computational cost is
    :math:`\mathcal{O}(L)` operations per symbol.
    """
    phiX = np.zeros(N)
    phiY = np.zeros(N)
    dxr = np.zeros(N)
    dxi = np.zeros(N)
    dyr = np.zeros(N)
    dyi = np.zeros(N)

    for t in prange(N):
        p = t + D

        sx = 0.0
        sy = 0.0
        axr = 0.0
        axi = 0.0
        ayr = 0.0
        ayi = 0.0
        for k in range(len(m)):
            q = p + m[k]

            # phase rotations: powers of the neighboring symbols
            px = xr[q] * xr[q] + xi[q] * xi[q]
            py = yr[q] * yr[q] + yi[q] * yi[q]
            sx += ci[k] * (px + px + py)
            sy += ci[k] * (py + py + px)

            # additive terms: a = sum of c * x[q] * conj(y[q]) for the polarization X, and
            # of c * y[q] * conj(x[q]) for the polarization Y
            wr = xr[q] * yr[q] + xi[q] * yi[q]
            wi = xi[q] * yr[q] - xr[q] * yi[q]
            axr += cr[k] * wr - ci[k] * wi
            axi += cr[k] * wi + ci[k] * wr
            ayr += cr[k] * wr + ci[k] * wi
            ayi += ci[k] * wr - cr[k] * wi

        # self-phase modulation: power of the current symbol
        p0 = xr[p] * xr[p] + xi[p] * xi[p] + yr[p] * yr[p] + yi[p] * yi[p]
        phiX[t] = sx + p0 * spmI
        phiY[t] = sy + p0 * spmI

        # the additive terms are multiplied by the current symbol of the other polarization
        dxr[t] = yr[p] * axr - yi[p] * axi
        dxi[t] = yr[p] * axi + yi[p] * axr
        dyr[t] = xr[p] * ayr - xi[p] * ayi
        dyi[t] = xr[p] * ayi + xi[p] * ayr

    return phiX, phiY, dxr, dxi, dyr, dyi


def _nlinPerturbation(C_ifwm, C_ixpm, C_ispm, x, y, ind, prec, block=256):
    """
    Calculate the first-order perturbations using a given set of coefficients.

    Parameters
    ----------
    C_ifwm, C_ixpm : np.array of shape (2L+1, 2L+1)
        Coefficients of the intrachannel FWM and XPM terms.
    C_ispm : complex
        Coefficient of the intrachannel SPM term.
    x, y : np.array of shape (N,)
        Signals of the two polarizations.
    ind : np.array of int
        Flat (row-major) indexes of the coefficients used in the calculation.
    prec : data type
        Precision of the additive terms.
    block : int, optional
        Number of symbols of the blocks processed in parallel. [default: 256]

    Returns
    -------
    dx, dy : np.array of shape (N,)
        Additive perturbations of the two polarizations.
    phi_x, phi_y : np.array of shape (N,)
        Phase rotations of the two polarizations [rad].

    Notes
    -----
    The coefficient at the position :math:`(i, j)` of the matrices multiplies the symbols at
    the offsets :math:`m = j - L` and :math:`n = L - i`. The model is described in
    :func:`calcNLINperturbation`.
    """
    L = (C_ifwm.shape[0] - 1) // 2
    D = 2 * L
    n_ = 2 * L + 1
    N = len(x)
    dtype = np.finfo(prec).dtype
    ii, jj = np.divmod(np.asarray(ind), n_)

    # normalize power, split in real and imaginary parts, and zero-pad
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    y = y / np.sqrt(np.mean(np.abs(y) ** 2))
    xr, xi, yr, yi = (np.zeros(N + 2 * D, dtype=dtype) for _ in range(4))
    xr[D : D + N], xi[D : D + N] = x.real, x.imag
    yr[D : D + N], yi[D : D + N] = y.real, y.imag

    # four-wave mixing terms
    (sM, sN, sC), (oM, oN, oC) = _pairTerms(C_ifwm, ii, jj, L)
    dxr, dxi, dyr, dyi = _fwmKernel(
        xr, xi, yr, yi,
        sM.astype(np.int64), sN.astype(np.int64), sC.real.astype(dtype), sC.imag.astype(dtype),
        oM.astype(np.int64), oN.astype(np.int64), oC.real.astype(dtype), oC.imag.astype(dtype),
        D, N, block,
    )  # fmt: skip
    # cross-phase and self-phase modulation terms. The coefficients of the row L (n = 0) are
    # sufficient, since those of the column L (m = 0) are the same
    row = ii == L
    cx = C_ixpm[ii, jj][row]
    x64, xi64, y64, yi64 = (a.astype(np.float64) for a in (xr, xi, yr, yi))
    phi_x, phi_y, pxr, pxi, pyr, pyi = _xpmKernel(
        x64, xi64, y64, yi64,
        (jj - L)[row].astype(np.int64), cx.real.copy(), cx.imag.copy(),
        float(np.imag(C_ispm)), D, N,
    )  # fmt: skip

    dx = (dxr + pxr) + 1j * (dxi + pxi)
    dy = (dyr + pyr) + 1j * (dyi + pyi)

    return dx.astype(prec), dy.astype(prec), phi_x, phi_y


def calcNLINperturbation(C_ifwm, C_ixpm, C_ispm, x, y, prec=np.complex64):
    r"""
    Fast calculation of the first-order perturbation model.

    Parameters
    ----------
    C_ifwm : np.array of shape (2L+1, 2L+1)
        Nonlinear coefficient matrix for intrachannel four-wave mixing (IFWM).

    C_ixpm : np.array of shape (2L+1, 2L+1)
        Nonlinear coefficient matrix for intrachannel cross-phase modulation (IXPM).

    C_ispm : float
        Scalar nonlinear coefficient for intrachannel self-phase modulation (SPM).

    x : np.array of shape (N,)
        Input signal for polarization X (complex-valued).

    y : np.array of shape (N,)
        Input signal for polarization Y (complex-valued).

    prec : data-type, optional
        Precision of the computation (`np.complex64` or `np.complex128`), by default `np.complex64`.

    Returns
    -------
    dx : np.array of shape (N,)
        Nonlinear perturbation waveform for polarization X.

    dy : np.array of shape (N,)
        Nonlinear perturbation waveform for polarization Y.

    phi_ixpm_x : np.array of shape (N,)
        Phase rotation due to cross-phase modulation affecting polarization X.

    phi_ixpm_y : np.array of shape (N,)
        Phase rotation due to cross-phase modulation affecting polarization Y.

    Notes
    -----
    The signals are normalized to unit average power (the inputs are not modified).
    Denoting :math:`x_k = x[t+k]` and :math:`y_k = y[t+k]` (zero outside of the
    signal), the perturbations of the symbol :math:`t` of the polarization X are

    .. math::
        \delta_x[t] = \sum_{m,n} C_{ifwm}[m,n]\left(x_n x^*_{m+n} + y_n y^*_{m+n}\right)x_m
        + y_0\sum_{m} C_{ixpm}[m,0]\,y^*_m x_m, \tag{1}

    .. math::
        \phi_x[t] = \mathrm{Im}\left\{\sum_{m} C_{ixpm}[m,0]\left(2|x_m|^2 + |y_m|^2\right)
        + C_{ispm}\left(|x_0|^2 + |y_0|^2\right)\right\}, \tag{2}

    with :math:`-L \leq m, n \leq L`, and the expressions for the polarization Y are
    obtained by exchanging :math:`x` and :math:`y`. This is the additive-multiplicative
    model of [1]: among the terms :math:`C[m,n]\left(x_n x^*_{m+n} + y_n y^*_{m+n}\right)x_m` of
    the first-order perturbation, the ones proportional to the current symbol
    :math:`x_0` and to the power of other symbols are a rotation of its phase, and are
    collected in Eq. (2). The remaining ones are in Eq. (1). The coefficient :math:`C[m,n]`
    is stored in the row :math:`L - n` and column :math:`m + L` of the matrices.

    The cost is :math:`\mathcal{O}(NL^2)`, dominated by the four-wave mixing sum of
    Eq. (1). It is evaluated in parallel by compiled kernels (cached on disk after the
    first call) that process the symbols in blocks, and that compute the terms
    :math:`(m,n)` and :math:`(n,m)` together, since :math:`C_{ifwm}[m,n] =
    C_{ifwm}[n,m]`. The additive terms are computed with the precision `prec`,
    while the phase rotations are always double-precision.

    References
    ----------
    [1] Z. Tao, et al., "Analytical Intrachannel Nonlinear Models to Predict the Nonlinear Noise Waveform," Journal of Lightwave Technology, vol. 33, no. 10, pp. 2111-2119, 2015.

    [2] E. P. da Silva, et al., "Perturbation-Based FEC-Assisted Iterative Nonlinearity Compensation for WDM Systems," Journal of Lightwave Technology, vol. 37, no. 3, pp. 875-881, 2019.
    """
    L = (C_ifwm.shape[0] - 1) // 2
    ind = np.arange((2 * L + 1) ** 2)

    return _nlinPerturbation(C_ifwm, C_ixpm, C_ispm, x, y, ind, prec)


def calcNLINperturbationSimplified(
    C_ifwm, C_ixpm, C_ispm, x, y, coeffTol=-20, prec=np.complex64
):
    r"""
    Fast calculation of the first-order perturbation model with reduced number of coefficients.

    Parameters
    ----------
    C_ifwm : np.array of shape (2L+1, 2L+1)
        Nonlinear coefficient matrix for intrachannel four-wave mixing (IFWM).

    C_ixpm : np.array of shape (2L+1, 2L+1)
        Nonlinear coefficient matrix for intrachannel cross-phase modulation (IXPM).

    C_ispm : float
        Scalar nonlinear coefficient for intrachannel self-phase modulation (SPM).

    x : np.array of shape (N,)
        Input signal for polarization X (complex-valued).

    y : np.array of shape (N,)
        Input signal for polarization Y (complex-valued).

    coeffTol : float, optional
        Coefficient magnitude tolerance in dB, relative to the largest coefficient.
        Only the coefficients whose magnitude is above this threshold are used in the
        calculation, which reduces its computational complexity. Default is -20 dB.

    prec : dtype, optional
        The precision of the computation. Default is `np.complex64`.

    Returns
    -------
    dx : np.array of shape (N,)
        Nonlinear perturbation waveform for polarization X.

    dy : np.array of shape (N,)
        Nonlinear perturbation waveform for polarization Y.

    phi_ixpm_x : np.array of shape (N,)
        Phase rotation due to cross-phase modulation affecting polarization X.

    phi_ixpm_y : np.array of shape (N,)
        Phase rotation due to cross-phase modulation affecting polarization Y.

    nReducedCoeffs : int
        Number of coefficients used in the calculation.

    reductionFactor : float
        Percentage of the coefficients of the full model that were discarded.

    Notes
    -----
    The model is the one of :func:`calcNLINperturbation` (see Eqs. (1) and (2)
    there), with the sums restricted to the :math:`n_c` largest coefficients of
    :math:`C = C_{ifwm} + C_{ixpm}`, with the SPM coefficient in the central position
    :math:`(m,n) = (0,0)`. The computational cost is proportional to :math:`n_c`. The
    self-phase term of Eq. (2) is always included.

    References
    ----------
    [1] Z. Tao, et al., "Analytical Intrachannel Nonlinear Models to Predict the Nonlinear Noise Waveform," Journal of Lightwave Technology, vol. 33, no. 10, pp. 2111-2119, 2015.

    [2] E. P. da Silva, et al., "Perturbation-Based FEC-Assisted Iterative Nonlinearity Compensation for WDM Systems," Journal of Lightwave Technology, vol. 37, no. 3, pp. 875-881, 2019.
    """
    L = (C_ifwm.shape[0] - 1) // 2

    # coefficient reduction
    C = C_ifwm + C_ixpm
    C[L, L] = C_ispm
    absC = np.abs(C).flatten()
    with np.errstate(divide="ignore"):
        nReducedCoeffs = int(np.sum(20 * np.log10(absC / np.max(absC)) > coeffTol))
    indSort = np.argsort(-absC)[:nReducedCoeffs]
    reductionFactor = np.round(100 * (1 - nReducedCoeffs / len(absC)), 2)

    dx, dy, phi_ixpm_x, phi_ixpm_y = _nlinPerturbation(
        C_ifwm, C_ixpm, C_ispm, x, y, indSort, prec
    )

    return dx, dy, phi_ixpm_x, phi_ixpm_y, nReducedCoeffs, reductionFactor


def calcNLINneighborTerms(C, x, y, prec=np.complex64, nBlocks=8):
    r"""
    Calculate the perturbation terms of Nyquist pulses that are not in the model of Gaussian pulses.

    Parameters
    ----------
    C : np.array of shape (2P+1, 2L+1, 2L+1)
        Perturbation coefficients calculated by :func:`calcPertCoeffRRC`.
    x, y : np.array of shape (N,)
        Signals of the two polarizations (complex-valued).
    prec : data-type, optional
        Precision of the computation (`np.complex64` or `np.complex128`), by default `np.complex64`.
    nBlocks : int, optional
        Number of blocks of symbols processed at a time. [default: 8]

    Returns
    -------
    dx, dy : np.array of shape (N,)
        Additive perturbations of the two polarizations.

    Notes
    -----
    The signals are normalized to unit average power (the inputs are not modified). With the
    notation of :func:`calcNLINperturbation`, the perturbation of the polarization X is

    .. math::
        \delta_x[t] = \sum_{p \neq 0}\sum_{m,n} C_p[m,n]
        \left(x_n x^*_{m+n+p} + y_n y^*_{m+n+p}\right)x_m, \tag{1}

    to be added to the terms with :math:`p = 0`, which are calculated by
    :func:`calcNLINperturbation`. For example, for :math:`p = 1`, the symbols 2 and 3 also
    interact with the symbol 6, and not only with the symbol 5.

    Defining :math:`s_q[t] = x_tx^*_{t+q} + y_ty^*_{t+q}`, Eq. (1) is written as

    .. math::
        \delta_x[t] = \sum_m x_m\sum_{p \neq 0}\left(\sum_n C_p[m,n]\,s_{m+p}[t+n]\right), \tag{2}

    where the sum over :math:`n` is a filter applied to :math:`s_{m+p}`. The filters are
    implemented with FFTs in blocks of symbols (overlap-save method), and the cost is
    :math:`\mathcal{O}(NLP)` products, besides :math:`\mathcal{O}(L)` FFTs of the signals.

    **Average power.** Some of the terms contain the power of a symbol, e.g.
    :math:`|x_m|^2x_{-p}` for :math:`n = -p`. Their average is proportional to
    :math:`x_{-p}`, i.e. it is a linear intersymbol interference. The average power only
    rotates the phase of the whole signal, and this interference is zero if all the
    symbols are included in the sums. However, that is not the case if the sums are truncated to
    :math:`|m|, |n| \leq L`. Therefore, the average power is subtracted from these terms.

    References
    ----------
    [1] Z. Tao, et al., "Analytical Intrachannel Nonlinear Models to Predict the Nonlinear Noise Waveform," Journal of Lightwave Technology, vol. 33, no. 10, pp. 2111-2119, 2015.
    """
    P, L = (C.shape[0] - 1) // 2, (C.shape[1] - 1) // 2
    N = len(x)
    offsets = np.arange(-L, L + 1)
    neighbors = [p for p in range(-P, P + 1) if p != 0]

    nfft = next_fast_len(max(1024, 8 * L))
    blockSize = nfft - 2 * L  # number of valid outputs of each block
    pad = 2 * L + P

    # normalize power and pad with zeros, up to an integer number of blocks
    signals = np.zeros((2, 2 * pad + N + nfft), dtype=prec)
    for k, signal in enumerate((x, y)):
        signals[k, pad : pad + N] = signal / np.sqrt(np.mean(np.abs(signal) ** 2))

    # frequency responses of the filters, h[-n] = C_p[m, n]
    responses = np.zeros((2 * P + 1, 2 * L + 1, nfft), dtype=complex)
    responses[:, :, -offsets[::-1] % nfft] = C.transpose(0, 2, 1)
    responses = fft(responses, axis=-1, workers=-1).astype(prec)

    delta = np.zeros((2, N + nfft), dtype=prec)
    starts = np.arange(0, N, blockSize)
    for first in range(0, len(starts), nBlocks):
        # position of each output symbol (one row for each block), and of the filter inputs
        outputs = starts[first : first + nBlocks, None] + np.arange(blockSize)
        inputs = starts[first : first + nBlocks, None] + pad - L + np.arange(nfft)

        # spectra of s_q for each q = m + p
        spectra = {}
        for q in range(-L - P, L + P + 1):
            s = np.sum(signals[:, inputs] * signals[:, inputs + q].conj(), axis=0)
            if q == 0:
                s -= 2  # average power of the two polarizations
            spectra[q] = fft(s, axis=-1, workers=-1)

        for m in offsets:
            filtered = sum(spectra[m + p] * responses[p + P, m + L] for p in neighbors)
            filtered = ifft(filtered, axis=-1, workers=-1)[:, L : L + blockSize]
            delta[:, outputs] += filtered * signals[:, outputs + pad + m]

    delta = delta[:, :N]
    for p in neighbors:
        if abs(p) <= L:
            # terms |x_m|^2 x_{-p}, of the offset n = -p
            average = np.sum(C[p + P, L + p])
            delta -= (average * signals[:, pad - p : pad - p + N]).astype(prec)

    return delta[0], delta[1]


def perturbationNLIN(Ein, param):
    r"""
    Calculate the intrachannel NLIN via first-order perturbation models.

    Parameters
    ----------
    Ein : np.array of shape (N, 2)
        Input signal for dual-polarization (complex-valued).
        The first column represents the X polarization, and the second column represents the Y polarization.
        The power of each polarization is normalized to one **in place**.

    param : optic.utils.parameters object
        Object with physical/simulation parameters of the optical channel. The
        parameters that were not provided are set to their default values.

        - param.D : chromatic dispersion parameter [ps/nm/km] [default: 17 ps/nm/km]
        - param.alpha : fiber attenuation parameter [dB/km] [default: 0.2 dB/km]
        - param.lspan : span length [km] [default: 50 km]
        - param.length : total fiber length [km] [default: 800 km]
        - param.pulseType : 'rrc' for root-raised cosine (Nyquist) pulses or 'gaussian' for Gaussian pulses [default: 'rrc']
        - param.pulseWidth : width of the pulses (fraction of symbol period), only for Gaussian pulses [default: 0.5]
        - param.rollOff : roll-off factor of the RRC pulses [default: 0.01]
        - param.nNeighbors : number of neighboring terms of the RRC pulses at each side, see :func:`calcNLINneighborTerms` [default: 3]
        - param.gamma : fiber nonlinear coefficient [1/W/km] [default: 1.3 1/W/km]
        - param.Fc : carrier frequency [Hz] [default: 193.1e12 Hz]
        - param.powerWeighted : power-weighted coefficient calculation? Boolean variable, only for Gaussian pulses [default: False]
        - param.Rs : symbol rate [baud] [default: 32e9 baud]
        - param.matrixOrder : nonlinear memory matrix order [default: 25]
        - param.mode : 'AM' for standard perturbation calculation or 'AMR' for reduced complexity calculation [default: 'AM']
        - param.Pin : launch power per channel [dBm] [default: 0 dBm]
        - param.coeffTol : threshold for ignoring small perturbation coefficients [dB] [default: -20 dB]
        - param.prec : numerical precision [default: np.complex128]

    Returns
    -------
    nlin : np.array of shape (N, 2)
        Nonlinear perturbation for dual-polarization signals.
        The first column represents the X polarization, and the second column represents the Y polarization.

    Notes
    -----
    The perturbations :math:`\delta` and :math:`\phi` of :func:`calcNLINperturbation`
    (or :func:`calcNLINperturbationSimplified`, if ``param.mode = 'AMR'``) are scaled with the peak
    power :math:`P` of the launched signal, which is half of the launch power
    :math:`P_{in}` (in W), and the nonlinear perturbation
    of the polarization X is

    .. math::
        \mathrm{nlin}_x[t] = \sqrt{P}\,x[t]\left(e^{j P \phi_x[t]} - 1\right)
        + P^{3/2}\delta_x[t]\,e^{j P \phi_x[t]},

    where :math:`x` is the normalized signal (and similarly for the polarization Y).

    By default (``param.pulseType = 'rrc'``), the coefficients are calculated by
    :func:`calcPertCoeffRRC`. The ones with :math:`p = 0` are used as described above, and
    the terms of :func:`calcNLINneighborTerms` are added to :math:`\delta`. This option is more
    accurate for signals with Nyquist pulse shaping, and always takes into account the power
    profile of the spans. Most of its advantage comes from the neighboring terms.

    With ``param.pulseType = 'gaussian'``, the coefficients are calculated by
    :func:`calcPertCoeffMatrix`, and there are no neighboring terms.

    References
    ----------
    [1] Z. Tao, et al., "Analytical Intrachannel Nonlinear Models to Predict the Nonlinear Noise Waveform," Journal of Lightwave Technology, vol. 33, no. 10, pp. 2111-2119, 2015.

    [2] E. P. da Silva, et al., "Perturbation-Based FEC-Assisted Iterative Nonlinearity Compensation for WDM Systems," Journal of Lightwave Technology, vol. 37, no. 3, pp. 875-881, 2019.
    """
    param.D = getattr(param, "D", 17)  # Dispersion parameter (ps/nm/km)
    param.alpha = getattr(param, "alpha", 0.2)  # Attenuation (dB/km)
    param.lspan = getattr(param, "lspan", 50)  # Span length (km)
    param.length = getattr(param, "length", 800)  # Total length (km)
    param.pulseWidth = getattr(
        param, "pulseWidth", 0.5
    )  # Pulse width (fraction of symbol period)
    param.pulseType = getattr(param, "pulseType", "rrc")  # Pulse shape
    param.rollOff = getattr(param, "rollOff", 0.01)  # Roll-off factor (RRC pulses)
    param.nNeighbors = getattr(param, "nNeighbors", 3)  # Neighboring terms (RRC pulses)
    param.gamma = getattr(param, "gamma", 1.3)  # Nonlinear coefficient (1/W/km)
    param.Fc = getattr(param, "Fc", 193.1e12)  # Carrier frequency (Hz)
    param.powerWeighted = getattr(
        param, "powerWeighted", False
    )  # Power-weighted calculation (bool)
    param.Rs = getattr(param, "Rs", 32e9)  # Symbol rate (baud)
    param.matrixOrder = getattr(param, "matrixOrder", 25)  # Matrix order (int)
    mode = getattr(param, "mode", "AM")  # Dispersion parameter (ps/nm/km)
    prec = getattr(
        param, "prec", np.complex128
    )  # Precision of the computation (complex64 or complex128)

    coeffTol = getattr(param, "coeffTol", -20)
    Pin = getattr(param, "Pin", 0)  # Power (dBm)

    Plaunch = dBm2W(Pin)  # Launch power (W)
    PeakPower = 0.5 * Plaunch  # Peak power (W)

    Ein[:, 0] = pnorm(Ein[:, 0])
    Ein[:, 1] = pnorm(Ein[:, 1])

    # Calculate the perturbation coefficients matrix
    if param.pulseType == "rrc":
        if param.powerWeighted:
            logging.warning(
                "param.powerWeighted is only used with param.pulseType = 'gaussian'. "
                "The power profile is always included for RRC pulses."
            )
        C = calcPertCoeffRRC(param)
        C_ifwm, C_ixpm, C_ispm = _splitCoefficients(C[param.nNeighbors])
    elif param.pulseType == "gaussian":
        _, C_ifwm, C_ixpm, C_ispm = calcPertCoeffMatrix(param)
    else:
        logging.error("Unknown pulse type: %s. Use 'gaussian' or 'rrc'.", param.pulseType)
        return None

    nlin = np.zeros((len(Ein), 2), dtype=Ein.dtype)
    if mode == "AM":
        # Calculate the perturbation-based additive and multiplicative NLIN
        dx, dy, phi_ixpm_x, phi_ixpm_y = calcNLINperturbation(
            C_ifwm, C_ixpm, C_ispm, Ein[:, 0], Ein[:, 1], prec
        )
    elif mode == "AMR":
        # Calculate the perturbation-based additive and multiplicative NLIN with reduced complexity
        dx, dy, phi_ixpm_x, phi_ixpm_y, nReducedCoeffs, reductionFactor = (
            calcNLINperturbationSimplified(
                C_ifwm, C_ixpm, C_ispm, Ein[:, 0], Ein[:, 1], coeffTol, prec
            )
        )
        logging.info(
            f"Reduced complexity perturbation calculation: {nReducedCoeffs} coefficients used, reduction factor: {reductionFactor:.2f}%"
        )

    if param.pulseType == "rrc" and param.nNeighbors > 0:
        dxNeighbors, dyNeighbors = calcNLINneighborTerms(C, Ein[:, 0], Ein[:, 1], prec)
        dx = dx + dxNeighbors
        dy = dy + dyNeighbors

    # Scale the perturbation results according to the peak power
    deltaX = PeakPower ** (3 / 2) * dx
    deltaY = PeakPower ** (3 / 2) * dy
    phiX = PeakPower * phi_ixpm_x
    phiY = PeakPower * phi_ixpm_y

    # Calculate the nonlinear perturbation for each polarization
    nlin[:, 0] = np.sqrt(PeakPower) * Ein[:, 0] * (
        np.exp(1j * phiX) - 1
    ) + deltaX * np.exp(1j * phiX)
    nlin[:, 1] = np.sqrt(PeakPower) * Ein[:, 1] * (
        np.exp(1j * phiY) - 1
    ) + deltaY * np.exp(1j * phiY)

    return nlin
