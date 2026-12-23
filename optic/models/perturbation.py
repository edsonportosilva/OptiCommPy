"""
=======================================================================================
Perturbation models for fiber nonlinear interference (:mod:`optic.models.perturbation`)
=======================================================================================

.. autosummary::
   :toctree: generated/

   calcPertCoeffMatrix                 -- Calculate the coefficients for the intrachannel nonlinear first-order perturbation model.
   calcNLINperturbation                -- Fast calculation of the first-order perturbation model.
   calcNLINperturbationSimplified      -- Fast calculation of the first-order perturbation model with reduced number of coefficients.
   perturbationNLIN                    -- Calculate the intrachannel NLIN via first-order perturbation models.

"""

"""Perturbation models for NLIN calculation."""
import logging

import numpy as np
from numba import njit, prange
from scipy.constants import c as c_light
from scipy.integrate import quad, quad_vec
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
        - param.powerWeightN : power-weighting order [default: 10]
        - param.matrixOrder : nonlinear memory matrix order [default: 25]

    Returns
    -------
    C : np.array of shape (2L+1, 2L+1)
        Matrix of perturbation coefficients for nonlinear impairments.
    C_ifwm : np.array of shape (2L+1, 2L+1)
        Nonlinear coefficient matrix for intrachannel four-wave mixing (IFWM).
    C_ixpm : np.array of shape (2L+1, 2L+1)
        Nonlinear coefficient matrix for intrachannel cross-phase modulation (IXPM).
    C_ispm : float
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
    the fiber loss by its average over the span. With ``param.powerWeighted = True``, the
    IFWM coefficients take into account the power profile :math:`p(z)` of each span,

    .. math::
        C_{ifwm}[m,n] = j\kappa\frac{L_{span}}{L_{eff}}\int_0^{L_t}\frac{p(z)}{z}
        \exp\left(\frac{jmnT^2}{\beta_2 z}\right)dz, \qquad
        p(z) = \left[1 + \frac{\alpha(z - z_s)}{N}\right]^{-N}, \tag{5}

    where :math:`z_s` is the beginning of the span and :math:`N` is ``param.powerWeightN``.
    The function :math:`p(z)` tends to the exponential decay :math:`e^{-\alpha(z - z_s)}` as
    :math:`N` increases, and Eq. (5) is equal to Eq. (1) if :math:`p(z)` is replaced by its
    average. The IXPM and ISPM coefficients are the same in both calculations.

    In the matrices, the coefficient at the row :math:`i` and column :math:`j`
    corresponds to the symbol offsets :math:`n = L - i` and :math:`m = j - L`
    (:math:`L` is ``param.matrixOrder``), see :func:`calcNLINperturbation`. The IFWM
    coefficients depend only on the product :math:`mn`, so that
    :math:`C_{ifwm}[m,n] = C_{ifwm}[n,m]`, and the IXPM coefficients are non-zero only in the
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
    powerWeightN = getattr(param, "powerWeightN", 10)  # Power-weighted order (int)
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
    Leff = (1 - np.exp(-alpha * lspan)) / alpha
    nSpans = int(length / lspan)

    # Matrix indices
    mValues = np.arange(-matrixOrder, matrixOrder + 1)
    M, N = np.meshgrid(mValues, mValues[::-1])

    # Calculate C_ispm
    constantIntegral = pulseWidth**4 / (3 * beta2**2)
    C_ispm, _ = quad(_ispmIntegrand, 0, length, args=(constantIntegral,))

    # Calculate C_ifwm
    if powerWeighted:
        log.info("Calculating matrix of perturbation coefficients (power-weighted)...")
        C_ifwm = _powerWeightedIFWM(
            M * N, symbolPeriod**2 / beta2, alpha, lspan, nSpans, powerWeightN
        )
    else:
        log.info("Calculating matrix of perturbation coefficients (standard)...")
        C_ifwm = exp1(-1j * M * N * symbolPeriod**2 / (beta2 * length))

    # Calculate C_ixpm
    C_ixpm = 0.5 * exp1(
        (N - M) ** 2
        * symbolPeriod**2
        * pulseWidth**2
        / (3 * np.abs(beta2) ** 2 * length**2)
    )

    # the IFWM terms have mn != 0, and the IXPM terms have mn = 0, except m = n = 0
    isIFWM = M * N != 0
    C_ifwm[~isIFWM] = 0
    C_ixpm[isIFWM | (M == N)] = 0

    # Scale the matrices
    scaleFactor = (
        1j
        * (8 / 9)
        * gamma
        * pulseWidth**2
        / (np.sqrt(3) * np.abs(beta2))
        * Leff
        / lspan
    )
    if powerWeighted:
        # the power profile is already included, instead of its average Leff / lspan
        C_ifwm = scaleFactor * lspan / Leff * C_ifwm
    else:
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


def _powerWeightedIFWM(mn, phaseCoeff, alpha, lspan, nSpans, N):
    r"""
    Calculate the integral of the IFWM coefficients, weighted by the power profile of the spans.

    Parameters
    ----------
    mn : np.array of int
        Products of the symbol offsets m and n.
    phaseCoeff : float
        Ratio :math:`T^2/\beta_2` between the square of the symbol period and the dispersion
        parameter [km].
    alpha : float
        Fiber attenuation coefficient [1/km].
    lspan : float
        Span length [km].
    nSpans : int
        Number of spans.
    N : int
        Order of the approximation of the power profile.

    Returns
    -------
    np.array of complex
        Integral in Eq. (5) of :func:`calcPertCoeffMatrix` for each element of `mn`, and zero
        where `mn` is zero.

    Notes
    -----
    With :math:`x = |mn|T^2/|\beta_2|`, the integral to be calculated is

    .. math::
        I(x) = \int_0^{L_t}\frac{p(z)}{z}e^{jx/z}dz. \tag{1}

    The result for the opposite sign of the phase is the complex conjugate of :math:`I(x)`.

    In the first span, the integrand oscillates infinitely many times as :math:`z \to 0`.
    With the change of variable :math:`t = 1/z`, the integral is calculated from
    :math:`t = 1/L_{span}` to infinity. Since the integrand is an analytic function, the path
    can be moved to the complex plane, :math:`t = 1/L_{span} + jv/x`, where the
    oscillation :math:`e^{jxt}` becomes the exponential decay :math:`e^{-v}` (see
    :func:`_firstSpanIntegrand`).

    In the other spans, the number of oscillations is finite, and the integral is calculated
    directly (see :func:`_nextSpansIntegral`).

    This integral can also be written in terms of incomplete gamma functions of complex
    argument [1], but that expression is a sum of large terms of alternating signs, which
    is not accurate in double precision.

    References
    ----------
    [1] Z. Tao, et al., "Analytical Intrachannel Nonlinear Models to Predict the Nonlinear Noise Waveform," Journal of Lightwave Technology, vol. 33, no. 10, pp. 2111-2119, 2015.
    """
    # the integral depends only on |mn|: calculate it once for each value
    absProducts, ind = np.unique(np.abs(mn), return_inverse=True)
    x = absProducts[absProducts > 0] * np.abs(phaseCoeff)

    integral, _ = quad_vec(
        _firstSpanIntegrand, 0, np.inf, epsrel=1e-10, args=(x, alpha, lspan, N)
    )
    integral = np.exp(1j * x / lspan) * integral
    integral += _nextSpansIntegral(x, alpha, lspan, nSpans, N)

    values = np.zeros(len(absProducts), dtype=complex)
    values[absProducts > 0] = integral
    values = values[ind].reshape(mn.shape)

    return np.where(mn * phaseCoeff < 0, values.conj(), values)


def _firstSpanIntegrand(v, x, alpha, lspan, N):
    r"""
    Integrand of the first span in :func:`_powerWeightedIFWM`, along the complex path.

    Parameters
    ----------
    v : float
        Integration variable, :math:`z = 1/(1/L_{span} + jv/x)`.
    x : np.array
        Phase coefficients :math:`|mn|T^2/|\beta_2|` [km].
    alpha : float
        Fiber attenuation coefficient [1/km].
    lspan : float
        Span length [km].
    N : int
        Order of the approximation of the power profile.

    Returns
    -------
    np.array of complex
        Integrand for each element of `x`, without the constant factor
        :math:`e^{jx/L_{span}}`.
    """
    xt = x / lspan + 1j * v  # x / z

    return 1j * np.exp(-v) / xt * (1 + alpha * x / xt / N) ** -N


def _nextSpansIntegral(x, alpha, lspan, nSpans, N, nNodes=32, maxPhase=40):
    r"""
    Calculate the integral of the spans after the first one in :func:`_powerWeightedIFWM`.

    Parameters
    ----------
    x : np.array
        Phase coefficients :math:`|mn|T^2/|\beta_2|` [km].
    alpha : float
        Fiber attenuation coefficient [1/km].
    lspan : float
        Span length [km].
    nSpans : int
        Number of spans.
    N : int
        Order of the approximation of the power profile.
    nNodes : int, optional
        Number of points of the quadrature in each interval. [default: 32]
    maxPhase : float, optional
        Maximum phase variation of the integrand in each interval [rad]. [default: 40]

    Returns
    -------
    np.array of complex
        Integral for each element of `x`.

    Notes
    -----
    With the change of variable :math:`t = 1/z`, the integral of the span that begins at
    :math:`z_s` is

    .. math::
        \int_{1/(z_s + L_{span})}^{1/z_s}\frac{p(1/t)}{t}e^{jxt}dt,

    where the phase :math:`xt` is linear, i.e. the oscillations are uniform. Each span is
    divided in intervals of the same size, in which the phase varies at most `maxPhase` for
    the largest :math:`x`, and the Gauss-Legendre quadrature is applied to each interval.
    For example, for :math:`x = 10^4` km the phase varies 62.5 rad between
    :math:`z = 80` km and :math:`z = 160` km, and two intervals are used.
    """
    nodes, weights = np.polynomial.legendre.leggauss(nNodes)  # quadrature in [-1, 1]
    integral = np.zeros(len(x), dtype=complex)

    for zStart in lspan * np.arange(1, nSpans):
        tStart, tEnd = 1 / (zStart + lspan), 1 / zStart
        nIntervals = int(np.ceil(np.max(x) * (tEnd - tStart) / maxPhase))
        halfSize = (tEnd - tStart) / (2 * nIntervals)
        centers = tStart + halfSize * (2 * np.arange(nIntervals) + 1)

        for center in centers:
            t = center + halfSize * nodes
            profile = (1 + alpha * (1 / t - zStart) / N) ** -N
            integral += np.exp(1j * np.outer(x, t)) @ (halfSize * weights * profile / t)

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
def _xpmKernel(xr, xi, yr, yi, m1, c1i, n2, c2r, c2i, mFirst, spmI, D, N):
    r"""
    Calculate the cross-phase and self-phase modulation terms of the perturbation model.

    Parameters
    ----------
    xr, xi, yr, yi : np.array
        Real and imaginary parts of the signals of the two polarizations, zero-padded
        with D samples at each end.
    m1, c1i : np.array
        Offsets and imaginary parts of the coefficients :math:`C_{ixpm}[m, 0]`.
    n2, c2r, c2i : np.array
        Offsets and real and imaginary parts of the coefficients :math:`C_{ixpm}[0, n]`.
    mFirst : int
        Offset of the symbol used in the self-phase modulation term.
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

        # phase rotations: row L of C_ixpm (n = 0) and self-phase modulation
        sx = 0.0
        sy = 0.0
        for k in range(len(m1)):
            q = p + m1[k]
            px = xr[q] * xr[q] + xi[q] * xi[q]
            py = yr[q] * yr[q] + yi[q] * yi[q]
            sx += c1i[k] * (px + px + py)
            sy += c1i[k] * (py + py + px)
        q = p + mFirst
        pf = xr[q] * xr[q] + xi[q] * xi[q] + yr[q] * yr[q] + yi[q] * yi[q]
        phiX[t] = sx + pf * spmI
        phiY[t] = sy + pf * spmI

        # additive terms: column L of C_ixpm (m = 0)
        axr = 0.0
        axi = 0.0
        ayr = 0.0
        ayi = 0.0
        for k in range(len(n2)):
            q = p + n2[k]
            px = xr[q] * xr[q] + xi[q] * xi[q]
            py = yr[q] * yr[q] + yi[q] * yi[q]
            axr += c2r[k] * py
            axi += c2i[k] * py
            ayr += c2r[k] * px
            ayi += c2i[k] * px
        dxr[t] = xr[p] * axr - xi[p] * axi
        dxi[t] = xr[p] * axi + xi[p] * axr
        dyr[t] = yr[p] * ayr - yi[p] * ayi
        dyi[t] = yr[p] * ayi + yi[p] * ayr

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
    # cross-phase and self-phase modulation terms (only the row L and the column L of
    # C_ixpm are non-zero; the self-phase term uses the field at the offset of the
    # first coefficient)
    cx = C_ixpm[ii, jj]
    row, col = ii == L, jj == L
    x64, xi64, y64, yi64 = (a.astype(np.float64) for a in (xr, xi, yr, yi))
    phi_x, phi_y, pxr, pxi, pyr, pyi = _xpmKernel(
        x64, xi64, y64, yi64,
        (jj - L)[row].astype(np.int64), cx[row].imag.copy(),
        (L - ii)[col].astype(np.int64), cx[col].real.copy(), cx[col].imag.copy(),
        int(jj[0]) - L, float(np.imag(C_ispm)), D, N,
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
        + x_0\sum_{n} C_{ixpm}[0,n]\,|y_n|^2, \tag{1}

    .. math::
        \phi_x[t] = \mathrm{Im}\left\{\sum_{m} C_{ixpm}[m,0]\left(2|x_m|^2 + |y_m|^2\right)
        + C_{ispm}\left(|x_{-L}|^2 + |y_{-L}|^2\right)\right\}, \tag{2}

    with :math:`-L \leq m, n \leq L`, and the expressions for the polarization Y are
    obtained by exchanging :math:`x` and :math:`y`. The coefficient :math:`C[m,n]`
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
    :math:`C = C_{ifwm} + C_{ixpm}` (in which the SPM coefficient replaces the
    coefficient of the corner :math:`(m,n) = (L,-L)`). The computational cost is
    proportional to :math:`n_c`.

    The self-phase term of Eq. (2) is evaluated with the field at the offset of the
    largest retained coefficient (instead of :math:`-L`), so the phase rotations are
    not exactly those of the full model, even if all the coefficients are kept. The
    central coefficient of :math:`C` is zero, and is never retained.

    References
    ----------
    [1] Z. Tao, et al., "Analytical Intrachannel Nonlinear Models to Predict the Nonlinear Noise Waveform," Journal of Lightwave Technology, vol. 33, no. 10, pp. 2111-2119, 2015.

    [2] E. P. da Silva, et al., "Perturbation-Based FEC-Assisted Iterative Nonlinearity Compensation for WDM Systems," Journal of Lightwave Technology, vol. 37, no. 3, pp. 875-881, 2019.
    """
    L = (C_ifwm.shape[0] - 1) // 2
    D = 2 * L

    # coefficient reduction
    C = C_ifwm + C_ixpm
    C[D, D] = C_ispm
    absC = np.abs(C).flatten()
    with np.errstate(divide="ignore"):
        nReducedCoeffs = int(np.sum(20 * np.log10(absC / np.max(absC)) > coeffTol))
    indSort = np.argsort(-absC)[:nReducedCoeffs]
    reductionFactor = np.round(100 * (1 - nReducedCoeffs / len(absC)), 2)

    dx, dy, phi_ixpm_x, phi_ixpm_y = _nlinPerturbation(
        C_ifwm, C_ixpm, C_ispm, x, y, indSort, prec
    )

    return dx, dy, phi_ixpm_x, phi_ixpm_y, nReducedCoeffs, reductionFactor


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
        - param.pulseWidth : pulse width (fraction of symbol period) [default: 0.5]
        - param.gamma : fiber nonlinear coefficient [1/W/km] [default: 1.3 1/W/km]
        - param.Fc : carrier frequency [Hz] [default: 193.1e12 Hz]
        - param.powerWeighted : power-weighted coefficient calculation? Boolean variable [default: False]
        - param.Rs : symbol rate [baud] [default: 32e9 baud]
        - param.powerWeightN : power-weighting order [default: 10]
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
    (or :func:`calcNLINperturbationSimplified`, if ``param.mode = 'AMR'``), calculated
    with the coefficients of :func:`calcPertCoeffMatrix`, are scaled with the peak
    power :math:`P` of the launched signal, which is half of the launch power
    :math:`P_{in}` (in W), and the nonlinear perturbation
    of the polarization X is

    .. math::
        \mathrm{nlin}_x[t] = \sqrt{P}\,x[t]\left(e^{j P \phi_x[t]} - 1\right)
        + P^{3/2}\delta_x[t]\,e^{j P \phi_x[t]},

    where :math:`x` is the normalized signal (and similarly for the polarization Y).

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
    param.gamma = getattr(param, "gamma", 1.3)  # Nonlinear coefficient (1/W/km)
    param.Fc = getattr(param, "Fc", 193.1e12)  # Carrier frequency (Hz)
    param.powerWeighted = getattr(
        param, "powerWeighted", False
    )  # Power-weighted calculation (bool)
    param.Rs = getattr(param, "Rs", 32e9)  # Symbol rate (baud)
    param.powerWeightN = getattr(
        param, "powerWeightN", 10
    )  # Power-weighted order (int)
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
    C, C_ifwm, C_ixpm, C_ispm = calcPertCoeffMatrix(param)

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
