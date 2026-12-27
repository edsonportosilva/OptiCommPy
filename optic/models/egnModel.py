r"""
==================================================================================
Enhanced Gaussian noise (EGN) model of the fiber (:mod:`optic.models.egnModel`)
==================================================================================

.. autosummary::
   :toctree: generated/

   EGNmodelSpectrum         -- Power spectral density of the nonlinear interference with the EGN model
   linkFunctionTable        -- Tabulate the integrals of the link function of the EGN model
"""

"""Enhanced Gaussian noise (EGN) model of the nonlinear interference in optical fibers."""
import numpy as np


def EGNmodelSpectrum(
    f, Bch, Nch, wdmGridSpacing, alpha, beta2, gamma, Ls, Ns, gridDensity=1.0
):
    r"""
    Calculate the power spectral density of the nonlinear interference with the EGN model.

    Parameters
    ----------
    f : scalar or np.array
        Frequencies [Hz], relative to the center of the channel under test, within
        :math:`\pm B_{ch}/2`.
    Bch : scalar
        Bandwidth of each channel [Hz] (equal to the symbol rate for Nyquist pulses).
    Nch : int
        Number of WDM channels. The channel under test is the center one (for an even number,
        the first one above the center).
    wdmGridSpacing : scalar
        Channel spacing [Hz], not lower than Bch.
    alpha : scalar
        Power attenuation coefficient [1/km].
    beta2 : scalar
        Dispersion coefficient [s²/km].
    gamma : scalar
        Fiber nonlinear coefficient [1/W/km].
    Ls : scalar
        Span length [km].
    Ns : int
        Number of spans.
    gridDensity : scalar, optional
        Multiplies the number of points of the numerical integrations. The default is 1.

    Returns
    -------
    coeffGN : np.array
        Coefficient of the GN model, :math:`\kappa_{GN}` [1/W²/Hz].
    coeffM4 : np.array
        Coefficient of the correction with the fourth-order moment of the symbols,
        :math:`\kappa_\Phi` [1/W²/Hz].
    coeffM6 : np.array
        Coefficient of the correction with the sixth-order moment of the symbols,
        :math:`\kappa_\Psi` [1/W²/Hz].

    Notes
    -----
    For channels with the same launch power :math:`P` and modulation format, the power spectral
    density of the nonlinear interference (NLI) is

    .. math::
        G_{NLI}(f) = P^3\left[\kappa_{GN}(f) + \Phi\,\kappa_\Phi(f) + \Psi\,\kappa_\Psi(f)\right], \tag{1}

    where :math:`\Phi` and :math:`\Psi` depend on the constellation
    (see :func:`optic.comm.modulation.excessMoments`) and are zero for Gaussian symbols, for
    which the EGN model is reduced to the GN model.

    The NLI at the frequency :math:`f` is the sum of the beatings of the frequencies
    :math:`f_1`, :math:`f_2` and :math:`f_3 = f_1 + f_2 - f`. With
    :math:`x = f_1 - f` and :math:`y = f_2 - f`, the efficiency of each beating is given by the
    link function :math:`\mu(4\pi^2\beta_2xy)` (see :func:`linkFunctionTable`). The correction
    terms only exist if two or three of these frequencies belong to the same channel, since only
    the frequencies of the same channel have a statistical dependence:

    ======================================  ============================================
    Frequencies in the same channel         Correction
    ======================================  ============================================
    :math:`f_2, f_3` (or :math:`f_1, f_3`)  :math:`\Phi`, with weight 80/81 (both cases)
    :math:`f_1, f_2`                        :math:`\Phi`, with weight 16/81
    :math:`f_1, f_2, f_3`                   :math:`\Psi`, with weight 16/81
    ======================================  ============================================

    For rectangular spectra with bandwidth :math:`B_{ch}`, and denoting by :math:`C_n` the band of the
    channel :math:`n`, this gives

    .. math::
        :nowrap:

        \begin{align}
        \kappa_{GN} &= \frac{16}{27B_{ch}^3}\iint|\mu|^2\,df_1df_2, \tag{2}\\
        \kappa_\Phi &= \frac{80}{81B_{ch}^4}\sum_n\int df_1
        \left|\int_{f_2, f_3 \in C_n}\mu\,df_2\right|^2 \nonumber\\
        &\quad + \frac{16}{81B_{ch}^4}\sum_n\int df_3
        \left|\int_{f_1, f_2 \in C_n}\mu\,df_2\right|^2, \tag{3}\\
        \kappa_\Psi &= \frac{16}{81B_{ch}^5}\sum_n
        \left|\iint_{f_1, f_2, f_3 \in C_n}\mu\,df_1df_2\right|^2. \tag{4}
        \end{align}

    These expressions include all the terms of [1]: the self-channel interference (Eqs. (5)-(9)), the
    cross-channel interference (Eqs. (18) and (29)-(35)) and the multi-channel interference
    (Eqs. (36)-(41)), with the simplification of the triple and quadruple integrals
    of Appendix C. For example, for :math:`f_1` in the channel under test and :math:`f_2` and :math:`f_3`
    in another channel, Eq. (3) is the correction of the cross-phase modulation, [1], Eq. (17).

    References
    ----------
    [1] A. Carena, G. Bosco, V. Curri, Y. Jiang, P. Poggiolini, e F. Forghieri, “EGN model of non-linear fiber propagation”, Optics Express, vol. 22, nº 13, p. 16335–16362, jun. 2014, doi: 10.1364/OE.22.016335.
    """
    f = np.atleast_1d(np.asarray(f, dtype=np.float64))
    table = linkFunctionTable(alpha, gamma, Ls, Ns, gridDensity)
    C = 4 * np.pi**2 * np.abs(beta2)  # phase mismatch of a beating: phi = C*x*y [rad/km]

    # centers of the channels, relative to the channel under test
    centers = (np.arange(Nch) - Nch // 2) * wdmGridSpacing

    coeffGN, coeffM4, coeffM6 = np.zeros((3, f.size))
    for indFreq, freq in enumerate(f):
        intGN, int23, int123 = _integrateF1(
            freq, centers, Bch, wdmGridSpacing, C, table, gridDensity
        )
        int12 = _integrateF3(freq, centers, Bch, C, table, gridDensity)

        coeffGN[indFreq] = (16 / 27) * intGN / Bch**3
        coeffM4[indFreq] = ((80 / 81) * int23 + (16 / 81) * int12) / Bch**4
        coeffM6[indFreq] = (16 / 81) * int123 / Bch**5

    return coeffGN, coeffM4, coeffM6


def linkFunctionTable(alpha, gamma, Ls, Ns, gridDensity=1.0, nPeriods=100):
    r"""
    Tabulate the integrals of the link function of the EGN model.

    Parameters
    ----------
    alpha : scalar
        Power attenuation coefficient [1/km].
    gamma : scalar
        Fiber nonlinear coefficient [1/W/km].
    Ls : scalar
        Span length [km].
    Ns : int
        Number of spans.
    gridDensity : scalar, optional
        Multiplies the number of points of the table. The default is 1.
    nPeriods : int, optional
        Number of periods :math:`2\pi/L_s` of the phase mismatch in the table. The default is 100.

    Returns
    -------
    table : dict
        Phase mismatch step (`step`), link function at the origin (`mu0`), its integral
        (`intMu`), the integral of its squared magnitude (`intMu2`) and the parameters of
        the approximation used beyond the table (`alpha`, `gamma`, `meanPower`).

    Notes
    -----
    The link function is the sum of the nonlinear fields generated along the link, for a phase
    mismatch :math:`\phi` in rad/km ([1], Eqs. (10)-(12)):

    .. math::
        \mu(\phi) = \gamma\,\frac{1 - e^{-\alpha L_s}e^{j\phi L_s}}{\alpha - j\phi}
        \sum_{k=0}^{N_s-1}e^{jk\phi L_s}. \tag{1}

    The first factor is the field generated in a span, and the sum is the coherent addition of the
    fields of the :math:`N_s` spans, with maxima at the multiples of :math:`2\pi/L_s`. As
    :math:`\mu` only depends on :math:`\phi`, its integrals between any two values are given by
    the difference between two values of

    .. math::
        \int_0^{\phi}\mu(\phi')\,d\phi', \qquad \int_0^{\phi}|\mu(\phi')|^2d\phi', \tag{2}

    which are calculated only once. Beyond the table, the periodic factors of Eq. (1) are replaced by
    their mean values: 1 for :math:`\mu`, and
    :math:`N_s(1 + e^{-2\alpha L_s}) - 2(N_s - 1)e^{-\alpha L_s}` for :math:`|\mu|^2`.

    References
    ----------
    [1] A. Carena, G. Bosco, V. Curri, Y. Jiang, P. Poggiolini, e F. Forghieri, “EGN model of non-linear fiber propagation”, Optics Express, vol. 22, nº 13, p. 16335–16362, jun. 2014, doi: 10.1364/OE.22.016335.
    """
    pointsPerPeriod = int(np.ceil(32 * gridDensity * max(Ns, 4)))
    step = 2 * np.pi / Ls / pointsPerPeriod
    phi = step * np.arange(nPeriods * pointsPerPeriod + 1)

    # coherent sum of the spans: it is periodic, and calculated in a single period
    theta = phi[:pointsPerPeriod] * Ls
    coherentSum = np.full(pointsPerPeriod, Ns, dtype=np.complex128)
    coherentSum[1:] = (1 - np.exp(1j * Ns * theta[1:])) / (1 - np.exp(1j * theta[1:]))
    periodic = (1 - np.exp(-alpha * Ls + 1j * theta)) * coherentSum
    periodic = np.append(np.tile(periodic, nPeriods), periodic[0])

    mu = gamma * periodic / (alpha - 1j * phi)  # Eq. (1)

    return {
        "step": step,
        "mu0": mu[0],
        "intMu": _cumulativeTrapezoid(mu, step),
        "intMu2": _cumulativeTrapezoid(np.abs(mu) ** 2, step),
        "alpha": alpha,
        "gamma": gamma,
        "meanPower": Ns * (1 + np.exp(-2 * alpha * Ls)) - 2 * (Ns - 1) * np.exp(-alpha * Ls),
    }


def _cumulativeTrapezoid(y, step):
    """Integrate y from the first sample to each one of the samples with the trapezoidal rule."""
    return np.concatenate(([0], np.cumsum((y[1:] + y[:-1]) / 2) * step))


def _tableIntegral(phi, table, squared):
    """
    Integrate the link function, or its squared magnitude, from zero to the phase mismatch phi.

    Parameters
    ----------
    phi : np.array
        Phase mismatch [rad/km].
    table : dict
        Output of :func:`linkFunctionTable`.
    squared : bool
        If True, the squared magnitude of the link function is integrated.

    Returns
    -------
    np.array
        Value of the integral for each value of phi.
    """
    values = table["intMu2"] if squared else table["intMu"]
    alpha, gamma, last = table["alpha"], table["gamma"], (len(values) - 1) * table["step"]
    phiAbs = np.abs(phi)

    # linear interpolation in the uniform grid of the table
    position = np.minimum(phiAbs, last) / table["step"]
    ind = np.minimum(position.astype(np.int64), len(values) - 2)
    result = values[ind] + (position - ind) * (values[ind + 1] - values[ind])

    # beyond the table, the periodic factors are replaced by their mean values
    out = phiAbs > last
    if np.any(out):
        if squared:
            tail = np.arctan(phiAbs[out] / alpha) - np.arctan(last / alpha)
            result[out] += gamma**2 * table["meanPower"] * tail / alpha
        else:
            ratio = (alpha - 1j * phiAbs[out]) / (alpha - 1j * last)
            result[out] += 1j * gamma * np.log(ratio)

    # mu(-phi) is the complex conjugate of mu(phi)
    return np.where(phi < 0, -np.conj(result), result)


def _meanLinkFunction(phiA, phiB, table, squared=False):
    """
    Average the link function, or its squared magnitude, between two phase mismatches.

    Parameters
    ----------
    phiA, phiB : np.array
        Limits of the interval [rad/km].
    table : dict
        Output of :func:`linkFunctionTable`.
    squared : bool, optional
        If True, the squared magnitude of the link function is averaged. The default is False.

    Returns
    -------
    np.array
        Mean value in each interval. If the phase mismatch is constant and equal to zero
        (e.g. fiber without dispersion), it is the value of the link function at the origin.
    """
    phiA, phiB = np.broadcast_arrays(phiA, phiB)
    width = phiB - phiA
    # intervals much shorter than the step of the table are extended
    short = np.abs(width) < 1e-6 * table["step"]
    phiB = np.where(short, phiA + 1e-6 * table["step"], phiB)

    integral = _tableIntegral(phiB, table, squared) - _tableIntegral(phiA, table, squared)

    return integral / (phiB - phiA)


def _logNodes(a, b, gridDensity):
    r"""
    Generate the nodes and weights to integrate between a and b in a logarithmic scale.

    Parameters
    ----------
    a, b : scalar
        Limits of the interval, with the same sign or with one of them equal to zero.
    gridDensity : scalar
        Multiplies the number of nodes.

    Returns
    -------
    nodes : np.array
        Nodes of the integration.
    weights : np.array
        Weights of the integration.

    Notes
    -----
    The nonlinear interference is concentrated around the null frequency offsets, with details whose
    width is proportional to the offset. With :math:`x = e^t`,
    :math:`\int g(x)dx = \int g(e^t)e^tdt`, and the nodes of the Gauss-Legendre
    quadrature are distributed in :math:`t`. An interval that begins at zero is truncated
    at :math:`10^{-5}` of its length, and the function is assumed to be constant below it.
    """
    sign = 1 if a + b > 0 else -1
    lower, upper = sorted((abs(a), abs(b)))
    start = max(lower, 1e-5 * upper)
    span = np.log(upper / start)

    t, w = np.polynomial.legendre.leggauss(int(np.ceil(gridDensity * (6 + 10 * span))))
    x = start * np.exp(span * (t + 1) / 2)
    weights = w * x * span / 2
    weights[0] += start - lower

    return sign * x, weights


def _splitInterval(a, b, breaks):
    """Split the interval [a, b] in the points of `breaks` that are inside of it."""
    tol = 1e-9 * (b - a)
    inside = np.unique(breaks[(breaks > a + tol) & (breaks < b - tol)])
    edges = np.concatenate(([a], inside, [b]))

    return [(x0, x1) for x0, x1 in zip(edges[:-1], edges[1:]) if x1 - x0 > tol]


def _integrateF1(f, centers, Bch, wdmGridSpacing, C, table, gridDensity):
    r"""
    Calculate the integrals of the EGN model whose outer variable is the frequency :math:`f_1`.

    Parameters
    ----------
    f : scalar
        Frequency where the nonlinear interference is evaluated [Hz].
    centers : np.array
        Center frequencies of the channels [Hz].
    Bch : scalar
        Bandwidth of each channel [Hz].
    wdmGridSpacing : scalar
        Channel spacing [Hz].
    C : scalar
        Phase mismatch per unit of the product of the frequency offsets [rad/km/Hz²].
    table : dict
        Output of :func:`linkFunctionTable`.
    gridDensity : scalar
        Multiplies the number of integration nodes.

    Returns
    -------
    intGN : float
        Double integral of Eq. (2) of :func:`EGNmodelSpectrum`.
    int23 : float
        Sum of the integrals of the first term of Eq. (3).
    int123 : float
        Sum of the integrals of Eq. (4).

    Notes
    -----
    For a given :math:`x = f_1 - f`, if :math:`f_2` is in the channel :math:`n`, then
    :math:`f_3 = f_2 + x` can only be in the channels :math:`n + q`, where :math:`q` is one of the
    two integers closest to :math:`x/\Delta f`. The inner integral over :math:`f_2` is given by
    the average of the link function in the interval in which both conditions are satisfied.
    """
    Nch = len(centers)
    lower, upper = centers - Bch / 2 - f, centers + Bch / 2 - f  # limits of the channels

    # the limits of the inner integral change their behavior at these offsets
    multiples = np.arange(-Nch, Nch + 1) * wdmGridSpacing
    breaks = np.concatenate((multiples - Bch, multiples, multiples + Bch))

    intGN, int23, int123 = 0, 0, 0
    for k in range(Nch):
        parts = [
            _logNodes(a, b, gridDensity)
            for a, b in _splitInterval(lower[k], upper[k], breaks)
        ]
        x, w = (np.concatenate(p).reshape(-1, 1) for p in zip(*parts))

        field = np.zeros((len(x), Nch), dtype=np.complex128)
        for q in (np.floor(x / wdmGridSpacing), np.floor(x / wdmGridSpacing) + 1):
            # interval of f2 - f (columns: channel of f2) such that f3 is in a channel
            valid = (np.arange(Nch) + q >= 0) & (np.arange(Nch) + q < Nch)
            ya = lower + np.maximum(q * wdmGridSpacing - x, 0)
            yb = upper + np.minimum(q * wdmGridSpacing - x, 0)
            width = np.where(valid, np.maximum(yb - ya, 0), 0)

            power = _meanLinkFunction(C * x * ya, C * x * yb, table, squared=True)
            intGN += np.sum(w * width * power)

            # f2 and f3 in the same channel
            same = q[:, 0] == 0
            phiA, phiB = C * x[same] * ya[same], C * x[same] * yb[same]
            field[same] = width[same] * _meanLinkFunction(phiA, phiB, table)

        int23 += np.sum(w * np.abs(field) ** 2)
        int123 += np.abs(np.sum(w[:, 0] * field[:, k])) ** 2  # f1 also in this channel

    return intGN, int23, int123


def _integrateF3(f, centers, Bch, C, table, gridDensity):
    r"""
    Calculate the integral of the EGN model whose outer variable is the frequency :math:`f_3`.

    Parameters
    ----------
    f : scalar
        Frequency where the nonlinear interference is evaluated [Hz].
    centers : np.array
        Center frequencies of the channels [Hz].
    Bch : scalar
        Bandwidth of each channel [Hz].
    C : scalar
        Phase mismatch per unit of the product of the frequency offsets [rad/km/Hz²].
    table : dict
        Output of :func:`linkFunctionTable`.
    gridDensity : scalar
        Multiplies the number of integration nodes.

    Returns
    -------
    int12 : float
        Sum of the integrals of the second term of Eq. (3) of :func:`EGNmodelSpectrum`.

    Notes
    -----
    With :math:`s = f_3 - f = x + y` and :math:`v = y - s/2`, the phase mismatch is

    .. math::
        \phi = Cxy = C\left(s^2/4 - v^2\right). \tag{1}

    As :math:`f_1` and :math:`f_2` are in the same channel, the interval of :math:`v` is symmetric
    around zero. It is divided in short steps, and the average of the link function
    is calculated in each one of them, which is accurate even if the
    link function has fast oscillations.
    """
    lower, upper = centers - Bch / 2 - f, centers + Bch / 2 - f  # limits of the channels
    t, wt = np.polynomial.legendre.leggauss(int(np.ceil(32 * gridDensity)))
    v = np.linspace(0, 1, int(np.ceil(64 * gridDensity)) + 1)

    int12 = 0
    for a, b in zip(lower, upper):  # channel of f1 and f2
        # channels of f3 that are reached by f1 + f2 - f
        for a3, b3 in zip(np.maximum(lower, 2 * a), np.minimum(upper, 2 * b)):
            if b3 <= a3:
                continue
            for s0, s1 in _splitInterval(a3, b3, np.array([a + b, 0])):
                s = ((s0 + s1) / 2 + t * (s1 - s0) / 2).reshape(-1, 1)
                vMax = np.minimum(b - s / 2, s / 2 - a)
                phi = C * (s**2 / 4 - (vMax * v) ** 2)
                mean = _meanLinkFunction(phi[:, :-1], phi[:, 1:], table)
                field = 2 * vMax[:, 0] * np.mean(mean, axis=1)
                int12 += np.sum(wt * np.abs(field) ** 2) * (s1 - s0) / 2

    return int12
