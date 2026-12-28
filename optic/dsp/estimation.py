"""
=====================================================================
DSP algorithms for parameter estimation (:mod:`optic.dsp.estimation`)
=====================================================================

.. autosummary::
   :toctree: generated/

   estimateIQImbalanceWL    -- Estimate receiver IQ imbalance and IQ skew from the taps of a widely-linear MIMO equalizer.
   estimateIQImbalanceBlind -- Blind estimation of receiver IQ imbalance and IQ skew from the second-order statistics of the received signal.
   wlIdentifiabilityIndex   -- Check whether the received signal allows receiver IQ impairments to be separated from the transmitted signal.
   estimateIQSkewRef        -- Estimate the time skew between the Q and I components of each received mode using a reference signal.
   estimateNoiseVar         -- Estimate the variance of the additive noise from the moments of the received symbols.
   estimateLaserModel       -- Estimate an equivalent model of the phase and amplitude noise of the lasers from a training sequence.
   carrierPeriodograms      -- Periodograms of the phase and amplitude noise of the carrier.
   detectAlphaSign          -- Detect the sign of the correlation between the phase and the amplitude noise of the carrier.
   vectorToLaserModel       -- Convert the vector of parameters used in the optimization to a model of the lasers.
   whittleCost              -- Cost function used to fit the model of the lasers to the periodograms.
"""

"""Estimators of physical/device parameters from simulated or experimental data."""
import logging as logg

import numpy as np
import scipy.constants as const
from scipy.optimize import least_squares, minimize
from scipy.signal import correlate

from optic.dsp.core import compensateIQSkew, movingAverage
from optic.models.laserDynamics import carrierNoiseSpectra
from optic.utils import parameters


def _zToIQParams(g, phi):
    r"""
    Convert the parameters of the widely-linear model to the convention of iqMixing.

    Parameters
    ----------
    g : float
        Gain imbalance, :math:`g = (1 + \epsilon)/(1 - \epsilon)`.
    phi : float
        Phase imbalance [rad].

    Returns
    -------
    ampImb : float
        Amplitude imbalance, :math:`20\log_{10}(1 + \epsilon)` [dB].
    phaseImb : float
        Phase imbalance wrapped to :math:`(-\pi, \pi]` [rad].
    """
    epsilon = (g - 1) / (g + 1)
    return 20 * np.log10(1 + epsilon), np.angle(np.exp(1j * phi))


def _printIQParams(title, ampImb, phaseImb, timeSkew, Rs):
    """
    Print the estimated IQ impairments of each mode.

    Parameters
    ----------
    title : str
        Title of the results.
    ampImb : np.array
        Amplitude imbalance of each mode [dB].
    phaseImb : np.array
        Phase imbalance of each mode [rad].
    timeSkew : np.array
        IQ time skew of each mode [s].
    Rs : float
        Symbol rate [baud].

    Returns
    -------
    None
    """
    print(title)
    for N in range(len(ampImb)):
        print(
            f"  mode {N}: amp. imbalance = {ampImb[N]:+.3f} dB, "
            f"phase imbalance = {np.rad2deg(phaseImb[N]):+.3f} deg, "
            f"IQ skew = {timeSkew[N] * 1e12:+.3f} ps "
            f"({timeSkew[N] * Rs:+.4f} symbol periods)"
        )


def _iqCovariance(x):
    """
    Calculate the mean and the covariance matrix of the I and Q components of a signal.

    Parameters
    ----------
    x : np.array
        Complex signal of a single mode.

    Returns
    -------
    center : np.array
        Mean values of the I and Q components.
    cov : np.array
        Covariance matrix of the I and Q components, of shape (2, 2).
    """
    iq = np.stack((x.real, x.imag)).astype(np.float64)
    center = np.mean(iq, axis=1)
    iq -= center[:, None]
    return center, iq @ iq.T / iq.shape[1]


def _iqEllipseFit(x):
    r"""
    Fit an ellipse to the samples of a signal in the IQ plane by least squares.

    Parameters
    ----------
    x : np.array
        Complex signal of a single mode.

    Returns
    -------
    center : np.array
        Center of the ellipse in the IQ plane.
    R : np.array
        Matrix of shape (2, 2) proportional to the covariance of the I and Q components of a
        signal uniformly distributed over the ellipse. If the samples do not describe an
        ellipse, its entries are NaN.

    Notes
    -----
    The points of the ellipse, :math:`\mathbf{v} = [I, Q]^T`, satisfy

    .. math::
        (\mathbf{v} - \mathbf{v}_0)^T R^{-1} (\mathbf{v} - \mathbf{v}_0) = \mathrm{constant}, \tag{1}

    where :math:`\mathbf{v}_0` is the center. The coefficients of the conic
    :math:`au^2 + buv + cv^2 + du + ev = 1`, where :math:`u` and :math:`v` are the normalized I
    and Q components, are obtained by linear least squares. If the samples are over a line,
    the mean and the covariance of the samples are returned instead.
    """
    # normalize the samples to improve the conditioning of the problem
    center, cov = _iqCovariance(x)
    scale = np.sqrt(np.diag(cov))
    if np.linalg.det(cov) <= 1e-9 * np.prod(scale**2):
        return center, cov  # the samples are over a line: there is no ellipse to fit
    u = (x.real - center[0]) / scale[0]
    v = (x.imag - center[1]) / scale[1]

    # conic: a*u^2 + b*u*v + c*v^2 + d*u + e*v = 1
    basis = np.stack((u**2, u * v, v**2, u, v)).astype(np.float64)
    a, b, c, d, e = np.linalg.lstsq(basis @ basis.T, np.sum(basis, axis=1), rcond=None)[0]

    A = np.array([[a, b / 2], [b / 2, c]])
    if a <= 0 or np.linalg.det(A) <= 0:
        return center, np.full((2, 2), np.nan)

    R = np.linalg.inv(A)
    center = center - 0.5 * scale * (R @ np.array([d, e]))
    return center, R * np.outer(scale, scale)


def estimateIQImbalanceWL(H, H_, param=None):
    r"""
    Estimate receiver IQ imbalance and IQ time skew from the taps of a trained widely-linear MIMO equalizer.

    Parameters
    ----------
    H : np.array
        Coefficient matrix of the strictly linear part of the equalizer, with shape
        (nModes**2, nTaps), as returned by :func:`optic.dsp.equalization.mimoAdaptEqualizer` with
        ``param.runWL = True`` and ``param.returnResults = True``.
    H_ : np.array
        Coefficient matrix of the conjugate (widely-linear) part of the equalizer,
        with the same shape as `H`.
    param : optic.utils.parameters object, optional
        Parameter object containing the following attributes:

        - param.SpS : int, samples per symbol at the equalizer input [default: 2]
        - param.Rs : float, symbol rate [baud] [default: 32e9]
        - param.fitBand : float, half-width of the frequency band used in the fit, normalized by Rs [default: 0.45]
        - param.Nfft : int, number of frequency points used to evaluate the filters' responses [default: 1024]
        - param.L : float, fiber length compensated by :func:`optic.dsp.equalization.edc` *between* the receiver front-end and the equalizer [km] [default: 0, i.e. no EDC before the equalizer]
        - param.D : float, chromatic dispersion parameter used in the EDC [ps/nm/km] [default: 16]
        - param.Fc : float, carrier frequency used in the EDC [Hz] [default: 193.1e12]
        - param.printResults : bool, print the estimated values [default: True]

    Returns
    -------
    ampImb : np.array
        Amplitude imbalance of each received mode/polarization [dB].
    phaseImb : np.array
        Phase imbalance of each received mode/polarization [rad].
    timeSkew : np.array
        IQ time skew of each received mode/polarization [s]. A positive value means
        that the Q component is delayed with respect to the I component.

    Notes
    -----
    The parameters are returned in the same convention used by
    :func:`optic.dsp.core.iqMixing`, so that ``iqMixing`` with ``ampImb[n]``,
    ``phaseImb[n]`` and ``timeSkew[n]`` reproduces the estimated front-end of mode `n`.

    In the frequency domain, the in-phase/quadrature (IQ) imbalance and skew of the receiver
    front-end of mode :math:`n` (Eq. (2) of :func:`optic.dsp.core.iqMixing`, followed by the
    skew) map the ideal received field :math:`r_n` to

    .. math::
        X_n(f) = K_{1,n}(f) R_n(f) + K_{2,n}(f) R_n^*(-f), \tag{1}

    with :math:`K_1(f) = [\alpha D_I(f) + \beta D_Q(f)]/2`, :math:`K_2(f) =
    [\alpha^* D_I(f) - \beta^* D_Q(f)]/2`, :math:`\alpha = (1-\epsilon)e^{j\phi/2}`,
    :math:`\beta = (1+\epsilon)e^{-j\phi/2}`, :math:`D_I(f) = e^{j\pi f\tau}` and
    :math:`D_Q(f) = e^{-j\pi f\tau}`. Since this distortion acts separately on each
    received mode, the widely-linear equalizer that undoes it together with the linear
    channel :math:`\mathbf{A}(f)` (polarization rotation, polarization mode dispersion (PMD),
    residual chromatic dispersion (CD), ...) is

    .. math::
        \mathbf{W}_1(f) = \mathbf{A}(f)\,\mathrm{diag}\left(\frac{\tilde{K}_{1,n}(f)}{\Delta_n(f)}\right), \quad
        \mathbf{W}_2(f) = \mathbf{A}(f)\,\mathrm{diag}\left(\frac{-K_{2,n}(f)}{\Delta_n(f)}\right), \tag{2}

    where :math:`\tilde{K}(f) = K^*(-f)` and :math:`\Delta = K_1\tilde{K}_1 - K_2\tilde{K}_2`.
    Hence, for every column :math:`n` (input mode), the ratio between the responses of
    the conjugate and linear branches does not depend on the channel,

    .. math::
        \rho_n(f) = \frac{[\mathbf{W}_2]_{mn}(f)}{[\mathbf{W}_1]_{mn}(f)}
        = -\frac{K_{2,n}(f)}{\tilde{K}_{1,n}(f)} = \frac{z_n(f) - 1}{z_n(f) + 1}, \quad
        z_n(f) = \frac{1+\epsilon_n}{1-\epsilon_n}\,e^{j\phi_n}\,e^{-j2\pi f\tau_n}. \tag{3}

    The function computes :math:`\rho_n(f)` from the taps (least-squares combination of
    all rows :math:`m`), inverts it as :math:`z_n = (1+\rho_n)/(1-\rho_n)` and fits,
    within :math:`|f| \leq` ``fitBand`` :math:`\times R_s` and weighted by
    :math:`\sum_m |[\mathbf{W}_1]_{mn}(f)|^2`, the modulus of :math:`z_n` (amplitude
    imbalance) and a straight line to its unwrapped phase (intercept: phase imbalance;
    slope: :math:`-2\pi\tau_n`).

    If a static filter :math:`H_{pre}(f)` (e.g. electronic chromatic dispersion compensation
    (EDC)) is applied between the front-end and the equalizer, the measured ratio becomes
    :math:`\rho_n(f)H_{pre}(f)/\tilde{H}_{pre}(f)`. For EDC, :math:`\tilde{H}_{EDC} = 1/H_{EDC}`
    and the function removes the factor :math:`H_{EDC}^2(f)` when ``param.L > 0``.

    The estimate assumes that the transmitter IQ imbalance is negligible: transmitter
    IQ impairments act before the polarization mixing and break the per-column
    structure of Eq. (2), biasing the estimates.

    Eq. (2) is the unique solution of the equalizer only if the augmented input
    :math:`[\mathbf{x}^T, \mathbf{x}^H]^T` has full rank over the memory of the
    adaptive algorithm. This is not the case when the transmitted polarizations are
    copies of each other up to complex conjugation (e.g. :math:`s_y = s_x^*`) *and*
    there is no phase rotation between transmitter laser and local oscillator (no
    frequency offset, or frequency offset removed before the equalizer): the
    conjugate branch then becomes redundant, the taps are not unique and the
    estimates are biased, even though the equalizer converges normally. Use
    :func:`wlIdentifiabilityIndex` to check this condition and
    :func:`estimateIQImbalanceBlind` as an equalizer-free alternative.

    References
    ----------
    [1] E. P. Da Silva e D. Zibar, “Widely Linear Equalization for IQ Imbalance and Skew Compensation in Optical Coherent Receivers”, Journal of Lightwave Technology, vol. 34, nº 15, p. 3577–3586, ago. 2016, doi: 10.1109/JLT.2016.2577716.
    """
    if param is None:
        param = []

    SpS = getattr(param, "SpS", 2)
    Rs = getattr(param, "Rs", 32e9)
    fitBand = getattr(param, "fitBand", 0.45)
    Nfft = getattr(param, "Nfft", 1024)
    L = getattr(param, "L", 0)
    D = getattr(param, "D", 16)
    Fc = getattr(param, "Fc", 193.1e12)
    printResults = getattr(param, "printResults", True)

    H = np.atleast_2d(np.asarray(H))
    H_ = np.atleast_2d(np.asarray(H_))
    if H.shape != H_.shape:
        logg.error("H and H_ must have the same shape.")
        return None

    nModes = int(np.round(np.sqrt(H.shape[0])))
    if nModes**2 != H.shape[0]:
        logg.error("H must have nModes**2 rows.")
        return None
    nTaps = H.shape[1]

    Fs = SpS * Rs
    f = np.fft.fftshift(np.fft.fftfreq(Nfft, 1 / Fs))

    # Frequency response of each filter. The equalizer output is
    # y[k] = sum_t h[t] x[k*SpS + t] (time-forward, centered at t = nTaps//2),
    # hence Y(f) = sum_t h[t] exp(+j*2*pi*f*(t - c)/Fs) X(f).
    tc = np.arange(nTaps) - nTaps // 2
    E = np.exp(1j * 2 * np.pi * np.outer(tc, f) / Fs)  # (nTaps, Nfft)
    W1 = (H @ E).reshape(nModes, nModes, Nfft)  # W1[N, m, :]: input N -> output m
    W2 = (H_ @ E).reshape(nModes, nModes, Nfft)

    # static filter (EDC) applied between the front-end and the equalizer
    if L > 0:
        c_kms = const.c / 1e3
        wavelength = c_kms / Fc
        beta2 = -(D * wavelength**2) / (2 * np.pi * c_kms)
        omega = 2 * np.pi * f
        Hedc = np.exp(-1j * (beta2 / 2) * (omega**2) * L)
    else:
        Hedc = np.ones(Nfft)

    band = np.abs(f) <= fitBand * Rs
    fb = f[band]

    ampImb = np.zeros(nModes)
    phaseImb = np.zeros(nModes)
    timeSkew = np.zeros(nModes)

    for N in range(nModes):
        # least-squares combination of all output rows of column N
        pw = np.sum(np.abs(W1[N]) ** 2, axis=0)
        rho = np.sum(W2[N] * np.conj(W1[N]), axis=0) / (pw + np.finfo(float).tiny)
        rho = rho / Hedc**2

        z = (1 + rho[band]) / (1 - rho[band])
        w = pw[band] / np.sum(pw[band])

        # amplitude imbalance: g = (1+epsilon)/(1-epsilon)
        g = np.exp(np.sum(w * np.log(np.abs(z))))

        # phase: arg z(f) = phi - 2*pi*f*tau (unwrapped from the band center)
        i0 = np.argmin(np.abs(fb))
        phase = np.angle(z)
        phase = np.concatenate(
            (np.unwrap(phase[i0::-1])[::-1], np.unwrap(phase[i0:])[1:])
        )
        A = np.vstack((np.ones_like(fb), -2 * np.pi * fb)).T
        sw = np.sqrt(w)
        phi, tau = np.linalg.lstsq(A * sw[:, None], phase * sw, rcond=None)[0]

        ampImb[N], phaseImb[N] = _zToIQParams(g, phi)
        timeSkew[N] = tau

    if printResults:
        _printIQParams(
            "Estimated receiver IQ impairments (from WL equalizer taps):",
            ampImb,
            phaseImb,
            timeSkew,
            Rs,
        )

    return ampImb, phaseImb, timeSkew


def estimateIQImbalanceBlind(sigIn, param=None):
    r"""
    Blind estimation of receiver IQ imbalance and IQ time skew from the second-order statistics of the received signal.

    Parameters
    ----------
    sigIn : np.array
        Received signal, with shape (nSamples, nModes) or (nSamples,), taken directly
        at the output of the receiver front-end (after resampling, if needed), *before*
        any IQ orthonormalization/deskew, frequency offset or phase compensation.
    param : optic.utils.parameters object, optional
        Parameter object containing the following attributes:

        - param.SpS : int, samples per symbol of `sigIn` [default: 2]
        - param.Rs : float, symbol rate [baud] [default: 32e9]
        - param.Nfft : int, FFT size used to estimate the spectra [default: 256]
        - param.fitBand : float, half-width of the frequency band used in the fit, normalized by Rs [default: 0.5]
        - param.printResults : bool, print the estimated values [default: True]

    Returns
    -------
    ampImb : np.array
        Amplitude imbalance of each received mode/polarization [dB].
    phaseImb : np.array
        Phase imbalance of each received mode/polarization [rad].
    timeSkew : np.array
        IQ time skew of each received mode/polarization [s]. A positive value means
        that the Q component is delayed with respect to the I component.

    Notes
    -----
    The parameters follow the convention of :func:`optic.dsp.core.iqMixing`, as in
    :func:`estimateIQImbalanceWL`. Each mode is processed independently and no
    equalizer, training sequence or synchronization is needed.

    The ideal received field :math:`r` is assumed to be *proper* (circular), i.e. its
    pseudo-spectrum :math:`\mathbb{E}[R(f)R(-f)]` vanishes. The front-end impairments of
    Eq. (1) of :func:`estimateIQImbalanceWL` make it improper, and they are undone by
    :math:`C(f) = X(f) + \rho(f)X^*(-f)` (up to a linear filter), with
    :math:`\rho = (z-1)/(z+1)` and :math:`z(f) = \frac{1+\epsilon}{1-\epsilon}e^{j\phi}e^{-j2\pi f\tau}`.
    From the power spectrum :math:`S(f) = \mathbb{E}|X(f)|^2` and the pseudo-spectrum
    :math:`P(f) = \mathbb{E}[X(f)X(-f)]` of the received signal (averaged over fast Fourier
    transform (FFT) blocks of the whole record), the pseudo-spectrum of :math:`C` is

    .. math::
        P_C(f) = P(f) + \rho(-f)S(f) + \rho(f)S(-f) + \rho(f)\rho(-f)P^*(f), \tag{1}

    and :math:`(\epsilon, \phi, \tau)` are found by nonlinear least squares,
    minimizing the normalized impropriety :math:`|P_C(f)|^2/[S_C(f)S_C(-f)]`, weighted
    by :math:`\sqrt{S(f)S(-f)}` within :math:`|f| \leq` ``fitBand`` :math:`\times R_s`.

    The assumption holds when the transmitted polarizations are independent proper
    signals (e.g. quadrature amplitude modulation (QAM)), or when the phase between transmitter
    laser and local oscillator varies along the record (frequency offset and/or phase noise).
    The latter also averages out the impropriety created at the transmitter, so that, with
    enough phase rotation, the estimates are insensitive both to transmitter in-phase/quadrature
    (IQ) imbalance and to polarizations that carry conjugate copies of the same symbols. With
    conjugate polarizations and no phase rotation, the receiver impairments are not identifiable
    by any method (see :func:`wlIdentifiabilityIndex`).

    The IQ skew is only weakly observable from second-order statistics: if the
    spectrum of :math:`r` is symmetric, its I and Q components are uncorrelated at
    every lag and a pure delay between them leaves the signal proper. The skew is then
    poorly determined and, since it is coupled to the phase imbalance in the model,
    it also degrades the phase estimate. Reliable estimates therefore require an
    asymmetric received spectrum, e.g. a frequency offset between transmitter laser
    and local oscillator (a few hundred MHz to 1 GHz suffice). Even then, the skew is
    less accurate than with :func:`estimateIQImbalanceWL`, which also exploits the
    constellation. Use this function mainly as an equalizer-free cross-check.

    References
    ----------
    [1] B. Picinbono e P. Chevalier, “Widely linear estimation with complex data”, IEEE Transactions on Signal Processing, vol. 43, nº 8, p. 2030–2033, ago. 1995, doi: 10.1109/78.403373.

    [2] E. P. Da Silva e D. Zibar, “Widely Linear Equalization for IQ Imbalance and Skew Compensation in Optical Coherent Receivers”, Journal of Lightwave Technology, vol. 34, nº 15, p. 3577–3586, ago. 2016, doi: 10.1109/JLT.2016.2577716.
    """
    if param is None:
        param = []

    SpS = getattr(param, "SpS", 2)
    Rs = getattr(param, "Rs", 32e9)
    Nfft = getattr(param, "Nfft", 256)
    fitBand = getattr(param, "fitBand", 0.5)
    printResults = getattr(param, "printResults", True)

    x = np.asarray(sigIn)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    elif x.shape[1] > x.shape[0]:
        x = x.T
    nModes = x.shape[1]
    nBlocks = x.shape[0] // Nfft
    if nBlocks < 1:
        logg.error("sigIn must have at least Nfft samples.")
        return None

    Fs = SpS * Rs
    f = np.fft.fftfreq(Nfft, 1 / Fs)
    neg = (-np.arange(Nfft)) % Nfft  # index of -f
    win = np.hanning(Nfft)

    use = (np.abs(f) <= fitBand * Rs) & (f > 0)  # each (f, -f) pair counted once
    fu = f[use]
    iu = np.where(use)[0]
    inu = neg[iu]

    ampImb = np.zeros(nModes)
    phaseImb = np.zeros(nModes)
    timeSkew = np.zeros(nModes)

    for N in range(nModes):
        xm = x[: nBlocks * Nfft, N] - np.mean(x[:, N])
        X = np.fft.fft(xm.reshape(nBlocks, Nfft) * win, axis=1)
        S = np.mean(np.abs(X) ** 2, axis=0)
        P = np.mean(X * X[:, neg], axis=0)

        Sp, Sn, Pp = S[iu], S[inu], P[iu]
        w = np.sqrt(Sp * Sn)
        sw = np.sqrt(w / np.max(w))

        best = None
        for tau0 in (-0.25, 0.0, 0.25):  # a few starting points for the skew
            sol = least_squares(
                _improprietyResiduals,
                x0=[0.0, 0.0, tau0],
                method="lm",
                args=(fu, Sp, Sn, Pp, sw, Rs),
            )
            if best is None or sol.cost < best.cost:
                best = sol

        lg, phi, tauN = best.x
        ampImb[N], phaseImb[N] = _zToIQParams(np.exp(lg), phi)
        timeSkew[N] = tauN / Rs

    if printResults:
        _printIQParams(
            "Estimated receiver IQ impairments (blind, second-order statistics):",
            ampImb,
            phaseImb,
            timeSkew,
            Rs,
        )

    return ampImb, phaseImb, timeSkew


def _improprietyResiduals(theta, f, Sp, Sn, Pp, weights, Rs):
    """
    Calculate the residual impropriety of a signal after the correction of the IQ impairments.

    Parameters
    ----------
    theta : array_like
        Parameters of the impairments: logarithm of the gain, phase [rad] and IQ skew in
        symbol periods.
    f : np.array
        Positive frequencies used in the estimation [Hz].
    Sp, Sn : np.array
        Power spectral density of the received signal at the frequencies f and -f.
    Pp : np.array
        Complementary spectral density of the received signal at the frequencies f.
    weights : np.array
        Weight of each frequency.
    Rs : float
        Symbol rate [baud].

    Returns
    -------
    np.array
        Real and imaginary parts of the weighted complementary coherence of the corrected
        signal, which is zero if the signal is proper (see :func:`estimateIQImbalanceBlind`).
    """
    lg, phi, tauN = theta
    tau = tauN / Rs
    zp = np.exp(lg + 1j * phi - 1j * 2 * np.pi * f * tau)
    zn = np.exp(lg + 1j * phi + 1j * 2 * np.pi * f * tau)
    rhoP = (zp - 1) / (zp + 1)
    rhoN = (zn - 1) / (zn + 1)

    # complementary and power spectral densities of the corrected signal
    Pc = Pp + rhoN * Sp + rhoP * Sn + rhoP * rhoN * np.conj(Pp)
    Scp = Sp + np.abs(rhoP) ** 2 * Sn + 2 * np.real(np.conj(rhoP) * Pp)
    Scn = Sn + np.abs(rhoN) ** 2 * Sp + 2 * np.real(np.conj(rhoN) * Pp)
    gamma = weights * Pc / np.sqrt(Scp * Scn)

    return np.concatenate((gamma.real, gamma.imag))


def wlIdentifiabilityIndex(sigIn, param=None):
    r"""
    Check whether the received signal allows receiver IQ impairments to be separated from the transmitted signal.

    Parameters
    ----------
    sigIn : np.array
        Received signal, with shape (nSamples, nModes), at the input of the
        widely-linear equalizer (or of :func:`estimateIQImbalanceBlind`).
    param : optic.utils.parameters object, optional
        Parameter object containing the following attributes:

        - param.blockLen : int, length (in samples) of the averaging window. Use the memory of the adaptive algorithm (about SpS/mu samples for LMS-type algorithms) to check :func:`estimateIQImbalanceWL`, or the whole record (None) to check :func:`estimateIQImbalanceBlind` [default: None]
        - param.threshold : float, value below which a warning is printed [default: 0.1]
        - param.printResults : bool, print the result [default: True]

    Returns
    -------
    index : float
        Ratio between the smallest and the largest eigenvalue of the augmented
        covariance matrix of the received signal (median over the averaging windows).
        Values close to 1 indicate that the receiver IQ impairments are identifiable;
        values close to 0 (of the order of 1/SNR) indicate that they are not.

    Notes
    -----
    The augmented vector :math:`\mathbf{v} = [\mathbf{x}^T, \mathbf{x}^H]^T` of the
    :math:`N`-mode received signal has :math:`2N` components. When the :math:`N`
    transmitted modes are independent proper signals, or when the phase between the
    transmitter laser and the local oscillator rotates within the averaging window,
    the covariance :math:`\mathbb{E}[\mathbf{v}\mathbf{v}^H]` has full rank. When the
    transmitted modes are copies of each other up to complex conjugation (e.g.
    :math:`s_y = s_x^*`) and the phase does not rotate, :math:`\mathbf{v}` lives in an
    :math:`N`-dimensional subspace: the widely-linear equalizer is not unique and the
    receiver in-phase/quadrature (IQ) impairments cannot be told apart from the transmitted
    signal. The index is the ratio between the extreme eigenvalues of this matrix,

    .. math::
        \rho = \frac{\lambda_{min}\left(\mathbb{E}[\mathbf{v}\mathbf{v}^H]\right)}
        {\lambda_{max}\left(\mathbb{E}[\mathbf{v}\mathbf{v}^H]\right)}. \tag{1}

    Only the zero-lag covariance is used, which suffices as an indicator.

    References
    ----------
    [1] B. Picinbono e P. Chevalier, “Widely linear estimation with complex data”, IEEE Transactions on Signal Processing, vol. 43, nº 8, p. 2030–2033, ago. 1995, doi: 10.1109/78.403373.

    [2] E. P. Da Silva e D. Zibar, “Widely Linear Equalization for IQ Imbalance and Skew Compensation in Optical Coherent Receivers”, Journal of Lightwave Technology, vol. 34, nº 15, p. 3577–3586, ago. 2016, doi: 10.1109/JLT.2016.2577716.
    """
    if param is None:
        param = []

    blockLen = getattr(param, "blockLen", None)
    threshold = getattr(param, "threshold", 0.1)
    printResults = getattr(param, "printResults", True)

    x = np.asarray(sigIn)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    elif x.shape[1] > x.shape[0]:
        x = x.T
    x = x - np.mean(x, axis=0)

    if blockLen is None or blockLen >= x.shape[0]:
        blockLen = x.shape[0]
    nBlocks = x.shape[0] // blockLen

    ratios = np.zeros(nBlocks)
    for b in range(nBlocks):
        xb = x[b * blockLen : (b + 1) * blockLen]
        v = np.concatenate((xb, np.conj(xb)), axis=1)
        eigVal = np.linalg.eigvalsh(v.conj().T @ v / blockLen)
        ratios[b] = eigVal[0] / eigVal[-1]

    index = float(np.median(ratios))

    if printResults:
        print(f"WL identifiability index (min/max eigenvalue of the augmented covariance): {index:.3f}")
        if index < threshold:
            print(
                "  WARNING: the augmented covariance is (nearly) rank deficient. Receiver IQ\n"
                "  impairments cannot be reliably separated from the transmitted signal\n"
                "  (e.g. conjugate copies of the same symbols in both polarizations without\n"
                "  frequency offset/phase rotation within the averaging window)."
            )

    return index


def _centeredSq(x):
    r"""
    Calculate the squared magnitude of a signal with the mean removed.

    Parameters
    ----------
    x : np.array
        Real or complex signal.

    Returns
    -------
    np.array
        :math:`|x|^2 - \langle|x|^2\rangle`.
    """
    p = np.abs(x) ** 2
    return p - np.mean(p)


def _residualSkew(a, b, e, fMax, Nfft):
    r"""
    Estimate the residual delay between two signals from the phase of their cross-spectra.

    Parameters
    ----------
    a : np.array
        First signal (squared I component).
    b : np.array
        Second signal (squared Q component).
    e : np.array
        Reference signal, correlated with a and b.
    fMax : float
        Maximum frequency used in the estimation [cycles/sample].
    Nfft : int
        FFT size.

    Returns
    -------
    float
        Delay of b with respect to a, in samples.

    Notes
    -----
    The phase of the ratio between the cross-spectra :math:`S_{be}` and :math:`S_{ae}`, averaged
    over blocks of `Nfft` samples, is :math:`\psi(f) = -2\pi f\tau`. The delay is obtained from the
    slope of the phase by weighted least squares,

    .. math::
        \hat{\tau} = -\frac{\sum_f w(f)\,f\,\psi(f)}{2\pi\sum_f w(f)\,f^2}, \qquad
        w(f) = |S_{ae}(f)|\,|S_{be}(f)|, \tag{1}

    where the sums include the frequencies :math:`0 < |f| \leq f_{max}`.
    """
    nBlocks = len(a) // Nfft
    win = np.hanning(Nfft)
    CI = np.zeros(Nfft, dtype=complex)
    CQ = np.zeros(Nfft, dtype=complex)
    for k in range(nBlocks):
        sl = slice(k * Nfft, (k + 1) * Nfft)
        E = np.conj(np.fft.fft(win * e[sl]))
        CI += np.fft.fft(win * a[sl]) * E
        CQ += np.fft.fft(win * b[sl]) * E
    f = np.fft.fftfreq(Nfft)  # cycles/sample
    band = (np.abs(f) > 0) & (np.abs(f) <= fMax)
    psi = np.angle(CQ[band] * np.conj(CI[band]))
    w = np.abs(CQ[band]) * np.abs(CI[band])
    fb = f[band]
    # psi(f) = -2*pi*f*tau  (Q delayed by tau samples with respect to I)
    return -np.sum(w * fb * psi) / (2 * np.pi * np.sum(w * fb**2))


def estimateIQSkewRef(rx, tx, param=None):
    r"""
    Estimate the time skew between the Q and I components of each received mode using a reference signal.

    Parameters
    ----------
    rx : np.array
        Received signal, with shape (nSamples, nModes), sampled at SpS samples per
        symbol. It does not need to be synchronized with `tx`, and may contain
        frequency offset, phase noise and polarization mixing.
    tx : np.array
        Reference (transmitted) signal at the same sampling rate of `rx`, with shape
        (nSamplesTx, nModesTx): either the transmitted waveform or the transmitted
        symbols upsampled by zero insertion. It is assumed to be periodic (one
        period of the transmitted sequence), and may be shorter or longer than `rx`:
        `rx` may start at any position of the period.
    param : optic.utils.parameters object, optional
        Parameter object containing the following attributes:

        - param.SpS : int, samples per symbol of `rx` and `tx` [default: 2]
        - param.rollOff : float, roll-off factor of the signal spectrum, used to set the default fitting band [default: 0.1]
        - param.fitBand : float, maximum frequency (in units of the symbol rate) used to estimate the fractional part of the skew. If None, it is set to 0.9 min(SpS/2, SpS - 1 - rollOff) [default: None]
        - param.Nfft : int, FFT size used for the fractional estimation [default: 1024]
        - param.nIter : int, number of refinement iterations of the fractional estimation [default: 3]
        - param.maxSkew : float, maximum absolute skew searched, in samples. If None, any skew up to half the period of the reference is accepted [default: None]
        - param.Fs : float, sampling frequency [Hz], used only to print the skew in ps [default: None]
        - param.printResults : bool, print the estimates [default: False]

    Returns
    -------
    skew : np.array
        Delay of the Q component with respect to the I component of each received
        mode, in samples (positive: Q lags I). Divide by the sampling frequency to
        obtain the skew in seconds. The estimates can be passed directly to
        :func:`optic.dsp.core.compensateIQSkew`.

    Notes
    -----
    Writing the received field of a mode as :math:`r(t)` (any combination of the
    transmitted modes, rotated by an arbitrary, possibly time-varying, phase), the
    squared I and Q components are

    .. math::
        r_I^2(t) = \frac{|r(t)|^2 + \mathrm{Re}\{r^2(t)\}}{2},\qquad
        r_Q^2(t-\tau) = \frac{|r(t-\tau)|^2 - \mathrm{Re}\{r^2(t-\tau)\}}{2}. \tag{1}

    The terms :math:`|r|^2` do not depend on the carrier phase, and are correlated
    with the instantaneous power :math:`e_m(t) = |s_m(t)|^2` of the transmitted mode
    that dominates :math:`r`. For quadrature amplitude modulation (QAM) constellations,
    :math:`\mathbb{E}[s^2|s|^2] = 0`, so the terms :math:`\mathrm{Re}\{r^2\}` are uncorrelated
    with :math:`e_m`. Hence, the cross-correlations of :math:`r_I^2` and :math:`r_Q^2` with
    :math:`e_m` peak at lags that differ exactly by the in-phase/quadrature (IQ) skew
    :math:`\tau`, regardless of frequency offset, phase noise and polarization rotation. Since
    :math:`r_I^2` and :math:`r_Q^2` do not change when :math:`r` is conjugated, the estimate is
    also valid when the received modes (or some of them) are conjugated versions of the
    transmitted ones, e.g. due to swapped I/Q channels or spectral inversion. Note that the I
    and Q components of the received signal alone do not carry this information, since the I and
    Q components of square QAM symbols are independent.

    The skew is estimated in two steps:

    1. Integer part: difference between the positions of the peaks of the circular
       cross-correlations of :math:`r_I^2` and :math:`r_Q^2` with the periodic
       :math:`e_m`, searched over all circular shifts of the period, so that the
       received record may start anywhere in the transmitted sequence and be shorter
       or longer than it. Arbitrarily large skews (up to half the period, or
       `param.maxSkew`) are supported.
    2. Fractional part: after aligning Q to I, the phase of the ratio between the
       cross-spectra of :math:`r_Q^2` and :math:`r_I^2` with :math:`e_m` is
       :math:`-2\pi f\tau`, and :math:`\tau` is obtained from a weighted least-squares
       fit of its slope. Since squaring doubles the bandwidth, only frequencies free
       of aliasing, :math:`|f| < (SpS - 1 - \alpha)R_s`, are used: the fractional
       estimate requires at least 2 samples per symbol (SpS) (with SpS = 1, only the integer
       part is estimated). The estimate is refined iteratively.

    The method requires a reference with non-constant instantaneous power: QAM
    symbols, or the pulse-shaped waveform of any format. For constant-modulus symbol
    references (e.g. quadrature phase shift keying (QPSK)), use the transmitted waveform as
    reference.
    """
    if param is None:
        param = []

    SpS = getattr(param, "SpS", 2)
    rollOff = getattr(param, "rollOff", 0.1)
    fitBand = getattr(param, "fitBand", None)
    Nfft = getattr(param, "Nfft", 1024)
    nIter = getattr(param, "nIter", 3)
    Fs = getattr(param, "Fs", None)
    maxSkew = getattr(param, "maxSkew", None)
    printResults = getattr(param, "printResults", False)

    rx = np.asarray(rx)
    tx = np.asarray(tx)
    if rx.ndim == 1:
        rx = rx.reshape(-1, 1)
    if tx.ndim == 1:
        tx = tx.reshape(-1, 1)

    N, nModes = rx.shape
    P = tx.shape[0]  # period of the reference

    if fitBand is None:
        fitBand = 0.9 * min(SpS / 2, SpS - 1 - rollOff)
    fMax = fitBand / SpS  # cycles/sample
    Nfft = min(Nfft, N)

    # instantaneous power of one period of the reference, extended periodically so
    # that every circular shift of the period overlaps the whole received record
    e = np.stack([_centeredSq(tx[:, m]) for m in range(tx.shape[1])], axis=1)
    eExt = np.tile(e, (int(np.ceil((N + P - 1) / P)), 1))[: N + P - 1]

    skew = np.zeros(nModes)
    for n in range(nModes):
        a = _centeredSq(rx[:, n].real)
        b = _centeredSq(rx[:, n].imag)

        # 1) integer part: circular offsets o (rx[n] ~ tx[(n + o) mod P]) of the
        # correlation peaks of rI^2 and rQ^2 with e_m
        nModesTx = e.shape[1]
        score = np.zeros(nModesTx)
        cIm, cQm = [], []
        for m in range(nModesTx):
            cI = correlate(eExt[:, m], a, mode="valid", method="fft")  # length P
            cQ = correlate(eExt[:, m], b, mode="valid", method="fft")
            score[m] = np.max(cI) + np.max(cQ)
            cIm.append(cI)
            cQm.append(cQ)
        m = int(np.argmax(score))  # dominant transmitted mode
        cI, cQ = cIm[m], cQm[m]

        oI = int(np.argmax(cI))
        # skew (Q lags I by k samples) associated with each offset of Q, in (-P/2, P/2]
        kAll = (oI - np.arange(P) + P // 2) % P - P // 2
        if maxSkew is not None:
            cQ = np.where(np.abs(kAll) <= maxSkew, cQ, -np.inf)
        k = int(kAll[np.argmax(cQ)])

        # reference aligned with the I component: eAl[n] ~ a[n]
        eAl = eExt[oI : oI + N, m]

        # 2) fractional part
        tau = float(k)
        if fMax > 0:
            for _ in range(nIter):
                xQ = compensateIQSkew(1j * rx[:, n].imag, tau)
                bAl = _centeredSq(xQ.imag)
                tau += _residualSkew(a, bAl, eAl, fMax, Nfft)
        skew[n] = tau

    if printResults:
        print("Estimated IQ skew (Q with respect to I):")
        for n in range(nModes):
            line = f"  mode {n}: {skew[n]:+.3f} samples ({skew[n] / SpS:+.4f} symbol periods)"
            if Fs is not None:
                line += f", {skew[n] / Fs * 1e12:+.3f} ps"
            print(line)

    return skew


def estimateNoiseVar(sigIn, constSymb, px, SNR=None):
    r"""
    Normalize the power of the signal, excluding the noise, and estimate the noise variance.

    Parameters
    ----------
    sigIn : complex-valued np.array
        Received constellation symbols, with shape (nSymbols, nModes).
    constSymb : complex-valued np.array
        Constellation symbols, with unit average power.
    px : np.array
        Probabilities of the constellation symbols.
    SNR : float, optional
        Signal-to-noise ratio [dB]. [default: None, i.e. estimated from the symbols]

    Returns
    -------
    sigOut : complex-valued np.array
        Symbols in which the signal has unit power in each mode.
    noiseVar : np.array
        Variance of the complex additive noise of each mode, after the normalization.

    Notes
    -----
    The signal-to-noise ratio (SNR) is estimated with the second- and fourth-order moments of
    the received symbols, which do not depend on the phase noise. For a signal with power
    :math:`S` and kurtosis :math:`\kappa = E[|x|^4]/E[|x|^2]^2`, and a Gaussian noise with power
    :math:`1 - S`,

    .. math::
        E[|y|^2] = 1, \qquad E[|y|^4] = \kappa S^2 + 4S(1-S) + 2(1-S)^2, \tag{1}

    which gives

    .. math::
        S = \sqrt{\frac{2 - E[|y|^4]}{2 - \kappa}}, \qquad SNR = \frac{S}{1 - S}. \tag{2}

    The estimate is limited to the interval from 0 dB to 30 dB.
    """
    power = np.mean(np.abs(sigIn) ** 2, axis=0)
    power = np.where(power > 0, power, 1)

    if SNR is None:
        kurtosisTx = np.sum(px * np.abs(constSymb) ** 4)
        kurtosisRx = np.mean(np.abs(sigIn) ** 4, axis=0) / power**2
        S = np.sqrt(np.maximum(2 - kurtosisRx, 0) / (2 - kurtosisTx))
        S = np.clip(S, 1 / 2, 1000 / 1001)
        noiseVar = (1 - S) / S
        logg.info(f"Estimated SNR (dB): {np.round(-10*np.log10(noiseVar), 2)}")
    else:
        noiseVar = np.full(sigIn.shape[1], 10 ** (-SNR / 10))

    # the power of the received symbols is the sum of the ones of the signal and noise
    sigOut = sigIn * np.sqrt((1 + noiseVar) / power)

    return sigOut, noiseVar


def estimateLaserModel(sigIn, symbTx, Ts, maxLasers=2, fMin=2e6):
    r"""
    Estimate an equivalent model of the phase and amplitude noise of the lasers.

    Parameters
    ----------
    sigIn : complex-valued np.array
        Received symbols of the training sequence, with shape (nSymbols, nModes) or
        (nSymbols,), with at least 256 symbols. Several thousands are recommended, unless the
        model is only the first step of a semi-blind estimation (see
        :func:`optic.dsp.carrierRecovery.cpr`). All the modes must be affected by the same lasers.
    symbTx : complex-valued np.array
        Transmitted symbols, synchronized with `sigIn`. Zeros are not allowed.
    Ts : float
        Symbol period [s].
    maxLasers : int, optional
        Maximum number of lasers with relaxation oscillations. [default: 2]
    fMin : float, optional
        Lowest frequency used [Hz]. The noise below it is attributed to the drift of the
        frequency offset. [default: 2 MHz]

    Returns
    -------
    model : optic.utils.parameters object
        Estimated model, or None if the inputs are invalid.

        - model.lw0 : linewidth of the phase noise that is a random walk [Hz].
        - model.lw, model.alpha, model.fR, model.K : lists with the parameters of each laser with relaxation oscillations (see :func:`optic.models.devices.semiconductorLaser`), empty if they were not detected. The sign of alpha is positive for lasers of the transmitter and negative for local oscillators.
        - model.noiseVar : variance of the additive noise of each mode, for a signal with unit power.

    Notes
    -----
    Without the modulation, which is known, the phase :math:`\phi_n` and the amplitude
    :math:`1 + \rho_n` of the carrier can be measured symbol by symbol (see
    :func:`carrierPeriodograms`), with an additive noise. The algorithm finds the parameters of
    the lasers whose theoretical spectra (see :func:`optic.models.laserDynamics.carrierNoiseSpectra`)
    are the most likely, given the measured ones. Each parameter has a visible effect on the
    spectra:

    - :math:`f_R` is the position of the peak due to the relaxation oscillations, and :math:`K`
      gives its width;
    - the height of the peak in the spectrum of the amplitude gives the power of the
      spontaneous emission, and the ratio between the peaks of the phase and of the amplitude
      gives :math:`|\alpha|`;
    - the sign of the cross-spectrum gives the sign of :math:`\alpha`, i.e., it tells whether
      the laser is in the transmitter or in the receiver;
    - the spectrum of the amplitude at high frequencies gives the variance of the noise.

    Models with 0, 1, ..., `maxLasers` lasers with relaxation oscillations are fitted, with the
    minimization of :func:`whittleCost`, :math:`J`. More parameters always reduce :math:`J`, even
    if they only describe the randomness of the measurement. Therefore, the model with the
    smallest Bayesian information criterion is selected,

    .. math::
        BIC = 2J + n_{par}\ln n_{freq}. \tag{1}

    As :math:`J` has several local minima, the minimization starts from the best points of a grid.

    It is an equivalent model: it reproduces the statistics of the carrier, but its parameters
    are not necessarily the ones of each laser. For example, if two lasers have the same
    :math:`f_R`, different divisions of the noise between them give almost the same spectra. The
    duration of the training sequence limits the resolution in frequency,
    :math:`1/(n_{symb}T_s)`, which should be smaller than the width of the peak,
    :math:`Kf_R^2/(2\pi)`.

    References
    ----------
    [1] P. Whittle, "Estimation and information in stationary time series," Arkiv för Matematik, vol. 2, no. 5, pp. 423-434, 1953, doi: 10.1007/BF02590998.

    [2] G. Schwarz, "Estimating the dimension of a model," The Annals of Statistics, vol. 6, no. 2, pp. 461-464, 1978, doi: 10.1214/aos/1176344136.

    [3] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.
    """
    sigIn = sigIn.reshape(len(sigIn), -1)
    symbTx = symbTx.reshape(len(symbTx), -1)

    if sigIn.shape != symbTx.shape or len(sigIn) < 256:
        logg.error("The training sequence must have at least 256 symbols of each mode.")
        return None
    if np.any(symbTx == 0):
        logg.error("The training sequence must not have symbols equal to zero.")
        return None

    symbTx = symbTx / np.sqrt(np.mean(np.abs(symbTx) ** 2, axis=0))
    f, count, Iphi, Irho, Icross, floor = carrierPeriodograms(sigIn, symbTx, Ts, fMin)
    data = (f, count, Iphi, Irho, Icross, Ts)

    # initial values and bounds of the logarithms of lw0 and of the noise floor
    noise = np.mean(floor)
    theta = np.log([100e3, noise])
    bounds = [(0, np.log(1e9)), (np.log(noise / 30), np.log(3 * noise))]

    # the same for log(lwST), alpha, log(fR) and log(K) of each laser
    boundsLaser = [
        (np.log(10), np.log(1e8)),
        (-20, 20),
        (np.log(50e6), np.log(1 / (4 * Ts))),
        (np.log(1e-12), np.log(1e-7)),
    ]
    grid = [
        [np.log(lwST), alpha, np.log(fR), np.log(K)]
        for lwST in (10e3, 50e3)
        for alpha in (-3, 3)
        for fR in np.geomspace(200e6, 1 / (4 * Ts), 40)
        for K in (0.1e-9, 0.5e-9)
    ]

    bestBIC = np.inf
    for nLasers in range(maxLasers + 1):
        if nLasers == 0:
            starts = [theta]
        else:
            # add a laser to the previous model
            starts = [np.concatenate((theta, laser)) for laser in grid]
            if nLasers > 1:
                # two lasers can have the same resonance frequency: divide the noise of the
                # last one between the transmitter and the receiver
                halved = theta - np.log(2) * (np.arange(len(theta)) == len(theta) - 4)
                starts.append(np.concatenate((halved, halved[-4:] * [1, -1, 1, 1])))
            bounds = bounds + boundsLaser

            costs = [whittleCost(start, *data) for start in starts]
            best = list(np.argsort(costs)[:3])
            if nLasers > 1:
                best.append(len(starts) - 1)
            starts = [starts[i] for i in best]

        fits = [
            minimize(whittleCost, start, args=data, method="L-BFGS-B", bounds=bounds)
            for start in starts
        ]
        fit = min(fits, key=lambda result: result.fun)
        theta = fit.x

        BIC = 2 * fit.fun + len(theta) * np.log(np.sum(count))
        if BIC < bestBIC:
            bestBIC = BIC
            model, noise = vectorToLaserModel(theta)

    # noise of each mode: the floor also has a small contribution of the lasers, common to
    # all the modes. The division by |s|^2 increased the noise by E[1/|s|^2]/2.
    noise = np.maximum(noise + floor - np.mean(floor), noise / 10)
    model.noiseVar = 2 * noise / np.mean(1 / np.abs(symbTx) ** 2, axis=0)

    logg.info(f"Estimated SNR (dB): {np.round(-10*np.log10(model.noiseVar), 2)}")
    logg.info(f"Linewidth of the Lorentzian phase noise: {model.lw0/1e3:.1f} kHz")
    for lw, alpha, fR, K in zip(model.lw, model.alpha, model.fR, model.K):
        logg.info(
            f"Laser with relaxation oscillations: lw = {lw/1e3:.1f} kHz, "
            f"alpha = {alpha:.2f}, fR = {fR/1e9:.3f} GHz, K = {K*1e9:.3f} ns"
        )

    return model


def detectAlphaSign(sigIn, symbTx, Ts, param):
    r"""
    Detect the sign of the correlation between the phase and the amplitude noise of the carrier.

    Parameters
    ----------
    sigIn : complex-valued np.array
        Received symbols, with shape (nSymbols, nModes).
    symbTx : complex-valued np.array
        Transmitted or decided symbols, with unit average power and the same shape.
    Ts : float
        Symbol period [s].
    param : optic.utils.parameters object
        Parameters of the laser: param.lw [default: 500 kHz], param.alpha [default: 0],
        param.fR [default: 1 GHz] and param.K [default: 0.1 ns].

    Returns
    -------
    int
        Sign of :math:`\alpha` in the model of the carrier: 1 if the relaxation oscillations are
        the ones of the transmitter laser, and -1 if they are the ones of the local oscillator.

    Notes
    -----
    The received signal is proportional to the field of the transmitter laser and to the
    conjugate of the field of the local oscillator, which inverts the phase, but not the
    amplitude. With the other parameters known, the two hypotheses have the same spectra of the
    phase and of the amplitude, and opposite cross-spectra, :math:`\pm S_{\phi\rho}`. Hence,
    the difference between their costs, given by :func:`whittleCost`, only depends on the measured
    cross-periodogram :math:`I_{\phi\rho}`, and the most likely sign is

    .. math::
        \mathrm{sign}\left\{\sum_f \frac{\mathrm{Re}\{S_{\phi\rho}^*I_{\phi\rho}\}}
        {\det\mathbf{S}}\right\}, \tag{1}

    where :math:`S_{\phi\rho}` is calculated for :math:`\alpha > 0`. It is a matched filter: the
    frequencies close to the resonance, where the correlation is strong, have larger weights.
    """
    model = parameters()
    model.lw0 = 0
    model.lw = [getattr(param, "lw", 500e3)]
    model.alpha = [abs(getattr(param, "alpha", 0))]
    model.fR = [getattr(param, "fR", 1e9)]
    model.K = [getattr(param, "K", 0.1e-9)]

    f, count, _, _, Icross, floor = carrierPeriodograms(sigIn, symbTx, Ts)
    Sphi, Srho, Scross = carrierNoiseSpectra(f, model, Ts)
    noise = np.mean(floor)
    Sphi = Sphi + noise * np.abs(np.exp(2j * np.pi * f * Ts) - 1) ** 2
    det = Sphi * (Srho + noise) - np.abs(Scross) ** 2

    correlation = np.sum(count * np.real(np.conj(Scross) * Icross) / det)

    return 1 if correlation >= 0 else -1


def vectorToLaserModel(theta):
    """
    Convert the vector of parameters used in the optimization to a model of the lasers.

    Parameters
    ----------
    theta : np.array
        Logarithms of lw0 and of the noise floor, followed by the logarithm of the
        Schawlow-Townes linewidth, alpha, log(fR) and log(K) of each laser. The logarithms
        keep the parameters positive and with similar magnitudes.

    Returns
    -------
    model : optic.utils.parameters object
        Model of the lasers (see :func:`estimateLaserModel`), without the variance of the noise.
    noise : float
        Noise floor of the measured amplitude.
    """
    lasers = theta[2:].reshape(-1, 4)
    alpha = lasers[:, 1]

    model = parameters()
    model.lw0 = np.exp(theta[0])
    model.lw = list(np.exp(lasers[:, 0]) * (1 + alpha**2))
    model.alpha = list(alpha)
    model.fR = list(np.exp(lasers[:, 2]))
    model.K = list(np.exp(lasers[:, 3]))

    return model, np.exp(theta[1])


def carrierPeriodograms(sigIn, symbTx, Ts, fMin=2e6, nAvg=9, resolution=0.004):
    r"""
    Periodograms of the phase and amplitude noise of the carrier, for known symbols.

    Parameters
    ----------
    sigIn : complex-valued np.array
        Received symbols, with shape (nSymbols, nModes).
    symbTx : complex-valued np.array
        Transmitted symbols, with unit average power and the same shape.
    Ts : float
        Symbol period [s].
    fMin : float, optional
        Lowest frequency used [Hz]. [default: 2 MHz]
    nAvg : int, optional
        Length of the moving average that gives the reference phase. [default: 9]
    resolution : float, optional
        Relative width of the groups of frequencies that are averaged. [default: 0.004]

    Returns
    -------
    f : np.array
        Average frequency of each group [Hz].
    count : np.array
        Number of frequencies of each group.
    Iphi, Irho, Icross : np.array
        Periodograms of the phase increments and of the amplitude noise, and
        cross-periodogram, averaged over the modes.
    floor : np.array
        Average periodogram of the amplitude above a quarter of the symbol rate, for each mode.

    Notes
    -----
    The product :math:`u_n = y_ns_n^*` of the received symbol and the conjugate of the
    transmitted one has the phase of the carrier. As the phase of a single symbol can be very
    noisy, its unwrapping would fail. A reference :math:`\phi^{ref}_n`, given by the unwrapped
    phase of a short moving average of :math:`u_n`, is removed before the calculation:

    .. math::
        v_n = u_ne^{-j\phi^{ref}_n}, \qquad \phi_n = \phi^{ref}_n + \arg\{v_n\}, \qquad
        1 + \rho_n = \frac{\mathrm{Re}\{v_n\}}{g|s_n|^2}, \tag{1}

    where :math:`g` normalizes the average amplitude. The phase is not stationary, but its
    increments are. The average increment, due to the frequency offset, is removed. From the
    discrete Fourier transforms (DFTs) :math:`X_\phi` and :math:`X_\rho` of the increments and
    of :math:`\rho_n`, with a Hann window,

    .. math::
        I_\phi = |X_\phi|^2, \qquad I_\rho = |X_\rho|^2, \qquad I_{\phi\rho} = X_\phi X_\rho^*.
        \tag{2}

    Neighbor frequencies are averaged to reduce the number of points. The width of the groups
    is proportional to the frequency, e.g. 4 MHz at 1 GHz.
    """
    u = sigIn * np.conj(symbTx)
    phaseRef = np.unwrap(np.angle(movingAverage(u, nAvg)), axis=0)
    v = u * np.exp(-1j * phaseRef)
    energy = np.abs(symbTx) ** 2

    increments = np.diff(phaseRef + np.angle(v), axis=0)
    rho = v.real / energy * np.mean(energy, axis=0) / np.mean(v.real, axis=0)
    rho = rho[:-1]

    N = len(increments)
    window = np.hanning(N)[:, None]
    window = window / np.sqrt(np.sum(window**2))
    ind = np.arange(1, N // 2)
    Xphi = np.fft.fft(window * (increments - np.mean(increments, axis=0)), axis=0)[ind]
    Xrho = np.fft.fft(window * (rho - np.mean(rho, axis=0)), axis=0)[ind]
    f = ind / (N * Ts)

    floor = np.mean(np.abs(Xrho[f > 1 / (4 * Ts)]) ** 2, axis=0)

    # average the modes and the frequencies of each group
    used = f >= fMin
    f = f[used]
    group = np.floor(np.log(f / f[0]) / resolution).astype(int)
    _, group, count = np.unique(group, return_inverse=True, return_counts=True)

    spectra = [
        np.mean(np.abs(Xphi) ** 2, axis=1)[used],
        np.mean(np.abs(Xrho) ** 2, axis=1)[used],
        np.mean(Xphi * np.conj(Xrho), axis=1)[used],
    ]
    Iphi, Irho = [np.bincount(group, I) / count for I in spectra[:2]]
    Icross = (
        np.bincount(group, spectra[2].real) + 1j * np.bincount(group, spectra[2].imag)
    ) / count

    return np.bincount(group, f) / count, count, Iphi, Irho, Icross, floor


def whittleCost(theta, f, count, Iphi, Irho, Icross, Ts):
    r"""
    Negative log-likelihood of the periodograms of the carrier, given a model of the lasers.

    Parameters
    ----------
    theta : np.array
        Parameters of the model (see :func:`vectorToLaserModel`).
    f, count, Iphi, Irho, Icross : np.array
        Periodograms (see :func:`carrierPeriodograms`).
    Ts : float
        Symbol period [s].

    Returns
    -------
    float
        Cost, which is minimal for the most likely model.

    Notes
    -----
    For a long sequence, the discrete Fourier transforms (DFTs) of the increments of the phase
    and of the amplitude at each frequency are approximately Gaussian and independent of the
    ones at the other frequencies, with covariance

    .. math::
        :nowrap:

        \begin{equation}
            \mathbf{S} = \begin{bmatrix} S_\phi + r|e^{j\omega T_s} - 1|^2 & S_{\phi\rho} \\
            S_{\phi\rho}^* & S_\rho + r \end{bmatrix}, \tag{1}
        \end{equation}

    where :math:`r` is the variance of the additive noise in each quadrature. The noise of the
    phase is filtered by the difference between consecutive symbols. The negative
    log-likelihood is, except for a constant [1],

    .. math::
        J = \sum_f \ln\det\mathbf{S} + \mathrm{tr}\{\mathbf{S}^{-1}\mathbf{I}\}, \tag{2}

    where :math:`\mathbf{I}` is the matrix with the measured periodograms. In the scalar case,
    each term, :math:`\ln S + I/S`, is minimal for :math:`S = I`. The logarithm penalizes models
    with more noise than the measured one, and the ratio the ones with less noise.

    References
    ----------
    [1] P. Whittle, "Estimation and information in stationary time series," Arkiv för Matematik, vol. 2, no. 5, pp. 423-434, 1953, doi: 10.1007/BF02590998.
    """
    model, noise = vectorToLaserModel(theta)
    Sphi, Srho, Scross = carrierNoiseSpectra(f, model, Ts)
    Sphi = Sphi + noise * np.abs(np.exp(2j * np.pi * f * Ts) - 1) ** 2
    Srho = Srho + noise

    det = Sphi * Srho - np.abs(Scross) ** 2
    trace = (Srho * Iphi + Sphi * Irho - 2 * np.real(np.conj(Scross) * Icross)) / det

    return np.sum(count * (np.log(det) + trace))
