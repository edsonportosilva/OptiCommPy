"""
=====================================================================
DSP algorithms for parameter estimation (:mod:`optic.dsp.estimation`)
=====================================================================

.. autosummary::
   :toctree: generated/

   estimateIQImbalanceWL    -- Estimate receiver IQ imbalance and IQ skew from the taps of a widely-linear MIMO equalizer.
   estimateIQImbalanceBlind -- Blind estimation of receiver IQ imbalance and IQ skew from the second-order statistics of the received signal.
   wlIdentifiabilityIndex   -- Check whether the received signal allows receiver IQ impairments to be separated from the transmitted signal.
"""

"""Estimators of physical/device parameters from simulated or experimental data."""
import numpy as np
import scipy.constants as const
from scipy.optimize import least_squares


def _zToIQParams(g, φ):
    """Convert g = (1+ε)/(1-ε) and φ into the iqMixing convention (dB, rad)."""
    ε = (g - 1) / (g + 1)
    return 20 * np.log10(1 + ε), np.angle(np.exp(1j * φ))


def _printIQParams(title, ampImb, phaseImb, timeSkew, Rs):
    print(title)
    for N in range(len(ampImb)):
        print(
            f"  mode {N}: amp. imbalance = {ampImb[N]:+.3f} dB, "
            f"phase imbalance = {np.rad2deg(phaseImb[N]):+.3f} deg, "
            f"IQ skew = {timeSkew[N] * 1e12:+.3f} ps "
            f"({timeSkew[N] * Rs:+.4f} symbol periods)"
        )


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

    In the frequency domain, the IQ imbalance and skew of the receiver front-end of
    mode :math:`n` (Eq. (2) of :func:`optic.dsp.core.iqMixing`, followed by the skew)
    map the ideal received field :math:`r_n` to

    .. math::
        X_n(f) = K_{1,n}(f) R_n(f) + K_{2,n}(f) R_n^*(-f), \tag{1}

    with :math:`K_1(f) = [\alpha D_I(f) + \beta D_Q(f)]/2`, :math:`K_2(f) =
    [\alpha^* D_I(f) - \beta^* D_Q(f)]/2`, :math:`\alpha = (1-\epsilon)e^{j\phi/2}`,
    :math:`\beta = (1+\epsilon)e^{-j\phi/2}`, :math:`D_I(f) = e^{j\pi f\tau}` and
    :math:`D_Q(f) = e^{-j\pi f\tau}`. Since this distortion acts separately on each
    received mode, the widely-linear equalizer that undoes it together with the linear
    channel :math:`\mathbf{A}(f)` (polarization rotation, PMD, residual CD, ...) is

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

    If a static filter :math:`H_{pre}(f)` (e.g. EDC) is applied between the front-end
    and the equalizer, the measured ratio becomes :math:`\rho_n(f)H_{pre}(f)/\tilde{H}_{pre}(f)`.
    For EDC, :math:`\tilde{H}_{EDC} = 1/H_{EDC}` and the function removes the factor
    :math:`H_{EDC}^2(f)` when ``param.L > 0``.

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
        raise ValueError("H and H_ must have the same shape.")

    nModes = int(np.round(np.sqrt(H.shape[0])))
    if nModes**2 != H.shape[0]:
        raise ValueError("H must have nModes**2 rows.")
    nTaps = H.shape[1]

    Fs = SpS * Rs
    f = np.fft.fftshift(np.fft.fftfreq(Nfft, 1 / Fs))

    # Frequency response of each filter. The equalizer output is
    # y[k] = sum_t h[t] x[k*SpS + t] (time-forward, centered at t = nTaps//2),
    # hence Y(f) = sum_t h[t] exp(+j2πf(t - c)/Fs) X(f).
    tc = np.arange(nTaps) - nTaps // 2
    E = np.exp(1j * 2 * np.pi * np.outer(tc, f) / Fs)  # (nTaps, Nfft)
    W1 = (H @ E).reshape(nModes, nModes, Nfft)  # W1[N, m, :]: input N -> output m
    W2 = (H_ @ E).reshape(nModes, nModes, Nfft)

    # static filter (EDC) applied between the front-end and the equalizer
    if L > 0:
        c_kms = const.c / 1e3
        λ = c_kms / Fc
        β2 = -(D * λ**2) / (2 * np.pi * c_kms)
        ω = 2 * np.pi * f
        Hedc = np.exp(-1j * (β2 / 2) * (ω**2) * L)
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
        ρ = np.sum(W2[N] * np.conj(W1[N]), axis=0) / (pw + np.finfo(float).tiny)
        ρ = ρ / Hedc**2

        z = (1 + ρ[band]) / (1 - ρ[band])
        w = pw[band] / np.sum(pw[band])

        # amplitude imbalance: g = (1+ε)/(1-ε)
        g = np.exp(np.sum(w * np.log(np.abs(z))))
        ε = (g - 1) / (g + 1)
        ampImb[N] = 20 * np.log10(1 + ε)

        # phase: arg z(f) = φ - 2πfτ (unwrapped from the band center)
        i0 = np.argmin(np.abs(fb))
        phase = np.angle(z)
        phase = np.concatenate(
            (np.unwrap(phase[i0::-1])[::-1], np.unwrap(phase[i0:])[1:])
        )
        A = np.vstack((np.ones_like(fb), -2 * np.pi * fb)).T
        sw = np.sqrt(w)
        φ, τ = np.linalg.lstsq(A * sw[:, None], phase * sw, rcond=None)[0]

        phaseImb[N] = np.angle(np.exp(1j * φ))
        timeSkew[N] = τ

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
    :math:`P(f) = \mathbb{E}[X(f)X(-f)]` of the received signal (averaged over FFT
    blocks of the whole record), the pseudo-spectrum of :math:`C` is

    .. math::
        P_C(f) = P(f) + \rho(-f)S(f) + \rho(f)S(-f) + \rho(f)\rho(-f)P^*(f), \tag{1}

    and :math:`(\epsilon, \phi, \tau)` are found by nonlinear least squares,
    minimizing the normalized impropriety :math:`|P_C(f)|^2/[S_C(f)S_C(-f)]`, weighted
    by :math:`\sqrt{S(f)S(-f)}` within :math:`|f| \leq` ``fitBand`` :math:`\times R_s`.

    The assumption holds when the transmitted polarizations are independent proper
    signals (e.g. QAM), or when the phase between transmitter laser and local
    oscillator varies along the record (frequency offset and/or phase noise). The
    latter also averages out the impropriety created at the transmitter, so that, with
    enough phase rotation, the estimates are insensitive both to transmitter IQ
    imbalance and to polarizations that carry conjugate copies of the same symbols.
    With conjugate polarizations and no phase rotation, the receiver impairments are
    not identifiable by any method (see :func:`wlIdentifiabilityIndex`).

    The IQ skew is only weakly observable from second-order statistics: if the
    spectrum of :math:`r` is symmetric, its I and Q components are uncorrelated at
    every lag and a pure delay between them leaves the signal proper. The skew is then
    poorly determined and, since it is coupled to the phase imbalance in the model,
    it also degrades the phase estimate. Reliable estimates therefore require an
    asymmetric received spectrum, e.g. a frequency offset between transmitter laser
    and local oscillator (a few hundred MHz to 1 GHz suffice). Even then, the skew is
    less accurate than with :func:`estimateIQImbalanceWL`, which also exploits the
    constellation. Use this function mainly as an equalizer-free cross-check.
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
        raise ValueError("sigIn must have at least Nfft samples.")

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

        def residuals(θ):
            lg, φ, τn = θ  # log(g), phase, skew in symbol periods
            τ = τn / Rs
            zp = np.exp(lg + 1j * φ - 1j * 2 * np.pi * fu * τ)
            zn = np.exp(lg + 1j * φ + 1j * 2 * np.pi * fu * τ)
            ρp = (zp - 1) / (zp + 1)
            ρn = (zn - 1) / (zn + 1)
            Pc = Pp + ρn * Sp + ρp * Sn + ρp * ρn * np.conj(Pp)
            Scp = Sp + np.abs(ρp) ** 2 * Sn + 2 * np.real(np.conj(ρp) * Pp)
            Scn = Sn + np.abs(ρn) ** 2 * Sp + 2 * np.real(np.conj(ρn) * Pp)
            γ = sw * Pc / np.sqrt(Scp * Scn)
            return np.concatenate((γ.real, γ.imag))

        best = None
        for τ0 in (-0.25, 0.0, 0.25):  # a few starting points for the skew
            sol = least_squares(residuals, x0=[0.0, 0.0, τ0], method="lm")
            if best is None or sol.cost < best.cost:
                best = sol

        lg, φ, τn = best.x
        ampImb[N], phaseImb[N] = _zToIQParams(np.exp(lg), φ)
        timeSkew[N] = τn / Rs

    if printResults:
        _printIQParams(
            "Estimated receiver IQ impairments (blind, second-order statistics):",
            ampImb,
            phaseImb,
            timeSkew,
            Rs,
        )

    return ampImb, phaseImb, timeSkew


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
    receiver IQ impairments cannot be told apart from the transmitted signal. Only the
    zero-lag covariance is used, which suffices as an indicator.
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
        λ = np.linalg.eigvalsh(v.conj().T @ v / blockLen)
        ratios[b] = λ[0] / λ[-1]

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
