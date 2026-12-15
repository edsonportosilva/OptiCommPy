"""
=====================================================================
DSP algorithms for parameter estimation (:mod:`optic.dsp.estimation`)
=====================================================================

.. autosummary::
   :toctree: generated/

   estimateIQImbalanceWL -- Estimate receiver IQ imbalance and IQ skew from the taps of a widely-linear MIMO equalizer.
"""

"""Estimators of physical/device parameters from simulated or experimental data."""
import numpy as np
import scipy.constants as const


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
        print("Estimated receiver IQ impairments (from WL equalizer taps):")
        for N in range(nModes):
            print(
                f"  mode {N}: amp. imbalance = {ampImb[N]:+.3f} dB, "
                f"phase imbalance = {np.rad2deg(phaseImb[N]):+.3f} deg, "
                f"IQ skew = {timeSkew[N] * 1e12:+.3f} ps "
                f"({timeSkew[N] * Rs:+.4f} symbol periods)"
            )

    return ampImb, phaseImb, timeSkew
