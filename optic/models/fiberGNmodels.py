r"""
===================================================================================
Gaussian noise (GN) models of the optical fiber (:mod:`optic.models.fiberGNmodels`)
===================================================================================

.. autosummary::
   :toctree: generated/

   GNmodelNyquistWDM        -- Calculate the nonlinear interference power of a Nyquist WDM link with the GN model
   EGNmodelNyquistWDM       -- Calculate the nonlinear interference power of a Nyquist WDM link with the EGN model
   aseNyquistWDM            -- Calculate the accumulated ASE noise power in a multi-span EDFA link
   GNmodelOSNR              -- Calculate the OSNR of a Nyquist WDM link as a function of the launch power
   EGNmodelSpectrum         -- Power spectral density of the nonlinear interference with the EGN model
   linkFunctionTable        -- Tabulate the integrals of the link function of the EGN model
"""

"""Gaussian noise (GN) and enhanced Gaussian noise (EGN) models of the optical fiber."""
import numpy as np
import scipy.constants as const

from optic.comm.modulation import excessMoments, grayMapping
from optic.utils import dB2lin, dBm2W, parameters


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
    are integrated numerically by :func:`EGNmodelSpectrum`.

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
