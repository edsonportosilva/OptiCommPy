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
   gaussLegendre            -- Calculate the nodes and weights of the Gauss-Legendre quadrature
"""

"""Gaussian noise (GN) and enhanced Gaussian noise (EGN) models of the optical fiber."""
import copy
import logging as logg

import numpy as np
import scipy.constants as const
from numba import njit, prange

from optic.comm.modulation import excessMoments, grayMapping
from optic.utils import dB2lin, dBm2W, parameters


def GNmodelNyquistWDM(Ptx, param):
    r"""
    Calculate the nonlinear interference power of a Nyquist WDM link with the GN model.

    Parameters
    ----------
    Ptx : scalar or np.array
        Launch power per channel [dBm].
    param : optic.utils.parameters object
        Parameters of the WDM signal and of the link:

        - param.Bch : bandwidth of each channel (equal to the symbol rate for Nyquist pulses) [Hz][default: 32e9 Hz]
        - param.Nch : number of WDM channels [default: 5]
        - param.wdmGridSpacing : channel spacing [Hz][default: 50e9 Hz]
        - param.Ltotal : total link length, scalar or np.array [km][default: 800 km]
        - param.Lspan : span length [km][default: 50 km]
        - param.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km]
        - param.gamma : fiber nonlinear parameter [1/W/km][default: 1.3 1/W/km]
        - param.Fc : central optical frequency [Hz][default: 193.1e12 Hz]
        - param.Bref : reference noise bandwidth [Hz][default: 12.5e9 Hz]

    Returns
    -------
    Pnli : scalar or np.array
        Power of the nonlinear interference noise [W] in the bandwidth Bref,
        accumulated over the spans of the link.

    Notes
    -----
    The number of spans is :math:`N_s = \lfloor L_{total}/L_s\rfloor`. If ``param.Ltotal`` is an array, the
    nonlinear interference (NLI) is calculated for each length of the link.

    In uncompensated links, the NLI behaves approximately as additive Gaussian noise. For
    :math:`N_{ch}` channels with rectangular spectra of bandwidth :math:`B_{ch}`, launch power
    :math:`P` and spacing :math:`\Delta f`, the power of the NLI generated in one span, in the
    center channel and in the bandwidth :math:`B_{ref}`, is ([1], Eqs. (26) and (39))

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

    These closed-form expressions approximate the integral of the Gaussian noise (GN) model for
    identical spans, whose loss is exactly compensated by erbium-doped fiber amplifiers (EDFAs),
    and channels with :math:`B_{ch}` above 25 GHz. The loss of the spans should be greater than
    about 10 dB and the dispersion should not be very low. The NLI is evaluated at the center of
    the channel and assumed to be white within it. Compared with the numerical integration of
    [1], Eq. (2), the error is below 0.4 dB for spans of 80 and 100 km, and the NLI is
    underestimated by about 0.6 dB for spans of 50 km with 0.2 dB/km. The model assumes signals
    with Gaussian statistics, and overestimates the NLI of the quadrature amplitude modulation
    (QAM) formats, mainly in the first spans. The enhanced Gaussian noise (EGN) model
    (:func:`EGNmodelNyquistWDM`) removes this assumption.

    Examples
    --------
    NLI power, in dBm, of a link with 10 spans of 80 km and 11 channels of 32 GBd, for the
    launch powers of 0 and 1 dBm per channel. The NLI increases by 3 dB per dB:

    >>> param = parameters()
    >>> param.Nch, param.wdmGridSpacing = 11, 37.5e9
    >>> param.Ltotal, param.Lspan = 800, 80
    >>> Pnli = GNmodelNyquistWDM(np.array([0, 1]), param)
    >>> np.round(10 * np.log10(Pnli / 1e-3), 2)
    array([-23.88, -20.88])

    References
    ----------
    [1] P. Poggiolini, G. Bosco, A. Carena, V. Curri, Y. Jiang, e F. Forghieri, “The GN-Model of Fiber Non-Linear Propagation and its Applications”, Journal of Lightwave Technology, vol. 32, nº 4, p. 694–721, fev. 2014, doi: 10.1109/JLT.2013.2295208.

    [2] P. Poggiolini, “The GN Model of Non-Linear Propagation in Uncompensated Coherent Optical Systems”, Journal of Lightwave Technology, vol. 30, nº 24, p. 3857–3879, dez. 2012, doi: 10.1109/JLT.2012.2217729.
    """
    # check input parameters
    Bch = getattr(param, "Bch", 32e9)
    Nch = getattr(param, "Nch", 5)
    wdmGridSpacing = getattr(param, "wdmGridSpacing", 50e9)
    Ltotal = getattr(param, "Ltotal", 800)
    Ls = getattr(param, "Lspan", 50)
    alpha = getattr(param, "alpha", 0.2)
    D = getattr(param, "D", 16)
    gamma = getattr(param, "gamma", 1.3)
    Fc = getattr(param, "Fc", 193.1e12)
    Bref = getattr(param, "Bref", 12.5e9)

    # number of spans (the tolerance avoids the loss of a span due to rounding errors)
    Ns = np.floor(np.divide(Ltotal, Ls) + 1e-9)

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


def EGNmodelNyquistWDM(Ptx, param):
    r"""
    Calculate the nonlinear interference power of a Nyquist WDM link with the EGN model.

    Parameters
    ----------
    Ptx : scalar or np.array
        Launch power per channel [dBm].
    param : optic.utils.parameters object
        Parameters of the WDM signal and of the link:

        - param.Bch : bandwidth of each channel (equal to the symbol rate for Nyquist pulses) [Hz][default: 32e9 Hz]
        - param.Nch : number of WDM channels [default: 5]
        - param.wdmGridSpacing : channel spacing, not lower than Bch [Hz][default: 50e9 Hz]
        - param.Ltotal : total link length, scalar or np.array [km][default: 800 km]
        - param.Lspan : span length [km][default: 50 km]
        - param.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km]
        - param.gamma : fiber nonlinear parameter [1/W/km][default: 1.3 1/W/km]
        - param.Fc : central optical frequency [Hz][default: 193.1e12 Hz]
        - param.Bref : reference noise bandwidth [Hz][default: 12.5e9 Hz]
        - param.M : order of the modulation format, not used if constType is 'gaussian' [default: 16]
        - param.constType : modulation type (see :func:`optic.comm.modulation.grayMapping`), or 'gaussian' for symbols with Gaussian distribution [default: 'qam']
        - param.px : probabilities of the symbols. If None, a uniform distribution is used [default: None]
        - param.gridDensity : multiplies the number of points of the numerical integrations [default: 1]

    Returns
    -------
    Pnli : scalar or np.array
        Power of the nonlinear interference noise [W] in the bandwidth Bref,
        accumulated over the spans of the link. If a parameter is invalid, the error is logged
        and None is returned.

    Notes
    -----
    The Gaussian noise (GN) model assumes that the signal has Gaussian statistics, and
    overestimates the nonlinear interference (NLI) of the quadrature amplitude modulation (QAM)
    formats. The enhanced Gaussian noise (EGN) model removes this assumption with a correction
    that depends on the constellation ([1], Eqs. (1) and (5)). For channels with launch power
    :math:`P`, the power of the NLI in the center channel is

    .. math::
        P_{NLI} = P^3\frac{B_{ref}}{B_{ch}}\int_{-B_{ch}/2}^{B_{ch}/2}\left[\kappa_{GN}(f)
        + \Phi\,\kappa_\Phi(f) + \Psi\,\kappa_\Psi(f)\right]df, \tag{1}

    where :math:`\Phi` and :math:`\Psi` are given by :func:`optic.comm.modulation.excessMoments`, and
    the functions :math:`\kappa(f)`, which include the self-, cross- and multi-channel interference,
    are integrated numerically by :func:`EGNmodelSpectrum`.

    Differently from :func:`GNmodelNyquistWDM`, which uses closed-form expressions and the power spectral
    density at the center of the channel, the NLI is averaged over the bandwidth of the channel, as it is
    by a matched filter. With ``param.constType = 'gaussian'``, the result is the numerical integration of the GN model.

    The model assumes identical spans, whose loss is exactly compensated by erbium-doped fiber
    amplifiers (EDFAs), two polarizations with independent symbols and channels with rectangular
    spectra, equal powers and equal modulation formats. The accuracy is lower in the first
    spans. The power of the NLI includes the nonlinear phase noise, part of which can be
    compensated by the carrier phase recovery of the receiver. In this case, the NLI after the
    digital signal processing (DSP) is lower than the prediction (by less than 1 dB in
    simulations of the link of the example below with 16-QAM).

    Examples
    --------
    NLI power, in dBm, of a link with 10 spans of 80 km and 11 channels of 32 GBd, with launch power of
    0 dBm per channel, for QPSK, 64-QAM and Gaussian symbols:

    >>> param = parameters()
    >>> param.Nch, param.wdmGridSpacing = 11, 37.5e9
    >>> param.Ltotal, param.Lspan = 800, 80
    >>> Pnli = []
    >>> for param.M, param.constType in [(4, "qam"), (64, "qam"), (None, "gaussian")]:
    ...     Pnli.append(EGNmodelNyquistWDM(0, param))
    >>> np.round(10 * np.log10(np.array(Pnli) / 1e-3), 1)
    array([-26.5, -25.5, -24.1])

    References
    ----------
    [1] A. Carena, G. Bosco, V. Curri, Y. Jiang, P. Poggiolini, e F. Forghieri, “EGN model of non-linear fiber propagation”, Optics Express, vol. 22, nº 13, p. 16335–16362, jun. 2014, doi: 10.1364/OE.22.016335.
    """
    # check input parameters
    Bch = getattr(param, "Bch", 32e9)
    wdmGridSpacing = getattr(param, "wdmGridSpacing", 50e9)
    Ltotal = getattr(param, "Ltotal", 800)
    Bref = getattr(param, "Bref", 12.5e9)
    M = getattr(param, "M", 16)
    constType = getattr(param, "constType", "qam")
    px = getattr(param, "px", None)

    if wdmGridSpacing < Bch:
        logg.error("The channel spacing should not be lower than the channel bandwidth.")
        return None

    if constType.lower() == "gaussian":
        excessM4, excessM6 = 0, 0
    else:
        excessM4, excessM6 = excessMoments(grayMapping(M, constType), px)

    # average over the bandwidth of the channel, with Gauss-Legendre quadrature
    nodes, weights = gaussLegendre(12)

    # power spectral density of the NLI for a launch power of 1 W
    paramLink = copy.copy(param)  # keep the input object unchanged
    psdNLI = np.zeros(np.shape(Ltotal))
    for indLink, paramLink.Ltotal in np.ndenumerate(Ltotal):
        coeffGN, coeffM4, coeffM6 = EGNmodelSpectrum(nodes * Bch / 2, paramLink)
        coeffEGN = coeffGN + excessM4 * coeffM4 + excessM6 * coeffM6
        psdNLI[indLink] = np.sum(weights * coeffEGN) / 2

    return psdNLI[()] * dBm2W(Ptx) ** 3 * Bref


def aseNyquistWDM(param):
    r"""
    Calculate the accumulated ASE noise power in a multi-span EDFA link.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters of the link:

        - param.Ltotal : total link length, scalar or np.array [km][default: 800 km]
        - param.Lspan : span length [km][default: 50 km]
        - param.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.NF : amplifier noise figure [dB][default: 4.5 dB]
        - param.Fc : central optical frequency [Hz][default: 193.1e12 Hz]
        - param.Bref : reference noise bandwidth [Hz][default: 12.5e9 Hz]
        - param.lossIn : extra loss before each EDFA [dB][default: 0 dB]
        - param.lossOut : extra loss after each EDFA [dB][default: 0 dB]

    Returns
    -------
    Pase : scalar or np.array
        ASE noise power [W] in the bandwidth Bref, in two polarizations,
        accumulated over the spans of the link.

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
    photon at the frequency ``param.Fc``.

    References
    ----------
    [1] R.-J. Essiambre, G. Kramer, P. J. Winzer, G. J. Foschini, e B. Goebel, “Capacity Limits of Optical Fiber Networks”, Journal of Lightwave Technology, vol. 28, nº 4, p. 662–701, fev. 2010, doi: 10.1109/JLT.2009.2039464.
    """
    # check input parameters
    Ltotal = getattr(param, "Ltotal", 800)
    Ls = getattr(param, "Lspan", 50)
    alpha = getattr(param, "alpha", 0.2)
    NF = getattr(param, "NF", 4.5)
    Fc = getattr(param, "Fc", 193.1e12)
    Bref = getattr(param, "Bref", 12.5e9)
    lossIn = getattr(param, "lossIn", 0)
    lossOut = getattr(param, "lossOut", 0)

    # number of spans (the tolerance avoids the loss of a span due to rounding errors)
    Ns = np.floor(np.divide(Ltotal, Ls) + 1e-9)

    G = dB2lin(alpha * Ls + lossIn + lossOut)  # gain of the amplifiers (linear)
    nsp = (G * dB2lin(NF) - 1) / (2 * (G - 1))  # spontaneous emission factor

    # ASE power spectral density of one amplifier, per polarization, [1], Eq. (54)
    psdASE = (G - 1) * nsp * const.h * Fc

    return 2 * Ns * psdASE * Bref


def GNmodelOSNR(Ptx, param=None):
    r"""
    Calculate the OSNR of a Nyquist WDM link as a function of launch power.

    Parameters
    ----------
    Ptx : scalar or np.array
        Launch power per channel [dBm].
    param : optic.utils.parameters object, optional
        Parameters of the WDM signal and of the link:

        - param.Bch : bandwidth of each channel (equal to the symbol rate for Nyquist pulses) [Hz][default: 32e9 Hz]
        - param.Nch : number of WDM channels [default: 5]
        - param.wdmGridSpacing : channel spacing [Hz][default: 50e9 Hz]
        - param.Ltotal : total link length [km][default: 800 km]
        - param.Lspan : span length [km][default: 50 km]
        - param.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km]
        - param.gamma : fiber nonlinear parameter [1/W/km][default: 1.3 1/W/km]
        - param.NF : amplifier noise figure [dB][default: 4.5 dB]
        - param.Fc : central optical frequency [Hz][default: 193.1e12 Hz]
        - param.Bref : reference noise bandwidth [Hz][default: 12.5e9 Hz]
        - param.OSNRstart : OSNR at the input of the link [dB][default: np.inf, noiseless input]
        - param.lossIn : extra loss before each EDFA [dB][default: 0 dB]
        - param.lossOut : extra loss after each EDFA [dB][default: 0 dB]
        - param.model : model of the nonlinear interference, 'EGN' (numerical integration, with the statistics of the modulation format) or 'GN' (closed-form expressions, independent of the modulation format) [default: 'EGN']
        - param.M : order of the modulation format, used by the EGN model [default: 16]
        - param.constType : modulation type (see :func:`optic.comm.modulation.grayMapping`), or 'gaussian' for symbols with Gaussian distribution, used by the EGN model [default: 'qam']
        - param.px : probabilities of the symbols, used by the EGN model. If None, a uniform distribution is used [default: None]

    Returns
    -------
    OSNR : np.array
        Linear OSNR for each launch power in Ptx.
    Pnli : np.array
        Nonlinear interference noise power [W] for each launch power.
    Pase : np.array
        ASE noise power [W] for each launch power.

    If a parameter is invalid, the error is logged and None is returned.

    Notes
    -----
    The amplified spontaneous emission (ASE) and the nonlinear interference (NLI) are treated
    as independent additive Gaussian noise sources ([1], Eq. (22)). The optical signal-to-noise
    ratio (OSNR) at the output of the last amplifier is

    .. math::
        \mathrm{OSNR} = \frac{A_{out}P}{A_{out}P_{NLI} + P_{ASE}
        + A_{out}P/\mathrm{OSNR}_0}, \tag{1}

    where :math:`P` is the launch power per channel, :math:`P_{NLI}` is given by
    :func:`GNmodelNyquistWDM` or :func:`EGNmodelNyquistWDM`, :math:`P_{ASE}` is given by :func:`aseNyquistWDM`,
    :math:`\mathrm{OSNR}_0` is the OSNR at the input of the link and :math:`A_{out}` is the
    extra loss after the amplifiers (``param.lossOut``), in linear scale. As :math:`P_{NLI} \propto P^3`,
    the OSNR has a maximum at the launch power for which :math:`P_{ASE} = 2A_{out}P_{NLI}`
    ([1], Eq. (29)), if the noise at the input of the link is negligible or proportional to the
    launch power.

    The signal-to-noise ratio (SNR) of the symbols after a matched filter, in dB, is
    :math:`\mathrm{SNR} = \mathrm{OSNR} - 10\log_{10}(B_{ch}/B_{ref})`.

    Examples
    --------
    SNR, in dB, of a link with 10 spans of 80 km, 11 channels of 32 GBd and launch power of 0 dBm per
    channel, with the EGN model for 16-QAM (default) and with the GN model:

    >>> param = parameters()
    >>> param.Nch, param.wdmGridSpacing = 11, 37.5e9
    >>> param.Ltotal, param.Lspan = 800, 80
    >>> OSNRegn, _, _ = GNmodelOSNR(0, param)
    >>> param.model = "GN"
    >>> OSNRgn, _, _ = GNmodelOSNR(0, param)
    >>> np.round(10 * np.log10(np.array([OSNRegn, OSNRgn]) * 12.5e9 / 32e9), 1)
    array([19.4, 18.2])

    References
    ----------
    [1] P. Poggiolini, G. Bosco, A. Carena, V. Curri, Y. Jiang, e F. Forghieri, “The GN-Model of Fiber Non-Linear Propagation and its Applications”, Journal of Lightwave Technology, vol. 32, nº 4, p. 694–721, fev. 2014, doi: 10.1109/JLT.2013.2295208.

    [2] R.-J. Essiambre, G. Kramer, P. J. Winzer, G. J. Foschini, e B. Goebel, “Capacity Limits of Optical Fiber Networks”, Journal of Lightwave Technology, vol. 28, nº 4, p. 662–701, fev. 2010, doi: 10.1109/JLT.2009.2039464.
    """
    if param is None:
        param = parameters()

    # check input parameters
    OSNRstart = getattr(param, "OSNRstart", np.inf)
    lossOut = getattr(param, "lossOut", 0)
    model = getattr(param, "model", "EGN")

    Ptx = np.asarray(Ptx, dtype=np.float64)

    # powers at the input of the fiber: signal, noise at the input of the link and NLI
    Psig = dBm2W(Ptx)
    PnoiseIn = Psig / dB2lin(OSNRstart)
    if model.upper() == "GN":
        Pnli = GNmodelNyquistWDM(Ptx, param)
    elif model.upper() == "EGN":
        Pnli = EGNmodelNyquistWDM(Ptx, param)
        if Pnli is None:  # invalid parameters
            return None
    else:
        logg.error("The model should be 'GN' or 'EGN'.")
        return None

    # power at the output of the EDFA (it does not depend on the launch power)
    Pase = aseNyquistWDM(param) * np.ones_like(Ptx)

    # OSNR at the output of the last EDFA, Eq. (1): the launch power is measured after
    # the output loss, hence the powers at the output of the EDFA are Aout times higher
    Aout = dB2lin(lossOut)
    OSNR = Aout * Psig / (Aout * (Pnli + PnoiseIn) + Pase)

    return OSNR, Pnli, Pase


def EGNmodelSpectrum(f, param):
    r"""
    Calculate the power spectral density of the nonlinear interference with the EGN model.

    Parameters
    ----------
    f : scalar or np.array
        Frequencies [Hz], relative to the center of the channel under test, within
        :math:`\pm B_{ch}/2`.
    param : optic.utils.parameters object
        Parameters of the WDM signal and of the link:

        - param.Bch : bandwidth of each channel (equal to the symbol rate for Nyquist pulses) [Hz][default: 32e9 Hz]
        - param.Nch : number of WDM channels. The channel under test is the center one (for an even number, the first one above the center) [default: 5]
        - param.wdmGridSpacing : channel spacing, not lower than Bch [Hz][default: 50e9 Hz]
        - param.Ltotal : total link length [km][default: 800 km]
        - param.Lspan : span length [km][default: 50 km]
        - param.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km]
        - param.gamma : fiber nonlinear parameter [1/W/km][default: 1.3 1/W/km]
        - param.Fc : central optical frequency [Hz][default: 193.1e12 Hz]
        - param.gridDensity : multiplies the number of points of the numerical integrations [default: 1]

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
    which the enhanced Gaussian noise (EGN) model is reduced to the Gaussian noise (GN) model.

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
    # check input parameters
    Bch = getattr(param, "Bch", 32e9)
    Nch = getattr(param, "Nch", 5)
    wdmGridSpacing = getattr(param, "wdmGridSpacing", 50e9)
    Ltotal = getattr(param, "Ltotal", 800)
    Ls = getattr(param, "Lspan", 50)
    alpha = getattr(param, "alpha", 0.2)
    D = getattr(param, "D", 16)
    gamma = getattr(param, "gamma", 1.3)
    Fc = getattr(param, "Fc", 193.1e12)
    gridDensity = getattr(param, "gridDensity", 1)

    f = np.atleast_1d(np.asarray(f, dtype=np.float64))
    # number of spans (the tolerance avoids the loss of a span due to rounding errors)
    Ns = int(np.floor(Ltotal / Ls + 1e-9))

    # with the wavelength in km and c in km/s, beta2 is given in s²/km
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    wavelength = c_kms / Fc  # in km
    beta2 = -(D * wavelength**2) / (2 * np.pi * c_kms)
    alpha = alpha / (10 * np.log10(np.e))  # power attenuation coefficient in 1/km

    table = linkFunctionTable(alpha, float(gamma), float(Ls), Ns, float(gridDensity))
    C = 4 * np.pi**2 * np.abs(beta2)  # phase mismatch of a beating: phi = C*x*y [rad/km]

    # centers of the channels, relative to the channel under test
    centers = (np.arange(Nch) - Nch // 2) * float(wdmGridSpacing)

    intGN, int23, int123, int12 = _integrateSpectrum(
        f, centers, float(Bch), float(wdmGridSpacing), C, table, float(gridDensity)
    )

    coeffGN = (16 / 27) * intGN / Bch**3  # Eq. (2)
    coeffM4 = ((80 / 81) * int23 + (16 / 81) * int12) / Bch**4  # Eq. (3)
    coeffM6 = (16 / 81) * int123 / Bch**5  # Eq. (4)

    return coeffGN, coeffM4, coeffM6


@njit(cache=True)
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
    step : float
        Step of the phase mismatch in the table [rad/km].
    intMu : np.array
        Integral of the link function, from zero to each phase mismatch of the table.
    intMu2 : np.array
        Integral of the squared magnitude of the link function.
    alpha, gamma, meanPower : float
        Parameters of the approximation used beyond the table.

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
    nPoints = nPeriods * pointsPerPeriod + 1

    # periodic factors of Eq. (1), calculated in a single period
    periodic = np.empty(pointsPerPeriod, dtype=np.complex128)
    for ind in range(pointsPerPeriod):
        theta = ind * step * Ls
        if ind == 0:
            coherentSum = Ns + 0j
        else:
            coherentSum = (1 - np.exp(1j * Ns * theta)) / (1 - np.exp(1j * theta))
        periodic[ind] = (1 - np.exp(-alpha * Ls + 1j * theta)) * coherentSum

    # link function, Eq. (1), and its integrals, Eq. (2), with the trapezoidal rule
    intMu = np.zeros(nPoints, dtype=np.complex128)
    intMu2 = np.zeros(nPoints)
    previous = gamma * periodic[0] / alpha
    for ind in range(1, nPoints):
        mu = gamma * periodic[ind % pointsPerPeriod] / (alpha - 1j * ind * step)
        intMu[ind] = intMu[ind - 1] + step * (mu + previous) / 2
        intMu2[ind] = intMu2[ind - 1] + step * (np.abs(mu) ** 2 + np.abs(previous) ** 2) / 2
        previous = mu

    loss = np.exp(-alpha * Ls)
    meanPower = Ns * (1 + loss**2) - 2 * (Ns - 1) * loss

    return step, intMu, intMu2, alpha, gamma, meanPower


@njit(cache=True)
def gaussLegendre(n):
    r"""
    Calculate the nodes and weights of the Gauss-Legendre quadrature in the interval [-1, 1].

    Parameters
    ----------
    n : int
        Number of nodes.

    Returns
    -------
    nodes : np.array
        Nodes of the quadrature, in ascending order.
    weights : np.array
        Weights of the quadrature.

    Notes
    -----
    The nodes are the roots :math:`x_i` of the Legendre polynomial :math:`P_n(x)`, calculated with the
    Newton method from the approximation :math:`x_i \approx \cos[\pi(i + 3/4)/(n + 1/2)]`,
    :math:`i = 0, ..., n - 1`. The polynomial and its derivative are given by the recurrences

    .. math::
        kP_k(x) = (2k - 1)xP_{k-1}(x) - (k - 1)P_{k-2}(x), \qquad
        P_n'(x) = n\frac{xP_n(x) - P_{n-1}(x)}{x^2 - 1}, \tag{1}

    and the weights by

    .. math::
        w_i = \frac{2}{(1 - x_i^2)[P_n'(x_i)]^2}. \tag{2}

    The results are the same of `np.polynomial.legendre.leggauss`, which is not supported by Numba.

    Examples
    --------
    Two nodes are enough to integrate a polynomial of third order, e.g. :math:`x^3 + x^2`, whose
    integral in [-1, 1] is 2/3:

    >>> x, w = gaussLegendre(2)
    >>> float(np.round(np.sum(w * (x**3 + x**2)), 4))
    0.6667
    """
    nodes, weights = np.empty(n), np.empty(n)
    for i in range(n):
        x = np.cos(np.pi * (i + 0.75) / (n + 0.5))
        for _ in range(20):
            previous, current = 1.0, x  # P_0 and P_1
            for k in range(2, n + 1):
                previous, current = current, ((2 * k - 1) * x * current - (k - 1) * previous) / k
            derivative = n * (x * current - previous) / (x**2 - 1)
            delta = current / derivative
            x -= delta
            if np.abs(delta) < 1e-14:
                break

        nodes[n - 1 - i] = x
        weights[n - 1 - i] = 2 / ((1 - x**2) * derivative**2)

    return nodes, weights


@njit(cache=True)
def _interpolateTable(values, phi, step):
    """Interpolate linearly the values of a uniform grid, which begins at zero, in the point phi."""
    position = phi / step
    ind = min(int(position), len(values) - 2)

    return values[ind] + (position - ind) * (values[ind + 1] - values[ind])


@njit(cache=True)
def _integralMu(phi, table):
    """
    Integrate the link function from zero to the phase mismatch phi.

    Parameters
    ----------
    phi : float
        Phase mismatch [rad/km].
    table : tuple
        Outputs of :func:`linkFunctionTable`.

    Returns
    -------
    complex
        Value of the integral.
    """
    step, intMu, _, alpha, gamma, _ = table
    phiAbs = np.abs(phi)
    last = (len(intMu) - 1) * step
    result = _interpolateTable(intMu, min(phiAbs, last), step)

    # beyond the table, the periodic factors are replaced by their mean value
    if phiAbs > last:
        ratio = (alpha - 1j * phiAbs) / (alpha - 1j * last)
        result += 1j * gamma * np.log(ratio)

    # mu(-phi) is the complex conjugate of mu(phi)
    return -np.conj(result) if phi < 0 else result


@njit(cache=True)
def _integralMu2(phi, table):
    """
    Integrate the squared magnitude of the link function from zero to the phase mismatch phi.

    Parameters
    ----------
    phi : float
        Phase mismatch [rad/km].
    table : tuple
        Outputs of :func:`linkFunctionTable`.

    Returns
    -------
    float
        Value of the integral.
    """
    step, _, intMu2, alpha, gamma, meanPower = table
    phiAbs = np.abs(phi)
    last = (len(intMu2) - 1) * step
    result = _interpolateTable(intMu2, min(phiAbs, last), step)

    # beyond the table, the periodic factors are replaced by their mean value
    if phiAbs > last:
        tail = np.arctan(phiAbs / alpha) - np.arctan(last / alpha)
        result += gamma**2 * meanPower * tail / alpha

    # the squared magnitude is an even function
    return -result if phi < 0 else result


@njit(cache=True)
def _extendInterval(phiA, phiB, step):
    """
    Extend the intervals much shorter than the step of the table.

    If the phase mismatch is constant (e.g. fiber without dispersion), the average in the
    extended interval is the value of the function at phiA. Returns the new value of phiB.
    """
    minWidth = 1e-6 * step

    return phiA + minWidth if np.abs(phiB - phiA) < minWidth else phiB


@njit(cache=True)
def _meanMu(phiA, phiB, table):
    """Average the link function between the phase mismatches phiA and phiB [rad/km]."""
    phiB = _extendInterval(phiA, phiB, table[0])

    return (_integralMu(phiB, table) - _integralMu(phiA, table)) / (phiB - phiA)


@njit(cache=True)
def _meanMu2(phiA, phiB, table):
    """Average the squared magnitude of the link function between phiA and phiB [rad/km]."""
    phiB = _extendInterval(phiA, phiB, table[0])

    return (_integralMu2(phiB, table) - _integralMu2(phiA, table)) / (phiB - phiA)


@njit(cache=True)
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
    lower, upper = min(abs(a), abs(b)), max(abs(a), abs(b))
    start = max(lower, 1e-5 * upper)
    span = np.log(upper / start)

    t, w = gaussLegendre(int(np.ceil(gridDensity * (6 + 10 * span))))
    x = start * np.exp(span * (t + 1) / 2)
    weights = w * x * span / 2
    weights[0] += start - lower

    return sign * x, weights


@njit(cache=True)
def _splitInterval(a, b, breaks):
    """Split the interval [a, b] in the points of `breaks` inside of it, and return its edges."""
    tol = 1e-9 * (b - a)
    edges = [a]
    for point in np.sort(breaks):
        if edges[-1] + tol < point < b - tol:  # repeated points are ignored
            edges.append(point)
    edges.append(b)

    return edges


@njit(cache=True)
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
    table : tuple
        Outputs of :func:`linkFunctionTable`.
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

    intGN, int23, int123 = 0.0, 0.0, 0.0
    for k in range(Nch):  # channel of f1
        edges = _splitInterval(lower[k], upper[k], breaks)
        fieldSum = 0j  # f1, f2 and f3 in the channel k

        for indEdge in range(len(edges) - 1):
            nodes, weights = _logNodes(edges[indEdge], edges[indEdge + 1], gridDensity)

            for x, w in zip(nodes, weights):
                qFloor = int(np.floor(x / wdmGridSpacing))
                for q in (qFloor, qFloor + 1):
                    offset = q * wdmGridSpacing - x

                    # channels n of f2 such that the channel n + q of f3 exists
                    for n in range(max(0, -q), min(Nch, Nch - q)):
                        # interval of f2 - f such that f3 is in the channel n + q
                        ya = lower[n] + max(offset, 0.0)
                        yb = upper[n] + min(offset, 0.0)
                        width = yb - ya
                        if width <= 0:
                            continue

                        phiA, phiB = C * x * ya, C * x * yb
                        intGN += w * width * _meanMu2(phiA, phiB, table)

                        if q == 0:  # f2 and f3 in the same channel
                            field = width * _meanMu(phiA, phiB, table)
                            int23 += w * np.abs(field) ** 2
                            if n == k:
                                fieldSum += w * field

        int123 += np.abs(fieldSum) ** 2

    return intGN, int23, int123


@njit(cache=True)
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
    table : tuple
        Outputs of :func:`linkFunctionTable`.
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
    nodes, weights = gaussLegendre(int(np.ceil(32 * gridDensity)))
    nSteps = int(np.ceil(64 * gridDensity))

    int12 = 0.0
    for a, b in zip(lower, upper):  # channel of f1 and f2
        breaks = np.array([a + b, 0.0])
        for lower3, upper3 in zip(lower, upper):  # channel of f3
            # interval of f3 that is reached by f1 + f2 - f
            a3, b3 = max(lower3, 2 * a), min(upper3, 2 * b)
            if b3 <= a3:
                continue

            edges = _splitInterval(a3, b3, breaks)
            for indEdge in range(len(edges) - 1):
                center = (edges[indEdge] + edges[indEdge + 1]) / 2
                halfWidth = (edges[indEdge + 1] - edges[indEdge]) / 2

                for t, w in zip(nodes, weights):
                    s = center + t * halfWidth
                    vMax = min(b - s / 2, s / 2 - a)

                    # integral over v, in the steps between phiA and phiB
                    field = 0j
                    phiA = C * s**2 / 4
                    for m in range(1, nSteps + 1):
                        phiB = C * (s**2 / 4 - (vMax * m / nSteps) ** 2)
                        field += _meanMu(phiA, phiB, table)
                        phiA = phiB
                    field *= 2 * vMax / nSteps

                    int12 += w * halfWidth * np.abs(field) ** 2

    return int12


@njit(parallel=True, cache=True)
def _integrateSpectrum(f, centers, Bch, wdmGridSpacing, C, table, gridDensity):
    """
    Calculate the integrals of the EGN model for each frequency in f, in parallel.

    The parameters are the same of `_integrateF1`, except for f, which is an array. The outputs
    are arrays with the integrals calculated by `_integrateF1` (intGN, int23 and int123)
    and by `_integrateF3` (int12).
    """
    intGN, int23, int123 = np.zeros(f.size), np.zeros(f.size), np.zeros(f.size)
    int12 = np.zeros(f.size)

    for ind in prange(f.size):
        intGN[ind], int23[ind], int123[ind] = _integrateF1(
            f[ind], centers, Bch, wdmGridSpacing, C, table, gridDensity
        )
        int12[ind] = _integrateF3(f[ind], centers, Bch, C, table, gridDensity)

    return intGN, int23, int123, int12
