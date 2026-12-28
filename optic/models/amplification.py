"""
=================================================================
Models for optical amplifiers (:mod:`optic.models.amplification`)
=================================================================

.. autosummary::
   :toctree: generated/

   OSA                  -- Plot the optical spectrum of the signal in X and Y polarizations.
   getSpectrum         -- Calculate the optical spectrum of the signal.
   gilesSpectrum        -- Calculate the power derivatives along the EDF with the spectral Giles model.
   gilesSpatial         -- Calculate the power derivatives along the EDF with the spatial Giles model.
   getN2Pop             -- Calculate the fraction of erbium ions in the metastable level.
   getOverlapInt        -- Calculate the overlap integral between the optical modes and the excited ions.
   getModeRadius      -- Calculate the mode radius of the fiber.
   updtCnst             -- Update the constants of the spectral Giles model.
   edfParams            -- Calculate the mode profile and the absorption and gain parameters of the EDF.
   edfaArgs             -- Set the default values of the parameters of the EDFA model.
   edfaSM               -- EDFA model based on the rate and propagation equations.
"""

import copy
import logging as logg
import os

import matplotlib.mlab as mlab
import matplotlib.pyplot as plt
import numpy as np
from numpy.fft import fft, fftfreq, ifft
from scipy import interpolate, signal
from scipy.constants import Planck, c
from scipy.integrate import solve_ivp, trapezoid

from scipy.special import jv, kv
from simple_pid import PID

from optic.dsp.core import signalPower
from optic.utils import parameters


def OSA(x, Fs, Fc=193.1e12):
    """
    Plot the optical spectrum of the signal in X and Y polarizations.

    Parameters
    ----------
    x : np.array
        Optical signal, with one column per polarization.
    Fs : scalar
        Sampling frequency [Hz].
    Fc : scalar, optional
        Central optical frequency [Hz]. The default is 193.1e12.

    Returns
    -------
    ax : matplotlib axes object
        Axes of the plot, with the power of each spectral component [dBm] as a function of
        the wavelength [nm].

    Notes
    -----
    The spectrum is calculated with :func:`getSpectrum`. The resolution bandwidth is the
    frequency spacing of the fast Fourier transform (FFT), :math:`F_s/N`, where :math:`N` is the
    length of the signal.
    """
    freqs, ZX = getSpectrum(x[:, 0], Fs, Fc)
    yMin = -70
    yMax = ZX.max() + 10
    _, ax = plt.subplots(1)
    ax.plot(1e9 * freqs, ZX, label="X Pol.")
    if np.shape(x)[1] == 2:
        freqs, ZY = getSpectrum(x[:, 1], Fs, Fc)
        ax.plot(1e9 * freqs, ZY, label="Y Pol.", alpha=0.5)
        yMax = np.array([ZX.max(), ZY.max()]).max() + 10
        ax.legend()
    ax.set_ylim([yMin, yMax])
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel("Magnitude [dBm]")
    ax.minorticks_on()
    ax.grid(True)

    return ax


def getSpectrum(
    x, Fs, Fc, xunits="m", yunits="dBm", window=mlab.window_none, sides="twosided"
):
    r"""
    Calculate the optical spectrum of the signal.

    Parameters
    ----------
    x : np.array
        Signal of a single polarization.
    Fs : scalar
        Sampling frequency [Hz].
    Fc : scalar
        Central optical frequency [Hz].
    xunits : str, optional
        Units of the frequency axis: 'm' for wavelength in meters or 'Hz' for frequency in
        Hz. The default is 'm'.
    yunits : str, optional
        Units of the spectrum: 'dBm', or any other value for a linear scale [W]. The
        default is 'dBm'.
    window : callable, optional
        Windowing function applied before computing the spectrum.
        The default is mlab.window_none.
    sides : str, optional
        Specifies which sides of the spectrum to return: 'twosided' or 'onesided'. The
        default is 'twosided'.

    Returns
    -------
    frequency : np.array
        Optical frequency [Hz] or wavelength [m] of each spectral component.
    spectrum : np.array
        Power of each spectral component [dBm] or [W].

    Notes
    -----
    The spectrum is the squared magnitude of the discrete Fourier transform of the
    :math:`N` samples of the signal, multiplied by the window :math:`w[n]`,

    .. math::
        S[k] = \left|\frac{\sum_{n=0}^{N-1} w[n]\,x[n]\,e^{-j2\pi kn/N}}
        {\sum_{n=0}^{N-1} w[n]}\right|^2, \qquad f_k = F_c + \frac{kF_s}{N}, \tag{1}

    such that, without windowing, the sum of the linear spectrum is equal to the average
    power of the signal. The wavelength axis is :math:`\lambda_k = c/f_k`.
    """
    spectrum, frequency = mlab.magnitude_spectrum(x, Fs=Fs, window=window, sides=sides)
    frequency = c / (frequency + Fc) if (xunits == "m") else frequency + Fc
    spectrum = spectrum * np.conj(spectrum)
    if yunits == "dBm":
        spectrum = 10 * np.log10(1e3 * spectrum)

    return frequency, spectrum


def gilesSpectrum(z, P, properties):
    r"""
    Calculate the power derivatives along the EDF with the spectral Giles model.

    Parameters
    ----------
    z : scalar
        Position along the erbium-doped fiber [m].
    P : np.array
        Power of each optical beam (signal, pump and ASE) [W].
    properties : optic.utils.parameters object
        Parameters of the EDFA, including the direction of propagation of the beams (uk),
        the ASE flags (ASE) and the constants calculated by :func:`updtCnst`.

    Returns
    -------
    np.array
        Derivative :math:`dP_k/dz` of the power of each beam [W/m].

    Notes
    -----
    Along the erbium-doped fiber (EDF), the power :math:`P_k(z)` of each optical beam
    :math:`k` (signal, pump or amplified spontaneous emission (ASE)), of frequency
    :math:`\nu_k`, evolves as [1]

    .. math::
        \frac{dP_k}{dz} = u_k\left[(\alpha_k + g_k^*)\frac{\bar{n}_2}{\bar{n}_t}P_k
        + g_k^*\frac{\bar{n}_2}{\bar{n}_t}h\nu_k\Delta\nu
        - (\alpha_k + l_k)P_k\right], \tag{1}

    where :math:`u_k = \pm 1` indicates the direction of propagation (forward or
    backward), :math:`\alpha_k` and :math:`g_k^*` are the absorption and gain (Giles)
    coefficients [1/m], :math:`l_k` is the background loss of the fiber [1/m] and
    :math:`\bar{n}_2/\bar{n}_t` is the fraction of ions in the metastable level (see
    :func:`getN2Pop`). The second term, which is only present in the ASE beams, is the
    spontaneous emission in the bandwidth :math:`\Delta\nu` and in one polarization mode.

    This function has the format required by :func:`scipy.integrate.solve_ivp`.

    References
    ----------
    [1] C. R. Giles e E. Desurvire, “Modeling erbium-doped fiber amplifiers”, Journal of Lightwave Technology, vol. 9, nº 2, p. 271–283, fev. 1991, doi: 10.1109/50.65886.
    """
    n2Norm = getN2Pop(P, properties)
    netGain = n2Norm * properties.const3 - properties.const4
    tauASE = n2Norm * properties.const5
    return properties.uk * (P * netGain + properties.ASE * tauASE)


def gilesSpatial(z, P, properties, paramEdf):
    r"""
    Calculate the power derivatives along the EDF with the spatial Giles model.

    Parameters
    ----------
    z : scalar
        Position along the erbium-doped fiber [m].
    P : np.array
        Power of each optical beam (signal, pump and ASE) [W].
    properties : optic.utils.parameters object
        Parameters of the EDFA, including the direction of propagation of the beams (uk),
        the ASE flags (ASE), the absorption and gain coefficients (absCoef, gainCoef) and
        the overlap factors (gamma).
    paramEdf : optic.utils.parameters object
        Parameters of the EDF, as returned by :func:`edfParams`.

    Returns
    -------
    np.array
        Derivative :math:`dP_k/dz` of the power of each beam [W/m].

    Notes
    -----
    In contrast to :func:`gilesSpectrum`, the dependence of the population inversion on the
    radial position in the fiber is taken into account,

    .. math::
        \frac{dP_k}{dz} = u_k\left[\frac{\alpha_k + g_k^*}{\Gamma_k}\eta_kP_k
        + \frac{g_k^*}{\Gamma_k}\eta_k h\nu_k\Delta\nu
        - (\alpha_k + l_k)P_k\right], \tag{1}

    where :math:`\eta_k` is the overlap integral between the intensity profile of the
    beam and the ions in the metastable level (see :func:`getOverlapInt`),
    :math:`\Gamma_k` is the overlap factor between the beam and the doped region, and the
    other symbols are defined in :func:`gilesSpectrum`. If the inversion does not depend on
    the radial position, :math:`\eta_k = \Gamma_k\bar{n}_2/\bar{n}_t` and both models are
    equivalent.

    References
    ----------
    [1] C. R. Giles e E. Desurvire, “Modeling erbium-doped fiber amplifiers”, Journal of Lightwave Technology, vol. 9, nº 2, p. 271–283, fev. 1991, doi: 10.1109/50.65886.
    """
    n2Norm = getN2Pop(P, properties)
    intOL = getOverlapInt(n2Norm, properties, paramEdf)
    netGain = intOL * (properties.absCoef + properties.gainCoef) / properties.gamma - (
        properties.absCoef + properties.lossS
    )
    tauASE = (
        intOL
        * (properties.gainCoef / properties.gamma)
        * Planck
        * properties.freq
        * properties.noiseBand
    )
    return properties.uk * (P * netGain + properties.ASE * tauASE)


def getN2Pop(P, properties):
    r"""
    Calculate the fraction of erbium ions in the metastable level.

    Parameters
    ----------
    P : np.array
        Power of each optical beam (signal, pump and ASE) [W].
    properties : optic.utils.parameters object
        Parameters of the EDFA, including the algorithm (algo) and the constants that it
        requires.

    Returns
    -------
    np.array
        Fraction of the ions in the metastable level: a scalar for 'Giles_spectrum', or an
        array with the value at each radial position for 'Giles_spatial'.

    Notes
    -----
    The erbium ions are modeled as a two-level system. In the steady state, the balance
    between absorption, stimulated emission and spontaneous emission results in the
    fraction of ions in the metastable level [1]

    .. math::
        \frac{\bar{n}_2}{\bar{n}_t} = \frac{\sum_k \dfrac{P_k\alpha_k}{h\nu_k\zeta}}
        {1 + \sum_k \dfrac{P_k(\alpha_k + g_k^*)}{h\nu_k\zeta}}, \qquad
        \zeta = \frac{\pi b^2\rho}{\tau}, \tag{1}

    where the sums include all the beams, :math:`\alpha_k` and :math:`g_k^*` are the
    absorption and gain coefficients, :math:`\zeta` is the saturation parameter,
    :math:`b` is the radius of the doped region, :math:`\rho` is the ion density and
    :math:`\tau` is the lifetime of the metastable level. This is the expression used by
    the spectral algorithm.

    The spatial algorithm calculates the fraction at each radial position :math:`r`,

    .. math::
        \frac{n_2(r)}{n_t} = \frac{\sum_k \dfrac{\tau\sigma_{a,k}}{h\nu_k}P_k\,i_k(r)}
        {1 + \sum_k \dfrac{\tau(\sigma_{a,k} + \sigma_{e,k})}{h\nu_k}P_k\,i_k(r)}, \tag{2}

    where :math:`\sigma_{a,k}` and :math:`\sigma_{e,k}` are the absorption and emission
    cross-sections, and :math:`i_k(r)` is the normalized intensity profile of the mode
    [1/m²].

    References
    ----------
    [1] C. R. Giles e E. Desurvire, “Modeling erbium-doped fiber amplifiers”, Journal of Lightwave Technology, vol. 9, nº 2, p. 271–283, fev. 1991, doi: 10.1109/50.65886.
    """
    if properties.algo == "Giles_spectrum":
        n2NormT1 = np.dot(P, properties.const1)
        n2NormT2 = np.dot(P, properties.const2) + 1
    elif properties.algo == "Giles_spatial":
        n2NormT1 = (properties.tal / Planck) * (
            properties.i_k @ np.transpose(P * properties.absCross / properties.freq)
        )
        n2NormT2 = (properties.tal / Planck) * (
            properties.i_k
            @ np.transpose(
                P * (properties.absCross + properties.emiCross) / properties.freq
            )
        ) + 1
    return n2NormT1 / n2NormT2


def getOverlapInt(n2Norm, properties, paramEdf):
    r"""
    Calculate the overlap integral between the optical modes and the excited ions.

    Parameters
    ----------
    n2Norm : np.array
        Fraction of the ions in the metastable level at each radial position.
    properties : optic.utils.parameters object
        Parameters of the EDFA, including the intensity profiles of the modes (i_k).
    paramEdf : optic.utils.parameters object
        Parameters of the EDF, including the radial grid (r, dr).

    Returns
    -------
    np.array
        Overlap integral of each beam.

    Notes
    -----
    The overlap integral of the :math:`k`-th beam is

    .. math::
        \eta_k = 2\pi\int_0^a \frac{n_2(r)}{n_t}\,i_k(r)\,r\,dr, \tag{1}

    where :math:`i_k(r)` is the normalized intensity profile of the mode, :math:`n_2(r)/n_t`
    is the fraction of ions in the metastable level (see :func:`getN2Pop`) and :math:`a` is
    the core radius. Therefore, the ions are assumed to be uniformly distributed over the
    whole core.

    References
    ----------
    [1] C. R. Giles e E. Desurvire, “Modeling erbium-doped fiber amplifiers”, Journal of Lightwave Technology, vol. 9, nº 2, p. 271–283, fev. 1991, doi: 10.1109/50.65886.
    """
    dopPrf = (
        np.tile(2 * np.pi * paramEdf.r * n2Norm, (np.shape(properties.i_k)[1], 1))
        * paramEdf.dr
    )
    return trapezoid(np.transpose(properties.i_k) * dopPrf)


def getModeRadius(model, radius, V, v, u):
    r"""
    Calculate the mode radius of the fiber for a given mode-field model.

    Parameters
    ----------
    model : str
        Mode-field model: 'Bessel', 'Marcuse', 'Whitley', 'Desurvire' or 'Myslinski'.
    radius : scalar
        Fiber core radius [m].
    V : np.array
        Normalized frequency.
    v : np.array
        Normalized transverse attenuation constant of the cladding.
    u : np.array
        Normalized transverse propagation constant of the core.

    Returns
    -------
    np.array
        Mode radius of the Gaussian-approximated field [m].

    Notes
    -----
    The intensity of the fundamental mode is approximated by a Gaussian function,
    :math:`i(r) \propto \exp(-2r^2/w^2)`. The mode radius :math:`w` is given by polynomials of
    the normalized frequency, fitted to the exact solution,

    .. math::
        \frac{w}{a} = c_0 + \frac{c_1}{V^{1.5}} + \frac{c_2}{V^6}, \tag{1}

    where :math:`a` is the core radius and the coefficients of each model are

    - 'Marcuse' [1]: :math:`c_0 = 0.650`, :math:`c_1 = 1.619`, :math:`c_2 = 2.879`.
    - 'Whitley' [2]: :math:`c_0 = 0.616`, :math:`c_1 = 1.660`, :math:`c_2 = 0.987`.
    - 'Desurvire' [3]: :math:`c_0 = 0.759`, :math:`c_1 = 1.289`, :math:`c_2 = 1.041`.
    - 'Myslinski' [4]: :math:`c_0 = 0.761`, :math:`c_1 = 1.237`, :math:`c_2 = 1.429`.

    The model 'Bessel' uses the solution of the step-index fiber,

    .. math::
        \frac{w}{a} = \frac{V}{u}\frac{K_1(v)}{K_0(v)}J_0(u), \tag{2}

    where :math:`J_n` and :math:`K_n` are the Bessel functions of the first kind and the
    modified Bessel functions of the second kind.

    If model is not one of the supported models, an error is logged and None is returned.

    References
    ----------
    [1] D. Marcuse, “Loss Analysis of Single-Mode Fiber Splices”, Bell System Technical Journal, vol. 56, nº 5, p. 703–718, 1977, doi: 10.1002/j.1538-7305.1977.tb00534.x.

    [2] T. J. Whitley e R. Wyatt, “Alternative Gaussian spot size polynomial for use with doped fiber amplifiers”, IEEE Photonics Technology Letters, vol. 5, nº 11, p. 1325–1327, nov. 1993, doi: 10.1109/68.250058.

    [3] E. Desurvire, Erbium-Doped Fiber Amplifiers: Principles and Applications. Wiley, 1994.

    [4] P. Myslinski e J. Chrostowski, “Gaussian-mode radius polynomials for modeling doped fiber amplifiers and lasers”, Microwave and Optical Technology Letters, vol. 11, nº 2, p. 61–64, fev. 1996.
    """
    if model == "Bessel":
        wGauss = radius * V / u * kv(1, v) / kv(0, v) * jv(0, u)
    elif model == "Marcuse":
        wGauss = radius * (0.650 + 1.619 / V**1.5 + 2.879 / V**6)
    elif model == "Whitley":
        wGauss = radius * (0.616 + 1.660 / V**1.5 + 0.987 / V**6)
    elif model == "Desurvire":
        wGauss = radius * (0.759 + 1.289 / V**1.5 + 1.041 / V**6)
    elif model == "Myslinski":
        wGauss = radius * (0.761 + 1.237 / V**1.5 + 1.429 / V**6)
    else:
        logg.error(
            "model invalid argument - [LP01 - Marcuse - Whitley - Desurvire - Myslinski - Bessel]."
        )
        return None
    return wGauss


def updtCnst(param):
    r"""
    Update the constants of the spectral Giles model.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters of the EDFA, including the attributes b, rho, tal, absCoef, gainCoef,
        freq, lossS and noiseBand.

    Returns
    -------
    param : optic.utils.parameters object
        The same object with the attributes const1 to const5 updated.

    Notes
    -----
    The factors of the equations of :func:`getN2Pop` and :func:`gilesSpectrum` that do not
    depend on the powers are calculated only once,

    .. math::
        c_1 = \frac{\alpha_k}{h\nu_k\zeta}, \quad
        c_2 = \frac{\alpha_k + g_k^*}{h\nu_k\zeta}, \quad
        c_3 = \alpha_k + g_k^*, \quad
        c_4 = \alpha_k + l_k, \quad
        c_5 = g_k^*h\nu_k\Delta\nu, \tag{1}

    where :math:`\zeta = \pi b^2\rho/\tau` is the saturation parameter. The other symbols are
    defined in :func:`gilesSpectrum` and :func:`getN2Pop`.
    """
    xi = np.pi * param.b**2 * param.rho / param.tal
    param.const1 = (1 / (Planck * xi)) * (param.absCoef / param.freq)
    param.const2 = (1 / (Planck * xi)) * (param.absCoef + param.gainCoef) / param.freq
    param.const3 = param.absCoef + param.gainCoef
    param.const4 = param.absCoef + param.lossS
    param.const5 = param.gainCoef * Planck * param.freq * param.noiseBand
    return param


def edfParams(paramEdfa):
    r"""
    Calculate the mode profile and the absorption and gain parameters of the EDF.

    Parameters
    ----------
    paramEdfa : optic.utils.parameters object
        Parameters of the EDFA (see :func:`edfaArgs`), including the Giles parameter file
        (file, fileunit), the geometry of the fiber (a, b, na, rho, longSteps), the mode
        model (gmtc) and the algorithm (algo).

    Returns
    -------
    paramEdf : optic.utils.parameters object
        Parameters of the EDF, with the attributes:

        - paramEdf.lbFl : wavelengths of the parameter file [m].
        - paramEdf.r, paramEdf.dr : radial grid and its step [m].
        - paramEdf.absCoef, paramEdf.gainCoef : absorption and gain coefficients [1/m].
        - paramEdf.absCross, paramEdf.emiCross : absorption and emission cross-sections [m²].
        - paramEdf.gamma : overlap factor (only for algo = 'Giles_spatial').
        - paramEdf.i_k : intensity profile of the mode [1/m²] (only for algo = 'Giles_spatial').

    Notes
    -----
    The columns of the Giles parameter file are the wavelength (or frequency), the
    absorption and the gain. The last two may be given either as coefficients [dB/m] or as
    cross-sections [m²]. They are related by

    .. math::
        \alpha_k = \sigma_{a,k}\,\rho\,\Gamma_k, \qquad
        g_k^* = \sigma_{e,k}\,\rho\,\Gamma_k, \tag{1}

    where :math:`\rho` is the ion density and :math:`\Gamma_k` is the overlap factor between
    the mode and the doped region of radius :math:`b`. The fundamental mode of the fiber,
    with core radius :math:`a` and numerical aperture :math:`NA`, is characterized by

    .. math::
        V = \frac{2\pi a}{\lambda}NA, \qquad
        u \approx \frac{(1 + \sqrt{2})V}{1 + (4 + V^4)^{1/4}}, \qquad
        v = \sqrt{V^2 - u^2}. \tag{2}

    If ``gmtc = 'LP01'``, the intensity profile in the core and the overlap factor are

    .. math::
        i_k(r) = \frac{1}{\pi}\left[\frac{v}{aV}\frac{J_0(ur/a)}{J_1(u)}\right]^2, \qquad
        \Gamma_k = \left[\frac{vb}{aVJ_1(u)}\right]^2
        \left[J_0^2(ub/a) + J_1^2(ub/a)\right]. \tag{3}

    For the other models, the mode is approximated by a Gaussian function with the radius
    :math:`w` calculated by :func:`getModeRadius`,

    .. math::
        i_k(r) = \frac{2}{\pi w^2}e^{-2r^2/w^2}, \qquad
        \Gamma_k = 1 - e^{-2b^2/w^2}. \tag{4}

    If paramEdfa.fileunit is not 'nm', 'm', 'Hz' or 'THz', or if paramEdfa.gmtc is not a
    supported mode model, an error is logged and None is returned.

    References
    ----------
    [1] C. R. Giles e E. Desurvire, “Modeling erbium-doped fiber amplifiers”, Journal of Lightwave Technology, vol. 9, nº 2, p. 271–283, fev. 1991, doi: 10.1109/50.65886.

    [2] D. Gloge, “Weakly Guiding Fibers”, Applied Optics, vol. 10, nº 10, p. 2252–2258, 1971, doi: 10.1364/AO.10.002252.
    """
    # Create EDF struct
    paramEdf = parameters()
    # Load Gile's file
    fileT = np.loadtxt(paramEdfa.file)
    # Verify file frequency unit
    if paramEdfa.fileunit == "nm":
        paramEdf.lbFl = fileT[:, 0] * 1e-9
    elif paramEdfa.fileunit == "m":
        paramEdf.lbFl = fileT[:, 0]
    elif paramEdfa.fileunit == "Hz":
        paramEdf.lbFl = c / fileT[:, 0]
    elif paramEdfa.fileunit == "THz":
        paramEdf.lbFl = c / fileT[:, 0] * 1e-12
    else:
        logg.error("edfaSM.fileunit invalid argument - [nm - m - Hz - THz].")
        return None
    # Sort by wavelength, as required by the interpolations in edfaSM
    order = np.argsort(paramEdf.lbFl)
    paramEdf.lbFl, fileT = paramEdf.lbFl[order], fileT[order, :]
    # Radial step
    paramEdf.dr = paramEdfa.a / paramEdfa.longSteps
    paramEdf.r = np.arange(0, paramEdfa.a, paramEdf.dr)
    # Define field profile
    V = (2 * np.pi / paramEdf.lbFl) * paramEdfa.a * paramEdfa.na
    # u and v calculation for LP01 and Bessel profiles
    u = ((1 + np.sqrt(2)) * V) / (1 + (4 + V**4) ** 0.25)
    v = np.sqrt(V**2 - u**2)
    # Gamma and field profile calculation
    if paramEdfa.gmtc == "LP01":
        gamma = (((v * paramEdfa.b) / (paramEdfa.a * V * jv(1, u))) ** 2) * (
            jv(0, u * paramEdfa.b / paramEdfa.a) ** 2
            + jv(1, u * paramEdfa.b / paramEdfa.a) ** 2
        )
        if paramEdfa.algo == "Giles_spatial":
            paramEdf.gamma = gamma
            paramEdf.i_k = [
                _lp01Intensity(r, paramEdfa.a, V, v, u) for r in paramEdf.r
            ]
    else:
        wGauss = getModeRadius(paramEdfa.gmtc, paramEdfa.a, V, v, u)
        if wGauss is None:
            return None
        gamma = 1 - np.exp(-2 * (paramEdfa.b / wGauss) ** 2)
        if paramEdfa.algo == "Giles_spatial":
            paramEdf.gamma = gamma
            paramEdf.i_k = [_gaussianIntensity(r, wGauss) for r in paramEdf.r]
    # absorption and emission cross-section (or
    # absorption and gain coefficients) calculation
    if np.sum(fileT[:, 1]) > 1:
        logg.info(
            "\nEDF absorption and gain coefficients. Calculating absorption and emission cross-section ..."
        )
        paramEdf.absCoef = 0.1 * np.log(10) * fileT[:, 1]
        paramEdf.gainCoef = 0.1 * np.log(10) * fileT[:, 2]
        # Doping profile is uniform with density RHO.
        paramEdf.absCross = paramEdf.absCoef / paramEdfa.rho / gamma
        paramEdf.emiCross = paramEdf.gainCoef / paramEdfa.rho / gamma
    else:
        logg.info(
            "\nEDF absorption and emission cross-section. Calculating absorption and gain coefficients ..."
        )
        paramEdf.absCross = fileT[:, 1]
        paramEdf.emiCross = fileT[:, 2]
        # Doping profile is uniform with density RHO.
        paramEdf.absCoef = paramEdf.absCross * paramEdfa.rho * gamma
        paramEdf.gainCoef = paramEdf.emiCross * paramEdfa.rho * gamma
    return paramEdf


def _lp01Intensity(r, a, V, v, u):
    """
    Normalized intensity of the LP01 mode in the core of the fiber.

    Parameters
    ----------
    r : float
        Radial position [m].
    a : float
        Radius of the core [m].
    V : np.array
        Normalized frequency of the fiber at each wavelength.
    v, u : np.array
        Normalized transverse propagation constants in the cladding and in the core.

    Returns
    -------
    np.array
        Normalized intensity at each wavelength [1/m²] (see Eq. (3) of :func:`edfParams`).
    """
    return 1 / np.pi * (v / (a * V) * jv(0, u * r / a) / jv(1, u)) ** 2


def _gaussianIntensity(r, w):
    """
    Normalized intensity of a mode approximated by a Gaussian function.

    Parameters
    ----------
    r : float
        Radial position [m].
    w : np.array
        Mode radius at each wavelength [m].

    Returns
    -------
    np.array
        Normalized intensity at each wavelength [1/m²] (see Eq. (4) of :func:`edfParams`).
    """
    return 2 / (np.pi * w**2) * np.exp(-2 * (r / w) ** 2)


def edfaArgs(paramEdfa):
    """
    Set the default values and validate the parameters of the EDFA model.

    Parameters
    ----------
    paramEdfa : optic.utils.parameters object
        Parameters of the EDFA. The missing attributes are added in place:

        - paramEdfa.type : control mode, i.e. automatic gain control ('AGC'), automatic power control ('APC') or 'none' [default: 'AGC']
        - paramEdfa.value : target gain [dB] for 'AGC' or target output power [dBm] for 'APC' [default: 20]
        - paramEdfa.kp : proportional gain of the PID controller [default: 1e-2]
        - paramEdfa.ki : integral gain of the PID controller [default: 1e-2]
        - paramEdfa.kd : derivative gain of the PID controller [default: 5e-2]
        - paramEdfa.file : path of the Giles parameter file, which is mandatory [default: '']
        - paramEdfa.fileunit : unit of the first column of the file ['nm', 'm', 'Hz', 'THz'][default: 'nm']
        - paramEdfa.a : core radius [m][default: 1.56e-6 m]
        - paramEdfa.b : radius of the doped region [m][default: 1.56e-6 m]
        - paramEdfa.rho : erbium ion density [1/m³][default: 0.955e25 1/m³]
        - paramEdfa.na : numerical aperture of the fiber [default: 0.22]
        - paramEdfa.gmtc : mode-field model ['LP01', 'Marcuse', 'Whitley', 'Desurvire', 'Myslinski', 'Bessel'][default: 'LP01']
        - paramEdfa.algo : algorithm ['Giles_spectrum', 'Giles_spatial'][default: 'Giles_spectrum']
        - paramEdfa.lngth : length of the erbium-doped fiber [m][default: 8 m]
        - paramEdfa.tal : lifetime of the metastable level [s][default: 10e-3 s]
        - paramEdfa.lossS : background loss of the fiber [1/m][default: 2.08e-4 1/m]
        - paramEdfa.lossP : background loss at the pump wavelength [1/m], currently not used by the model [default: 2.08e-4 1/m]
        - paramEdfa.forPump : forward pumps, given by a dictionary with the powers 'pump_signal' [W] and the wavelengths 'pump_lambda' [m][default: 100 mW at 980 nm]
        - paramEdfa.bckPump : backward pumps, in the same format [default: 100 mW at 980 nm]
        - paramEdfa.longSteps : number of steps of the radial grid [default: 100]
        - paramEdfa.tol : tolerance of the convergence of the pump powers [default: 0.02]
        - paramEdfa.tolCtrl : tolerance of the gain or power control [dB][default: 0.5 dB]
        - paramEdfa.noiseBand : frequency resolution of the ASE noise [Hz][default: 125e9 Hz]

    Returns
    -------
    paramEdfa : optic.utils.parameters object
        The same object with all the attributes defined.

    Notes
    -----
    If the control mode or the algorithm is invalid, or if the Giles parameter file does not
    exist, an error is logged and None is returned.
    """
    # gain or power control parameters
    paramEdfa.type = getattr(paramEdfa, "type", "AGC")
    paramEdfa.value = getattr(
        paramEdfa, "value", 20
    )  # dB (for gain) and dBm (for power)
    paramEdfa.kp = getattr(paramEdfa, "kp", 1e-2)
    paramEdfa.ki = getattr(paramEdfa, "ki", 1e-2)
    paramEdfa.kd = getattr(paramEdfa, "kd", 5e-2)
    # edf parameters
    paramEdfa.file = getattr(paramEdfa, "file", "")
    paramEdfa.fileunit = getattr(paramEdfa, "fileunit", "nm")
    paramEdfa.a = getattr(paramEdfa, "a", 1.56e-6)
    paramEdfa.b = getattr(paramEdfa, "b", 1.56e-6)
    paramEdfa.rho = getattr(paramEdfa, "rho", 0.955e25)
    paramEdfa.na = getattr(paramEdfa, "na", 0.22)
    paramEdfa.gmtc = getattr(paramEdfa, "gmtc", "LP01")
    paramEdfa.algo = getattr(paramEdfa, "algo", "Giles_spectrum")
    paramEdfa.lngth = getattr(paramEdfa, "lngth", 8)
    paramEdfa.tal = getattr(paramEdfa, "tal", 10e-3)
    paramEdfa.lossS = getattr(paramEdfa, "lossS", 2.08 * 0.0001 * np.log10(10))
    paramEdfa.lossP = getattr(paramEdfa, "lossP", 2.08 * 0.0001 * np.log10(10))
    # pump parameters
    paramEdfa.forPump = getattr(
        paramEdfa,
        "forPump",
        {"pump_signal": np.array([100e-3]), "pump_lambda": np.array([980e-9])},
    )
    paramEdfa.bckPump = getattr(
        paramEdfa,
        "bckPump",
        {"pump_signal": np.array([100e-3]), "pump_lambda": np.array([980e-9])},
    )
    # solver parameters
    paramEdfa.longSteps = getattr(paramEdfa, "longSteps", 100)
    paramEdfa.tol = getattr(paramEdfa, "tol", 2 / 100)
    paramEdfa.tolCtrl = getattr(paramEdfa, "tolCtrl", 0.5)  # dB
    # noise parameters
    paramEdfa.noiseBand = getattr(paramEdfa, "noiseBand", 125e9)

    # Verify amplification type
    if paramEdfa.type not in ("AGC", "APC", "none"):
        logg.error("edfaSM.type invalid argument - [AGC, APC, none].")
        return None
    # Verify giles file
    if not (os.path.exists(paramEdfa.file)):
        logg.error(f"{paramEdfa.file} file doesn't exist.")
        return None
    # Verify algorithm argument
    if paramEdfa.algo not in ("Giles_spatial", "Giles_spectrum"):
        logg.error("edfaSM.algo invalid argument - [Giles_spatial, Giles_spectrum].")
        return None

    return paramEdfa


def edfaSM(Ei, Fs, Fc, paramEdfa):
    r"""
    EDFA model based on the solution of the rate and propagation equations.

    Parameters
    ----------
    Ei : np.array
        Input optical signal, with one column per polarization.
    Fs : scalar
        Sampling frequency [Hz].
    Fc : scalar
        Central optical frequency [Hz].
    paramEdfa : optic.utils.parameters object
        Parameters of the EDFA (see :func:`edfaArgs` for the attributes and defaults).

    Returns
    -------
    Eout : np.array
        Amplified optical signal, including ASE noise.
    PpumpF : np.array
        Forward pump power at the input and output of the EDF [W].
    PpumpB : np.array
        Backward pump power at the input and output of the EDF [W].
    noisef : np.array
        Square root of the average power of the forward ASE noise at each frequency of the
        signal spectrum.

    Notes
    -----
    The signal is represented by the power of each component of its spectrum, which are
    handled as independent beams, together with the pumps and with the amplified spontaneous
    emission (ASE) noise in both directions, sampled with the resolution ``noiseBand``. The
    power of each beam evolves along the fiber according to the equations of the Giles model
    (see :func:`gilesSpectrum` and :func:`gilesSpatial`),

    .. math::
        \frac{dP_k}{dz} = u_k\left[(\alpha_k + g_k^*)\frac{\bar{n}_2}{\bar{n}_t}P_k
        + g_k^*\frac{\bar{n}_2}{\bar{n}_t}h\nu_k\Delta\nu
        - (\alpha_k + l_k)P_k\right], \tag{1}

    where :math:`\bar{n}_2/\bar{n}_t` depends on the power of all the beams (see
    :func:`getN2Pop`). As the boundary conditions of the forward and backward beams are
    defined at opposite ends of the fiber, Eq. (1) is integrated successively in both
    directions, restoring the known powers at each end, until the relative error of the
    pump powers is below ``tol``.

    If ``type`` is 'AGC' (automatic gain control) or 'APC' (automatic power control), the
    forward pump power is adjusted by a proportional-integral-derivative (PID) controller, and
    the whole solution is repeated until the error of the gain (or of the output power) is below
    ``tolCtrl``,

    .. math::
        G_{dB} = 10\log_{10}\frac{P_{out}}{P_{in}}, \tag{2}

    where :math:`P_{out}` includes the signal and the forward ASE noise.

    At the output, the amplitude of each component of the spectrum is updated, its phase is
    preserved, and the forward ASE noise is added as a circularly-symmetric Gaussian noise
    with the calculated spectrum,

    .. math::
        \tilde{E}_{out}(f) = \sqrt{P_{out}(f)}\,e^{j\angle\tilde{E}_{in}(f)}
        + \sqrt{P_{ASE}(f)}\,\frac{n_I + jn_Q}{\sqrt{2}}, \qquad
        n_I, n_Q \sim \mathcal{N}(0, 1). \tag{3}

    The model describes the steady state of the amplifier, i.e. the response of the ions is
    much slower than the signal. If the parameters are invalid, an error is logged and None
    is returned.

    References
    ----------
    [1] C. R. Giles e E. Desurvire, “Modeling erbium-doped fiber amplifiers”, Journal of Lightwave Technology, vol. 9, nº 2, p. 271–283, fev. 1991, doi: 10.1109/50.65886.

    [2] E. Desurvire, Erbium-Doped Fiber Amplifiers: Principles and Applications. Wiley, 1994.
    """
    ## Verify arguments
    paramEdfa = edfaArgs(paramEdfa)
    if paramEdfa is None:
        return None

    if paramEdfa.type == "AGC":
        powerIn = signalPower(Ei)

    ## Get pump signal frequency points
    freqPmpFor = c / paramEdfa.forPump["pump_lambda"]
    freqPmpBck = c / paramEdfa.bckPump["pump_lambda"]
    pumpPmpFor = paramEdfa.forPump["pump_signal"]
    pumpPmpBck = paramEdfa.bckPump["pump_signal"]
    if len(freqPmpFor) != len(pumpPmpFor):
        logg.error(
            "edfaSM.forPump invalid argument - number of signals (freq and pump) must be equal."
        )
        return None
    if len(freqPmpBck) != len(pumpPmpBck):
        logg.error(
            "edfaSM.bckPump invalid argument - number of signals (freq and pump) must be equal."
        )
        return None
    lenPmpFor = np.size(freqPmpFor)
    lenPmpBck = np.size(freqPmpBck)

    ## Load Giles file
    # Get EDF cross-sections and coefficients parameters from giles parameters file.
    # absCross, emiCross, absCoef, gainCoef = edfParams(paramEdfa, lbFl, fileT)
    paramEdf = edfParams(paramEdfa)
    if paramEdf is None:
        return None

    ## Format input signal
    # Create second pol, if not exists
    lenFqSg, isy = np.shape(Ei)
    if isy == 1:
        Ei = np.concatenate((Ei, np.zeros(np.shape(Ei))), axis=1)
        isy += 1
    # Get signal in frequency domain
    freqSgn = Fs * fftfreq(len(Ei)) + Fc
    lenFqSg = len(freqSgn)

    ## Create ASE signal components
    # Get optical band and specify frequency points for ASE calculation
    opticalBand = freqSgn.max() - freqSgn.min()
    freqASE = np.arange(-opticalBand / 2, opticalBand / 2, paramEdfa.noiseBand) + Fc
    lenASE = np.size(freqASE)

    ## Define the frequency vector used in simulation.
    # SIGNALX + SIGNALY + FASEX + FASEY + FORPUMP
    paramEdfa.freq = np.concatenate([freqSgn, freqSgn, freqASE, freqASE, freqPmpFor])
    paramEdfa.ASE = np.concatenate(
        [np.zeros(isy * lenFqSg), np.ones(isy * lenASE), np.zeros(lenPmpFor)]
    )
    paramEdfa.uk = np.ones(np.size(paramEdfa.freq))
    paramEdfa.absCoef = np.interp(
        c / paramEdfa.freq, paramEdf.lbFl, paramEdf.absCoef
    )
    paramEdfa.gainCoef = np.interp(
        c / paramEdfa.freq, paramEdf.lbFl, paramEdf.gainCoef
    )
    # BCKPUMP + BASEX + BASEY
    freqAdd = np.concatenate([freqPmpBck, freqASE, freqASE])
    ASEAdd = np.concatenate([np.zeros(lenPmpBck), np.ones(isy * lenASE)])
    ukAdd = np.concatenate([np.ones(lenPmpBck), np.ones(isy * lenASE)])
    absCoefAdd = np.interp(c / freqAdd, paramEdf.lbFl, paramEdf.absCoef)
    gainCoefAdd = np.interp(c / freqAdd, paramEdf.lbFl, paramEdf.gainCoef)

    # Indexes of each signal class (signal, ase for, pump for, ase back, pump back)
    idxPS = np.arange(0, isy * lenFqSg)
    idxPAF = np.arange(idxPS[-1] + 1, idxPS[-1] + lenASE * isy + 1)
    idxPPF = np.arange(idxPAF[-1] + 1, idxPAF[-1] + lenPmpFor + 1)
    idxPPB = np.arange(idxPPF[-1] + 1, idxPPF[-1] + lenPmpBck + 1)
    idxPAB = np.arange(idxPPB[-1] + 1, idxPPB[-1] + lenASE * isy + 1)

    ## Create variables used in the ODE solution method
    if paramEdfa.algo == "Giles_spatial":
        # SIGNALX + SIGNALY + FASEX + FASEY + FORPUMP
        paramEdfa.absCross = np.interp(
            c / paramEdfa.freq, paramEdf.lbFl, paramEdf.absCross
        )
        paramEdfa.emiCross = np.interp(
            c / paramEdfa.freq, paramEdf.lbFl, paramEdf.emiCross
        )
        paramEdfa.gamma = np.interp(
            c / paramEdfa.freq, paramEdf.lbFl, paramEdf.gamma
        )
        # field profile at each radius (rows) and wavelength (columns)
        fieldProfile = interpolate.CubicSpline(paramEdf.lbFl, paramEdf.i_k, axis=1)
        lbMin, lbMax = paramEdf.lbFl[0], paramEdf.lbFl[-1]
        paramEdfa.i_k = fieldProfile(np.clip(c / paramEdfa.freq, lbMin, lbMax))
        # BCKPUMP + BASEX + BASEY
        absCrossAdd = np.interp(c / freqAdd, paramEdf.lbFl, paramEdf.absCross)
        emiCrossAdd = np.interp(c / freqAdd, paramEdf.lbFl, paramEdf.emiCross)
        gammaAdd = np.interp(c / freqAdd, paramEdf.lbFl, paramEdf.gamma)
        modeProfileAdd = fieldProfile(np.clip(c / freqAdd, lbMin, lbMax))
        # String to be evaluated
        evalStr = "solve_ivp(gilesSpatial, zSpan, pInit, method='DOP853', rtol = 5e-4, atol = 5e-7, args=(paramEdfa,paramEdf))"
    elif paramEdfa.algo == "Giles_spectrum":
        # Update some constants used in rate and propagation equations
        paramEdfa = updtCnst(paramEdfa)
        # String to be evaluated
        evalStr = "solve_ivp(gilesSpectrum, zSpan, pInit, method='DOP853', rtol = 5e-4, atol = 5e-7, args=(paramEdfa,))"

    # Signal power vector and EDF length vector
    EiFt = fft(Ei, axis=0)
    Psgl = np.reshape(np.abs(EiFt / lenFqSg) ** 2, (isy * lenFqSg), order="F")
    zSpan = np.array([0, paramEdfa.lngth])

    # Init power conditions
    # SIGNALX + SIGNALY + FASEX + FASEY + FORPUMP
    pInit = np.concatenate([Psgl, np.zeros(isy * lenASE), pumpPmpFor])
    # BCKPUMP + BASEX + BASEY
    pInitAdd = np.concatenate([pumpPmpBck, np.zeros(isy * lenASE)])

    # Solution: 0 -> L without BCKPUMP + BASEX + BASEY
    sol = eval(evalStr)
    Pout = sol["y"]
    zSpan = np.flip(zSpan)

    # Update interpolated parameters
    # SIGNALX + SIGNALY + FASEX + FASEY + FORPUMP
    # BCKPUMP + BASEX + BASEY
    pInit = np.concatenate([pInit, pInitAdd])
    paramEdfa.freq = np.concatenate([paramEdfa.freq, freqAdd])
    paramEdfa.ASE = np.concatenate([paramEdfa.ASE, ASEAdd])
    paramEdfa.uk = np.concatenate([paramEdfa.uk, -ukAdd])
    paramEdfa.absCoef = np.concatenate([paramEdfa.absCoef, absCoefAdd])
    paramEdfa.gainCoef = np.concatenate([paramEdfa.gainCoef, gainCoefAdd])

    if paramEdfa.algo == "Giles_spatial":
        paramEdfa.absCross = np.concatenate([paramEdfa.absCross, absCrossAdd])
        paramEdfa.emiCross = np.concatenate([paramEdfa.emiCross, emiCrossAdd])
        paramEdfa.gamma = np.concatenate([paramEdfa.gamma, gammaAdd])
        paramEdfa.i_k = np.concatenate([paramEdfa.i_k, modeProfileAdd], axis=1)
    elif paramEdfa.algo == "Giles_spectrum":
        # Update some constants used in rate and propagation equations
        paramEdfa = updtCnst(paramEdfa)

    # update pInit signal with Pout SIGNAL + FASE + FORPUMP values
    pInit[idxPS] = Pout[idxPS, -1]
    pInit[idxPAF] = Pout[idxPAF, -1]
    pInit[idxPPF] = Pout[idxPPF, -1]

    # Variables used in loop
    MaxTry = 15
    tryCtrlLoop = 0
    errorAutoCrtl = 1

    while (np.abs(errorAutoCrtl) > paramEdfa.tolCtrl) and (tryCtrlLoop < MaxTry):
        tryLoop = 0
        errorCvg = 1
        ## main loop
        while (np.mean(np.abs(errorCvg)) > paramEdfa.tol) and (tryLoop < MaxTry):
            # Solution: L -> 0
            sol = eval(evalStr)
            Pin = sol["y"]
            zSpan = np.flip(zSpan)
            pInit = copy.deepcopy(Pin[:, -1])

            # Reset SIGNAL + FASE + FORPUMP values
            pInit[idxPS] = Psgl
            pInit[idxPAF] = np.zeros(lenASE * isy)
            pInit[idxPPF] = pumpPmpFor

            # Solution: 0 -> L
            sol = eval(evalStr)
            Pout = sol["y"]
            zSpan = np.flip(zSpan)
            pInit = copy.deepcopy(Pout[:, -1])

            # Reset BASE + BCKPUMP values
            pInit[idxPAB] = np.zeros(lenASE * isy)
            pInit[idxPPB] = pumpPmpBck

            # convergence criteria - pump signal power
            if pumpPmpFor == 0:
                errorCvg = 1 - Pout[idxPPB, -1] / pumpPmpBck
            elif pumpPmpBck == 0:
                errorCvg = 1 - Pin[idxPPF, -1] / pumpPmpFor
            else:
                errorCvg = 1 - (
                    np.array([Pout[idxPPB, -1], Pin[idxPPF, -1]])
                ) / np.array([pumpPmpBck, pumpPmpFor])
            logg.info("EDFA SM: loop %2d" % (tryLoop + 1))
            logg.info("Convergence: %5.3f%%.\n" % (100 * np.mean(errorCvg)))

            # Update loop control variable
            tryLoop = tryLoop + 1
            if tryLoop == MaxTry:
                logg.info(
                    "Convergence fail: number of loops greater than max (%d)" % (MaxTry)
                )
        # Automatic gain or power control
        if (paramEdfa.type == "AGC") or (paramEdfa.type == "APC"):
            powerOut = np.sum(
                Pout[np.concatenate([idxPS, idxPAF]), -1]
            )  # Output power - Signal + For. ASE
            if paramEdfa.type == "AGC":
                errorAutoCrtl = 10 * np.log10(powerOut / powerIn)
            else:  # APC
                errorAutoCrtl = 10 * np.log10(1e3 * powerOut)
            # PID control - only in forward pumping
            # TODO - and backward pumping? both?
            pid = PID(
                paramEdfa.kp,
                paramEdfa.ki,
                paramEdfa.kd,
                setpoint=paramEdfa.value,
                output_limits=(-pumpPmpFor / 2, pumpPmpFor / 2),
            )
            pumpPmpFor = pumpPmpFor + pid(errorAutoCrtl)
            errorAutoCrtl = errorAutoCrtl - paramEdfa.value

            if np.abs(errorAutoCrtl) > paramEdfa.tolCtrl:
                logg.info("EDFA SM: control loop %2d" % (tryCtrlLoop + 1))
                logg.info("Convergence: %5.3f dB" % (errorAutoCrtl))
                logg.info("Pump for.: %5.2f mW\n" % (1e3 * pumpPmpFor[0]))
            tryCtrlLoop = tryCtrlLoop + 1
            if tryCtrlLoop == MaxTry:
                logg.info(
                    "Control fail: number of loops greater than max (%d)" % (MaxTry)
                )
        else:
            errorAutoCrtl = 0
    ## Update pump signal
    PpumpB = Pout[idxPPB, [0, -1]]
    PpumpF = Pout[idxPPF, [0, -1]]

    ## Update signal noise
    # Adjust optical noise level
    freqStep = Fs / lenFqSg
    resolutionOffSet = paramEdfa.noiseBand / freqStep
    noiseB = Pout[idxPAB, 0] / resolutionOffSet
    noiseF = Pout[idxPAF, -1] / resolutionOffSet
    # Interpolates the optical noise values ​​and adds phase with normal distribution. It is necessary to divide
    # by sqrt(2) the noise terms, because when adding the phase, the amplitude must be unitary.
    interpNoiseBx = interpolate.interp1d(
        freqASE, noiseB[0:lenASE], kind="linear", fill_value="extrapolate"
    )
    interpNoiseFx = interpolate.interp1d(
        freqASE, noiseF[0:lenASE], kind="linear", fill_value="extrapolate"
    )
    interpNoiseBy = interpolate.interp1d(
        freqASE, noiseB[lenASE:], kind="linear", fill_value="extrapolate"
    )
    interpNoiseFy = interpolate.interp1d(
        freqASE, noiseF[lenASE:], kind="linear", fill_value="extrapolate"
    )
    # Create signal noise
    noiseb = np.concatenate(
        [
            np.sqrt(interpNoiseBx(freqSgn), dtype=np.complex128),
            np.sqrt(interpNoiseBy(freqSgn), dtype=np.complex128),
        ]
    )
    noisef = np.concatenate(
        [
            np.sqrt(interpNoiseFx(freqSgn), dtype=np.complex128),
            np.sqrt(interpNoiseFy(freqSgn), dtype=np.complex128),
        ]
    )
    noiseF = (
        noisef
        * (np.random.randn(lenFqSg * isy) + 1j * np.random.randn(lenFqSg * isy))
        / np.sqrt(2)
    )

    ## Update amplified optical signal
    # Update optical signal by adding noise
    Eout = np.reshape(
        np.sqrt(Pout[idxPS, -1], dtype=np.complex128), (lenFqSg, isy), order="F"
    )
    Eout = Eout * np.exp(1j * np.angle(EiFt)) + np.reshape(
        noiseF, (lenFqSg, isy), order="F"
    )

    Eout = ifft(Eout * lenFqSg, axis=0)

    return Eout, PpumpF, PpumpB, np.reshape(noisef, (lenFqSg, isy), order="F")
