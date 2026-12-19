"""
====================================================================================
Functions adapted to run with GPU (CuPy) processing (:mod:`optic.models.modelsGPU`)
====================================================================================

.. autosummary::
   :toctree: generated/

   ssfm           -- Nonlinear fiber optic channel model based on the NLSE equation [GPU].
   manakovSSF     -- Nonlinear fiber optic channel model based on the Manakov equation [GPU].
   manakovSSFwRaman -- Manakov model with distributed Raman + EDFA amplification [GPU].
   manakovDBP     -- Manakov SSF digital backpropagation [GPU].
   edfa           -- Simple EDFA model (gain + AWGN noise)[GPU].
   ramanASEnoise  -- Add Raman ASE noise to the signal [GPU].
"""

"""Functions from models.py adapted to run with GPU (CuPy) processing."""
import logging as logg

import cupy as cp
import numpy as np
import scipy.constants as const
from cupy.fft import fft, fftfreq, ifft
from cupy.linalg import norm
from cupy.random import normal
from tqdm.auto import tqdm

from optic.dsp.core import signalPower
from optic.models.raman import (
    calcRamanPumpPower,
    calcStepAttenuation,
    calcStepNoise,
    ramanPowerProfile,
)
from optic.utils import parameters


def gaussianComplexNoise(shapeOut, σ2=1.0, seed=None):
    """
    Generate complex circular Gaussian noise.

    Parameters
    ----------
    shapeOut : tuple of int
        Shape of np.array to be generated.
    σ2 : float, optional
        Variance of the noise (default is 1).
    seed : int, optional
        Seed for the random number generator (default is None).

    Returns
    -------
    noise : np.array
        Generated complex circular Gaussian noise.
    """
    if seed is not None:
        cp.random.seed(seed)

    return normal(0, np.sqrt(σ2 / 2), shapeOut) + 1j * normal(
        0, np.sqrt(σ2 / 2), shapeOut
    )


def edfa(Ei, param):
    r"""
    Implement simple EDFA model.

    Parameters
    ----------
    Ei : np.array
        Input signal field.
    param : optic.utils.parameters object, optional
        Parameters of the EDFA model.

        - param.G : amplifier gain in dB [default: 20 dB].
        - param.NF : EDFA noise figure in dB [default: 4.5 dB].
        - param.Fc : central optical frequency [default: 193.1e12 Hz].
        - param.Fs : sampling frequency in samples/second [default: None].
        - param.prec : numerical precision [default: cp.complex128].
        - param.seed : seed for the random number generator [default: None].

    Returns
    -------
    Eo : np.array
        Amplified noisy optical signal.

    Notes
    -----
    This is the GPU (CuPy) implementation of the EDFA model,
    :math:`E_{out}(t) = \sqrt{G}\,E_{in}(t) + n(t)`, where :math:`n(t)` is the
    amplified spontaneous emission noise. See :func:`optic.models.devices.edfa` for
    the expressions of the noise power as a function of the gain and the noise
    figure.

    References
    ----------
    [1] R. -J. Essiambre,et al, "Capacity Limits of Optical Fiber Networks," in Journal of Lightwave Technology, vol. 28, no. 4, pp. 662-701, 2010, doi: 10.1109/JLT.2009.2039464.

    """
    try:
        Fs = param.Fs
    except AttributeError:
        logg.error("Simulation sampling frequency (Fs) not provided.")

    # check input parameters
    G = getattr(param, "G", 20)
    NF = getattr(param, "NF", 4.5)
    Fc = getattr(param, "Fc", 193.1e12)
    prec = getattr(param, "prec", cp.complex128)
    seed = getattr(param, "seed", None)

    assert G > 0, "EDFA gain should be a positive scalar"
    assert NF >= 3, "The minimal EDFA noise figure is 3 dB"

    NF_lin = 10 ** (NF / 10)
    G_lin = 10 ** (G / 10)
    nsp = (G_lin * NF_lin - 1) / (2 * (G_lin - 1))

    # ASE noise power calculation:
    # Ref. Eq.(54) of R. -J. Essiambre,et al, "Capacity Limits of Optical Fiber
    # Networks," in Journal of Lightwave Technology, vol. 28, no. 4,
    # pp. 662-701, Feb.15, 2010, doi: 10.1109/JLT.2009.2039464.

    N_ase = (G_lin - 1) * nsp * const.h * Fc
    p_noise = N_ase * Fs

    noise = gaussianComplexNoise(Ei.shape, p_noise, seed)
    noise = cp.array(noise).astype(prec)

    return Ei * np.sqrt(G_lin) + noise


def ssfm(Ei, param):
    r"""
    Split-step Fourier method (symmetric, single-pol.).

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
        - param.prec : numerical precision [default: cp.complex128]
        - param.amp : 'edfa', 'ideal', or 'None. [default:'edfa']
        - param.NF : edfa noise figure [dB] [default: 4.5 dB]
        - param.seed : seed for the random number generator [default: None].
        - param.prgsBar : display progress bar? bolean variable [default:True]
        - param.saveSpanN : specify the span indexes to be outputted [default: [last span]]
        - param.returnParameters : bool, return channel parameters [default: False]

    Returns
    -------
    Ech : np.array
        Optical signal after nonlinear propagation.
    param : optic.utils.parameters object
        Object with physical/simulation parameters used in the split-step alg.

    Notes
    -----
    This is the GPU (CuPy) implementation of the split-step Fourier solution of the
    nonlinear Schrödinger equation,

    .. math::
        \frac{\partial A}{\partial z} = -\frac{\alpha}{2}A
        - j\frac{\beta_2}{2}\frac{\partial^2 A}{\partial t^2}
        + j\gamma|A|^2A. \tag{1}

    See :func:`optic.models.channels.ssfm` for the description of the model and of
    the numerical method.

    References
    ----------
    [1] G. P. Agrawal, Nonlinear Fiber Optics, Elsevier Science, 2013.

    [2] O. V. Sinkin, R. Holzlöhner, J. Zweck, e C. R. Menyuk, “Optimization of the split-step Fourier method in modeling optical-fiber communications systems”, Journal of Lightwave Technology, vol. 21, nº 1, p. 61–68, jan. 2003, doi: 10.1109/JLT.2003.808628.


    """
    try:
        Fs = param.Fs
    except AttributeError:
        logg.error("Simulation sampling frequency (Fs) not provided.")

    # check input parameters
    param.Ltotal = getattr(param, "Ltotal", 400)
    param.Lspan = getattr(param, "Lspan", 80)
    param.hz = getattr(param, "hz", 0.5)
    param.alpha = getattr(param, "alpha", 0.2)
    param.D = getattr(param, "D", 16)
    param.gamma = getattr(param, "gamma", 1.3)
    param.Fc = getattr(param, "Fc", 193.1e12)
    param.prec = getattr(param, "prec", cp.complex128)
    param.amp = getattr(param, "amp", "edfa")
    param.NF = getattr(param, "NF", 4.5)
    param.seed = getattr(param, "seed", None)
    param.prgsBar = getattr(param, "prgsBar", True)
    param.saveSpanN = getattr(param, "saveSpanN", [param.Ltotal // param.Lspan])
    param.returnParameters = getattr(param, "returnParameters", False)

    Ltotal = param.Ltotal
    Lspan = param.Lspan
    hz = param.hz
    alpha = param.alpha
    D = param.D
    gamma = param.gamma
    amp = param.amp
    NF = param.NF
    Fc = param.Fc
    prec = param.prec
    seed = param.seed
    prgsBar = param.prgsBar
    saveSpanN = param.saveSpanN
    returnParameters = param.returnParameters

    Nspans = int(np.floor(Ltotal / Lspan))
    Nsteps = int(np.floor(Lspan / hz))

    # channel parameters
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    λ = c_kms / Fc
    α = alpha / (10 * np.log10(np.exp(1)))
    β2 = -(D * λ**2) / (2 * np.pi * c_kms)
    γ = gamma

    # edfa parameters
    paramAmp = parameters()
    paramAmp.G = alpha * Lspan
    paramAmp.NF = NF
    paramAmp.Fc = Fc
    paramAmp.Fs = Fs
    paramAmp.prec = prec
    paramAmp.seed = seed

    c_kms = cp.asarray(c_kms, dtype=prec)  # speed of light (vacuum) in km/s
    λ = cp.asarray(λ, dtype=prec)
    α = cp.asarray(α, dtype=prec)
    β2 = cp.asarray(β2, dtype=prec)
    γ = cp.asarray(γ, dtype=prec)
    hz = cp.asarray(hz, dtype=prec)
    Ltotal = cp.asarray(Ltotal, dtype=prec)

    # generate frequency axis
    Nfft = len(Ei)
    ω = 2 * np.pi * Fs * fftfreq(Nfft).astype(prec)

    Ei_ = cp.asarray(Ei).astype(prec)

    Ech = Ei_.reshape(
        len(Ei),
    )
    # define linear operator
    linOperator = cp.array(
        cp.exp(-(α / 2) * (hz / 2) + 1j * (β2 / 2) * (ω**2) * (hz / 2))
    ).astype(prec)

    Ech_spans = cp.zeros((Ech.shape[0], len(saveSpanN))).astype(prec)

    indRecSpan = 0

    for spanN in tqdm(range(1, Nspans + 1), disable=not (prgsBar)):
        Ech = fft(Ech)  # single-polarization field

        # fiber propagation step
        for _ in range(1, Nsteps + 1):
            # First linear step (frequency domain)
            Ech = Ech * linOperator

            # Nonlinear step (time domain)
            Ech = ifft(Ech)
            Ech = Ech * cp.exp(1j * γ * (Ech * cp.conj(Ech)) * hz)

            # Second linear step (frequency domain)
            Ech = fft(Ech)
            Ech = Ech * linOperator

        # amplification step
        Ech = ifft(Ech)
        if amp == "edfa":
            if seed is not None:
                paramAmp.seed = seed + spanN
            Ech = edfa(Ech, paramAmp)
        elif amp == "ideal":
            Ech = Ech * cp.exp(α / 2 * Nsteps * hz)
        elif amp is None:
            Ech = Ech * cp.exp(0)

        if spanN in saveSpanN:
            Ech_spans[:, indRecSpan] = Ech
            indRecSpan += 1

    Ech = cp.asnumpy(Ech_spans)

    if Ech.shape[1] == 1:
        Ech = Ech.reshape(
            len(Ech),
        )

    return (Ech, param) if returnParameters else Ech


def manakovSSF(Ei, param):
    r"""
    Run the Manakov split-step Fourier model (symmetric, dual-pol.).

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
        - param.prec : numerical precision [default: cp.complex128]
        - param.amp : 'edfa', 'ideal', or 'None. [default:'edfa']
        - param.edfaGain : edfa gain [dB] [default: None, i.e. alpha*Lspan + extraLoss]
        - param.NF : edfa noise figure [dB] [default: 4.5 dB]
        - param.extraLoss : extra loss per span, half before and half after the amplifier [dB] [default: 0 dB]
        - param.maxIter : max number of iter. in the trap. integration [default: 10]
        - param.tol : convergence tol. of the trap. integration.[default: 1e-5]
        - param.nlprMethod : adap step-size based on nonl. phase rot. [default: True]
        - param.maxNlinPhaseRot : max nonl. phase rot. tolerance [rad][default: 2e-2]
        - param.seed : seed for the random number generator [default: None]
        - param.prgsBar : display progress bar? bolean variable [default:True]
        - param.saveSpanN : specify the span indexes to be outputted [default:[]]
        - param.returnParameters : bool, return channel parameters [default: False]

    Returns
    -------
    Ech : np.array
        Optical signal after nonlinear propagation.
    param : optic.utils.parameters object
        Object with physical/simulation parameters used in the split-step alg.

    Notes
    -----
    This is the GPU (CuPy) implementation of the split-step Fourier solution of the
    Manakov equations,

    .. math::
        \frac{\partial A_{x,y}}{\partial z} = -\frac{\alpha}{2}A_{x,y}
        - j\frac{\beta_2}{2}\frac{\partial^2 A_{x,y}}{\partial t^2}
        + j\frac{8}{9}\gamma\left(|A_x|^2 + |A_y|^2\right)A_{x,y}. \tag{1}

    See :func:`optic.models.channels.manakovSSF` for the description of the model and
    of the numerical method, including the adaptive step size and the iterative
    trapezoidal integration of the nonlinear phase.

    References
    ----------
    [1] D. Marcuse, C. R. Menyuk, e P. K. A. Wai, “Application of the Manakov-PMD equation to studies of signal propagation in optical fibers with randomly varying birefringence”, Journal of Lightwave Technology, vol. 15, nº 9, p. 1735–1745, 1997, doi: 10.1109/50.622902.

    [2] P. Serena, C. Lasagni, S. Musetti, e A. Bononi, “On Numerical Simulations of Ultra-Wideband Long-Haul Optical Communication Systems”, Journal of Lightwave Technology, vol. 38, nº 5, p. 1019–1031, 2020, doi: 10.1109/JLT.2019.2938580.

    [3] O. V. Sinkin, R. Holzlöhner, J. Zweck, e C. R. Menyuk, “Optimization of the split-step Fourier method in modeling optical-fiber communications systems”, Journal of Lightwave Technology, vol. 21, nº 1, p. 61–68, jan. 2003, doi: 10.1109/JLT.2003.808628.

    """
    setDefaultParameters(param)

    α = param.alpha / (10 * np.log10(np.exp(1)))  # [1/km]

    # gain required to compensate the losses of the span
    netLoss = param.alpha * param.Lspan + param.extraLoss
    paramAmp = amplifierParameters(param, netLoss)

    # the generator is seeded only once, so that the noise added to each
    # polarization and span is independent
    if param.seed is not None:
        cp.random.seed(param.seed)

    logg.info("Running Manakov SSF model on GPU...")
    Ech = propagateManakov(
        Ei,
        param,
        stepAttenuation=lambda zCurrent, zNext: α,
        endSpan=lambda Ex, Ey: lumpedAmplification(Ex, Ey, param, paramAmp),
    )

    return (Ech, param) if param.returnParameters else Ech


def setDefaultParameters(param):
    """
    Set the default values of the parameters shared by the Manakov models.

    Parameters
    ----------
    param : optic.utils.parameters object
        Physical/simulation parameters of the optical channel. The missing
        attributes are added in place.

    """
    if not hasattr(param, "Fs"):
        logg.error("Simulation sampling frequency (Fs) not provided.")

    param.Ltotal = getattr(param, "Ltotal", 400)
    param.Lspan = getattr(param, "Lspan", 80)
    param.hz = getattr(param, "hz", 0.5)
    param.alpha = getattr(param, "alpha", 0.2)
    param.D = getattr(param, "D", 16)
    param.gamma = getattr(param, "gamma", 1.3)
    param.Fc = getattr(param, "Fc", 193.1e12)
    param.prec = getattr(param, "prec", cp.complex128)
    param.amp = getattr(param, "amp", "edfa")
    param.edfaGain = getattr(param, "edfaGain", None)
    param.NF = getattr(param, "NF", 4.5)
    param.extraLoss = getattr(param, "extraLoss", 0)
    param.maxIter = getattr(param, "maxIter", 10)
    param.tol = getattr(param, "tol", 1e-5)
    param.nlprMethod = getattr(param, "nlprMethod", True)
    param.maxNlinPhaseRot = getattr(param, "maxNlinPhaseRot", 2e-2)
    param.seed = getattr(param, "seed", None)
    param.prgsBar = getattr(param, "prgsBar", True)
    param.saveSpanN = getattr(param, "saveSpanN", [param.Ltotal // param.Lspan])
    param.returnParameters = getattr(param, "returnParameters", False)


def amplifierParameters(param, netLoss):
    """
    Get the parameters of the EDFA placed at the end of each span.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters of the optical channel.
    netLoss : scalar
        Net loss of the span [dB], used as gain if param.edfaGain is None.

    Returns
    -------
    paramAmp : optic.utils.parameters object
        Parameters of the EDFA model.

    """
    paramAmp = parameters()
    paramAmp.G = netLoss if param.edfaGain is None else param.edfaGain
    paramAmp.NF = param.NF
    paramAmp.Fc = param.Fc
    paramAmp.Fs = param.Fs
    paramAmp.prec = param.prec

    return paramAmp


def lumpedAmplification(Ex, Ey, param, paramAmp):
    """
    Apply the lumped amplification and the extra losses at the end of a span.

    Parameters
    ----------
    Ex : cp.array
        Field of x-polarization at the end of the fiber.
    Ey : cp.array
        Field of y-polarization at the end of the fiber.
    param : optic.utils.parameters object
        Parameters of the optical channel.
    paramAmp : optic.utils.parameters object
        Parameters of the EDFA model.

    Returns
    -------
    tuple of cp.array
        Fields of x and y-polarizations at the output of the span.

    """
    # half of the extra loss [dB] is placed before and half after the amplifier
    halfLoss = 10 ** (-param.extraLoss / 2 / 20)

    Ex, Ey = Ex * halfLoss, Ey * halfLoss

    if param.amp == "edfa":
        Ex, Ey = edfa(Ex, paramAmp), edfa(Ey, paramAmp)
    elif param.amp == "ideal":
        # compensate the fiber and the extra losses without adding noise
        gain = 10 ** ((param.alpha * param.Lspan + param.extraLoss) / 20)
        Ex, Ey = Ex * gain, Ey * gain

    return Ex * halfLoss, Ey * halfLoss


def propagateManakov(
    Ei,
    param,
    stepAttenuation,
    startSpan=None,
    endStep=None,
    endSpan=None,
    direction=1,
):
    """
    Solve the Manakov equations with the symmetric split-step Fourier method.

    This is the numerical core shared by :func:`manakovSSF`,
    :func:`manakovSSFwRaman` and :func:`manakovDBP`, which differ only in the
    operations performed at each step and at the ends of each span.

    Parameters
    ----------
    Ei : np.array
        Input optical signal field.
    param : optic.utils.parameters object
        Parameters of the optical channel (see :func:`manakovSSF`).
    stepAttenuation : callable
        Function (zCurrent, zNext) -> net power attenuation coefficient of the
        step [1/km], with the distances in km from the beginning of the span.
    startSpan : callable, optional
        Function (Ex, Ey) -> (Ex, Ey) applied at the beginning of each span.
    endStep : callable, optional
        Function (Ex, Ey, zCurrent, zNext, α) -> (Ex, Ey) applied after each step.
    endSpan : callable, optional
        Function (Ex, Ey) -> (Ex, Ey) applied at the end of each span.
    direction : int, optional
        1 for forward propagation and -1 for backward propagation, i.e. with the
        signs of attenuation, dispersion and nonlinearity inverted.

    Returns
    -------
    Ech : np.array
        Optical field at the output of the spans listed in param.saveSpanN.

    """
    Fs = param.Fs
    Lspan = param.Lspan
    prec = param.prec
    saveSpanN = param.saveSpanN

    Nspans = int(np.floor(param.Ltotal / Lspan))

    # channel parameters
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    λ = c_kms / param.Fc
    β2 = -(param.D * λ**2) / (2 * np.pi * c_kms)

    β2 = cp.asarray(β2, dtype=prec)
    γ = cp.asarray(param.gamma, dtype=prec)

    # generate frequency axis
    ω = 2 * np.pi * Fs * fftfreq(len(Ei)).astype(prec)

    Ei_ = cp.asarray(Ei).astype(prec)

    Ech_x = Ei_[:, 0::2].T
    Ech_y = Ei_[:, 1::2].T

    # define static part of the linear operator
    argDispersion = (1j * (β2 / 2) * (ω**2)).astype(prec).reshape(1, -1)

    if saveSpanN:
        Ech_spans = cp.zeros((Ei_.shape[0], Ei_.shape[1] * len(saveSpanN))).astype(prec)
        indRecSpan = 0

    for spanN in tqdm(range(1, Nspans + 1), disable=not (param.prgsBar)):
        if startSpan is not None:
            Ech_x, Ech_y = startSpan(Ech_x, Ech_y)

        Ex_conv = Ech_x.copy()
        Ey_conv = Ech_y.copy()
        z_current = 0

        # fiber propagation steps
        while z_current < Lspan:
            Pch = Ech_x * cp.conj(Ech_x) + Ech_y * cp.conj(Ech_y)

            phiRot = nlinPhaseRot(Ex_conv, Ey_conv, Pch, γ)

            # the last step is limited by the remaining length of the span
            hz_ = (
                param.maxNlinPhaseRot / float(cp.max(phiRot))
                if param.nlprMethod
                else param.hz
            )
            hz_ = min(hz_, Lspan - z_current)
            z_next = z_current + hz_

            # define the linear operator
            α = stepAttenuation(z_current, z_next)
            linOperator = cp.exp(direction * (-α / 2 + argDispersion) * (hz_ / 2))

            # First linear step (frequency domain)
            Ex_hd = ifft(fft(Ech_x) * linOperator)
            Ey_hd = ifft(fft(Ech_y) * linOperator)

            # Nonlinear step (time domain)
            for nIter in range(param.maxIter):
                rotOperator = cp.exp(direction * 1j * phiRot * hz_)

                Ech_x_fd = Ex_hd * rotOperator
                Ech_y_fd = Ey_hd * rotOperator

                # Second linear step (frequency domain)
                Ech_x_fd = ifft(fft(Ech_x_fd) * linOperator)
                Ech_y_fd = ifft(fft(Ech_y_fd) * linOperator)

                # check convergence of the trapezoidal integration in phiRot
                lim = convergenceCondition(Ech_x_fd, Ech_y_fd, Ex_conv, Ey_conv)

                Ex_conv = Ech_x_fd.copy()
                Ey_conv = Ech_y_fd.copy()

                if lim < param.tol:
                    break
                elif nIter == param.maxIter - 1:
                    logg.warning(
                        f"Warning: target SSFM error tolerance was not achieved in {param.maxIter} iterations"
                    )

                phiRot = nlinPhaseRot(Ex_conv, Ey_conv, Pch, γ)

            Ech_x, Ech_y = Ech_x_fd, Ech_y_fd

            if endStep is not None:
                Ech_x, Ech_y = endStep(Ech_x, Ech_y, z_current, z_next, α)

            z_current = z_next  # update propagated distance

        if endSpan is not None:
            Ech_x, Ech_y = endSpan(Ech_x, Ech_y)

        if spanN in saveSpanN:
            Ech_spans[:, 2 * indRecSpan : 2 * indRecSpan + 1] = Ech_x.T
            Ech_spans[:, 2 * indRecSpan + 1 : 2 * indRecSpan + 2] = Ech_y.T
            indRecSpan += 1

    if saveSpanN:
        return cp.asnumpy(Ech_spans)

    Ech = Ei.copy()
    Ech[:, 0::2] = cp.asnumpy(Ech_x).T
    Ech[:, 1::2] = cp.asnumpy(Ech_y).T

    return Ech


def nlinPhaseRot(Ex, Ey, Pch, γ):
    """
    Calculate nonlinear phase-shift per step for the Manakov SSFM.

    Parameters
    ----------
    Ex : np.array
        Input optical signal field of x-polarization.
    Ey : np.array
        Input optical signal field of y-polarization.
    Pch : np.array
        Input optical power.
    γ : real scalar
        fiber nonlinearity coefficient.

    Returns
    -------
    np.array
        nonlinear phase-shift of each sample of the signal.

    """
    return ((8 / 9) * γ * (Pch + Ex * cp.conj(Ex) + Ey * cp.conj(Ey)) / 2).real


def convergenceCondition(Ex_fd, Ey_fd, Ex_conv, Ey_conv):
    """
    Verify the convergence condition for the trapezoidal integration.

    Parameters
    ----------
    Ex_fd : np.array
        field of x-polarization fully dispersed and rotated.
    Ey_fd : np.array
        field of y-polarization fully dispersed and rotated.
    Ex_conv : np.array
        field of x-polarization at the begining of the step.
    Ey_conv : np.array
        Ifield of y-polarization at the begining of the step.

    Returns
    -------
    scalar
        squared root of the MSE normalized by the power of the fields.

    """
    return cp.sqrt(norm(Ex_fd - Ex_conv) ** 2 + norm(Ey_fd - Ey_conv) ** 2) / cp.sqrt(
        norm(Ex_conv) ** 2 + norm(Ey_conv) ** 2
    )


def manakovDBP(Ei, param):
    r"""
    Run the Manakov SSF digital backpropagation (symmetric, dual-pol.).

    Parameters
    ----------
    Ei : np.array
        Input optical signal field.
    param : optic.utils.parameters object
        Object with physical/simulation parameters of the optical channel.

        - param.Ltotal : total fiber length [km][default: 400 km]
        - param.Lspan : span length [km][default: 80 km]
        - param.hz : step-size for the split-step Fourier method [km][default: 0.5 km]
        - param.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km]
        - param.gamma : fiber nonlinear parameter [1/W/km][default: 1.3 1/W/km]
        - param.Fc : carrier frequency [Hz] [default: 193.1e12 Hz]
        - param.Fs : simulation sampling frequency [samples/second][default: None]
        - param.prec : numerical precision [default: cp.complex128]
        - param.amp : 'edfa', 'ideal', or 'None. [default:'edfa']
        - param.maxIter : max number of iter. in the trap. integration [default: 10]
        - param.tol : convergence tol. of the trap. integration.[default: 1e-5]
        - param.nlprMethod : adap step-size based on nonl. phase rot. [default: True]
        - param.maxNlinPhaseRot : max nonl. phase rot. tolerance [rad][default: 2e-2]
        - param.prgsBar : display progress bar? bolean variable [default:True]
        - param.saveSpanN : specify the span indexes to be outputted [default:[]]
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
    :func:`manakovSSF`) in the reverse direction, i.e. with the signs of the
    attenuation, dispersion and nonlinear parameters inverted,

    .. math::
        \frac{\partial A_{x,y}}{\partial z} = +\frac{\alpha}{2}A_{x,y}
        + j\frac{\beta_2}{2}\frac{\partial^2 A_{x,y}}{\partial t^2}
        - j\frac{8}{9}\gamma\left(|A_x|^2 + |A_y|^2\right)A_{x,y}, \tag{1}

    starting from the received field and propagating it back to the transmitter
    over the same spans. This is the GPU (CuPy) implementation.

    References
    ----------
    [1] E. Ip e J. M. Kahn, “Compensation of dispersion and nonlinear impairments using digital backpropagation”, Journal of Lightwave Technology, vol. 26, nº 20, p. 3416–3425, 2008, doi: 10.1109/JLT.2008.927791.

    [2] E. Ip, “Nonlinear compensation using backpropagation for polarization-multiplexed transmission”, Journal of Lightwave Technology, vol. 28, nº 6, p. 939–951, mar. 2010, doi: 10.1109/JLT.2010.2040135.

    """
    setDefaultParameters(param)

    α = param.alpha / (10 * np.log10(np.exp(1)))  # [1/km]

    def undoAmplification(Ex, Ey):
        """Remove the gain of the amplifier, assumed equal to the fiber loss."""
        gain = cp.exp(-α / 2 * param.Lspan) if param.amp in {"edfa", "ideal"} else 1

        return Ex * gain, Ey * gain

    Ech = propagateManakov(
        Ei,
        param,
        stepAttenuation=lambda zCurrent, zNext: α,
        startSpan=undoAmplification,
        direction=-1,
    )

    return (Ech, param) if param.returnParameters else Ech


def setPowerforParSSFM(sig, powers):
    """
    Set the power of each mode of a signal to be propagated in parallel by the SSFM.

    Parameters
    ----------
    sig : np.array
        Signal with columns ordered as (X, Y) polarization pairs of each channel.
    powers : np.array
        Total power of each channel (both polarizations) [dBm].

    Returns
    -------
    sig : np.array
        The same array, with each polarization scaled to half the power of its
        channel.
    """
    powers_lin = 10 ** (powers / 10) * 1e-3
    powers_lin = powers_lin.repeat(2) / 2

    for i in np.arange(0, sig.shape[1], 2):
        for k in range(2):
            sig[:, i + k] = (
                np.sqrt(powers_lin[i] / signalPower(sig[:, i + k])) * sig[:, i + k]
            )
            print(
                "power mode %d: %.2f dBm"
                % (i + k, 10 * np.log10(signalPower(sig[:, i + k]) / 1e-3))
            )
    return sig


def manakovSSFwRaman(Ei, param):
    """
    Run the Manakov split-step Fourier model (symmetric, dual-pol.) with Raman+EDFA amplification.

    Parameters
    ----------
    Ei : np.array
        Input optical signal field.

    param : optic.utils.parameters object
        Object with physical/simulation parameters of the optical channel.

        - param.Ltotal : total fiber length [km][default: 400 km]
        - param.Lspan : span length [km][default: 80 km]
        - param.hz : step-size for the split-step Fourier method [km][default: 0.5 km]
        - param.alpha : fiber attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km]
        - param.gamma : fiber nonlinear parameter [1/W/km][default: 1.3 1/W/km]
        - param.Fc : carrier frequency [Hz] [default: 193.1e12 Hz]
        - param.Fs : simulation sampling frequency [samples/second][default: None]
        - param.prec : numerical precision [default: cp.complex128]
        - param.amp : 'edfa', 'ideal', or None. [default:'edfa']
        - param.edfaGain : edfa gain [dB] [default: None, i.e. alpha*Lspan + extraLoss - ramanGain]
        - param.NF : edfa noise figure [dB] [default: 4.5 dB]
        - param.alphaPump : Raman pump attenuation coefficient [dB/km][default: 0.3 dB/km]
        - param.ramanGain : on-off Raman gain [dB][default: 10 dB]
        - param.ramanConfig : Raman pumping configuration ['backward', 'forward', 'bidirectional'][default: 'backward']
        - param.ramanRatio : ratio of backward to total pump power, if ramanConfig='bidirectional' [default: 0.5]
        - param.ramanGr : Raman gain efficiency [1/(W.km)][default: 0.6]
        - param.ramanStep : step-size of the Raman power profiles [km][default: 0.5 km]
        - param.extraLoss : extra loss per span, half before and half after the amplifier [dB] [default: 0 dB]
        - param.maxIter : max number of iter. in the trap. integration [default: 10]
        - param.tol : convergence tol. of the trap. integration.[default: 1e-5]
        - param.nlprMethod : adap step-size based on nonl. phase rot. [default: True]
        - param.maxNlinPhaseRot : max nonl. phase rot. tolerance [rad][default: 2e-2]
        - param.seed : seed for the random number generator [default: None]
        - param.prgsBar : display progress bar? bolean variable [default:True]
        - param.saveSpanN : specify the span indexes to be outputted [default:[]]
        - param.returnParameters : bool, return channel parameters [default: False]

    Returns
    -------
    Ech : np.array
        Optical signal after nonlinear propagation.
    param : optic.utils.parameters object
        Object with physical/simulation parameters used in the split-step alg.

    References
    ----------
    [1] D. Marcuse, C. R. Menyuk, e P. K. A. Wai, “Application of the Manakov-PMD equation to studies of signal propagation in optical fibers with randomly varying birefringence”, Journal of Lightwave Technology, vol. 15, nº 9, p. 1735–1745, 1997, doi: 10.1109/50.622902.

    [2] P. Serena, C. Lasagni, S. Musetti, e A. Bononi, “On Numerical Simulations of Ultra-Wideband Long-Haul Optical Communication Systems”, Journal of Lightwave Technology, vol. 38, nº 5, p. 1019–1031, 2020, doi: 10.1109/JLT.2019.2938580.

    [3] O. V. Sinkin, R. Holzlöhner, J. Zweck, e C. R. Menyuk, “Optimization of the split-step Fourier method in modeling optical-fiber communications systems”, Journal of Lightwave Technology, vol. 21, nº 1, p. 61–68, jan. 2003, doi: 10.1109/JLT.2003.808628.

    """
    setDefaultParameters(param)

    param.alphaPump = getattr(param, "alphaPump", 0.3)
    param.ramanGain = getattr(param, "ramanGain", 10)
    param.ramanConfig = getattr(param, "ramanConfig", "backward")
    param.ramanRatio = getattr(param, "ramanRatio", 0.5)
    param.ramanGr = getattr(param, "ramanGr", 0.6)
    param.ramanStep = getattr(param, "ramanStep", 0.5)

    # lumped gain required to compensate the losses of the span
    netLoss = param.alpha * param.Lspan + param.extraLoss - param.ramanGain
    paramAmp = amplifierParameters(param, netLoss)

    # the generator is seeded only once, so that the noise added to each
    # polarization and span is independent
    if param.seed is not None:
        cp.random.seed(param.seed)

    # signal and noise power profiles along the span
    paramRaman = parameters()
    paramRaman.L = param.Lspan
    paramRaman.alphaSignal = param.alpha
    paramRaman.alphaPump = param.alphaPump
    paramRaman.gr = param.ramanGr
    paramRaman.step = param.ramanStep
    paramRaman.config = param.ramanConfig
    paramRaman.ratio = param.ramanRatio
    paramRaman.totalPumpPower = calcRamanPumpPower(param.ramanGain, paramRaman)

    Pz, Nase, zSpan = ramanPowerProfile(paramRaman)

    def stepAttenuation(zCurrent, zNext):
        """Net attenuation of the step (fiber loss minus Raman gain) [1/km]."""
        return calcStepAttenuation(zNext, zCurrent, zSpan, Pz) / (
            10 * np.log10(np.exp(1))
        )

    def addRamanNoise(Ex, Ey, zCurrent, zNext, α):
        """Add the Raman ASE noise generated in the step."""
        stepNoise = calcStepNoise(zNext, zCurrent, zSpan, Nase, α)
        Ex = ramanASEnoise(Ex, stepNoise, param.Fs, prec=param.prec)
        Ey = ramanASEnoise(Ey, stepNoise, param.Fs, prec=param.prec)

        return Ex, Ey

    logg.info("Running Manakov SSF model with Raman amplification on GPU...")
    Ech = propagateManakov(
        Ei,
        param,
        stepAttenuation=stepAttenuation,
        endStep=addRamanNoise,
        endSpan=lambda Ex, Ey: lumpedAmplification(Ex, Ey, param, paramAmp),
    )

    return (Ech, param) if param.returnParameters else Ech


def ramanASEnoise(Ei, N_ase, Fs, seed=None, prec=cp.complex128):
    """
    Add Raman ASE noise to the input signal.

    Parameters
    ----------
    Ei : np.array
        Input optical signal field.
    N_ase : real scalar
         ASE noise density [W/Hz].
    Fs : real scalar
        Sampling frequency [Hz].
    seed : int, optional
        Seed for the random number generator. The default is None.
    prec : numpy dtype, optional
        Numerical precision. The default is cp.complex128.

    Returns
    -------
    Ei : np.array
        Input optical signal field with Raman ASE noise.

    """
    p_noise = N_ase * Fs

    noise = gaussianComplexNoise(Ei.shape, p_noise, seed)
    noise = cp.array(noise).astype(prec)

    return Ei + noise
