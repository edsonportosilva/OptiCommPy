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
        - param.gain : edfa gain [dB] [default: None, i.e. alpha*Lspan + extraLoss]
        - param.NF : edfa noise figure [dB] [default: 4.5 dB]
        - param.extraLoss : extra loss per span, half before and half after the edfa (only if amp='edfa') [dB] [default: 0 dB]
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
    param.gain = getattr(param, "gain", None)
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

    Ltotal = param.Ltotal
    Lspan = param.Lspan
    hz = param.hz
    alpha = param.alpha
    D = param.D
    gamma = param.gamma
    amp = param.amp
    gain = param.gain
    NF = param.NF
    extraLoss = param.extraLoss
    Fc = param.Fc
    prec = param.prec
    maxIter = param.maxIter
    tol = param.tol
    prgsBar = param.prgsBar
    saveSpanN = param.saveSpanN
    nlprMethod = param.nlprMethod
    maxNlinPhaseRot = param.maxNlinPhaseRot
    seed = param.seed
    returnParameters = param.returnParameters

    Nspans = int(np.floor(Ltotal / Lspan))

    # channel parameters
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    λ = c_kms / Fc
    α = alpha / (10 * np.log10(np.exp(1)))
    α_extra = extraLoss / (10 * np.log10(np.exp(1)))
    β2 = -(D * λ**2) / (2 * np.pi * c_kms)
    γ = gamma

    # edfa parameters
    paramAmp = parameters()
    paramAmp.G = alpha * Lspan + extraLoss if gain is None else gain
    paramAmp.NF = NF
    paramAmp.Fc = Fc
    paramAmp.Fs = Fs
    paramAmp.prec = prec

    # the generator is seeded only once, so that the noise added to each
    # polarization and span is independent
    if seed is not None:
        cp.random.seed(seed)

    c_kms = cp.asarray(c_kms, dtype=prec)  # speed of light (vacuum) in km/s
    λ = cp.asarray(λ, dtype=prec)
    α = cp.asarray(α, dtype=prec)
    β2 = cp.asarray(β2, dtype=prec)
    γ = cp.asarray(γ, dtype=prec)
    hz = cp.asarray(hz, dtype=prec)
    Ltotal = cp.asarray(Ltotal, dtype=prec)
    maxNlinPhaseRot = cp.asarray(maxNlinPhaseRot, dtype=prec)

    # generate frequency axis
    Nfft = len(Ei)
    ω = 2 * np.pi * Fs * fftfreq(Nfft).astype(prec)

    Ei_ = cp.asarray(Ei).astype(prec)

    Ech_x = Ei_[:, 0::2].T
    Ech_y = Ei_[:, 1::2].T

    # define static part of the linear operator
    argLimOp = cp.array(-(α / 2) + 1j * (β2 / 2) * (ω**2)).astype(prec)

    if Ech_x.shape[0] > 1:
        argLimOp = cp.tile(argLimOp, (Ech_x.shape[0], 1))
    else:
        argLimOp = argLimOp.reshape(1, -1)

    if saveSpanN:
        Ech_spans = cp.zeros((Ei_.shape[0], Ei_.shape[1] * len(saveSpanN))).astype(prec)
        indRecSpan = 0

    logg.info(f"Running Manakov SSF model on GPU...")
    for spanN in tqdm(range(1, Nspans + 1), disable=not (prgsBar)):
        Ex_conv = Ech_x.copy()
        Ey_conv = Ech_y.copy()
        z_current = 0

        # fiber propagation steps
        while z_current < Lspan:
            Pch = Ech_x * cp.conj(Ech_x) + Ech_y * cp.conj(Ech_y)

            phiRot = nlinPhaseRot(Ex_conv, Ey_conv, Pch, γ)

            if nlprMethod:
                hz_ = (
                    maxNlinPhaseRot / cp.max(phiRot)
                    if Lspan - z_current >= maxNlinPhaseRot / cp.max(phiRot)
                    else Lspan - z_current
                )
            elif Lspan - z_current < hz:
                hz_ = Lspan - z_current  # check that the remaining
                # distance is not less than hz (due to non-integer
                # steps/span)
            else:
                hz_ = hz

            # define the linear operator
            linOperator = cp.exp(argLimOp * (hz_ / 2))

            # First linear step (frequency domain)
            Ex_hd = ifft(fft(Ech_x) * linOperator)
            Ey_hd = ifft(fft(Ech_y) * linOperator)

            # Nonlinear step (time domain)
            for nIter in range(maxIter):
                rotOperator = cp.exp(1j * phiRot * hz_)

                Ech_x_fd = Ex_hd * rotOperator
                Ech_y_fd = Ey_hd * rotOperator

                # Second linear step (frequency domain)
                Ech_x_fd = ifft(fft(Ech_x_fd) * linOperator)
                Ech_y_fd = ifft(fft(Ech_y_fd) * linOperator)

                # check convergence o trapezoidal integration in phiRot
                lim = convergenceCondition(Ech_x_fd, Ech_y_fd, Ex_conv, Ey_conv)

                Ex_conv = Ech_x_fd.copy()
                Ey_conv = Ech_y_fd.copy()

                if lim < tol:
                    break
                elif nIter == maxIter - 1:
                    logg.warning(
                        f"Warning: target SSFM error tolerance was not achieved in {maxIter} iterations"
                    )

                phiRot = nlinPhaseRot(Ex_conv, Ey_conv, Pch, γ)

            Ech_x = Ech_x_fd.copy()
            Ech_y = Ech_y_fd.copy()

            z_current += hz_  # update propagated distance

        # amplification step
        if amp == "edfa":
            Ech_x = Ech_x * cp.exp(-α_extra / 4)
            Ech_y = Ech_y * cp.exp(-α_extra / 4)
            Ech_x = edfa(Ech_x, paramAmp)
            Ech_y = edfa(Ech_y, paramAmp)
            Ech_x = Ech_x * cp.exp(-α_extra / 4)
            Ech_y = Ech_y * cp.exp(-α_extra / 4)
        elif amp == "ideal":
            Ech_x = Ech_x * cp.exp(α / 2 * Lspan)
            Ech_y = Ech_y * cp.exp(α / 2 * Lspan)
        elif amp is None:
            Ech_x = Ech_x * cp.exp(0)
            Ech_y = Ech_y * cp.exp(0)
        if spanN in saveSpanN:
            Ech_spans[:, 2 * indRecSpan : 2 * indRecSpan + 1] = Ech_x.T
            Ech_spans[:, 2 * indRecSpan + 1 : 2 * indRecSpan + 2] = Ech_y.T
            indRecSpan += 1

    if saveSpanN:
        Ech = cp.asnumpy(Ech_spans)
    else:
        Ech_x = cp.asnumpy(Ech_x)
        Ech_y = cp.asnumpy(Ech_y)

        Ech = Ei.copy()
        Ech[:, 0::2] = Ech_x.T
        Ech[:, 1::2] = Ech_y.T

    return (Ech, param) if returnParameters else Ech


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
    param.maxIter = getattr(param, "maxIter", 10)
    param.tol = getattr(param, "tol", 1e-5)
    param.nlprMethod = getattr(param, "nlprMethod", True)
    param.maxNlinPhaseRot = getattr(param, "maxNlinPhaseRot", 2e-2)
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
    Fc = param.Fc
    prec = param.prec
    maxIter = param.maxIter
    tol = param.tol
    prgsBar = param.prgsBar
    saveSpanN = param.saveSpanN
    nlprMethod = param.nlprMethod
    maxNlinPhaseRot = param.maxNlinPhaseRot
    returnParameters = param.returnParameters

    Nspans = int(np.floor(Ltotal / Lspan))

    # channel parameters
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    λ = c_kms / Fc
    α = alpha / (10 * np.log10(np.exp(1)))
    β2 = -(D * λ**2) / (2 * np.pi * c_kms)
    γ = gamma

    c_kms = cp.asarray(c_kms, dtype=prec)  # speed of light (vacuum) in km/s
    λ = cp.asarray(λ, dtype=prec)
    α = cp.asarray(α, dtype=prec)
    β2 = cp.asarray(β2, dtype=prec)
    γ = cp.asarray(γ, dtype=prec)
    hz = cp.asarray(hz, dtype=prec)
    Ltotal = cp.asarray(Ltotal, dtype=prec)
    maxNlinPhaseRot = cp.asarray(maxNlinPhaseRot, dtype=prec)

    # generate frequency axis
    Nfft = len(Ei)
    ω = 2 * np.pi * Fs * fftfreq(Nfft).astype(prec)

    Ei_ = cp.asarray(Ei).astype(prec)

    Ech_x = Ei_[:, 0::2].T
    Ech_y = Ei_[:, 1::2].T

    # define static part of the linear operator
    argLimOp = cp.array((α / 2) - 1j * (β2 / 2) * (ω**2)).astype(prec)

    if Ech_x.shape[0] > 1:
        argLimOp = cp.tile(argLimOp, (Ech_x.shape[0], 1))
    else:
        argLimOp = argLimOp.reshape(1, -1)

    if saveSpanN:
        Ech_spans = cp.zeros((Ei_.shape[0], Ei_.shape[1] * len(saveSpanN))).astype(prec)
        indRecSpan = 0

    for spanN in tqdm(range(1, Nspans + 1), disable=not (prgsBar)):
        # reverse amplification step
        if amp in {"edfa", "ideal"}:
            Ech_x = Ech_x * cp.exp(-α / 2 * Lspan)
            Ech_y = Ech_y * cp.exp(-α / 2 * Lspan)
        elif amp is None:
            Ech_x = Ech_x * cp.exp(0)
            Ech_y = Ech_y * cp.exp(0)

        Ex_conv = Ech_x.copy()
        Ey_conv = Ech_y.copy()
        z_current = 0

        # reverse fiber propagation steps
        while z_current < Lspan:
            Pch = Ech_x * cp.conj(Ech_x) + Ech_y * cp.conj(Ech_y)

            phiRot = nlinPhaseRot(Ex_conv, Ey_conv, Pch, γ)

            if nlprMethod:
                hz_ = (
                    maxNlinPhaseRot / cp.max(phiRot)
                    if Lspan - z_current >= maxNlinPhaseRot / cp.max(phiRot)
                    else Lspan - z_current
                )
            elif Lspan - z_current < hz:
                hz_ = Lspan - z_current  # check that the remaining
                # distance is not less than hz (due to non-integer
                # steps/span)
            else:
                hz_ = hz

            # define the linear operator
            linOperator = cp.exp(argLimOp * (hz_ / 2))

            # First linear step (frequency domain)
            Ex_hd = ifft(fft(Ech_x) * linOperator)
            Ey_hd = ifft(fft(Ech_y) * linOperator)

            # Nonlinear step (time domain)
            for nIter in range(maxIter):
                rotOperator = cp.exp(-1j * phiRot * hz_)

                Ech_x_fd = Ex_hd * rotOperator
                Ech_y_fd = Ey_hd * rotOperator

                # Second linear step (frequency domain)
                Ech_x_fd = ifft(fft(Ech_x_fd) * linOperator)
                Ech_y_fd = ifft(fft(Ech_y_fd) * linOperator)

                # check convergence o trapezoidal integration in phiRot
                lim = convergenceCondition(Ech_x_fd, Ech_y_fd, Ex_conv, Ey_conv)

                Ex_conv = Ech_x_fd.copy()
                Ey_conv = Ech_y_fd.copy()

                if lim < tol:
                    break
                elif nIter == maxIter - 1:
                    logg.warning(
                        f"Warning: target SSFM error tolerance was not achieved in {maxIter} iterations"
                    )

                phiRot = nlinPhaseRot(Ex_conv, Ey_conv, Pch, γ)

            Ech_x = Ech_x_fd.copy()
            Ech_y = Ech_y_fd.copy()

            z_current += hz_  # update propagated distance

        if spanN in saveSpanN:
            Ech_spans[:, 2 * indRecSpan : 2 * indRecSpan + 1] = Ech_x.T
            Ech_spans[:, 2 * indRecSpan + 1 : 2 * indRecSpan + 2] = Ech_y.T
            indRecSpan += 1

    if saveSpanN:
        Ech = cp.asnumpy(Ech_spans)
    else:
        Ech_x = cp.asnumpy(Ech_x)
        Ech_y = cp.asnumpy(Ech_y)

        Ech = Ei.copy()
        Ech[:, 0::2] = Ech_x.T
        Ech[:, 1::2] = Ech_y.T

    return (Ech, param) if returnParameters else Ech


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
        - param.amp : 'edfa', 'ideal', or 'None. [default:'edfa']
        - param.NF : edfa noise figure [dB] [default: 4.5 dB]
        - param.alphaPump : Raman pump attenuation coefficient [dB/km][default: 0.3 dB/km]
        - param.ramanGain : Raman gain coefficient [1/W/km][default: 10 1/W/km]
        - param.ramanConfig : Raman configuration ['backward', 'forward'][default: 'backward']
        - param.ramanRatio : Raman pump power ratio [default: 0.5]
        - param.ramanGr : Raman gain efficiency [default: 0.6]
        - param.ramanStep : Raman pump step-size [km][default: 0.5 km]
        - param.extraLoss : extra loss [dB] [default: 0 dB]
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
    param.edfaGain = getattr(param, "edfaGain", 22)
    param.NF = getattr(param, "NF", 4.5)
    param.alphaPump = getattr(param, "alphaPump", 0.3)
    param.ramanGain = getattr(param, "ramanGain", 10)
    param.ramanConfig = getattr(param, "ramanConfig", "backward")
    param.ramanRatio = getattr(param, "ramanRatio", 0.5)
    param.ramanGr = getattr(param, "ramanGr", 0.6)
    param.ramanStep = getattr(param, "ramanStep", 0.5)
    param.extraLoss = getattr(param, "extraLoss", 0)
    param.maxIter = getattr(param, "maxIter", 10)
    param.tol = getattr(param, "tol", 1e-5)
    param.nlprMethod = getattr(param, "nlprMethod", True)
    param.maxNlinPhaseRot = getattr(param, "maxNlinPhaseRot", 2e-2)
    param.seed = getattr(param, "seed", None)
    param.prgsBar = getattr(param, "prgsBar", True)
    param.saveSpanN = getattr(param, "saveSpanN", [param.Ltotal // param.Lspan])
    param.returnParameters = getattr(param, "returnParameters", False)

    Ltotal = param.Ltotal
    Lspan = param.Lspan
    hz = param.hz
    alphaSignal = param.alpha
    D = param.D
    gamma = param.gamma
    amp = param.amp
    edfaGain = param.edfaGain
    NF = param.NF
    alphaPump = param.alphaPump
    ramanGain = param.ramanGain
    ramanConfig = param.ramanConfig
    ramanRatio = param.ramanRatio
    ramanGr = param.ramanGr
    ramanGain = param.ramanGain
    ramanStep = param.ramanStep
    extraLoss = param.extraLoss
    Fc = param.Fc
    prec = param.prec
    maxIter = param.maxIter
    tol = param.tol
    prgsBar = param.prgsBar
    saveSpanN = param.saveSpanN
    nlprMethod = param.nlprMethod
    maxNlinPhaseRot = param.maxNlinPhaseRot
    seed = param.seed
    returnParameters = param.returnParameters

    Nspans = int(np.floor(Ltotal / Lspan))

    # channel parameters
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    λ = c_kms / Fc
    alphaSignal_lin = alphaSignal / (10 * np.log10(np.exp(1)))
    α_extra = extraLoss / (10 * np.log10(np.exp(1)))
    β2 = -(D * λ**2) / (2 * np.pi * c_kms)
    γ = gamma

    # edfa parameters
    paramEDFA = parameters()
    paramEDFA.G = edfaGain
    paramEDFA.NF = NF
    paramEDFA.Fc = Fc
    paramEDFA.Fs = Fs
    paramEDFA.prec = prec

    # the generator is seeded only once, so that the noise added to each
    # polarization and span is independent
    if seed is not None:
        cp.random.seed(seed)

    # Raman parameters
    paramRaman = parameters()
    paramRaman.L = Lspan
    paramRaman.alphaSignal = alphaSignal
    paramRaman.alphaPump = alphaPump
    paramRaman.gr = ramanGr
    paramRaman.step = ramanStep
    paramRaman.config = ramanConfig
    paramRaman.ratio = ramanRatio
    paramRaman.totalPumpPower = calcRamanPumpPower(ramanGain, paramRaman)

    Pz, Nase, zSpan = ramanPowerProfile(paramRaman)

    c_kms = cp.asarray(c_kms, dtype=prec)  # speed of light (vacuum) in km/s
    λ = cp.asarray(λ, dtype=prec)
    β2 = cp.asarray(β2, dtype=prec)
    γ = cp.asarray(γ, dtype=prec)
    hz = cp.asarray(hz, dtype=cp.float64)
    Ltotal = cp.asarray(Ltotal, dtype=prec)
    maxNlinPhaseRot = cp.asarray(maxNlinPhaseRot, dtype=cp.float64)

    # generate frequency axis
    Nfft = len(Ei)
    ω = 2 * np.pi * Fs * fftfreq(Nfft).astype(prec)

    Ei_ = cp.asarray(Ei).astype(prec)

    Ech_x = Ei_[:, 0::2].T
    Ech_y = Ei_[:, 1::2].T

    # define static part of the linear operator
    argLimOp = cp.array(1j * (β2 / 2) * (ω**2)).astype(prec)

    if Ech_x.shape[0] > 1:
        argLimOp = cp.tile(argLimOp, (Ech_x.shape[0], 1))
    else:
        argLimOp = argLimOp.reshape(1, -1)

    if saveSpanN:
        Ech_spans = cp.zeros((Ei_.shape[0], Ei_.shape[1] * len(saveSpanN))).astype(prec)
        indRecSpan = 0

    logg.info(f"Running Manakov SSF model on GPU...")
    for spanN in tqdm(range(1, Nspans + 1), disable=not (prgsBar)):
        Ex_conv = Ech_x.copy()
        Ey_conv = Ech_y.copy()
        z_current = 0

        # fiber propagation steps
        while z_current < Lspan:
            Pch = Ech_x * cp.conj(Ech_x) + Ech_y * cp.conj(Ech_y)

            phiRot = nlinPhaseRot(Ex_conv, Ey_conv, Pch, γ)

            if nlprMethod:
                hz_ = (
                    maxNlinPhaseRot / cp.max(phiRot)
                    if Lspan - z_current >= maxNlinPhaseRot / cp.max(phiRot)
                    else Lspan - z_current
                )
            elif Lspan - z_current < hz:
                hz_ = Lspan - z_current  # check that the remaining
                # distance is not less than hz (due to non-integer
                # steps/span)
            else:
                hz_ = hz

            # define the linear operator
            α = calcStepAttenuation(
                cp.asnumpy(z_current + hz_), cp.asnumpy(z_current), zSpan, Pz
            ) / (10 * np.log10(np.exp(1)))

            dispersionOperator = cp.exp(argLimOp * (hz_ / 2))
            attenuationOperator = cp.exp(
                cp.asarray(-α / 2, dtype=cp.float64) * (hz_ / 2)
            )

            linOperator = dispersionOperator * attenuationOperator

            # First linear step (frequency domain)
            Ex_hd = ifft(fft(Ech_x) * linOperator)
            Ey_hd = ifft(fft(Ech_y) * linOperator)

            # Nonlinear step (time domain)
            for nIter in range(maxIter):
                rotOperator = cp.exp(1j * phiRot * hz_)

                Ech_x_fd = Ex_hd * rotOperator
                Ech_y_fd = Ey_hd * rotOperator

                # Second linear step (frequency domain)
                Ech_x_fd = ifft(fft(Ech_x_fd) * linOperator)
                Ech_y_fd = ifft(fft(Ech_y_fd) * linOperator)

                # check convergence o trapezoidal integration in phiRot
                lim = convergenceCondition(Ech_x_fd, Ech_y_fd, Ex_conv, Ey_conv)

                Ex_conv = Ech_x_fd.copy()
                Ey_conv = Ech_y_fd.copy()

                if lim < tol:
                    break
                elif nIter == maxIter - 1:
                    logg.warning(
                        f"Warning: target SSFM error tolerance was not achieved in {maxIter} iterations"
                    )

                phiRot = nlinPhaseRot(Ex_conv, Ey_conv, Pch, γ)

            Ech_x = Ech_x_fd.copy()
            Ech_y = Ech_y_fd.copy()

            deltaNoise = calcStepNoise(
                cp.asnumpy(z_current + hz_),
                cp.asnumpy(z_current),
                zSpan,
                Nase,
                α,
            )
            Ech_x = ramanASEnoise(Ech_x, deltaNoise, Fs, prec=prec)
            Ech_y = ramanASEnoise(Ech_y, deltaNoise, Fs, prec=prec)

            z_current += hz_  # update propagated distance

        # amplification step
        if amp == "edfa":
            Ech_x = Ech_x * cp.exp(-α_extra / 4)
            Ech_y = Ech_y * cp.exp(-α_extra / 4)
            Ech_x = edfa(Ech_x, paramEDFA)
            Ech_y = edfa(Ech_y, paramEDFA)
            Ech_x = Ech_x * cp.exp(-α_extra / 4)
            Ech_y = Ech_y * cp.exp(-α_extra / 4)
        elif amp == "ideal":
            Ech_x = Ech_x * cp.exp(-α_extra / 4)
            Ech_y = Ech_y * cp.exp(-α_extra / 4)
            Ech_x = Ech_x * cp.exp(alphaSignal_lin / 2 * Lspan + α_extra / 2)
            Ech_y = Ech_y * cp.exp(alphaSignal_lin / 2 * Lspan + α_extra / 2)
            Ech_x = Ech_x * cp.exp(-α_extra / 4)
            Ech_y = Ech_y * cp.exp(-α_extra / 4)
        elif amp is None:
            Ech_x = Ech_x * cp.exp(-α_extra / 2)
            Ech_y = Ech_y * cp.exp(-α_extra / 2)
        if spanN in saveSpanN:
            Ech_spans[:, 2 * indRecSpan : 2 * indRecSpan + 1] = Ech_x.T
            Ech_spans[:, 2 * indRecSpan + 1 : 2 * indRecSpan + 2] = Ech_y.T
            indRecSpan += 1

    if saveSpanN:
        Ech = cp.asnumpy(Ech_spans)
    else:
        Ech_x = cp.asnumpy(Ech_x)
        Ech_y = cp.asnumpy(Ech_y)

        Ech = Ei.copy()
        Ech[:, 0::2] = Ech_x.T
        Ech[:, 1::2] = Ech_y.T

    return (Ech, param) if returnParameters else Ech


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
