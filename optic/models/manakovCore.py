"""
=======================================================================
Numerical core of the Manakov models (:mod:`optic.models.manakovCore`)
=======================================================================

.. autosummary::
   :toctree: generated/

   propagateManakov      -- Symmetric split-step Fourier solution of the Manakov equations.
   backpropagateManakov  -- Backward propagation used in digital backpropagation.
   lumpedAmplification   -- Amplification and extra losses at the end of a span.
"""

"""Functions shared by the CPU (NumPy) and GPU (CuPy) versions of the Manakov models."""
import logging as logg

import numpy as np
import scipy.constants as const
from numba import njit
from tqdm.auto import tqdm

from optic.utils import parameters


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
    param.prec = getattr(param, "prec", np.complex128)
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


def lumpedAmplification(Ex, Ey, param, amplifier):
    """
    Apply the lumped amplification and the extra losses at the end of a span.

    Parameters
    ----------
    Ex : array
        Field of x-polarization at the end of the fiber.
    Ey : array
        Field of y-polarization at the end of the fiber.
    param : optic.utils.parameters object
        Parameters of the optical channel.
    amplifier : callable
        Function E -> E that applies the gain and the ASE noise of the EDFA.

    Returns
    -------
    tuple of array
        Fields of x and y-polarizations at the output of the span.

    """
    # half of the extra loss [dB] is placed before and half after the amplifier
    halfLoss = 10 ** (-param.extraLoss / 2 / 20)

    Ex, Ey = Ex * halfLoss, Ey * halfLoss

    if param.amp == "edfa":
        Ex, Ey = amplifier(Ex), amplifier(Ey)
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
    xp=np,
):
    """
    Solve the Manakov equations with the symmetric split-step Fourier method.

    This is the numerical core shared by the CPU and GPU versions of manakovSSF,
    manakovSSFwRaman and manakovDBP, which differ only in the operations performed
    at each step and at the ends of each span.

    Parameters
    ----------
    Ei : np.array
        Input optical signal field.
    param : optic.utils.parameters object
        Parameters of the optical channel (see
        :func:`optic.models.channels.manakovSSF`).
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
    xp : module, optional
        Array library: numpy (CPU, default) or cupy (GPU).

    Returns
    -------
    Ech : np.array
        Optical field at the output of the spans listed in param.saveSpanN. The
        columns are grouped by span, each one with the modes in the order of Ei.

    """
    fft, ifft = xp.fft.fft, xp.fft.ifft
    phaseRotation = nlinPhaseRotCPU if xp is np else nlinPhaseRot
    toNumpy = np.asarray if xp is np else xp.asnumpy

    Fs = param.Fs
    Lspan = param.Lspan
    prec = param.prec
    saveSpanN = param.saveSpanN

    Nspans = int(np.floor(param.Ltotal / Lspan))

    # channel parameters
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    λ = c_kms / param.Fc
    β2 = -(param.D * λ**2) / (2 * np.pi * c_kms)

    β2 = xp.asarray(β2, dtype=prec)
    γ = xp.asarray(param.gamma, dtype=prec)

    # generate frequency axis
    ω = 2 * np.pi * Fs * xp.fft.fftfreq(len(Ei)).astype(prec)

    Ei_ = xp.asarray(Ei).astype(prec)

    Ech_x = Ei_[:, 0::2].T
    Ech_y = Ei_[:, 1::2].T

    # define static part of the linear operator
    argDispersion = (1j * (β2 / 2) * (ω**2)).astype(prec).reshape(1, -1)

    nModes = Ei_.shape[1]

    if saveSpanN:
        Ech_spans = xp.zeros((Ei_.shape[0], nModes * len(saveSpanN)), dtype=prec)
        indRecSpan = 0

    for spanN in tqdm(range(1, Nspans + 1), disable=not (param.prgsBar)):
        if startSpan is not None:
            Ech_x, Ech_y = startSpan(Ech_x, Ech_y)

        Ex_conv = Ech_x.copy()
        Ey_conv = Ech_y.copy()
        z_current = 0

        # fiber propagation steps
        while z_current < Lspan:
            Pch = Ech_x * xp.conj(Ech_x) + Ech_y * xp.conj(Ech_y)

            phiRot = phaseRotation(Ex_conv, Ey_conv, Pch, γ)

            # the last step is limited by the remaining length of the span
            hz_ = (
                param.maxNlinPhaseRot / float(xp.max(phiRot))
                if param.nlprMethod
                else param.hz
            )
            hz_ = min(hz_, Lspan - z_current)
            z_next = z_current + hz_

            # define the linear operator
            α = stepAttenuation(z_current, z_next)
            linOperator = xp.exp(direction * (-α / 2 + argDispersion) * (hz_ / 2))

            # First linear step (frequency domain)
            Ex_hd = ifft(fft(Ech_x) * linOperator)
            Ey_hd = ifft(fft(Ech_y) * linOperator)

            # Nonlinear step (time domain)
            for nIter in range(param.maxIter):
                rotOperator = xp.exp(direction * 1j * phiRot * hz_)

                Ech_x_fd = Ex_hd * rotOperator
                Ech_y_fd = Ey_hd * rotOperator

                # Second linear step (frequency domain)
                Ech_x_fd = ifft(fft(Ech_x_fd) * linOperator)
                Ech_y_fd = ifft(fft(Ech_y_fd) * linOperator)

                # check convergence of the trapezoidal integration in phiRot
                lim = convergenceCondition(
                    Ech_x_fd, Ech_y_fd, Ex_conv, Ey_conv, xp
                )

                Ex_conv = Ech_x_fd.copy()
                Ey_conv = Ech_y_fd.copy()

                if lim < param.tol:
                    break
                elif nIter == param.maxIter - 1:
                    logg.warning(
                        f"Warning: target SSFM error tolerance was not achieved in {param.maxIter} iterations"
                    )

                phiRot = phaseRotation(Ex_conv, Ey_conv, Pch, γ)

            Ech_x, Ech_y = Ech_x_fd, Ech_y_fd

            if endStep is not None:
                Ech_x, Ech_y = endStep(Ech_x, Ech_y, z_current, z_next, α)

            z_current = z_next  # update propagated distance

        if endSpan is not None:
            Ech_x, Ech_y = endSpan(Ech_x, Ech_y)

        if spanN in saveSpanN:
            # x and y-polarizations are interleaved, as in the input signal
            Ech_span = Ech_spans[:, nModes * indRecSpan : nModes * (indRecSpan + 1)]
            Ech_span[:, 0::2] = Ech_x.T
            Ech_span[:, 1::2] = Ech_y.T
            indRecSpan += 1

    if saveSpanN:
        return toNumpy(Ech_spans)

    Ech = Ei.copy()
    Ech[:, 0::2] = toNumpy(Ech_x).T
    Ech[:, 1::2] = toNumpy(Ech_y).T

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
    return ((8 / 9) * γ * (Pch + Ex * Ex.conj() + Ey * Ey.conj()) / 2).real


# compiled version for NumPy arrays
nlinPhaseRotCPU = njit(nlinPhaseRot)


def convergenceCondition(Ex_fd, Ey_fd, Ex_conv, Ey_conv, xp=np):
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
    xp : module, optional
        Array library: numpy (default) or cupy.

    Returns
    -------
    scalar
        squared root of the MSE normalized by the power of the fields.

    """
    norm = xp.linalg.norm

    return xp.sqrt(norm(Ex_fd - Ex_conv) ** 2 + norm(Ey_fd - Ey_conv) ** 2) / xp.sqrt(
        norm(Ex_conv) ** 2 + norm(Ey_conv) ** 2
    )


def backpropagateManakov(Ei, param, xp=np):
    """
    Invert the propagation over the link, without noise, for digital backpropagation.

    Parameters
    ----------
    Ei : np.array
        Received optical signal field.
    param : optic.utils.parameters object
        Parameters of the optical channel (see
        :func:`optic.dsp.equalization.manakovDBP`).
    xp : module, optional
        Array library: numpy (CPU, default) or cupy (GPU).

    Returns
    -------
    Ech : np.array
        Optical field after backward propagation.

    """
    setDefaultParameters(param)

    α = param.alpha / (10 * np.log10(np.exp(1)))  # [1/km]

    def undoAmplification(Ex, Ey):
        """Remove the gain of the amplifier, assumed equal to the fiber loss."""
        gain = np.exp(-α / 2 * param.Lspan) if param.amp in {"edfa", "ideal"} else 1

        return Ex * gain, Ey * gain

    return propagateManakov(
        Ei,
        param,
        stepAttenuation=lambda zCurrent, zNext: α,
        startSpan=undoAmplification,
        direction=-1,
        xp=xp,
    )
