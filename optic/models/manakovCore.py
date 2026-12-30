"""
=======================================================================
Numerical core of the Manakov models (:mod:`optic.models.manakovCore`)
=======================================================================

.. autosummary::
   :toctree: generated/

   propagateManakov      -- Symmetric split-step Fourier solution of the Manakov equations.
   backpropagateManakov  -- Backward propagation used in digital backpropagation.
   constantAttenuation   -- Attenuation coefficient of the steps of a fiber with uniform loss.
   lumpedAmplification   -- Amplification and extra losses at the end of a span.
   undoAmplification     -- Remove the gain of the amplifier of a span, for backpropagation.
   setDefaultParameters  -- Set the default values of the parameters of the Manakov models.
   amplifierParameters   -- Get the parameters of the EDFA placed at the end of each span.
   nlinPhaseRot          -- Calculate the nonlinear phase-shift per unit length.
   convergenceCondition  -- Calculate the error of the iterative solution of the nonlinear step.
"""

"""Functions shared by the CPU (NumPy) and GPU (CuPy) versions of the Manakov models."""
import logging as logg
from functools import partial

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
        Physical/simulation parameters of the optical channel. The missing attributes
        are added in place, with the default values listed in
        :func:`optic.models.channels.manakovSSF`.

    Returns
    -------
    None
        The object `param` is modified in place.

    Notes
    -----
    The sampling frequency ``param.Fs`` has no default value. If it is not provided, an
    error is logged.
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
    param.saveSpanN = getattr(param, "saveSpanN", None)  # None: only the last span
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

    Notes
    -----
    If ``param.edfaGain`` is None, the gain of the amplifier compensates the net loss of the
    span, which is the sum of the losses of the fiber and of the extra losses, minus the
    distributed Raman gain, if there is any. The noise of the amplifier is described in
    :func:`optic.models.devices.edfa`.
    """
    paramAmp = parameters()
    paramAmp.G = netLoss if param.edfaGain is None else param.edfaGain
    paramAmp.NF = param.NF
    paramAmp.Fc = param.Fc
    paramAmp.Fs = param.Fs
    paramAmp.prec = param.prec

    return paramAmp


def constantAttenuation(zCurrent, zNext, alpha):
    """
    Get the attenuation coefficient of a step in a fiber with uniform loss.

    Parameters
    ----------
    zCurrent : scalar
        Position of the beginning of the step [km], not used.
    zNext : scalar
        Position of the end of the step [km], not used.
    alpha : scalar
        Power attenuation coefficient of the fiber [1/km].

    Returns
    -------
    alpha : scalar
        Power attenuation coefficient of the step [1/km].

    Notes
    -----
    This function is used as the argument `stepAttenuation` of :func:`propagateManakov`, which
    requires a function of the positions of the step because the net attenuation varies along
    the fiber if there is distributed amplification.
    """
    return alpha


def lumpedAmplification(Ex, Ey, param, amplifier):
    r"""
    Apply the lumped amplification and the extra losses at the end of a span.

    Parameters
    ----------
    Ex : np.array
        Field of x-polarization at the end of the fiber.
    Ey : np.array
        Field of y-polarization at the end of the fiber.
    param : optic.utils.parameters object
        Parameters of the optical channel.
    amplifier : callable
        Function E -> E that applies the gain and the ASE noise of the EDFA.

    Returns
    -------
    tuple of np.array
        Fields of x and y-polarizations at the output of the span.

    Notes
    -----
    Half of the extra loss :math:`A_{extra}` (in dB), which represents connectors, splices
    and other components of the link, is placed before the amplifier and half after it.
    The field at the output of the span is

    .. math::
        E_{out} = \sqrt{l}\left(\sqrt{G}\sqrt{l}\,E_{in} + n\right), \qquad
        l = 10^{-A_{extra}/20}, \tag{1}

    where :math:`G` is the power gain and :math:`n` is the amplified spontaneous emission (ASE)
    noise. According to ``param.amp``:

    - 'edfa' : the gain and the noise are given by the function `amplifier`.
    - 'ideal' : the gain compensates the fiber and the extra losses, and :math:`n = 0`.
    - None : there is no amplifier (:math:`G = 1` and :math:`n = 0`).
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


def undoAmplification(Ex, Ey, param):
    r"""
    Remove the gain of the amplifier of a span, assumed equal to the loss of the fiber.

    Parameters
    ----------
    Ex : np.array
        Field of x-polarization at the output of the span.
    Ey : np.array
        Field of y-polarization at the output of the span.
    param : optic.utils.parameters object
        Parameters of the optical channel.

    Returns
    -------
    tuple of np.array
        Fields of x and y-polarizations at the end of the fiber, i.e. multiplied by
        :math:`e^{-\alpha L_{span}/2}` if ``param.amp`` is 'edfa' or 'ideal', and
        unchanged if there is no amplifier.
    """
    alpha = param.alpha / (10 * np.log10(np.exp(1)))  # [1/km]
    gain = np.exp(-alpha / 2 * param.Lspan) if param.amp in {"edfa", "ideal"} else 1

    return Ex * gain, Ey * gain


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
    r"""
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
        Function (Ex, Ey, zCurrent, zNext, alpha) -> (Ex, Ey) applied after each step.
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

    Notes
    -----
    The propagation of the complex envelopes :math:`A_x` and :math:`A_y` of the two
    polarizations is described by the Manakov equations,

    .. math::
        \frac{\partial A_{x,y}}{\partial z} = -\frac{\alpha(z)}{2}A_{x,y}
        - j\frac{\beta_2}{2}\frac{\partial^2 A_{x,y}}{\partial t^2}
        + j\frac{8}{9}\gamma\left(|A_x|^2 + |A_y|^2\right)A_{x,y}, \tag{1}

    where :math:`\alpha(z)` is the net power attenuation coefficient,
    :math:`\beta_2 = -D\lambda^2/(2\pi c)` is the group velocity dispersion parameter and
    :math:`\gamma` is the nonlinear parameter. In a step of length :math:`h`, the linear
    operator is applied in the frequency domain in two halves,

    .. math::
        \tilde{A}(z + h/2, \omega) = \tilde{A}(z, \omega)
        \exp\left[s\left(-\frac{\alpha}{2} + j\frac{\beta_2}{2}\omega^2\right)\frac{h}{2}\right], \tag{2}

    with the nonlinear phase rotation between them,

    .. math::
        A(z, t) \leftarrow A(z, t)\,e^{js\phi_{NL}(t)h}, \qquad
        \phi_{NL}(t) = \frac{8}{9}\gamma\frac{P(z, t) + P(z + h, t)}{2}, \tag{3}

    where :math:`P = |A_x|^2 + |A_y|^2` and :math:`s = \pm 1` is the direction of
    propagation. As :math:`P(z + h, t)` is the result of the step itself, Eqs. (2) and (3)
    are iterated until the relative change of the field (see
    :func:`convergenceCondition`) is below ``param.tol``, or up to ``param.maxIter`` times.

    If ``param.nlprMethod`` is True, the step-size is limited by the maximum nonlinear
    phase rotation,

    .. math::
        h = \frac{\phi_{max}}{\max_t \phi_{NL}(t)}, \tag{4}

    where :math:`\phi_{max}` is ``param.maxNlinPhaseRot``. If there is no nonlinear phase
    rotation (e.g. ``param.gamma = 0``), the propagation is linear and each span is
    calculated in a single step, which is exact. If ``param.nlprMethod`` is False, the step-size is
    ``param.hz``. In both cases, the last step is adjusted to end exactly at the end of
    the span.

    References
    ----------
    [1] D. Marcuse, C. R. Menyuk, e P. K. A. Wai, “Application of the Manakov-PMD equation to studies of signal propagation in optical fibers with randomly varying birefringence”, Journal of Lightwave Technology, vol. 15, nº 9, p. 1735–1745, 1997, doi: 10.1109/50.622902.

    [2] P. Serena, C. Lasagni, S. Musetti, e A. Bononi, “On Numerical Simulations of Ultra-Wideband Long-Haul Optical Communication Systems”, Journal of Lightwave Technology, vol. 38, nº 5, p. 1019–1031, 2020, doi: 10.1109/JLT.2019.2938580.

    [3] O. V. Sinkin, R. Holzlöhner, J. Zweck, e C. R. Menyuk, “Optimization of the split-step Fourier method in modeling optical-fiber communications systems”, Journal of Lightwave Technology, vol. 21, nº 1, p. 61–68, jan. 2003, doi: 10.1109/JLT.2003.808628.
    """
    fft, ifft = xp.fft.fft, xp.fft.ifft
    phaseRotation = nlinPhaseRotCPU if xp is np else nlinPhaseRot
    toNumpy = np.asarray if xp is np else xp.asnumpy

    Fs = param.Fs
    Lspan = param.Lspan
    prec = param.prec

    # number of spans (the tolerance avoids the loss of a span due to rounding errors)
    Nspans = int(np.floor(param.Ltotal / Lspan + 1e-9))

    # spans whose output is returned. The last span is not stored in param, which may be used again with another distance
    saveSpanN = [Nspans] if param.saveSpanN is None else param.saveSpanN

    # channel parameters
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    wavelength = c_kms / param.Fc
    beta2 = -(param.D * wavelength**2) / (2 * np.pi * c_kms)

    beta2 = xp.asarray(beta2, dtype=prec)
    gamma = xp.asarray(param.gamma, dtype=prec)

    # generate frequency axis
    omega = 2 * np.pi * Fs * xp.fft.fftfreq(len(Ei)).astype(prec)

    Ei_ = xp.asarray(Ei).astype(prec)

    Ech_x = Ei_[:, 0::2].T
    Ech_y = Ei_[:, 1::2].T

    # define static part of the linear operator
    argDispersion = (1j * (beta2 / 2) * (omega**2)).astype(prec).reshape(1, -1)

    nModes = Ei_.shape[1]

    if saveSpanN:
        Ech_spans = xp.zeros((Ei_.shape[0], nModes * len(saveSpanN)), dtype=prec)
        indRecSpan = 0

    for spanN in tqdm(range(1, Nspans + 1), disable=not (param.prgsBar)):
        if startSpan is not None:
            Ech_x, Ech_y = startSpan(Ech_x, Ech_y)

        Ex_conv = Ech_x.copy()
        Ey_conv = Ech_y.copy()
        zStart = 0

        # fiber propagation steps
        while zStart < Lspan:
            Pch = Ech_x * xp.conj(Ech_x) + Ech_y * xp.conj(Ech_y)

            phiRot = phaseRotation(Ex_conv, Ey_conv, Pch, gamma)

            if param.nlprMethod:
                # without nonlinear phase rotation, the step-size is not limited
                maxPhiRot = float(xp.max(phiRot))
                hz_ = param.maxNlinPhaseRot / maxPhiRot if maxPhiRot > 0 else Lspan
            else:
                hz_ = param.hz

            # the last step is limited by the remaining length of the span
            hz_ = min(hz_, Lspan - zStart)
            zEnd = zStart + hz_

            # define the linear operator
            alpha = stepAttenuation(zStart, zEnd)
            linOperator = xp.exp(direction * (-alpha / 2 + argDispersion) * (hz_ / 2))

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

                phiRot = phaseRotation(Ex_conv, Ey_conv, Pch, gamma)

            Ech_x, Ech_y = Ech_x_fd, Ech_y_fd

            if endStep is not None:
                Ech_x, Ech_y = endStep(Ech_x, Ech_y, zStart, zEnd, alpha)

            zStart = zEnd  # update propagated distance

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


def nlinPhaseRot(Ex, Ey, Pch, gamma):
    r"""
    Calculate the nonlinear phase-shift per unit length for the Manakov SSFM.

    Parameters
    ----------
    Ex : np.array
        Optical field of x-polarization at the end of the step.
    Ey : np.array
        Optical field of y-polarization at the end of the step.
    Pch : np.array
        Total optical power (both polarizations) at the beginning of the step.
    gamma : real scalar
        Fiber nonlinear parameter [1/W/km].

    Returns
    -------
    np.array
        Nonlinear phase-shift per unit length of each sample of the signal [rad/km].

    Notes
    -----
    The power along the step is approximated with the trapezoidal rule,

    .. math::
        \phi_{NL}(t) = \frac{8}{9}\gamma\,
        \frac{P_{ch}(t) + |E_x(t)|^2 + |E_y(t)|^2}{2}, \tag{1}

    where :math:`P_{ch}` is the power at the beginning of the step, and :math:`E_x` and
    :math:`E_y` are the current estimates of the fields at the end of the step (see
    :func:`propagateManakov`).

    References
    ----------
    [1] D. Marcuse, C. R. Menyuk, e P. K. A. Wai, “Application of the Manakov-PMD equation to studies of signal propagation in optical fibers with randomly varying birefringence”, Journal of Lightwave Technology, vol. 15, nº 9, p. 1735–1745, 1997, doi: 10.1109/50.622902.
    """
    return ((8 / 9) * gamma * (Pch + Ex * Ex.conj() + Ey * Ey.conj()) / 2).real


# compiled version for NumPy arrays
nlinPhaseRotCPU = njit(cache=True)(nlinPhaseRot)


def convergenceCondition(Ex_fd, Ey_fd, Ex_conv, Ey_conv, xp=np):
    r"""
    Calculate the error of the iterative solution of the nonlinear step.

    Parameters
    ----------
    Ex_fd : np.array
        Field of x-polarization at the end of the step, in the current iteration.
    Ey_fd : np.array
        Field of y-polarization at the end of the step, in the current iteration.
    Ex_conv : np.array
        Field of x-polarization at the end of the step, in the previous iteration.
    Ey_conv : np.array
        Field of y-polarization at the end of the step, in the previous iteration.
    xp : module, optional
        Array library: numpy (default) or cupy.

    Returns
    -------
    scalar
        Square root of the MSE normalized by the power of the fields.

    Notes
    -----
    The convergence of the trapezoidal integration of the nonlinear phase is measured by
    the relative change of the fields between two iterations,

    .. math::
        \epsilon = \sqrt{\frac{\left\|E_x^{(i)} - E_x^{(i-1)}\right\|^2
        + \left\|E_y^{(i)} - E_y^{(i-1)}\right\|^2}
        {\left\|E_x^{(i-1)}\right\|^2 + \left\|E_y^{(i-1)}\right\|^2}}. \tag{1}

    In the first iteration, the fields at the beginning of the step are used as the
    previous ones.
    """
    norm = xp.linalg.norm

    return xp.sqrt(norm(Ex_fd - Ex_conv) ** 2 + norm(Ey_fd - Ey_conv) ** 2) / xp.sqrt(
        norm(Ex_conv) ** 2 + norm(Ey_conv) ** 2
    )


def backpropagateManakov(Ei, param, xp=np):
    r"""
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

    Notes
    -----
    The Manakov equations are solved by :func:`propagateManakov` with the signs of the
    attenuation, dispersion and nonlinear parameters inverted, which is equivalent to
    propagating the signal from the receiver to the transmitter. If ``param.amp`` is
    'edfa' or 'ideal', the gain of the amplifier of each span, assumed equal to the loss
    of the fiber, is removed at the beginning of the backward propagation over the span,

    .. math::
        E \leftarrow E\,e^{-\alpha L_{span}/2}. \tag{1}

    The noise of the amplifiers and the parameters ``edfaGain`` and ``extraLoss`` are not
    considered.

    References
    ----------
    [1] E. Ip e J. M. Kahn, “Compensation of dispersion and nonlinear impairments using digital backpropagation”, Journal of Lightwave Technology, vol. 26, nº 20, p. 3416–3425, 2008, doi: 10.1109/JLT.2008.927791.
    """
    setDefaultParameters(param)

    alpha = param.alpha / (10 * np.log10(np.exp(1)))  # [1/km]

    return propagateManakov(
        Ei,
        param,
        stepAttenuation=partial(constantAttenuation, alpha=alpha),
        startSpan=partial(undoAmplification, param=param),
        direction=-1,
        xp=xp,
    )
