"""
====================================================================================
Functions adapted to run with GPU (CuPy) processing (:mod:`optic.models.modelsGPU`)
====================================================================================

.. autosummary::
   :toctree: generated/

   ssfm                 -- Nonlinear fiber optic channel model based on the NLSE equation [GPU].
   manakovSSF           -- Nonlinear fiber optic channel model based on the Manakov equation [GPU].
   manakovSSFwRaman     -- Manakov model with distributed Raman + EDFA amplification [GPU].
   manakovDBP           -- Manakov SSF digital backpropagation [GPU].
   edfa                 -- Simple EDFA model (gain + AWGN noise) [GPU].
   ramanASEnoise        -- Add Raman ASE noise to the signal [GPU].
   gaussianComplexNoise -- Generate complex circular Gaussian noise [GPU].
   setPowerforParSSFM   -- Set the power of the channels to be propagated in parallel by the SSFM.
"""

"""Functions from models.py adapted to run with GPU (CuPy) processing."""
import logging as logg
from functools import partial

import cupy as cp
import numpy as np
import scipy.constants as const
from cupy.fft import fft, fftfreq, ifft
from cupy.random import normal
from tqdm.auto import tqdm

from optic.dsp.core import signalPower
from optic.models.manakovCore import (
    amplifierParameters,
    backpropagateManakov,
    constantAttenuation,
    lumpedAmplification,
    propagateManakov,
    setDefaultParameters,
)
from optic.models.raman import (
    calcRamanPumpPower,
    calcStepNoise,
    ramanPowerProfile,
    ramanStepAttenuation,
)
from optic.utils import parameters


def gaussianComplexNoise(shapeOut, sigma2=1.0, seed=None):
    r"""
    Generate complex circular Gaussian noise.

    Parameters
    ----------
    shapeOut : tuple of int
        Shape of np.array to be generated.
    sigma2 : float, optional
        Variance of the noise (default is 1).
    seed : int, optional
        Seed for the random number generator (default is None).

    Returns
    -------
    noise : np.array
        Generated complex circular Gaussian noise.

    Notes
    -----
    The real and imaginary parts are independent zero-mean Gaussian variables with variance
    :math:`\sigma^2/2`, such that :math:`\mathbb{E}\left[|n|^2\right] = \sigma^2`.
    """
    if seed is not None:
        cp.random.seed(seed)

    return normal(0, np.sqrt(sigma2 / 2), shapeOut) + 1j * normal(
        0, np.sqrt(sigma2 / 2), shapeOut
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
    This is the graphics processing unit (GPU) implementation, with CuPy, of the erbium-doped
    fiber amplifier (EDFA) model, :math:`E_{out}(t) = \sqrt{G}\,E_{in}(t) + n(t)`, where
    :math:`n(t)` is the amplified spontaneous emission noise. See
    :func:`optic.models.devices.edfa` for the expressions of the noise power as a function of
    the gain and the noise figure.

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
    noisePower = N_ase * Fs

    noise = gaussianComplexNoise(Ei.shape, noisePower, seed)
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
        - param.amp : 'edfa', 'ideal', or None. [default:'edfa']
        - param.NF : edfa noise figure [dB] [default: 4.5 dB]
        - param.seed : seed for the random number generator [default: None].
        - param.prgsBar : display progress bar? boolean variable [default:True]
        - param.saveSpanN : specify the span indexes to be outputted [default: last span]
        - param.returnParameters : bool, return channel parameters [default: False]

    Returns
    -------
    Ech : np.array
        Optical signal after nonlinear propagation.
    param : optic.utils.parameters object
        Object with physical/simulation parameters used in the split-step alg.

    Notes
    -----
    This is the graphics processing unit (GPU) implementation, with CuPy, of the split-step
    Fourier solution of the nonlinear Schrödinger equation,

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
    param.saveSpanN = getattr(param, "saveSpanN", None)  # None: only the last span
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
    returnParameters = param.returnParameters

    # number of spans (the tolerance avoids the loss of a span due to rounding errors)
    Nspans = int(np.floor(Ltotal / Lspan + 1e-9))

    # spans whose output is returned. The last span is not stored in param, which may be used again with another distance
    saveSpanN = [Nspans] if param.saveSpanN is None else param.saveSpanN

    Nsteps = int(np.floor(Lspan / hz))

    # channel parameters
    c_kms = const.c / 1e3  # speed of light (vacuum) in km/s
    wavelength = c_kms / Fc
    alphaLin = alpha / (10 * np.log10(np.exp(1)))
    beta2 = -(D * wavelength**2) / (2 * np.pi * c_kms)

    # edfa parameters
    paramAmp = parameters()
    paramAmp.G = alpha * Lspan
    paramAmp.NF = NF
    paramAmp.Fc = Fc
    paramAmp.Fs = Fs
    paramAmp.prec = prec
    paramAmp.seed = seed

    c_kms = cp.asarray(c_kms, dtype=prec)  # speed of light (vacuum) in km/s
    wavelength = cp.asarray(wavelength, dtype=prec)
    alphaLin = cp.asarray(alphaLin, dtype=prec)
    beta2 = cp.asarray(beta2, dtype=prec)
    gamma = cp.asarray(gamma, dtype=prec)
    hz = cp.asarray(hz, dtype=prec)
    Ltotal = cp.asarray(Ltotal, dtype=prec)

    # generate frequency axis
    Nfft = len(Ei)
    omega = 2 * np.pi * Fs * fftfreq(Nfft).astype(prec)

    Ei_ = cp.asarray(Ei).astype(prec)

    Ech = Ei_.reshape(
        len(Ei),
    )
    # define linear operator
    linOperator = cp.array(
        cp.exp(-(alphaLin / 2) * (hz / 2) + 1j * (beta2 / 2) * (omega**2) * (hz / 2))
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
            Ech = Ech * cp.exp(1j * gamma * (Ech * cp.conj(Ech)) * hz)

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
            Ech = Ech * cp.exp(alphaLin / 2 * Nsteps * hz)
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
        - param.amp : 'edfa', 'ideal', or None. [default:'edfa']
        - param.edfaGain : edfa gain [dB] [default: None, i.e. alpha*Lspan + extraLoss]
        - param.NF : edfa noise figure [dB] [default: 4.5 dB]
        - param.extraLoss : extra loss per span, half before and half after the amplifier [dB] [default: 0 dB]
        - param.maxIter : max number of iter. in the trap. integration [default: 10]
        - param.tol : convergence tol. of the trap. integration.[default: 1e-5]
        - param.nlprMethod : adap step-size based on nonl. phase rot. [default: True]
        - param.maxNlinPhaseRot : max nonl. phase rot. tolerance [rad][default: 2e-2]
        - param.seed : seed for the random number generator [default: None]
        - param.prgsBar : display progress bar? boolean variable [default:True]
        - param.saveSpanN : specify the span indexes to be outputted [default: last span]
        - param.returnParameters : bool, return channel parameters [default: False]

    Returns
    -------
    Ech : np.array
        Optical signal after nonlinear propagation.
    param : optic.utils.parameters object
        Object with physical/simulation parameters used in the split-step alg.

    Notes
    -----
    This is the graphics processing unit (GPU) implementation, with CuPy, of the split-step
    Fourier solution of the Manakov equations,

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

    alpha = param.alpha / (10 * np.log10(np.exp(1)))  # [1/km]

    # gain required to compensate the losses of the span
    netLoss = param.alpha * param.Lspan + param.extraLoss
    paramAmp = amplifierParameters(param, netLoss)

    # the generator is seeded only once, so that the noise added to each
    # polarization and span is independent
    if param.seed is not None:
        cp.random.seed(param.seed)

    amplifier = partial(edfa, param=paramAmp)

    logg.info("Running Manakov SSF model on GPU...")
    Ech = propagateManakov(
        Ei,
        param,
        stepAttenuation=partial(constantAttenuation, alpha=alpha),
        endSpan=partial(lumpedAmplification, param=param, amplifier=amplifier),
        xp=cp,
    )

    return (Ech, param) if param.returnParameters else Ech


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
        - param.amp : 'edfa', 'ideal', or None. [default:'edfa']
        - param.maxIter : max number of iter. in the trap. integration [default: 10]
        - param.tol : convergence tol. of the trap. integration.[default: 1e-5]
        - param.nlprMethod : adap step-size based on nonl. phase rot. [default: True]
        - param.maxNlinPhaseRot : max nonl. phase rot. tolerance [rad][default: 2e-2]
        - param.prgsBar : display progress bar? boolean variable [default:True]
        - param.saveSpanN : specify the span indexes to be outputted [default: last span]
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
    over the same spans. This is the graphics processing unit (GPU) implementation, with CuPy.

    References
    ----------
    [1] E. Ip e J. M. Kahn, “Compensation of dispersion and nonlinear impairments using digital backpropagation”, Journal of Lightwave Technology, vol. 26, nº 20, p. 3416–3425, 2008, doi: 10.1109/JLT.2008.927791.

    [2] E. Ip, “Nonlinear compensation using backpropagation for polarization-multiplexed transmission”, Journal of Lightwave Technology, vol. 28, nº 6, p. 939–951, mar. 2010, doi: 10.1109/JLT.2010.2040135.
    """
    Ech = backpropagateManakov(Ei, param, xp=cp)

    return (Ech, param) if param.returnParameters else Ech


def setPowerforParSSFM(sig, powers):
    r"""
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
        channel. The input is modified in place.

    Notes
    -----
    The two polarizations :math:`E_{k,x}` and :math:`E_{k,y}` of the :math:`k`-th channel are
    scaled to have the same average power, given by half of the power :math:`P_k` of the
    channel,

    .. math::
        E_{k,i} \leftarrow \sqrt{\frac{P_k/2}{\langle|E_{k,i}|^2\rangle}}\,E_{k,i},
        \qquad i \in \{x, y\}. \tag{1}
    """
    powersLin = 10 ** (powers / 10) * 1e-3
    powersLin = powersLin.repeat(2) / 2

    for i in np.arange(0, sig.shape[1], 2):
        for k in range(2):
            sig[:, i + k] = (
                np.sqrt(powersLin[i] / signalPower(sig[:, i + k])) * sig[:, i + k]
            )
            print(
                "power mode %d: %.2f dBm"
                % (i + k, 10 * np.log10(signalPower(sig[:, i + k]) / 1e-3))
            )
    return sig


def manakovSSFwRaman(Ei, param):
    r"""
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
        - param.prgsBar : display progress bar? boolean variable [default:True]
        - param.saveSpanN : specify the span indexes to be outputted [default: last span]
        - param.returnParameters : bool, return channel parameters [default: False]

    Returns
    -------
    Ech : np.array
        Optical signal after nonlinear propagation.
    param : optic.utils.parameters object
        Object with physical/simulation parameters used in the split-step alg.

    Notes
    -----
    The Manakov equations (see :func:`optic.models.channels.manakovSSF`) are solved with a
    symmetric split-step Fourier method, in which the attenuation coefficient depends on
    the position along the span,

    .. math::
        \frac{\partial A_{x,y}}{\partial z} = -\frac{\alpha - g_RP_p(z)}{2}A_{x,y}
        - j\frac{\beta_2}{2}\frac{\partial^2 A_{x,y}}{\partial t^2}
        + j\frac{8}{9}\gamma\left(|A_x|^2 + |A_y|^2\right)A_{x,y} + n_{x,y}, \tag{1}

    where :math:`g_R` is the Raman gain efficiency, :math:`P_p(z)` is the pump power profile
    and :math:`n_{x,y}` is the amplified spontaneous emission (ASE) noise generated by the
    distributed amplification.

    The model is applied as follows:

    1. The pump power that results in the on-off gain ``ramanGain`` is calculated with
       :func:`optic.models.raman.calcRamanPumpPower`, and the profiles of the signal power
       and of the ASE noise along the span with
       :func:`optic.models.raman.ramanPowerProfile`. Pump depletion is neglected, hence
       the profiles are the same for all the spans and do not depend on the signal power.
    2. In each step, the net attenuation is obtained from the signal power profile (see
       :func:`optic.models.raman.calcStepAttenuation`), and the noise generated along the
       step is added at its end (see :func:`optic.models.raman.calcStepNoise` and
       :func:`ramanASEnoise`).
    3. At the end of each span, an erbium-doped fiber amplifier (EDFA) (or an ideal amplifier,
       or none, according to ``amp``) provides the lumped gain. By default, the gain of the EDFA
       compensates the part of the span loss that is not compensated by the Raman gain,

    .. math::
        G_{EDFA}^{dB} = \alpha_{dB} L_{span} + A_{extra} - G_{on/off}. \tag{2}

    References
    ----------
    [1] D. Marcuse, C. R. Menyuk, e P. K. A. Wai, “Application of the Manakov-PMD equation to studies of signal propagation in optical fibers with randomly varying birefringence”, Journal of Lightwave Technology, vol. 15, nº 9, p. 1735–1745, 1997, doi: 10.1109/50.622902.

    [2] P. Serena, C. Lasagni, S. Musetti, e A. Bononi, “On Numerical Simulations of Ultra-Wideband Long-Haul Optical Communication Systems”, Journal of Lightwave Technology, vol. 38, nº 5, p. 1019–1031, 2020, doi: 10.1109/JLT.2019.2938580.

    [3] O. V. Sinkin, R. Holzlöhner, J. Zweck, e C. R. Menyuk, “Optimization of the split-step Fourier method in modeling optical-fiber communications systems”, Journal of Lightwave Technology, vol. 21, nº 1, p. 61–68, jan. 2003, doi: 10.1109/JLT.2003.808628.

    [4] C. Headley e G. P. Agrawal, Raman Amplification in Fiber Optical Communication Systems. Academic Press, 2005.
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
    paramRaman.Fc = param.Fc
    paramRaman.alphaSignal = param.alpha
    paramRaman.alphaPump = param.alphaPump
    paramRaman.gr = param.ramanGr
    paramRaman.step = param.ramanStep
    paramRaman.config = param.ramanConfig
    paramRaman.ratio = param.ramanRatio
    paramRaman.totalPumpPower = calcRamanPumpPower(param.ramanGain, paramRaman)

    Pz, Nase, zSpan = ramanPowerProfile(paramRaman)

    amplifier = partial(edfa, param=paramAmp)

    logg.info("Running Manakov SSF model with Raman amplification on GPU...")
    Ech = propagateManakov(
        Ei,
        param,
        stepAttenuation=partial(ramanStepAttenuation, zValues=zSpan, Pz_dBm=Pz),
        endStep=partial(_addStepRamanNoise, zValues=zSpan, Nase=Nase, param=param),
        endSpan=partial(lumpedAmplification, param=param, amplifier=amplifier),
        xp=cp,
    )

    return (Ech, param) if param.returnParameters else Ech


def _addStepRamanNoise(Ex, Ey, zCurrent, zNext, alpha, zValues, Nase, param):
    """
    Add the Raman ASE noise generated in a step of the split-step Fourier method.

    Parameters
    ----------
    Ex : cp.array
        Field of x-polarization at the end of the step.
    Ey : cp.array
        Field of y-polarization at the end of the step.
    zCurrent : float
        Position of the beginning of the step [km].
    zNext : float
        Position of the end of the step [km].
    alpha : float
        Net attenuation coefficient of the step [1/km].
    zValues : np.array
        Positions where the noise profile is known [km].
    Nase : np.array
        Power spectral density of the ASE noise along the fiber [W/Hz].
    param : optic.utils.parameters object
        Parameters of the optical channel.

    Returns
    -------
    tuple of cp.array
        Fields of x and y-polarizations with the noise of the step, given by
        :func:`optic.models.raman.calcStepNoise`.
    """
    stepNoise = calcStepNoise(zNext, zCurrent, zValues, Nase, alpha)
    Ex = ramanASEnoise(Ex, stepNoise, param.Fs, prec=param.prec)
    Ey = ramanASEnoise(Ey, stepNoise, param.Fs, prec=param.prec)

    return Ex, Ey


def ramanASEnoise(Ei, N_ase, Fs, seed=None, prec=cp.complex128):
    r"""
    Add Raman ASE noise to the input signal.

    Parameters
    ----------
    Ei : np.array
        Input optical signal field.
    N_ase : real scalar
        Power spectral density of the ASE noise, per polarization [W/Hz].
    Fs : real scalar
        Sampling frequency [Hz].
    seed : int, optional
        Seed for the random number generator. The default is None.
    prec : cp.dtype, optional
        Numerical precision. The default is cp.complex128.

    Returns
    -------
    np.array
        Input optical signal field with Raman ASE noise.

    Notes
    -----
    The noise is a white circularly-symmetric complex Gaussian process, added to the field as

    .. math::
        E_{out}(t) = E_{in}(t) + n(t), \qquad \mathbb{E}\left[|n(t)|^2\right] = N_{ASE}F_s, \tag{1}

    where :math:`N_{ASE}` is the power spectral density of the noise in each polarization
    (see :func:`optic.models.raman.ramanPowerProfile`) and :math:`F_s` is the sampling
    frequency, i.e. the bandwidth of the simulation.

    References
    ----------
    [1] C. Headley e G. P. Agrawal, Raman Amplification in Fiber Optical Communication Systems. Academic Press, 2005.
    """
    noisePower = N_ase * Fs

    noise = gaussianComplexNoise(Ei.shape, noisePower, seed)
    noise = cp.array(noise).astype(prec)

    return Ei + noise
