"""
=======================================================================
Models for Raman distributed amplification (:mod:`optic.models.raman`)
=======================================================================

.. autosummary::
   :toctree: generated/

   pumpPowerProfile     -- Calculate the pump power profile along a fiber span.
   ramanPowerProfile    -- Calculate the signal and ASE noise power profiles along a span with distributed Raman amplification.
   calcRamanPumpPower   -- Calculate the pump power required to achieve a given Raman gain.
   calcStepAttenuation  -- Calculate the net attenuation between two points of the fiber.
   calcStepNoise        -- Calculate the noise power to be added between two points of the fiber.
   ramanStepAttenuation -- Net attenuation coefficient of a step of the split-step Fourier method.

"""

import copy

import numpy as np
from numba import njit
from scipy import constants as const  # Import physical constants
from scipy.integrate import trapezoid

from optic.utils import dBm2W, lin2dB, parameters


def pumpPowerProfile(z, dz, totalPumpPower, alphaPump, L, bfRatio):
    r"""
    Calculate the pump power profile along a fiber span.

    Parameters
    ----------
    z : float
        Position up to which the profile is calculated [km].
    dz : float
        Step size for discretizing the fiber length [km].
    totalPumpPower : float
        Total pump power [W].
    alphaPump : float
        Pump attenuation coefficient [1/km].
    L : float
        Fiber length [km].
    bfRatio : float
        Ratio of backward pump power to total pump power (0 <= ratio <= 1).

    Returns
    -------
    Pz : np.array
        Pump power profile along the fiber [W].

    Notes
    -----
    The depletion of the pump by the signal is neglected, so that the pump is only
    attenuated by the fiber. A fraction :math:`\rho` of the total power :math:`P_0` is
    launched at the end of the span (:math:`z = L`) and propagates backward, while the
    remaining power is launched at :math:`z = 0` and propagates forward. Hence,

    .. math::
        P_p(z) = P_0\left[\rho\,e^{-\alpha_p(L-z)} + (1-\rho)\,e^{-\alpha_p z}\right], \tag{1}

    where :math:`\alpha_p` is the attenuation coefficient at the pump wavelength.

    References
    ----------
    [1] C. Headley e G. P. Agrawal, Raman Amplification in Fiber Optical Communication Systems. Academic Press, 2005.
    """
    x = np.arange(0, z + dz, dz)
    return totalPumpPower * (
        bfRatio * np.exp(-alphaPump * (L - x))
        + (1 - bfRatio) * np.exp(-alphaPump * x)
    )


def ramanPowerProfile(param):
    r"""
    Calculate the signal and ASE noise power profiles along a span with distributed Raman amplification.

    Parameters
    ----------
    param : optic.utils.parameters object
        Physical/simulation parameters of the fiber and of the pumps.

        - param.L : fiber length [km][default: 80 km]
        - param.alphaSignal : signal attenuation parameter [dB/km][default: 0.2 dB/km]
        - param.alphaPump : pump attenuation parameter [dB/km][default: 0.3 dB/km]
        - param.gr : Raman gain efficiency [1/W/km][default: 0.6 1/W/km]
        - param.totalPumpPower : total pump power [dBm][default: 23.28 dBm]
        - param.Pin : signal power at the input of the span [dBm][default: 8 dBm]
        - param.step : step-size for discretizing the fiber length [km][default: 0.1 km]
        - param.config : pumping configuration ['backward', 'forward', 'bidirectional'][default: 'backward']
        - param.ratio : ratio of backward to total pump power, if config = 'bidirectional' [default: 0.5]
        - param.ramanShift : frequency shift between the pump and the signal [Hz][default: 13.2e12 Hz]
        - param.T : temperature of the fiber [K][default: 300 K]
        - param.Fc : carrier frequency of the signal [Hz][default: 193.1e12 Hz]

    Returns
    -------
    Pz_dBm : np.array
        Signal power profile along the fiber [dBm].
    Nase : np.array
        Power spectral density of the ASE noise along the fiber, per polarization [W/Hz].
    z : np.array
        Positions along the fiber [km].

    Notes
    -----
    In the undepleted pump approximation, the pump power :math:`P_p(z)` is given by
    :func:`pumpPowerProfile`, and the signal power :math:`P_s` evolves along the fiber
    as

    .. math::
        \frac{dP_s}{dz} = \left[g_R P_p(z) - \alpha_s\right]P_s, \tag{1}

    where :math:`g_R` is the Raman gain efficiency of the fiber and :math:`\alpha_s` is
    the attenuation coefficient at the signal wavelength. The solution of Eq. (1) is
    :math:`P_s(z) = G(z)P_s(0)`, with the net gain

    .. math::
        G(z) = \exp\left(\int_0^z \left[g_R P_p(z') - \alpha_s\right]dz'\right). \tag{2}

    The spontaneous Raman scattering, amplified along the fiber, generates the amplified
    spontaneous emission (ASE) noise, whose power spectral density in each polarization is

    .. math::
        N_{ASE}(z) = n_{sp}\,h\nu\,g_R\,G(z)\int_0^z \frac{P_p(z')}{G(z')}dz', \tag{3}

    where :math:`h\nu` is the energy of the signal photons and :math:`n_{sp}` is the
    spontaneous scattering factor, which depends on the thermal population of phonons,

    .. math::
        n_{sp} = \frac{1}{1 - \exp\left(-h\Omega_R/k_BT\right)}, \tag{4}

    with :math:`\Omega_R` the frequency shift between the pump and the signal (in Hz),
    :math:`k_B` the Boltzmann constant and :math:`T` the temperature. At room
    temperature and for :math:`\Omega_R = 13.2` THz, :math:`n_{sp} \approx 1.14`. The
    integrals are calculated numerically with the trapezoidal rule. Equations (1), (3)
    and (4) correspond to Eqs. (2.1.14), (2.2.5) and (2.1.24) of [1]. Double Rayleigh
    scattering is not considered.

    References
    ----------
    [1] C. Headley e G. P. Agrawal, Raman Amplification in Fiber Optical Communication Systems. Academic Press, 2005.

    [2] J. Bromage, “Raman Amplification for Fiber Communications Systems”, Journal of Lightwave Technology, vol. 22, nº 1, p. 79–93, jan. 2004, doi: 10.1109/JLT.2003.822828.
    """
    L = getattr(param, "L", 80)
    alphaSignal = getattr(param, "alphaSignal", 0.2)
    alphaPump = getattr(param, "alphaPump", 0.3)
    gr = getattr(param, "gr", 0.6)
    totalPumpPower = getattr(param, "totalPumpPower", 23.2822355)
    Pin = getattr(param, "Pin", 8)
    step = getattr(param, "step", 0.1)
    config = getattr(param, "config", "backward")
    ratio = getattr(param, "ratio", 0.5)
    ramanShift = getattr(param, "ramanShift", 13.2e12)
    T = getattr(param, "T", 300)
    Fc = getattr(param, "Fc", 193.1e12)

    # Convert input powers from dBm to linear scale (W)
    totalPumpPower = dBm2W(totalPumpPower)
    Pin = dBm2W(Pin)

    # Convert attenuation from dB/km to linear scale
    alphaPump = alphaPump / (10 * np.log10(np.exp(1)))
    alphaSignal = alphaSignal / (10 * np.log10(np.exp(1)))

    # Discretize the fiber length
    z = np.arange(0, L + step, step)

    if config == "backward":  # backward pumping
        ratio = 1
    elif config == "forward":  # forward pumping
        ratio = 0
    elif config == "bidirectional":  # bidirectional pumping
        pass

    # Calculate pump power profile along the fiber
    intPump = np.ones(len(z))
    Gz = np.zeros(len(z))
    Pp = np.zeros(len(z))
    Nase = np.zeros(len(z))

    # Calculate nsp parameter  ([1] Eq. (2.1.24))
    nsp = 1 / (1 - np.exp(-(const.h * ramanShift) / (const.k * T)))

    for i in range(len(z)):
        pump = pumpPowerProfile(
            z[i], step / 100, totalPumpPower, alphaPump, L, ratio
        )  # Calculate pump power from 0 to z[i]
        Pp[i] = pump[-1]
        intPump[i] = trapezoid(
            pump, dx=step / 100
        )  # Integrate pump power from 0 to z[i]

        Gz[i] = np.exp(
            trapezoid(gr * pump - alphaSignal, dx=step / 100)
        )  # Integrate gain from 0 to z[i]

        # Calculate ASE noise power  ([1] Eq. (2.2.5))
        Nase[i] = (
            nsp
            * const.h
            * Fc
            * gr
            * Gz[i]
            * trapezoid(Pp[: i + 1] / Gz[: i + 1], dx=step)
        )

    # Compute signal power profile along the fiber ([1] Eq. (2.1.14))
    Pz = Pin * np.exp(gr * intPump - alphaSignal * z)  # Calculate signal power profile

    Pz_dBm = lin2dB(Pz / 1e-3)  # Convert signal power to dBm

    return Pz_dBm, Nase, z


def calcRamanPumpPower(gain, paramRaman, maxPump=30):
    r"""
    Calculate the pump power required to achieve a given Raman gain.

    Parameters
    ----------
    gain : float
        On-off Raman gain [dB].
    paramRaman : optic.utils.parameters object
        Physical/simulation parameters of the fiber and of the pumps, as described in
        :func:`ramanPowerProfile`. The attributes ``L`` and ``alphaSignal`` are required,
        and ``totalPumpPower`` is ignored. The object is not modified.
    maxPump : float, optional
        Maximum pump power [dBm]. [default: 30 dBm]

    Returns
    -------
    pumpPower : float
        Pump power required to achieve the given Raman gain [dBm].

    Notes
    -----
    The on-off gain is the ratio between the signal powers at the end of the span with
    the pumps turned on and off. In the undepleted pump approximation,

    .. math::
        G_{on/off} = \frac{P_s(L)}{P_s(0)\,e^{-\alpha_s L}}
        = \exp\left(g_R P_0 L_{eff}\right), \qquad
        L_{eff} = \frac{1 - e^{-\alpha_p L}}{\alpha_p}, \tag{1}

    where :math:`P_0` is the total pump power, :math:`g_R` is the Raman gain efficiency
    and :math:`\alpha_p` is the attenuation coefficient at the pump wavelength. The gain
    is calculated with :func:`ramanPowerProfile` for pump powers from 0 dBm to
    `maxPump`, in steps of 0.1 dB, and the required power is obtained by linear
    interpolation. Gains out of the range covered by these powers result in the
    closest limit of the range.

    References
    ----------
    [1] C. Headley e G. P. Agrawal, Raman Amplification in Fiber Optical Communication Systems. Academic Press, 2005.
    """
    paramRaman = copy.copy(paramRaman)  # keep the input object unchanged

    Pp = np.arange(0, maxPump, 0.1)
    gainValues = np.zeros(len(Pp))

    for ind, pump in enumerate(Pp):
        paramRaman.totalPumpPower = pump
        Pz, _, _ = ramanPowerProfile(paramRaman)
        gainValues[ind] = Pz[-1] - (Pz[0] - paramRaman.alphaSignal * paramRaman.L)

    pumpPower = np.interp(gain, gainValues, Pp)

    return pumpPower


@njit(cache=True)
def calcStepAttenuation(zNext, zCurrent, zValues, Pz_dBm):
    r"""
    Calculate the net attenuation between two points of the fiber.

    Parameters
    ----------
    zNext : float
        Position of the end of the step [km].
    zCurrent : float
        Position of the beginning of the step [km].
    zValues : np.array
        Positions where the power profile is known [km].
    Pz_dBm : np.array
        Signal power profile along the fiber [dBm].

    Returns
    -------
    deltaAlpha : float
        Net attenuation between zCurrent and zNext [dB/km].

    Notes
    -----
    The fiber loss and the distributed Raman gain are represented in each step of the
    split-step Fourier method by an equivalent attenuation parameter,

    .. math::
        \alpha_{step} = -\frac{P_{dBm}(z_{next}) - P_{dBm}(z_{current})}
        {z_{next} - z_{current}}, \tag{1}

    which is negative if the signal is amplified in the step. The power profile (see
    :func:`ramanPowerProfile`) is linearly interpolated at both positions.
    """
    pNext = np.interp(zNext, zValues, Pz_dBm)
    pCurrent = np.interp(zCurrent, zValues, Pz_dBm)

    return -(pNext - pCurrent) / (zNext - zCurrent)


def ramanStepAttenuation(zCurrent, zNext, zValues, Pz_dBm):
    """
    Net attenuation coefficient of a step of the split-step Fourier method, in 1/km.

    Parameters
    ----------
    zCurrent : float
        Position of the beginning of the step [km].
    zNext : float
        Position of the end of the step [km].
    zValues : np.array
        Positions where the power profile is known [km].
    Pz_dBm : np.array
        Signal power profile along the fiber [dBm].

    Returns
    -------
    float
        Fiber loss minus Raman gain in the step [1/km], i.e. the result of
        :func:`calcStepAttenuation` converted from dB/km.
    """
    return calcStepAttenuation(zNext, zCurrent, zValues, Pz_dBm) / (
        10 * np.log10(np.exp(1))
    )


@njit(cache=True)
def calcStepNoise(zNext, zCurrent, zValues, Nase, alphaStep):
    r"""
    Calculate the noise power to be added between two points of the fiber.

    Parameters
    ----------
    zNext : float
        Position of the end of the step [km].
    zCurrent : float
        Position of the beginning of the step [km].
    zValues : np.array
        Positions where the noise profile is known [km].
    Nase : np.array
        Power spectral density of the ASE noise along the fiber [W/Hz].
    alphaStep : float
        Net attenuation coefficient of the step [1/km], i.e. fiber loss minus Raman
        gain. It is negative if the signal is amplified in the step.

    Returns
    -------
    deltaNase : float
        Noise power spectral density to be added between zCurrent and zNext [W/Hz].

    Notes
    -----
    The noise already present at the beginning of the step experiences the same net gain
    as the signal. Therefore, only the difference with respect to the noise profile
    :math:`N_{ASE}(z)` given by :func:`ramanPowerProfile` is added at the end of the
    step,

    .. math::
        \Delta N_{ASE} = N_{ASE}(z_{next}) - N_{ASE}(z_{current})\,
        e^{-\alpha_{step}(z_{next} - z_{current})}, \tag{1}

    where negative values, which may result from the interpolation of the profile, are
    replaced by zero.
    """
    step = zNext - zCurrent
    nNext = np.interp(zNext, zValues, Nase)
    nCurrent = np.interp(zCurrent, zValues, Nase)

    deltaNase = nNext - nCurrent * np.exp(-alphaStep * step)

    # avoid negative values due to the interpolation of the noise profile
    return max(deltaNase, 0.0)
