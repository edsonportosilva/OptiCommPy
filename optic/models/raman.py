"""
=======================================================================
Models for Raman distributed amplification (:mod:`optic.models.raman`)
=======================================================================

.. autosummary::
   :toctree: generated/

   - pumpPowerProfile: Compute the pump power profile along a fiber span.
   - ramanPowerProfile: Compute the power profile of the signal, the effective attenuation, and the ASE noise power along a fiber span subject to distributed Raman amplification.
   - calcRamanPumpPower: Calculate the required pump power to achieve a given Raman gain.
   - calcEffectiveAttenuation: Calculate the effective attenuation at a given distance x.
   - calcStepAttenuation: Calculate the attenuation between two points in the fiber.
   - calcStepNoise: Calculate the noise power to be added between two points in the fiber.

"""

import numpy as np
from numba import njit
from scipy import constants as const  # Import physical constants
from scipy.integrate import trapezoid

from optic.utils import dBm2W, lin2dB, parameters


def pumpPowerProfile(z, dz, totalPumpPower, alphaPump, L, bf_ratio):
    """
    This function computes the pump power profile along a fiber span.

    Parameters
    ----------
    z : float
        Fiber length (km)
    dz : float
        Step size for discretizing the fiber length (km)
    totalPumpPower : float
        Pump power (dBm)
    alphaPump : float
        Pump attenuation coefficient (dB/km)
    L : float
        Fiber length (km)
    bf_ratio : float
        Ratio of backward pump power to total pump power (0 <= ratio <= 1)

    Returns
    -------
    Pz : numpy array
        Pump power profile along the fiber (dBm)
    """
    x = np.arange(0, z + dz, dz)
    return totalPumpPower * (
        bf_ratio * np.exp(-alphaPump * (L - x))
        + (1 - bf_ratio) * np.exp(-alphaPump * x)
    )


def ramanPowerProfile(param):
    """
    This function computes the power profile of the signal, the effective attenuation,
    and the ASE noise power along a fiber span subject to distributed Raman amplification.

    Parameters
    ----------
    param : parameters
        A parameters object containing the following attributes:
        L : float
            Fiber length (km)
        alphaSignal : float
            Signal attenuation coefficient (dB/km)
        alphaPump : float
            Pump attenuation coefficient (dB/km)
        gr : float
            Raman gain coefficient (1/(Wm))
        totalPumpPower : float
            Pump power (dBm)
        Pin : float
            Signal power (dBm)
        step : float
            Step size for discretizing the fiber length (km)
        config : string
            Pumping configuration ('backward', 'forward', 'bidirectional')
        ratio : float
            Ratio of backward pump power to total pump power (0 <= ratio <= 1)
        T : float
            Temperature (K)
        Fc : float
            Center frequency (Hz)

    Returns
    -------
    Pz_dBm : numpy array
        Signal power profile along the fiber (dBm)
    z : numpy array
        Fiber length (km)
    alpha_eff : numpy array
        Effective attenuation along the fiber (dB/km)
    Nase : float
        ASE noise power (W/Hz)

    References
    ----------
    [1] Clifford Headley and Govind P. Agrawal, Raman Amplification in Fiber Optical Communication Systems, Academic Press, 2005.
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

    if config == "backward":  # backwand pumping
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
    """ "
    This function calculates the required pump power to achieve a given Raman gain.

    Parameters
    ----------
    gain : float
        Raman gain (dB)
    paramRaman : parameters
        A parameters object containing the following attributes:
        L : float
            Fiber length (km)
        alphaSignal : float
            Signal attenuation coefficient (dB/km)
        alphaPump : float
            Pump attenuation coefficient (dB/km)
        gr : float
            Raman gain coefficient (1/(Wm))
        totalPumpPower : float
            Pump power (dBm)
        Pin : float
            Signal power (dBm)
        step : float
            Step size for discretizing the fiber length (km)
        config : string
            Pumping configuration ('backward', 'forward', 'bidirectional')
        ratio : float
            Ratio of backward pump power to total pump power (0 <= ratio <= 1)
        T : float
            Temperature (K)
        Fc : float
            Center frequency (Hz)
    maxPump : float
        Maximum pump power (dBm)

    Returns
    -------
    pumpPower : float
        Required pump power to achieve the given Raman gain
    """
    Pp = np.arange(0, maxPump, 0.1)
    gainValues = np.zeros(len(Pp))

    for ind, pump in enumerate(Pp):
        paramRaman.totalPumpPower = pump
        Pz, _, _ = ramanPowerProfile(paramRaman)
        gainValues[ind] = Pz[-1] - (Pz[0] - paramRaman.alphaSignal * paramRaman.L)

    pumpPower = np.interp(gain, gainValues, Pp)

    return pumpPower


def calcEffectiveAttenuation(zNext, zCurrent, zValues, alpha_eff):
    """
    This function calculates the effective attenuation at a given distance x.

    Parameters
    ----------
    x : float
        Distance (km)
    z : numpy array
        Fiber length (km)
    alpha_eff : numpy array
        Effective attenuation along the fiber (dB/km)

    Returns
    -------
    alphaEff : float
        Effective attenuation at distance x (dB/km)
    """
    return (
        np.interp(zNext, zValues, alpha_eff) + np.interp(zCurrent, zValues, alpha_eff)
    ) / 2


@njit
def calcStepAttenuation(zNext, zCurrent, zValues, Pz_dBm):
    """
    This function calculates the attenuation between two points in the fiber.

    Parameters
    ----------
    zNext : float
        Next distance (km)
    zCurrent : float
        Current distance (km)
    zValues : numpy array
        Fiber length (km)
    Pz_dBm : numpy array
        Signal power profile along the fiber (dBm)

    Returns
    -------
    deltaAlpha : float
        Attenuation between zCurrent and zNext (dB/km)
    """
    pNext = np.interp(zNext, zValues, Pz_dBm)
    pCurrent = np.interp(zCurrent, zValues, Pz_dBm)

    return -(pNext - pCurrent) / (zNext - zCurrent)


@njit
def calcStepNoise(zNext, zCurrent, zValues, Nase, alphaStep):
    """
    This function calculates the noise power to be added between
    two points in the fiber.

    Parameters
    ----------
    zNext : float
        Next distance (km)
    zCurrent : float
        Current distance (km)
    zValues : numpy array
        Fiber length (km)
    Nase : numpy array
        ASE noise power (W/Hz)
    alphaStep : float
        Net attenuation coefficient of the step (1/km), i.e. fiber loss minus
        Raman gain. It is negative if the signal is amplified in the step.

    Returns
    -------
    deltaNase : float
        Noise power to be added between zCurrent and zNext (W/Hz)

    Notes
    -----
    The noise already present at zCurrent experiences the same net gain as the
    signal, so only the remaining noise has to be added at zNext.
    """
    step = zNext - zCurrent
    nNext = np.interp(zNext, zValues, Nase)
    nCurrent = np.interp(zCurrent, zValues, Nase)

    deltaNase = nNext - nCurrent * np.exp(-alphaStep * step)

    # avoid negative values due to the interpolation of the noise profile
    return max(deltaNase, 0.0)
