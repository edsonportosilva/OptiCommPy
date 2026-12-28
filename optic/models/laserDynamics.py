"""
================================================================================
State-space model of semiconductor lasers (:mod:`optic.models.laserDynamics`)
================================================================================

.. autosummary::
   :toctree: generated/

   laserStateSpace      -- Continuous-time state-space model given by the laser rate equations.
   discretizeStateSpace -- Discrete-time equivalent of a linear stochastic state-space model.
   minStableDamping     -- Smallest K factor that gives a stable Euler-Maruyama discretization.
   laserNoiseSpectra    -- Theoretical spectra of the frequency and intensity noise.
   kalmanLaserModel     -- Matrices of the model of the laser used by the EKF.
   carrierNoiseSpectra  -- Spectra of the phase and amplitude noise of a carrier affected by several lasers.
   equivalentLaserModel -- Matrices of the model of a carrier affected by several lasers, used by the EKF.
   covarianceSqrt       -- Square root of a covariance matrix, which can be singular.
   runStateSpace        -- Calculate the states of a discrete-time linear system.
"""

"""Small-signal rate equations shared by the laser model and by the carrier recovery."""
import logging as logg

import numpy as np
from numba import njit
from scipy.linalg import expm, solve_discrete_lyapunov

from optic.utils import parameters


def laserStateSpace(param):
    r"""
    Continuous-time state-space model given by the rate equations of a semiconductor laser.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters of the laser.

        - param.lw : Lorentzian linewidth :math:`\Delta\nu`, which includes the enhancement by :math:`\alpha` [Hz]. [default: 500 kHz]
        - param.alpha : linewidth enhancement factor :math:`\alpha`. If zero, the phase noise is the one of a laser with Lorentzian lineshape. [default: 3]
        - param.fR : relaxation resonance frequency :math:`f_R` [Hz]. [default: 1 GHz]
        - param.K : K factor, which gives the damping of the relaxation oscillations [s]. [default: 0.1 ns]
        - param.fCross : frequency :math:`f_{cross}` below which the low-frequency noise is larger than the one of the Lorentzian linewidth [Hz]. [default: 0 Hz, i.e. no low-frequency noise]
        - param.gammaI : damping rate of the intensity :math:`\Gamma_I` [1/s]. [default: 0]

    Returns
    -------
    F : np.array
        Matrix of the system, with shape (4, 4), or None if a parameter is invalid.
    S : np.array
        Two-sided power spectral densities of the Langevin noise terms, as a diagonal
        matrix with shape (4, 4), or None if a parameter is invalid.

    Notes
    -----
    Small perturbations of a semiconductor laser around its steady state are described by
    the linearized rate equations of the phase :math:`\phi`, of the intensity
    :math:`\rho` and of the carrier concentration :math:`N` (Eq. (3) of [1]):

    .. math::
        :nowrap:

        \begin{equation}
            \begin{aligned}
            \dot{\phi} &= \alpha G_N N + F_\phi \\
            \dot{\rho} &= -\Gamma_I \rho + G_N I_0 N + F_\rho \\
            \dot{N} &= -G\rho - \Gamma_N N + F_N
            \end{aligned} \tag{1}
        \end{equation}

    The spontaneous emission (:math:`F_\phi` and :math:`F_\rho`) perturbs the phase and
    the intensity. The intensity and the carriers exchange energy, which gives the
    relaxation oscillations, and the carriers change the refractive index, which
    converts these oscillations into phase noise. Two measurable quantities define the
    dynamics, the resonance frequency and the K factor (Eqs. (6) and (7) of [1]):

    .. math::
        \omega_R^2 = (2\pi f_R)^2 = \Gamma_I\Gamma_N + G_N G I_0, \qquad
        K f_R^2 = \Gamma_I + \Gamma_N. \tag{2}

    The variables have very different magnitudes, and have to be normalized. Here,
    :math:`\rho` is the relative perturbation of the field amplitude, and :math:`N` is
    scaled such that :math:`G_N = G_N I_0 = \omega_R`, so that both have similar
    amplitudes. With the angular frequency :math:`\Omega`, which models the
    low-frequency noise as a random walk, the state :math:`\mathbf{x} = [\Omega, \phi, \rho,
    N]^T` follows

    .. math::
        :nowrap:

        \begin{equation}
            \dot{\mathbf{x}} = \underbrace{\begin{bmatrix}
            0 & 0 & 0 & 0 \\
            1 & 0 & 0 & \alpha\omega_R \\
            0 & 0 & -\Gamma_I & \omega_R \\
            0 & 0 & -G & -\Gamma_N \end{bmatrix}}_{\mathbf{F}} \mathbf{x} + \mathbf{w}(t),
            \qquad G = \frac{\omega_R^2 - \Gamma_I\Gamma_N}{\omega_R}. \tag{3}
        \end{equation}

    The spontaneous emission is a circular complex noise added to the field. It has,
    therefore, the same power in quadrature (:math:`F_\phi`) and in phase
    (:math:`F_\rho`) with the field. The spectral densities of the noise terms are

    .. math::
        S_\phi = S_\rho = 2\pi\Delta\nu_{ST}, \qquad S_N = 0, \qquad
        S_\Omega = (2\pi)^3\Delta\nu f_{cross}^2, \tag{4}

    where the Schawlow-Townes linewidth, :math:`\Delta\nu_{ST}`, is the part of the
    linewidth due to :math:`F_\phi` only:

    .. math::
        \Delta\nu = \Delta\nu_{ST}\left[1 + \left(\alpha G/\omega_R\right)^2\right]
        \approx \Delta\nu_{ST}\left(1 + \alpha^2\right). \tag{5}

    The noise of the carriers, :math:`F_N`, is neglected, as in Eq. (13) of [1].

    References
    ----------
    [1] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.

    [2] C. Henry, "Phase noise in semiconductor lasers," Journal of Lightwave Technology, vol. 4, no. 3, pp. 298-311, 1986, doi: 10.1109/JLT.1986.1074721.
    """
    # check input parameters
    lw = getattr(param, "lw", 500e3)
    alpha = getattr(param, "alpha", 3)
    fR = getattr(param, "fR", 1e9)
    K = getattr(param, "K", 0.1e-9)
    fCross = getattr(param, "fCross", 0)
    gammaI = getattr(param, "gammaI", 0)

    if lw < 0 or fCross < 0:
        logg.error("The laser linewidth and fCross must not be negative.")
        return None, None
    if fR <= 0 or K <= 0:
        logg.error("The resonance frequency fR and the K factor must be positive.")
        return None, None

    omegaR = 2 * np.pi * fR
    gammaN = K * fR**2 - gammaI  # damping rate of the carriers

    if gammaI < 0 or gammaN < 0 or gammaI * gammaN >= omegaR**2:
        logg.error("gammaI must be between 0 and K*fR^2, with gammaI*gammaN < (2*pi*fR)^2.")
        return None, None

    G = (omegaR**2 - gammaI * gammaN) / omegaR

    # state: Omega, phi, rho, N
    F = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, alpha * omegaR],
            [0.0, 0.0, -gammaI, omegaR],
            [0.0, 0.0, -G, -gammaN],
        ]
    )

    lwST = lw / (1 + (alpha * G / omegaR) ** 2)  # Schawlow-Townes linewidth
    S = np.diag(
        [(2 * np.pi) ** 3 * lw * fCross**2, 2 * np.pi * lwST, 2 * np.pi * lwST, 0.0]
    )

    return F, S


def discretizeStateSpace(F, S, Ts, method="exact"):
    r"""
    Discrete-time equivalent of a linear stochastic state-space model.

    Parameters
    ----------
    F : np.array
        Matrix of the continuous-time system.
    S : np.array
        Matrix with the two-sided power spectral densities of the noise terms.
    Ts : float
        Sampling period [s].
    method : str, optional
        Discretization method, 'exact' or 'euler' (Euler-Maruyama). [default: 'exact']

    Returns
    -------
    A : np.array
        State transition matrix, or None if the method is invalid.
    Q : np.array
        Covariance matrix of the discrete-time noise, or None if the method is invalid.

    Notes
    -----
    The samples of the system :math:`\dot{\mathbf{x}} = \mathbf{F}\mathbf{x} +
    \mathbf{w}(t)` follow

    .. math::
        \mathbf{x}_n = \mathbf{A}\mathbf{x}_{n-1} + \mathbf{w}_{n-1}, \qquad
        \mathbf{w}_n \sim \mathcal{N}(0, \mathbf{Q}). \tag{1}

    The Euler-Maruyama method assumes that the derivative is constant during the
    sampling period (Eq. (4) of [1]):

    .. math::
        \mathbf{A} = \mathbf{I} + T_s\mathbf{F}, \qquad \mathbf{Q} = T_s\mathbf{S}. \tag{2}

    It is simple, but reduces the damping of oscillations, which become unstable if
    :math:`T_s` is not small enough (see :func:`minStableDamping`). The exact solution,
    which is stable for any stable :math:`\mathbf{F}`, is

    .. math::
        \mathbf{A} = e^{\mathbf{F}T_s}, \qquad
        \mathbf{Q} = \int_0^{T_s} e^{\mathbf{F}t}\,\mathbf{S}\,e^{\mathbf{F}^Tt}dt. \tag{3}

    Both matrices are obtained from a single matrix exponential, with the method of
    Van Loan [2]:

    .. math::
        :nowrap:

        \begin{equation}
            \exp\left(\begin{bmatrix} -\mathbf{F} & \mathbf{S} \\ \mathbf{0} & \mathbf{F}^T
            \end{bmatrix}T_s\right) = \begin{bmatrix} \mathbf{A}^{-1} &
            \mathbf{A}^{-1}\mathbf{Q} \\ \mathbf{0} & \mathbf{A}^T \end{bmatrix}, \tag{4}
        \end{equation}

    so that :math:`\mathbf{A}` is the transpose of the lower-right block, and
    :math:`\mathbf{Q}` is the product of :math:`\mathbf{A}` and the upper-right block.

    References
    ----------
    [1] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.

    [2] C. Van Loan, "Computing integrals involving the matrix exponential," IEEE Transactions on Automatic Control, vol. 23, no. 3, pp. 395-404, 1978, doi: 10.1109/TAC.1978.1101743.
    """
    nStates = F.shape[0]

    if method == "euler":
        A = np.eye(nStates) + Ts * F
        Q = Ts * S
    elif method == "exact":
        # divide the sampling period into 2^nDoubling steps, shorter than the time scale of
        # the system, to avoid the rounding errors of exp(-F*Ts) with large exponents
        nDoubling = max(0, int(np.ceil(np.log2(np.linalg.norm(F, 2) * Ts + 1e-300))))
        step = Ts / 2**nDoubling

        blocks = np.block([[-F, S], [np.zeros_like(F), F.T]])
        expBlocks = expm(blocks * step)
        A = expBlocks[nStates:, nStates:].T
        Q = A @ expBlocks[:nStates, nStates:]

        # combine pairs of consecutive steps
        for _ in range(nDoubling):
            Q = A @ Q @ A.T + Q
            A = A @ A

        Q = (Q + Q.T) / 2  # remove the asymmetry due to rounding errors
    else:
        logg.error("The discretization method must be 'exact' or 'euler'.")
        return None, None

    return A, Q


def minStableDamping(fR, Ts, maxRadius=0.999):
    r"""
    Smallest K factor that gives a stable Euler-Maruyama discretization of the laser.

    Parameters
    ----------
    fR : float
        Relaxation resonance frequency [Hz].
    Ts : float
        Sampling period [s].
    maxRadius : float, optional
        Largest magnitude allowed for the eigenvalues of the relaxation oscillations. The
        limit of stability is 1. [default: 0.999, as in [1]]

    Returns
    -------
    float
        K factor [s].

    Notes
    -----
    With the Euler-Maruyama method, the relaxation oscillations correspond to the
    eigenvalues (Eq. (11) of [1])

    .. math::
        \lambda = 1 - \frac{T_sKf_R^2}{2} \pm T_sf_R\sqrt{\left(\frac{Kf_R}{2}\right)^2 -
        (2\pi)^2}. \tag{1}

    If they are complex conjugates, :math:`|\lambda|^2 = 1 - T_sKf_R^2 + (2\pi f_RT_s)^2`,
    and the condition :math:`|\lambda| \leq \lambda_{max}` gives

    .. math::
        K \geq (2\pi)^2T_s + \frac{1 - \lambda_{max}^2}{T_sf_R^2}. \tag{2}

    For :math:`\lambda_{max} = 1`, the limit does not depend on :math:`f_R`, and is 1.41 ns
    at 28 GBd. No K factor gives a stable system if :math:`f_R > 1/(\pi T_s)`.

    References
    ----------
    [1] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.
    """
    return (2 * np.pi) ** 2 * Ts + (1 - maxRadius**2) / (Ts * fR**2)


def laserNoiseSpectra(f, param):
    r"""
    Theoretical spectra of the frequency and intensity noise of a semiconductor laser.

    Parameters
    ----------
    f : np.array
        Frequencies [Hz], larger than zero.
    param : optic.utils.parameters object
        Parameters of the laser: param.lw, param.alpha, param.fR, param.K, param.fCross and
        param.gammaI (see :func:`laserStateSpace`).

    Returns
    -------
    Sf : np.array
        One-sided power spectral density of the frequency noise [Hz²/Hz], or None if a
        parameter is invalid.
    RIN : np.array
        One-sided spectrum of the relative intensity noise [1/Hz], or None if a parameter
        is invalid.

    Notes
    -----
    The solution of the rate equations in the frequency domain, with
    :math:`\omega = 2\pi f`, gives (see :func:`laserStateSpace` for the definitions)

    .. math::
        S_f(f) = \frac{\Delta\nu_{ST}}{\pi}\left[1 + \frac{\alpha^2\omega_R^2G^2}{|D(f)|^2}
        \right] + \frac{\Delta\nu}{\pi}\left(\frac{f_{cross}}{f}\right)^2, \tag{1}

    .. math::
        RIN(f) = 16\pi\Delta\nu_{ST}\frac{\omega^2 + \Gamma_N^2}{|D(f)|^2}, \tag{2}

    .. math::
        |D(f)|^2 = \left(\omega_R^2 - \omega^2\right)^2 + \left(Kf_R^2\,\omega\right)^2. \tag{3}

    For :math:`\Gamma_I = 0`, the term between brackets in (1) is the one of Eq. (13) of
    [1]. The frequency noise has a plateau of :math:`\Delta\nu/\pi` below
    :math:`f_R`, a peak close to :math:`f_R`, and decreases to :math:`\Delta\nu_{ST}/\pi`
    at higher frequencies, at which the carriers cannot follow the intensity.

    References
    ----------
    [1] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.
    """
    F, S = laserStateSpace(param)
    if F is None:
        return None, None

    # parameters, with the same default values of laserStateSpace
    lw = getattr(param, "lw", 500e3)
    alpha = getattr(param, "alpha", 3)
    fR = getattr(param, "fR", 1e9)
    K = getattr(param, "K", 0.1e-9)
    fCross = getattr(param, "fCross", 0)

    omega = 2 * np.pi * np.asarray(f, dtype=float)
    omegaR = 2 * np.pi * fR
    G, gammaN = -F[3, 2], -F[3, 3]
    lwST = S[1, 1] / (2 * np.pi)

    D2 = (omegaR**2 - omega**2) ** 2 + (K * fR**2 * omega) ** 2
    lowFreqNoise = lw / np.pi * (2 * np.pi * fCross / omega) ** 2

    Sf = lwST / np.pi * (1 + (alpha * omegaR * G) ** 2 / D2) + lowFreqNoise
    RIN = 16 * np.pi * lwST * (omega**2 + gammaN**2) / D2

    return Sf, RIN


@njit(cache=True)
def _sumLaserSpectra(f, lw0, lw, alpha, fR, K, Ts):
    """
    Add the spectra of the lasers of the model of :func:`carrierNoiseSpectra`.

    Parameters
    ----------
    f : np.array
        Frequencies [Hz], larger than zero.
    lw0 : float
        Linewidth of the phase noise that is a random walk [Hz].
    lw, alpha, fR, K : np.array
        Parameters of each laser with relaxation oscillations.
    Ts : float
        Symbol period [s].

    Returns
    -------
    Sphi, Srho, Scross : np.array
        Spectra given by Eqs. (3) and (4) of :func:`carrierNoiseSpectra`.
    """
    Sphi, Srho = np.empty(len(f)), np.empty(len(f))
    Scross = np.empty(len(f), dtype=np.complex128)

    D = 2 * np.pi * lw / (1 + alpha**2)  # spectral density of the noise of each laser
    omegaR, gamma = 2 * np.pi * fR, K * fR**2

    for n in range(len(f)):
        omega = 2 * np.pi * f[n]
        B = (np.exp(1j * omega * Ts) - 1) / (1j * omega)  # increment of the phase

        sumPhi, sumRho, sumCross = 2 * np.pi * lw0, 0.0, 0j
        for i in range(len(lw)):
            # transfer functions of the laser i, Eq. (2)
            den = omegaR[i] ** 2 - omega**2 + 1j * omega * gamma[i]
            Hphi = -alpha[i] * omegaR[i] ** 2 / den
            Hrho = (1j * omega + gamma[i]) / den

            sumPhi += D[i] * (1 + np.abs(Hphi) ** 2)
            sumRho += D[i] * np.abs(Hrho) ** 2
            sumCross += D[i] * Hphi * np.conj(Hrho)

        Sphi[n] = np.abs(B) ** 2 * sumPhi / Ts
        Srho[n] = sumRho / Ts
        Scross[n] = B * sumCross / Ts

    return Sphi, Srho, Scross


def carrierNoiseSpectra(f, model, Ts):
    r"""
    Spectra of the phase and amplitude noise of a carrier affected by several lasers.

    Parameters
    ----------
    f : np.array
        Frequencies [Hz], larger than zero.
    model : optic.utils.parameters object
        Equivalent model of the lasers.

        - model.lw0 : linewidth of the phase noise that is a random walk [Hz].
        - model.lw, model.alpha, model.fR, model.K : lists with the parameters of each laser with relaxation oscillations (see :func:`laserStateSpace`). The sign of alpha is negative for the local oscillator.
    Ts : float
        Symbol period [s].

    Returns
    -------
    Sphi : np.array
        Two-sided spectrum of the phase increments, :math:`\phi_{n+1} - \phi_n` [rad²].
    Srho : np.array
        Two-sided spectrum of the relative amplitude noise :math:`\rho_n`.
    Scross : np.array
        Cross-spectrum of the phase increments and of the amplitude noise.

    Notes
    -----
    The lasers are independent, so their spectra are added. With :math:`\Gamma_i = K_if_{R,i}^2`,
    the solution of the rate equations of the laser :math:`i` in the frequency domain is (see
    :func:`laserStateSpace`)

    .. math::
        \dot{\phi}_i = F_{\phi,i} + H_{\phi,i}F_{\rho,i}, \qquad \rho_i = H_{\rho,i}F_{\rho,i}, \tag{1}

    .. math::
        H_{\phi,i} = \frac{-\alpha_i\omega_{R,i}^2}{\omega_{R,i}^2 - \omega^2 + j\omega\Gamma_i},
        \qquad
        H_{\rho,i} = \frac{j\omega + \Gamma_i}{\omega_{R,i}^2 - \omega^2 + j\omega\Gamma_i}. \tag{2}

    The noise :math:`F_{\rho,i}` appears in both, which makes the phase and the amplitude
    correlated. The increment of the phase is the integral of :math:`\dot{\phi}` during a symbol
    period, i.e., a filter :math:`B(\omega) = (e^{j\omega T_s} - 1)/(j\omega)`. With
    :math:`D_i = 2\pi\Delta\nu_i/(1 + \alpha_i^2)`, the sampled spectra are

    .. math::
        S_\phi = \frac{|B|^2}{T_s}\left[2\pi\Delta\nu_0 + \sum_i D_i(1 + |H_{\phi,i}|^2)\right],
        \tag{3}

    .. math::
        S_\rho = \frac{1}{T_s}\sum_i D_i|H_{\rho,i}|^2, \qquad
        S_{\phi\rho} = \frac{B}{T_s}\sum_i D_iH_{\phi,i}H_{\rho,i}^*. \tag{4}

    :math:`S_\phi` and :math:`S_\rho` do not depend on the sign of :math:`\alpha_i`, but
    :math:`S_{\phi\rho}` does. For example, for two identical lasers, one in the transmitter and
    the other in the receiver, :math:`S_{\phi\rho} = 0`. The aliasing of the frequencies above
    half of the symbol rate is neglected.

    References
    ----------
    [1] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.
    """
    laserParams = (
        np.array(values, dtype=np.float64)
        for values in (model.lw, model.alpha, model.fR, model.K)
    )

    return _sumLaserSpectra(f, float(model.lw0), *laserParams, float(Ts))


def equivalentLaserModel(model, Ts, ambiguity, param=None):
    r"""
    Calculate the matrices of the model of a carrier affected by several lasers.

    Parameters
    ----------
    model : optic.utils.parameters object
        Equivalent model of the lasers (see :func:`carrierNoiseSpectra`).
    Ts : float
        Symbol period [s].
    ambiguity : float
        Phase ambiguity of the constellation [rad].
    param : optic.utils.parameters object, optional
        Parameters of the EKF (see :func:`optic.dsp.carrierRecovery.cpr`).

        - param.fCross : crossing frequency of the low-frequency noise [Hz]. [default: 100 kHz]
        - param.foStd : standard deviation of the initial frequency offset [Hz]. [default: 10 MHz]

    Returns
    -------
    A, Q, P0 : np.array
        State transition matrix, covariance of the process noise and covariance of the
        initial state, or a single None if a parameter is invalid.

    Notes
    -----
    The frequency offset and the phase are common to all lasers, and each laser with
    relaxation oscillations has its own amplitude and carrier concentration. For two lasers,
    the state is

    .. math::
        \mathbf{x} = [\Omega, \phi, \rho_1, N_1, \rho_2, N_2]^T, \tag{1}

    and the amplitude of the carrier is :math:`1 + \rho_1 + \rho_2`. The equations of each laser
    are the ones of :func:`laserStateSpace`, and the phase receives the contributions of all of
    them,

    .. math::
        \dot{\phi} = \Omega + \sum_i\left(\alpha_i\omega_{R,i}N_i + F_{\phi,i}\right) + F_{\phi,0},
        \tag{2}

    where :math:`F_{\phi,0}` is the noise of the lasers with Lorentzian lineshape. The exact
    discretization is always used. The initial state is defined as in :func:`kalmanLaserModel`.

    References
    ----------
    [1] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.
    """
    fCross = getattr(param, "fCross", 100e3)
    foStd = getattr(param, "foStd", 10e6)

    nStates = 2 + 2 * len(model.lw)
    lwTotal = model.lw0 + np.sum(model.lw)

    F = np.zeros((nStates, nStates))
    S = np.zeros((nStates, nStates))
    F[1, 0] = 1  # the phase is the integral of the frequency offset
    S[0, 0] = (2 * np.pi) ** 3 * lwTotal * fCross**2
    S[1, 1] = 2 * np.pi * model.lw0

    laser = parameters()  # the low-frequency noise is common to all lasers
    for i in range(len(model.lw)):
        laser.lw, laser.alpha = model.lw[i], model.alpha[i]
        laser.fR, laser.K = model.fR[i], model.K[i]
        Fi, Si = laserStateSpace(laser)
        if Fi is None:
            return None
        ind = slice(2 + 2 * i, 4 + 2 * i)  # positions of rho_i and N_i
        F[1, ind] = Fi[1, 2:]
        F[ind, ind] = Fi[2:, 2:]
        S[ind, ind] = Si[2:, 2:]
        S[1, 1] += Si[1, 1]

    A, Q = discretizeStateSpace(F, S, Ts, "exact")

    P0 = np.zeros((nStates, nStates))
    P0[0, 0] = (2 * np.pi * foStd) ** 2
    P0[1, 1] = ambiguity**2 / 12
    if nStates > 2:
        P0[2:, 2:] = solve_discrete_lyapunov(A[2:, 2:], Q[2:, 2:])

    return np.ascontiguousarray(A), np.ascontiguousarray(Q), P0


@njit(cache=True)
def covarianceSqrt(C):
    r"""
    Calculate a square root of a covariance matrix, which can be singular.

    Parameters
    ----------
    C : np.array
        Covariance matrix.

    Returns
    -------
    L : np.array
        Matrix for which :math:`\mathbf{L}\mathbf{L}^T = \mathbf{C}`. If the elements of
        :math:`\mathbf{z}` are independent and have unit variance, the covariance of
        :math:`\mathbf{L}\mathbf{z}` is :math:`\mathbf{C}`.
    """
    # The variables are normalized by their standard deviations, since their magnitudes can
    # be very different
    std = np.sqrt(np.diag(C))
    scale = np.where(std > 0, std, 1)
    eigVal, eigVec = np.linalg.eigh(C / np.outer(scale, scale))

    # rounding errors can give small negative eigenvalues
    return scale.reshape(-1, 1) * eigVec * np.sqrt(np.maximum(eigVal, 0))


@njit(cache=True)
def runStateSpace(A, x0, noise):
    r"""
    Calculate the states of the linear system :math:`x_n = A x_{n-1} + w_{n-1}`.

    Parameters
    ----------
    A : np.array
        State transition matrix.
    x0 : np.array
        Initial state.
    noise : np.array
        Noise :math:`w_n`, with shape (nSamples, nStates).

    Returns
    -------
    states : np.array
        States of the system, with shape (nSamples, nStates).
    """
    nSamples, nStates = noise.shape
    states = np.zeros((nSamples, nStates))
    states[0] = x0

    for n in range(1, nSamples):
        for i in range(nStates):
            states[n, i] = noise[n - 1, i]
            for j in range(nStates):
                states[n, i] += A[i, j] * states[n - 1, j]

    return states


def kalmanLaserModel(param, Ts, ambiguity):
    r"""
    Calculate the matrices of the model of the laser used by the EKF.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters of the EKF (see :func:`optic.dsp.carrierRecovery.cpr`).
    Ts : float
        Symbol period [s].
    ambiguity : float
        Phase ambiguity of the constellation [rad].

    Returns
    -------
    A, Q, P0 : np.array
        State transition matrix, covariance of the process noise and covariance of the
        initial state, or a single None if a parameter is invalid.

    Notes
    -----
    With the Euler-Maruyama discretization, used in [1], the relaxation oscillations are
    unstable if the K factor is small, e.g. below 1.4 ns at 28 GBd. In this case, as in [1],
    the filter uses the smallest K factor that gives stable oscillations, with the
    correct resonance frequency (see :func:`minStableDamping`).
    The exact discretization does not have this limitation.

    By default, :math:`\alpha = 0`, i.e. the laser has a Lorentzian lineshape. In this case, the
    relaxation oscillations do not affect the phase, and the exact discretization is always
    used, so that the filter is stable for any symbol rate.

    The received signal depends on the conjugate of the field of the local oscillator.
    Therefore, for a noisy local oscillator, the phase of the signal is :math:`-\phi`, while its
    amplitude is still :math:`1 + \rho`. This is equivalent to a laser in the transmitter with
    the opposite sign of :math:`\alpha`, i.e. a negative value.

    The initial phase is uniformly distributed within the ambiguity :math:`\theta` of the
    constellation, which gives the variance :math:`\theta^2/12`. The relaxation oscillations
    are initially in the steady state.

    References
    ----------
    [1] M. Piels et al., "Laser Rate Equation Based Filtering for Carrier Recovery in Characterization and Communication," Journal of Lightwave Technology, vol. 33, no. 15, pp. 3271-3279, 2015, doi: 10.1109/JLT.2015.2430373.
    """
    lw = getattr(param, "lw", 500e3)
    alpha = getattr(param, "alpha", 0)
    fR = getattr(param, "fR", 1e9)
    K = getattr(param, "K", 0.1e-9)
    fCross = getattr(param, "fCross", 100e3)
    foStd = getattr(param, "foStd", 10e6)
    method = getattr(param, "discretization", "euler")

    if method == "euler" and alpha == 0:
        # the relaxation oscillations are not converted into phase noise: there is no reason
        # to limit the symbol rate or to change the K factor because of their stability
        method = "exact"

    if method == "euler" and fR > 0:
        Kmin = minStableDamping(fR, Ts)
        if 0 < K < Kmin:
            logg.info(f"K factor increased to {Kmin*1e9:.2f} ns to have a stable EKF.")
            K = Kmin

    # the K factor and the defaults of the filter can differ from the ones of the laser
    laser = parameters()
    laser.lw, laser.alpha, laser.fR, laser.K, laser.fCross = lw, alpha, fR, K, fCross

    F, S = laserStateSpace(laser)
    if F is None:
        return None
    A, Q = discretizeStateSpace(F, S, Ts, method)
    if A is None:
        return None

    if np.max(np.abs(np.linalg.eigvals(A[2:, 2:]))) >= 1:
        logg.error(
            "The model of the laser is unstable for this symbol rate. "
            "Use param.discretization = 'exact'."
        )
        return None

    P0 = np.zeros((4, 4))
    P0[0, 0] = (2 * np.pi * foStd) ** 2
    P0[1, 1] = ambiguity**2 / 12
    P0[2:, 2:] = solve_discrete_lyapunov(A[2:, 2:], Q[2:, 2:])

    return np.ascontiguousarray(A), np.ascontiguousarray(Q), P0
