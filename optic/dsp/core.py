"""
================================================================
Core digital signal processing utilities (:mod:`optic.dsp.core`)
================================================================

.. autosummary::
   :toctree: generated/

   sigPow                  -- Calculate the average power of x.
   signalPower             -- Calculate the total average power of x.
   bandPower               -- Calculate the power of a signal within a frequency band from its PSD.
   firFilter               -- Perform FIR filtering and compensate for filter delay.
   rrcFilterTaps           -- Generate Root-Raised Cosine (RRC) filter coefficients.
   rcFilterTaps            -- Generate Raised Cosine (RC) filter coefficients.
   pulseShape              -- Generate a pulse shaping filter.
   clockSamplingInterp     -- Interpolate signal to a given sampling rate.
   quantizer               -- Quantize the input signal using a uniform quantizer.
   lowPassFIR              -- Calculate FIR coefficients of a lowpass filter.
   decimate                -- Decimate signal.
   samplingVariance        -- Calculate the variance of a signal at each sampling instant of the symbol period.
   resample                -- Resample signal to a desired sampling rate.
   upsample                -- Upsample a signal by inserting zeros between samples.
   symbolSync              -- Synchronize delayed sequences of symbols.
   finddelay               -- Estimate the delay between sequences of symbols.
   pnorm                   -- Normalize the average power of each component of x.
   anorm                   -- Normalize the amplitude of each component of x.
   gaussianComplexNoise    -- Generate complex-valued circular Gaussian noise.
   gaussianNoise           -- Generate Gaussian noise.
   phaseNoise              -- Generate realization of a random-walk phase-noise process.
   movingAverage           -- Calculate the sliding window moving average.
   delaySignal             -- Apply a time delay to a signal.
   blockwiseFFTConv        -- Calculate convolutions in the frequency domain.
   freqShift               -- Apply a frequency shift to a signal.
   iqMixing                -- Add IQ mixing (IQ imbalance and skew) to a signal.
   compensateIQSkew        -- Compensate the time skew of the Q component of each mode with respect to I.
   peakAmplitude           -- Calculate the peak amplitude of each mode of a signal.
   addWDMChannel           -- Add a channel to a WDM signal, with a given power and carrier.
   calcMZM                 -- Fast function to be used in the Mach-Zehnder modulator (MZM) model.
   calcPM                  -- Fast function to be used in the phase modulator (PM) model.
   levinson                -- Solve the Toeplitz system of equations using the Levinson-Durbin algorithm.
   autocorr                -- Estimate the autocorrelation coefficients of a signal.
   estimateWhiteningFilter -- Estimate the coefficients of a whitening filter using the autocorrelation method.
   mthPower                -- Calculate the M-th power of each mode of a signal.
   spectralPeak            -- Find the index of the largest magnitude of each row of a spectrum.
   checkModulatorInputs    -- Check the inputs of the optical modulator models.
   toColumns               -- Arrange a signal in columns, one per signal mode.
   compensateGain          -- Compensate a constant complex gain between received and transmitted symbols.
   alignSymbols            -- Align received and transmitted symbols and normalize both to unit power.
"""

"""Digital signal processing utilities."""
import logging as logg
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from numba import njit, prange
from scipy import fft as spfft
from scipy import signal
from scipy.fftpack import fft, fftfreq, fftshift, ifft
from scipy.optimize import linear_sum_assignment

from optic.utils import parameters


@njit(cache=True)
def sigPow(x):
    r"""
    Calculate the average power of x per mode.

    Parameters
    ----------
    x : np.array
        Signal.

    Returns
    -------
    scalar
        Average power of x: P = mean(abs(x)**2).

    Notes
    -----
    For a discrete-time signal :math:`x[n]`, :math:`n = 0, \ldots, N-1`, the average
    power is the mean squared magnitude of its samples,

    .. math::
        P_x = \frac{1}{N}\sum_{n=0}^{N-1} |x[n]|^2. \tag{1}

    If :math:`x` has several columns, the average in Eq. (1) is taken over all of its
    elements.
    """
    return np.mean(np.abs(x) ** 2)


def signalPower(x):
    r"""
    Calculate the total power of x.

    Parameters
    ----------
    x : np.array
        Signal.

    Returns
    -------
    scalar
        Total power of x: P = sum(abs(x)**2).

    Notes
    -----
    Let :math:`x_k[n]`, :math:`k = 1, \ldots, K`, denote the :math:`K` components (columns)
    of the signal, e.g. the polarization or spatial modes of an optical field. The total
    power is the sum of the average powers of the components,

    .. math::
        P = \sum_{k=1}^{K} \frac{1}{N}\sum_{n=0}^{N-1} |x_k[n]|^2. \tag{1}
    """
    return np.sum(np.mean(x * np.conj(x), axis=0).real)


def bandPower(Psd, freqs, fmin, fmax):
    r"""
    Calculate the power of a signal within a frequency band from its power spectral density (PSD).

    Parameters
    ----------
    Psd : np.array
        PSD [W/Hz] at each frequency in freqs.
    freqs : np.array
        Uniformly spaced and increasing frequencies of the PSD samples [Hz].
    fmin : scalar
        Lower limit of the band [Hz], included.
    fmax : scalar
        Upper limit of the band [Hz], not included.

    Returns
    -------
    scalar
        Power within the band [W].

    Notes
    -----
    The integral of the power spectral density (PSD) :math:`S(f)` over the band is approximated
    by the sum of its samples, spaced by :math:`\Delta f`,

    .. math::
        P = \int_{f_{min}}^{f_{max}} S(f)\,df \approx
        \Delta f\sum_{f_{min} \le f_k < f_{max}} S(f_k). \tag{1}
    """
    df = freqs[1] - freqs[0]

    return np.sum(Psd[(freqs >= fmin) & (freqs < fmax)]) * df


def firFilter(h, x):
    r"""
    Perform FIR filtering and compensate for filter delay.

    Parameters
    ----------
    h : np.array
        Coefficients of the FIR filter (impulse response, symmetric).
    x : np.array
        Input signal.

    Returns
    -------
    y : np.array
        Output (filtered) signal.

    Notes
    -----
    The output of a finite impulse response (FIR) filter with coefficients
    :math:`h[k]`, :math:`k = 0, \ldots, L-1`, is given by the discrete convolution
    :math:`(h * x)[n] = \sum_{k} h[k]\, x[n-k]`. Since a filter with symmetric
    coefficients delays the signal by :math:`D = \lfloor (L-1)/2 \rfloor` samples, this
    delay is removed from the output, which is computed as

    .. math::
        y[n] = \sum_{k=0}^{L-1} h[k]\, x[n + D - k], \qquad n = 0, \ldots, N-1, \tag{1}

    so that :math:`y[n]` has the same length as :math:`x[n]` and is time-aligned with
    it. The convolution is evaluated with the overlap-add method, which is efficient
    when :math:`L \ll N`. Each column of :math:`x` is filtered independently, and the columns
    are processed in parallel. The threads are effective because the fast Fourier transforms
    (FFTs) release the global lock of the Python interpreter.

    References
    ----------
    [1] P. S. R. Diniz, E. A. B. da Silva, e S. L. Netto, Digital Signal Processing: System Analysis and Design. Cambridge University Press, 2010.
    """
    try:
        x.shape[1]
        input1D = False
    except IndexError:
        input1D = True
        # If x is a 1D array, reshape it to a 2D array with one column
        x = x.reshape(len(x), 1)

    y = x.copy()

    # overlap-add convolution: faster than a single long FFT when len(h) << len(x)
    convolve = partial(signal.oaconvolve, in2=h, mode="same")

    if x.shape[1] == 1:
        y[:, 0] = convolve(x[:, 0])
    else:
        # more than a few threads are limited by the access to the memory
        with ThreadPoolExecutor(max_workers=4) as executor:
            for n, yn in enumerate(executor.map(convolve, x.T)):
                y[:, n] = yn

    if input1D:
        # If the input is 1D, return it as a 1D array
        y = y.flatten()

    return y


@njit(cache=True)
def rrcFilterTaps(t, alpha, Ts):
    r"""
    Generate Root-Raised Cosine (RRC) filter coefficients.

    Parameters
    ----------
    t : np.array
        Time values.
    alpha : float
        RRC roll-off factor.
    Ts : float
        Symbol period.

    Returns
    -------
    coeffs : np.array
        RRC filter coefficients.

    Notes
    -----
    The root-raised cosine (RRC) pulse with symbol period :math:`T_s` and roll-off
    factor :math:`0 \le \alpha \le 1` is the pulse whose squared magnitude spectrum is
    the raised cosine spectrum, so that a matched pair of RRC filters (transmitter and
    receiver) produces a Nyquist pulse, free of intersymbol interference. Its impulse
    response is

    .. math::
        p(t) = \frac{1}{T_s}\,
        \frac{\sin\!\left[\pi \frac{t}{T_s}(1-\alpha)\right]
        + 4\alpha\frac{t}{T_s}\cos\!\left[\pi \frac{t}{T_s}(1+\alpha)\right]}
        {\pi \frac{t}{T_s}\left[1-\left(4\alpha\frac{t}{T_s}\right)^2\right]}, \tag{1}

    with the limiting values

    .. math::
        p(0) = \frac{1}{T_s}\left[1 + \alpha\left(\frac{4}{\pi}-1\right)\right], \tag{2}

    .. math::
        p\left(\pm\frac{T_s}{4\alpha}\right) = \frac{\alpha}{T_s\sqrt{2}}
        \left[\left(1+\frac{2}{\pi}\right)\sin\frac{\pi}{4\alpha}
        + \left(1-\frac{2}{\pi}\right)\cos\frac{\pi}{4\alpha}\right]. \tag{3}

    The bandwidth occupied by the pulse is :math:`(1+\alpha)/(2T_s)`.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. (2008). Digital Communications (5th Edition). McGraw-Hill Education.
    """
    coeffs = np.zeros(len(t), dtype=np.float64)

    for i, t_i in enumerate(t):
        t_abs = abs(t_i)
        if t_i == 0:
            coeffs[i] = (1 / Ts) * (1 + alpha * (4 / np.pi - 1))
        elif t_abs == Ts / (4 * alpha):
            term1 = (1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))
            term2 = (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha))
            coeffs[i] = (alpha / (Ts * np.sqrt(2))) * (term1 + term2)
        else:
            t1 = np.pi * t_i / Ts
            t2 = 4 * alpha * t_i / Ts
            coeffs[i] = (
                (1 / Ts)
                * (
                    np.sin(t1 * (1 - alpha))
                    + 4 * alpha * t_i / Ts * np.cos(t1 * (1 + alpha))
                )
                / (np.pi * t_i / Ts * (1 - t2**2))
            )

    return coeffs


@njit(cache=True)
def rcFilterTaps(t, alpha, Ts):
    r"""
    Generate Raised Cosine (RC) filter coefficients.

    Parameters
    ----------
    t : np.array
        Time values.
    alpha : float
        RC roll-off factor.
    Ts : float
        Symbol period.

    Returns
    -------
    coeffs : np.array
        RC filter coefficients.

    Notes
    -----
    The raised cosine (RC) pulse with symbol period :math:`T_s` and roll-off factor
    :math:`0 \le \alpha \le 1` is

    .. math::
        p(t) = \frac{1}{T_s}\,\mathrm{sinc}\!\left(\frac{t}{T_s}\right)
        \frac{\cos\left(\pi\alpha \frac{t}{T_s}\right)}
        {1-\left(2\alpha\frac{t}{T_s}\right)^2}, \tag{1}

    where :math:`\mathrm{sinc}(x) = \sin(\pi x)/(\pi x)`. At the points
    :math:`t = \pm T_s/(2\alpha)`, where the denominator of Eq. (1) vanishes, the limit

    .. math::
        p\left(\pm\frac{T_s}{2\alpha}\right) = \frac{\pi}{4T_s}\,
        \mathrm{sinc}\!\left(\frac{1}{2\alpha}\right) \tag{2}

    is used. The RC pulse satisfies the Nyquist criterion for zero intersymbol
    interference, :math:`p(kT_s) = 0` for every integer :math:`k \neq 0`. Its spectrum
    is flat up to :math:`(1-\alpha)/(2T_s)` and decays with a cosine-shaped transition
    down to zero at :math:`(1+\alpha)/(2T_s)`.

    References
    ----------
    [1] Proakis, J. G., & Salehi, M. (2008). Digital Communications (5th Edition). McGraw-Hill Education.
    """
    coeffs = np.zeros(len(t), dtype=np.float64)
    pi = np.pi

    for i, t_i in enumerate(t):
        t_abs = abs(t_i)
        if t_abs == Ts / (2 * alpha):
            coeffs[i] = pi / (4 * Ts) * np.sinc(1 / (2 * alpha))
        else:
            coeffs[i] = (
                (1 / Ts)
                * np.sinc(t_i / Ts)
                * np.cos(pi * alpha * t_i / Ts)
                / (1 - 4 * alpha**2 * t_i**2 / Ts**2)
            )

    return coeffs


def pulseShape(param):
    r"""
    Generate a pulse shaping filter.

    Parameters
    ----------
    param : optic.utils.parameters object, optional
        Parameters of the pulse shaping filter:

        - param.pulseType : Type of pulse shaping filter ('rect','nrz','rrc','rc', 'doubinary'). [default: 'rrc']
        - param.SpS : Number of samples per symbol of input signal.[default: 2]
        - param.nFilterTaps : Number of filter coefficients. [default: 256]
        - param.rollOff : Rolloff of RRC/RC filters. [default: 0.1]

    Returns
    -------
    filterCoeffs : np.array
        Array of filter coefficients (normalized).

    Notes
    -----
    The pulse :math:`p[n]` is sampled with :math:`\mathrm{SpS}` samples per symbol
    period (:math:`T_s = 1`), and the available shapes are:

    - ``'rect'``: rectangular pulse of duration :math:`T_s`.
    - ``'nrz'``: non-return-to-zero (NRZ) pulse, obtained by smoothing the rectangular pulse
      with a Gaussian window, which emulates the finite rise and fall times of a real
      NRZ signal.
    - ``'rrc'`` and ``'rc'``: root-raised cosine and raised cosine pulses (see
      :func:`rrcFilterTaps` and :func:`rcFilterTaps`), sampled at
      :math:`t = n/\mathrm{SpS}` over ``nFilterTaps`` samples.
    - ``'duobinary'``: sum of two sinc pulses one symbol period apart,
      :math:`p(t) = \mathrm{sinc}(t/T_s) + \mathrm{sinc}\left((t - T_s)/T_s\right)`.

    In all cases the coefficients are normalized to unit sum,

    .. math::
        \sum_{n} p[n] = 1, \tag{1}

    that is, the filter has unit gain at direct current (DC).
    """
    pulseType = getattr(param, "pulseType", "rrc")
    SpS = getattr(param, "SpS", 2)
    nFilterTaps = getattr(param, "nFilterTaps", 256)
    rollOff = getattr(param, "rollOff", 0.1)

    if pulseType == "rect":
        pulse = np.concatenate(
            (np.zeros(int(SpS / 2)), np.ones(SpS), np.zeros(int(SpS / 2)))
        )
    elif pulseType == "nrz":
        t = np.linspace(-2, 2, SpS)
        Te = 1
        pulse = np.convolve(
            np.ones(SpS),
            2 / (np.sqrt(np.pi) * Te) * np.exp(-(t**2) / Te),
            mode="full",
        )
    elif pulseType == "rrc":
        t = np.linspace(-nFilterTaps // 2, nFilterTaps // 2, nFilterTaps) * (1 / SpS)
        pulse = rrcFilterTaps(t, rollOff, 1)
    elif pulseType == "rc":
        t = np.linspace(-nFilterTaps // 2, nFilterTaps // 2, nFilterTaps) * (1 / SpS)
        pulse = rcFilterTaps(t, rollOff, 1)
    elif pulseType == "duobinary":
        t = np.linspace(
            -nFilterTaps // 2 - SpS // 2, nFilterTaps // 2 + SpS // 2, nFilterTaps
        ) * (1 / SpS)
        pulse = np.sinc(t)
        pulse += np.roll(pulse, SpS)

    pulse = pulse / np.sum(pulse)  # Normalize the filter coefficients

    return pulse


@njit(parallel=True, cache=True)
def clockSamplingInterp(x, inFs, outFs, jitter=0):
    r"""
    Interpolate signal to a given sampling rate.

    Parameters
    ----------
    x : np.array
        Input signal.

    inFs : float
        Sampling frequency of the input signal.

    outFs : float
        Sampling frequency of the output signal.

    jitter : float
        Standard deviation of the time jitter (jitter rms). Default is 0.

    Returns
    -------
    y : np.array
        Resampled signal.

    Notes
    -----
    The input samples :math:`x[n] = x(nT_{in})`, with :math:`T_{in} = 1/F_{in}`, are
    resampled at the instants of the output sampling clock,

    .. math::
        t_m = m T_{out} + \epsilon_m, \qquad T_{out} = 1/F_{out}, \tag{1}

    where :math:`\epsilon_m \sim \mathcal{N}(0, \sigma_j^2)` models a random timing
    jitter with standard deviation (rms jitter) :math:`\sigma_j`. The signal value at
    :math:`t_m` is obtained by linear interpolation between the two nearest input
    samples: for :math:`nT_{in} \le t_m < (n+1)T_{in}`,

    .. math::
        y[m] = x[n] + \frac{t_m - nT_{in}}{T_{in}}\left(x[n+1] - x[n]\right). \tag{2}
    """
    nModes = x.shape[1]

    inTs = 1 / inFs
    outTs = 1 / outFs

    tin = np.arange(0, x.shape[0]) * inTs
    tout = np.arange(0, x.shape[0] * inTs, outTs)

    if jitter > 0:
        dt = np.random.normal(0, jitter, tout.shape)
        tout += dt

    y = np.zeros((len(tout), x.shape[1]), dtype=x.dtype)

    for k in prange(nModes):
        y[:, k] = np.interp(tout, tin, x[:, k])

    return y


@njit(parallel=True, cache=True)
def quantizer(x, nBits=16, maxV=1, minV=-1):
    r"""
    Quantize the input signal using a uniform quantizer with the specified precision.

    Parameters
    ----------
    x : np.array
        The input signal to be quantized.
    nBits : int
        Number of bits used for quantization. The quantizer will have 2^nBits levels.
    maxV : float, optional
        Maximum value for the quantizer's full-scale range (default is 1).
    minV : float, optional
        Minimum value for the quantizer's full-scale range (default is -1).

    Returns
    -------
    np.array
        The quantized output signal with the same shape as 'x', quantized using 'nBits' levels.

    Notes
    -----
    A uniform quantizer with :math:`b` bits maps its input to one of :math:`2^b` levels
    equally spaced over the full-scale range :math:`[V_{min}, V_{max}]`,

    .. math::
        d_k = V_{min} + k\Delta, \qquad
        \Delta = \frac{V_{max} - V_{min}}{2^b - 1}, \qquad k = 0, \ldots, 2^b - 1. \tag{1}

    Each sample is replaced by the closest level,

    .. math::
        y[n] = d_{\hat{k}}, \qquad \hat{k} = \arg\min_k\, |x[n] - d_k|. \tag{2}

    For inputs within the full-scale range, the quantization error
    :math:`e[n] = y[n] - x[n]` is bounded by :math:`|e[n]| \le \Delta/2` and, for
    signals that are busy enough, it is well approximated by a uniformly distributed
    noise with power :math:`\Delta^2/12`. Inputs outside the range are mapped to the
    closest end level.
    """
    delta = (maxV - minV) / (2**nBits - 1)

    d = np.arange(minV, maxV + delta, delta)
    lastLevel = len(d) - 1

    y = np.zeros(x.shape, dtype=np.float64)

    for idx in prange(len(x)):
        for indMode in range(x.shape[1]):
            xk = x[idx, indMode]

            # the closest level is at most one position away from the rounded
            # (and clipped) level index, so only these candidates are checked
            k = int(np.round(min(max((xk - minV) / delta, 0), lastLevel)))

            closest = max(k - 1, 0)
            for level in range(closest + 1, min(k + 1, lastLevel) + 1):
                if np.abs(xk - d[level]) < np.abs(xk - d[closest]):
                    closest = level

            y[idx, indMode] = d[closest]

    return y


def lowPassFIR(fc, fs, N, typeF="rect", order=4):
    r"""
    Calculate FIR coefficients of a lowpass filter.

    Parameters
    ----------
    fc : float
        Cutoff frequency.
    fs : float
        Sampling frequency.
    N : int
        Number of filter coefficients.
    typeF : string, optional
        Type of response ('rect', 'gauss', 'bessel'). The default is "rect".
    order : int, optional
        Order of the Bessel filter (only used if `typeF` is 'bessel'). The default is 4.

    Returns
    -------
    h : np.array
        Filter coefficients.

    Notes
    -----
    With the normalized cutoff frequency :math:`f_u = f_c/f_s` and the filter delay
    :math:`d = (N-1)/2`, three responses are available:

    - ``'rect'``: truncated impulse response of the ideal lowpass filter, whose
      frequency response is rectangular with cutoff :math:`f_c`,

      .. math::
          h[n] = 2f_u\,\mathrm{sinc}\left(2f_u(n-d)\right), \tag{1}

      where :math:`\mathrm{sinc}(x) = \sin(\pi x)/(\pi x)`.

    - ``'gauss'``: Gaussian filter, with frequency response
      :math:`H(f) = \exp\left[-\frac{\ln 2}{2}\left(f/f_c\right)^2\right]`, so that
      :math:`|H(f_c)|^2 = 1/2` (3-dB cutoff at :math:`f_c`), and impulse response

      .. math::
          h[n] = \sqrt{\frac{2\pi}{\ln 2}}\, f_u
          \exp\left[-\frac{2}{\ln 2}\left(\pi f_u (n-d)\right)^2\right]. \tag{2}

    - ``'bessel'``: Bessel(-Thomson) filter of order :math:`K` (`order`), with 3-dB cutoff at
      :math:`f_c`, such as the 4th-order reference receiver filter of IEEE 802.3. The
      analog prototype is :math:`H(s) = b_0/\sum_{k=0}^{K} a_k s^k`. The coefficients
      are obtained by frequency sampling,

      .. math::
          h[n] = \frac{1}{N}\sum_{k=0}^{N-1} H(j2\pi f_k)\,
          e^{j2\pi f_k(\tau_g - d/f_s)}\, e^{j2\pi kn/N}, \tag{3}

      with :math:`f_k = k f_s/N` (taken in :math:`[-f_s/2, f_s/2)`) and
      :math:`\tau_g = a_1/a_0` the group delay of the filter at direct current (DC). Hence, the
      (almost constant) group delay of the filter is compensated and the main lobe of
      the impulse response is centered at :math:`n = d`. The number of coefficients
      :math:`N` must be large enough to contain the impulse response, which lasts a
      few times :math:`1/f_c`. For even :math:`N`, the sample at :math:`f_s/2`, which
      must be real, keeps the magnitude :math:`|H(j\pi f_s)|` of the prototype.

    In all cases the coefficients are then normalized to unit sum (unit gain at DC).

    References
    ----------
    [1] P. S. R. Diniz, E. A. B. da Silva, e S. L. Netto, Digital Signal Processing: System Analysis and Design. Cambridge University Press, 2010.

    """
    fu = fc / fs
    d = (N - 1) / 2
    n = np.arange(0, N)

    # calculate filter coefficients
    if typeF == "rect":
        h = (2 * fu) * np.sinc(2 * fu * (n - d))
    elif typeF == "gauss":
        h = (
            np.sqrt(2 * np.pi / np.log(2))
            * fu
            * np.exp(-(2 / np.log(2)) * (np.pi * fu * (n - d)) ** 2)
        )
    elif typeF == "bessel":
        # analog Bessel prototype with 3 dB cutoff at fc
        b, a = signal.bessel(order, 2 * np.pi * fc, btype="low", analog=True, norm="mag")
        groupDelay = a[-2] / a[-1]  # group delay at DC
        # frequency sampling: group delay compensated and response centered at n = d
        f = np.fft.fftfreq(N, d=1 / fs)
        _, H = signal.freqs(b, a, worN=2 * np.pi * f)
        H = H * np.exp(1j * 2 * np.pi * f * (groupDelay - d / fs))
        if N % 2 == 0:
            # the Nyquist bin has no conjugate partner and must be real for a real
            # filter: keep its magnitude (the closest real value, up to the sign)
            k = N // 2
            H[k] = np.abs(H[k]) * (1 if np.real(H[k]) >= 0 else -1)
        h = np.real(np.fft.ifft(H))
    else:
        logg.error("typeF must be 'rect', 'gauss' or 'bessel'.")
        return None
    h = h / np.sum(h)  # Normalize the filter coefficients

    return h


def upsample(x, factor):
    r"""
    Upsample a signal by inserting zeros between samples.

    Parameters
    ----------
    x : np.array
        Input signal to upsample.
    factor : int
        Upsampling factor. The signal will be upsampled by inserting
        `factor - 1` zeros between each original sample.

    Returns
    -------
    xUp : np.array
        The upsampled signal with zeros inserted between samples.

    Notes
    -----
    This function inserts zeros between the samples of the input signal to
    increase its sampling rate. The upsampling factor determines how many
    zeros are inserted between each original sample.

    If the input signal is a 2D array, the upsampling is performed
    column-wise.

    Formally, upsampling by an integer factor :math:`L` is defined as

    .. math::
        :nowrap:

        \begin{equation}
            x_{\uparrow}[n] =
            \begin{cases}
                x[n/L], & n = 0, \pm L, \pm 2L, \ldots \\
                0, & \text{otherwise.}
            \end{cases} \tag{1}
        \end{equation}

    In the frequency domain, :math:`X_{\uparrow}(e^{j\omega}) = X(e^{j\omega L})`: the
    spectrum is compressed by :math:`L` and :math:`L-1` spectral images appear in
    :math:`[-\pi, \pi)`. These images are removed by a subsequent interpolation (e.g.
    pulse shaping) filter.

    References
    ----------
    [1] P. S. R. Diniz, E. A. B. da Silva, e S. L. Netto, Digital Signal Processing: System Analysis and Design. Cambridge University Press, 2010.
    """
    try:
        xUp = np.zeros((factor * x.shape[0], x.shape[1]), dtype=x.dtype)
        xUp[0::factor, :] = x
    except IndexError:
        xUp = np.zeros(factor * x.shape[0], dtype=x.dtype)
        xUp[0::factor] = x

    return xUp


def decimate(sigIn, param):
    r"""
    Decimate signal.

    Parameters
    ----------
    sigIn : np.array
        Input signal.
    param : optic.utils.parameters object, optional
        Parameters of the decimation process.

        - param.SpSin : samples per symbol of the input signal.
        - param.SpSout : samples per symbol of the output signal.

    Returns
    -------
    sigOut : np.array
        Decimated signal.

    Notes
    -----
    The signal has :math:`\mathrm{SpS}_{in}` samples per symbol and is reduced to
    :math:`\mathrm{SpS}_{out}` samples per symbol by keeping one out of every
    :math:`D = \mathrm{SpS}_{in}/\mathrm{SpS}_{out}` samples. The sampling phase
    :math:`n_0` is chosen as the position within the symbol period where the signal
    variance is maximum, which, for a Nyquist-shaped signal, corresponds to the center
    of the eye diagram:

    .. math::
        n_0 = \arg\max_{k \in \{0, \ldots, \mathrm{SpS}_{in}-1\}}
        \mathrm{Var}\left\{x[m\,\mathrm{SpS}_{in} + k]\right\}_m, \tag{1}

    .. math::
        y[m] = x[n_0 + mD]. \tag{2}

    References
    ----------
    [1] P. S. R. Diniz, E. A. B. da Silva, e S. L. Netto, Digital Signal Processing: System Analysis and Design. Cambridge University Press, 2010.

    """
    try:
        sigIn.shape[1]
        input1D = False
    except IndexError:
        input1D = True
        # If sigIn is a 1D array, reshape it to a 2D array
        sigIn = sigIn.reshape(len(sigIn), 1)

    decFactor = int(param.SpSin / param.SpSout)

    indOut = np.arange(0, len(sigIn), decFactor)
    sigOut = np.empty((len(indOut), sigIn.shape[1]), dtype=sigIn.dtype)

    for k in range(sigIn.shape[1]):
        # simple timing recovery: sampling instant with the maximum variance
        varVector = samplingVariance(sigIn[:, k].reshape(-1, param.SpSin))
        sampDelay = np.argmax(varVector)

        # downsampling, where the indexes are circular
        sigOut[:, k] = np.take(sigIn[:, k], indOut + sampDelay, mode="wrap")

    if input1D:
        # If the output is 1D, return it as a 1D array
        sigOut = sigOut.flatten()

    return sigOut


@njit(cache=True)
def samplingVariance(x):
    r"""
    Calculate the variance of a signal at each sampling instant of the symbol period.

    Parameters
    ----------
    x : np.array
        Signal, with shape (nSymbols, SpS), i.e. one symbol period per row.

    Returns
    -------
    var : np.array
        Variance of each column, with shape (SpS,).

    Notes
    -----
    It gives the same result as ``np.var(x, axis=0)``,

    .. math::
        \sigma^2[m] = \frac{1}{N}\sum_{k=0}^{N-1}\left|x[k, m] - \bar{x}[m]\right|^2, \tag{1}

    where :math:`\bar{x}[m]` is the mean of the column :math:`m`, but without the temporary
    arrays created by NumPy, which have the length of the signal.

    Examples
    --------
    >>> samplingVariance(np.array([[1.0, 2.0], [-1.0, -2.0]]))
    array([1., 4.])
    """
    nSymbols, SpS = x.shape
    mean = np.zeros(SpS, dtype=np.complex128)
    var = np.zeros(SpS)

    for k in range(nSymbols):
        for m in range(SpS):
            mean[m] += x[k, m]
    mean /= nSymbols

    for k in range(nSymbols):
        for m in range(SpS):
            diff = x[k, m] - mean[m]
            var[m] += diff.real**2 + diff.imag**2

    return var / nSymbols


def resample(sigIn, param):
    r"""
    Resample signal to a desired sampling rate.

    Parameters
    ----------
    sigIn : np.array
        Input signal.
    param : optic.utils.parameters object, optional
        Parameters of the resampling process.

            - param.inFs : sampling rate of the input signal [default: 2].
            - param.outFs : sampling rate of the output signal [default: 2].
            - param.N : order of anti-aliasing filter [default: 501].

    Returns
    -------
    sigOut : np.array
        Resampled signal.

    Notes
    -----
    The signal is converted from the sampling rate :math:`F_{in}` to :math:`F_{out}` by
    linear interpolation (see :func:`clockSamplingInterp`). To avoid aliasing when
    :math:`F_{out} < F_{in}`, the signal is first filtered by a lowpass filter with
    cutoff :math:`F_{out}/2`. When :math:`F_{out} > F_{in}`, the interpolated signal is
    lowpass filtered with cutoff :math:`F_{in}/2`, which removes the spectral images
    created by the interpolation. Both filters are windowed-sinc filters with
    ``N`` coefficients (see :func:`lowPassFIR`).

    In the first case, for instance, the output is

    .. math::
        y(nT_{out}) = (1 - \mu_n)\,x_f[k_n] + \mu_n\,x_f[k_n + 1], \qquad
        k_n + \mu_n = \frac{nF_{in}}{F_{out}}, \quad 0 \leq \mu_n < 1, \tag{1}

    where :math:`x_f` is the input after the anti-aliasing filter.

    References
    ----------
    [1] P. S. R. Diniz, E. A. B. da Silva, e S. L. Netto, Digital Signal Processing: System Analysis and Design. Cambridge University Press, 2010.
    """
    # check input parameters
    N = getattr(param, "N", 501)
    inFs = getattr(param, "inFs", 2)
    outFs = getattr(param, "outFs", 2)

    try:
        sigIn.shape[1]
        input1D = False
    except IndexError:
        input1D = True
        # If sigIn is a 1D array, reshape it to a 2D array
        sigIn = sigIn.reshape(len(sigIn), 1)

    # Anti-aliasing filters:
    if outFs < inFs:
        N_ = min(sigIn.shape[0], N)
        hi = lowPassFIR(outFs / 2, inFs, N_, typeF="rect")
        sigIn = firFilter(hi, sigIn)

    sigOut = clockSamplingInterp(sigIn, inFs, outFs)

    if outFs > inFs:
        N_ = min(sigOut.shape[0], N)
        ho = lowPassFIR(inFs / 2, outFs, N_, typeF="rect")
        sigOut = firFilter(ho, sigOut)

    if input1D:
        # If the output is 1D, return it as a 1D array
        sigOut = sigOut.flatten()

    return sigOut


def symbolSync(rx, tx, SpS, mode="amp"):
    r"""
    Synchronize a transmitted symbol sequence to the received one.

    Parameters
    ----------
    rx : np.array
        Received symbol sequence.
    tx : np.array
        Transmitted symbol sequence.
    SpS : int
        Samples per symbol of the received signal.
    mode : string, optional
        Synchronization mode: "amp" (amplitude) or "real" (real part). The default is "amp".

    Returns
    -------
    tx : np.array
        Transmitted sequence synchronized to rx.

    Notes
    -----
    The delay between the received signal :math:`r_n` of the mode :math:`n` and the transmitted
    sequence :math:`s_m` is estimated from the peak of their cross-correlation,

    .. math::
        \left(\hat{m}_n, \hat{\tau}_n\right) = \arg\max_{m,\tau}\left|\sum_k
        f(s_m[k + \tau])\,f(r_n[k])\right|, \tag{1}

    where :math:`f(\cdot)` is the amplitude without its mean value (`mode` = 'amp'), which does not
    depend on the phase of the signals, or the real part (`mode` = 'real'). In the second case,
    the real and the imaginary parts of :math:`s_m` are considered, and rotations by multiples
    of :math:`\pi/2` and the conjugation of the received signal are also identified and
    applied to the output.

    Each received mode is associated with the transmitted sequence (and delay) it is
    most correlated with. Under strong mode mixing, two received modes may be dominated
    by the same transmitted tributary. In that case, the reference sequences are
    reassigned such that each received mode gets a distinct tributary, as required by
    data-aided multiple-input multiple-output (MIMO) equalization. Tributaries carrying delayed
    copies of the same symbol sequence are distinguished by their delays.
    """
    try:
        rx.shape[1]
        input1D = False
    except IndexError:
        input1D = True
        # If rx is a 1D array, reshape it to a 2D array
        rx = rx.reshape(len(rx), 1)

    try:
        tx.shape[1]
    except IndexError:
        # If tx is a 1D array, reshape it to a 2D array
        tx = tx.reshape(len(tx), 1)

    if SpS > 1:
        # decimate received signal
        paramDec = parameters()
        paramDec.SpSin = SpS
        paramDec.SpSout = 1

        rx = decimate(rx, paramDec)

    swap, rot, conj, delay = _symbolSyncParams(rx, tx, mode)
    tx = _applySymbolSync(tx, swap, rot, conj, delay)

    if input1D:
        # If the output is 1D, return it as a 1D array
        tx = tx.flatten()

    return tx


def _symbolSyncParams(rx, tx, mode="amp", guard=2):
    """
    Estimate the operations that synchronize tx to rx.

    Parameters
    ----------
    rx : np.array
        Received sequences, one per column.
    tx : np.array
        Transmitted sequences, one per column, at the same rate.
    mode : string, optional
        Synchronization mode: "amp" (amplitude) or "real" (real part). The default is "amp".
    guard : int, optional
        Delays differing by up to `guard` samples are assumed to belong to the same
        transmitted tributary (see :func:`_assignTributaries`).

    Returns
    -------
    swap : np.array
        Mode permutation: the output mode k is taken from the mode swap[k] of tx.
    rot : np.array
        Rotation (complex factor) applied to each output mode.
    conj : np.array of bool
        Indicates if each output mode is conjugated.
    delay : np.array
        Circular delay to be removed from each output mode, in samples.
    """
    nModes = rx.shape[1]
    rot = np.ones(nModes, dtype=complex)
    conj = np.zeros(nModes, dtype=bool)

    if mode == "amp":
        featRx = np.abs(rx) - np.mean(np.abs(rx), axis=0)
        featTx = [np.abs(tx) - np.mean(np.abs(tx), axis=0)]
    elif mode == "real":
        featRx = np.real(rx)
        featTx = [np.real(tx), np.imag(tx)]
    else:
        logg.error("Synchronization mode should be 'amp' or 'real'.")

    # find the transmitted sequence and the time delay associated to each received mode
    swap, delay = _assignTributaries(featRx, featTx, guard)

    if mode == "real":
        for k in range(nModes):
            # samples of tx and rx that overlap for the estimated delay
            lag = delay[k]
            txk = tx[max(lag, 0) : rx.shape[0] + lag, swap[k]]
            rxk = rx[max(-lag, 0) : max(-lag, 0) + len(txk), k]

            # handle pi/2 rotations
            crr = np.dot(np.real(txk), np.real(rxk))
            cir = np.dot(np.imag(txk), np.real(rxk))

            if np.abs(crr) >= np.abs(cir):
                rot[k] = 1 if crr > 0 else -1
            else:
                rot[k] = -1j if cir > 0 else 1j

            # check if conjugation is needed
            cii = np.dot(np.imag(rot[k] * txk), np.imag(rxk))
            conj[k] = cii < 0

    return swap, rot, conj, delay


def _assignTributaries(featRx, featTx, guard=2):
    """
    Associate each received mode with a transmitted sequence and a time delay.

    Parameters
    ----------
    featRx : np.array
        Real-valued features of the received modes, one per column.
    featTx : list of np.array
        Real-valued features of the transmitted modes, one per column. The correlation
        between two modes is the largest one among the features in the list.
    guard : int, optional
        Delays differing by up to `guard` samples are assumed to belong to the same tributary.

    Returns
    -------
    swap : np.array
        Index of the transmitted mode associated to each received mode.
    delay : np.array
        Delay between transmitted and received modes, in samples.
    """
    Lrx, nRx = featRx.shape

    # corr[n, m, :]: correlation between received mode n and transmitted mode m
    corr = _maxCorrelation(featTx, featRx)
    energy = np.sqrt(np.sum(featRx**2, axis=0))
    corr /= np.where(energy > 0, energy, 1)[:, None, None]
    lags = np.arange(corr.shape[-1]) - (Lrx - 1)

    best = [np.unravel_index(np.argmax(corr[n]), corr[n].shape) for n in range(nRx)]
    swap = np.array([m for m, _ in best])
    delay = np.array([lags[ind] for _, ind in best])

    if nRx == 1:
        return swap, delay

    specTx = [spfft.fft(f, axis=0, workers=4) for f in featTx]
    normTx = np.sqrt(np.sum(featTx[0] ** 2, axis=0))

    masks = [
        _sameTributary(m, lags[ind], lags, specTx, normTx, guard) for m, ind in best
    ]
    if not any(masks[k][best[n]] for n in range(nRx) for k in range(n)):
        return swap, delay

    # at least two received modes are dominated by the same tributary: search for
    # nRx distinct tributaries, from the strongest to the weakest
    noiseLevel = 6 * np.sqrt(np.mean(corr**2))
    available = np.ones(corr.shape[1:], dtype=bool)
    peaks = np.max(corr, axis=0)
    masks = []
    for _ in range(nRx):
        m, ind = np.unravel_index(np.argmax(peaks * available), peaks.shape)
        if not available[m, ind] or peaks[m, ind] < noiseLevel:
            logg.warning(
                "symbolSync: different received modes were synchronized to the same transmitted tributary."
            )
            return swap, delay
        mask = _sameTributary(m, lags[ind], lags, specTx, normTx, guard)
        masks.append(mask & available)
        available &= ~masks[-1]

    # one-to-one assignment maximizing the total correlation
    gain = np.array([[np.max(corr[n] * mask) for mask in masks] for n in range(nRx)])
    _, assigned = linear_sum_assignment(gain, maximize=True)
    for n, k in enumerate(assigned):
        m, ind = np.unravel_index(np.argmax(corr[n] * masks[k]), corr[n].shape)
        swap[n], delay[n] = m, lags[ind]

    return swap, delay


def _maxCorrelation(featTx, featRx):
    r"""
    Calculate the largest cross-correlation magnitudes between received and transmitted modes.

    Parameters
    ----------
    featTx : list of np.array
        Real-valued features of the transmitted modes, one per column.
    featRx : np.array
        Real-valued features of the received modes, one per column.

    Returns
    -------
    corr : np.array
        Magnitude of the cross-correlation between the received mode n and the transmitted mode m
        at each lag, maximized over the features, with shape (nRx, nTx, Ltx + Lrx - 1). The lags
        go from -(Lrx - 1) to Ltx - 1.

    Notes
    -----
    The correlation is the convolution with the time-reversed sequence, calculated with fast
    Fourier transforms (FFTs),

    .. math::
        c[l] = \sum_k x[k + l]\,y[k]
        = \mathrm{IDFT}\left\{\mathrm{DFT}\{x[k]\}\,\mathrm{DFT}\{y[-k]\}\right\}, \tag{1}

    so that the FFT of each sequence is calculated only once, and used for all the pairs of modes.
    """
    nLags = featTx[0].shape[0] + featRx.shape[0] - 1
    Nfft = spfft.next_fast_len(nLags, real=True)  # avoids the circular wrap-around

    specRx = spfft.rfft(featRx[::-1].T, Nfft, workers=4)
    corr = np.zeros((featRx.shape[1], featTx[0].shape[1], nLags))

    for f in featTx:
        specTx = spfft.rfft(f.T, Nfft, workers=4)
        c = spfft.irfft(specRx[:, None] * specTx, Nfft, workers=4)[..., :nLags]
        np.maximum(corr, np.abs(c), out=corr)

    return corr


def _sameTributary(i, lag, lags, specTx, normTx, guard):
    """
    Find the transmitted modes and delays that correspond to the same tributary.

    Parameters
    ----------
    i : int
        Index of the transmitted mode with the tributary.
    lag : int
        Delay of the tributary, in samples.
    lags : np.array of int
        Delays where the correlations were calculated.
    specTx : list of np.array
        FFT of each feature of the transmitted modes, one mode per column.
    normTx : np.array
        Norm of the first feature of each transmitted mode.
    guard : int
        Delays differing by up to `guard` samples are assumed to belong to the same tributary.

    Returns
    -------
    mask : np.array of bool, of shape (number of transmitted modes, len(lags))
        True for the modes and delays with a copy of the sequence `i` delayed by `lag`.

    Notes
    -----
    Copies of the sequence are searched in all the transmitted modes and, since the
    reference may be periodic or oversampled, in all delays, with the circular
    cross-correlation.
    """
    Ltx, nTx = specTx[0].shape

    mask = np.zeros((nTx, len(lags)), dtype=bool)
    for m in range(nTx):
        cmi = np.max(
            [np.abs(spfft.ifft(X[:, m] * specTx[0][:, i].conj())) for X in specTx],
            axis=0,
        )
        same = cmi > 0.5 * normTx[m] * normTx[i]
        near = same.copy()
        for d in range(1, guard + 1):
            near |= np.roll(same, d) | np.roll(same, -d)
        mask[m] = near[np.mod(lags - lag, Ltx)]

    return mask


def _applySymbolSync(tx, swap, rot, conj, delay):
    """
    Apply the operations estimated by :func:`_symbolSyncParams` to tx.

    Parameters
    ----------
    tx : np.array
        Transmitted sequences, one per column.
    swap : np.array
        Mode permutation.
    rot : np.array
        Rotation (complex factor) applied to each output mode.
    conj : np.array of bool
        Indicates if each output mode is conjugated.
    delay : np.array
        Circular delay to be removed from each output mode, in samples.

    Returns
    -------
    tx : np.array
        Synchronized sequences.
    """
    tx = tx[:, swap]
    if np.any(rot != 1) or np.any(conj):
        tx = tx.astype(complex)
    for k in range(tx.shape[1]):
        if rot[k] != 1:
            tx[:, k] = rot[k] * tx[:, k]
        if conj[k]:
            tx[:, k] = tx[:, k].conj()
        # compensate time delay
        tx[:, k] = np.roll(tx[:, k], -int(delay[k]))
    return tx


def finddelay(x, y):
    r"""
    Find delay between x and y.

    Parameters
    ----------
    x : np.array
        Signal 1.
    y : np.array
        Signal 2.

    Returns
    -------
    d : int
        Delay between x and y, in samples.

    Notes
    -----
    The delay is estimated from the peak of the magnitude of the cross-correlation
    between the two sequences,

    .. math::
        R_{xy}[\tau] = \sum_{n} x[n + \tau]\, y^*[n], \qquad
        \hat{\tau} = \arg\max_{\tau}\, |R_{xy}[\tau]|, \tag{1}

    so that :math:`y[n] \approx x[n + \hat{\tau}]`. Using the magnitude of the
    correlation makes the estimate insensitive to a constant phase rotation between
    the sequences.
    """
    xcorr = np.abs(signal.correlate(x, y))
    delay = np.argmax(xcorr) - y.shape[0] + 1

    return delay


@njit(cache=True)
def pnorm(x):
    r"""
    Normalize the average power of each component of x.

    Parameters
    ----------
    x : np.array
        Signal.

    Returns
    -------
    np.array
        Signal x with each component normalized in power.

    Notes
    -----
    The signal is scaled to unit average power,

    .. math::
        y[n] = \frac{x[n]}{\sqrt{P_x}}, \qquad
        P_x = \frac{1}{N}\sum_{n} |x[n]|^2, \tag{1}

    where the average power :math:`P_x` is computed over all the elements of
    :math:`x`.
    """
    return x / np.sqrt(np.mean(x * np.conj(x)).real)


@njit(cache=True)
def anorm(x):
    r"""
    Normalize the amplitude of each component of x.

    Parameters
    ----------
    x : np.array
        Signal.

    Returns
    -------
    np.array
        Signal x with each component normalized in amplitude.

    Notes
    -----
    The signal is scaled so that its peak magnitude is equal to one,

    .. math::
        y[n] = \frac{x[n]}{\max_{m} |x[m]|}, \tag{1}

    where the maximum is taken over all the elements of :math:`x`.
    """
    return x / np.max(np.abs(x))


@njit(cache=True)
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
        Seed for the random number generator.

    Returns
    -------
    noise : np.array
        Generated complex circular Gaussian noise.

    Notes
    -----
    The samples are drawn from a zero-mean circularly-symmetric complex Gaussian
    distribution, :math:`n = n_I + j n_Q`, where the in-phase and quadrature
    components are independent and identically distributed,
    :math:`n_I, n_Q \sim \mathcal{N}(0, \sigma^2/2)`. Hence
    :math:`\mathbb{E}\left[|n|^2\right] = \sigma^2` and the probability density
    function is

    .. math::
        p(n) = \frac{1}{\pi\sigma^2}\exp\left(-\frac{|n|^2}{\sigma^2}\right). \tag{1}

    This is the standard model for additive white Gaussian noise (AWGN) in complex
    baseband.
    """
    if seed is not None:
        np.random.seed(seed)

    return np.random.normal(0, np.sqrt(sigma2 / 2), shapeOut) + 1j * np.random.normal(
        0, np.sqrt(sigma2 / 2), shapeOut
    )


@njit(cache=True)
def gaussianNoise(shapeOut, sigma2=1.0, seed=None):
    r"""
    Generate Gaussian noise.

    Parameters
    ----------
    shapeOut : tuple of int
        Shape of np.array to be generated.
    sigma2 : float, optional
        Variance of the noise (default is 1).
    seed : int, optional
        Seed for the random number generator.

    Returns
    -------
    noise : np.array
        Generated Gaussian noise.

    Notes
    -----
    The samples are drawn from a zero-mean real Gaussian distribution with variance
    :math:`\sigma^2`,

    .. math::
        p(n) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{n^2}{2\sigma^2}\right). \tag{1}
    """
    if seed is not None:
        np.random.seed(seed)

    return np.random.normal(0, np.sqrt(sigma2), shapeOut)


@njit(cache=True)
def phaseNoise(lw, Nsamples, Ts, seed=None):
    r"""
    Generate realization of a random-walk phase-noise process.

    Parameters
    ----------
    lw : scalar
        laser linewidth.
    Nsamples : scalar
        number of samples to be draw.
    Ts : scalar
        sampling period.
    seed : int, optional
        Seed for the random number generator.

    Returns
    -------
    phi : np.array
        realization of the phase noise process.

    Notes
    -----
    The phase noise of a laser with linewidth :math:`\Delta\nu` is modeled as a Wiener
    process (random walk), whose increments over a sampling period :math:`T_s` are
    independent zero-mean Gaussian random variables:

    .. math::
        \phi[k+1] = \phi[k] + \Delta_k, \qquad
        \Delta_k \sim \mathcal{N}\left(0,\, \sigma^2\right), \qquad
        \sigma^2 = 2\pi\Delta\nu T_s, \tag{1}

    with :math:`\phi[0] = 0`. The variance of the phase difference accumulated over an
    interval :math:`\tau` grows linearly with it, :math:`2\pi\Delta\nu|\tau|`, and the
    corresponding optical field :math:`e^{j\phi(t)}` has a Lorentzian power spectral
    density with full width at half maximum equal to :math:`\Delta\nu`.

    References
    ----------
    [1] M. Seimetz, High-Order Modulation for Optical Fiber Transmission. em Springer Series in Optical Sciences. Springer Berlin Heidelberg, 2009.

    """
    if seed is not None:
        np.random.seed(seed)

    sigma2 = 2 * np.pi * lw * Ts
    phi = np.zeros(Nsamples)

    for ind in range(Nsamples - 1):
        phi[ind + 1] = phi[ind] + np.random.normal(0, np.sqrt(sigma2))

    return phi


def movingAverage(x, N):
    r"""
    Calculate the sliding window moving average of a 2D NumPy array along each column.

    Parameters
    ----------
    x : np.array
        Input 2D array with shape (M, N), where M is the number of samples and N is the number of columns.
    N : int
        Size of the sliding window.

    Returns
    -------
    np.array
        2D array containing the sliding window moving averages along each column.

    Notes
    -----
    The function pads the signal with zeros at both ends to compensate for the lag between the output
    of the moving average and the original signal.

    The moving average over a window of :math:`N` samples centered at each output
    sample is the finite impulse response (FIR) filter with :math:`N` equal coefficients
    :math:`1/N`,

    .. math::
        y[n] = \frac{1}{N}\sum_{k=-\lfloor N/2 \rfloor}^{N - 1 - \lfloor N/2 \rfloor}
        x[n+k], \tag{1}

    with :math:`x[n] = 0` outside the signal (zero padding at the edges).
    """
    try:
        x.shape[1]
        input1D = False
    except IndexError:
        x = x.reshape(len(x), 1)
        input1D = True

    nCol = x.shape[1]
    y = np.zeros(x.shape, dtype=x.dtype)

    startInd = N // 2

    endInd = -N // 2 + 1 if N % 2 else -N // 2
    for indCol in range(nCol):
        # Pad the signal with zeros at both ends
        xPad = np.pad(x[:, indCol], (N // 2, N // 2), mode="constant")

        # Calculate moving average using convolution
        h = np.ones(N) / N
        # ma = np.convolve(xPad, h, "same")
        ma = signal.fftconvolve(xPad, h, "same")
        y[:, indCol] = ma[startInd:endInd]

    if input1D:
        y = y.flatten()

    return y


def delaySignal(sig, delay, Fs=1, NFFT=1024):
    r"""
    Apply a time delay to a signal sampled at fs samples per second using FFT/IFFT algorithms.

    Parameters
    ----------
    sig : np.array
        The input signal.
    delay : float
        The time delay to apply to the signal (in seconds).
    Fs : float
        Sampling frequency of the signal (in samples per second). Default is 1.
    NFFT : int, optional
        FFT size to be used. Must be greater than the length of the filter.
        If None, it will be set to the next power of 2 greater than or equal
        to the length of the (zero-padded) signal. Default is 1024.

    Returns
    -------
    np.array
        The delayed signal, with the same length as `sig`. If `delay` is zero,
        a copy of `sig` is returned.

    Notes
    -----
    A time delay :math:`\tau` corresponds to a linear phase in the frequency domain,

    .. math::
        y(t) = x(t - \tau) \quad \Longleftrightarrow \quad
        Y(f) = X(f)\, e^{-j2\pi f\tau}, \tag{1}

    which holds for any real :math:`\tau`, including fractions of the sampling period.
    The frequency response in Eq. (1) is applied by blockwise fast Fourier transform (FFT)
    convolution (overlap-and-save, see :func:`blockwiseFFTConv`), after zero padding the signal
    to avoid the circular wrap-around of the delayed samples.
    """
    if delay == 0:
        # nothing to delay: return a copy with the same output dtype
        return sig.astype(np.result_type(sig.dtype, np.float64))

    # Calculate the length of the signal
    N = len(sig)

    # Calculate the length of zero padding needed
    padLen = int(np.ceil(np.abs(delay * Fs)))

    # Zero-pad the signal to avoid circular shift (plus one sample to hold the
    # extra one-sample delay of the even-length frequency-domain filter)
    sigPad = np.pad(sig, (0, padLen + 1), mode="constant")

    if NFFT is None:
        NFFT = 2 ** int(np.ceil(np.log2(N + padLen + 1)))

    # Compute the frequency vector
    freq = fftfreq(NFFT // 2, d=1 / Fs)

    # Apply the phase shift corresponding to the time delay
    H = np.exp(-1j * 2 * np.pi * freq * delay)
    delayedSig = blockwiseFFTConv(sigPad, H, NFFT=NFFT, freqDomainFilter=True)

    # discard the extra one-sample filter delay
    return delayedSig[1 : N + 1]


def iqMixing(sig, param):
    r"""
    Add IQ mixing to a signal.

    Parameters
    ----------
    sig : np.array
        Input signal.
    param : optic.utils.parameters object
        Parameters of IQ mixing.

        param.ampImb : Amplitude imbalance parameter in dB.[default: 0 dB]
        param.phaseImb : Phase imbalance parameter (in radians).[default: 0 rad]
        param.timeSkew : delay between I and Q components. [default: 0 s]
        param.Fs : simulation sampling frequency. [default: None]

    Returns
    -------
    np.array
        IQ-mixed signal.

    Notes
    -----
    Imperfections of the in-phase (I) and quadrature (Q) branches of a receiver
    front-end are modeled as follows. For an input :math:`s = I + jQ`, an amplitude
    imbalance :math:`\epsilon` and a phase imbalance :math:`\phi` between the
    branches result in

    .. math::
        y_I = (1-\epsilon)\left[I\cos\frac{\phi}{2} - Q\sin\frac{\phi}{2}\right], \qquad
        y_Q = (1+\epsilon)\left[Q\cos\frac{\phi}{2} - I\sin\frac{\phi}{2}\right], \tag{1}

    where :math:`\epsilon = 10^{A_{dB}/20} - 1` is obtained from the amplitude
    imbalance in dB. Equivalently, in complex notation, the in-phase/quadrature (IQ) imbalance
    adds an image of the complex conjugate of the signal,

    .. math::
        y = k_1 s + k_2 s^*, \tag{2}

    with :math:`k_1 = \left[(1-\epsilon)e^{j\phi/2} + (1+\epsilon)e^{-j\phi/2}\right]/2`
    and :math:`k_2 = \left[(1-\epsilon)e^{-j\phi/2} - (1+\epsilon)e^{j\phi/2}\right]/2`.
    Finally, a time skew :math:`\tau` between the branches is applied by advancing the
    I component and delaying the Q component by :math:`\tau/2`. An ideal front-end, without
    imbalances and skew, does not change the signal, and a copy of it is returned.
    """
    # check input parameters
    ampImb = getattr(param, "ampImb", 0)
    phaseImb = getattr(param, "phaseImb", 0)
    timeSkew = getattr(param, "timeSkew", 0)
    Fs = getattr(param, "Fs", None)

    if Fs is None:
        logg.error("Sampling frequency not provided.")

    if ampImb == 0 and phaseImb == 0 and timeSkew == 0:
        # ideal front-end: return a copy with the same output dtype
        return sig.astype(np.complex128)

    # IQ-imbalance
    ampImb = 10 ** (ampImb / 20) - 1  # convert from dB to linear scale
    k1 = (1 - ampImb) * np.exp(1j * phaseImb / 2) / 2 + (1 + ampImb) * np.exp(
        -1j * phaseImb / 2
    ) / 2
    k2 = (1 - ampImb) * np.exp(-1j * phaseImb / 2) / 2 - (1 + ampImb) * np.exp(
        1j * phaseImb / 2
    ) / 2
    sig_ = k1 * sig + k2 * np.conj(sig)

    # IQ-skew
    delay = timeSkew / 2
    sI = delaySignal(np.real(sig_), -delay, Fs).real
    sQ = delaySignal(np.imag(sig_), delay, Fs).real

    return sI + 1j * sQ


def compensateIQSkew(sigIn, timeSkew, Fs=1):
    r"""
    Compensate the time skew of the Q component of each mode, taking the I component as reference.

    Parameters
    ----------
    sigIn : np.array
        Input signal, with shape (nSamples,) or (nSamples, nModes).
    timeSkew : float or np.array
        Delay of the Q component with respect to the I component of each mode, in
        seconds (or in samples if `Fs` = 1). A positive value means that Q lags I.
        A scalar is applied to all modes.
    Fs : float, optional
        Sampling frequency of the signal [Hz]. Default is 1.

    Returns
    -------
    sigOut : np.array
        Signal with the I components unchanged and the Q components advanced by
        `timeSkew`, with the same shape as `sigIn`.

    Notes
    -----
    For each mode, the output is

    .. math::
        y(t) = s_I(t) + j\, s_Q(t + \tau), \tag{1}

    where :math:`\tau` is the time skew of that mode. The integer part of the skew
    (in samples) is applied by shifting the samples, and the fractional part with
    :func:`delaySignal`, so that arbitrarily large skews can be handled. The last
    (or first, for negative skews) :math:`\lceil|\tau| F_s\rceil` samples of the Q
    component are not available and are filled with zeros. With the convention of
    :func:`iqMixing`, compensating a skew equal to its `timeSkew` parameter aligns
    the Q component to the I component.
    """
    input1D = sigIn.ndim == 1
    sig = sigIn.reshape(-1, 1) if input1D else sigIn
    nSamples, nModes = sig.shape

    timeSkew = np.broadcast_to(np.atleast_1d(np.asarray(timeSkew, dtype=float)), (nModes,))

    sigOut = np.array(sig, dtype=complex, copy=True)

    for k in range(nModes):
        d = timeSkew[k] * Fs  # skew in samples
        dInt = int(np.round(d))
        dFrac = d - dInt

        sQ = np.imag(sig[:, k]).astype(float)
        sQ_ = np.zeros(nSamples)
        # integer part: sQ_[n] = sQ[n + dInt]
        if dInt >= 0:
            sQ_[: nSamples - dInt] = sQ[dInt:]
        else:
            sQ_[-dInt:] = sQ[: nSamples + dInt]
        # fractional part: advance by dFrac samples
        if dFrac != 0:
            sQ_ = delaySignal(sQ_, -dFrac, 1).real

        sigOut[:, k] = np.real(sig[:, k]) + 1j * sQ_

    if input1D:
        sigOut = sigOut.flatten()

    return sigOut


def blockwiseFFTConv(x, h, NFFT=None, freqDomainFilter=False):
    r"""
    Blockwise convolution in the frequency domain using the overlap-and-save FFT method.

    Parameters
    ----------
    x : np.array
        Input signal.
    h : np.array
        Filter impulse response.
    NFFT : int, optional
        FFT size to be used. Must be greater than the length of the filter.
        If None, it will be set to the next power of 2 greater than or equal
        to the length of the filter. Default is None.
    freqDomainFilter : bool, optional
        If True, `h` is assumed to be the frequency response of the filter.
        If False, the FFT of `h` will be computed. Default is False.

    Returns
    -------
    y : np.array
        The filtered output signal.

    Notes
    -----
    Long convolutions are computed in the frequency domain with the overlap-and-save
    method. The input is split into overlapping blocks of :math:`N_{FFT}` samples, each
    one sharing its first :math:`K-1` samples with the previous block, where :math:`K`
    is the length of the filter impulse response. For each block :math:`b`,

    .. math::
        y_b = \mathrm{IDFT}\left\{\mathrm{DFT}\{x_b\} \cdot H\right\}, \tag{1}

    where :math:`H` is the :math:`N_{FFT}`-point discrete Fourier transform (DFT) of the
    zero-padded impulse response. The first :math:`K-1` samples of :math:`y_b` are corrupted by
    the circular wrap-around of the DFT and are discarded, while the remaining
    :math:`N_{FFT} - K + 1` samples are equal to the linear convolution and are concatenated to
    form the output. The filter delay :math:`\lfloor (K-1)/2 \rfloor` is compensated. The
    computational cost grows as :math:`\mathcal{O}(N\log N_{FFT})` instead of
    :math:`\mathcal{O}(NK)` for the direct convolution.

    The blocks are the rows of a matrix, e.g. for :math:`N_{FFT} = 4` and :math:`K = 3`, with
    :math:`N_{FFT} - K + 1 = 2` new samples per block,

    .. math::
        \begin{bmatrix} x_0 & x_1 & x_2 & x_3 \\ x_2 & x_3 & x_4 & x_5 \\
        x_4 & x_5 & x_6 & x_7 \end{bmatrix}, \tag{2}

    so that a single call calculates the fast Fourier transforms (FFTs) of many rows, in
    parallel. The rows are processed in batches that fit in the cache memory of the processor.
    """
    sigLen = len(x)  # length of the input signal
    K = len(h)  # length of the filter impulse response
    D = (K - 1) // 2  # filter delay

    if NFFT is None:
        NFFT = 2 ** int(np.ceil(np.log2(np.max([sigLen, K]))))

    if NFFT >= K:
        d = NFFT - K + 1  # block length required
    else:
        logg.error("FFT size is smaller than filter length")

    if freqDomainFilter:
        # Assumes h is frequency response centered at DC
        h = np.pad(fftshift(ifft(h)), (0, NFFT - K), mode="constant")
    else:
        h = np.pad(h, (0, NFFT - K), mode="constant")

    H = spfft.fft(h)  # frequency response

    discard = K - 1  # number of samples to be discarded after IFFT (overlap samples)
    numBlocks = int(
        np.ceil((sigLen + K - 1) / d)
    )  # total number of FFT blocks to be processed

    padLen = numBlocks * d + discard - sigLen

    # pad signal with padLen zeros + D zeros (to compensate for filter delay)
    x = np.pad(x, (discard, padLen + D), mode="constant")

    # pre-allocate output
    y = np.zeros(numBlocks * d, dtype="complex")

    # overlapping blocks, one per row (it is a view: the samples are not copied)
    xBlocks = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::d][:numBlocks]
    yBlocks = y.reshape(numBlocks, d)

    batchLen = max(1, 2**16 // NFFT)  # blocks processed by each call of the FFT
    workers = 4  # more than a few threads are limited by the access to the memory

    for start in range(0, numBlocks, batchLen):
        batch = slice(start, start + batchLen)
        # compute the FFT of the blocks
        X = spfft.fft(xBlocks[batch], axis=1, workers=workers)
        # frequency domain multiplication and IFFT
        yBlk = spfft.ifft(X * H, axis=1, workers=workers, overwrite_x=True)
        # save valid part of the blocks
        yBlocks[batch] = yBlk[:, discard:]

    if np.iscomplexobj(x) and np.any(x.imag):
        return y[D : D + sigLen]
    else:
        return y[D : D + sigLen].real


@njit(cache=True)
def freqShift(x, deltaF, Fs):
    r"""
    Frequency shift of a signal.

    Parameters
    ----------
    x : np.array
        Input signal, with a single mode.
    deltaF : float
        Frequency shift (Hz).
    Fs : float
        Sampling frequency (Hz).

    Returns
    -------
    y : np.array
        Frequency shifted signal.

    Notes
    -----
    A frequency shift :math:`\Delta f` is the multiplication by a complex exponential
    (modulation theorem),

    .. math::
        y[n] = x[n]\, e^{j2\pi\Delta f\, n/F_s}
        \quad \Longleftrightarrow \quad
        Y(f) = X(f - \Delta f), \tag{1}

    where :math:`F_s` is the sampling frequency.

    To calculate only a few exponentials, the signal is divided into blocks of :math:`L`
    samples. With :math:`n = n_0 + k`, where :math:`n_0` is the first sample of the block,

    .. math::
        e^{j\omega n} = e^{j\omega n_0}\, e^{j\omega k}, \quad k = 0, \ldots, L - 1, \tag{2}

    where :math:`\omega = 2\pi\Delta f/F_s`, and the second factor is a table shared by all
    the blocks.
    """
    blockLen = 1024
    omega = 2 * np.pi * deltaF / Fs
    table = np.exp(1j * omega * np.arange(blockLen))
    y = np.empty(len(x), dtype=np.complex128)

    for start in range(0, len(x), blockLen):
        rotStart = np.exp(1j * omega * start)
        for k in range(min(blockLen, len(x) - start)):
            y[start + k] = x[start + k] * (rotStart * table[k])

    return y


@njit(parallel=True, fastmath=True, cache=True)
def peakAmplitude(x):
    r"""
    Calculate the peak amplitude of each mode of a signal.

    Parameters
    ----------
    x : np.array
        Signal, with shape (nSamples, nModes).

    Returns
    -------
    peak : np.array
        Maximum of :math:`|x[n]|` of each mode.

    Notes
    -----
    The maximum of :math:`|x[n]|^2` is found first, so that only one square root is
    calculated per mode. The samples are processed in parallel.
    """
    nSamples, nModes = x.shape
    peak = np.zeros(nModes)

    for indMode in range(nModes):
        maxPower = 0.0
        for n in prange(nSamples):
            maxPower = max(
                maxPower, x[n, indMode].real ** 2 + x[n, indMode].imag ** 2
            )
        peak[indMode] = np.sqrt(maxPower)

    return peak


@njit(parallel=True, fastmath=True, cache=True)
def addWDMChannel(sigWDM, sigCh, phase, deltaF, Fs, power):
    r"""
    Add a channel to a WDM signal, with a given power and carrier.

    Parameters
    ----------
    sigWDM : complex-valued np.array
        WDM signal, with shape (nSamples, nModes), modified in place.
    sigCh : np.array
        Baseband signal of the channel, with the same shape of `sigWDM`.
    phase : np.array
        Phase noise of the carrier [rad], with shape (nSamples,).
    deltaF : float
        Frequency of the carrier, relative to the center of the WDM signal [Hz].
    Fs : float
        Sampling frequency [Hz].
    power : float
        Average power of the channel in each mode [W].

    Notes
    -----
    Each mode :math:`s[n]` of the channel is normalized, multiplied by the field of its
    carrier, and added to the wavelength division multiplexing (WDM) signal,

    .. math::
        E_{WDM}[n] \leftarrow E_{WDM}[n] + \sqrt{\frac{P}{P_s}}\,s[n]\,
        e^{j\left(\phi[n] + 2\pi\Delta f\,n/F_s\right)}, \qquad
        P_s = \frac{1}{N}\sum_{n=0}^{N-1}|s[n]|^2. \tag{1}

    The samples are processed in parallel, and all the operations of Eq. (1) are done in a
    single pass. With NumPy, each operation would create another array with the length of
    the signal, and the access to the memory would take longer than the calculations.
    """
    nSamples, nModes = sigCh.shape
    omega = 2 * np.pi * deltaF / Fs
    gain = np.zeros(nModes)

    for indMode in range(nModes):
        energy = 0.0
        for n in prange(nSamples):
            energy += sigCh[n, indMode].real ** 2 + sigCh[n, indMode].imag ** 2
        gain[indMode] = np.sqrt(power * nSamples / energy)

    for n in prange(nSamples):
        carrier = np.exp(1j * (phase[n] + omega * n))
        for indMode in range(nModes):
            sigWDM[n, indMode] += gain[indMode] * sigCh[n, indMode] * carrier


@njit(parallel=True, cache=True)
def calcMZM(sigIn, Vpi, u, Vb, ER):
    r"""
    Fast function to calculate the Mach-Zehnder modulator (MZM) model.

    Parameters
    ----------
    sigIn : np.array or float
        Complex-valued optical input field.
    Vpi : float
        Half-wave voltage of the MZM.
    u : float
        RF voltage applied to the MZM.
    Vb : float
        DC bias voltage.
    ER : float
        Extinction ratio of the MZM (in dB).

    Returns
    -------
    np.array or float
        Complex-valued optical output field after modulation.

    Notes
    -----
    A Mach-Zehnder modulator (MZM) splits the input field between two arms, applies
    opposite phase shifts :math:`\pm\theta` to them (push-pull operation), and
    recombines the two fields. With the drive voltage :math:`u(t)` and the bias
    :math:`V_b`, the phase shift in each arm is

    .. math::
        \theta(t) = \frac{\pi}{2}\frac{u(t) + V_b}{V_\pi}. \tag{1}

    A finite extinction ratio :math:`\varepsilon = 10^{ER/10}` is modeled by an
    imbalance between the fields of the arms,

    .. math::
        E_{out}(t) = \frac{E_{in}(t)}{2}\left[\sqrt{1+\gamma}\,e^{j\theta(t)}
        + \sqrt{1-\gamma}\,e^{-j\theta(t)}\right], \qquad
        \gamma = \frac{2\sqrt{\varepsilon}}{\varepsilon + 1}, \tag{2}

    which can be written as

    .. math::
        E_{out}(t) = E_{in}(t)\left[c_I\cos\theta(t) + jc_Q\sin\theta(t)\right], \qquad
        c_{I,Q} = \frac{\sqrt{1+\gamma} \pm \sqrt{1-\gamma}}{2}. \tag{3}

    The ratio between the maximum and the minimum output powers is
    :math:`c_I^2/c_Q^2 = \varepsilon`. For an infinite extinction ratio,
    :math:`c_I = 1` and :math:`c_Q = 0`, and Eq. (3) reduces to the transfer function
    of the ideal MZM, :math:`E_{out} = E_{in}\cos\theta`.

    Numba calculates the samples of the arrays in parallel.

    References
    ----------
    [1] Y. Yamaguchi, et al, "Precise Optical Modulation Using Extinction-Ratio and Chirp Tunable Single-Drive Mach–Zehnder Modulator," Journal of Lightwave Technology, vol. 35, no. 21, pp. 4781-4788, 1 Nov.1, 2017,

    [2] Seimetz, M., High-Order Modulation for Optical Fiber Transmission. Springer Series in Optical Sciences. Springer Berlin Heidelberg, 2009.
    """
    # convert extinction ratio from dB to linear scale
    erLin = 10 ** (ER / 10)
    gamma = 2 * np.sqrt(erLin) / (erLin + 1)

    # The two arms apply opposite phase shifts +-theta, with amplitudes sqrt(1 ± gamma):
    # [sqrt(1 + gamma) * exp(j*theta) + sqrt(1 - gamma) * exp(-j*theta)] / 2
    # = cI * cos(theta) + j * cQ * sin(theta)
    cI = (np.sqrt(1 + gamma) + np.sqrt(1 - gamma)) / 2
    cQ = (np.sqrt(1 + gamma) - np.sqrt(1 - gamma)) / 2
    theta = (u + Vb) / (2 * Vpi) * np.pi

    return sigIn * (cI * np.cos(theta) + 1j * cQ * np.sin(theta))


@njit(cache=True)
def calcPM(sigIn, Vpi, u):
    r"""
    Fast function to calculate the phase modulator (PM) model.

    Parameters
    ----------
    sigIn : np.array or float
        Complex-valued optical input field.
    Vpi : float
        Half-wave voltage of the PM.
    u : float
        Driving voltage applied to the PM.

    Returns
    -------
    np.array or float
        Complex-valued optical output field after modulation.

    Notes
    -----
    An optical phase modulator (PM) driven by the voltage :math:`u(t)` imposes a phase
    shift proportional to it,

    .. math::
        E_{out}(t) = E_{in}(t)\exp\left[j\pi\frac{u(t)}{V_\pi}\right], \tag{1}

    where :math:`V_\pi` is the voltage that produces a phase shift of :math:`\pi` rad.

    References
    ----------
    [1] Seimetz, M., High-Order Modulation for Optical Fiber Transmission. Springer Series in Optical Sciences. Springer Berlin Heidelberg, 2009.

    """
    phi = (u / Vpi) * np.pi

    return sigIn * (np.cos(phi) + 1j * np.sin(phi))  # sigIn * exp(j*phi)


@njit(fastmath=True, cache=True)
def levinson(r, nTaps):
    r"""
    Levinson-Durbin algorithm

    Parameters
    ----------
    r : np.array
        Autocorrelation coefficients of the signal, where r[0] is the zero-lag autocorrelation and r[k] is the autocorrelation at lag k.
    nTaps : int
        The order of the whitening filter (number of coefficients to estimate).

    Returns
    -------
    a : np.array
        The coefficients of the whitening filter of length nTaps, where a[0] is
        the leading coefficient (usually 1) and a[1], a[2], ..., a[nTaps-1] are the estimated filter coefficients.

    Notes
    -----
    The Levinson-Durbin algorithm is an efficient method for solving the Toeplitz system of equations that arises in linear prediction and filter design.
    The resulting coefficients can be used to design a whitening filter that decorrelates the input signal.

    In linear prediction of order :math:`p = n_{Taps} - 1`, the prediction error
    filter :math:`A(z) = \sum_{k=0}^{p} a_k z^{-k}`, with :math:`a_0 = 1`, minimizes the
    power of :math:`e[n] = \sum_{k=0}^{p} a_k x[n-k]`. Its coefficients satisfy the
    Yule-Walker (normal) equations, whose matrix is Toeplitz and Hermitian,

    .. math::
        \sum_{k=1}^{p} a_k\, r[i-k] = -r[i], \qquad i = 1, \ldots, p, \tag{1}

    where :math:`r[k]` is the autocorrelation of :math:`x[n]`. The Levinson-Durbin
    recursion solves Eq. (1) in :math:`\mathcal{O}(p^2)` operations, increasing the
    order one step at a time. Starting from :math:`E_0 = r[0]`, for
    :math:`i = 1, \ldots, p`:

    .. math::
        k_i = -\frac{r[i] + \sum_{j=1}^{i-1} a_j^{(i-1)}\, r[i-j]}{E_{i-1}}, \tag{2}

    .. math::
        a_j^{(i)} = a_j^{(i-1)} + k_i\, a_{i-j}^{(i-1)*}, \quad j = 1, \ldots, i-1,
        \qquad a_i^{(i)} = k_i, \tag{3}

    .. math::
        E_i = \left(1 - |k_i|^2\right) E_{i-1}, \tag{4}

    where :math:`k_i` are the reflection coefficients and :math:`E_i` is the
    prediction error power of order :math:`i`.

    References
    ----------
    [1] Levinson, N., The Wiener RMS error criterion in filter design. Journal of Mathematics and Physics, 25(1-4), 261-278, 1947.

    [2] Durbin, J., The fitting of time-series models. Review of the International Statistical Institute, 28(3), 233-244, 1960.
    """
    a = np.zeros(nTaps, dtype=r.dtype)
    e = r[0]
    a[0] = 1.0

    for i in range(1, nTaps):
        acc = 0
        for j in range(1, i):
            acc += a[j] * r[i - j]

        k = -(r[i] + acc) / e

        aNew = a.copy()
        for j in range(1, i):
            aNew[j] += k * np.conj(a[i - j])

        aNew[i] = k
        a = aNew
        e *= 1 - np.abs(k) ** 2

    return a


@njit(fastmath=True, cache=True)
def autocorr(x, nTaps):
    r"""
    Estimate the autocorrelation coefficients of a signal x up to lag nTaps-1.

    Parameters
    ----------
    x : np.array
        The input signal for which to estimate the autocorrelation coefficients.
    nTaps : int
        The number of autocorrelation coefficients to estimate (lags from 0 to nTaps-1).
    Returns
    -------
    r : np.array
        An array of length nTaps containing the estimated autocorrelation coefficients, where r[k] is the autocorrelation at lag k.

    Notes
    -----
    The autocorrelation coefficients are estimated using the unbiased estimator, which normalizes the sum of products by the number of terms that contribute to each lag. This provides a more accurate estimate of the autocorrelation, especially for larger lags.

    Explicitly, the estimate at lag :math:`k` is

    .. math::
        \hat{r}[k] = \frac{1}{N-k}\sum_{n=k}^{N-1} x[n]\, x^*[n-k],
        \qquad k = 0, \ldots, n_{Taps}-1, \tag{1}

    where :math:`N` is the length of the signal.

    References
    ----------

    [1] Gallager, R. G., Introduction to Random Signals and Applied Kalman Filtering. John Wiley & Sons, 2010.
    """
    N = len(x)
    r = np.zeros(nTaps)

    for k in range(nTaps):
        for n in range(k, N):
            r[k] += x[n] * np.conj(x[n - k])

        r[k] /= N - k

    return r


@njit(cache=True)
def estimateWhiteningFilter(x, nTaps):
    r"""
    Estimate the coefficients of a whitening filter of order nTaps using the Levinson-Durbin algorithm.

    Parameters
    ----------
    x : np.array
        The input signal from which to estimate the autocorrelation.
    nTaps : int
        The order of the whitening filter (number of coefficients).
    Returns
    -------
    w : np.array
        The coefficients of the whitening filter of length nTaps, where w[0] is the leading coefficient (usually 1).

    Notes
    -----
    The whitening filter is the prediction error filter of the signal: the
    autocorrelation of :math:`x[n]` is estimated with :func:`autocorr`, and the
    coefficients :math:`a_k` are obtained by solving the Yule-Walker equations with
    the Levinson-Durbin recursion (:func:`levinson`). The output of the filter,

    .. math::
        e[n] = \sum_{k=0}^{n_{Taps}-1} a_k\, x[n-k], \qquad a_0 = 1, \tag{1}

    is the prediction error, which is approximately white when the filter order is
    large enough to capture the correlation of :math:`x[n]`.

    References
    ----------
    [1] Levinson, N., The Wiener RMS error criterion in filter design. Journal of Mathematics and Physics, 25(1-4), 261-278, 1947.

    [2] Durbin, J., The fitting of time-series models. Review of the International Statistical Institute, 28(3), 233-244, 1960.
    """
    r = autocorr(x, nTaps)
    w = levinson(r, nTaps)
    return w


@njit(fastmath=True, cache=True)
def mthPower(sigIn, M, Nfft):
    """
    Calculate the M-th power of each mode of a signal, padded with zeros.

    The modes are normalized by their peak amplitudes, so that the result can be stored
    in single precision without overflow for any M. This does not affect the location
    of the spectral peaks.

    Parameters
    ----------
    sigIn : complex-valued np.array
        Input signal, with shape (nSymbols, nModes).
    M : int
        Power order.
    Nfft : int
        Length of the output.

    Returns
    -------
    complex-valued np.array
        M-th power of the signal, with shape (nModes, Nfft).
    """
    nSymbols, nModes = sigIn.shape
    sigPow = np.zeros((nModes, Nfft), dtype=np.complex64)

    for indMode in range(nModes):
        peak = 0.0
        for k in range(nSymbols):
            peak = max(peak, sigIn[k, indMode].real ** 2 + sigIn[k, indMode].imag ** 2)
        scale = 1 / np.sqrt(peak) if peak > 0 else 1.0

        for k in range(nSymbols):
            # exponentiation by squaring
            base = complex(sigIn[k, indMode]) * scale
            power = 1.0 + 0.0j
            exponent = M
            while exponent > 1:
                if exponent & 1:
                    power *= base
                base *= base
                exponent >>= 1
            sigPow[indMode, k] = power * base

    return sigPow


@njit(fastmath=True, cache=True)
def spectralPeak(spectrum):
    """
    Find the index of the largest magnitude of each row of a spectrum.

    Parameters
    ----------
    spectrum : complex-valued np.array
        Spectra, with shape (nModes, Nfft).

    Returns
    -------
    int np.array
        Index of the peak of each mode.
    """
    nModes, Nfft = spectrum.shape
    indPeak = np.zeros(nModes, dtype=np.int64)

    for indMode in range(nModes):
        peak = -1.0
        for k in range(Nfft):
            mag = spectrum[indMode, k].real ** 2 + spectrum[indMode, k].imag ** 2
            if mag > peak:
                peak = mag
                indPeak[indMode] = k

    return indPeak


def checkModulatorInputs(Ei, u):
    """
    Check the inputs of the optical modulator models.

    Parameters
    ----------
    Ei : scalar or np.array
        Optical field at the input of the modulator.
    u : scalar or np.array
        Electrical driving signal.

    Returns
    -------
    Ei : scalar or np.array
        Optical field (scalar fields are kept as scalars, since calcPM and
        calcMZM broadcast them to the shape of u).
    u : np.array
        Electrical driving signal as an array.

    """
    try:
        u.shape
    except AttributeError:
        u = np.array([u])

    if np.ndim(Ei) == 0:
        Ei = Ei[()] if isinstance(Ei, np.ndarray) else Ei  # 0-d array -> scalar
    else:
        assert Ei.shape == u.shape, "Ei and u need to have the same dimensions"

    return Ei, u


def toColumns(x):
    """
    Arrange a signal in columns, one per signal mode.

    Parameters
    ----------
    x : np.array
        Signal with one mode (1D array), or with the modes in the rows or in the columns. The
        largest dimension of 2D arrays is assumed to be the time.

    Returns
    -------
    np.array
        Signal with shape (nSymbols, nModes).

    Examples
    --------
    >>> toColumns(np.zeros(100)).shape, toColumns(np.zeros((2, 100))).shape
    ((100, 1), (100, 2))
    """
    x = np.asarray(x)
    if x.ndim == 1:
        return x.reshape(-1, 1)
    return x.T if x.shape[1] > x.shape[0] else x


def compensateGain(rx, tx):
    r"""
    Compensate a constant complex gain between the received and the transmitted symbols.

    Parameters
    ----------
    rx, tx : np.array
        Received and transmitted symbols of one signal mode.

    Returns
    -------
    np.array
        Received symbols multiplied by :math:`\hat{h} = \frac{1}{N}\sum_k x[k]/y[k]`, where
        :math:`y[k]` are the received and :math:`x[k]` the transmitted symbols.
    """
    return np.mean(tx / rx) * rx


def alignSymbols(rx, tx, constType):
    """
    Align the received with the transmitted symbols and normalize both to unit power.

    Parameters
    ----------
    rx, tx : np.array
        Received and transmitted symbols, which are not modified (see :func:`toColumns` for
        the accepted shapes).
    constType : string
        Modulation type. A constant complex gain (scaling and phase rotation) is only
        compensated for 'qam' and 'psk'.

    Returns
    -------
    rx, tx : np.array
        Aligned symbols with unit power in each mode, with shape (nSymbols, nModes).
    """
    rx, tx = toColumns(rx), toColumns(tx)

    rxAligned, txAligned = [], []
    for k in range(tx.shape[1]):
        rxMode, txMode = rx[:, k], tx[:, k]
        if constType in ["qam", "psk"]:
            rxMode = compensateGain(rxMode, txMode)
        rxAligned.append(pnorm(rxMode))
        txAligned.append(pnorm(txMode))

    return np.column_stack(rxAligned), np.column_stack(txAligned)
