"""
=============================================================================
DSP algorithms for clock and timing recovery (:mod:`optic.dsp.clockRecovery`)
=============================================================================

.. autosummary::
   :toctree: generated/
   :nosignatures:

   farrowCubicInterpolator -- Cubic interpolation of a signal between two samples (Farrow structure).
   lagrangeInterpolator    -- Interpolate a signal between two samples with a Lagrange polynomial of any order.
   interpSignal            -- Interpolate a signal with a given delay for each sample.
   tedGardner              -- Calculate the timing error using the Gardner timing error detector.
   tedGardnerNyquist       -- Modified Gardner timing error detector for Nyquist pulses.
   gardnerLoop             -- Run the timing recovery loop over the samples of one mode.
   gardnerClockRecovery    -- Perform clock recovery using Gardner's algorithm with a loop PI filter.
   calcClockDrift          -- Estimate the clock drift from the delays fed to the interpolator.
"""

import logging as logg

import numpy as np
from numba import njit


@njit(cache=True)
def farrowCubicInterpolator(mu, x):
    r"""
    Interpolate a signal between two samples using the cubic Farrow interpolator.

    Parameters
    ----------
    mu : float
        Normalized time (0 <= mu < 1), measured from the sample x[1].
    x : np.array
        Four consecutive samples of the signal.

    Returns
    -------
    float or complex
        Interpolated value at the time mu.

    Notes
    -----
    The interpolated value is between the samples :math:`x[1]` (:math:`\mu = 0`) and
    :math:`x[2]` (:math:`\mu = 1`), and is given by the cubic polynomial

    .. math::
        y(\mu) = a_0\mu^3 + a_1\mu^2 + a_2\mu + a_3, \tag{1}

    which passes through the four samples (cubic Lagrange interpolation). Its coefficients
    are

    .. math::
        :nowrap:

        \begin{equation}
            \begin{aligned}
                a_0 &= -\tfrac{1}{6}x[0] + \tfrac{1}{2}x[1] - \tfrac{1}{2}x[2] + \tfrac{1}{6}x[3], \\
                a_1 &= \tfrac{1}{2}x[0] - x[1] + \tfrac{1}{2}x[2], \\
                a_2 &= -\tfrac{1}{3}x[0] - \tfrac{1}{2}x[1] + x[2] - \tfrac{1}{6}x[3], \\
                a_3 &= x[1].
            \end{aligned} \tag{2}
        \end{equation}

    The samples :math:`x[0], \ldots, x[3]` are at the times :math:`\mu = -1, 0, 1` and
    :math:`2`. The interpolation is only used in the central interval, where its error is
    the smallest. In the Farrow structure, the coefficients depend only on the samples.
    Hence, :math:`\mu` can be changed at every output sample without designing a new filter.

    For example, for x = [0, 1, 2, 3] and mu = 0.25, the coefficients are
    a0 = 0, a1 = 0, a2 = 1 and a3 = 1, and the interpolated value is 1.25.

    References
    ----------
    [1] H. Meyr, M. Moeneclaey, e S. A. Fechtel, Digital Communication Receivers: Synchronization, Channel Estimation, and Signal Processing. Wiley, 1998.
    """
    a0 = -x[0] / 6 + x[1] / 2 - x[2] / 2 + x[3] / 6
    a1 = x[0] / 2 - x[1] + x[2] / 2
    a2 = -x[0] / 3 - x[1] / 2 + x[2] - x[3] / 6
    a3 = x[1]

    return a0 * mu**3 + a1 * mu**2 + a2 * mu + a3


@njit(cache=True)
def lagrangeInterpolator(mu, x):
    r"""
    Interpolate a signal between its two central samples using a Lagrange polynomial.

    Parameters
    ----------
    mu : float
        Normalized time (0 <= mu < 1), measured from the sample x[N/2 - 1].
    x : np.array
        N consecutive samples of the signal, where N is even.

    Returns
    -------
    float or complex
        Interpolated value at the time mu.

    Notes
    -----
    The interpolated value is given by the polynomial of order :math:`N-1` that passes
    through the :math:`N` samples,

    .. math::
        y(\mu) = \sum_{i=0}^{N-1} x[i]\,\ell_i(\mu), \qquad
        \ell_i(\mu) = \prod_{j \neq i}\frac{\mu - t_j}{t_i - t_j}, \qquad
        t_i = i - \frac{N}{2} + 1, \tag{1}

    where :math:`t_i` is the time of the sample :math:`x[i]`. For :math:`N = 4`, it is the
    cubic interpolation of :func:`farrowCubicInterpolator`.

    The interpolation is a filter whose taps are :math:`\ell_i(\mu)`. Ideally, its magnitude
    response is equal to one in the bandwidth of the signal. However, the response decreases with
    the frequency, mainly for :math:`\mu = 0.5`, i.e. halfway between the samples. For
    example, the spectrum of a signal with two samples per symbol extends to about 0.25 of the
    sampling rate. At this frequency, the gain for :math:`\mu = 0.5` is 0.88 with 4 samples and
    0.98 with 8 samples. The more samples are used, the wider is the bandwidth in which the
    interpolation is accurate.

    References
    ----------
    [1] T. I. Laakso, V. Valimaki, M. Karjalainen, e U. K. Laine, “Splitting the unit delay: tools for fractional delay filter design”, IEEE Signal Processing Magazine, vol. 13, nº 1, p. 30–60, jan. 1996, doi: 10.1109/79.482137.
    """
    N = len(x)
    t0 = 1 - N // 2  # time of the first sample

    y = 0.0 * x[0]
    for i in range(N):
        tap = 1.0
        for j in range(N):
            if j != i:
                tap *= (mu - (t0 + j)) / (i - j)
        y += tap * x[i]

    return y


def interpSignal(x, mu):
    """
    Interpolate a signal with a given delay for each sample.

    Parameters
    ----------
    x : np.array
        One-dimensional input signal.
    mu : float or np.array
        Normalized times (0 <= mu < 1), either one value for all the samples or one value
        per sample.

    Returns
    -------
    xInterp : np.array
        Interpolated signal, where xInterp[n] is the value of the signal at the time
        n + mu[n], in samples.

    Notes
    -----
    This function shows the effect of :func:`farrowCubicInterpolator` on a whole signal.
    The first and the last samples are repeated to interpolate the edges.
    """
    mu = np.broadcast_to(mu, len(x))
    xPad = np.pad(x, (1, 2), mode="edge")  # x[n] is in the position n + 1 of xPad

    xInterp = np.zeros(len(x), dtype=np.result_type(x, np.float64))
    for n in range(len(x)):
        xInterp[n] = farrowCubicInterpolator(mu[n], xPad[n : n + 4])

    return xInterp


@njit(cache=True)
def tedGardner(late, middle, early):
    r"""
    Calculate the timing error using the Gardner timing error detector (TED).

    Parameters
    ----------
    late : complex
        Sample at the current symbol instant.
    middle : complex
        Sample halfway between the two symbols.
    early : complex
        Sample at the previous symbol instant.

    Returns
    -------
    float
        Timing error, which is positive if the signal is sampled too late.

    Notes
    -----
    The Gardner timing error detector (TED) works with two samples per symbol. Given the samples
    at the current and at the previous symbol instants, :math:`y_k` (late) and :math:`y_{k-1}`
    (early), and the sample halfway between them, :math:`y_{k-1/2}` (middle), the timing error
    is

    .. math::
        e_k = \mathrm{Re}\left\{y_{k-1/2}^*\left(y_k - y_{k-1}\right)\right\}. \tag{1}

    When a symbol transition occurs, the middle sample is close to zero if the sampling
    instants are correct. Otherwise, its sign relative to the slope of the transition
    indicates whether the sampling is early or late. For example, in a transition from -1
    to +1, a middle sample of 0.2 was taken after the zero crossing. The error is
    0.2 * (1 - (-1)) = 0.4 > 0, i.e. the sampling is late.

    The TED does not depend on symbol decisions and is insensitive to the carrier phase.

    References
    ----------
    [1] F. M. Gardner, “A BPSK/QPSK Timing-Error Detector for Sampled Receivers”, IEEE Transactions on Communications, vol. 34, nº 5, p. 423–429, maio 1986, doi: 10.1109/TCOM.1986.1096561.
    """
    return np.real(np.conj(middle) * (late - early))


@njit(cache=True)
def tedGardnerNyquist(late, middle, early):
    r"""
    Calculate the timing error using a modified Gardner detector for Nyquist pulses.

    Parameters
    ----------
    late : complex
        Sample at the current symbol instant.
    middle : complex
        Sample halfway between the two symbols.
    early : complex
        Sample at the previous symbol instant.

    Returns
    -------
    float
        Timing error, with the same sign convention of :func:`tedGardner`.

    Notes
    -----
    For Nyquist pulses with small roll-off factors, the S-curve of the classical Gardner
    timing error detector (TED) (see :func:`tedGardner`) vanishes. This modified detector uses
    the power of the samples instead,

    .. math::
        e_k = |y_{k-1/2}|^2\left(|y_{k-1}|^2 - |y_k|^2\right), \tag{1}

    where :math:`y_k` (late) and :math:`y_{k-1}` (early) are consecutive symbol-spaced
    samples, and :math:`y_{k-1/2}` (middle) is the sample halfway between them.

    References
    ----------
    [1] F. M. Gardner, “A BPSK/QPSK Timing-Error Detector for Sampled Receivers”, IEEE Transactions on Communications, vol. 34, nº 5, p. 423–429, maio 1986, doi: 10.1109/TCOM.1986.1096561.
    """
    return np.abs(middle) ** 2 * (np.abs(early) ** 2 - np.abs(late) ** 2)


@njit(cache=True)
def gardnerLoop(
    sigIn, SpS=2, kp=1e-3, ki=1e-6, maxPPM=500, isNyquist=True, nTapsInterp=8
):
    r"""
    Run the timing recovery loop over the samples of one mode.

    Parameters
    ----------
    sigIn : np.array
        Received signal of one mode.
    SpS : int
        Samples per symbol of the input signal.
    kp : float
        Proportional gain of the loop filter.
    ki : float
        Integral gain of the loop filter.
    maxPPM : float
        Maximum expected clock deviation in PPM, which gives the maximum output length.
    isNyquist : bool
        If True, use :func:`tedGardnerNyquist`. Otherwise, use :func:`tedGardner`.
    nTapsInterp : int
        Number of samples used in the interpolation (even). The interpolation is cubic
        (:func:`farrowCubicInterpolator`) for 4 samples, and is done by
        :func:`lagrangeInterpolator` for the other values.

    Returns
    -------
    sigOut : np.array
        Recovered signal, with two samples per symbol. The symbols are the even samples.
    muValues : np.array
        Fractional interval used by the interpolator at each output sample.
    tedValues : np.array
        Timing error at the symbols, and zero at the other samples.

    Notes
    -----
    The numerically controlled oscillator (NCO) is a pointer, tNco, to the time of the
    input signal, in samples, at which the next output sample is calculated. The pointer
    is split into the index m of an input sample and the fractional interval mu. For
    example, if tNco = 100.3, the output is the interpolation at 30% of the interval
    between the samples m = 100 and m + 1 = 101.

    The pointer advances by W = SpS/2 samples per output sample, where SpS is the number of
    samples per symbol, i.e. half a symbol, plus the correction given by the loop filter once
    per symbol. A positive timing error means that the signal is sampled too late, hence the
    correction is negative.

    If the clocks have different frequencies, mu increases or decreases slowly. When it
    crosses 1 or 0, the index m automatically skips or repeats one input sample.

    The first two output samples are zeros, such that the output is aligned with the input.
    The loop stops if the pointer leaves the input signal, which happens before the end of
    the signal if the loop diverges.
    """
    nSamples = len(sigIn)

    # Nominal step of the NCO (the TED operates at 2 samples per symbol)
    W = SpS / 2

    # Maximum length of the output, considering the maximum clock deviation
    nOut = int(nSamples / W * (1 + maxPPM / 1e6))

    sigOut = np.zeros(nOut, dtype=np.complex128)
    muValues = np.zeros(nOut, dtype=np.float64)
    tedValues = np.zeros(nOut, dtype=np.float64)

    n = 2  # index of the output sample
    tNco = n * W  # time pointer of the NCO
    intPart = 0.0  # integral part of the loop filter

    # Add zeros to the edges, for the samples used by the interpolator outside of the signal
    half = nTapsInterp // 2
    sigPad = np.zeros(nSamples + 2 * half, dtype=np.complex128)
    sigPad[half : half + nSamples] = sigIn  # sigIn[m] is in the position m + half of sigPad

    # Run while the time pointer is inside the input signal
    while 1 <= tNco < nSamples - 2 and n < nOut:
        # Split the NCO time into the base index (m) and the fractional interval (mu)
        m = int(np.floor(tNco))
        mu = tNco - m

        # Interpolate the signal at the current NCO time
        samples = sigPad[m + 1 : m + 1 + nTapsInterp]  # from m - half + 1 to m + half
        if nTapsInterp == 4:
            sigOut[n] = farrowCubicInterpolator(mu, samples)
        else:
            sigOut[n] = lagrangeInterpolator(mu, samples)
        muValues[n] = mu

        step = 0.0  # correction of the NCO time

        # Calculate the timing error once per symbol
        if n % 2 == 0:
            late = sigOut[n]
            middle = sigOut[n - 1]
            early = sigOut[n - 2]

            if isNyquist:
                ted = tedGardnerNyquist(late, middle, early)
            else:
                ted = tedGardner(late, middle, early)

            tedValues[n] = ted

            # PI filter
            propPart = kp * ted
            intPart += ki * ted
            loopFilterOut = propPart + intPart

            step = -loopFilterOut

        # Update the NCO time for the next output sample
        tNco += W + step
        n += 1

    # Remove the output samples that were not calculated
    return sigOut[:n], muValues[:n], tedValues[:n]


def gardnerClockRecovery(sigIn, param=None):
    r"""
    Perform clock recovery using Gardner's algorithm with a loop PI filter.

    Parameters
    ----------
    sigIn : np.array
        Received signal, with one column per mode.
    param : optic.utils.parameters object, optional
        Clock recovery parameters:

        - param.SpS : samples per symbol of the input signal, at least 2. [default: 2]
        - param.kp : Proportional gain for the loop filter. [default: 1e-3]
        - param.ki : Integral gain for the loop filter. [default: 1e-6]
        - param.isNyquist : is the pulse shape a Nyquist pulse? [default: True]
        - param.nTapsInterp : number of samples used in the interpolation, which should be even. [default: 8]
        - param.returnTiming : return estimated timing values. [default: False]
        - param.lpad : length of zero padding at the end of the input vector. [default: 1]
        - param.maxPPM : maximum clock rate expected deviation in PPM. [default: 500]

    Returns
    -------
    sigOut : np.array
        Recovered signal, with two samples per symbol and the same number of dimensions
        of sigIn. The symbols are the even samples.
    tNcoValues : np.array
        Fractional delays (0 <= mu < 1) given by the NCO to the interpolator, in samples,
        with one column per mode. Only returned if param.returnTiming is True.

    Notes
    -----
    The clock recovery is a feedback loop composed of an interpolator, a timing
    error detector (TED), a loop filter and a numerically controlled oscillator
    (NCO), implemented in :func:`gardnerLoop`. At each output sample :math:`n`, the
    interpolator computes the signal at the time :math:`t_n` given by the NCO, in samples
    (see :func:`lagrangeInterpolator`). Once per symbol, the TED computes the timing
    error :math:`e_k` (see :func:`tedGardner` and :func:`tedGardnerNyquist`), which is
    filtered by a proportional-integral (PI) loop filter,

    .. math::
        v_k = k_p e_k + k_i\sum_{l \le k} e_l, \tag{1}

    and the NCO calculates the time of the next output sample as

    .. math::
        t_{n+1} = t_n + \frac{SpS}{2} - v_k, \tag{2}

    where the correction :math:`v_k` is only applied after the samples at the symbol
    instants. The integer part of :math:`t_n` selects the input samples, and the fractional
    part :math:`\mu_n` is the delay used in the interpolation. This allows the loop to
    track a clock frequency offset (drift) between the transmitter and the receiver. The
    integral term removes the steady-state timing error caused by such a drift.

    The interpolation uses ``nTapsInterp`` samples. With few of them, the high frequencies of
    the signal are attenuated, which limits the signal-to-noise ratio (SNR) of the output. For a
    16-ary quadrature amplitude modulation (16-QAM) signal with two samples per symbol and no
    noise, the SNR is about 30 dB with 4 samples (cubic interpolation) and 34 dB with 8 samples,
    in which case it is limited by the jitter of the loop. There is almost no gain with more
    samples.

    References
    ----------
    [1] F. M. Gardner, “A BPSK/QPSK Timing-Error Detector for Sampled Receivers”, IEEE Transactions on Communications, vol. 34, nº 5, p. 423–429, maio 1986, doi: 10.1109/TCOM.1986.1096561.

    [2] H. Meyr, M. Moeneclaey, e S. A. Fechtel, Digital Communication Receivers: Synchronization, Channel Estimation, and Signal Processing. Wiley, 1998.
    """
    # Check and set default values for input parameters
    SpS = getattr(param, "SpS", 2)
    kp = getattr(param, "kp", 1e-3)
    ki = getattr(param, "ki", 1e-6)
    isNyquist = getattr(param, "isNyquist", True)
    returnTiming = getattr(param, "returnTiming", False)
    lpad = getattr(param, "lpad", 1)
    maxPPM = getattr(param, "maxPPM", 500)
    nTapsInterp = getattr(param, "nTapsInterp", 8)

    if nTapsInterp < 2 or nTapsInterp % 2 != 0:
        logg.error("param.nTapsInterp should be an even number, equal to or larger than 2.")
        return None

    input1D = sigIn.ndim == 1
    if input1D:
        sigIn = sigIn.reshape(-1, 1)

    sigIn = np.pad(sigIn, ((0, lpad), (0, 0)))
    nSamples, nModes = sigIn.shape

    # Maximum length of the output, considering the maximum clock deviation
    nOut = int(2 * nSamples / SpS * (1 + maxPPM / 1e6))

    sigOut = np.zeros((nOut, nModes), dtype=np.complex64)
    tNcoValues = np.zeros((nOut, nModes), dtype=np.float64)
    nValid = 0  # number of output samples of the longest mode

    logg.info("Running clock recovery...")

    for indMode in range(nModes):
        sigMode, muValues, _ = gardnerLoop(
            sigIn[:, indMode], SpS, kp, ki, maxPPM, isNyquist, nTapsInterp
        )
        n = len(sigMode)
        sigOut[:n, indMode] = sigMode
        tNcoValues[:n, indMode] = muValues
        nValid = max(nValid, n)

        if n < 0.9 * nOut:
            logg.warning(
                f"The clock recovery of mode {indMode} stopped before the end of the signal. Check the power of the signal and the gains kp and ki."
            )

        ppm = calcClockDrift(muValues, SpS)[0]
        logg.info(f"Estimated clock drift mode {indMode}: {ppm:.2f} ppm")

    sigOut = sigOut[:nValid, :]
    tNcoValues = tNcoValues[:nValid, :]

    if input1D:
        # If input was 1D, return a 1D array
        sigOut = sigOut.flatten()

    return (sigOut, tNcoValues) if returnTiming else sigOut


def calcClockDrift(tNcoValues, SpS=2):
    r"""
    Calculate the clock drift in parts per million (ppm) from the delays of the NCO.

    Parameters
    ----------
    tNcoValues : np.array
        Delays provided by the NCO to the interpolator, in samples (see
        :func:`gardnerClockRecovery`), with one column per mode.
    SpS : int, optional
        Samples per symbol of the input signal of the clock recovery. [default: 2]

    Returns
    -------
    ppm : np.array
        Clock deviation of each mode in parts per million (ppm).

    Notes
    -----
    If the clocks of the transmitter and of the receiver have different frequencies, the
    delay tracked by the clock recovery varies linearly with time. As only its fractional
    part :math:`\mu_n` is available, the delay is a sawtooth waveform, whose jumps of one
    sample are removed by unwrapping,

    .. math::
        \tau_n = \mathrm{unwrap}\left(\mu_n - nW\right), \tag{1}

    where :math:`W = SpS/2` is the nominal step of the numerically controlled oscillator (NCO).
    The clock deviation is the slope of the line fitted to the delay by least squares,

    .. math::
        \tau_n \approx \alpha n + \beta, \qquad \Delta_{ppm} = 10^6\,\frac{\alpha}{W}. \tag{2}

    For example, if W = 1 and the delay increases by one sample every 5000 samples, the
    deviation is 200 ppm. The first quarter of the values is discarded, to exclude the
    convergence of the loop.
    """
    if tNcoValues.ndim == 1:
        tNcoValues = tNcoValues.reshape(-1, 1)

    W = SpS / 2
    n = np.arange(len(tNcoValues))
    start = len(n) // 4  # discard the convergence of the loop

    # remove the jumps of one sample
    delay = np.unwrap(tNcoValues - n[:, None] * W, period=1, axis=0)

    slope, _ = np.polyfit(n[start:], delay[start:], 1)

    return slope / W * 1e6
