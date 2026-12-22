"""
=====================================================================
Core DSP functions adapted to run with GPU (:mod:`optic.dsp.coreGPU`)
=====================================================================

.. autosummary::
   :toctree: generated/

   checkGPU          -- Check if a GPU is available.
   firFilter         -- Perform FIR filtering and compensate for filter delay [GPU].
   blockwiseFFTConv  -- Calculate convolutions in the frequency domain [GPU].
"""

"""GPU-based digital signal processing utilities."""

import logging as logg
import warnings

import cupy as cp
import numpy as np
from cupy.fft import fft, fftshift, ifft

with warnings.catch_warnings():
    # cupyx.scipy.signal uses the experimental cupyx.jit.rawkernel internally
    warnings.filterwarnings(
        "ignore", "cupyx.jit.rawkernel is experimental", FutureWarning
    )
    from cupyx.scipy import signal


def checkGPU():
    """
    Check if a GPU is available.

    Returns
    -------
    bool
        True if a GPU is available, False otherwise.
    """
    try:
        cp.cuda.device.get_device_id()
        return True
    except cp.cuda.runtime.CUDARuntimeError:
        return False


def firFilter(h, x, prec=None):
    r"""
    Perform FIR filtering and compensate for filter delay.

    Parameters
    ----------
    h : np.array
        Coefficients of the FIR filter (impulse response, symmetric).
    x : np.array
        Input signal.
    prec : cp.dtype, optional
        Size of the complex representation.

    Returns
    -------
    y : np.array
        Output (filtered) signal.

    Notes
    -----
    The output is the discrete convolution of the input with the impulse response of the
    filter, of length :math:`K`, with the group delay of the filter removed,

    .. math::
        y[n] = \sum_{k=0}^{K-1} h[k]\,x\left[n + \left\lfloor\tfrac{K-1}{2}\right\rfloor - k\right], \tag{1}

    such that the output has the same length and is aligned with the input. The convolution is
    performed on the GPU, in the frequency domain. This is the GPU version of
    :func:`optic.dsp.core.firFilter`.

    References
    ----------
    [1] P. S. R. Diniz, E. A. B. da Silva, e S. L. Netto, Digital Signal Processing: System Analysis and Design. Cambridge University Press, 2010.
    """
    try:
        x.shape[1]
        input1D = False
    except IndexError:
        input1D = True
        x = x.reshape(len(x), 1)
    nModes = x.shape[1]

    if prec is None:
        if cp.iscomplexobj(x):
            x_ = cp.asarray(x).astype(cp.complex128)
            h_ = cp.asarray(h).astype(cp.complex128)
        else:
            x_ = cp.asarray(x)
            h_ = cp.asarray(h)
    else:
        x_ = cp.asarray(x).astype(prec)
        h_ = cp.asarray(h).astype(prec)

    y_ = x_.copy()

    for n in range(nModes):
        y_[:, n] = signal.fftconvolve(x_[:, n], h_, mode="same")
    y = cp.asnumpy(y_)

    if input1D:
        # If the input was 1D, return a 1D array
        y = y.flatten()

    return y


def blockwiseFFTConv(x, h, NFFT=None, freqDomainFilter=False, prec=None):
    r"""
    Calculate the convolution blockwise in the frequency domain, using the overlap-and-save method.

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
    prec : cp.dtype, optional
        Numerical precision (CuPy dtype) for the computation. If None, the
        precision is inferred from the input array `x`. Default is None.

    Returns
    -------
    y : np.array
        The filtered output signal.

    Notes
    -----
    In the overlap-and-save method, the input is divided into blocks of :math:`N_{FFT}`
    samples that overlap by :math:`K - 1` samples, where :math:`K` is the length of the filter.
    Each block :math:`x_b` is filtered in the frequency domain,

    .. math::
        y_b = \mathrm{IFFT}\left\{\mathrm{FFT}\{x_b\}\cdot\mathrm{FFT}\{h\}\right\}, \tag{1}

    and the first :math:`K - 1` samples of the result, corrupted by the circular convolution,
    are discarded. Hence, each block yields :math:`N_{FFT} - K + 1` output samples. The delay of
    the filter, :math:`\lfloor(K-1)/2\rfloor` samples, is removed from the output. This is the
    GPU version of :func:`optic.dsp.core.blockwiseFFTConv`.

    References
    ----------
    [1] P. S. R. Diniz, E. A. B. da Silva, e S. L. Netto, Digital Signal Processing: System Analysis and Design. Cambridge University Press, 2010.
    """

    if prec is None:
        if cp.iscomplexobj(x):
            x_ = cp.asarray(x).astype(cp.complex128)
            h_ = cp.asarray(h).astype(cp.complex128)
        else:
            x_ = cp.asarray(x)
            h_ = cp.asarray(h)
    else:
        x_ = cp.asarray(x).astype(prec)
        h_ = cp.asarray(h).astype(prec)

    sigLen = len(x)  # length of the input signal
    K = len(h)  # length of the filter impulse response
    D = (K - 1) // 2  # filter delay

    if NFFT is None:
        NFFT = 2 ** int(np.ceil(np.log2(K)))

    if NFFT >= K:
        d = NFFT - K + 1  # block length required
    else:
        logg.error("FFT size is smaller than filter length")

    if freqDomainFilter:
        h_ = cp.pad(
            fftshift(ifft(h_)), (0, NFFT - K), mode="constant", constant_values=0 + 0j
        )
    else:
        h_ = cp.pad(h_, (0, NFFT - K), mode="constant", constant_values=0 + 0j)

    H = fft(h_)  # frequency response

    discard = K - 1  # number of samples to be discarded after IFFT (overlap samples)
    numBlocks = int(
        np.ceil((sigLen + K - 1) / d)
    )  # total number of FFT blocks to be processed
    padLen = (
        numBlocks * d - sigLen
    )  # pad length necessary to complete an integer number of blocks

    # pad signal with padLen zeros + D zeros (to compensate for filter delay)
    x_ = cp.pad(x_, (discard, padLen + D), mode="constant", constant_values=0 + 0j)

    # pre-allocate output
    y = cp.zeros(numBlocks * d, dtype="complex")

    for blk in range(numBlocks):
        # extract block and compute FFT
        X = fft(x_[blk * d : blk * d + NFFT])
        # frequency domain multiplication and IFFT
        y_blk = ifft(X * H)
        # save valid part of the block
        y[blk * d : (blk + 1) * d] = y_blk[discard:]

    y = cp.asnumpy(y)

    return y[D : D + sigLen]
