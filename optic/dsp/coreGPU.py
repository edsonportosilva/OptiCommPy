"""
=====================================================================
Core DSP functions adapted to run with GPU (:mod:`optic.dsp.coreGPU`)
=====================================================================

.. autosummary::
   :toctree: generated/

   checkGPU          -- Check if a GPU is available.
   firFilter         -- Perform FIR filtering and compensate for filter delay [GPU].
   blockwiseFFTConv  -- Calculate convolutions in the frequency domain [GPU].
   launchKernel      -- Run a GPU kernel with a given number of threads.
   ceilDiv           -- Divide two integers and round the result up.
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

# =========================================================================================
# How to read the CUDA kernels of this package
# =========================================================================================
#
# Some functions of the GPU modules are written in CUDA C++ (kernels), inside strings that
# are compiled by CuPy when they are used for the first time. The same kernel is executed
# by many threads at the same time. Each thread calculates a small part of the result, and
# finds out which part from its own index.
#
# Threads and blocks
#   The threads are launched in blocks of THREADS threads (see launchKernel). In a kernel,
#       blockIdx.x   is the index of the block,
#       blockDim.x   is the number of threads per block,
#       threadIdx.x  is the index of the thread within its block,
#   and therefore most kernels start with
#       const int thread = blockIdx.x * blockDim.x + threadIdx.x;  // 0, 1, 2, ...
#       if (thread >= size) return;
#   The second line is needed because only complete blocks can be launched: if the number of
#   results (size) is not a multiple of THREADS, the last threads have nothing to do.
#
#   When the results form a table, with one thread per element, the position of the thread
#   in the table is recovered from its index as in the numbering of the elements of a
#   matrix, row by row: column = thread % columns, and row = thread / columns.
#
# Arrays
#   The kernels receive pointers to the first element of the arrays in the memory of the
#   GPU, without their shapes. The matrices are stored row by row, as in NumPy, hence the
#   element (i, j) of a matrix with N columns is x[i * N + j]. The conversion (size_t) makes
#   the calculation of the position with 64 bits, since it may exceed the 32 bits of an int.
#
#   The memory is read faster if neighboring threads read neighboring positions, because
#   a single access serves many threads. This is considered in the choice of the layout of
#   the arrays. For example, the LDPC decoder stores one codeword per column, such that
#   consecutive threads process consecutive codewords.
#
# Words of the CUDA language used in the kernels
#   extern "C" __global__ void   declares a kernel, i.e. a function called from Python.
#   __device__                   declares a function called by other functions in the GPU.
#   __shared__                   declares an array seen by all threads of the same block.
#                                The other local variables are private to each thread.
#   __syncthreads()              makes each thread wait for the others of its block.
#   #pragma unroll               replaces a loop by copies of its body, which removes the
#                                cost of controlling the loop, and lets the compiler keep
#                                the elements of small arrays in registers.
#
# Constants written in capital letters (THREADS, CHUNK, DEGREE, ...) are replaced by their
# values when the kernel is compiled. They are defined in the code, with #define, or given
# to the compiler with the option -DNAME=value.
# =========================================================================================

# Number of threads per block of the GPU kernels.
THREADS = 128

# Half-precision floating-point type, converted from and to single precision by instructions
# of the GPU. It is defined here because the header files with the equivalent types of CuPy
# and CUDA depend on the version, and may not be available when the kernels are compiled.
# To use it, add this code before the code of the kernel.
halfPrecisionCode = r"""
// ---------------------------------------------------------------------------------------
// half_t: floating-point number stored with 16 bits
// ---------------------------------------------------------------------------------------
// The number has 1 bit for the sign, 5 for the exponent and 10 for the fraction, thus it is
// rounded to 11 significant bits and its magnitude is limited to 65504. It is only used to
// store values, and the two functions below convert it when it is written or read:
//
//     half_t h = (half_t)x;   // float -> half_t, with rounding to the nearest value
//     float  y = (float)h;    // half_t -> float, which is exact
//
// C++ has no operator for these conversions, hence they are written directly with the
// instruction "cvt" (convert) of the assembly language of the GPU (PTX). In the line
//
//     asm("instruction %0, %1;" : "=h"(output) : "f"(input));
//
// %0 and %1 are replaced by the output and the input, and the letters give the type of
// their registers: "h" for 16-bit integers and "f" for 32-bit floating-point numbers.
struct half_t {
    unsigned short bits;  // the 16 bits of the number

    __device__ explicit half_t(float x) {
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(x));  // rn: round to nearest
    }
    __device__ operator float() const {
        float x;
        asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
        return x;
    }
};
"""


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
    performed on the graphics processing unit (GPU), in the frequency domain. This is the GPU
    version of :func:`optic.dsp.core.firFilter`.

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
    graphics processing unit (GPU) version of :func:`optic.dsp.core.blockwiseFFTConv`.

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
        yBlk = ifft(X * H)
        # save valid part of the block
        y[blk * d : (blk + 1) * d] = yBlk[discard:]

    y = cp.asnumpy(y)

    return y[D : D + sigLen]


def launchKernel(kernel, size, *args):
    """
    Run a GPU kernel with a given number of threads.

    Parameters
    ----------
    kernel : cp.Function
        Kernel to be executed.
    size : int
        Number of threads, rounded up to a multiple of the number of threads per block.
    args : cp.array, int
        Arguments of the kernel. Integers are passed as 32-bit integers.

    Returns
    -------
    None
        The arrays given as arguments are modified by the kernel.

    Notes
    -----
    The threads are launched in :math:`\\lceil \\mathrm{size}/\\mathrm{THREADS} \\rceil` blocks of
    ``THREADS`` threads. The kernels receive `size` as an argument when it may not be a multiple
    of ``THREADS``, so that the threads in excess return without doing anything.

    The call returns before the kernel is finished. The graphics processing unit (GPU) executes
    the kernels in the order in which they were launched, and the central processing unit (CPU)
    only waits for them when it reads their results, for example with ``cp.asnumpy``.
    """
    args = tuple(
        np.int32(arg) if isinstance(arg, (int, np.integer)) else arg for arg in args
    )
    kernel((ceilDiv(size, THREADS),), (THREADS,), args)


def ceilDiv(a, b):
    """
    Divide two integers and round the result up.

    Parameters
    ----------
    a : int
        Dividend.
    b : int
        Divisor.

    Returns
    -------
    int
        Smallest integer greater than or equal to :math:`a/b`.
    """
    return -(-a // b)
