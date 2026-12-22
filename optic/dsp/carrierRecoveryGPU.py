"""
==========================================================================================
Functions adapted to run with GPU (CuPy) processing (:mod:`optic.dsp.carrierRecoveryGPU`)
==========================================================================================

.. autosummary::
   :toctree: generated/
   :nosignatures:

   bpsGPU  -- Blind phase search (BPS) carrier phase recovery algorithm.
   ceilDiv -- Divide two integers and round the result up.
"""

import cupy as cp
import numpy as np

# Number of symbols processed at a time, which bounds the memory used in the GPU.
BLOCK_SIZE = 2**16

# The sums over the averaging window are updated recursively along CHUNK consecutive
# symbols and then restarted, so that rounding errors do not accumulate.
CHUNK = 32

# Number of threads per block of the GPU kernels.
THREADS = 128

bpsKernels = cp.RawModule(
    code=r"""
#define CHUNK %d
#define MAX_FLOAT 3.4e38f

// Squared distances to the closest constellation point, for each test phase.
// If separable, the constellation is the grid {cRe} x {cIm} and the minimum is
// calculated independently for the real and imaginary parts.
extern "C" __global__ void minDistances(
    const float2* x, const float2* rot, const float* cRe, const float* cIm,
    float* dmin, const int size, const int nSymb, const int nRe, const int nIm,
    const int separable)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;

    const float2 s = x[i %% nSymb];       // symbols of one mode and test phase
    const float2 r = rot[i / nSymb];

    const float re = s.x * r.x - s.y * r.y;
    const float im = s.x * r.y + s.y * r.x;

    float d = MAX_FLOAT;
    if (separable) {
        float dIm = MAX_FLOAT;
        for (int m = 0; m < nRe; m++) d = fminf(d, fabsf(re - cRe[m]));
        for (int m = 0; m < nIm; m++) dIm = fminf(dIm, fabsf(im - cIm[m]));
        d = d * d + dIm * dIm;
    } else {
        for (int m = 0; m < nRe; m++) {
            const float a = re - cRe[m];
            const float b = im - cIm[m];
            d = fminf(d, a * a + b * b);
        }
    }
    dmin[i] = d;
}

// Index of the test phase with the smallest sum of distances over the window.
extern "C" __global__ void bestPhase(
    const float* dmin, int* ind, const int nOut, const int nSymb,
    const int windowLen, const int B)
{
    const int start = (blockIdx.x * blockDim.x + threadIdx.x) * CHUNK;
    if (start >= nOut) return;

    const int len = min(CHUNK, nOut - start);
    float best[CHUNK];
    int indBest[CHUNK];

    for (int k = 0; k < len; k++) { best[k] = MAX_FLOAT; indBest[k] = 0; }

    for (int b = 0; b < B; b++) {
        const float* d = dmin + (size_t)b * nSymb + start;

        float sum = 0;
        for (int n = 0; n < windowLen; n++) sum += d[n];

        for (int k = 0; k < len; k++) {
            if (sum < best[k]) { best[k] = sum; indBest[k] = b; }
            if (k + 1 < len) sum += d[k + windowLen] - d[k];
        }
    }
    for (int k = 0; k < len; k++) ind[start + k] = indBest[k];
}
"""
    % CHUNK
)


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


def bpsGPU(sigIn, N, constSymb, B, symmetry=4):
    r"""
    Run the blind phase search (BPS) carrier phase recovery algorithm on the GPU.

    Parameters
    ----------
    sigIn : complex-valued np.array
        Received constellation symbols.
    N : int
        Half of the 2*N+1 average window.
    constSymb : complex-valued np.array
        Complex-valued constellation.
    B : int
        Number of test phases.
    symmetry : int, optional
        Order of the rotational symmetry of the constellation (see
        :func:`optic.dsp.carrierRecovery.rotationalSymmetry`). [default: 4]

    Returns
    -------
    θ : real-valued np.array
        Time-varying estimated phase-shifts.

    Notes
    -----
    This is the GPU (CuPy) implementation of the blind phase search algorithm (see
    :func:`optic.dsp.carrierRecovery.bps`). The received symbols :math:`y` are rotated by
    :math:`B` test phases, the squared distances to the closest constellation points are
    summed over a window of :math:`2N+1` symbols, and the test phase with the smallest sum is
    selected,

    .. math::
        \theta[n] = \arg\min_{\varphi_b}\sum_{l=-N}^{N}\min_{x \in \mathcal{X}}
        \left|y[n+l]\,e^{j\varphi_b} - x\right|^2, \qquad
        \varphi_b = \frac{b}{B}\frac{2\pi}{K}, \quad b = 0, \ldots, B-1, \tag{1}

    where :math:`\mathcal{X}` is the constellation and :math:`K` is the order of its rotational
    symmetry. If :math:`\mathcal{X}` is a rectangular grid, such as square QAM, the distances
    are calculated independently for the real and imaginary parts.

    The signal is processed in blocks of fixed size, so that the memory used in the
    GPU for the distances does not depend on the length of the signal. The distances
    are calculated in single precision, hence the selected test phase may differ from
    that of the CPU version if the sums of two test phases are almost equal.

    References
    ----------
    [1] T. Pfau, S. Hoffmann, e R. Noé, “Hardware-efficient coherent digital receiver concept with feedforward carrier recovery for M-QAM constellations”, Journal of Lightwave Technology, vol. 27, nº 8, p. 989–999, 2009, doi: 10.1109/JLT.2008.2010511.
    """
    nSymb, nModes = sigIn.shape
    windowLen = 2 * N + 1

    ϕ_test = np.arange(0, B) * (2 * np.pi / symmetry) / B  # test phases
    rotations = cp.asarray(np.exp(1j * ϕ_test), dtype=cp.complex64)

    # square QAM constellations are the grid formed by their real and imaginary parts
    constSymb = np.asarray(constSymb)
    constReal, constImag = np.unique(constSymb.real), np.unique(constSymb.imag)
    grid = (constReal[:, None] + 1j * constImag[None, :]).flatten()
    separable = np.array_equal(np.sort(grid), np.unique(constSymb))

    if not separable:
        constReal, constImag = constSymb.real, constSymb.imag

    constReal = cp.asarray(constReal, dtype=cp.float32)
    constImag = cp.asarray(constImag, dtype=cp.float32)

    # pad start and end of the signal with zeros
    x = cp.zeros((nModes, nSymb + 2 * N), dtype=cp.complex64)
    x[:, N : N + nSymb] = cp.asarray(sigIn).T

    minDistances = bpsKernels.get_function("minDistances")
    bestPhase = bpsKernels.get_function("bestPhase")

    dmin = cp.empty(B * (min(BLOCK_SIZE, nSymb) + 2 * N), dtype=cp.float32)
    indRot = cp.empty((nModes, nSymb), dtype=cp.int32)

    for mode in range(nModes):
        for start in range(0, nSymb, BLOCK_SIZE):
            nOut = min(BLOCK_SIZE, nSymb - start)
            nIn = nOut + 2 * N  # symbols within the windows of the block
            size = B * nIn

            minDistances(
                (ceilDiv(size, THREADS),),  # number of thread blocks
                (THREADS,),
                (
                    x[mode, start : start + nIn],
                    rotations,
                    constReal,
                    constImag,
                    dmin,
                    np.int32(size),
                    np.int32(nIn),
                    np.int32(len(constReal)),
                    np.int32(len(constImag)),
                    np.int32(separable),
                ),
            )
            bestPhase(
                (ceilDiv(nOut, CHUNK * THREADS),),
                (THREADS,),
                (
                    dmin,
                    indRot[mode, start : start + nOut],
                    np.int32(nOut),
                    np.int32(nIn),
                    np.int32(windowLen),
                    np.int32(B),
                ),
            )

    return ϕ_test[cp.asnumpy(indRot).T]
