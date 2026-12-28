"""
===========================================================================================
DSP algorithms for CPR adapted to run with GPU (CuPy) (:mod:`optic.dsp.carrierRecoveryGPU`)
===========================================================================================

.. autosummary::
   :toctree: generated/
   :nosignatures:

   bpsGPU -- Blind phase search (BPS) carrier phase recovery algorithm.
"""

import cupy as cp
import numpy as np

from optic.dsp.coreGPU import ceilDiv, launchKernel

# Number of symbols processed at a time, which bounds the memory used in the GPU.
BLOCK_SIZE = 2**16

# The sums over the averaging window are updated recursively along CHUNK consecutive
# symbols and then restarted, so that rounding errors do not accumulate.
CHUNK = 32

# The kernels below are written in CUDA C++. The comments at the beginning of
# optic/dsp/coreGPU.py explain how to read them: threads, blocks, arrays and keywords.
#
# The kernels are executed in sequence for each block of symbols of one mode:
#     minDistances : distances of the rotated symbols to the constellation.
#     bestPhase    : sum of the distances over the window, and choice of the test phase.
bpsKernels = cp.RawModule(code=r"""
#define CHUNK %d
#define MAX_FLOAT 3.4e38f  // about the largest number of type float

// ---------------------------------------------------------------------------------------
// minDistances: squared distance to the closest constellation point, for each test phase
// ---------------------------------------------------------------------------------------
//     dmin[b, n] = minimum of | x[n] * rot[b] - c |^2, over the points c of the constellation
//
// If the constellation is a grid, such as square QAM, its points are all combinations of
// the values cRe and cIm. The real and imaginary parts of the closest point can then be
// found independently (separable = 1). For 64-QAM, this takes 8 + 8 comparisons, instead of
// the 64 needed to compare the symbol with all points.
//
// Work of each thread: one symbol rotated by one test phase.
//
// Inputs
//   x         : symbols of one mode. The type float2 is a pair of numbers (x, y), which are
//               the real and imaginary parts.
//   rot       : rotations exp(j * phase) of the test phases.
//   cRe, cIm  : if separable, values of the real and of the imaginary parts of the points.
//               Otherwise, the point m of the constellation is cRe[m] + j * cIm[m].
//   size      : number of threads with work to do (test phases x symbols).
//   nSymbols  : number of symbols.
//   nRe, nIm  : number of elements of cRe and cIm.
//   separable : 1 if the constellation is a grid, and 0 otherwise.
// Output
//   dmin      : squared distances, where those of the test phase b and symbol n are in the
//               position b * nSymbols + n.
extern "C" __global__ void minDistances(
    const float2* x, const float2* rot, const float* cRe, const float* cIm,
    float* dmin, const int size, const int nSymbols, const int nRe, const int nIm,
    const int separable)
{
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= size) return;

    const float2 s = x[thread %% nSymbols];   // symbol
    const float2 r = rot[thread / nSymbols];  // rotation of the test phase

    // complex product s * r
    const float re = s.x * r.x - s.y * r.y;
    const float im = s.x * r.y + s.y * r.x;

    float d = MAX_FLOAT;
    if (separable) {
        // closest values of the real part (d) and of the imaginary part (dIm)
        float dIm = MAX_FLOAT;
        for (int m = 0; m < nRe; m++) d = fminf(d, fabsf(re - cRe[m]));
        for (int m = 0; m < nIm; m++) dIm = fminf(dIm, fabsf(im - cIm[m]));
        d = d * d + dIm * dIm;
    } else {
        // compare with all points of the constellation
        for (int m = 0; m < nRe; m++) {
            const float a = re - cRe[m];
            const float b = im - cIm[m];
            d = fminf(d, a * a + b * b);
        }
    }
    dmin[thread] = d;
}

// ---------------------------------------------------------------------------------------
// bestPhase: test phase with the smallest sum of distances over the averaging window
// ---------------------------------------------------------------------------------------
//     ind[n] = index b that minimizes  sum(n) = dmin[b, n] + ... + dmin[b, n + windowLen - 1]
//
// The windows of consecutive symbols are almost equal, hence each sum is obtained from the
// previous one by adding the element that enters the window and subtracting the one that
// leaves it. For windowLen = 3:
//
//     sum(0) = d[0] + d[1] + d[2]
//     sum(1) =        d[1] + d[2] + d[3] = sum(0) + d[3] - d[0]
//
// The rounding errors of these updates accumulate along the symbols. To limit them, the sum
// is calculated again from the beginning after CHUNK symbols.
//
// Work of each thread: CHUNK consecutive symbols, for all test phases.
//
// Inputs
//   dmin      : squared distances calculated by minDistances.
//   nOut      : number of symbols whose phase is estimated.
//   nSymbols  : number of symbols in dmin, nOut + windowLen - 1. The additional ones are
//               needed to complete the windows, such that the window of the output n is
//               centered at the symbol n + (windowLen - 1) / 2 of dmin.
//   windowLen : length of the averaging window.
//   B         : number of test phases.
// Output
//   ind       : index of the test phase selected for each symbol.
extern "C" __global__ void bestPhase(
    const float* dmin, int* ind, const int nOut, const int nSymbols,
    const int windowLen, const int B)
{
    // first symbol of this thread
    const int start = (blockIdx.x * blockDim.x + threadIdx.x) * CHUNK;
    if (start >= nOut) return;

    // smallest sum found so far for each symbol, and the test phase that gives it
    const int len = min(CHUNK, nOut - start);
    float best[CHUNK];
    int indBest[CHUNK];

    for (int k = 0; k < len; k++) { best[k] = MAX_FLOAT; indBest[k] = 0; }

    for (int b = 0; b < B; b++) {
        // distances of the test phase b, from the first symbol of this thread
        const float* d = dmin + (size_t)b * nSymbols + start;

        // sum over the window of the first symbol
        float sum = 0;
        for (int n = 0; n < windowLen; n++) sum += d[n];

        for (int k = 0; k < len; k++) {
            if (sum < best[k]) { best[k] = sum; indBest[k] = b; }

            // move the window to the next symbol
            if (k + 1 < len) sum += d[k + windowLen] - d[k];
        }
    }
    for (int k = 0; k < len; k++) ind[start + k] = indBest[k];
}
""" % CHUNK)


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
        :func:`optic.comm.modulation.rotationalSymmetry`). [default: 4]

    Returns
    -------
    phaseEst : real-valued np.array
        Time-varying estimated phase-shifts.

    Notes
    -----
    This is the graphics processing unit (GPU) implementation, with CuPy, of the blind phase
    search algorithm (see :func:`optic.dsp.carrierRecovery.bps`). The received symbols :math:`y`
    are rotated by :math:`B` test phases, the squared distances to the closest constellation
    points are summed over a window of :math:`2N+1` symbols, and the test phase with the
    smallest sum is selected,

    .. math::
        \theta[n] = \arg\min_{\varphi_b}\sum_{l=-N}^{N}\min_{x \in \mathcal{X}}
        \left|y[n+l]\,e^{j\varphi_b} - x\right|^2, \qquad
        \varphi_b = \frac{b}{B}\frac{2\pi}{K}, \quad b = 0, \ldots, B-1, \tag{1}

    where :math:`\mathcal{X}` is the constellation and :math:`K` is the order of its rotational
    symmetry. If :math:`\mathcal{X}` is a rectangular grid, such as square quadrature amplitude
    modulation (QAM), the distances are calculated independently for the real and imaginary
    parts.

    The signal is processed in blocks of fixed size, so that the memory used in the
    GPU for the distances does not depend on the length of the signal. The distances
    are calculated in single precision, hence the selected test phase may differ from
    that of the central processing unit (CPU) version if the sums of two test phases are almost
    equal.

    References
    ----------
    [1] T. Pfau, S. Hoffmann, e R. Noé, “Hardware-efficient coherent digital receiver concept with feedforward carrier recovery for M-QAM constellations”, Journal of Lightwave Technology, vol. 27, nº 8, p. 989–999, 2009, doi: 10.1109/JLT.2008.2010511.
    """
    nSymbols, nModes = sigIn.shape
    windowLen = 2 * N + 1

    testPhases = np.arange(0, B) * (2 * np.pi / symmetry) / B  # test phases
    rotations = cp.asarray(np.exp(1j * testPhases), dtype=cp.complex64)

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
    x = cp.zeros((nModes, nSymbols + 2 * N), dtype=cp.complex64)
    x[:, N : N + nSymbols] = cp.asarray(sigIn).T

    minDistances = bpsKernels.get_function("minDistances")
    bestPhase = bpsKernels.get_function("bestPhase")

    dmin = cp.empty(B * (min(BLOCK_SIZE, nSymbols) + 2 * N), dtype=cp.float32)
    indRot = cp.empty((nModes, nSymbols), dtype=cp.int32)

    for indMode in range(nModes):
        for start in range(0, nSymbols, BLOCK_SIZE):
            nOut = min(BLOCK_SIZE, nSymbols - start)
            nIn = nOut + 2 * N  # symbols within the windows of the block
            size = B * nIn

            # one thread per test phase and symbol
            launchKernel(
                minDistances,
                size,
                x[indMode, start : start + nIn],
                rotations,
                constReal,
                constImag,
                dmin,
                size,
                nIn,
                len(constReal),
                len(constImag),
                separable,
            )
            # one thread per group of CHUNK symbols
            launchKernel(
                bestPhase,
                ceilDiv(nOut, CHUNK),
                dmin,
                indRot[indMode, start : start + nOut],
                nOut,
                nIn,
                windowLen,
                B,
            )

    return testPhases[cp.asnumpy(indRot).T]
