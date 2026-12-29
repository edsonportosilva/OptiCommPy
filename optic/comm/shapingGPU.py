"""
==========================================================================================================
Probabilistic constellation shaping functions adapted to run with GPU (:mod:`optic.comm.shapingGPU`)
==========================================================================================================

.. autosummary::
   :toctree: generated/
   :nosignatures:

   encodeCCDM          -- Direct distribution matcher: map uniform bits to shaped symbols [GPU].
   encodeBatch         -- Encode a batch of blocks with the distribution matcher.
   decodeCCDM          -- Inverse distribution matcher: recover the bits from the shaped symbols [GPU].
   decodeBatch         -- Decode a batch of blocks with the inverse distribution matcher.
   indexes2sequences   -- Find the sequences of symbols with given positions in the lexicographic order [GPU].
   sequences2indexes   -- Find the positions of sequences of symbols in the lexicographic order [GPU].
   multiplyShift       -- Multiply large integers by a constant and divide by a power of two.
   launchMatcher       -- Run one of the main kernels of the matcher, in several launches.
   encodePAS           -- Map data bits to the information bits of the FEC encoder of a PAS system [GPU].
   mapPAS              -- Map FEC codewords to PAM or QAM symbols with shaped amplitudes [GPU].
   demapPAS            -- Reorder the LLRs of the received symbols into FEC codewords [GPU].
   decodePAS           -- Recover the data bits from the bits decoded by the FEC of a PAS system [GPU].
"""

"""GPU-based probabilistic constellation shaping."""

import logging as logg

import cupy as cp
import numpy as np

from optic.comm.fecGPU import packBits, processBatches, unpackBits
from optic.comm.modulation import grayMapping
from optic.comm.shaping import int2limbs, numSequences
from optic.dsp.coreGPU import THREADS, ceilDiv, launchKernel

# Size of the batches of blocks of the matcher processed in parallel, in number of symbols. It
# bounds the memory used in the GPU.
BATCH_SYMBOLS = 2**26

# Maximum work of each launch of the main kernels, in number of symbols times number of digits of
# the integers. It limits the duration of each launch, because the operating system may interrupt
# the kernels that keep the GPU busy for some seconds.
LAUNCH_WORK = 2**19

# Approximate number of threads that the GPU executes at the same time without increasing the
# duration of each one. It is only used to estimate the duration of the launches.
PARALLEL_THREADS = 2048

# The kernels of this module are written in CUDA C++. The comments at the beginning of
# optic/dsp/coreGPU.py explain how to read them: threads, blocks, arrays and keywords. To avoid
# confusion with the blocks of threads, a block of the matcher is called a sequence below.
matcherKernels = cp.RawModule(
    code=r"""
// ---------------------------------------------------------------------------------------
// Large integers
// ---------------------------------------------------------------------------------------
// The integers have hundreds or thousands of bits. They are represented by digits (limbs)
// in the base B = 2^32, with the least significant one first (see int2limbs in
// optic/comm/shaping.py). The operations are the ones used by hand, digit by digit.
//
// Each thread processes one sequence. The arrays store one integer per column, i.e. the limb
// i of the sequence seq is x[i * N + seq], so that neighboring threads, which use the same
// limb at the same time, read neighboring positions.
typedef unsigned int u32;
typedef unsigned long long u64;

// reciprocal: constant used by divide to replace the divisions by P, floor((2^64 - 1) / P)
__device__ u64 reciprocal(const u64 P) { return 0xFFFFFFFFFFFFFFFFULL / P; }

// divide: quotient and remainder of x / P, without the division instruction, which is slow
// in the GPU. As x / P is approximately x * inverse / 2^64, the quotient is given by the 64
// most significant bits of a product (__umul64hi). It may be one unit too small, in which
// case the remainder is not smaller than P, and both are corrected.
__device__ u64 divide(const u64 x, const u64 P, const u64 inverse, u64* remainder)
{
    u64 q = __umul64hi(x, inverse);
    u64 rem = x - q * P;
    if (rem >= P) { q++; rem -= P; }
    *remainder = rem;
    return q;
}

// divideLimbs: long division W = Q * P + remainder, with P < 2^32, from the most
// significant limb. The remainder of each step is put before the next limb.
__device__ u64 divideLimbs(
    const u32* W, u32* Q, const u64 P, const u64 inverse, const int nLimbs, const int N)
{
    u64 rem = 0;
    for (int i = nLimbs - 1; i >= 0; i--)
        Q[(size_t)i * N] = (u32)divide((rem << 32) | W[(size_t)i * N], P, inverse, &rem);
    return rem;
}

// topLimbs: floating-point value of the three most significant limbs of an integer with
// nLimbs >= 3 limbs. Two integers with the same nLimbs are scaled by the same factor.
__device__ double topLimbs(const u32* x, const int nLimbs, const int N)
{
    const double base = 4294967296.0;
    return ((double)x[(size_t)(nLimbs - 1) * N] * base + x[(size_t)(nLimbs - 2) * N]) * base
           + x[(size_t)(nLimbs - 3) * N];
}

// isBefore: exact test of r * c < W * C, for c and C smaller than 2^32. The difference of the
// products is calculated from the least significant limb, and only its sign is needed.
__device__ bool isBefore(
    const u32* r, const u64 c, const u32* W, const u64 C, const int nLimbs, const int N)
{
    u64 carryR = 0, carryW = 0;
    int borrow = 0;
    for (int i = 0; i < nLimbs; i++) {
        carryR += r[(size_t)i * N] * c;
        carryW += W[(size_t)i * N] * C;
        const u64 a = carryR & 0xFFFFFFFFULL, b = (carryW & 0xFFFFFFFFULL) + borrow;
        borrow = a < b;
        carryR >>= 32;
        carryW >>= 32;
    }
    return carryR < carryW + borrow;
}

// ---------------------------------------------------------------------------------------
// Several symbols per division
// ---------------------------------------------------------------------------------------
// W is the number of sequences compatible with the symbols already known. If c symbols are
// still missing, of which count are equal to symb and smaller are lower than symb, then
//
//     W * smaller / c   sequences have a lower symbol in this position, and
//     W * count / c     sequences have the symbol symb.
//
// The CPU version makes one long division per symbol. Here, the fractions of consecutive
// symbols are combined before they are applied to the large integers:
//
//     position 1:  offset = W smaller1/c1                          W' = W count1/c1
//     position 2:  offset = W smaller1/c1 + W' smaller2/c2         W'' = W' count2/c2
//                         = W (smaller1 c2 + count1 smaller2) / (c1 c2)
//                                                                  W'' = W count1 count2 / (c1 c2)
//
// Hence, with the integers S (offset), K (counts) and P (denominators), each symbol gives
//
//     S = S c + K smaller,   K = K count,   P = P c,
//
// and offset = W S / P and W K / P are calculated with a single long division by P, as long
// as P < 2^32. For blocks of 1000 symbols, there are 3 symbols per division.
struct Group {
    u64 S, K, P;
    __device__ Group() : S(0), K(1), P(1) {}
    __device__ bool fits(const u64 c) const { return P * c < 4294967296ULL; }
    __device__ void add(const u64 smaller, const u64 count, const u64 c)
    {
        S = S * c + K * smaller;
        K *= count;
        P *= c;
    }
};

// ---------------------------------------------------------------------------------------
// indexes2sequences: symbols of the sequences with given positions r in lexicographic order
// ---------------------------------------------------------------------------------------
// The next symbol is the one whose interval, [smaller, smaller + count) / c, contains r / W.
//
// Example with the composition (2, 1), W = 3 sequences (001, 010, 100) and r = 1:
//     position 0: c = 3, r/W = 1/3 is in [0, 2/3)     -> symbol 0, W = 2, r = 1
//     position 1: c = 2, r/W = 1/2 is in [1/2, 1)     -> symbol 1, W = 1, r = 0
//     position 2: c = 1, the only missing symbol is 0 -> 010
//
// Selection of the symbols of a group. The ratio f = r / W is calculated with floating point
// from the most significant limbs. After each symbol, the new ratio is (f c - smaller) / count.
// The variable error is the largest possible error of f. If f is so close to a limit
// of the interval that the symbol is not certain, the group is finished, and f is calculated
// again from the updated integers. If this happens with the first symbol of a group, the
// integers are compared exactly by isBefore. Hence, the result is always exact.
//
// When W has up to 64 bits, all the calculations are made with a single integer.
//
// Work of each thread: the symbols first, ..., last - 1 of one sequence.
//
// Inputs and outputs (state of the algorithm, kept in memory between two launches)
//   r         : position of the sequence among the ones compatible with the known symbols.
//   W         : number of these sequences.
//   remaining : remaining[symb * N + seq] is the number of symbols symb not used yet.
// Workspace
//   Q         : quotients of the long divisions.
// Output
//   symbInd   : symbInd[pos * N + seq] has the symbols of the sequence.
extern "C" __global__ void indexes2sequences(
    u32* r, u32* W, u32* Q, int* remaining, int* symbInd,
    const int N, const int nLimbs, const int n, const int A, const int first, const int last)
{
    const int seq = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq >= N) return;

    r += seq; W += seq; Q += seq; remaining += seq; symbInd += seq;

    int size = nLimbs;  // number of limbs of W that are not zero
    int pos = first;

    while (pos < last) {
        while (size > 1 && W[(size_t)(size - 1) * N] == 0) size--;
        if (size <= 2) break;

        double f = topLimbs(r, size, N) / topLimbs(W, size, N);
        double error = 1e-15;
        Group group;

        while (pos < last && group.fits(n - pos)) {
            const int c = n - pos;
            const double x = f * c, margin = error * c;

            // find the interval that contains x
            int symb = -1, smaller = 0, count = 0;
            for (int s = 0; s < A; s++) {
                const int next = remaining[s * N];
                if (next == 0) continue;
                if (symb >= 0 && x < smaller + count) break;
                smaller += count;
                count = next;
                symb = s;
            }

            // The first and the last limits, 0 and c, are not a problem: r is always between
            // them. The other ones are, if they are closer to x than the margin.
            const bool nearLower = smaller > 0 && x - smaller < margin;
            const bool nearUpper = smaller + count < c && smaller + count - x < margin;
            bool certain = !(nearLower || nearUpper);

            if (!certain) {
                if (group.P > 1) break;  // calculate f again, with the updated integers

                if (nearLower && isBefore(r, c, W, smaller, size, N)) {
                    // it is the previous symbol, among the ones that are still missing
                    do symb--; while (remaining[symb * N] == 0);
                    count = remaining[symb * N];
                    smaller -= count;
                } else if (nearUpper && !isBefore(r, c, W, smaller + count, size, N)) {
                    // it is the next symbol
                    smaller += count;
                    do symb++; while (remaining[symb * N] == 0);
                    count = remaining[symb * N];
                }
            }

            symbInd[(size_t)pos * N] = symb;
            remaining[symb * N] = count - 1;
            group.add(smaller, count, c);
            pos++;

            if (!certain) break;
            f = (x - smaller) / count;
            error = (error + 1e-15) * c / count;
        }

        // W = Q P + rem   ->   W K / P = Q K + rem K / P,   and the same with S
        const u64 inverse = reciprocal(group.P);
        const u64 rem = divideLimbs(W, Q, group.P, inverse, size, N);
        u64 unused;
        u64 carryW = divide(rem * group.K, group.P, inverse, &unused);
        u64 carryS = divide(rem * group.S, group.P, inverse, &unused);
        u64 borrow = 0;

        for (int i = 0; i < size; i++) {
            const u64 q = Q[(size_t)i * N];
            carryW += q * group.K;
            carryS += q * group.S;
            W[(size_t)i * N] = (u32)carryW;

            // r = r - W S / P. In case of borrow, the difference is negative, and its 32 least
            // significant bits are already the correct limb.
            const u64 diff = (u64)r[(size_t)i * N] - (u32)carryS - borrow;
            r[(size_t)i * N] = (u32)diff;
            borrow = diff >> 63;

            carryW >>= 32;
            carryS >>= 32;
        }
    }

    if (pos >= last) return;

    // last symbols, with integers of 64 bits
    u64 W64 = W[0], r64 = r[0];
    if (nLimbs > 1) {
        W64 |= (u64)W[N] << 32;
        r64 |= (u64)r[N] << 32;
    }

    for (; pos < last; pos++) {
        const u64 c = n - pos, q = W64 / c, rem = W64 % c;

        for (int symb = 0; symb < A; symb++) {
            const u64 count = remaining[symb * N];
            if (count == 0) continue;

            const u64 Wi = q * count + rem * count / c;  // W count / c, without overflow
            if (r64 < Wi) {
                symbInd[(size_t)pos * N] = symb;
                remaining[symb * N] = count - 1;
                W64 = Wi;
                break;
            }
            r64 -= Wi;
        }
    }

    W[0] = (u32)W64;
    r[0] = (u32)r64;
    if (nLimbs > 1) {
        W[N] = (u32)(W64 >> 32);
        r[N] = (u32)(r64 >> 32);
    }
}

// ---------------------------------------------------------------------------------------
// sequences2indexes: positions r of sequences in lexicographic order
// ---------------------------------------------------------------------------------------
// The position is the number of sequences that come before. For each symbol, the ones with a
// lower symbol in the same position are added.
//
// Example with the composition (2, 1) and the sequence 010:
//     position 0: symbol 0, no lower symbol            r = 0,      W = 3 * 2/3 = 2
//     position 1: symbol 1, 1 of the 2 symbols is 0    r = 2 * 1/2 = 1,  W = 1
//     position 2: symbol 0, no lower symbol            r = 1
//
// Work of each thread: the symbols first, ..., last - 1 of one sequence.
//
// Input
//   symbInd   : symbInd[pos * N + seq] has the symbols of the sequence.
// Inputs and outputs (state of the algorithm, kept in memory between two launches)
//   r, W, remaining : the same of indexes2sequences.
//   seqErrors : seqErrors[seq] = 1 if the sequence does not have the composition.
// Workspace
//   Q         : quotients of the long divisions.
extern "C" __global__ void sequences2indexes(
    const int* symbInd, u32* r, u32* W, u32* Q, int* remaining, int* seqErrors,
    const int N, const int nLimbs, const int n, const int A, const int first, const int last)
{
    const int seq = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq >= N || seqErrors[seq]) return;

    symbInd += seq; r += seq; W += seq; Q += seq; remaining += seq;

    int size = nLimbs;
    int pos = first;

    while (pos < last) {
        while (size > 1 && W[(size_t)(size - 1) * N] == 0) size--;

        Group group;
        while (pos < last && group.fits(n - pos)) {
            const int symb = symbInd[(size_t)pos * N];

            // more occurrences of the symbol than the ones of the composition
            if (symb < 0 || symb >= A || remaining[symb * N] == 0) {
                seqErrors[seq] = 1;
                return;
            }

            int smaller = 0;
            for (int s = 0; s < symb; s++) smaller += remaining[s * N];

            const int count = remaining[symb * N];
            remaining[symb * N] = count - 1;
            group.add(smaller, count, n - pos);
            pos++;
        }

        const u64 inverse = reciprocal(group.P);
        const u64 rem = divideLimbs(W, Q, group.P, inverse, size, N);
        u64 unused;
        u64 carryW = divide(rem * group.K, group.P, inverse, &unused);
        u64 carryS = divide(rem * group.S, group.P, inverse, &unused);
        u64 carryR = 0;

        for (int i = 0; i < size; i++) {
            const u64 q = Q[(size_t)i * N];
            carryW += q * group.K;
            carryS += q * group.S;
            carryR += (u64)r[(size_t)i * N] + (u32)carryS;
            W[(size_t)i * N] = (u32)carryW;
            r[(size_t)i * N] = (u32)carryR;
            carryW >>= 32;
            carryS >>= 32;
            carryR >>= 32;
        }

        // the sum may change the limbs of r that W does not use anymore
        carryR += carryS;
        for (int i = size; i < nLimbs && carryR > 0; i++) {
            carryR += r[(size_t)i * N];
            r[(size_t)i * N] = (u32)carryR;
            carryR >>= 32;
        }
    }
}

// ---------------------------------------------------------------------------------------
// multiplyShift: out = floor(x y / 2^shift) + increment
// ---------------------------------------------------------------------------------------
// The limb j of the product is the sum of all x[i] y[j - i], plus the carry of the previous
// limb. Example in base 10: 23 * 14 = 322
//
//     limb 0:  3*4         = 12            -> 2, carry 1
//     limb 1:  3*1 + 2*4   = 11, + 1 = 12  -> 2, carry 1
//     limb 2:  2*1         = 2,  + 1 = 3   -> 3
//
// The low and high halves of the products, of 64 bits, are accumulated separately, so that the
// sums do not overflow. The division by 2^shift discards the first limbs of the product and
// moves the bits of the other ones.
//
// Work of each thread: one integer x.
//
// Inputs
//   x         : integers, of nx limbs, one per column.
//   y         : constant, of ny limbs, the same for all integers.
//   increment : 0 or 1. It is not added if x is zero.
// Output
//   out       : the nOut least significant limbs of the results, one per column.
extern "C" __global__ void multiplyShift(
    const u32* x, const u32* y, u32* out,
    const int N, const int nx, const int ny, const int nOut, const int shift, const int increment)
{
    const int seq = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq >= N) return;
    x += seq; out += seq;

    const int firstLimb = shift / 32, bitShift = shift % 32;
    u64 low = 0, high = 0;
    u32 previous = 0, anyBit = 0;

    for (int i = 0; i < nx; i++) anyBit |= x[(size_t)i * N];
    u64 carry = anyBit ? increment : 0;

    for (int j = 0; j <= firstLimb + nOut; j++) {
        for (int i = max(0, j - ny + 1); i <= min(j, nx - 1); i++) {
            const u64 product = (u64)x[(size_t)i * N] * y[j - i];
            low += (u32)product;
            high += product >> 32;
        }
        const u32 limb = (u32)low;
        high += low >> 32;
        low = (u32)high;
        high >>= 32;

        // the output combines the high bits of a limb with the low bits of the next one
        if (j > firstLimb) {
            carry += (u32)((((u64)limb << 32) | previous) >> bitShift);
            out[(size_t)(j - firstLimb - 1) * N] = (u32)carry;
            carry >>= 32;
        }
        previous = limb;
    }
}

// ---------------------------------------------------------------------------------------
// checkIndexes: find the sequences that are not selected by any block of k bits
// ---------------------------------------------------------------------------------------
// The integer d obtained from the position r is valid if d < 2^k and if the encoder gives the
// same position for it.
//
// Work of each thread: one sequence.
//
// Inputs
//   r, d      : position of each sequence, and integer represented by the recovered bits.
//   encoded   : position calculated by the encoder from d.
// Output
//   seqErrors : seqErrors[seq] = 1 if d is not valid. Otherwise, it is not changed.
extern "C" __global__ void checkIndexes(
    const u32* r, const u32* d, const u32* encoded, int* seqErrors,
    const int N, const int nLimbs, const int k)
{
    const int seq = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq >= N) return;

    // bits of d from the position k, which have to be zero
    bool valid = (d[(size_t)(k / 32) * N + seq] >> (k % 32)) == 0;
    for (int i = 0; i < nLimbs; i++)
        valid = valid && r[(size_t)i * N + seq] == encoded[(size_t)i * N + seq];

    if (!valid) seqErrors[seq] = 1;
}
""",
    options=(f"-DTHREADS={THREADS}",),
)


def launchMatcher(name, composition, nLimbs, N, *arrays):
    r"""
    Run one of the main kernels of the matcher, in several launches.

    Parameters
    ----------
    name : str
        Name of the kernel, 'indexes2sequences' or 'sequences2indexes'.
    composition : np.array of int, of shape (A,)
        Number of occurrences of each symbol.
    nLimbs : int
        Number of 32-bit digits (limbs) of the integers.
    N : int
        Number of sequences, i.e. of threads.
    arrays : cp.array
        Arrays used by the kernel, in the order of its arguments.

    Returns
    -------
    None
        The arrays are modified by the kernel.

    Notes
    -----
    Each launch processes an interval of symbols of all the sequences, and the state of the
    algorithm is kept in the arrays. The intervals are chosen to limit the duration of each launch
    (see ``LAUNCH_WORK``), which is proportional to the number of symbols, to the number of limbs
    and, if all the cores of the graphics processing unit (GPU) are busy, to the number of threads.
    """
    kernel = matcherKernels.get_function(name)
    n, A = int(np.sum(composition)), len(composition)
    step = max(LAUNCH_WORK // (nLimbs * ceilDiv(N, PARALLEL_THREADS)), 1)

    for first in range(0, n, step):
        launchKernel(kernel, N, *arrays, N, nLimbs, n, A, first, min(first + step, n))


def multiplyShift(x, y, shift, nOut, increment=0):
    r"""
    Multiply large integers by a constant and divide the results by a power of two.

    Parameters
    ----------
    x : cp.array of uint32, of shape (nLimbs, N)
        Digits in the base :math:`2^{32}` (limbs) of N integers, one per column, with the least
        significant one first.
    y : int
        Constant, as a Python integer of arbitrary size.
    shift : int
        Exponent of the power of two.
    nOut : int
        Number of limbs of the results.
    increment : int, optional
        Value added to the results of the integers different from zero, 0 or 1. [default: 0]

    Returns
    -------
    out : cp.array of uint32, of shape (nOut, N)
        Limbs of :math:`\lfloor x\,y/2^{shift} \rfloor`, plus the increment.
    """
    nLimbs, N = x.shape
    ny = y.bit_length() // 32 + 1
    limbsY = cp.asarray(int2limbs(y, ny).astype(np.uint32))
    out = cp.empty((nOut, N), dtype=cp.uint32)

    launchKernel(
        matcherKernels.get_function("multiplyShift"),
        N, cp.ascontiguousarray(x), limbsY, out, N, nLimbs, ny, nOut, shift, increment,
    )
    return out


def indexes2sequences(indexes, nSeq, composition):
    r"""
    Find the sequences of symbols with given positions in the lexicographic order.

    Parameters
    ----------
    indexes : cp.array of uint32, of shape (nLimbs, N)
        Digits in the base :math:`2^{32}` (limbs) of the position :math:`r` of each sequence, from
        0 to :math:`N_{seq} - 1`, with the least significant one first. Each column is an integer.
    nSeq : int
        Number of sequences with the composition, :math:`N_{seq}`.
    composition : np.array of int, of shape (A,)
        Number of occurrences of each symbol.

    Returns
    -------
    symbInd : cp.array of int32, of shape (n, N)
        Indexes of the symbols. Each column is a sequence.

    Notes
    -----
    This is the graphics processing unit (GPU) version of
    :func:`optic.comm.shaping.indexes2sequences`, with the same results. Each thread of the GPU
    calculates one sequence, with two changes in the algorithm, which reduce the number of
    operations with large integers:

    **Selection of the symbols.** The next symbol depends only on the ratio :math:`f = r/W`. It is
    the symbol :math:`s` for which

    .. math::
        \frac{\sum_{i<s} c_i}{c} \leq f < \frac{\sum_{i\leq s} c_i}{c}. \tag{1}

    The ratio is calculated in floating point, from the most significant digits. The integers are
    only compared exactly if :math:`f` is so close to one of the limits that the rounding errors
    could change the decision.

    **Several symbols per division.** After :math:`j` symbols, :math:`W` is multiplied by a product
    of :math:`j` fractions :math:`c_s/c`. The numerators and the denominators are multiplied before,
    as long as the results have up to 32 bits, and the large integers are divided only once. For
    1000 symbols, one division is made for each 3 symbols.
    """
    composition = np.asarray(composition, dtype=np.int32)
    nLimbs, N = indexes.shape
    n, A = int(np.sum(composition)), len(composition)

    r = cp.array(indexes, dtype=cp.uint32, order="C")  # copy, since the kernel changes it
    W = cp.empty((nLimbs, N), dtype=cp.uint32)
    Q = cp.empty_like(W)
    W[:] = cp.asarray(int2limbs(nSeq, nLimbs).astype(np.uint32)).reshape(-1, 1)
    remaining = cp.empty((A, N), dtype=cp.int32)
    remaining[:] = cp.asarray(composition).reshape(-1, 1)
    symbInd = cp.empty((n, N), dtype=cp.int32)

    launchMatcher("indexes2sequences", composition, nLimbs, N, r, W, Q, remaining, symbInd)

    return symbInd


def sequences2indexes(symbInd, nSeq, composition):
    r"""
    Find the positions of sequences of symbols in the lexicographic order.

    Parameters
    ----------
    symbInd : cp.array of int32, of shape (n, N)
        Indexes of the symbols. Each column is a sequence.
    nSeq : int
        Number of sequences with the composition.
    composition : np.array of int, of shape (A,)
        Number of occurrences of each symbol.

    Returns
    -------
    indexes : cp.array of uint32, of shape (nLimbs, N)
        Digits in the base :math:`2^{32}` (limbs) of the position of each sequence, with the least
        significant one first. Each column is an integer.
    blockErrors : cp.array of int32, of shape (N,)
        Flags of the sequences that do not have the composition (1), whose positions are not
        valid.

    Notes
    -----
    This is the graphics processing unit (GPU) version of
    :func:`optic.comm.shaping.sequences2indexes`, and the inverse of :func:`indexes2sequences`.
    Each thread of the GPU processes one sequence, and several symbols are combined in each
    division of the large integers.
    """
    composition = np.asarray(composition, dtype=np.int32)
    N = symbInd.shape[1]
    A, nLimbs = len(composition), nSeq.bit_length() // 32 + 1

    symbInd = cp.ascontiguousarray(symbInd, dtype=cp.int32)
    r = cp.zeros((nLimbs, N), dtype=cp.uint32)
    W = cp.empty((nLimbs, N), dtype=cp.uint32)
    Q = cp.empty_like(W)
    W[:] = cp.asarray(int2limbs(nSeq, nLimbs).astype(np.uint32)).reshape(-1, 1)
    remaining = cp.empty((A, N), dtype=cp.int32)
    remaining[:] = cp.asarray(composition).reshape(-1, 1)
    blockErrors = cp.zeros(N, dtype=cp.int32)

    launchMatcher(
        "sequences2indexes", composition, nLimbs, N, symbInd, r, W, Q, remaining, blockErrors
    )

    return r, blockErrors


def encodeBatch(bits, nSeq, composition):
    r"""
    Encode a batch of blocks of bits with a constant composition distribution matcher.

    Parameters
    ----------
    bits : cp.array of shape (k, N)
        Uniformly distributed bits. Each column is a block.
    nSeq : int
        Number of sequences with the composition, :math:`N_{seq}`.
    composition : np.array of int, of shape (A,)
        Number of occurrences of each symbol.

    Returns
    -------
    symbInd : cp.array of int32, of shape (n, N)
        Indexes of the symbols. Each column is a block.

    Notes
    -----
    The bits of each block are packed into the digits of the integer :math:`d`. The position
    :math:`r = \lfloor d N_{seq}/2^k \rfloor` is calculated by :func:`multiplyShift`, and the
    symbols by :func:`indexes2sequences`.
    """
    k = nSeq.bit_length() - 1
    nLimbs = nSeq.bit_length() // 32 + 1

    # The first bit is the most significant one. The zero added at the end does not change the
    # integers, and avoids an empty array if the composition has a single sequence (k = 0)
    zeros = cp.zeros((1, bits.shape[1]), dtype=bits.dtype)
    d = packBits(cp.vstack((bits[::-1, :], zeros)).T).T
    r = multiplyShift(d, nSeq, k, nLimbs)

    return indexes2sequences(r, nSeq, composition)


def encodeCCDM(bits, composition):
    r"""
    Map uniform bits to shaped symbols with a constant composition distribution matcher.

    Parameters
    ----------
    bits : np.array or cp.array of shape (k, N)
        Uniformly distributed bits. Each column is a block of :math:`k` bits, given by
        :func:`optic.comm.shaping.numBitsCCDM`.
    composition : np.array of int, of shape (A,)
        Number of occurrences of each one of the A symbols in all the output blocks.

    Returns
    -------
    symbInd : np.array or cp.array of int32, of shape (n, N)
        Indexes of the symbols, from 0 to A - 1. Each column is a block of
        :math:`n = \sum_i n_i` symbols. The array is in the same memory (CPU or GPU) as `bits`.
        None if the input is invalid (the error is logged).

    Notes
    -----
    This is the graphics processing unit (GPU) version of :func:`optic.comm.shaping.encodeCCDM`,
    where the constant composition distribution matcher (CCDM) is described. The calculations are
    also exact, and the results are the same.

    The arithmetic coding is sequential within a block, i.e. each symbol depends on the previous
    ones. Hence, the blocks are processed in parallel, with one thread per block, and the GPU is
    only efficient if there are many of them, e.g. hundreds. For a few long blocks, such as one
    block of 20000 symbols per codeword and tens of codewords, the version for the central
    processing unit (CPU) is faster. The other optimizations are described in
    :func:`indexes2sequences`.

    If `bits` is a CuPy array, the symbols are kept in the GPU and there are no transfers to the
    CPU.

    References
    ----------
    [1] P. Schulte and G. Böcherer, "Constant Composition Distribution Matching," IEEE Transactions on Information Theory, vol. 62, no. 1, pp. 430-434, Jan. 2016.
    """
    nSeq = numSequences(composition)
    k = nSeq.bit_length() - 1  # see numBitsCCDM

    if bits.ndim != 2 or bits.shape[0] != k:
        logg.error(f"The bits should have shape ({k}, N) for this composition, but it is {bits.shape}.")
        return None

    batchSize = max(BATCH_SYMBOLS // int(np.sum(composition)), 1)
    return processBatches(encodeBatch, bits, batchSize, nSeq, composition)[0]


def decodeBatch(symbInd, nSeq, reciprocal, composition):
    r"""
    Decode a batch of blocks of symbols with the inverse distribution matcher.

    Parameters
    ----------
    symbInd : cp.array of shape (n, N)
        Indexes of the symbols. Each column is a block.
    nSeq : int
        Number of sequences with the composition, :math:`N_{seq}`.
    reciprocal : int
        Constant :math:`V` of Eq. (1), which is the same for all the blocks.
    composition : np.array of int, of shape (A,)
        Number of occurrences of each symbol.

    Returns
    -------
    bits : cp.array of uint8, of shape (k, N)
        Recovered bits. The bits of the blocks with detected errors are equal to 0.
    blockErrors : cp.array of int32, of shape (N,)
        Flags of the blocks with detected errors (1).

    Notes
    -----
    The bits represent the integer :math:`d = \lceil r\,2^k/N_{seq} \rceil`, where :math:`r` is the
    position of the sequence, calculated by :func:`sequences2indexes`. The division of two large
    integers is avoided by multiplying :math:`r` by a constant, calculated only once with Python
    integers:

    .. math::
        V = \left\lfloor \frac{2^{3k+2} - 1}{N_{seq}} \right\rfloor, \qquad
        d = \left\lfloor \frac{r\,V}{2^{2k+2}} \right\rfloor + 1, \quad r > 0, \tag{1}

    and :math:`d = 0` for :math:`r = 0`. This is exact: the argument of the floor function is lower
    than :math:`x = r\,2^k/N_{seq}` by less than :math:`1/N_{seq}`. Since :math:`x` is a multiple of
    :math:`1/N_{seq}`, there is no integer between them, and the result is
    :math:`\lceil x \rceil`.

    The blocks that are not selected by any sequence of bits are found by encoding :math:`d` again,
    since :math:`\lfloor d N_{seq}/2^k \rfloor \neq r`.
    """
    k = nSeq.bit_length() - 1
    nLimbs = nSeq.bit_length() // 32 + 1

    r, blockErrors = sequences2indexes(symbInd, nSeq, composition)
    d = multiplyShift(r, reciprocal, 2 * k + 2, nLimbs, increment=1)

    # d has to be smaller than 2^k, and has to select the sequence
    launchKernel(
        matcherKernels.get_function("checkIndexes"),
        r.shape[1], r, d, multiplyShift(d, nSeq, k, nLimbs), blockErrors, r.shape[1], nLimbs, k,
    )

    bits = unpackBits(d.T, k).T[::-1, :] * (blockErrors == 0)

    return bits.astype(cp.uint8), blockErrors


def decodeCCDM(symbInd, composition):
    r"""
    Recover the bits from the symbols of a constant composition distribution matcher.

    Parameters
    ----------
    symbInd : np.array or cp.array of shape (n, N)
        Indexes of the symbols, from 0 to A - 1. Each column is a block of :math:`n` symbols.
    composition : np.array of int, of shape (A,)
        Number of occurrences of each symbol, as used in :func:`encodeCCDM`.

    Returns
    -------
    bits : np.array or cp.array of uint8, of shape (k, N)
        Recovered bits. The bits of the blocks with detected errors are equal to 0.
    blockErrors : np.array or cp.array of int32, of shape (N,)
        Flags of the blocks that cannot be an output of the encoder (1), which certainly have
        errors, or 0 otherwise. If the input is invalid, None is returned (the error is logged).
        The outputs are in the same memory (CPU or GPU) as `symbInd`.

    Notes
    -----
    This is the graphics processing unit (GPU) version of :func:`optic.comm.shaping.decodeCCDM`,
    with the same results, including the detected errors. As in :func:`encodeCCDM`, the blocks are
    processed in parallel, and the GPU is only efficient if there are many of them.

    References
    ----------
    [1] P. Schulte and G. Böcherer, "Constant Composition Distribution Matching," IEEE Transactions on Information Theory, vol. 62, no. 1, pp. 430-434, Jan. 2016.
    """
    n = int(np.sum(composition))

    if symbInd.ndim != 2 or symbInd.shape[0] != n:
        logg.error(f"The symbols should have shape ({n}, N) for this composition, but it is {symbInd.shape}.")
        return None

    nSeq = numSequences(composition)
    k = nSeq.bit_length() - 1  # see numBitsCCDM
    reciprocal = (2 ** (3 * k + 2) - 1) // nSeq  # Eq. (1) of decodeBatch
    batchSize = max(BATCH_SYMBOLS // n, 1)

    bits, blockErrors = processBatches(decodeBatch, symbInd, batchSize, nSeq, reciprocal, composition)

    return bits, blockErrors


def encodePAS(bits, param):
    r"""
    Map data bits to the information bits of the FEC encoder of a PAS system.

    Parameters
    ----------
    bits : np.array or cp.array of shape (kPAS, N)
        Data bits. Each column has the bits of one codeword.
    param : optic.utils.parameters object
        Parameters of the system, calculated by :func:`optic.comm.shaping.setupPAS`.

    Returns
    -------
    infoBits : np.array or cp.array of uint8, of shape (kFEC, N)
        Information bits of the FEC encoder, e.g. :func:`optic.comm.fecGPU.encodeLDPC`, in the same
        memory (CPU or GPU) as `bits`. None if the input is invalid (the error is logged).

    Notes
    -----
    This is the graphics processing unit (GPU) version of :func:`optic.comm.shaping.encodePAS`,
    where the probabilistic amplitude shaping (PAS) and the order of the bits are described. The
    blocks of the matcher of all the codewords are processed in parallel by :func:`encodeCCDM`.

    If `bits` is a CuPy array, all the steps between the data bits and the symbols can be executed
    in the GPU, without transfers, with this function, the encoder of the forward error correction
    (FEC) code of :mod:`optic.comm.fecGPU` and :func:`mapPAS`.
    """
    if bits.ndim != 2 or bits.shape[0] != param.kPAS:
        logg.error(f"The data bits should have shape ({param.kPAS}, N), but it is {bits.shape}.")
        return None

    xp = cp.get_array_module(bits)
    bits = cp.asarray(bits, dtype=cp.uint8)
    nWords = bits.shape[1]
    nBitsDM = param.nBlocksDM * param.kDM  # input bits of the matcher per codeword

    # the blocks of the first codeword come first, followed by the ones of the second...
    blocks = bits[:nBitsDM, :].T.reshape(nWords * param.nBlocksDM, param.kDM).T
    ampInd = encodeCCDM(blocks, param.composition).T.reshape(-1, 1)

    # binary representation of the indexes, with the most significant bit first
    nBits = int(np.log2(len(param.composition)))
    ampBits = (ampInd >> cp.arange(nBits - 1, -1, -1)) & 1
    infoBits = cp.vstack((ampBits.astype(cp.uint8).reshape(nWords, -1).T, bits[nBitsDM:, :]))

    return cp.asnumpy(infoBits) if xp is np else infoBits


def mapPAS(codewords, param):
    r"""
    Map FEC codewords to PAM or QAM symbols with shaped amplitudes.

    Parameters
    ----------
    codewords : np.array or cp.array of shape (n, N)
        Codewords of the systematic FEC code, whose information bits are given by
        :func:`encodePAS`.
    param : optic.utils.parameters object
        Parameters of the system, calculated by :func:`optic.comm.shaping.setupPAS`.

    Returns
    -------
    symb : np.array or cp.array
        Transmitted symbols, codeword by codeword, in the same memory (CPU or GPU) as `codewords`.
        They are not normalized. None if the input is invalid (the error is logged).

    Notes
    -----
    This is the graphics processing unit (GPU) version of :func:`optic.comm.shaping.mapPAS`, where
    the relation between the codewords of the forward error correction (FEC) code and the symbols
    is described.
    """
    if codewords.ndim != 2 or codewords.shape[0] != param.n:
        logg.error(f"The codewords should have shape ({param.n}, N), but it is {codewords.shape}.")
        return None

    xp = cp.get_array_module(codewords)
    codewords = cp.asarray(codewords, dtype=cp.uint8)
    nWords = codewords.shape[1]
    nAmp = param.nBlocksDM * param.nDM
    nAmpBits = param.n - nAmp

    ampBits = codewords[:nAmpBits, :].T.reshape(nWords * nAmp, -1)
    signBits = codewords[nAmpBits:, :].T.reshape(nWords * nAmp, 1)

    # index of each symbol, given by its bits, with the most significant one first
    nBits = int(np.log2(param.M))
    labels = cp.hstack((signBits, ampBits)).reshape(-1, nBits)
    symbInd = cp.zeros(len(labels), dtype=cp.int32)
    for indBit in range(nBits):
        symbInd = 2 * symbInd + labels[:, indBit]

    symb = cp.asarray(grayMapping(param.M, param.constType))[symbInd]

    return cp.asnumpy(symb) if xp is np else symb


def demapPAS(llrs, param):
    r"""
    Reorder the LLRs of the received symbols into the codewords of the FEC code.

    Parameters
    ----------
    llrs : np.array or cp.array
        Log-likelihood ratios (LLRs) of the bits of the received symbols, in the order of
        :func:`optic.comm.metrics.calcLLR`, which has to be calculated with the probabilities
        `param.pmf`.
    param : optic.utils.parameters object
        Parameters of the system, calculated by :func:`optic.comm.shaping.setupPAS`.

    Returns
    -------
    np.array or cp.array of shape (n, N)
        LLRs of the codewords, to be used by the FEC decoder, e.g.
        :func:`optic.comm.fecGPU.decodeLDPC`, in the same memory (CPU or GPU) as `llrs`. None if the
        input is invalid (the error is logged).

    Notes
    -----
    This is the version of :func:`optic.comm.shaping.demapPAS` that accepts arrays in the memory of
    the graphics processing unit (GPU). There are no calculations, only a change of the order of
    the elements. Hence, the arrays that are in the memory of the central processing unit (CPU)
    are not transferred.
    """
    xp = cp.get_array_module(llrs)
    nAmp = param.nBlocksDM * param.nDM

    if llrs.size % param.n != 0:
        logg.error(f"The number of LLRs should be a multiple of n = {param.n}, but it is {llrs.size}.")
        return None

    # one row per PAM symbol: [sign, amplitude]
    llrs = llrs.reshape(-1, param.n // nAmp)
    nWords = llrs.shape[0] // nAmp

    signLLRs = llrs[:, 0].reshape(nWords, -1).T
    ampLLRs = llrs[:, 1:].reshape(nWords, -1).T

    return xp.vstack((ampLLRs, signLLRs))


def decodePAS(decodedBits, param):
    r"""
    Recover the data bits from the bits decoded by the FEC of a PAS system.

    Parameters
    ----------
    decodedBits : np.array or cp.array of shape (n, N) or (kFEC, N)
        Codewords decoded by the FEC, or only their information bits.
    param : optic.utils.parameters object
        Parameters of the system, calculated by :func:`optic.comm.shaping.setupPAS`.

    Returns
    -------
    bits : np.array or cp.array of uint8, of shape (kPAS, N)
        Recovered data bits.
    blockErrors : np.array or cp.array of int32, of shape (nBlocksDM, N)
        Flags of the blocks of the matcher with detected errors (1), whose bits are equal to 0
        (see :func:`decodeCCDM`). If the input is invalid, None is returned (the error is logged).
        The outputs are in the same memory (CPU or GPU) as `decodedBits`.

    Notes
    -----
    This is the graphics processing unit (GPU) version of :func:`optic.comm.shaping.decodePAS`, and
    the inverse of :func:`encodePAS`. The input should come from the decoder of the forward error
    correction (FEC) code, e.g. :func:`optic.comm.fecGPU.decodeLDPC`.
    """
    if decodedBits.ndim != 2 or decodedBits.shape[0] not in [param.n, param.kFEC]:
        logg.error(
            f"The decoded bits should have {param.n} or {param.kFEC} rows, but the shape is {decodedBits.shape}."
        )
        return None

    xp = cp.get_array_module(decodedBits)
    decodedBits = cp.asarray(decodedBits[: param.kFEC, :]).astype(cp.uint8)
    nWords = decodedBits.shape[1]
    nAmpBits = param.n - param.nBlocksDM * param.nDM

    # index of each amplitude, given by its bits, with the most significant one first
    nBits = int(np.log2(len(param.composition)))
    ampBits = decodedBits[:nAmpBits, :].T.reshape(-1, nBits)
    ampInd = cp.zeros(len(ampBits), dtype=cp.int32)
    for indBit in range(nBits):
        ampInd = 2 * ampInd + ampBits[:, indBit]

    bitsDM, blockErrors = decodeCCDM(ampInd.reshape(-1, param.nDM).T, param.composition)
    bitsDM = bitsDM.T.reshape(nWords, param.nBlocksDM * param.kDM).T
    bits = cp.vstack((bitsDM, decodedBits[nAmpBits:, :]))
    blockErrors = blockErrors.reshape(nWords, -1).T

    return (cp.asnumpy(bits), cp.asnumpy(blockErrors)) if xp is np else (bits, blockErrors)
