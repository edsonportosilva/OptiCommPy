"""
===========================================================================================
Forward error correction (FEC) functions adapted to run with GPU (:mod:`optic.comm.fecGPU`)
===========================================================================================

.. autosummary::
   :toctree: generated/
   :nosignatures:

   encodeLDPC          -- Encode binary sequences using a LDPC parity-check matrix [GPU].
   encodeDVBS2         -- Encode binary sequences using a DVB-S2 LDPC parity-check matrix [GPU].
   encodeTriang        -- Encode binary sequences using lower-triangular parity-check matrices [GPU].
   encodeHamming       -- Encode binary sequences using a Hamming code [GPU].
   encoder             -- Perform linear block encoding [GPU].
   encodeWithParity    -- Encode binary sequences with the matrix that gives the parity bits.
   encodeBatch         -- Encode a batch of binary sequences with the matrix that gives the parity bits.
   encodeBatchDVBS2    -- Encode a batch of binary sequences with a DVB-S2 LDPC code.
   decodeLDPC          -- Decode multiple LDPC codewords using belief propagation [GPU].
   decodeBatch         -- Decode a batch of LDPC codewords, with depuncturing and hard decision.
   beliefPropagation   -- Decode a batch of codewords in parallel with belief propagation.
   tannerGraph         -- Edge lists of the Tanner graph of a parity-check matrix.
   par2gen             -- Parity-check matrix to generator matrix conversion [GPU].
   gaussElim           -- Gaussian elimination over GF(2) [GPU].
   parityProduct       -- Product of a packed and an unpacked binary matrix over GF(2).
   packParity          -- Pack the matrix used to calculate the parity bits, and keep it for the next calls.
   packBits            -- Pack the rows of a binary matrix into 32-bit words.
   unpackBits          -- Unpack the rows of a binary matrix from 32-bit words.
   processBatches      -- Apply a GPU function to the columns of a matrix, in batches.
   launchKernel        -- Run a GPU kernel with a given number of threads.
   getDecodingKernel   -- Compile a kernel of the belief propagation decoder.
"""

"""GPU-based forward error correction (FEC) utilities."""

import logging as logg
from functools import lru_cache

import cupy as cp
import numpy as np
from scipy.sparse import csr_matrix, issparse

from optic.comm.fec import hammingParityCheckMatrix, readAlist, triangP1P2
from optic.dsp.carrierRecoveryGPU import ceilDiv

# Size of the batches of codewords decoded in parallel, in number of edges of the Tanner
# graph times number of codewords. It bounds the memory used in the GPU.
BATCH_EDGES = 2**26

# The codewords already decoded are removed from the batch when the fraction of codewords
# still being decoded falls below this value.
COMPACT_RATIO = 0.75

# Size of the batches of codewords encoded in parallel, in number of code bits.
BATCH_BITS = 2**28

# Maximum number of threads per launch, which are indexed with 32-bit integers.
MAX_THREADS = 2**31 - 1

# Number of threads per block of the GPU kernels.
THREADS = 128

# Number of bits per word of the packed binary matrices.
WORD = 32

# Number of rows of parity bits calculated by each thread of the dense encoder.
ROWS = 16

# Options to compile the decoder for each precision: data type of the messages and LLRs in
# memory (msg_t), data type of the calculations (real_t) and largest magnitude of the messages.
PRECISION_OPTIONS = {
    "float16": ("-Dmsg_t=half_t", "-Dreal_t=float", "-DMAX_MSG=2000.0f"),
    "float32": ("-Dmsg_t=float", "-Dreal_t=float", "-DMAX_MSG=1e30f"),
    "float64": ("-Dmsg_t=double", "-Dreal_t=double", "-DMAX_MSG=1e30"),
}

encodingKernels = cp.RawModule(
    code=r"""
// Product over GF(2) of the binary matrices P (nRows x k) and U (k x N), both packed
// along k in nWords words. Each thread calculates ROWS bits of one codeword.
extern "C" __global__ void parityProduct(
    const unsigned int* P, const unsigned int* U, unsigned char* out,
    const int size, const int nRows, const int nWords, const int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;

    const int col = i % N;
    const int row = (i / N) * ROWS;
    unsigned int acc[ROWS];

    #pragma unroll
    for (int r = 0; r < ROWS; r++) acc[r] = 0;

    // P is padded with zeros to a number of rows multiple of ROWS
    for (int w = 0; w < nWords; w++) {
        const unsigned int u = U[(size_t)w * N + col];
        const unsigned int* p = P + ((size_t)row * nWords + w * ROWS);

        #pragma unroll
        for (int r = 0; r < ROWS; r++) acc[r] ^= p[r] & u;
    }
    #pragma unroll
    for (int r = 0; r < ROWS; r++)
        if (row + r < nRows)
            out[(size_t)(row + r) * N + col] = __popc(acc[r]) & 1;
}

// Parity bits of the DVB-S2 codes: p[i] = p[i-1] ^ (A u)[i]. Each block of threads
// encodes the 32 codewords packed in one word, and each thread calculates a segment
// of the parity bits.
extern "C" __global__ void accumulateParity(
    const unsigned int* U, const int* rowStart, const int* cols, unsigned int* parity,
    const int k, const int m)
{
    __shared__ unsigned int carry[THREADS];

    const unsigned int* u = U + (size_t)blockIdx.x * k;
    unsigned int* p = parity + (size_t)blockIdx.x * m;

    const int len = (m + THREADS - 1) / THREADS;
    const int start = min((int)threadIdx.x * len, m);
    const int stop = min(start + len, m);

    // accumulate the parities within the segment
    unsigned int acc = 0;
    for (int i = start; i < stop; i++) {
        for (int e = rowStart[i]; e < rowStart[i + 1]; e++) acc ^= u[cols[e]];
        p[i] = acc;
    }
    carry[threadIdx.x] = acc;
    __syncthreads();

    // add the last parity of the previous segment
    acc = 0;
    for (int t = 0; t < threadIdx.x; t++) acc ^= carry[t];
    for (int i = start; i < stop; i++) p[i] ^= acc;
}
""",
    options=(f"-DTHREADS={THREADS}", f"-DROWS={ROWS}"),
)

eliminationKernels = cp.RawModule(
    code=r"""
// The matrix M has its columns packed in words. The state is kept in the GPU, so that
// all steps are enqueued without waiting for the results of the previous ones:
//   state[0] : number of pivots found so far, i.e. row of the next pivot
//   state[1] : row with the next pivot (nRows, if the column has no pivot)

// Find the pivot of the column, and the rows with a 1 in that column.
extern "C" __global__ void findPivot(
    const unsigned int* M, unsigned char* hasOne, int* state,
    const int nRows, const int nWords, const int col)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nRows) return;

    hasOne[i] = (M[(size_t)i * nWords + col / 32] >> (col % 32)) & 1;
    if (hasOne[i] && i >= state[0]) atomicMin(&state[1], i);
}

// Swap the row of the pivot with the row state[0], and copy it to pivotRow.
extern "C" __global__ void swapRows(
    unsigned int* M, unsigned int* pivotRow, const int* state,
    const int nRows, const int nWords)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nWords || state[1] == nRows) return;

    unsigned int* target = M + ((size_t)state[0] * nWords + w);
    unsigned int* source = M + ((size_t)state[1] * nWords + w);

    pivotRow[w] = *source;
    *source = *target;
    *target = pivotRow[w];
}

// Add the row of the pivot to all other rows with a 1 in the column of the pivot. The
// words before the one of the pivot are zero in pivotRow.
extern "C" __global__ void eliminate(
    unsigned int* M, const unsigned int* pivotRow, const unsigned char* hasOne,
    const int* state, const int size, const int nRows, const int nWords,
    const int firstWord)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size || state[1] == nRows) return;

    const int row = i / (nWords - firstWord);
    const int w = firstWord + i % (nWords - firstWord);

    // the row that was swapped with the one of the pivot has a 0 in the column
    if (hasOne[row] && row != state[0] && row != state[1])
        M[(size_t)row * nWords + w] ^= pivotRow[w];
}

// Update the state for the next column.
extern "C" __global__ void nextPivot(int* state, const int nRows)
{
    if (state[1] < nRows) state[0]++;
    state[1] = nRows;
}
""",
)

# Half-precision floating-point type, converted from and to single precision by instructions
# of the GPU. It is defined here because the header files with the equivalent types of CuPy
# and CUDA depend on the version, and may not be available when the kernels are compiled.
halfPrecisionCode = r"""
struct half_t {
    unsigned short bits;

    __device__ explicit half_t(float x) {
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    }
    __device__ operator float() const {
        float x;
        asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
        return x;
    }
};
"""

# The messages and LLRs are stored with the type msg_t, and calculated with the type real_t.
# The codewords are contiguous in memory, i.e. the message of the edge e and codeword b
# is ctv[e * B + b], so that neighboring threads access neighboring positions.
checkUpdateCode = r"""
#if DEGREE <= 64
#define UNROLL _Pragma("unroll")  // the messages of the check node fit in registers
#else
#define UNROLL
#endif

// Update the messages of the check nodes with DEGREE edges, and flag the codewords
// with parity errors in the hard decisions of the a posteriori LLRs.
extern "C" __global__ void checkUpdate(
    const msg_t* post, const int* edgeVar, msg_t* ctv, int* fail,
    const unsigned int size, const int firstEdge, const int B)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;

    const int b = i % B;  // codeword
    const int edge = firstEdge + (i / B) * DEGREE;  // first edge of the check node
    msg_t* out = ctv + ((size_t)edge * B + b);

    real_t msg[DEGREE];
    int parity = 0;

    // variable-to-check messages
    UNROLL
    for (int e = 0; e < DEGREE; e++) {
        const real_t llr = (real_t)post[(size_t)edgeVar[edge + e] * B + b];
        parity ^= (llr < 0);
        msg[e] = llr - (real_t)out[(size_t)e * B];
    }
    if (parity) fail[b] = 1;

#ifdef SPA
    // products of the messages before (prefix) and after (suffix) each edge
    real_t prefix[DEGREE];
    real_t prod = 1;
    UNROLL
    for (int e = 0; e < DEGREE; e++) {
        msg[e] = tanh(msg[e] / 2);
        prefix[e] = prod;
        prod *= msg[e];
    }
    real_t suffix = 1;
    UNROLL
    for (int e = DEGREE - 1; e >= 0; e--) {
        prod = prefix[e] * suffix;
        prod = min((real_t)0.999999, max((real_t)-0.999999, prod));
        out[(size_t)e * B] = (msg_t)(2 * atanh(prod));
        suffix *= msg[e];
    }
#else
    // two smallest magnitudes and product of the signs
    real_t min1 = MAX_MSG, min2 = MAX_MSG;
    int indMin = -1, negative = 0;
    UNROLL
    for (int e = 0; e < DEGREE; e++) {
        const real_t mag = fabs(msg[e]);
        negative ^= (msg[e] < 0);
        if (mag < min1) { min2 = min1; min1 = mag; indMin = e; }
        else if (mag < min2) min2 = mag;
    }
    UNROLL
    for (int e = 0; e < DEGREE; e++) {
        const real_t mag = (e == indMin) ? min2 : min1;
        out[(size_t)e * B] = (msg_t)((negative ^ (msg[e] < 0)) ? -mag : mag);
    }
#endif
}
"""

varUpdateCode = r"""
// Update the a posteriori LLRs of the codewords that are still being decoded.
extern "C" __global__ void varUpdate(
    const msg_t* llr, const msg_t* ctv, const int* varStart, const int* varEdges,
    const int* fail, msg_t* post, const unsigned int size, const int B)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;

    const int b = i % B;  // codeword
    const int v = i / B;  // variable node
    if (!fail[b]) return;

    real_t sum = (real_t)llr[i];
    for (int e = varStart[v]; e < varStart[v + 1]; e++)
        sum += (real_t)ctv[(size_t)varEdges[e] * B + b];

    post[i] = (msg_t)sum;
}
"""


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
    """
    args = tuple(np.int32(arg) if isinstance(arg, int) else arg for arg in args)
    kernel((ceilDiv(size, THREADS),), (THREADS,), args)


@lru_cache(maxsize=None)
def getDecodingKernel(name, prec, alg="MSA", degree=1):
    """
    Compile a kernel of the belief propagation decoder.

    Parameters
    ----------
    name : str
        Name of the kernel ('checkUpdate' or 'varUpdate').
    prec : str
        Name of the data type of the messages and LLRs ('float16', 'float32' or 'float64').
    alg : str, optional
        Rule used to update the check nodes ('SPA' or 'MSA'). [default: 'MSA']
    degree : int, optional
        Number of edges of the check nodes. [default: 1]

    Returns
    -------
    cp.Function
        Compiled kernel.

    Notes
    -----
    The kernel of the check nodes is compiled for each degree, so that its loops are unrolled
    and the messages of a check node are kept in the registers of the GPU. The compiled
    kernels are reused in the next calls.
    """
    options = PRECISION_OPTIONS[prec]
    if name == "checkUpdate":
        options += (f"-D{alg}", f"-DDEGREE={degree}")

    code = {"checkUpdate": checkUpdateCode, "varUpdate": varUpdateCode}[name]
    return cp.RawModule(code=halfPrecisionCode + code, options=options).get_function(name)


def processBatches(func, x, batchSize, *args):
    """
    Apply a GPU function to the columns of a matrix, in batches.

    Parameters
    ----------
    func : callable
        Function called as ``func(batch, *args)``, where `batch` is a cp.array of shape
        (rows, B). It returns a cp.array or a tuple of cp.array, whose last dimensions have
        size B.
    x : np.array or cp.array of shape (rows, N)
        Input matrix, with one codeword (or sequence of bits) per column.
    batchSize : int
        Maximum number of columns processed at a time.
    args : optional
        Additional arguments of `func`, which are the same for all batches.

    Returns
    -------
    outputs : list of np.array or cp.array
        Outputs of `func` for the :math:`N` columns, in the same memory (CPU or GPU) as `x`.
    """
    N = x.shape[1]
    xp = cp.get_array_module(x)
    toOutput = cp.asnumpy if xp is np else cp.asarray

    outputs = None
    for start in range(0, N, batchSize):
        batch = slice(start, min(start + batchSize, N))
        results = func(cp.asarray(x[:, batch]), *args)
        if not isinstance(results, tuple):
            results = (results,)

        if N <= batchSize:
            return [toOutput(result) for result in results]

        if outputs is None:
            outputs = [xp.empty(r.shape[:-1] + (N,), dtype=r.dtype) for r in results]
        for output, result in zip(outputs, results):
            output[..., batch] = toOutput(result)

    return outputs


def packBits(x):
    """
    Pack the rows of a binary matrix into 32-bit words.

    Parameters
    ----------
    x : np.array, cp.array or scipy.sparse matrix of shape (rows, cols)
        Binary matrix.

    Returns
    -------
    words : cp.array of uint32, of shape (rows, ceil(cols / 32))
        Packed matrix. The column :math:`j` is the bit :math:`j \\bmod 32` (from the least
        significant one) of the word :math:`\\lfloor j/32 \\rfloor`, and the last word is
        padded with zeros.
    """
    rows, cols = x.shape
    numWords = ceilDiv(cols, WORD)
    words = cp.empty((rows, numWords), dtype=cp.uint32)

    # pack blocks of rows, to limit the memory used by the unpacked matrix in the GPU
    blockRows = max(BATCH_BITS // max(cols, 1), 1)
    for start in range(0, rows, blockRows):
        block = x[start : start + blockRows]
        block = cp.asarray(block.toarray() if issparse(block) else block)

        padded = cp.zeros((block.shape[0], numWords * WORD), dtype=cp.uint8)
        padded[:, :cols] = block
        packed = cp.packbits(padded, bitorder="little").view(cp.uint32)
        words[start : start + blockRows] = packed.reshape(-1, numWords)

    return words


def unpackBits(words, cols):
    """
    Unpack the rows of a binary matrix from 32-bit words.

    Parameters
    ----------
    words : cp.array of uint32, of shape (rows, ceil(cols / 32))
        Packed matrix, as returned by :func:`packBits`.
    cols : int
        Number of columns of the unpacked matrix.

    Returns
    -------
    x : cp.array of uint8, of shape (rows, cols)
        Binary matrix.
    """
    rowBytes = cp.ascontiguousarray(words).view(cp.uint8)
    bits = cp.unpackbits(rowBytes, bitorder="little")

    return bits.reshape(len(words), -1)[:, :cols]


def gaussElim(M):
    r"""
    Perform Gaussian elimination over GF(2) to reduce a binary matrix to row echelon form.

    Parameters
    ----------
    M : np.array, cp.array or scipy.sparse matrix of shape (m, n)
        Input binary matrix.

    Returns
    -------
    matrix : np.array of uint8, of shape (m, n)
        Matrix in reduced row echelon form (mod 2).

    Notes
    -----
    This is the GPU version of :func:`optic.comm.fec.gaussElim`. As the reduced row echelon
    form of a matrix is unique, both versions give the same result.

    The columns are packed in 32-bit words, so that the XOR of two rows is calculated with
    :math:`n/32` operations. For each column, the kernels find the pivot, swap the rows and
    add the row of the pivot to all rows with a 1 in the column, in parallel. The position of
    the pivot is kept in the GPU, which avoids the synchronization with the CPU at each step.
    """
    packed = packBits(M)
    m, n = M.shape
    numWords = packed.shape[1]

    state = cp.array([0, m], dtype=cp.int32)
    hasOne = cp.empty(m, dtype=cp.uint8)
    pivotRow = cp.empty(numWords, dtype=cp.uint32)

    findPivot, swapRows, eliminate, nextPivot = (
        eliminationKernels.get_function(name)
        for name in ("findPivot", "swapRows", "eliminate", "nextPivot")
    )

    for col in range(n):
        firstWord = col // WORD
        size = m * (numWords - firstWord)

        launchKernel(findPivot, m, packed, hasOne, state, m, numWords, col)
        launchKernel(swapRows, numWords, packed, pivotRow, state, m, numWords)
        launchKernel(
            eliminate, size, packed, pivotRow, hasOne, state, size, m, numWords, firstWord
        )
        nextPivot((1,), (1,), (state, np.int32(m)))

        # check from time to time if all pivots were already found
        if col % 256 == 0 and int(state[0]) == m:
            break

    # unpack in the CPU, since the unpacked matrix may not fit in the memory of the GPU
    rowBytes = cp.asnumpy(packed).view(np.uint8)
    return np.unpackbits(rowBytes, axis=1, count=n, bitorder="little")


def par2gen(H):
    r"""
    Convert a binary parity-check matrix H into a systematic generator matrix G over GF(2).

    Parameters
    ----------
    H : np.array or scipy.sparse matrix of shape (n - k, n)
        Parity-check matrix with entries in {0, 1}.

    Returns
    -------
    G : np.array of shape (k, n)
        Systematic generator matrix :math:`G = [I_k | P]`.
    colSwaps : np.array of shape (n,)
        Indices representing the column permutations applied to H to obtain Hm.
    Hm : np.array or scipy.sparse matrix of shape (n - k, n)
        Parity-check matrix with the columns reordered to match G, of the same type as H.

    Notes
    -----
    This is the GPU version of :func:`optic.comm.fec.par2gen`, where the relation between
    :math:`G` and :math:`H` is derived. The Gaussian elimination, which has a cost of
    :math:`\mathcal{O}(m^2n)` for :math:`m = n-k`, is performed in the GPU with
    :func:`gaussElim`.
    """
    if issparse(H):
        H = H.tocsr()

    n = H.shape[1]
    k = n - H.shape[0]

    Hs = gaussElim(H)

    # move the columns of the identity to the end
    colWeights = np.sum(Hs, axis=0)
    indP = np.flatnonzero(colWeights > 1)
    indI = np.flatnonzero(colWeights == 1)
    colSwaps = np.hstack((indP, indI))

    # systematic generator matrix G
    G = np.hstack((np.eye(k, dtype=np.uint8), Hs[:, colSwaps[:k]].T))

    return G, colSwaps, H[:, colSwaps]


def parityProduct(bits, P):
    r"""
    Calculate the product of a packed and an unpacked binary matrix over GF(2).

    Parameters
    ----------
    bits : cp.array of shape (k, N)
        Binary sequences :math:`U`, one per column.
    P : cp.array of uint32, of shape (rows, ceil(k / 32))
        Matrix :math:`P`, packed by :func:`packBits`.

    Returns
    -------
    parity : cp.array of uint8, of shape (rows, N)
        Product :math:`PU \pmod 2`.

    Notes
    -----
    Both matrices are packed along the dimension of size :math:`k`. Each element of the
    product is the parity of the number of ones of a bitwise AND, which is accumulated over
    the :math:`k/32` words with XOR operations,

    .. math::
        (PU)_{ij} = \mathrm{popcount}\left(\bigoplus_{w}
        P_{iw} \wedge U_{wj}\right) \bmod 2. \tag{1}

    Each thread calculates several rows for one codeword, so that the words of :math:`U` read
    from the memory are reused, and the threads of a block share the same words of :math:`P`.
    """
    rows, numWords = P.shape
    N = bits.shape[1]

    # layout expected by the kernel: groups of ROWS rows, with contiguous words of the same
    # column of P, and contiguous codewords in U
    numGroups = ceilDiv(rows, ROWS)
    groups = cp.zeros((numGroups * ROWS, numWords), dtype=cp.uint32)
    groups[:rows] = P
    groups = groups.reshape(numGroups, ROWS, numWords).transpose(0, 2, 1)

    parity = cp.empty((rows, N), dtype=cp.uint8)
    size = numGroups * N
    launchKernel(
        encodingKernels.get_function("parityProduct"),
        size,
        cp.ascontiguousarray(groups),
        cp.ascontiguousarray(packBits(bits.T).T),
        parity,
        size,
        rows,
        numWords,
        N,
    )
    return parity


def encodeBatch(bits, P):
    """
    Encode a batch of binary sequences with the matrix that gives the parity bits.

    Parameters
    ----------
    bits : cp.array of shape (k, B)
        Binary input sequences to be encoded, one per column.
    P : cp.array of uint32, of shape (m, ceil(k / 32))
        Matrix that gives the :math:`m` parity bits, packed by :func:`packBits`.

    Returns
    -------
    codewords : cp.array of uint8, of shape (k + m, B)
        Systematic codewords, one per column.
    """
    bits = bits.astype(cp.uint8)

    return cp.concatenate((bits, parityProduct(bits, P)))


def encodeWithParity(bits, P):
    r"""
    Encode binary sequences with the matrix that gives the parity bits.

    Parameters
    ----------
    bits : np.array or cp.array of shape (k, N)
        Binary input sequences to be encoded, one per column.
    P : cp.array of uint32, of shape (m, ceil(k / 32))
        Matrix that gives the :math:`m` parity bits, packed by :func:`packBits`.

    Returns
    -------
    codewords : np.array or cp.array of uint8, of shape (k + m, N)
        Codewords :math:`[\mathbf{u} \,|\, \mathbf{p}]`, with
        :math:`\mathbf{p}^T = P\mathbf{u}^T \pmod 2`, in the same memory as `bits`.
    """
    n = bits.shape[0] + P.shape[0]
    batchSize = max(BATCH_BITS // n, 1)

    return processBatches(encodeBatch, bits, batchSize, P)[0]


def encoder(G, bits, systematic=True):
    r"""
    Encode binary sequences using a generator matrix over GF(2).

    Parameters
    ----------
    G : np.array or cp.array of shape (k, n)
        Binary generator matrix.
    bits : np.array or cp.array of shape (k, N)
        Binary input sequences to encode. Each column is a bit sequence of length :math:`k`.
    systematic : bool, optional
        If True, the generator matrix is assumed to be in systematic form. If False, the
        generator matrix is treated as a general linear transformation. [default: True]

    Returns
    -------
    codewords : np.array or cp.array of uint8, of shape (n, N)
        Encoded binary codewords, one per column, in the same memory (CPU or GPU) as `bits`.

    Notes
    -----
    This is the GPU version of :func:`optic.comm.fec.encoder`. All codewords
    :math:`\mathbf{c} = \mathbf{u}G \pmod 2` are calculated in parallel by
    :func:`parityProduct`, with 32 bits processed per operation. In the systematic case,
    :math:`G = [I_k \,|\, P]`, only the parity bits are calculated.
    """
    if systematic:
        return encodeWithParity(bits, packBits(G[:, G.shape[0] :].T))

    batchSize = max(BATCH_BITS // G.shape[1], 1)

    return processBatches(parityProduct, bits, batchSize, packBits(G.T))[0]


def encodeTriang(bits, P1, P2):
    r"""
    Encode binary sequences using two parity matrices for LDPC encoding.

    Parameters
    ----------
    bits : np.array or cp.array of shape (k, N)
        Binary input sequences. Each column is a bit sequence to be encoded.
    P1 : np.array of shape (m1, k)
        First parity matrix.
    P2 : np.array of shape (m2, k)
        Second parity matrix.

    Returns
    -------
    codewords : np.array or cp.array of uint8, of shape (k + m1 + m2, N)
        Encoded codewords, one per column, in the same memory (CPU or GPU) as `bits`.

    Notes
    -----
    This is the GPU version of :func:`optic.comm.fec.encodeTriang`. With the matrices
    :math:`P_1` and :math:`P_2` obtained by :func:`optic.comm.fec.triangP1P2`, the codewords are

    .. math::
        \mathbf{c} = [\mathbf{u} \,|\, \mathbf{p}_1 \,|\, \mathbf{p}_2], \qquad
        \begin{bmatrix}\mathbf{p}_1^T \\ \mathbf{p}_2^T\end{bmatrix} =
        \begin{bmatrix}P_1 \\ P_2\end{bmatrix}\mathbf{u}^T \pmod 2. \tag{1}

    References
    ----------
    [1] T. J. Richardson and R. L. Urbanke, "Efficient encoding of low-density parity-check codes," IEEE Transactions on Information Theory, vol. 47, no. 2, pp. 638-656, Feb 2001.
    """
    return encodeWithParity(bits, packBits(np.vstack((P1, P2))))


def encodeBatchDVBS2(bits, rowStart, cols):
    r"""
    Encode a batch of binary sequences with a DVB-S2 LDPC code.

    Parameters
    ----------
    bits : cp.array of shape (k, B)
        Binary input sequences to be encoded, one per column.
    rowStart : cp.array of int32, of shape (m + 1,)
        The nonzero elements of the row :math:`i` of the matrix :math:`A` (see
        :func:`encodeDVBS2`) are given by the elements of `cols` from ``rowStart[i]`` to
        ``rowStart[i + 1] - 1``.
    cols : cp.array of int32
        Columns of the nonzero elements of :math:`A`, sorted by row.

    Returns
    -------
    codewords : cp.array of uint8, of shape (k + m, B)
        Systematic codewords, one per column.
    """
    bits = bits.astype(cp.uint8)
    k, B = bits.shape
    m = len(rowStart) - 1

    words = cp.ascontiguousarray(packBits(bits).T)  # one row per group of 32 codewords
    parity = cp.empty((len(words), m), dtype=cp.uint32)

    launchKernel(
        encodingKernels.get_function("accumulateParity"),
        len(words) * THREADS,  # one block of threads per group of codewords
        words,
        rowStart,
        cols,
        parity,
        k,
        m,
    )
    return cp.concatenate((bits, unpackBits(parity.T, B)))


def encodeDVBS2(bits, A):
    r"""
    Encode multiple binary sequences using a DVB-S2 LDPC parity-check matrix.

    Parameters
    ----------
    bits : np.array or cp.array of shape (k, N)
        Binary input sequences to be encoded. Each column represents a bit sequence of length :math:`k`.
    A : np.array or scipy.sparse matrix of shape (m, k)
        Matrix corresponding to the first :math:`k` columns of the parity-check matrix :math:`H`.

    Returns
    -------
    codewords : np.array or cp.array of uint8, of shape (n, N)
        Encoded binary codewords, one per column, in the same memory (CPU or GPU) as `bits`.

    Notes
    -----
    This is the GPU version of :func:`optic.comm.fec.encodeDVBS2`. The parity bits are given by
    the recursion

    .. math::
        p_i = p_{i-1} \oplus (A\mathbf{u}^T)_i, \quad i = 0, \dots, m-1, \quad p_{-1} = 0. \tag{1}

    - Each word stores the same bit of 32 codewords, which are encoded simultaneously by
      bitwise XOR operations.
    - Only the nonzero elements of the sparse matrix :math:`A` are used.
    - The recursion is parallelized by splitting the parity bits into segments. Each thread
      runs (1) within a segment starting from zero, and then adds the last parity bit
      of the previous segment, which is the XOR of the last results of the previous threads.
    """
    A = csr_matrix(A)
    m, k = A.shape
    rowStart = cp.asarray(A.indptr, dtype=cp.int32)
    cols = cp.asarray(A.indices, dtype=cp.int32)
    batchSize = max(BATCH_BITS // (k + m), 1)

    return processBatches(encodeBatchDVBS2, bits, batchSize, rowStart, cols)[0]


def packParity(param, *matrices):
    r"""
    Pack the matrix used to calculate the parity bits, and keep it for the next calls.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters of the encoder. The packed matrix is stored in ``param.parityGPU``.
    matrices : np.array
        Either the systematic generator matrix :math:`G = [I_k \,|\, P]` or the pair of parity
        matrices :math:`P_1` and :math:`P_2`.

    Returns
    -------
    P : cp.array of uint32, of shape (m, ceil(k / 32))
        Packed matrix that gives the parity bits, :math:`\mathbf{p}^T = P\mathbf{u}^T`.
    """
    stored = getattr(param, "parityGPU", None)

    # the stored matrix is only valid for the same arrays it was calculated from
    if (
        stored is not None
        and len(stored["matrices"]) == len(matrices)
        and all(old is new for old, new in zip(stored["matrices"], matrices))
    ):
        return stored["P"]

    if len(matrices) == 1:
        G = matrices[0]
        P = packBits(G[:, G.shape[0] :].T)
    else:
        P = packBits(np.vstack(matrices))
    param.parityGPU = {"matrices": matrices, "P": P}

    return P


def encodeLDPC(bits, param):
    r"""
    Encode binary sequences using a parity-check matrix of a LDPC code.

    Parameters
    ----------
    bits : np.array or cp.array of shape (k, N)
        Binary input sequences to be encoded. Each column is a bit sequence of length :math:`k` bits.
    param : optic.utils.parameters object
        Object containing the following attributes:

        - param.mode : Mode of operation ('DVBS2', 'IEEE_802.11nD2', or 'AR4JA') [default: 'DVBS2'].
        - param.n : Codeword length :math:`n` [default: 64800].
        - param.R : Code rate :math:`R` [default: '4/5'].
        - param.H : Binary parity-check matrix :math:`H` of shape :math:`(n - k, n)` [default: None].
        - param.G : Binary generator matrix :math:`G` of shape :math:`(k, n)` [default: None].
        - param.systematic : boolean indicator if the generator matrix is assumed to be in systematic form. [default: True]
        - param.P1 : Matrix of shape (m1, k) used for encoding in triangular mode [default: None].
        - param.P2 : Matrix of shape (m2, k) used for encoding in triangular mode [default: None].
        - param.path : Path to the folder containing ALIST files for the specified mode [default: None].

    Returns
    -------
    codewords : np.array or cp.array of uint8, of shape (n, N)
        Binary encoded codewords. Each column is a codeword of length :math:`n` corresponding to the
        respective input bit sequence. The array is in the same memory (CPU or GPU) as `bits`.

    Notes
    -----
    This is the GPU version of :func:`optic.comm.fec.encodeLDPC`, with the same parameters and
    results. All codewords are encoded in parallel, with the method that corresponds to
    the ``mode``:

    - ``'DVBS2'``: sparse product and parallel accumulator, see :func:`encodeDVBS2`.
    - ``'IEEE_802.11nD2'``: product by the parity matrices :math:`P_1` and :math:`P_2` (see
      :func:`encodeTriang`) or, if :math:`H` cannot be triangularized, by the generator matrix.
    - ``'AR4JA'``: product by the generator matrix obtained with :func:`par2gen`, see
      :func:`encoder`.

    As in the CPU version, the matrices computed in the first call are stored in ``param``
    (``H``, ``G``, ``P1``, ``P2``), with the columns of ``param.H`` permuted to the order of
    the bits of the codewords, and reused in the next calls and by :func:`decodeLDPC`. The
    packed matrix used by the GPU is also stored (``parityGPU``).

    The GPU is used efficiently if many codewords are encoded per call. If `bits` is a CuPy
    array, the codewords are kept in the GPU and there are no transfers to the CPU.

    References
    ----------
    [1] T. J. Richardson and R. L. Urbanke, "Efficient encoding of low-density parity-check codes," IEEE Transactions on Information Theory, vol. 47, no. 2, pp. 638-656, Feb 2001.
    """
    # check input parameters
    mode = getattr(param, "mode", "DVBS2")
    n = getattr(param, "n", 64800)
    R = getattr(param, "R", "4/5")
    H = getattr(param, "H", None)
    G = getattr(param, "G", None)
    systematic = getattr(param, "systematic", True)
    P1 = getattr(param, "P1", None)
    P2 = getattr(param, "P2", None)
    path = getattr(param, "path", None)

    if mode not in ("DVBS2", "IEEE_802.11nD2", "AR4JA"):
        logg.error(
            f"Unsupported mode: {mode}. Supported modes are: DVBS2, IEEE_802.11nD2, AR4JA."
        )
        return None

    if H is None:
        filename = f"{path or ''}LDPC_{mode}_{n}b_R{R.replace('/', '')}.txt"
        try:
            H = readAlist(filename)
        except FileNotFoundError:
            logg.error(
                f"File {filename} not found. Please provide a valid parity-check matrix H."
            )
            return None
        param.H = H

    if mode == "DVBS2":
        return encodeDVBS2(bits, H[:, : n - H.shape[0]])

    if mode == "IEEE_802.11nD2" and G is None and (P1 is None or P2 is None):
        # attempt to triangularize H
        P1, P2, Hm = triangP1P2(H)
        if P1 is not None:
            param.P1, param.P2 = P1, P2
            param.H = csr_matrix(Hm)

    if mode == "IEEE_802.11nD2" and P1 is not None and P2 is not None:
        return encodeWithParity(bits, packParity(param, P1, P2))

    if G is None:
        G, _, Hm = par2gen(H)  # get systematic generator matrix G
        param.G = G
        param.H = csr_matrix(Hm)

    if systematic:
        codewords = encodeWithParity(bits, packParity(param, G))
    else:
        codewords = encoder(G, bits, systematic)

    return codewords[0:n, :]


def encodeHamming(bits, param):
    r"""
    Encode binary sequences using a Hamming code.

    Parameters
    ----------
    bits : np.array or cp.array of shape (k, N)
        Binary input sequences to encode. Each column is a bit sequence of length :math:`k`.
    param : optic.utils.parameters object
        Object containing the following attributes:

        - param.m : number of check bits for the Hamming code [default: 3].
        - param.extended : boolean indication of whether to use the extended Hamming code [default: False].

    Returns
    -------
    codewords : np.array or cp.array of uint8, of shape (n, N)
        Encoded binary codewords, one per column, in the same memory (CPU or GPU) as `bits`.

    Notes
    -----
    This is the GPU version of :func:`optic.comm.fec.encodeHamming`. The attributes ``param.H``
    (parity-check matrix in the column order of the codewords), ``param.n`` (code length) and
    ``param.R`` (code rate) are added to `param`, to be used by :func:`decodeLDPC`.

    References
    ----------
    [1] R. W. Hamming, "Error detecting and error correcting codes," Bell System Technical Journal, vol. 29, no. 2, pp. 147-160, April 1950.
    """
    m = getattr(param, "m", 3)
    extended = getattr(param, "extended", False)

    H = hammingParityCheckMatrix(m, extended)
    if H is None:
        return None

    G, _, Hm = par2gen(H)
    k, n = G.shape
    param.H = csr_matrix(Hm)
    param.n = n
    param.R = k / n

    if bits.shape[0] != k:
        logg.error(
            f"Input bits have {bits.shape[0]} rows, but expected {k} for m={m} and extended={extended}."
        )
        return None

    return encoder(G, bits)


def tannerGraph(H):
    r"""
    Obtain the edge lists of the Tanner graph of a parity-check matrix.

    Parameters
    ----------
    H : np.array or scipy.sparse matrix of shape (m, n)
        Binary parity-check matrix.

    Returns
    -------
    checkGroups : list of tuple
        Groups of check nodes with the same degree, given by the tuples (degree, index of
        the first edge, number of check nodes).
    edgeVar : cp.array of int32, of shape (E,)
        Variable node of each edge.
    varStart : cp.array of int32, of shape (n + 1,)
        The edges of the variable node :math:`v` are given by the elements of `varEdges` from
        ``varStart[v]`` to ``varStart[v + 1] - 1``.
    varEdges : cp.array of int32, of shape (E,)
        Edges sorted by variable node.

    Notes
    -----
    Each nonzero element of :math:`H` is an edge between a check node (row) and a variable
    node (column). The edges are numbered along the check nodes, which are sorted by
    degree. Hence, the edges of the :math:`i`-th check node of a group with degree
    :math:`d_c` start at :math:`e_0 + i\,d_c`, where :math:`e_0` is the first edge of the group.
    """
    H = csr_matrix(H)
    H.eliminate_zeros()
    n = H.shape[1]

    # sort check nodes by degree
    checkDegrees = np.diff(H.indptr)
    H = H[np.argsort(checkDegrees, kind="stable")]

    checkGroups = []
    firstEdge = 0
    for degree, numChecks in zip(*np.unique(checkDegrees, return_counts=True)):
        if degree > 0:
            checkGroups.append((int(degree), firstEdge, int(numChecks)))
            firstEdge += int(degree * numChecks)

    varDegrees = np.bincount(H.indices, minlength=n)
    varStart = np.concatenate(([0], np.cumsum(varDegrees)))
    varEdges = np.argsort(H.indices, kind="stable")

    return (
        checkGroups,
        cp.asarray(H.indices, dtype=cp.int32),
        cp.asarray(varStart, dtype=cp.int32),
        cp.asarray(varEdges, dtype=cp.int32),
    )


def beliefPropagation(llrs, graph, maxIter, alg="SPA"):
    r"""
    Decode a batch of codewords in parallel with belief propagation.

    Parameters
    ----------
    llrs : cp.array of shape (n, B)
        Log-likelihood ratios (LLRs) of the received codeword bits, one codeword per column. The
        data type defines the precision of the decoder (np.float16, np.float32 or np.float64).
    graph : tuple
        Edge lists of the Tanner graph, as returned by :func:`tannerGraph`.
    maxIter : int
        Maximum number of iterations.
    alg : str, optional
        Decoding algorithm ('SPA' for sum-product or 'MSA' for min-sum). [default: 'SPA']

    Returns
    -------
    finalLLR : cp.array of shape (n, B)
        A posteriori LLRs after decoding.
    lastIter : cp.array of int32, of shape (B,)
        Index of the last iteration executed for each codeword.
    frameDecodingFail : cp.array of int8, of shape (B,)
        Flags indicating decoding success (0) or failure (1) for each codeword.

    Notes
    -----
    The algorithms are the ones of :func:`optic.comm.fec.sumProductAlgorithm` and
    :func:`optic.comm.fec.minSumAlgorithm`, where the equations are discussed. All nodes and
    all codewords are updated in parallel, with one thread per pair of node and codeword. In
    the iteration :math:`t`:

    1. *Check nodes.* Only the messages :math:`m_{c\to v}` and the a posteriori LLRs
       :math:`\tilde{L}_v` are stored. The variable-to-check messages are recovered from them,

       .. math::
           m_{v\to c}^{(t)} = \tilde{L}_v^{(t-1)} - m_{c\to v}^{(t-1)}, \qquad
           \tilde{L}_v^{(0)} = L_v, \quad m_{c\to v}^{(0)} = 0, \tag{1}

       and used to calculate the new messages :math:`m_{c\to v}^{(t)}`, with the
       sum-product or the min-sum rule. As :math:`\tilde{L}_v^{(t-1)}` is available, the
       same kernel calculates the syndrome of the previous iteration.

    2. *Variable nodes.* For the codewords with a nonzero syndrome,

       .. math::
           \tilde{L}_v^{(t)} = L_v + \sum_{c\in\mathcal{N}(v)} m_{c\to v}^{(t)}. \tag{2}

    The LLRs of the codewords with zero syndrome are therefore the ones of the iteration in
    which they were decoded, as if each codeword was decoded separately. Moreover, when
    enough codewords are finished, they are removed from the arrays, such that the cost of the
    next iterations is proportional to the number of codewords still being decoded.
    """
    checkGroups, edgeVar, varStart, varEdges = graph
    n, B = llrs.shape
    numEdges = len(edgeVar)
    prec = llrs.dtype.name

    checkKernels = [
        (getDecodingKernel("checkUpdate", prec, alg, degree), degree, firstEdge, numChecks)
        for degree, firstEdge, numChecks in checkGroups
    ]
    varUpdate = getDecodingKernel("varUpdate", prec)

    finalLLR = cp.empty_like(llrs)
    lastIter = np.zeros(B, dtype=np.int32)
    frameDecodingFail = np.zeros(B, dtype=np.int8)

    channelLLR = cp.ascontiguousarray(llrs)
    postLLR = channelLLR.copy()
    msgCtoV = cp.zeros((numEdges, B), dtype=llrs.dtype)
    fail = cp.empty(B, dtype=cp.int32)
    indCw = np.arange(B)  # codewords in the columns of the arrays

    for indIter in range(maxIter + 1):
        # Check-to-variable update, and parity check of the previous iteration
        fail.fill(0)
        for checkUpdate, degree, firstEdge, numChecks in checkKernels:
            size = numChecks * B
            launchKernel(
                checkUpdate, size, postLLR, edgeVar, msgCtoV, fail, size, firstEdge, B
            )
        if indIter == 0:
            fail.fill(1)  # at least one iteration is executed

        active = cp.asnumpy(fail) == 1
        numActive = np.count_nonzero(active)
        lastIter[indCw[active]] = min(indIter, maxIter - 1)

        if numActive == 0 or indIter == maxIter:
            finalLLR[:, cp.asarray(indCw)] = postLLR
            frameDecodingFail[indCw[active]] = 1
            break

        # Remove the codewords already decoded
        if numActive <= COMPACT_RATIO * B:
            decoded = cp.asarray(np.flatnonzero(~active))
            finalLLR[:, cp.asarray(indCw[~active])] = postLLR[:, decoded]

            remaining = cp.asarray(np.flatnonzero(active))
            channelLLR = cp.take(channelLLR, remaining, axis=1)
            postLLR = cp.take(postLLR, remaining, axis=1)
            msgCtoV = cp.take(msgCtoV, remaining, axis=1)
            fail = fail[remaining]
            indCw = indCw[active]
            B = numActive

        # A posteriori LLR update
        size = n * B
        launchKernel(
            varUpdate, size, channelLLR, msgCtoV, varStart, varEdges, fail, postLLR, size, B
        )

    return finalLLR, cp.asarray(lastIter), cp.asarray(frameDecodingFail)


def decodeBatch(llrs, graph, maxIter, alg, prec):
    """
    Decode a batch of LDPC codewords, with depuncturing and hard decision.

    Parameters
    ----------
    llrs : cp.array of shape (n, B)
        LLRs of the received codeword bits, one codeword per column. The number of rows is
        smaller than the length of the code if the codewords are punctured.
    graph : tuple
        Edge lists of the Tanner graph, as returned by :func:`tannerGraph`.
    maxIter : int
        Maximum number of iterations.
    alg : str
        Decoding algorithm ('SPA' for sum-product or 'MSA' for min-sum).
    prec : np.dtype
        Data type of the messages and LLRs (np.float16, np.float32 or np.float64).

    Returns
    -------
    decodedBits : cp.array of int8, of shape (n, B)
        Decoded bits.
    outputLLRs : cp.array of shape (n, B)
        A posteriori LLRs after decoding.
    frameErrors : cp.array of int8, of shape (B,)
        Flags indicating decoding success (0) or failure (1) for each codeword.
    lastIter : cp.array of int32, of shape (B,)
        Index of the last iteration executed for each codeword.
    """
    numReceived, B = llrs.shape
    varStart = graph[2]
    n = len(varStart) - 1  # length of the code, including punctured bits

    # clip LLRs, and depuncture them if necessary
    channelLLR = cp.zeros((n, B), dtype=prec)
    channelLLR[:numReceived] = cp.clip(llrs, -200, 200)

    outputLLRs, lastIter, frameErrors = beliefPropagation(
        channelLLR, graph, maxIter, alg
    )
    outputLLRs = outputLLRs[:numReceived]  # remove punctured bits
    decodedBits = (outputLLRs < 0).astype(cp.int8)

    return decodedBits, outputLLRs, frameErrors, lastIter


def decodeLDPC(llrs, param):
    r"""
    Decode multiple LDPC codewords using the belief propagation algorithms.

    Parameters
    ----------
    llrs : np.array or cp.array of shape (n, numCodewords)
        Array of log-likelihood ratios (LLRs) for each bit of the received codewords.
        Codewords are assumed to be disposed in columns.
    param : optic.utils.parameters object
        Object containing the following attributes:

        - param.H : Sparse binary parity-check matrix of shape (m, n) [default: None].
        - param.maxIter : Maximum number of iterations for belief propagation [default: 25].
        - param.alg : Decoding algorithm to use ('SPA' for sum-product or 'MSA' for min-sum) [default: 'SPA'].
        - param.prec : Numerical precision of the messages and LLRs (np.float16, np.float32 or np.float64) [default: np.float32].
        - param.batchSize : Maximum number of codewords decoded in parallel. If None, it is chosen according to the size of the code [default: None].

    Returns
    -------
    decodedBits : np.array or cp.array of int8, of shape (n, numCodewords)
        Array of decoded bits for each codeword.
    outputLLRs : np.array or cp.array of shape (n, numCodewords)
        Array of updated log-likelihood ratios (LLRs) after decoding.
    frameErrors : np.array or cp.array of int8, of shape (numCodewords,)
        Flags indicating decoding success (0) or failure (1) for each codeword.

    Notes
    -----
    This is the GPU version of :func:`optic.comm.fec.decodeLDPC`, where the decoding problem and
    the algorithms are discussed. The parameters are the same, and the results are equal
    except for rounding errors. The outputs are in the same memory (CPU or GPU) as `llrs`.

    **Parallel processing.** The codewords are decoded simultaneously by
    :func:`beliefPropagation`, in batches limited by ``param.batchSize`` to bound the memory used
    in the GPU. The GPU is used efficiently if many codewords are decoded per call.

    The Tanner graph obtained in the first call is stored in ``param`` (``graphGPU``), and
    reused in the next calls with the same :math:`H`.

    **Precision.** With ``param.prec = np.float16`` the messages are stored in half precision
    and the calculations are performed in single precision. The speed of the decoder is limited
    by the bandwidth of the memory of the GPU, hence this option makes it faster, at
    the cost of rounding the messages to 11 significant bits. The LLRs returned are
    also in half precision.

    **Practical aspects.** As in the CPU version, the input LLRs are clipped to
    :math:`[-200, 200]`, and the positions missing in punctured codes are filled with
    :math:`L_v=0` for the decoding, and removed from the output.
    """
    # check input parameters
    H = getattr(param, "H", None)
    maxIter = getattr(param, "maxIter", 25)
    alg = getattr(param, "alg", "SPA")
    prec = np.dtype(getattr(param, "prec", np.float32))
    batchSize = getattr(param, "batchSize", None)

    if H is None:
        logg.error("H is None. Please provide a valid parity-check matrix.")
        return None, None, None

    if alg not in ("SPA", "MSA"):
        logg.error(f"Unsupported algorithm: {alg}. Supported algorithms are: SPA, MSA.")
        return None, None, None

    if prec.name not in PRECISION_OPTIONS:
        logg.error(
            f"Unsupported precision: {prec}. Supported ones are: float16, float32, float64."
        )
        return None, None, None

    numCodewords = llrs.shape[1]

    # the Tanner graph is kept for the next calls with the same parity-check matrix
    stored = getattr(param, "graphGPU", None)
    if stored is None or stored["H"] is not H:
        stored = {"H": H, "graph": tannerGraph(H)}
        param.graphGPU = stored
    graph = stored["graph"]
    numEdges = len(graph[1])

    if batchSize is None:
        batchSize = max(BATCH_EDGES // numEdges, 1)
    batchSize = min(batchSize, MAX_THREADS // numEdges)

    logg.info(f"Decoding {numCodewords} LDPC codewords with {alg}")
    decodedBits, outputLLRs, frameErrors, lastIter = processBatches(
        decodeBatch, llrs, batchSize, graph, maxIter, alg, prec
    )
    # reductions such as cp.sum fail with some CuPy versions on GPUs with compute capability
    # below 7.0, hence the statistics are calculated in the CPU
    numDecoded = numCodewords - np.count_nonzero(cp.asnumpy(frameErrors))
    meanIter = np.mean(cp.asnumpy(lastIter)) + 1
    logg.info(
        f"{numDecoded} of {numCodewords} codewords successfully decoded, "
        f"with {meanIter:.1f} iterations per codeword on average."
    )

    return decodedBits, outputLLRs, frameErrors
