"""
================================================================
Forward error correction (FEC) utilities (:mod:`optic.comm.fec`)
================================================================

.. autosummary::
   :toctree: generated/

   par2gen                  -- Parity-check matrix to generator matrix conversion.
   gaussElim                -- Gaussian elimination over GF(2).
   encoder                  -- Perform linear block encoding.
   encodeDVBS2              -- Encode binary sequences using a DVB-S2 LDPC parity-check matrix.
   encodeTriang             -- Encode binary sequences using lower-triangular parity-check matrices.
   sumProductAlgorithm      -- Belief propagation decoding using the sum-product algorithm.
   minSumAlgorithm          -- Belief propagation decoding using the min-sum algorithm.
   encodeLDPC               -- Encode binary sequences using a LDPC parity-check matrix.
   decodeLDPC               -- Decode multiple LDPC codewords using belief propagation.
   writeAlist               -- Save a binary parity-check matrix to ALIST format.
   openAlist                -- Open an ALIST file, which can be compressed.
   readAlist                -- Read an ALIST file and reconstruct the binary parity-check matrix.
   triangularize            -- Convert a binary matrix to triangular form.
   triangP1P2               -- Extract matrices that compute parities from lower-triangular form H.
   inverseMatrixGF2         -- Invert a square binary matrix over GF(2).
   plotBinaryMatrix         -- Plot a binary matrix using matplotlib.
   parseAlist               -- Parse an ALIST file and extract the code parameters.
   summarizeAlistFolder     -- Summarize ALIST files in a folder in a table.
   hammingParityCheckMatrix -- Generate the parity-check matrix for a Hamming code.
   encodeHamming            -- Encode binary sequences using a Hamming code.
"""

"""Forward error correction (FEC) utilities."""
import logging as logg
import lzma
import os
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange
from numba.typed import List
from prettytable import PrettyTable
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix

# folder of the parity-check matrices installed with the package, in compressed ALIST files
ALIST_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ALIST", "")

# maximum magnitude of the LLRs at the input of the LDPC decoders, below the limit of the
# messages of the check nodes of the SPA (14.5), which should correct the bits with wrong LLRs
MAX_LLR = 14


def par2gen(H):
    r"""
    Convert a binary parity-check matrix H into a systematic generator matrix G over GF(2).

    Parameters
    ----------
    H : np.array of shape (n - k, n)
        Parity-check matrix with entries in {0, 1}.

    Returns
    -------
    G : np.array of shape (k, n)
        Systematic generator matrix corresponding to the input parity-check matrix H.
        The form of G is :math:`[I_k | P]`, where :math:`I_k` is the identity matrix and :math:`P` is a binary matrix.
    colSwaps : np.array of shape (n,)
        Indices representing the column permutations applied to H to obtain Hm.
        These permutations are required to match the systematic form used in G.
    Hm : np.array of shape (n - k, n)
        The modified parity-check matrix after Gaussian elimination and column reordering.
        This matrix has the identity portion on the right-hand side, corresponding to
        a standard systematic form :math:`[P^T | I_{n-k}]`.

    Notes
    -----
    This method assumes that the parity-check matrix H is full rank and that the identity
    portion can be isolated on the right via column permutations.

    **Theory.** A linear block code :math:`\mathcal{C}` with parameters :math:`(n, k)` is the
    null space of its parity-check matrix :math:`H` (:math:`m = n-k` rows) over the Galois field
    GF(2):

    .. math::
        \mathcal{C} = \{\mathbf{c} \in \mathrm{GF}(2)^n : H\mathbf{c}^T = \mathbf{0}\}.

    The same code is the row space of a generator matrix :math:`G` (:math:`k \times n`),
    i.e., :math:`\mathbf{c} = \mathbf{u}G` for every message :math:`\mathbf{u}`, so that
    :math:`HG^T = 0`. Gaussian elimination over GF(2) (row additions are exclusive OR (XOR)
    operations) does not change the null space of :math:`H`, and brings it to the form (after a
    column permutation :math:`\Pi`)

    .. math::
        H\Pi = [P^T \,|\, I_{n-k}].

    Any codeword :math:`\mathbf{c}\Pi = [\mathbf{u} \,|\, \mathbf{p}]` must satisfy
    :math:`P^T\mathbf{u}^T + \mathbf{p}^T = 0`, which over GF(2) gives
    :math:`\mathbf{p} = \mathbf{u}P`. Hence

    .. math::
        G = [I_k \,|\, P], \qquad HG^T = P^T + P^T = 0 \;\; (\mathrm{mod}\; 2).

    The column permutation :math:`\Pi` (returned as ``colSwaps``) must be applied to the
    columns of the received codewords before decoding with ``Hm``. Since :math:`G` is dense
    even when :math:`H` is sparse, encoding with :math:`G` costs :math:`O(nk)` operations
    per codeword, which motivates the structured encoders
    (:func:`encodeDVBS2`, :func:`encodeTriang`).
    """
    n = H.shape[1]
    k = n - H.shape[0]

    if type(H) == csr_matrix:
        H = csr_matrix.todense(H).astype(np.uint8)
    elif type(H) == csc_matrix:
        H = csc_matrix.todense(H).astype(np.uint8)
    elif type(H) == coo_matrix:
        H = coo_matrix.todense(H).astype(np.uint8)

    Hs = gaussElim(H)  # Reduce matrix to row echelon form
    Hs = np.array(Hs, dtype=np.uint8)

    # do the necessary column swaps
    cols = np.arange(Hs.shape[1])
    indP = cols[
        (np.sum(Hs[:, 0:], axis=0) > 1)
    ]  # indexes of cols belonging to matrix P
    indI = cols[
        (np.sum(Hs[:, 0:], axis=0) == 1)
    ]  # indexes of cols belonging to the indentity

    Hm = np.hstack((Hs[:, cols[indP]], Hs[:, cols[indI]]))

    colSwaps = np.hstack((indP, indI))

    # systematic generator matrix G
    G = np.hstack((np.eye(k, dtype=np.uint8), Hm[:, 0:k].T))

    return G, colSwaps, H[:, colSwaps]


@njit(cache=True)
def gaussElim(M):
    r"""
    Perform Gaussian elimination over GF(2) to reduce a binary matrix to row echelon form.

    Parameters
    ----------
    M : np.array of uint8
        Input binary matrix (dense, 2D). All operations are over GF(2).

    Returns
    -------
    matrix : np.array of uint8
        Matrix in row echelon form (mod 2).

    Notes
    -----
    Over the Galois field GF(2), addition is the exclusive OR (XOR) operation and multiplication
    is the AND operation, so the only nonzero scalar is 1 and no division is needed. For each
    pivot column the routine (i) finds a row with a 1 in that column, (ii) swaps it to the pivot
    row and (iii) XORs the pivot row into every other row having a 1 in that column. The result
    is the reduced row echelon form, with each pivot column containing a single 1. These
    elementary row operations are invertible and therefore preserve the row space (and the null
    space) of :math:`M`; in particular, the code defined by a parity-check matrix :math:`H` is
    unchanged. The cost is :math:`O(m^2 n)` bit operations for an :math:`m \times n` matrix.
    """
    rowCount, columnCount = M.shape
    lead = 0

    matrix = M.copy()
    for r in range(rowCount):
        if lead >= columnCount:
            break

        i = r
        while matrix[i, lead] == 0:
            i += 1
            if i == rowCount:
                i = r
                lead += 1
                if lead == columnCount:
                    break
        if lead == columnCount:
            break

        # Swap rows r and i manually
        for k in range(columnCount):
            temp = matrix[r, k]
            matrix[r, k] = matrix[i, k]
            matrix[i, k] = temp

        # Eliminate other rows
        for j in range(rowCount):
            if j != r and matrix[j, lead] == 1:
                for k in range(columnCount):
                    matrix[j, k] ^= matrix[r, k]  # XOR for GF(2)

        lead += 1

    return matrix


def encodeLDPC(bits, param):
    r"""
    Encode binary sequences using a parity-check matrix of a LDPC code.

    Parameters
    ----------
    bits : np.array of shape (k, N)
        Binary input sequences to be encoded. Each column is a bit sequence of length :math:`k` bits.
    param : optic.utils.parameters object
        Object containing the following attributes:

        - param.mode : Mode of operation ('DVBS2', 'IEEE_802.11nD2', or 'AR4JA')[default: 'DVBS2'].
        - param.n : Codeword length :math:`n` [default: 64800].
        - param.R : Code rate :math:`R` [default: '4/5'].
        - param.H : Binary parity-check matrix :math:`H` of shape :math:`(n - k, n)` [default: None].
        - param.G : Binary generator matrix :math:`G` of shape :math:`(k, n)` [default: None].
        - param.systematic : boolean indicator if the generator matrix is assumed to be in systematic form. [default: True]
        - param.P1 : Matrix of shape (m, k) used for encoding in triangular mode [default: None].
        - param.P2 : Matrix of shape (m, m) used for encoding in triangular mode [default: None].
        - param.path : Path to the folder containing ALIST files for the specified mode. If None, the matrices installed with the package are used [default: None].

    Returns
    -------
    codewords : np.array of shape (n, N)
        Binary encoded codewords. Each column is a codeword of length :math:`n` corresponding to the respective input bit sequence.

    Notes
    -----
    **Low-density parity-check (LDPC) codes.** An LDPC code is a linear block code defined by a
    *sparse* parity-check matrix :math:`H` of size :math:`m \times n`, where :math:`m = n-k`
    (for a full-rank :math:`H`). A word :math:`\mathbf{c}` is a codeword if and only if

    .. math::
        H\mathbf{c}^T = \mathbf{0} \pmod 2,

    i.e., each row of :math:`H` is a *parity-check equation* (the exclusive OR (XOR) of the bits
    it selects must be zero). The code rate is :math:`R = k/n = 1 - m/n`. :math:`H` is
    represented by a Tanner graph, a bipartite graph with :math:`n` variable nodes (code bits),
    :math:`m` check nodes (parity equations) and an edge between variable node :math:`j` and
    check node :math:`i` whenever :math:`H_{ij}=1`. Sparsity (few edges per node) is what makes
    the iterative decoding in :func:`decodeLDPC` low-complexity.

    **Encoding.** Encoding means finding :math:`\mathbf{c}` such that :math:`H\mathbf{c}^T=0`
    and :math:`\mathbf{c}` contains the :math:`k` message bits :math:`\mathbf{u}`. Writing a
    systematic codeword :math:`\mathbf{c} = [\mathbf{u} \,|\, \mathbf{p}]` and
    :math:`H = [H_u \,|\, H_p]`, the parity bits solve

    .. math::
        H_p \mathbf{p}^T = H_u \mathbf{u}^T \pmod 2.

    The function selects the cheapest strategy available for the chosen ``mode``:

    - ``'DVBS2'``: :math:`H_p` is a dual-diagonal (staircase) matrix, so the system is solved
      by a simple accumulator, see :func:`encodeDVBS2`.
    - ``'IEEE_802.11nD2'``: if :math:`H` can be put in an approximate lower-triangular form
      (Richardson-Urbanke [1]), the parities are obtained with sparse operations and
      back-substitution, see :func:`triangP1P2` and :func:`encodeTriang`. Otherwise, a dense
      generator matrix is obtained with :func:`par2gen` and used by :func:`encoder`.
    - ``'AR4JA'``: encoding with the dense systematic generator matrix
      :math:`G=[I_k \,|\, P]` obtained from :math:`H` (:func:`par2gen`), i.e.,
      :math:`\mathbf{c} = \mathbf{u}G`.

    The matrices computed in the first call are stored back in ``param`` (``H``, ``G``,
    ``P1``, ``P2``) so that subsequent calls (and :func:`decodeLDPC`) reuse them. Note that
    ``par2gen`` and ``triangP1P2`` may permute the columns of :math:`H`; ``param.H`` is
    updated accordingly.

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

    if H is None:
        try:
            filename = f"LDPC_{mode}_{n}b_R{R.replace('/', '')}.txt"
            H = readAlist((ALIST_FOLDER if path is None else path) + filename)
            param.H = H
        except FileNotFoundError:
            logg.error(
                f"File {filename} not found. H is None. Please provide a valid parity-check matrix H."
            )
            return None

    if mode == "DVBS2":
        k = n - H.shape[0]
        A = csr_matrix.todense(H[:, :k]).astype(np.uint8)
        return encodeDVBS2(bits, A)
    elif mode == "IEEE_802.11nD2":
        if P1 is None or P2 is None:
            # attempt to triangularize H
            P1, P2, Hm = triangP1P2(H)
            if P1 is None or P2 is None:
                # if H cannot be triangularized, encode with G
                if G is None:
                    G, _, Hm = par2gen(H)  # get systematic generator matrix G
                    G = G.astype(np.uint8)
                    param.G = G
                    param.H = csr_matrix(Hm)
                    codedBits = encoder(G, bits, systematic)
                    return codedBits[0 : param.n, :]
                else:
                    G = G.astype(np.uint8)
                    codedBits = encoder(G, bits, systematic)
                    return codedBits[0 : param.n, :]
            else:
                # encode with triangularized H
                param.P1 = P1
                param.P2 = P2
                param.H = csr_matrix(Hm)
                return encodeTriang(bits, P1, P2)
        else:
            # P1 and P2 calculated in a previous call
            return encodeTriang(bits, P1, P2)
    elif mode == "AR4JA":
        if G is None:
            G, _, Hm = par2gen(H)  # get systematic generator matrix G
            G = G.astype(np.uint8)
            param.G = G
            param.H = csr_matrix(Hm)
            codedBits = encoder(G, bits, systematic)
            return codedBits[0 : param.n, :]
        else:
            G = G.astype(np.uint8)
            codedBits = encoder(G, bits, systematic)
            return codedBits[0 : param.n, :]
    else:
        logg.error(
            f"Unsupported mode: {mode}. Supported modes are: DVBS2, IEEE_802.11nD2, AR4JA."
        )


@njit(parallel=True, fastmath=True, cache=True)
def encodeDVBS2(bits, A):
    r"""
    Encode multiple binary sequences using a DVB-S2 LDPC parity-check matrix.

    Parameters
    ----------
    bits : np.array of shape (k, N)
        Binary input sequences to be encoded. Each column represents a bit sequence of length :math:`k`.
    A : np.array of shape (m, k)
        Matrix corresponding to the first :math:`k` columns of the parity-check matrix :math:`H`.

    Returns
    -------
    codewords : np.array of shape (n, N)
        Binary encoded codewords. Each column is a codeword of length :math:`n` corresponding
        to the respective input bit sequence.

    Notes
    -----
    Second-generation digital video broadcasting by satellite (DVB-S2) low-density parity-check
    (LDPC) codes are irregular repeat-accumulate (IRA) codes. Their parity-check matrix has the
    form :math:`H = [A \,|\, B]`, where :math:`A` is sparse (:math:`m \times k`) and :math:`B`
    is the :math:`m \times m` dual-diagonal matrix

    .. math::
        B = \begin{bmatrix}
        1 & & & \\
        1 & 1 & & \\
        & \ddots & \ddots & \\
        & & 1 & 1
        \end{bmatrix}.

    For a systematic codeword :math:`\mathbf{c} = [\mathbf{u} \,|\, \mathbf{p}]`, the
    condition :math:`H\mathbf{c}^T = 0` reads :math:`A\mathbf{u}^T + B\mathbf{p}^T = 0`.
    Because of the structure of :math:`B`, row :math:`i` of this system is
    :math:`(A\mathbf{u}^T)_i + p_i + p_{i-1} = 0`, which gives the *accumulator* recursion

    .. math::
        p_0 = (A\mathbf{u}^T)_0, \qquad
        p_i = p_{i-1} \oplus (A\mathbf{u}^T)_i, \quad i = 1, \dots, m-1,

    where :math:`\oplus` is the exclusive OR (XOR) operation. Thus, the parity bits are the
    running XOR (prefix sum mod 2) of the "intermediate parities" :math:`A\mathbf{u}^T`. No
    matrix inversion is required and the cost is dominated by the sparse product
    :math:`A\mathbf{u}^T`. Codewords are processed in parallel.
    """
    A = A.astype(np.uint8)
    bits = bits.astype(np.uint8)

    m, k = A.shape
    n = k + m
    N = bits.shape[1]

    codewords = np.zeros((n, N), dtype=np.uint8)

    for col in prange(N):
        # Copy bit sequence bits
        for i in range(k):
            codewords[i, col] = bits[i, col]

        # Compute parity bits
        parity = np.zeros(m, dtype=np.uint8)
        for i in range(m):
            acc = 0
            for j in range(k):
                acc ^= A[i, j] & bits[j, col]
            parity[i] = acc

        # Recursive parity encoding
        codewords[k, col] = parity[0]
        for i in range(1, m):
            codewords[k + i, col] = parity[i] ^ codewords[k + i - 1, col]

    return codewords


@njit(parallel=True, fastmath=True, cache=True)
def encoder(G, bits, systematic=True):
    r"""
    Encode binary sequences using a generator matrix over GF(2).

    Parameters
    ----------
    G : np.array of shape (k, n)
        Binary generator matrix.
    bits : np.array of shape (k, N)
        Binary input sequences to encode. Each column is a bit sequence of length :math:`k`.
    systematic : bool, optional
        If True, the generator matrix is assumed to be in systematic form. If False, the
        generator matrix is treated as a general linear transformation (default is True).

    Returns
    -------
    codewords : np.array of shape (n, N)
        Encoded binary codewords. Each column corresponds to a codeword of length :math:`n` resulting
        from applying the generator matrix to the respective input bit sequence.

    Notes
    -----
    A linear block code with :math:`k` information bits and block length :math:`n` is the
    set of all linear combinations over the Galois field GF(2) of the :math:`k` rows of :math:`G`:

    .. math::
        \mathbf{c} = \mathbf{u}G \pmod 2, \qquad c_j = \bigoplus_{i=1}^{k} u_i G_{ij}.

    In the systematic case, :math:`G = [I_k \,|\, P]`, so the first :math:`k` bits of the
    codeword are the message itself, :math:`\mathbf{c} = [\mathbf{u} \,|\, \mathbf{u}P]`,
    and only the :math:`n-k` parity bits need to be computed. Products and sums are
    replaced by AND and exclusive OR (XOR), respectively, as they are over GF(2). The generator
    matrix is consistent with the parity-check matrix, :math:`HG^T = 0`.
    """
    G = G.T
    n, k = G.shape
    _, N = bits.shape
    codewords = np.zeros((n, N), dtype=np.uint8)

    if systematic:
        codewords[:k, :] = bits
        for col in prange(N):  # for each input word
            for i in range(k, n):  # for each codeword bit
                acc = 0
                for j in range(k):
                    acc ^= G[i, j] & bits[j, col]  # binary dot product
                codewords[i, col] = acc
    else:
        for col in prange(N):
            for i in range(n):
                acc = 0
                for j in range(k):
                    acc ^= G[i, j] & bits[j, col]
                codewords[i, col] = acc

    return codewords


@njit(parallel=True, fastmath=True, cache=True)
def sumProductAlgorithm(llrs, checkNodes, varNodes, maxIter, prec=np.float32):
    r"""
    Perform belief propagation decoding using the sum-product algorithm (SPA) for multiple codewords.

    Parameters
    ----------
    llrs : np.array of shape (n, numCodewords)
        Array of log-likelihood ratios (LLRs) for each bit of the received codeword.
    checkNodes : list of np.array
        List of length :math:`m`, where each element is a 1D array containing the indices
        of variable nodes (bits) involved in the corresponding check node (parity-check equation).
    varNodes : list of np.array
        List of length :math:`n`, where each element is a 1D array containing the indices
        of check nodes that the corresponding variable node participates in.
    maxIter : int
        Maximum number of belief propagation iterations.
    prec : data-type, optional
        Data type for the computations (default is np.float32).

    Returns
    -------
    finalLLR : np.array of shape (n,)
        Updated log-likelihood ratios after message passing.
    numIter : int
        Number of iterations executed until decoding converged or reached `maxIter`.
    frameDecodingFail : np.array of shape (numCodewords,)
        Array indicating whether decoding was successful (0) or failed (1) for each codeword.
        A value of 0 indicates successful decoding, while 1 indicates failure.

    Notes
    -----
    **Soft information.** The decoder works with log-likelihood ratios (LLRs). For a code bit
    :math:`c_v` and channel observation :math:`y_v`,

    .. math::
        L_v = \ln\frac{P(c_v=0 \mid y_v)}{P(c_v=1 \mid y_v)},

    so that :math:`\mathrm{sign}(L_v)` is the hard decision (:math:`L_v<0 \Rightarrow c_v=1`)
    and :math:`|L_v|` is its reliability. For binary phase shift keying (BPSK) over an additive
    white Gaussian noise (AWGN) channel with noise variance :math:`\sigma^2`,
    :math:`L_v = 2y_v/\sigma^2`.

    **Message passing on the Tanner graph.** Let :math:`\mathcal{N}(c)` be the variable nodes
    connected to check node :math:`c` and :math:`\mathcal{N}(v)` the check nodes connected to
    variable node :math:`v`. Belief propagation (BP) approximates the bitwise maximum a
    posteriori (MAP) decision by exchanging *extrinsic* messages along the edges, which is exact
    if the graph has no cycles and a very good approximation for long sparse codes. Each
    iteration performs:

    1. *Check-to-variable update.* The message from check :math:`c` to variable :math:`v` is
       the LLR of the event "the parity of the other bits in :math:`c` is consistent with
       :math:`c_v`". Since the exclusive OR (XOR) of independent bits has
       :math:`\tanh(L/2) = \prod \tanh(L_i/2)`, we have

       .. math::
           m_{c\to v} = 2\,\mathrm{atanh}\!\left(\prod_{v'\in\mathcal{N}(c)\setminus v}
           \tanh\frac{m_{v'\to c}}{2}\right).

       The product is clipped to :math:`\pm 0.999999` for numerical stability of
       :math:`\mathrm{atanh}`, so :math:`|m_{c\to v}| < 14.6`. For this reason,
       :func:`decodeLDPC` limits the channel LLRs to a lower value. Otherwise, the checks could
       not correct a wrong bit with a high :math:`|L_v|`, for any number of iterations.

    2. *Variable-to-check update.* The channel LLR is combined with all incoming check
       messages except the one from the destination check (extrinsic principle):

       .. math::
           m_{v\to c} = L_v + \sum_{c'\in\mathcal{N}(v)\setminus c} m_{c'\to v}.

       It is computed efficiently as the total sum minus :math:`m_{c\to v}`.

    3. *A posteriori LLR and hard decision.*

       .. math::
           \tilde{L}_v = L_v + \sum_{c\in\mathcal{N}(v)} m_{c\to v}, \qquad
           \hat{c}_v = \begin{cases} 1, & \tilde{L}_v < 0 \\ 0, & \text{otherwise.}\end{cases}

    4. *Stopping criterion.* If the syndrome :math:`H\hat{\mathbf{c}}^T` is zero, the
       estimate is a valid codeword and decoding stops early. Otherwise, the iterations
       continue until ``maxIter`` is reached, and the frame is flagged as failed.

    The variable-to-check messages are initialized with the channel LLRs
    (:math:`m_{v\to c}=L_v`). Messages are stored per edge in flat arrays with offsets as in the
    compressed sparse row (CSR) format, and the complexity per iteration is :math:`O(E\,d_c)`
    with :math:`E` the number of edges and :math:`d_c` the check-node degree. This is the
    optimal BP check update, at the cost of transcendental functions; see
    :func:`minSumAlgorithm` for a cheaper approximation.

    References
    ----------
    [1] F. R. Kschischang, B. J. Frey and H. . -A. Loeliger, "Factor graphs and the sum-product algorithm," IEEE Transactions on Information Theory, vol. 47, no. 2, pp. 498-519, Feb 2001.

    [2] T. J. Richardson and R. L. Urbanke, "The capacity of low-density parity-check codes under message-passing decoding," IEEE Transactions on Information Theory, vol. 47, no. 2, pp. 599-618, Feb 2001.
    """
    m = len(checkNodes)
    n = len(varNodes)

    # Graph structure pre-computation for edge-based message storage

    # Offsets for check nodes
    checkOffsets = np.zeros(m + 1, dtype=np.int32)
    for c in range(m):
        checkOffsets[c + 1] = checkOffsets[c] + len(checkNodes[c])

    E = checkOffsets[m]  # Total number of edges in the graph

    # Offsets for variable nodes
    varOffsets = np.zeros(n + 1, dtype=np.int32)
    for v in range(n):
        varOffsets[v + 1] = varOffsets[v] + len(varNodes[v])

    # Cross-mapping: maps each variable node connection to the global edge array
    varEdgeIndices = np.zeros(E, dtype=np.int32)
    varCurrentCounts = np.zeros(n, dtype=np.int32)

    for c in range(m):
        for cIdx in range(len(checkNodes[c])):
            v = checkNodes[c][cIdx]
            edgeId = checkOffsets[c] + cIdx

            pos = varOffsets[v] + varCurrentCounts[v]
            varEdgeIndices[pos] = edgeId
            varCurrentCounts[v] += 1

    # Memory allocation
    msgVtoC = np.zeros(E, dtype=prec)
    msgCtoV = np.zeros(E, dtype=prec)
    llrs = llrs.astype(prec)

    numCodewords = llrs.shape[1]
    finalLLR = np.zeros((n, numCodewords), dtype=prec)
    frameDecodingFail = np.ones((numCodewords,), dtype=np.int8)
    lastIter = np.zeros((numCodewords,), dtype=np.uint32)
    decodedBits = np.zeros(n, dtype=np.uint8)
    parityChecks = np.zeros(m, dtype=np.uint8)

    # Main belief propagation decoding loop
    for indCw in range(numCodewords):
        decodedBits[:] = 0
        llr = llrs[:, indCw]

        # Initialize variable-to-check messages with input LLRs
        for var in prange(n):
            for vIdx in range(varOffsets[var], varOffsets[var + 1]):
                edgeId = varEdgeIndices[vIdx]
                msgVtoC[edgeId] = llr[var]

        for indIter in range(maxIter):
            # --- Check-to-variable update ---
            for check in prange(m):
                startIdx = checkOffsets[check]
                endIdx = checkOffsets[check + 1]

                for e1 in range(startIdx, endIdx):
                    product = 1.0
                    for e2 in range(startIdx, endIdx):
                        if e1 != e2:
                            product *= np.tanh(msgVtoC[e2] / 2.0)
                    product = min(0.999999, max(-0.999999, product))  # clip
                    msgCtoV[e1] = 2.0 * np.arctanh(product)

            # --- Variable-to-check update ---
            for var in prange(n):
                startIdx = varOffsets[var]
                endIdx = varOffsets[var + 1]

                sumMsg = llr[var]
                for vIdx in range(startIdx, endIdx):
                    edgeId = varEdgeIndices[vIdx]
                    sumMsg += msgCtoV[edgeId]

                for vIdx in range(startIdx, endIdx):
                    edgeId = varEdgeIndices[vIdx]
                    # Subtract intrinsic message to pass only extrinsic value
                    msgVtoC[edgeId] = sumMsg - msgCtoV[edgeId]

            # --- Final LLR computation ---
            for var in prange(n):
                tempLlr = llr[var]
                startIdx = varOffsets[var]
                endIdx = varOffsets[var + 1]

                for vIdx in range(startIdx, endIdx):
                    edgeId = varEdgeIndices[vIdx]
                    tempLlr += msgCtoV[edgeId]

                finalLLR[var, indCw] = tempLlr
                # Mathematical simplification equivalent to (-np.sign(x) + 1) // 2
                decodedBits[var] = 1 if tempLlr < 0 else 0

            # --- Check parity conditions ---
            for indParity in prange(m):
                parityVal = 0
                for cIdx in range(len(checkNodes[indParity])):
                    v = checkNodes[indParity][cIdx]
                    parityVal ^= decodedBits[v]
                parityChecks[indParity] = parityVal

            # Check for decoding failures
            fail = False
            for indParity in range(m):
                if parityChecks[indParity] != 0:
                    fail = True
                    break

            if not fail:
                frameDecodingFail[indCw] = 0
                lastIter[indCw] = indIter
                break

            if indIter == maxIter - 1:
                lastIter[indCw] = indIter

    return finalLLR, lastIter, frameDecodingFail


@njit(parallel=True, fastmath=True, cache=True)
def minSumAlgorithm(llrs, checkNodes, varNodes, maxIter, prec=np.float32):
    r"""
    Perform belief propagation decoding using the Min-Sum Algorithm (MSA) for multiple codewords.

    Parameters
    ----------
    llrs : np.array of shape (n, numCodewords)
        Log-likelihood ratios (LLRs) of the received codeword bits.
    checkNodes : list of np.array
        List of length :math:`m`, where each entry contains the indices of variable nodes
        connected to the corresponding check node.
    varNodes : list of np.array
        List of length :math:`n`, where each entry contains the indices of check nodes
        connected to the corresponding variable node.
    maxIter : int
        Maximum number of iterations for belief propagation.
    prec : data-type, optional
        Numerical precision to use in computations (default is np.float32).

    Returns
    -------
    finalLLR : np.array of shape (n,)
        Updated LLR values for the decoded codeword after the final iteration.
    numIter : int
        Number of iterations performed before successful decoding or reaching `maxIter`.
    frameDecodingFail : np.array of shape (numCodewords,)
        Array indicating whether decoding was successful (0) or failed (1) for each codeword.
        A value of 0 indicates successful decoding, while 1 indicates failure.

    Notes
    -----
    The min-sum algorithm follows the same message-passing schedule as
    :func:`sumProductAlgorithm` (see its notes for the log-likelihood ratio (LLR) definition,
    the variable-node update, the a posteriori LLR and the syndrome-based stopping criterion),
    but replaces the costly check-node update by an approximation. Writing
    :math:`m_{v'\to c} = \mathrm{sign}(m_{v'\to c})\,|m_{v'\to c}|`, the sum-product rule is
    dominated by the least reliable input, because
    :math:`2\,\mathrm{atanh}\left(\prod_i \tanh(x_i/2)\right) \approx \prod_i \mathrm{sign}(x_i)\,\min_i |x_i|`.
    The check update becomes

    .. math::
        m_{c\to v} = \left(\prod_{v'\in\mathcal{N}(c)\setminus v}
        \mathrm{sign}(m_{v'\to c})\right)
        \min_{v'\in\mathcal{N}(c)\setminus v} |m_{v'\to c}|.

    It requires only comparisons, sign flips and additions, with no :math:`\tanh` or
    :math:`\mathrm{atanh}`. The implementation obtains all extrinsic outputs of a check
    node in :math:`O(d_c)` operations (instead of :math:`O(d_c^2)`) by storing the two
    smallest magnitudes :math:`\min_1 \le \min_2` and the product of all signs: the output
    magnitude is :math:`\min_2` for the edge that supplied :math:`\min_1` and :math:`\min_1`
    for all others; the extrinsic sign is the total sign product times the edge's own sign
    (equivalent to dividing it out, since signs are :math:`\pm 1`).

    The approximation always overestimates the magnitude of the exact check message, which
    makes the decoder somewhat over-confident and costs a fraction of a dB in performance
    relative to the sum-product algorithm. Since the min-sum rule is homogeneous
    (scaling all LLRs scales all messages), it does not require knowledge of the noise
    variance.

    The implementation uses sparse edge-based message passing, with a cost of
    :math:`\mathcal{O}(d_c)` operations per check node of degree :math:`d_c`.

    References
    ----------
    [1] M. P. C. Fossorier, M. Mihaljevic and H. Imai, "Reduced complexity iterative decoding of low-density parity check codes based on belief propagation," IEEE Transactions on Communications, vol. 47, no. 5, pp. 673-680, May 1999
    """
    m = len(checkNodes)
    n = len(varNodes)

    # Graph structure pre-computation for edge-based message passing

    # Offsets for check nodes
    checkOffsets = np.zeros(m + 1, dtype=np.int32)
    for c in range(m):
        checkOffsets[c + 1] = checkOffsets[c] + len(checkNodes[c])

    E = checkOffsets[m]  # Total number of edges in the graph

    # Offsets for variable nodes
    varOffsets = np.zeros(n + 1, dtype=np.int32)
    for v in range(n):
        varOffsets[v + 1] = varOffsets[v] + len(varNodes[v])

    # Cross-mapping: maps each variable node connection to the global edge array
    varEdgeIndices = np.zeros(E, dtype=np.int32)
    varCurrentCounts = np.zeros(n, dtype=np.int32)

    for c in range(m):
        for cIdx in range(len(checkNodes[c])):
            v = checkNodes[c][cIdx]
            edgeId = checkOffsets[c] + cIdx

            pos = varOffsets[v] + varCurrentCounts[v]
            varEdgeIndices[pos] = edgeId
            varCurrentCounts[v] += 1

    # Memory allocation
    msgVtoC = np.zeros(E, dtype=prec)
    msgCtoV = np.zeros(E, dtype=prec)
    llrs = llrs.astype(prec)

    numCodewords = llrs.shape[1]
    finalLLR = np.zeros((n, numCodewords), dtype=prec)
    frameDecodingFail = np.ones((numCodewords,), dtype=np.int8)
    lastIter = np.zeros((numCodewords,), dtype=np.uint32)
    decodedBits = np.zeros(n, dtype=np.uint8)
    parityChecks = np.zeros(m, dtype=np.uint8)

    # Main belief propagation decoding loop
    for indCw in range(numCodewords):
        decodedBits[:] = 0
        llr = llrs[:, indCw]

        # Initialize variable-to-check messages with input LLRs
        for var in prange(n):
            for vIdx in range(varOffsets[var], varOffsets[var + 1]):
                edgeId = varEdgeIndices[vIdx]
                msgVtoC[edgeId] = llr[var]

        for indIter in range(maxIter):
            # Check-to-variable update
            for check in prange(m):
                startIdx = checkOffsets[check]
                endIdx = checkOffsets[check + 1]

                # Forward pass: Find first minimum, second minimum, and total sign
                min1 = np.inf
                min2 = np.inf
                min1Idx = -1
                signProd = 1

                for e in range(startIdx, endIdx):
                    val = msgVtoC[e]
                    absVal = abs(val)
                    # Use custom sign logic to prevent np.sign(0) == 0 issues
                    signVal = 1 if val >= 0 else -1
                    signProd *= signVal

                    if absVal < min1:
                        min2 = min1
                        min1 = absVal
                        min1Idx = e
                    elif absVal < min2:
                        min2 = absVal

                # Backward pass: Assign outgoing messages
                for e in range(startIdx, endIdx):
                    val = msgVtoC[e]
                    signVal = 1 if val >= 0 else -1
                    msgSign = signProd * signVal  # Recovers sign without division

                    # If this edge provided the global min, its extrinsic min is the second min
                    msgMag = min2 if e == min1Idx else min1
                    msgCtoV[e] = msgSign * msgMag

            # Variable-to-check update
            for var in prange(n):
                startIdx = varOffsets[var]
                endIdx = varOffsets[var + 1]

                # Total sum including intrinsic LLR
                sumMsg = llr[var]
                for vIdx in range(startIdx, endIdx):
                    edgeId = varEdgeIndices[vIdx]
                    sumMsg += msgCtoV[edgeId]

                # Subtract intrinsic message to pass only extrinsic value
                for vIdx in range(startIdx, endIdx):
                    edgeId = varEdgeIndices[vIdx]
                    msgVtoC[edgeId] = sumMsg - msgCtoV[edgeId]

            # Final LLR computation
            for var in prange(n):
                tempLlr = llr[var]
                startIdx = varOffsets[var]
                endIdx = varOffsets[var + 1]

                for vIdx in range(startIdx, endIdx):
                    edgeId = varEdgeIndices[vIdx]
                    tempLlr += msgCtoV[edgeId]

                finalLLR[var, indCw] = tempLlr
                decodedBits[var] = 1 if tempLlr < 0 else 0

            # Check parity conditions
            for indParity in prange(m):
                parityVal = 0
                for cIdx in range(len(checkNodes[indParity])):
                    v = checkNodes[indParity][cIdx]
                    parityVal ^= decodedBits[v]
                parityChecks[indParity] = parityVal

            # Check for decoding failures
            fail = False
            for indParity in range(m):
                if parityChecks[indParity] != 0:
                    fail = True
                    break

            if not fail:
                frameDecodingFail[indCw] = 0
                lastIter[indCw] = indIter
                break

            if indIter == maxIter - 1:
                lastIter[indCw] = indIter

    return finalLLR, lastIter, frameDecodingFail


def decodeLDPC(llrs, param):
    r"""
    Decode multiple LDPC codewords using the belief propagation algorithms.

    Parameters
    ----------
    llrs : np.array of shape (n, numCodewords)
        Array of log-likelihood ratios (LLRs) for each bit of the received codewords.
        Codewords are assumed to be disposed in columns.
    param : optic.utils.parameters object
        Object containing the following attributes:

        - param.H : Sparse binary parity-check matrix of shape (m, n) [default: None].
        - param.maxIter : Maximum number of iterations for belief propagation [default: 25].
        - param.alg : Decoding algorithm to use ('SPA' for sum-product or 'MSA' for min-sum) [default: 'SPA'].
        - param.prec : Numerical precision to use in computations (default is np.float32) [default: np.float32].

    Returns
    -------
    decodedBits : np.array of shape (n, numCodewords)
        Array of decoded bits for each codeword.
    outputLLRs : np.array of shape (n, numCodewords)
        Array of updated log-likelihood ratios (LLRs) after decoding.
    frameErrors : np.array of shape (numCodewords,)
        Flags indicating decoding success (0) or failure (1) for each codeword.

    Notes
    -----
    **Decoding problem.** Given the channel log-likelihood ratios (LLRs)
    :math:`L_v = \ln\frac{P(c_v=0|y_v)}{P(c_v=1|y_v)}`, the optimal bitwise maximum a posteriori
    (MAP) decoder computes, for each bit, :math:`P(c_v \mid \mathbf{y})` marginalized over all
    codewords satisfying :math:`H\mathbf{c}^T=0`. This is intractable for long codes.
    Low-density parity-check (LDPC) decoding instead uses belief propagation (BP) on the Tanner
    graph of :math:`H`: variable nodes (bits) and check nodes (parity equations) iteratively
    exchange extrinsic LLR messages. The probability factorizes as

    .. math::
        P(\mathbf{c}\mid\mathbf{y}) \propto \prod_{v=1}^{n} P(y_v\mid c_v)
        \prod_{i=1}^{m} \mathbb{1}\!\left[\textstyle\bigoplus_{v\in\mathcal{N}(i)} c_v = 0\right],

    and BP computes the marginals by passing messages along the factor graph's edges. The
    sparsity of :math:`H` keeps the cost per iteration linear in the number of edges, and
    the sparse graph has few short cycles so that messages are nearly independent.

    Two check-node rules are available (see the respective functions for the equations):

    - ``'SPA'`` (:func:`sumProductAlgorithm`): exact BP rule with :math:`\tanh/\mathrm{atanh}`.
    - ``'MSA'`` (:func:`minSumAlgorithm`): the min-sum approximation, cheaper with a small
      performance loss.

    In both cases the decoder stops, for each codeword, as soon as the hard decisions
    satisfy all parity checks (zero syndrome) or when ``maxIter`` is reached. Note that a
    zero syndrome only certifies a valid codeword, not necessarily the transmitted one, and
    that ``frameErrors`` reports parity failures, not bit errors.

    **Practical aspects.** Input LLRs are clipped to :math:`[-14, 14]`. Otherwise, the messages
    of the check nodes could not correct a bit received with a wrong and very high LLR, e.g.
    because of an outlier of the noise. In the SPA, these messages are limited to 14.5 (see
    :func:`sumProductAlgorithm`), and in the MSA, they are initially limited by the LLRs of the
    other bits. The loss of information is negligible, as :math:`|L_v| = 14` already corresponds
    to an error probability of :math:`8\times 10^{-7}`. Hence, the LLRs should have the scale
    of the definition above, also for the MSA. If fewer than :math:`n` LLRs are given per codeword (punctured code), the
    missing positions are filled with :math:`L_v=0` (erasures, no channel information), the
    decoder recovers them from the parity checks, and they are removed from the output. The
    hard decisions are :math:`\hat{c}_v = 1` if :math:`\tilde{L}_v<0`, and 0 otherwise.
    """
    # check input parameters
    H = getattr(param, "H", None)
    maxIter = getattr(param, "maxIter", 25)
    alg = getattr(param, "alg", "SPA")
    prec = getattr(param, "prec", np.float32)

    if H is None:
        logg.error("H is None. Please provide a valid parity-check matrix.")

    m, n = H.shape
    numCodewords = llrs.shape[1]
    n_ = llrs.shape[0]
    Hcsc = H.tocsc()  # convert to CSC format for efficient column access

    llrs = np.clip(llrs, -MAX_LLR, MAX_LLR)
    outputLLRs = np.zeros_like(llrs, dtype=prec)

    # depuncturing LLRs if necessary
    if n_ < n:
        llrs = np.pad(llrs, ((0, n - n_), (0, 0)), mode="constant")

    # Build adjacency lists using fixed-size lists for Numba
    checkNodes = List([H[i].indices.astype(np.uint32) for i in range(m)])
    varNodes = List([Hcsc[:, j].indices.astype(np.uint32) for j in range(n)])

    logg.info(f"Decoding {numCodewords} LDPC codewords with {alg}")
    if alg == "SPA":
        outputLLRs, lastIter, frameErrors = sumProductAlgorithm(
            llrs, checkNodes, varNodes, maxIter, prec
        )
    elif alg == "MSA":
        outputLLRs, lastIter, frameErrors = minSumAlgorithm(
            llrs, checkNodes, varNodes, maxIter, prec
        )
    else:
        logg.error(f"Unsupported algorithm: {alg}. Supported algorithms are: SPA, MSA.")
        return None, None

    for indCw, frameError in enumerate(frameErrors):
        if frameError == 0:
            logg.info(
                f"Frame {indCw} - Successful decoding at iteration {lastIter[indCw]}."
            )

    # remove punctured bits if necessary
    if n_ < n:
        outputLLRs = outputLLRs[0:n_, :]

    decodedBits = ((-np.sign(outputLLRs) + 1) // 2).astype(np.int8)

    return decodedBits, outputLLRs, frameErrors


def writeAlist(H, filename):
    """
    Save a binary parity-check matrix H to ALIST format.

    Parameters
    ----------
    H : np.array or sparse matrix of shape (m, n)
        Binary parity-check matrix.
    filename : str
        Name of the ALIST file to be written. If it ends with '.xz', the file is compressed.

    Returns
    -------
    None
        The matrix is written to the file `filename`.

    Notes
    -----
    The ALIST format is a text file with the indexes of the nonzero elements of each column and
    of each row of :math:`H`. The compression, with the Lempel-Ziv-Markov chain algorithm (LZMA),
    reduces the size of the files of long codes by about 90%. The compressed files are read by
    :func:`readAlist`.
    """
    Hrows = csr_matrix(H, copy=True)
    Hrows.eliminate_zeros()
    Hcols = Hrows.tocsc()
    m, n = Hrows.shape

    with openAlist(filename, "w") as f:
        f.write(f"{n} {m}\n")

        # Variable and check node degrees
        varDegrees = np.diff(Hcols.indptr)
        checkDegrees = np.diff(Hrows.indptr)
        f.write(f"{np.max(varDegrees)} {np.max(checkDegrees)}\n")
        f.write(" ".join(map(str, varDegrees)) + "\n")
        f.write(" ".join(map(str, checkDegrees)) + "\n")

        # Variable node connections, followed by the check node connections (1-based
        # indexing). The lists are padded with zeros to have the same length
        for matrix, degrees in [(Hcols, varDegrees), (Hrows, checkDegrees)]:
            maxDegree = np.max(degrees)
            for node, degree in enumerate(degrees):
                start = matrix.indptr[node]
                padded = np.zeros(maxDegree, dtype=int)
                padded[:degree] = np.sort(matrix.indices[start : start + degree]) + 1
                f.write(" ".join(map(str, padded)) + "\n")


def openAlist(filename, mode="r"):
    """
    Open an ALIST file, which can be compressed.

    Parameters
    ----------
    filename : str
        Path to the ALIST file. If it ends with '.xz', the file is compressed.
    mode : str, optional
        'r' to read or 'w' to write the file. [default: 'r']

    Returns
    -------
    file object
        Text file, to be used in a ``with`` statement.

    Notes
    -----
    When reading, if the file `filename` does not exist, the compressed file with the same name
    followed by '.xz' is opened. Hence, 'H.txt' refers to the matrix stored either in 'H.txt'
    or in 'H.txt.xz'.
    """
    filename = str(filename)
    if mode == "r" and not os.path.isfile(filename) and os.path.isfile(filename + ".xz"):
        filename += ".xz"

    if filename.endswith(".xz"):
        return lzma.open(filename, mode + "t", encoding="ascii", newline="\n")

    return open(filename, mode)


def readAlist(filename):
    """
    Read an ALIST file and reconstruct the binary parity-check matrix H.

    Parameters
    ----------
    filename : str
        Path to the ALIST file, which can be compressed (see :func:`openAlist`).

    Returns
    -------
    H : csr_matrix of uint8, of shape (m, n)
        Reconstructed binary parity-check matrix.
    """
    with openAlist(filename) as f:
        lines = [line.strip() for line in f if line.strip()]

    n, m = map(int, lines[0].split())

    # rows of the nonzero elements of each column, without the zeros used for padding
    connections = [[int(entry) - 1 for entry in line.split() if int(entry) > 0] for line in lines[4 : 4 + n]]
    rows = np.concatenate(connections).astype(np.int32)
    cols = np.repeat(np.arange(n), [len(column) for column in connections])

    return csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(m, n))


@njit(cache=True)
def inverseMatrixGF2(A):
    r"""
    Invert a square binary matrix over GF(2) using Gauss-Jordan elimination.

    Parameters
    ----------
    A : np.array of shape (n, n), dtype=np.uint8
        Binary square matrix.

    Returns
    -------
    Ainv : np.array of shape (n, n), dtype=np.uint8
        Inverse of A over GF(2), if invertible. The result is only valid if success
        is True.
    success : bool
        True if A is invertible, False otherwise.

    Notes
    -----
    The matrix is augmented with the identity, and elementary row operations over the Galois
    field GF(2) (row swaps and exclusive OR (XOR) operations) are applied to both until the
    first block is reduced to the identity,

    .. math::
        \left[A \,|\, I\right] \rightarrow \left[I \,|\, A^{-1}\right], \qquad
        A^{-1}A = I \pmod 2. \tag{1}

    If no pivot is found in one of the columns, the matrix is singular. The cost is
    :math:`\mathcal{O}(n^3)` bit operations.
    """
    n = A.shape[0]
    A = A.copy()
    Ainv = np.zeros((n, n), dtype=np.uint8)  # Initialize inverse matrix
    for i in range(n):
        Ainv[i, i] = 1  # identity matrix

    for i in range(n):
        # Find pivot
        if A[i, i] == 0:
            found = False
            for j in range(i + 1, n):
                if A[j, i] == 1:
                    # Manually swap rows i and j in A and Ainv
                    for k in range(n):
                        tmp = A[i, k]
                        A[i, k] = A[j, k]
                        A[j, k] = tmp
                        tmp = Ainv[i, k]
                        Ainv[i, k] = Ainv[j, k]
                        Ainv[j, k] = tmp
                    found = True
                    break
            if not found:
                return Ainv, False  # Matrix is not invertible

        # Eliminate all other entries in column i
        for j in range(n):
            if j != i and A[j, i] == 1:
                for k in range(n):
                    A[j, k] ^= A[i, k]
                    Ainv[j, k] ^= Ainv[i, k]

    return Ainv, True


@njit(cache=True)
def triangularize(H):
    r"""
    Convert a binary matrix into a triangular form over GF(2).

    Parameters
    ----------
    H : np.array of shape (m, n), dtype=np.uint8
        Binary parity-check matrix :math:`H`.

    Returns
    -------
    triangH : np.array of shape (m, n), dtype=np.uint8
        Triangularized matrix.
    rowPerm : np.array of shape (m,), dtype=np.int32
        Permutation of the rows.
    colPerm : np.array of shape (n,), dtype=np.int32
        Permutation of the columns.

    Notes
    -----
    For each :math:`i = 1, \ldots, m`, a nonzero element among the remaining rows and columns is
    moved to the position :math:`(i, i)` by swapping rows and columns, and the row :math:`i` is
    added, with the exclusive OR (XOR) operation, to the rows below it that have a 1 in the
    column :math:`i`. As a result, the first :math:`m` columns form an upper-triangular matrix,
    i.e. :math:`H'_{ri} = 0` for :math:`r > i`.

    The row operations do not change the code defined by :math:`H`, while the permutation of the
    columns, given by `colPerm`, reorders the bits of the codewords.

    References
    ----------
    [1] T. J. Richardson and R. L. Urbanke, "Efficient encoding of low-density parity-check codes," IEEE Transactions on Information Theory, vol. 47, no. 2, pp. 638-656, Feb 2001.
    """
    m, n = H.shape
    triangH = H.copy()
    rowPerm = np.arange(m, dtype=np.int32)
    colPerm = np.arange(n, dtype=np.int32)

    for i in range(m):
        pivotFound = False

        for r in range(i, m):
            for c in range(i, n):
                if triangH[r, c] == 1:
                    # Swap rows
                    if r != i:
                        for j in range(n):
                            triangH[i, j], triangH[r, j] = triangH[r, j], triangH[i, j]
                        rowPerm[i], rowPerm[r] = rowPerm[r], rowPerm[i]
                    # Swap columns
                    if c != i:
                        for j in range(m):
                            triangH[j, i], triangH[j, c] = triangH[j, c], triangH[j, i]
                        colPerm[i], colPerm[c] = colPerm[c], colPerm[i]
                    pivotFound = True
                    break
            if pivotFound:
                break

        if not pivotFound:
            # Leave zeros if no pivot found in this column
            continue

        # Eliminate below
        for r in range(i + 1, m):
            if triangH[r, i] == 1:
                for j in range(n):
                    triangH[r, j] ^= triangH[i, j]

    return triangH, rowPerm, colPerm


def triangP1P2(H):
    r"""
    Convert a binary parity-check matrix H into a lower-triangular form and extract matrices P1 and P2.

    Parameters
    ----------
    H : np.array of shape (m, n)
        Binary parity-check matrix. It is used to derive the matrices P1 and P2.

    Returns
    -------
    P1 : np.array of shape (m1, k)
        First parity matrix.
    P2 : np.array of shape (m2, k)
        Second parity matrix.
    triangH : np.array of shape (m, n)
        Triangularized H matrix.

    Notes
    -----
    Following [1], row and column permutations (which do not change the code, up to a
    reordering of the bits) bring :math:`H` to an approximate lower-triangular form

    .. math::
        H = \begin{bmatrix} A & B & T \\ C & D & E \end{bmatrix},

    where :math:`T` is :math:`(m-g)\times(m-g)` lower triangular with ones on the diagonal
    (hence invertible), :math:`A` is :math:`(m-g)\times k`, :math:`B` is
    :math:`(m-g)\times g`, :math:`C` is :math:`g\times k`, :math:`D` is :math:`g\times g`
    and :math:`E` is :math:`g\times(m-g)`. The *gap* :math:`g` measures how far :math:`H`
    is from being triangular; the encoding complexity grows as :math:`O(n + g^2)`.

    Writing the codeword as :math:`\mathbf{c} = [\mathbf{u} \,|\, \mathbf{p}_1 \,|\,
    \mathbf{p}_2]`, with :math:`\mathbf{p}_1` of length :math:`g` and :math:`\mathbf{p}_2` of
    length :math:`m-g`, the condition :math:`H\mathbf{c}^T=0` gives two block equations:

    .. math::
        A\mathbf{u}^T + B\mathbf{p}_1^T + T\mathbf{p}_2^T &= 0, \\
        C\mathbf{u}^T + D\mathbf{p}_1^T + E\mathbf{p}_2^T &= 0.

    Solving the first for :math:`\mathbf{p}_2^T = T^{-1}(A\mathbf{u}^T + B\mathbf{p}_1^T)` and
    substituting into the second (multiplying the first equation by :math:`ET^{-1}` and
    adding, as all arithmetic is over the Galois field GF(2)):

    .. math::
        \underbrace{(ET^{-1}B + D)}_{\tilde{D}}\,\mathbf{p}_1^T =
        \underbrace{(ET^{-1}A + C)}_{\tilde{C}}\,\mathbf{u}^T.

    If :math:`\tilde{D}` is invertible, then

    .. math::
        \mathbf{p}_1^T = \underbrace{\tilde{D}^{-1}\tilde{C}}_{P_1}\mathbf{u}^T, \qquad
        \mathbf{p}_2^T = \underbrace{T^{-1}(A + BP_1)}_{P_2}\mathbf{u}^T.

    This function precomputes :math:`P_1` and :math:`P_2` (dense, but only :math:`g` and
    :math:`m-g` rows) so that parities are obtained by matrix products (see
    :func:`encodeTriang`). If :math:`T` or :math:`\tilde{D}` is singular, ``None`` is
    returned and a generator-matrix encoder should be used instead.

    References
    ----------
    [1] T. J. Richardson and R. L. Urbanke, "Efficient encoding of low-density parity-check codes," IEEE Transactions on Information Theory, vol. 47, no. 2, pp. 638-656, Feb 2001.
    """
    H = csr_matrix.todense(H).astype(np.uint8)

    # convert to lower-triangular form
    triangH, _, colSwaps = triangularize(H)

    # calculate the gap g
    idx = np.where(triangH[:, -1] == 1)
    g = triangH.shape[0] - np.min(idx[0]) - 1
    m = triangH.shape[0]
    n = triangH.shape[1]
    k = n - m

    # extract matrices
    E = triangH[m - g :, n - (m - g) :]
    T = triangH[0 : m - g, n - (m - g) :]
    A = triangH[0 : m - g, 0:k]
    B = triangH[0 : m - g, k : k + g]
    C = triangH[m - g :, 0:k]
    D = triangH[m - g :, k : k + g]

    # invert matrix T
    T_inv, found = inverseMatrixGF2(T)
    if not found:
        logg.warning("Matrix T is not invertible.")
        return None, None, None

    X = np.mod(E @ T_inv, 2)
    C_tilde = np.mod(X @ A + C, 2)
    D_tilde = np.mod(X @ B + D, 2)

    # invert matrix D tilde
    D_tilde_inv, found = inverseMatrixGF2(D_tilde)
    if not found:
        logg.warning("Matrix D_tilde is not invertible.")
        return None, None, None

    P1 = np.mod(D_tilde_inv @ C_tilde, 2)
    P2 = np.mod(T_inv @ np.mod(A + np.mod(B @ P1, 2), 2), 2)

    return P1, P2, H[:, colSwaps]


@njit(parallel=True, cache=True)
def encodeTriang(bits, P1, P2):
    r"""
    Encode binary sequences using two parity matrices for LDPC encoding.

    Parameters
    ----------
    bits : np.array of shape (k, N)
        Binary input sequences. Each column is a bit sequence to be encoded.
    P1 : np.array of shape (m1, k)
        First parity matrix.
    P2 : np.array of shape (m2, k)
        Second parity matrix.

    Returns
    -------
    codewords : np.array of shape (k + m1 + m2, N)
        Encoded codewords, one per column.

    Notes
    -----
    With :math:`P_1` and :math:`P_2` computed by :func:`triangP1P2` from the
    approximately lower-triangular form of :math:`H`, the systematic codeword is

    .. math::
        \mathbf{c} = [\mathbf{u} \,|\, \mathbf{p}_1 \,|\, \mathbf{p}_2], \qquad
        \mathbf{p}_1^T = P_1\mathbf{u}^T, \quad \mathbf{p}_2^T = P_2\mathbf{u}^T
        \pmod 2,

    which satisfies :math:`H\mathbf{c}^T=0`. Matrix-vector products over the Galois field GF(2)
    use AND for multiplication and exclusive OR (XOR) for accumulation. The codeword is returned
    in the column order of the triangularized :math:`H` produced by :func:`triangP1P2`.

    References
    ----------
    [1] T. J. Richardson and R. L. Urbanke, "Efficient encoding of low-density parity-check codes," IEEE Transactions on Information Theory, vol. 47, no. 2, pp. 638-656, Feb 2001.
    """
    bits = bits.astype(np.uint8)
    m1 = P1.shape[0]
    m2 = P2.shape[0]
    k = bits.shape[0]
    N = bits.shape[1]
    n = k + m1 + m2

    codewords = np.zeros((n, N), dtype=np.uint8)

    # Copy message bits
    for col in prange(N):
        for i in range(k):
            codewords[i, col] = bits[i, col]

    # Compute first parity section
    for col in prange(N):
        for i in range(m1):
            acc = 0
            for j in range(k):
                acc ^= P1[i, j] & bits[j, col]
            codewords[k + i, col] = acc

    # Compute second parity section
    for col in prange(N):
        for i in range(m2):
            acc = 0
            for j in range(k):
                acc ^= P2[i, j] & bits[j, col]
            codewords[k + m1 + i, col] = acc

    return codewords


def plotBinaryMatrix(H):
    """
    Plot the binary matrix H with dots at positions where H[i,j] = 1.

    Parameters
    ----------
    H : np.array of shape (m, n)
        Binary matrix.

    Returns
    -------
    None
        The figure is shown with matplotlib.
    """
    H = np.asarray(H)
    rows, cols = np.where(H == 1)
    plt.scatter(cols, rows, s=10 / H.shape[0], color="blue")  # s controls dot size
    plt.gca().invert_yaxis()
    plt.xlabel("Column indexes")
    plt.ylabel("Row indexes")
    plt.title(f"Matrix: {H.shape[0]} $\\times$ {H.shape[1]}")
    plt.axis("square")
    plt.xlim(0, H.shape[1])
    plt.ylim(H.shape[0], 0)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def parseAlist(path):
    """
    Parse an LDPC ALIST file and return basic parameters.

    Parameters
    ----------
    path : str
        Path to the ALIST file, which can be compressed (see :func:`openAlist`).

    Returns
    -------
    info : dict
        Code parameters: length n, number of checks m, rate, maximum variable
        node degree (max_col_w) and maximum check node degree (max_row_w).
    """
    H = readAlist(path)
    m, n = H.shape

    return {
        "n": n,
        "m": m,
        "rate": (n - m) / n if n > 0 else 0,
        "max_col_w": int(np.max(H.getnnz(axis=0))),
        "max_row_w": int(np.max(H.getnnz(axis=1))),
    }


def summarizeAlistFolder(folderPath=ALIST_FOLDER):
    """
    Scan a folder for ALIST files (.alist or .txt, compressed or not) and print summary table.

    Parameters
    ----------
    folderPath : str, optional
        Path to the folder containing ALIST files. [default: folder of the matrices installed
        with the package]

    Returns
    -------
    None
        The summary table is printed.
    """
    table = PrettyTable()
    table.field_names = [
        "File",
        "n (length)",
        "m (checks)",
        "Rate",
        "Max Var Deg",
        "Max Check Deg",
    ]

    for filename in os.listdir(folderPath):
        if filename.removesuffix(".xz").endswith((".alist", ".txt")):
            try:
                path = os.path.join(folderPath, filename)
                info = parseAlist(path)
                table.add_row(
                    [
                        filename,
                        info["n"],
                        info["m"],
                        f"{info['rate']:.3f}",
                        info["max_col_w"],
                        info["max_row_w"],
                    ]
                )
            except Exception as e:
                print(f"Failed to parse {filename}: {e}")

    print(table)


def hammingParityCheckMatrix(m, extended=False):
    r"""
    Generate the parity-check matrix H for a Hamming code with m check bits.

    Parameters
    ----------
    m : int
        Number of check bits.

    extended : bool, optional
        If True, generate the parity-check matrix for the extended Hamming code (default is False).

    Returns
    -------
    H : np.array of shape (m, n)
        Parity-check matrix for the Hamming code, where m = n - k and k is the number of message bits.

    Notes
    -----
    - For standard Hamming codes, the code parameters are :math:`n = 2^m - 1` and :math:`k = n - m`.
    - For extended Hamming codes, the code parameters are :math:`n = 2^m` and :math:`k = n - m - 1`.

    The columns of the parity-check matrix of the Hamming code are the binary representations of
    the integers from 1 to :math:`2^m - 1`. For instance, for :math:`m = 3`,

    .. math::
        :nowrap:

        \begin{equation}
        H = \begin{bmatrix}
        1 & 0 & 1 & 0 & 1 & 0 & 1 \\
        0 & 1 & 1 & 0 & 0 & 1 & 1 \\
        0 & 0 & 0 & 1 & 1 & 1 & 1
        \end{bmatrix}. \tag{1}
        \end{equation}

    As all the columns are distinct and nonzero, the minimum distance of the code is 3, and any
    single error is corrected: the syndrome :math:`\mathbf{s} = H\mathbf{r}^T \pmod 2` is the
    position of the error in binary. The extended code has an overall parity bit, which increases
    the minimum distance to 4 and allows the detection of double errors.

    References
    ----------
    [1] R. W. Hamming, "Error detecting and error correcting codes," Bell System Technical Journal, vol. 29, no. 2, pp. 147-160, April 1950.

    [2] S. Lin and D. J. Costello, "Error Control Coding: Fundamentals and Applications," 2nd Edition, Pearson, 2004.
    """

    if m < 1:
        logg.error("m must be a positive integer.")
        return None

    # For standard Hamming codes, n = 2^m - 1 and k = n - m.
    # For extended Hamming codes, n = 2^m and k = n - m - 1.

    if extended:
        # Calculate n
        n = 2**m
        m = int(np.log2(n))
        if 2**m != n:
            logg.error("For extended Hamming, n must be 2^m.")
            return None
        n_std = 2**m - 1
    else:
        # Calculate n
        n = 2**m - 1
        m = int(np.log2(n + 1))
        if 2**m - 1 != n:
            logg.error("For standard Hamming, n must be 2^m - 1.")
            return None
        n_std = n

    # Build standard H matrix (m x (2^m - 1))
    H_std = np.zeros((m, n_std), dtype=np.int8)

    for col in range(1, n_std + 1):
        binary = np.array(list(np.binary_repr(col, width=m)), dtype=np.int8)
        H_std[:, col - 1] = binary[::-1]  # LSB at top (common convention)

    if not extended:
        return H_std

    # Build extended version
    # Add one column (for global parity bit)
    H_ext = np.zeros((m + 1, n), dtype=np.int8)

    # Copy original H
    H_ext[:m, :n_std] = H_std

    # Last row: all ones (including parity bit)
    H_ext[m, :] = 1

    # Last column (parity bit column): zeros except last row
    H_ext[:m, n_std] = 0
    H_ext[m, n_std] = 1

    return H_ext


def encodeHamming(bits, param):
    r"""
    Encode binary sequences using a Hamming code.

    Parameters
    ----------
    bits : np.array of shape (k, N)
        Binary input sequences to encode. Each column is a bit sequence of length :math:`k`.
    param : optic.utils.parameters object
        Object containing the following attributes:

        - param.m : number of check bits for the Hamming code [default: 3].
        - param.extended : boolean indication of whether to use the extended Hamming code [default: False].

    Returns
    -------
    codewords : np.array of shape (n, N)
        Encoded binary codewords. Each column corresponds to a codeword of length :math:`n` resulting
        from applying the Hamming encoding to the respective input bit sequence.

    Notes
    -----
    The generator matrix :math:`G` is obtained from the parity-check matrix :math:`H` of the
    Hamming code (see :func:`hammingParityCheckMatrix` and :func:`par2gen`), and each sequence
    :math:`\mathbf{u}` of :math:`k` bits is encoded as

    .. math::
        \mathbf{c} = \mathbf{u}G \pmod 2, \qquad H\mathbf{c}^T = \mathbf{0} \pmod 2. \tag{1}

    The attributes ``param.H`` (parity-check matrix in the column order of the codewords),
    ``param.n`` (code length) and ``param.R`` (code rate) are added to `param`, to be used by the
    decoder.

    References
    ----------
    [1] R. W. Hamming, "Error detecting and error correcting codes," Bell System Technical Journal, vol. 29, no. 2, pp. 147-160, April 1950.

    [2] S. Lin and D. J. Costello, "Error Control Coding: Fundamentals and Applications," 2nd Edition, Pearson, 2004.
    """

    m = getattr(param, "m", 3)
    extended = getattr(param, "extended", False)

    # Generate parity-check matrix and corresponding systematic generator matrix
    H = hammingParityCheckMatrix(m, extended)
    if H is None:
        return None
    G, _, Hm = par2gen(H)
    param.H = csr_matrix(Hm)
    param.n = H.shape[1]
    param.R = (H.shape[1] - H.shape[0]) / H.shape[1]

    k = G.shape[0]

    if bits.shape[0] != k:
        logg.error(
            f"Input bits have {bits.shape[0]} rows, but expected {k} for m={m} and extended={extended}."
        )
        return None
    else:
        return encoder(G, bits)


# TODO: Implement Chase decoding algorithm for Hamming codes (or more generally for linear block codes).
# This algorithm can be used to improve error correction performance by considering multiple candidate codewords
# generated by flipping the least reliable bits. The implementation would involve generating candidate codewords
# based on the input LLRs, checking them against the parity-check equations, and selecting the most likely valid
# codeword as the output.
#
# def chaseDecoder(llrs, param):
#     """
#     Decode a received codeword using the Chase decoding algorithm.

#     Parameters
#     ----------
#     llrs : np.array of shape (n,)
#         Log-likelihood ratios (LLRs) for each bit of the received codeword.
#     param : object
#         Object containing the following attributes:

#         - H : np.array of shape (m, n)
#             Binary parity-check matrix of the code.
#         - t : int
#             Number of least reliable bits to consider for flipping (Chase parameter).

#     Returns
#     -------
#     decodedBits : np.array of shape (n,)
#         Decoded binary codeword after applying the Chase decoding algorithm.
#     """
#     H = getattr(param, "H", None)
#     t = getattr(param, "t", 2)

#     if H is None:
#         logg.error("H is None. Please provide a valid parity-check matrix.")
#         return None

#     n = H.shape[1]
#     m = H.shape[0]

#     # Step 1: Initial hard decision
#     hard_decision = (llrs < 0).astype(np.uint8)

#     # Step 2: Compute syndrome
#     syndrome = np.mod(H @ hard_decision, 2)

#     if np.all(syndrome == 0):
#         return hard_decision  # Already a valid codeword

#     # Step 3: Identify least reliable bits
#     reliabilities = np.abs(llrs)
#     least_reliable_indices = np.argsort(reliabilities)[:t]

#     # Step 4: Generate candidate codewords by flipping combinations of least reliable bits
#     candidates = []
#     for r in range(1, t + 1):
#         for indices in combinations(least_reliable_indices, r):
#             candidate = hard_decision.copy()
#             candidate[list(indices)] ^= 1  # Flip the selected bits
#             candidates.append(candidate)

#     # Step 5: Check candidates against parity-check equations
#     for candidate in candidates:
#         if np.all(np.mod(H @ candidate, 2) == 0):
#             return candidate  # Found a valid codeword

#     return hard_decision  # Return original hard decision if no valid candidate found
