"""
==========================================================================
DSP algorithms for adaptive filtering (:mod:`optic.dsp.adaptiveFiltering`)
==========================================================================

.. autosummary::
   :toctree: generated/
  
   coreAdaptEqBlockTD   -- Time-domain block-wise adaptive equalizer core function.
   coreAdaptEqBlockFD   -- Frequency-domain block-wise adaptive equalizer core function.
   realValuedDFECore    -- Real-valued decision feedback equalizer core.
   complexValuedDFECore -- Complex-valued decision feedback equalizer core.
   realValuedFFECore    -- Real-valued feedforward equalizer core.
   complexValuedFFECore -- Complex-valued feedforward equalizer core.
   volterraCore         -- Volterra equalizer core.
   nlmsUpBlock          -- Coefficient update of the normalized least mean squares (NLMS) algorithm.
   ddlmsUpBlock         -- Coefficient update of the decision-directed least mean squares (DD-LMS) algorithm.
   cmaUpBlock           -- Coefficient update of the constant modulus algorithm (CMA).
   rdeUpBlock           -- Coefficient update of the radius-directed equalization (RDE) algorithm.
   dardeUpBlock         -- Coefficient update of the data-aided RDE algorithm.
   rlsUpBlock           -- Coefficient update of the recursive least squares (RLS) algorithm.
   ddrlsUpBlock         -- Coefficient update of the decision-directed RLS (DD-RLS) algorithm.
"""

"""Functions for adaptive and static equalization."""
import logging as logg

import numpy as np
from numba import njit
from numpy.fft import fft, ifft
from scipy.optimize import linear_sum_assignment



@njit(fastmath=True, cache=True)
def coreAdaptEqBlockTD(
    sigIn,
    symbRef,
    SpS,
    H,
    H_,
    L,
    mu,
    lambdaRLS,
    nTaps,
    storeCoeff,
    runWL,
    alg,
    constSymb,
    prec,
    blockLen=1,
    px=None,
):
    r"""
    Run the adaptive equalizer block by block in the time domain.

    Parameters
    ----------
    sigIn : np.array
        Input signal array.
    symbRef : np.array
        Reference symbol sequence.
    SpS : int
        Samples per symbol.
    H : np.array
        Coefficient matrix.
    H_ : np.array
        Augmented coefficient matrix.
    L : int
        Length of the output.
    mu : float
        Step size parameter.
    lambdaRLS : float
        RLS forgetting factor.
    nTaps : int
        Number of taps.
    storeCoeff : bool
        Flag indicating whether to store coefficient matrices.
    runWL : bool
        Run widely-linear mode.
    alg : str
        Equalizer algorithm.
    constSymb : np.array
        Constellation symbols.
    prec : data type
        Precision of the computations.
    blockLen : int, optional
        Length of the processing block.
    px : np.array, optional
        Probability mass function of the constellation symbols (uniform if None).

    Returns
    -------
    sigOut : np.array
        Equalized output array.
    H : np.array
        Coefficient matrix.
    H_ : np.array
        Augmented coefficient matrix.
    errSq : np.array
        Squared absolute error array.
    Hiter : np.array
        History of coefficient matrices.

    Notes
    -----
    With :math:`N` input and output modes, the output of the multiple-input multiple-output
    (MIMO) equalizer is

    .. math::
        y_m[k] = \sum_{n=1}^{N}\left(\mathbf{h}_{mn}^T\,\mathbf{x}_n[k]
        + \bar{\mathbf{h}}_{mn}^T\,\mathbf{x}_n^*[k]\right), \qquad
        \mathbf{x}_n[k] = \left[x_n[kS], \ldots, x_n[kS + N_t - 1]\right]^T, \tag{1}

    where :math:`S` is the number of samples per symbol (``SpS``) and :math:`N_t` is the
    number of coefficients (``nTaps``). The filters :math:`\bar{\mathbf{h}}_{mn}`, stored in
    ``H_``, are only used in the widely-linear mode. The filter :math:`\mathbf{h}_{mn}` is
    stored in the row :math:`m + nN` of ``H`` (with zero-based indexes).

    The coefficients are kept constant in each block of ``blockLen`` symbols, and are updated
    at the end of the block by the algorithm selected in `alg`: 'nlms' (:func:`nlmsUpBlock`),
    'dd-lms' (:func:`ddlmsUpBlock`), 'cma' (:func:`cmaUpBlock`), 'rde' (:func:`rdeUpBlock`),
    'da-rde' (:func:`dardeUpBlock`), 'rls' (:func:`rlsUpBlock`), 'dd-rls'
    (:func:`ddrlsUpBlock`) or 'static' (no update).

    References
    ----------
    [1] P. S. R. Diniz, Adaptive Filtering: Algorithms and Practical Implementation. Springer US, 2012.

    [2] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.

    [3] E. P. Da Silva e D. Zibar, “Widely Linear Equalization for IQ Imbalance and Skew Compensation in Optical Coherent Receivers”, Journal of Lightwave Technology, vol. 34, nº 15, p. 3577–3586, ago. 2016, doi: 10.1109/JLT.2016.2577716.
    """
    nModes = sigIn.shape[1]
    indTaps = np.arange(0, nTaps)
    indMode = np.arange(0, nModes)

    errSq = np.zeros((nModes, L))
    sigIn = sigIn.astype(prec)
    H = H.astype(prec)
    H_ = H_.astype(prec)

    sigOut = np.zeros((L, nModes), dtype=prec)

    if storeCoeff:
        Hiter = np.zeros((nModes**2, nTaps, L), dtype=prec)
    else:
        Hiter = np.zeros((nModes**2, nTaps, 1), dtype=prec)

    Sd = np.eye(nTaps, dtype=prec)
    aux = Sd.copy()
    for _ in range(nModes - 1):
        Sd = np.concatenate((Sd, aux))

    # CMA / RDE radii
    if px is None:
        pmf = np.ones(len(constSymb)) / len(constSymb)
    else:
        pmf = px.astype(np.float64) / np.sum(px)
    Rcma = (
        np.sum(pmf * np.abs(constSymb) ** 4) / np.sum(pmf * np.abs(constSymb) ** 2)
    ) * np.ones((1, nModes)).astype(prec)
    Rrde = np.unique(np.abs(constSymb)).astype(prec)

    nBlocks = int(np.ceil(L / blockLen))

    for b in range(nBlocks):
        bStart = b * blockLen
        bEnd = min(bStart + blockLen, L)
        Lb = bEnd - bStart

        # coefficients frozen at the start of the block
        Hb = H.copy()
        Hb_ = H_.copy()

        indInBlock = np.zeros((Lb, nTaps), dtype=np.int64)
        for k in range(Lb):
            ind = bStart + k
            for t in range(nTaps):
                indInBlock[k, t] = indTaps[t] + ind * SpS

        sigInBlock = np.zeros((Lb, nTaps, nModes), dtype=prec)
        for k in range(Lb):
            for t in range(nTaps):
                idx = indInBlock[k, t]
                for m in range(nModes):
                    sigInBlock[k, t, m] = sigIn[idx, m]

        # compute equalizer output for the block
        outBlock = np.zeros((Lb, nModes), dtype=prec)
        for N in range(nModes):
            inEqBlock = np.ascontiguousarray(sigInBlock[:, :, N])  # (Lb, nTaps)
            outBlock += inEqBlock @ Hb[indMode + N * nModes, :].T
            if runWL:
                outBlock += inEqBlock.conjugate() @ Hb_[indMode + N * nModes, :].T

        for k in range(Lb):
            for m in range(nModes):
                sigOut[bStart + k, m] = outBlock[k, m]

        # update equalizer taps according to the specified algorithm and save squared error
        symbRefBlock = symbRef[bStart:bEnd, :]

        if alg == "nlms":
            H, H_, errBlock = nlmsUpBlock(
                sigInBlock, symbRefBlock, outBlock, mu, H, H_, nModes, runWL, prec
            )
        elif alg == "cma":
            H, H_, errBlock = cmaUpBlock(
                sigInBlock, Rcma, outBlock, mu, H, H_, nModes, runWL, prec
            )
        elif alg == "dd-lms":
            H, H_, errBlock = ddlmsUpBlock(
                sigInBlock, constSymb, outBlock, mu, H, H_, nModes, runWL, prec
            )
        elif alg == "rde":
            H, H_, errBlock = rdeUpBlock(
                sigInBlock, Rrde, outBlock, mu, H, H_, nModes, runWL, prec
            )
        elif alg == "da-rde":
            H, H_, errBlock = dardeUpBlock(
                sigInBlock, symbRefBlock, outBlock, mu, H, H_, nModes, runWL, prec
            )
        elif alg == "rls":
            H, Sd, errBlock = rlsUpBlock(
                sigInBlock, symbRefBlock, outBlock, lambdaRLS, H, Sd, nModes, prec
            )
        elif alg == "dd-rls":
            H, Sd, errBlock = ddrlsUpBlock(
                sigInBlock, constSymb, outBlock, lambdaRLS, H, Sd, nModes, prec
            )
        elif alg == "static":
            errTemplate = np.abs(outBlock) ** 2
            errTemplate[:, :] = 0.0
            if bStart > 0:
                for m in range(nModes):
                    prevVal = errSq[m, bStart - 1]
                    for k in range(Lb):
                        errTemplate[k, m] = prevVal
            errBlock = errTemplate.T
        else:
            raise ValueError(
                "Equalization algorithm not specified (or incorrectly specified)."
            )

        for m in range(nModes):
            for k in range(Lb):
                errSq[m, bStart + k] = errBlock[m, k]

        if storeCoeff:
            for k in range(Lb):
                Hiter[:, :, bStart + k] = H
        else:
            Hiter[:, :, 0] = H

    return sigOut, H, H_, errSq, Hiter


@njit(fastmath=True, cache=True)
def nlmsUpBlock(sigInBlock, symbRefBlock, outEqBlock, mu, H, H_, nModes, runWL, prec):
    r"""
    Update the coefficients with the normalized least mean squares (NLMS) algorithm.

    Parameters
    ----------
    sigInBlock : np.array
        Input signal block.
    symbRefBlock : np.array
        Reference symbol block.
    outEqBlock : np.array
        Equalized output block.
    mu : float
        Step size for the update.
    H : np.array
        Coefficient matrix.
    H_ : np.array
        Augmented coefficient matrix.
    nModes : int
        Number of modes.
    runWL : bool
        Run widely-linear mode.
    prec : data type
        Precision of the computations [default: np.complex64].

    Returns
    -------
    H : np.array
        Updated coefficient matrix.
    H_ : np.array
        Updated augmented coefficient matrix.
    errSq : np.array
        Squared absolute error for the block.

    Notes
    -----
    The coefficients are updated in the direction opposite to the gradient of the squared
    error between the output and the reference symbols :math:`d_m`, normalized by the energy
    of the input,

    .. math::
        \mathbf{h}_{mn} \leftarrow \mathbf{h}_{mn} + \mu\sum_k
        \frac{e_m[k]\,\mathbf{x}_n^*[k]}{\|\mathbf{x}_n[k]\|^2}, \qquad
        e_m[k] = d_m[k] - y_m[k], \tag{1}

    where the sum includes the symbols of the block, :math:`\mathbf{h}_{mn}` is the filter from
    the input :math:`n` to the output :math:`m`, :math:`\mathbf{x}_n[k]` is the vector with the
    samples of the input :math:`n` used to calculate the output :math:`y_m[k]` (see
    :func:`coreAdaptEqBlockTD`), and :math:`\mu` is the step size.

    In the widely-linear mode, the filters applied to the conjugate of the input are updated
    in the same way, replacing :math:`\mathbf{x}_n^*` by :math:`\mathbf{x}_n`.

    References
    ----------
    [1] P. S. R. Diniz, Adaptive Filtering: Algorithms and Practical Implementation. Springer US, 2012.
    """
    Lb = sigInBlock.shape[0]
    nTaps = H.shape[1]
    indMode = np.arange(0, nModes)

    err = symbRefBlock - outEqBlock  # (Lb, nModes)

    for N in range(nModes):
        indUpdTaps = indMode + N * nModes
        inBlockN = sigInBlock[:, :, N]  # (Lb, nTaps)

        # NLMS normalization, symbol by symbol
        normPerSample = np.sum(np.abs(inBlockN) ** 2, axis=1)  # (Lb,)
        for k in range(Lb):
            if normPerSample[k] == 0:  # no input energy: null update
                normPerSample[k] = 1
        inAdaptNorm = (inBlockN.T / normPerSample).T.astype(prec)  # (Lb, nTaps)

        grad = err.T.astype(prec) @ inAdaptNorm.conjugate()  # (nModes, nTaps)
        H[indUpdTaps, :] += mu * grad
        if runWL:
            gradWL = err.T.astype(prec) @ inAdaptNorm
            H_[indUpdTaps, :] += mu * gradWL

    return H, H_, (np.abs(err) ** 2).T


@njit(fastmath=True, cache=True)
def ddlmsUpBlock(sigInBlock, constSymb, outEqBlock, mu, H, H_, nModes, runWL, prec):
    r"""
    Update the coefficients with the decision-directed least mean squares (DD-LMS) algorithm.

    Parameters
    ----------
    sigInBlock : np.array
        Input signal block.
    constSymb : np.array
        Array of constellation symbols.
    outEqBlock : np.array
        Equalized output block.
    mu : float
        Step size for the update.
    H : np.array
        Coefficient matrix.
    H_ : np.array
        Augmented coefficient matrix.
    nModes : int
        Number of modes.
    runWL : bool
        Run widely-linear mode.
    prec : data type
        Precision of the computations [default: np.complex64].

    Returns
    -------
    H : np.array
        Updated coefficient matrix.
    H_ : np.array
        Updated augmented coefficient matrix.
    errSq : np.array
        Squared absolute error for the block.

    Notes
    -----
    The reference is the constellation symbol closest to the output of the equalizer,

    .. math::
        \mathbf{h}_{mn} \leftarrow \mathbf{h}_{mn} + \mu\sum_k e_m[k]\,\mathbf{x}_n^*[k], \qquad
        e_m[k] = \hat{s}_m[k] - y_m[k], \qquad
        \hat{s}_m[k] = \arg\min_{s \in \mathcal{X}}|y_m[k] - s|, \tag{1}

    where the sum includes the symbols of the block, :math:`\mathbf{h}_{mn}` is the filter from
    the input :math:`n` to the output :math:`m`, :math:`\mathbf{x}_n[k]` is the vector with the
    samples of the input :math:`n` used to calculate the output :math:`y_m[k]` (see
    :func:`coreAdaptEqBlockTD`), and :math:`\mu` is the step size.

    In the widely-linear mode, the filters applied to the conjugate of the input are updated
    in the same way, replacing :math:`\mathbf{x}_n^*` by :math:`\mathbf{x}_n`.

    References
    ----------
    [1] P. S. R. Diniz, Adaptive Filtering: Algorithms and Practical Implementation. Springer US, 2012.

    [2] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.
    """
    Lb = sigInBlock.shape[0]
    indMode = np.arange(0, nModes)

    decided = np.zeros((Lb, nModes), dtype=prec)
    for n in range(Lb):
        for k in range(nModes):
            indSymb = np.argmin(np.abs(outEqBlock[n, k] - constSymb))
            decided[n, k] = constSymb[indSymb]
    err = (decided - outEqBlock).astype(prec)

    for N in range(nModes):
        indUpdTaps = indMode + N * nModes
        inBlockN = sigInBlock[:, :, N].astype(prec)

        grad = err.T @ inBlockN.conjugate()
        H[indUpdTaps, :] += mu * grad
        if runWL:
            H_[indUpdTaps, :] += mu * (err.T @ inBlockN)

    return H, H_, (np.abs(err) ** 2).T


@njit(fastmath=True, cache=True)
def cmaUpBlock(sigInBlock, R, outEqBlock, mu, H, H_, nModes, runWL, prec):
    r"""
    Update the coefficients with the constant modulus algorithm (CMA).

    Parameters
    ----------
    sigInBlock : np.array
        Input signal block.
    R : np.array
        Square of the CMA radius of each output (:math:`R_2` in the Notes).
    outEqBlock : np.array
        Equalized output block.
    mu : float
        Step size for the update.
    H : np.array
        Coefficient matrix.
    H_ : np.array
        Augmented coefficient matrix.
    nModes : int
        Number of modes.
    runWL : bool
        Run widely-linear mode.
    prec : data type
        Precision of the computations [default: np.complex64].

    Returns
    -------
    H : np.array
        Updated coefficient matrix.
    H_ : np.array
        Updated augmented coefficient matrix.
    errSq : np.array
        Squared absolute error for the block.

    Notes
    -----
    The constant modulus algorithm (CMA) is a blind algorithm that minimizes the cost function
    :math:`J = \mathbb{E}\left[(R_2 - |y_m|^2)^2\right]`, i.e. the deviation of the squared
    modulus of the output with respect to the constant [1]

    .. math::
        R_2 = \frac{\mathbb{E}\left[|s|^4\right]}{\mathbb{E}\left[|s|^2\right]}, \tag{1}

    where :math:`s` are the symbols of the constellation. The stochastic gradient update is

    .. math::
        \mathbf{h}_{mn} \leftarrow \mathbf{h}_{mn}
        + \mu\sum_k e_m[k]\,y_m[k]\,\mathbf{x}_n^*[k], \qquad
        e_m[k] = R_2 - |y_m[k]|^2, \tag{2}

    where the sum includes the symbols of the block, :math:`\mathbf{h}_{mn}` is the filter from
    the input :math:`n` to the output :math:`m`, :math:`\mathbf{x}_n[k]` is the vector with the
    samples of the input :math:`n` used to calculate the output :math:`y_m[k]` (see
    :func:`coreAdaptEqBlockTD`), and :math:`\mu` is the step size.

    In the widely-linear mode, the filters applied to the conjugate of the input are updated
    in the same way, replacing :math:`\mathbf{x}_n^*` by :math:`\mathbf{x}_n`.

    References
    ----------
    [1] D. N. Godard, “Self-Recovering Equalization and Carrier Tracking in Two-Dimensional Data Communication Systems”, IEEE Transactions on Communications, vol. 28, nº 11, p. 1867–1875, nov. 1980, doi: 10.1109/TCOM.1980.1094608.

    [2] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.
    """
    indMode = np.arange(0, nModes)

    err = (R - np.abs(outEqBlock) ** 2).astype(prec)  # (Lb, nModes), R is broadcast
    prodErrOut = err * outEqBlock.astype(prec)  # equivalent to diag(err) @ diag(outEq)

    for N in range(nModes):
        indUpdTaps = indMode + N * nModes
        inBlockN = sigInBlock[:, :, N].astype(prec)

        grad = prodErrOut.T @ inBlockN.conjugate()
        H[indUpdTaps, :] += mu * grad
        if runWL:
            H_[indUpdTaps, :] += mu * (prodErrOut.T @ inBlockN)

    return H, H_, (np.abs(err) ** 2).T


@njit(fastmath=True, cache=True)
def rdeUpBlock(sigInBlock, R, outEqBlock, mu, H, H_, nModes, runWL, prec):
    r"""
    Update the coefficients with the radius-directed equalization (RDE) algorithm.

    Parameters
    ----------
    sigInBlock : np.array
        Input signal block.
    R : np.array
        Amplitudes (radii) of the constellation symbols.
    outEqBlock : np.array
        Equalized output block.
    mu : float
        Step size for the update.
    H : np.array
        Coefficient matrix.
    H_ : np.array
        Augmented coefficient matrix.
    nModes : int
        Number of modes.
    runWL : bool
        Run widely-linear mode.
    prec : data type
        Precision of the computations [default: np.complex64].

    Returns
    -------
    H : np.array
        Updated coefficient matrix.
    H_ : np.array
        Updated augmented coefficient matrix.
    errSq : np.array
        Squared absolute error for the block.

    Notes
    -----
    The radius-directed equalization (RDE) extends the constant modulus algorithm (CMA) to
    constellations with symbols of different amplitudes. The radius of the cost function is the
    amplitude of the constellation :math:`R_i` closest to the amplitude of the output [1],

    .. math::
        \mathbf{h}_{mn} \leftarrow \mathbf{h}_{mn}
        + \mu\sum_k e_m[k]\,y_m[k]\,\mathbf{x}_n^*[k], \qquad
        e_m[k] = \hat{R}_m^2[k] - |y_m[k]|^2, \qquad
        \hat{R}_m[k] = \arg\min_{R_i}\big|R_i - |y_m[k]|\big|, \tag{1}

    where the sum includes the symbols of the block, :math:`\mathbf{h}_{mn}` is the filter from
    the input :math:`n` to the output :math:`m`, :math:`\mathbf{x}_n[k]` is the vector with the
    samples of the input :math:`n` used to calculate the output :math:`y_m[k]` (see
    :func:`coreAdaptEqBlockTD`), and :math:`\mu` is the step size.

    In the widely-linear mode, the filters applied to the conjugate of the input are updated
    in the same way, replacing :math:`\mathbf{x}_n^*` by :math:`\mathbf{x}_n`.

    References
    ----------
    [1] M. J. Ready e R. P. Gooch, “Blind equalization based on radius directed adaptation”, em International Conference on Acoustics, Speech, and Signal Processing, 1990, p. 1699–1702, doi: 10.1109/ICASSP.1990.115806.

    [2] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.
    """
    Lb = sigInBlock.shape[0]
    indMode = np.arange(0, nModes)

    decidedR = np.zeros((Lb, nModes), dtype=prec)
    for n in range(Lb):
        for k in range(nModes):
            indR = np.argmin(np.abs(R - np.abs(outEqBlock[n, k])))
            decidedR[n, k] = R[indR]

    err = (decidedR**2 - np.abs(outEqBlock) ** 2).astype(prec)
    prodErrOut = err * outEqBlock.astype(prec)

    for N in range(nModes):
        indUpdTaps = indMode + N * nModes
        inBlockN = sigInBlock[:, :, N].astype(prec)

        grad = prodErrOut.T @ inBlockN.conjugate()
        H[indUpdTaps, :] += mu * grad
        if runWL:
            H_[indUpdTaps, :] += mu * (prodErrOut.T @ inBlockN)

    return H, H_, (np.abs(err) ** 2).T


@njit(fastmath=True, cache=True)
def dardeUpBlock(sigInBlock, refBlock, outEqBlock, mu, H, H_, nModes, runWL, prec):
    r"""
    Update the coefficients with the data-aided radius-directed equalization (DA-RDE) algorithm.

    Parameters
    ----------
    sigInBlock : np.array
        Input signal block.
    refBlock : np.array
        Reference symbol block.
    outEqBlock : np.array
        Equalized output block.
    mu : float
        Step size for the update.
    H : np.array
        Coefficient matrix.
    H_ : np.array
        Augmented coefficient matrix.
    nModes : int
        Number of modes.
    runWL : bool
        Run widely-linear mode.
    prec : data type
        Precision of the computations [default: np.complex64].

    Returns
    -------
    H : np.array
        Updated coefficient matrix.
    H_ : np.array
        Updated augmented coefficient matrix.
    errSq : np.array
        Squared absolute error for the block.

    Notes
    -----
    The radius of each symbol is the amplitude of the reference symbol :math:`d_m`, instead of
    the result of a decision as in :func:`rdeUpBlock`,

    .. math::
        \mathbf{h}_{mn} \leftarrow \mathbf{h}_{mn}
        + \mu\sum_k e_m[k]\,y_m[k]\,\mathbf{x}_n^*[k], \qquad
        e_m[k] = |d_m[k]|^2 - |y_m[k]|^2, \tag{1}

    where the sum includes the symbols of the block, :math:`\mathbf{h}_{mn}` is the filter from
    the input :math:`n` to the output :math:`m`, :math:`\mathbf{x}_n[k]` is the vector with the
    samples of the input :math:`n` used to calculate the output :math:`y_m[k]` (see
    :func:`coreAdaptEqBlockTD`), and :math:`\mu` is the step size.

    In the widely-linear mode, the filters applied to the conjugate of the input are updated
    in the same way, replacing :math:`\mathbf{x}_n^*` by :math:`\mathbf{x}_n`.

    References
    ----------
    [1] M. J. Ready e R. P. Gooch, “Blind equalization based on radius directed adaptation”, em International Conference on Acoustics, Speech, and Signal Processing, 1990, p. 1699–1702, doi: 10.1109/ICASSP.1990.115806.
    """
    indMode = np.arange(0, nModes)

    decidedR = np.abs(refBlock).astype(prec)  # (Lb, nModes)
    err = (decidedR**2 - np.abs(outEqBlock) ** 2).astype(prec)
    prodErrOut = err * outEqBlock.astype(prec)

    for N in range(nModes):
        indUpdTaps = indMode + N * nModes
        inBlockN = sigInBlock[:, :, N].astype(prec)

        grad = prodErrOut.T @ inBlockN.conjugate()
        H[indUpdTaps, :] += mu * grad
        if runWL:
            H_[indUpdTaps, :] += mu * (prodErrOut.T @ inBlockN)

    return H, H_, (np.abs(err) ** 2).T


@njit(fastmath=True, cache=True)
def rlsUpBlock(sigInBlock, symbRefBlock, outEqBlock, lambdaRLS, H, Sd, nModes, prec):
    r"""
    Update the coefficients with the recursive least squares (RLS) algorithm.

    Parameters
    ----------
    sigInBlock : np.array
        Input signal block.
    symbRefBlock : np.array
        Reference symbol block.
    outEqBlock : np.array
        Equalized output block.
    lambdaRLS : float
        Forgetting factor for the RLS algorithm.
    H : np.array
        Coefficient matrix.
    Sd : np.array
        Inverse correlation matrix.
    nModes : int
        Number of modes.
    prec : data type
        Precision of the computations [default: np.complex64].

    Returns
    -------
    H : np.array
        Updated coefficient matrix.
    Sd : np.array
        Updated inverse correlation matrix.
    errSq : np.array
        Squared absolute error for the block.

    Notes
    -----
    The recursive least squares (RLS) algorithm minimizes the sum of the squared errors with
    respect to the reference symbols :math:`d_m`, weighted by an exponential window. The inverse
    of the correlation matrix of each input, :math:`\mathbf{S}_n`, is updated recursively for
    each symbol with the matrix inversion lemma,

    .. math::
        \mathbf{S}_n \leftarrow \frac{1}{\lambda}\left[\mathbf{S}_n -
        \frac{\mathbf{S}_n\mathbf{x}_n^*\mathbf{x}_n^T\mathbf{S}_n}
        {\lambda + \mathbf{x}_n^T\mathbf{S}_n\mathbf{x}_n^*}\right], \tag{1}

    .. math::
        \mathbf{h}_{mn} \leftarrow \mathbf{h}_{mn}
        + \sum_k e_m[k]\,\mathbf{S}_n[k]\,\mathbf{x}_n^*[k], \qquad
        e_m[k] = d_m[k] - y_m[k], \tag{2}

    where the sum includes the symbols of the block, :math:`\mathbf{h}_{mn}` is the filter from
    the input :math:`n` to the output :math:`m`, :math:`\mathbf{x}_n[k]` is the vector with the
    samples of the input :math:`n` used to calculate the output :math:`y_m[k]` (see
    :func:`coreAdaptEqBlockTD`), and :math:`0 < \lambda \leq 1` is the forgetting factor. The
    correlation between the different inputs is neglected.

    References
    ----------
    [1] P. S. R. Diniz, Adaptive Filtering: Algorithms and Practical Implementation. Springer US, 2012.
    """
    Lb = sigInBlock.shape[0]
    nTaps = H.shape[1]
    indMode = np.arange(0, nModes)
    indTaps = np.arange(0, nTaps)
    Sd = Sd.astype(prec)

    err = (symbRefBlock - outEqBlock).astype(prec)  # (Lb, nModes), with H frozen in the block

    for N in range(nModes):
        indUpdModes = indMode + N * nModes
        indUpdTaps = indTaps + N * nTaps

        Sd_ = Sd[indUpdTaps, :]
        deltaHN = np.zeros((nModes, nTaps), dtype=prec)

        for n in range(Lb):
            inAdapt = sigInBlock[n, :, N].conjugate().reshape(-1, 1).astype(prec)
            inAdaptPar = ((inAdapt.T).repeat(nModes).reshape(nTaps, -1).T).astype(prec)

            A = (Sd_ @ inAdapt).astype(prec)
            B = (inAdapt.conjugate().astype(prec).T @ Sd_).astype(prec)
            C = (inAdapt.conjugate().astype(prec).T @ A).astype(prec)
            num = (A @ B).astype(prec)

            Sd_ = ((1 / lambdaRLS) * (Sd_ - num / (lambdaRLS + C))).astype(prec)

            Y = (Sd_ @ inAdaptPar.T).astype(prec).T  # (nModes, nTaps)
            errDiag_n = np.diag(err[n, :]).astype(prec)
            deltaHN += errDiag_n @ Y

        H[indUpdModes, :] += deltaHN
        Sd[indUpdTaps, :] = Sd_

    return H, Sd, (np.abs(err) ** 2).T


@njit(fastmath=True, cache=True)
def ddrlsUpBlock(sigInBlock, constSymb, outEqBlock, lambdaRLS, H, Sd, nModes, prec):
    r"""
    Update the coefficients with the decision-directed recursive least squares (DD-RLS) algorithm.

    Parameters
    ----------
    sigInBlock : np.array
        Input signal block.
    constSymb : np.array
        Array of constellation symbols.
    outEqBlock : np.array
        Equalized output block.
    lambdaRLS : float
        Forgetting factor for the RLS algorithm.
    H : np.array
        Coefficient matrix.
    Sd : np.array
        Inverse correlation matrix.
    nModes : int
        Number of modes.
    prec : data type
        Precision of the computations [default: np.complex64].

    Returns
    -------
    H : np.array
        Updated coefficient matrix.
    Sd : np.array
        Updated inverse correlation matrix.
    errSq : np.array
        Squared absolute error for the block.

    Notes
    -----
    The algorithm is the one of :func:`rlsUpBlock`, with the reference symbols replaced by the
    constellation symbols :math:`\hat{s}_m` closest to the output of the equalizer. For each
    symbol of the block,

    .. math::
        \mathbf{S}_n \leftarrow \frac{1}{\lambda}\left[\mathbf{S}_n -
        \frac{\mathbf{S}_n\mathbf{x}_n^*\mathbf{x}_n^T\mathbf{S}_n}
        {\lambda + \mathbf{x}_n^T\mathbf{S}_n\mathbf{x}_n^*}\right], \tag{1}

    .. math::
        \mathbf{h}_{mn} \leftarrow \mathbf{h}_{mn}
        + \sum_k e_m[k]\,\mathbf{S}_n[k]\,\mathbf{x}_n^*[k], \qquad
        e_m[k] = \hat{s}_m[k] - y_m[k], \tag{2}

    where the sum includes the symbols of the block, :math:`\mathbf{h}_{mn}` is the filter from
    the input :math:`n` to the output :math:`m`, :math:`\mathbf{x}_n[k]` is the vector with the
    samples of the input :math:`n` used to calculate the output :math:`y_m[k]` (see
    :func:`coreAdaptEqBlockTD`), and :math:`0 < \lambda \leq 1` is the forgetting factor.

    References
    ----------
    [1] P. S. R. Diniz, Adaptive Filtering: Algorithms and Practical Implementation. Springer US, 2012.
    """
    Lb = sigInBlock.shape[0]
    nTaps = H.shape[1]
    indMode = np.arange(0, nModes)
    indTaps = np.arange(0, nTaps)
    Sd = Sd.astype(prec)

    decided = np.zeros((Lb, nModes), dtype=prec)
    for n in range(Lb):
        for k in range(nModes):
            indSymb = np.argmin(np.abs(outEqBlock[n, k] - constSymb))
            decided[n, k] = constSymb[indSymb]
    err = (decided - outEqBlock).astype(prec)  # (Lb, nModes)

    for N in range(nModes):
        indUpdModes = indMode + N * nModes
        indUpdTaps = indTaps + N * nTaps

        Sd_ = Sd[indUpdTaps, :]
        deltaHN = np.zeros((nModes, nTaps), dtype=prec)

        for n in range(Lb):
            inAdapt = sigInBlock[n, :, N].conjugate().reshape(-1, 1).astype(prec)
            inAdaptPar = ((inAdapt.T).repeat(nModes).reshape(nTaps, -1).T).astype(prec)

            A = (Sd_ @ inAdapt).astype(prec)
            B = (inAdapt.conjugate().astype(prec).T @ Sd_).astype(prec)
            C = (inAdapt.conjugate().astype(prec).T @ A).astype(prec)
            num = (A @ B).astype(prec)

            Sd_ = ((1 / lambdaRLS) * (Sd_ - num / (lambdaRLS + C))).astype(prec)

            Y = (Sd_ @ inAdaptPar.T).astype(prec).T
            errDiag_n = np.diag(err[n, :]).astype(prec)
            deltaHN += errDiag_n @ Y

        H[indUpdModes, :] += deltaHN
        Sd[indUpdTaps, :] = Sd_

    return H, Sd, (np.abs(err) ** 2).T


@njit(fastmath=True, cache=True)
def realValuedDFECore(
    sigIn,
    symbRef,
    nTapsFF=5,
    nTapsFB=5,
    SpS=1,
    mu=0.0001,
    nTrain=1000,
    prec=np.float32,
    constSymb=None,
    f=None,
    b=None,
    trainingMode="data-aided",
    preconvIters=1,
):
    r"""
    Run the decision feedback equalizer (DFE) for real-valued signals.

    Parameters
    ----------
    sigIn : np.array
        Input signal to be equalized.
    symbRef : np.array
        Desired (reference) signal.
    nTapsFF : int
        Number of feedforward taps
    nTapsFB : int
        Number of feedback taps
    SpS : int
        Samples per symbol
    mu : float
        Step size
    nTrain : int
        Number of training symbols
    prec : data type
        Precision
    constSymb : np.array
        Array of constellation symbols used for symbol decisions.
    f : np.array
        Initial feedforward coeffs
    b : np.array
        Initial feedback coeffs
    trainingMode : str
        Operation mode ('data-aided', 'fulltime')
    preconvIters : int
        Number of pre-convergence iterations

    Returns
    -------
    sigOut : np.array
        Equalized output signal.
    f : np.array
        Final feedforward filter coefficients.
    b : np.array
        Final feedback filter coefficients.
    mse : np.array
        Squared error of each symbol.

    Notes
    -----
    The output of the equalizer is the sum of a feedforward filter :math:`\mathbf{f}`, applied to
    the received samples, and of a feedback filter :math:`\mathbf{b}`, applied to the previous
    decisions, which cancels the intersymbol interference caused by the past symbols without
    enhancing the noise,

    .. math::
        y[k] = \mathbf{f}^T\mathbf{x}[k] + \mathbf{b}^T\mathbf{d}[k], \tag{1}

    where :math:`\mathbf{x}[k]` has the `nTapsFF` samples around the symbol :math:`k` and
    :math:`\mathbf{d}[k] = \left[d[k-1], \ldots, d[k-N_{FB}]\right]^T`. The coefficients are
    updated with the least mean squares (LMS) algorithm,

    .. math::
        e[k] = d[k] - y[k], \qquad
        \mathbf{f} \leftarrow \mathbf{f} + \mu\,e[k]\,\mathbf{x}[k], \qquad
        \mathbf{b} \leftarrow \mathbf{b} + \mu\,e[k]\,\mathbf{d}[k], \tag{2}

    where :math:`d[k]` is the reference: the symbol of `symbRef` in the first `nTrain` symbols
    and the constellation symbol closest to :math:`y[k]` in the remaining ones. The
    coefficients are adapted only during the training if `trainingMode` is 'data-aided', or
    over the whole sequence if it is 'fulltime'. The first `nTrain` symbols are processed
    `preconvIters` times.

    References
    ----------
    [1] J. G. Proakis e M. Salehi, Digital Communications, 5th Edition. McGraw-Hill Education, 2008.
    """
    L = len(sigIn)  # number of input samples
    N = int((L - nTapsFF + nTapsFF % 2) // SpS)  # number of input symbols

    # Buffers
    xbuf = sigIn[0:nTapsFF].astype(prec)  # past input samples
    dbuf = np.zeros(nTapsFB, dtype=prec)  # past decisions
    sigOut = np.zeros(N, dtype=prec)
    mse = np.zeros(N, dtype=prec)

    nIter = 1
    k = 0
    while k < N:
        # Compute output
        sigOut[k] = np.dot(f, xbuf) + np.dot(b, dbuf)

        # Reference for adaptation: training then decision-directed
        if k < nTrain:
            outRef = symbRef[k]
        else:
            indSymb = np.argmin(np.abs(sigOut[k] - constSymb))
            outRef = constSymb[indSymb]

        # Error
        ek = outRef - sigOut[k]
        mse[k] = ek**2

        if (trainingMode == "data-aided" and k < nTrain) or (
            trainingMode == "fulltime"
        ):
            # LMS updates
            f += mu * ek * xbuf
            b += mu * ek * dbuf

        # Update feedback buffer with the new decision
        if nTapsFB > 0:
            dbuf = np.roll(dbuf, 1)
            dbuf[0] = outRef

        # Update FF buffer:
        xbuf = np.roll(xbuf, -SpS)
        firstSample = int(k * SpS + nTapsFF)
        lastSample = int(firstSample + SpS)

        # Fill the last SpS samples
        if lastSample < L:
            for i in range(SpS):
                xbuf[-SpS + i] = sigIn[firstSample + i]
        else:
            for i in range(SpS):
                xbuf[-SpS + i] = 0.0

        if k == nTrain and nIter < preconvIters:
            k = 0  # restart pre-convergence
            nIter += 1
        else:
            k += 1

    return sigOut, f, b, mse


@njit(fastmath=True, cache=True)
def complexValuedDFECore(
    sigIn,
    symbRef,
    nTapsFF=5,
    nTapsFB=5,
    SpS=1,
    mu=0.0001,
    nTrain=1000,
    prec=np.complex64,
    constSymb=None,
    f=None,
    b=None,
    trainingMode="data-aided",
    preconvIters=1,
):
    r"""
    Run the decision feedback equalizer (DFE) for complex-valued signals.

    Parameters
    ----------
    sigIn : np.array
        Input signal to be equalized.
    symbRef : np.array
        Desired (reference) signal.
    nTapsFF : int
        Number of feedforward taps
    nTapsFB : int
        Number of feedback taps
    SpS : int
        Samples per symbol
    mu : float
        Step size
    nTrain : int
        Number of training symbols
    prec : data type
        Precision
    constSymb : np.array
        Constellation symbols
    f : np.array
        Initial feedforward filter coefficients.
    b : np.array
        Initial feedback filter coefficients.
    trainingMode : str
        Operation mode ('data-aided', 'fulltime')
    preconvIters : int
        Number of pre-convergence iterations

    Returns
    -------
    sigOut : np.array
        Equalized output signal.
    f : np.array
        Final feedforward filter coefficients.
    b : np.array
        Final feedback filter coefficients.
    mse : np.array
        Squared error of each symbol.

    Notes
    -----
    The output of the equalizer is the sum of a feedforward filter :math:`\mathbf{f}`, applied to
    the received samples, and of a feedback filter :math:`\mathbf{b}`, applied to the previous
    decisions, which cancels the intersymbol interference caused by the past symbols without
    enhancing the noise,

    .. math::
        y[k] = \mathbf{f}^T\mathbf{x}[k] + \mathbf{b}^T\mathbf{d}[k], \tag{1}

    where :math:`\mathbf{x}[k]` has the `nTapsFF` samples around the symbol :math:`k` and
    :math:`\mathbf{d}[k] = \left[d[k-1], \ldots, d[k-N_{FB}]\right]^T`. The coefficients are
    updated with the least mean squares (LMS) algorithm,

    .. math::
        e[k] = d[k] - y[k], \qquad
        \mathbf{f} \leftarrow \mathbf{f} + \mu\,e[k]\,\mathbf{x}^*[k], \qquad
        \mathbf{b} \leftarrow \mathbf{b} + \mu\,e[k]\,\mathbf{d}^*[k], \tag{2}

    where :math:`d[k]` is the reference: the symbol of `symbRef` in the first `nTrain` symbols
    and the constellation symbol closest to :math:`y[k]` in the remaining ones. The
    coefficients are adapted only during the training if `trainingMode` is 'data-aided', or
    over the whole sequence if it is 'fulltime'. The first `nTrain` symbols are processed
    `preconvIters` times.

    References
    ----------
    [1] J. G. Proakis e M. Salehi, Digital Communications, 5th Edition. McGraw-Hill Education, 2008.
    """
    L = len(sigIn)  # number of input samples
    N = int((L - nTapsFF + nTapsFF % 2) // SpS)  # number of input symbols

    # Buffers
    xbuf = sigIn[0:nTapsFF].astype(prec)  # past input samples
    dbuf = np.zeros(nTapsFB, dtype=prec)  # past decisions
    sigOut = np.zeros(N, dtype=prec)
    mse = np.zeros(N, dtype=prec)

    nIter = 1
    k = 0
    while k < N:
        # Compute output
        sigOut[k] = np.dot(f, xbuf) + np.dot(b, dbuf)

        # Reference for adaptation: training then decision-directed
        if k < nTrain:
            outRef = symbRef[k]
        else:
            indSymb = np.argmin(np.abs(sigOut[k] - constSymb))
            outRef = constSymb[indSymb]

        # Error
        ek = outRef - sigOut[k]
        mse[k] = np.abs(ek) ** 2

        if (trainingMode == "data-aided" and k < nTrain) or (
            trainingMode == "fulltime"
        ):
            # LMS updates
            f += mu * ek * xbuf.conjugate()
            b += mu * ek * dbuf.conjugate()

        # Update feedback buffer with the new decision
        if nTapsFB > 0:
            dbuf = np.roll(dbuf, 1)
            dbuf[0] = outRef

        # Update FF buffer:
        xbuf = np.roll(xbuf, -SpS)
        firstSample = int(k * SpS + nTapsFF)
        lastSample = int(firstSample + SpS)

        # Fill the last SpS samples
        if lastSample < L:
            for i in range(SpS):
                xbuf[-SpS + i] = sigIn[firstSample + i]
        else:
            for i in range(SpS):
                xbuf[-SpS + i] = 0.0 + 0.0 * 1j

        if k == nTrain and nIter < preconvIters:
            k = 0  # restart pre-convergence
            nIter += 1
        else:
            k += 1

    return sigOut, f, b, mse


@njit(fastmath=True, cache=True)
def realValuedFFECore(
    sigIn,
    symbRef,
    nTaps=5,
    SpS=1,
    mu=0.0001,
    nTrain=1000,
    prec=np.float32,
    constSymb=None,
    f=None,
    trainingMode="data-aided",
    preconvIters=1,
):
    r"""
    Run the feedforward equalizer (FFE) for real-valued signals.

    Parameters
    ----------
    sigIn : np.array
        Input signal to be equalized.
    symbRef : np.array
        Desired (reference) signal.
    nTaps : int
        Number of feedforward taps
    SpS : int
        Samples per symbol
    mu : float
        Step size
    nTrain : int
        Number of training symbols
    prec : data type
        Precision
    constSymb : np.array
        Constellation symbols
    f : np.array
        Initial feedforward filter coefficients
    trainingMode : str
        Operation mode ('data-aided', 'fulltime')
    preconvIters : int
        Number of pre-convergence iterations

    Returns
    -------
    sigOut : np.array
        Equalized output signal.
    f : np.array
        Final feedforward filter coefficients.
    mse : np.array
        Squared error of each symbol.

    Notes
    -----
    The output of the equalizer is

    .. math::
        y[k] = \mathbf{f}^T\mathbf{x}[k], \tag{1}

    where :math:`\mathbf{x}[k]` has the `nTaps` samples around the symbol :math:`k`. The
    coefficients are updated with the least mean squares (LMS) algorithm,

    .. math::
        e[k] = d[k] - y[k], \qquad
        \mathbf{f} \leftarrow \mathbf{f} + \mu\,e[k]\,\mathbf{x}[k], \tag{2}

    where :math:`d[k]` is the reference: the symbol of `symbRef` in the first `nTrain` symbols
    and the constellation symbol closest to :math:`y[k]` in the remaining ones. The
    coefficients are adapted only during the training if `trainingMode` is 'data-aided', or
    over the whole sequence if it is 'fulltime'. The first `nTrain` symbols are processed
    `preconvIters` times.

    References
    ----------
    [1] J. G. Proakis e M. Salehi, Digital Communications, 5th Edition. McGraw-Hill Education, 2008.
    """
    L = len(sigIn)  # number of input samples
    N = int((L - nTaps + nTaps % 2) // SpS)  # number of input symbols

    # Buffer
    sigOut = np.zeros(N, dtype=prec)
    mse = np.zeros(N, dtype=prec)
    xbuf = sigIn[0:nTaps].astype(prec)  # past input samples

    nIter = 1
    k = 0
    while k < N:
        # Compute output
        sigOut[k] = np.dot(f, xbuf)

        # Reference for adaptation: training then decision-directed
        if k < nTrain:
            outRef = symbRef[k]
        else:
            indSymb = np.argmin(np.abs(sigOut[k] - constSymb))
            outRef = constSymb[indSymb]

        # Error
        ek = outRef - sigOut[k]
        mse[k] = ek**2

        if (trainingMode == "data-aided" and k < nTrain) or (
            trainingMode == "fulltime"
        ):
            # LMS update
            f += mu * ek * xbuf

        # Update FF buffer:
        xbuf = np.roll(xbuf, -SpS)
        firstSample = int(k * SpS + nTaps)
        lastSample = int(firstSample + SpS)

        # Fill the last SpS samples
        if lastSample < L:
            for i in range(SpS):
                xbuf[-SpS + i] = sigIn[firstSample + i]
        else:
            for i in range(SpS):
                xbuf[-SpS + i] = 0.0

        if k == nTrain and nIter < preconvIters:
            k = 0  # restart pre-convergence
            nIter += 1
        else:
            k += 1

    return sigOut, f, mse


@njit(fastmath=True, cache=True)
def complexValuedFFECore(
    sigIn,
    symbRef,
    nTaps=5,
    SpS=1,
    mu=0.0001,
    nTrain=1000,
    prec=np.complex64,
    constSymb=None,
    f=None,
    trainingMode="data-aided",
    preconvIters=1,
):
    r"""
    Run the feedforward equalizer (FFE) for complex-valued signals.

    Parameters
    ----------
    sigIn : np.array
        Input signal to be equalized.
    symbRef : np.array
        Desired (reference) signal.
    nTaps : int
        Number of feedforward taps
    SpS : int
        Samples per symbol
    mu : float
        Step size
    nTrain : int
        Number of training symbols
    prec : data type
        Precision
    constSymb : np.array
        Constellation symbols
    f : np.array
        Initial feedforward filter coefficients
    trainingMode : str
        Operation mode ('data-aided', 'fulltime')
    preconvIters : int
        Number of pre-convergence iterations

    Returns
    -------
    sigOut : np.array
        Equalized output signal.
    f : np.array
        Final feedforward filter coefficients.
    mse : np.array
        Squared error of each symbol.

    Notes
    -----
    The output of the equalizer is

    .. math::
        y[k] = \mathbf{f}^T\mathbf{x}[k], \tag{1}

    where :math:`\mathbf{x}[k]` has the `nTaps` samples around the symbol :math:`k`. The
    coefficients are updated with the least mean squares (LMS) algorithm,

    .. math::
        e[k] = d[k] - y[k], \qquad
        \mathbf{f} \leftarrow \mathbf{f} + \mu\,e[k]\,\mathbf{x}^*[k], \tag{2}

    where :math:`d[k]` is the reference: the symbol of `symbRef` in the first `nTrain` symbols
    and the constellation symbol closest to :math:`y[k]` in the remaining ones. The
    coefficients are adapted only during the training if `trainingMode` is 'data-aided', or
    over the whole sequence if it is 'fulltime'. The first `nTrain` symbols are processed
    `preconvIters` times.

    References
    ----------
    [1] J. G. Proakis e M. Salehi, Digital Communications, 5th Edition. McGraw-Hill Education, 2008.
    """
    L = len(sigIn)  # number of input samples
    N = int((L - nTaps + nTaps % 2) // SpS)  # number of input symbols

    # Buffer
    sigOut = np.zeros(N, dtype=prec)
    mse = np.zeros(N, dtype=prec)
    xbuf = sigIn[0:nTaps].astype(prec)  # past input samples

    nIter = 1
    k = 0
    while k < N:
        # Compute output
        sigOut[k] = np.dot(f, xbuf)

        # Reference for adaptation: training then decision-directed
        if k < nTrain:
            outRef = symbRef[k]
        else:
            indSymb = np.argmin(np.abs(sigOut[k] - constSymb))
            outRef = constSymb[indSymb]

        # Error
        ek = outRef - sigOut[k]
        mse[k] = np.abs(ek) ** 2

        if (trainingMode == "data-aided" and k < nTrain) or (
            trainingMode == "fulltime"
        ):
            # LMS update
            f += mu * ek * xbuf.conjugate()

        # Update FF buffer:
        xbuf = np.roll(xbuf, -SpS)
        firstSample = int(k * SpS + nTaps)
        lastSample = int(firstSample + SpS)

        # Fill the last SpS samples
        if lastSample < L:
            for i in range(SpS):
                xbuf[-SpS + i] = sigIn[firstSample + i]
        else:
            for i in range(SpS):
                xbuf[-SpS + i] = 0.0 + 0.0 * 1j

        if k == nTrain and nIter < preconvIters:
            k = 0  # restart pre-convergence
            nIter += 1
        else:
            k += 1

    return sigOut, f, mse


@njit(fastmath=True, cache=True)
def volterraCore(
    sigIn,
    symbRef,
    order=2,
    SpS=1,
    mu=0.0001,
    nTrain=1000,
    h1=None,
    h2=None,
    h3=None,
    prec=np.float32,
    constSymb=None,
    trainingMode="data-aided",
    preconvIters=1,
):
    r"""
    Run the Volterra equalizer for real-valued signals.

    Parameters
    ----------
    sigIn : np.array
        Input signal to be equalized.
    symbRef : np.array
        Desired (reference) signal.
    order : int
        Volterra series order (2 for quadratic, 3 for cubic)
    SpS : int
        Samples per symbol
    mu : float
        Step size
    nTrain : int
        Number of training symbols
    h1 : np.array
        Initial linear filter coefficients.
    h2 : np.array
        Initial quadratic filter coefficients.
    h3 : np.array
        Initial cubic filter coefficients.
    prec : data type
        Precision
    constSymb : np.array
        Constellation symbols
    trainingMode : str
        Operation mode ('data-aided', 'fulltime')
    preconvIters : int
        Number of pre-convergence iterations

    Returns
    -------
    sigOut : np.array
        Equalized output signal.
    h1 : np.array
        Final linear filter coefficients.
    h2 : np.array
        Final quadratic filter coefficients.
    h3 : np.array
        Final cubic filter coefficients.
    mse : np.array
        Squared error of each symbol.

    Notes
    -----
    The Volterra series describes nonlinear systems with memory. The output of the
    equalizer is the sum of a linear, a quadratic and (if `order` is 3) a cubic filter,

    .. math::
        y[k] = \sum_i h_1[i]\,x_i + \sum_{i,j} h_2[i,j]\,x_ix_j
        + \sum_{i,j,l} h_3[i,j,l]\,x_ix_jx_l, \tag{1}

    where :math:`x_i` are the received samples around the symbol :math:`k`. The coefficients
    are updated with the least mean squares (LMS) algorithm, with a smaller step size in the
    nonlinear terms,

    .. math::
        :nowrap:

        \begin{equation}
            \begin{aligned}
                h_1[i] &\leftarrow h_1[i] + \mu\,e[k]\,x_i, \\
                h_2[i,j] &\leftarrow h_2[i,j] + \frac{\mu}{2}e[k]\,x_ix_j, \\
                h_3[i,j,l] &\leftarrow h_3[i,j,l] + \frac{\mu}{7}e[k]\,x_ix_jx_l,
            \end{aligned} \tag{2}
        \end{equation}

    with the error :math:`e[k] = d[k] - y[k]`,
    where :math:`d[k]` is the reference: the symbol of `symbRef` in the first `nTrain` symbols
    and the constellation symbol closest to :math:`y[k]` in the remaining ones. The
    coefficients are adapted only during the training if `trainingMode` is 'data-aided', or
    over the whole sequence if it is 'fulltime'. The first `nTrain` symbols are processed
    `preconvIters` times.

    References
    ----------
    [1] P. S. R. Diniz, Adaptive Filtering: Algorithms and Practical Implementation. Springer US, 2012.
    """
    n1Taps = h1.shape[0]
    n2Taps = h2.shape[0]
    n3Taps = h3.shape[0]

    nTaps = np.max(np.array([n1Taps, n2Taps, n3Taps]))
    L = len(sigIn)  # number of input samples
    N = int((L - nTaps + nTaps % 2) // SpS)  # number of input symbols

    # initialize outputs
    sigOut = np.zeros(N, dtype=prec)
    mse = np.zeros(N, dtype=prec)

    t2 = int((n1Taps - n2Taps) // 2)
    t3 = int((n1Taps - n3Taps) // 2)

    # Buffer
    xbuf = sigIn[0:nTaps].astype(prec)  # past input samples

    nIter = 1
    k = 0
    while k < N:
        # Compute output
        linearPart = np.dot(h1, xbuf)
        quadraticPart = 0.0
        cubicPart = 0.0

        for i in range(n2Taps):
            for j in range(n2Taps):
                quadraticPart += h2[i, j] * xbuf[t2 + i] * xbuf[t2 + j]

        if order == 3:
            for i in range(n3Taps):
                for j in range(n3Taps):
                    for l in range(n3Taps):
                        cubicPart += (
                            h3[i, j, l] * xbuf[t3 + i] * xbuf[t3 + j] * xbuf[t3 + l]
                        )

        sigOut[k] = linearPart + quadraticPart + cubicPart

        # Reference for adaptation: training then decision-directed
        if k < nTrain:
            outRef = symbRef[k]
        else:
            indSymb = np.argmin(np.abs(sigOut[k] - constSymb))
            outRef = constSymb[indSymb]

        # Error
        ek = outRef - sigOut[k]
        mse[k] = ek**2

        if (trainingMode == "data-aided" and k < nTrain) or (
            trainingMode == "fulltime"
        ):

            # LMS updates

            # Update linear coefficients
            h1 += mu * ek * xbuf

            # Update quadratic coefficients
            for i in range(n2Taps):
                for j in range(n2Taps):
                    h2[i, j] += mu / 2 * ek * xbuf[t2 + i] * xbuf[t2 + j]

            # Update cubic coefficients
            if order == 3:
                for i in range(n3Taps):
                    for j in range(n3Taps):
                        for l in range(n3Taps):
                            h3[i, j, l] += (
                                mu / 7 * ek * xbuf[t3 + i] * xbuf[t3 + j] * xbuf[t3 + l]
                            )

        # Update FF buffer:
        xbuf = np.roll(xbuf, -SpS)
        firstSample = int(k * SpS + nTaps)
        lastSample = int(firstSample + SpS)

        # Fill the last SpS samples
        if lastSample < L:
            for i in range(SpS):
                xbuf[-SpS + i] = sigIn[firstSample + i]
        else:
            for i in range(SpS):
                xbuf[-SpS + i] = 0.0

        if k == nTrain and nIter < preconvIters:
            k = 0  # restart pre-convergence
            nIter += 1
        else:
            k += 1

    return sigOut, h1, h2, h3, mse
 
 
def coreAdaptEqBlockFD(
    sigIn,
    symbRef,
    SpS,
    H,
    H_,
    L,
    mu,
    lambdaRLS,
    nTaps,
    storeCoeff,
    runWL,
    alg,
    constSymb,
    prec,
    Nfft,
    px=None,
):
    r"""
    Run the adaptive equalizer block by block in the frequency domain.

    Parameters
    ----------
    sigIn : np.array
        Input signal array.
    symbRef : np.array
        Reference symbol sequence.
    SpS : int
        Samples per symbol.
    H : np.array
        Coefficient matrix.
    H_ : np.array
        Augmented coefficient matrix.
    L : int
        Length of the output.
    mu : float
        Step size parameter.
    lambdaRLS : float
        RLS forgetting factor.
    nTaps : int
        Number of taps.
    storeCoeff : bool
        Flag indicating whether to store coefficient matrices.
    runWL : bool
        Run widely-linear mode.
    alg : str
        Equalizer algorithm.
    constSymb : np.array
        Constellation symbols.
    prec : data type
        Precision of the computations.
    Nfft : int
        FFT size used for the overlap-and-save frequency-domain filtering.
        Must satisfy `Nfft >= nTaps`. A power of two is recommended for FFT
        efficiency. Larger `Nfft` amortizes the FFT cost over more valid
        output samples per block, at the cost of a longer coefficient
        "freeze" interval (see Notes).
    px : np.array, optional
        Probability mass function of the constellation symbols (uniform if None).

    Returns
    -------
    sigOut : np.array
        Equalized output array.
    H : np.array
        Coefficient matrix.
    H_ : np.array
        Augmented coefficient matrix.
    errSq : np.array
        Squared absolute error array.
    Hiter : np.array
        History of coefficient matrices.

    Notes
    -----
    With :math:`N` input and output modes, the output of the multiple-input multiple-output
    (MIMO) equalizer is

    .. math::
        y_m[k] = \sum_{n=1}^{N}\left(\mathbf{h}_{mn}^T\,\mathbf{x}_n[k]
        + \bar{\mathbf{h}}_{mn}^T\,\mathbf{x}_n^*[k]\right), \qquad
        \mathbf{x}_n[k] = \left[x_n[kS], \ldots, x_n[kS + N_t - 1]\right]^T, \tag{1}

    where :math:`S` is the number of samples per symbol (``SpS``) and :math:`N_t` is the
    number of coefficients (``nTaps``). The filters :math:`\bar{\mathbf{h}}_{mn}`, stored in
    ``H_``, are only used in the widely-linear mode. The filter :math:`\mathbf{h}_{mn}` is
    stored in the row :math:`m + nN` of ``H`` (with zero-based indexes).

    The result of Eq. (1) and the updates of the coefficients are the same as the ones of
    :func:`coreAdaptEqBlockTD` with blocks of ``(Nfft - nTaps + 1) // SpS`` symbols, but the
    calculations are performed with fast Fourier transforms (FFTs).

    **Filtering — overlap-and-save.** For a block starting at symbol index
    `bStart`, the algorithm reads a window of `Nfft` consecutive input
    samples starting at sample `bStart*SpS`, computes its `Nfft`-point
    circular convolution (via FFT) with each zero-padded, time-reversed row
    of the frozen coefficient matrix, and discards the first `nTaps - 1`
    samples of the result (corrupted by circular wrap-around, as usual in
    overlap-and-save). The rows are time-reversed (rather than used as-is)
    because, unlike a conventional causal finite impulse response (FIR) filter, this equalizer
    has no group delay: output symbol `ind` is formed from input samples `ind*SpS` up to
    `ind*SpS + nTaps - 1` (`coreAdaptEqBlockTD`'s `indIn = indTaps + ind*SpS`), i.e. it looks
    *forward* rather than backward in time.

    The remaining `Nvalid = Nfft - nTaps + 1` samples of the discarded-first
    result are exact, uncorrupted linear-convolution outputs at the full
    (un-decimated) sample rate; every `SpS`-th one of them is a valid
    equalizer output symbol. This yields `Lb = Nvalid // SpS` output symbols
    per block. Any leftover valid samples (when `Nvalid` is not a multiple of
    `SpS`) are simply discarded and transparently recomputed as part of the
    next block's window; consecutive windows overlap whenever `nTaps > SpS`,
    as expected in overlap-and-save.

    With `nModes` propagation modes, the MIMO filter is a set of `nModes^2`
    FIR filters, one per (input mode, output mode) pair: `H[m + N*nModes,
    :]` is the response from input mode `N` to output mode `m`. In the
    frequency domain this is nothing more than the classic MIMO channel
    equation evaluated bin by bin, `Y(f) = H(f) X(f)`: for every FFT bin f,
    a small `nModes x nModes` matrix `H(f)` multiplies the `nModes`-vector
    `X(f)`. This is computed for every bin at once with a single
    `np.einsum`, instead of a `nModes x nModes` nested Python loop.

    **Adaptation — FFT correlation theorem (only for the least mean squares (LMS) family).** The tap
    update of any LMS-type algorithm (`nlms`, `cma`, `dd-lms`, `rde`,
    `da-rde`) is, at its core, a cross-correlation between an "error-like"
    signal and the equalizer input, evaluated at lags `t = 0..nTaps-1`.
    The FFT correlation theorem lets that correlation be computed for all `nTaps`
    lags at once from two spectra instead of a `Lb x nTaps` time-domain sum:

    .. math::
        r_{ab}[t] = \sum_n a[n]\,b^*[n + t]
        = \left(\mathrm{IFFT}\left\{\mathrm{FFT}\{a\}^*\,\mathrm{FFT}\{b\}\right\}[t]\right)^*. \tag{2}

    Since the error only exists at the (sparsely spaced)
    symbol instants, it is first "upsampled" — zero-inserted between
    symbols — before taking its FFT; the input spectrum needed here is the
    very same `Xf` already computed for the filtering step above, so it is
    reused rather than recomputed. This reproduces `nlmsUpBlock`,
    `cmaUpBlock`, `ddlmsUpBlock`, `rdeUpBlock` and `dardeUpBlock`'s gradient
    exactly, without calling those functions (their body *is* the
    time-domain sum) or building `sigInBlock` at all for these algorithms.

    `rls` and `dd-rls` have no such shortcut: their state `Sd` (the inverse
    input-correlation matrix) is updated through a recursive
    matrix-inversion-lemma step that is inherently sequential and has no
    simple frequency-domain form, so these two algorithms still build
    `sigInBlock` and call the shared `rlsUpBlock`/`ddrlsUpBlock`, exactly as
    `coreAdaptEqBlockTD` does. `static` performs no adaptation at all.

    References
    ----------
    [1] J. J. Shynk, “Frequency-domain and multirate adaptive filtering”, IEEE Signal Processing Magazine, vol. 9, nº 1, p. 14–37, jan. 1992, doi: 10.1109/79.109205.

    [2] P. S. R. Diniz, Adaptive Filtering: Algorithms and Practical Implementation. Springer US, 2012.

    [3] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.
    """
    nModes = sigIn.shape[1]
    indTaps = np.arange(nTaps)
 
    errSq = np.zeros((nModes, L))
    sigIn = sigIn.astype(prec)
    H = H.astype(prec)
    H_ = H_.astype(prec)
 
    sigOut = np.zeros((L, nModes), dtype=prec)
 
    if storeCoeff:
        Hiter = np.zeros((nModes**2, nTaps, L), dtype=prec)
    else:
        Hiter = np.zeros((nModes**2, nTaps, 1), dtype=prec)
 
    # RLS inverse-correlation matrix, one nTaps x nTaps identity block per
    # input mode (see rlsUpBlock/ddrlsUpBlock); vectorized with np.tile
    # instead of a concatenation loop.
    Sd = np.tile(np.eye(nTaps, dtype=prec), (nModes, 1))
 
    # CMA / RDE targets: the Godard radius, and the set of constellation
    # amplitudes ("rings") used as decision radii.
    if px is None:
        pmf = np.ones(len(constSymb)) / len(constSymb)
    else:
        pmf = px.astype(np.float64) / np.sum(px)
    Rcma = (
        np.sum(pmf * np.abs(constSymb) ** 4) / np.sum(pmf * np.abs(constSymb) ** 2)
    ) * np.ones((1, nModes)).astype(prec)
    Rrde = np.unique(np.abs(constSymb)).astype(prec)
 
    if Nfft < nTaps:
        logg.error("Nfft must be >= nTaps for overlap-and-save filtering.")
        return None
 
    Nvalid = Nfft - nTaps + 1  # valid full-rate convolution samples per FFT block
    Lb = max(1, Nvalid // SpS)  # symbols per block, derived from Nfft
 
    nSampAvail = sigIn.shape[0]
    nBlocks = int(np.ceil(L / Lb))
 
    # H reshaped as (input mode, output mode, tap): H3[N, m, :] is the same
    # filter as H[m + N*nModes, :]. Because H is C-contiguous, this reshape
    # is a *view*: writing into H3 updates H in place, with no copy needed.
    H3 = H.reshape(nModes, nModes, nTaps)
    H3_ = H_.reshape(nModes, nModes, nTaps)
 
    for b in range(nBlocks):
        bStart = b * Lb
        bEnd = min(bStart + Lb, L)
        LbCur = bEnd - bStart
 
        # coefficients frozen at the start of the block
        Hb3 = H3.copy()
        Hb3_ = H3_.copy() if runWL else H3_
 
        globalStart = bStart * SpS
 
        # overlap-and-save window (zero-padded near the end of sigIn)
        xWin = np.zeros((Nfft, nModes), dtype=prec)
        nAvail = min(Nfft, max(0, nSampAvail - globalStart))
        if nAvail > 0:
            xWin[:nAvail, :] = sigIn[globalStart : globalStart + nAvail, :]
 
        
        # MIMO overlap-and-save via a single batched FFT        
        # Spectrum of every input mode, computed in one call (each column of
        # xWin is transformed independently): Xf[N, :] = FFT{x_N}.
        Xf = fft(xWin, Nfft, axis=0).T  # (nModes, Nfft)
 
        # Time-reversed, zero-padded impulse responses of every (N, m) pair,
        # transformed in one call: Hf[N, m, :] = FFT{h_{N->m}[::-1]}.
        HbPadded = np.zeros((nModes, nModes, Nfft), dtype=prec)
        HbPadded[:, :, :nTaps] = Hb3[:, :, ::-1]
        Hf = fft(HbPadded, Nfft, axis=-1)  # (N, m, Nfft)
 
        # MIMO channel equation, bin by bin: Y(f) = H(f) X(f). "Nmf,Nf->mf"
        # contracts over the input-mode axis N, leaving one spectrum per
        # output mode m — the frequency-domain equivalent of the `for N: ...
        # outEq += H[...] @ inEq` accumulation in the time-domain core.
        Yf = np.einsum("Nmf,Nf->mf", Hf, Xf)  # (nModes, Nfft)
 
        if runWL:
            XfConj = fft(xWin.conjugate(), Nfft, axis=0).T
            HbPadded_ = np.zeros((nModes, nModes, Nfft), dtype=prec)
            HbPadded_[:, :, :nTaps] = Hb3_[:, :, ::-1]
            Hf_ = fft(HbPadded_, Nfft, axis=-1)
            Yf = Yf + np.einsum("Nmf,Nf->mf", Hf_, XfConj)
 
        y = ifft(Yf, axis=-1).astype(prec)  # (nModes, Nfft)
        validVals = y[:, nTaps - 1 : nTaps - 1 + Nvalid]  # discard corrupted head
 
        # Decimate every SpS-th (full-rate) sample to recover the symbol-rate
        # equalizer output, for every mode at once.
        outBlock = validVals[:, : LbCur * SpS : SpS].T.copy()  # (LbCur, nModes)
 
        sigOut[bStart:bEnd, :] = outBlock
 
        symbRefBlock = symbRef[bStart:bEnd, :]
 
        # Coefficient updates
        if alg in ("nlms", "cma", "dd-lms", "rde", "da-rde"):
            # error-like quantity, decimated rate — matches exactly what
            # each *UpBlock computes before correlating it with the input
            if alg == "nlms":
                err = symbRefBlock - outBlock  # (LbCur, nModes)
                eLike = err
            elif alg == "dd-lms":
                decided = constSymb[_nearestNeighborIndex(outBlock, constSymb)]
                err = decided - outBlock
                eLike = err
            elif alg == "cma":
                err = (Rcma - np.abs(outBlock) ** 2).astype(prec)
                eLike = err * outBlock
            elif alg == "rde":
                decidedR = Rrde[_nearestNeighborIndex(np.abs(outBlock), Rrde)]
                err = (decidedR**2 - np.abs(outBlock) ** 2).astype(prec)
                eLike = err * outBlock
            elif alg == "da-rde":
                decidedR = np.abs(symbRefBlock).astype(prec)
                err = (decidedR**2 - np.abs(outBlock) ** 2).astype(prec)
                eLike = err * outBlock
 
            # "Upsample" eLike back to the full sample rate (zeros between
            # symbol instants) so it can be correlated, via FFT, with the
            # full-rate input spectrum Xf.
            E = np.zeros((nModes, Nfft), dtype=prec)
            E[:, : LbCur * SpS : SpS] = eLike.T
            Ef = fft(E, Nfft, axis=-1)  # (m, Nfft)
 
            if alg == "nlms":
                # NLMS normalizes each symbol's contribution by the input
                # energy in its own tap window; that window depends on the
                # input mode N, so (unlike the other algorithms) the
                # normalized error can't be shared across N. A sliding-window
                # sum of |x|^2 via cumsum avoids rebuilding sigInBlock.
                power = np.abs(xWin) ** 2  # (Nfft, nModes)
                cumPower = np.vstack([np.zeros(nModes), np.cumsum(power, axis=0, dtype=np.float64)])
                k = np.arange(LbCur)
                normPerSample = cumPower[k * SpS + nTaps, :] - cumPower[k * SpS, :]
                # (LbCur, nModes) -> one norm curve per input mode N

                # no input energy (up to the cumsum rounding errors): null update
                minNorm = 1e-9 * cumPower[-1, :]
                normPerSample = np.where(normPerSample > minNorm, normPerSample, np.inf)
 
                for N in range(nModes):
                    En = np.zeros((nModes, Nfft), dtype=prec)
                    En[:, : LbCur * SpS : SpS] = (eLike / normPerSample[:, N : N + 1]).T
                    Efn = fft(En, Nfft, axis=-1)
 
                    grad = np.conj(ifft(np.conj(Efn) * Xf[N], axis=-1))[:, :nTaps]
                    H3[N, :, :] += mu * grad
                    if runWL:
                        Efn_conj = fft(np.conj(En), Nfft, axis=-1)
                        gradWL = ifft(np.conj(Efn_conj) * Xf[N], axis=-1)[:, :nTaps]
                        H3_[N, :, :] += mu * gradWL
            else:
                # eLike (and therefore its spectrum Ef) does not depend on
                # the input mode N here, so the correlation with every Xf[N]
                # is a single broadcasted FFT/IFFT pair for the whole
                # (N, m) grid at once — no loop at all.
                term = np.conj(Ef)[None, :, :] * Xf[:, None, :]  # (N, m, Nfft)
                grad = np.conj(ifft(term, axis=-1))[:, :, :nTaps]
                H3 += mu * grad
                if runWL:
                    EfConj = fft(np.conj(E), Nfft, axis=-1)
                    termWL = np.conj(EfConj)[None, :, :] * Xf[:, None, :]
                    gradWL = ifft(termWL, axis=-1)[:, :, :nTaps]
                    H3_ += mu * gradWL
 
            errBlock = (np.abs(err) ** 2).T
 
        elif alg in ("rls", "dd-rls"):
            # no simple frequency-domain equivalent (see Notes): Sd is a
            # time-domain object, so this still calls the shared functions
            indInBlock = (bStart + np.arange(LbCur))[:, None] * SpS + indTaps[None, :]
            sigInBlock = sigIn[indInBlock, :]  # (LbCur, nTaps, nModes)
 
            if alg == "rls":
                H, Sd, errBlock = rlsUpBlock(
                    sigInBlock, symbRefBlock, outBlock, lambdaRLS, H, Sd, nModes, prec
                )
            else:
                H, Sd, errBlock = ddrlsUpBlock(
                    sigInBlock, constSymb, outBlock, lambdaRLS, H, Sd, nModes, prec
                )
            # rlsUpBlock/ddrlsUpBlock mutate H in place and return that same
            # object, so H3 (a view created before the block loop) already
            # reflects the update; no explicit refresh is needed here.
 
        elif alg == "static":
            prevErr = errSq[:, bStart - 1] if bStart > 0 else np.zeros(nModes)
            errBlock = np.tile(prevErr[:, None], (1, LbCur))
 
        else:
            logg.error(
                "Equalization algorithm not specified (or incorrectly specified)."
            )
            return None
 
        errSq[:, bStart:bEnd] = errBlock
 
        if storeCoeff:
            Hiter[:, :, bStart:bEnd] = H[:, :, None]
        else:
            Hiter[:, :, 0] = H
 
    return sigOut, H, H_, errSq, Hiter


def _nearestNeighborIndex(values, alphabet):
    """
    Slicer function for nearest-neighbor quantization of `values` to the
    constellation `alphabet`. Returns an array of the same shape as `values`
    containing the indices of the nearest constellation points in `alphabet`

    Parameters
    ----------
    values : np.array
        Input values to be quantized.
    alphabet : np.array
        Constellation points to which `values` will be quantized.
        Must be 1-D.
    
    Returns
    -------
    np.array
        Indices of the nearest constellation points in `alphabet` for each
        element in `values`.
    """
    dist = np.abs(values[..., None] - alphabet[(None,) * values.ndim + (slice(None),)])
    return np.argmin(dist, axis=-1)


def _standardizePower(power):
    """
    Standardize the instantaneous power of each mode to zero mean and unit variance.

    Parameters
    ----------
    power : np.array
        Instantaneous power of the sequences, one mode per column.

    Returns
    -------
    np.array
        Standardized power of each mode. It is zero for sequences of constant modulus, which
        carry no information in the power.
    """
    power = power - np.mean(power, axis=0)
    std = np.sqrt(np.mean(power**2, axis=0))

    return power * np.where(std > 1e-3, 1 / (std + 1e-12), 0)


def _matchModes(sigIn, symbRef, SpS, nTaps):
    """
    Match input modes and reference sequences by means of their power correlation.

    Parameters
    ----------
    sigIn : np.array
        Input signal, padded such that the filter window of the k-th symbol starts at k*SpS.
    symbRef : np.array
        Reference symbol sequence.
    SpS : int
        Samples per symbol.
    nTaps : int
        Number of filter taps.

    Returns
    -------
    outMode : np.array
        Reference (output) mode associated with each input mode.
    """
    nModes = sigIn.shape[1]
    identity = np.arange(nModes)
    L = min(symbRef.shape[0], (sigIn.shape[0] - nTaps) // SpS + 1)
    if nModes == 1 or L < 2:
        return identity

    ref = _standardizePower(np.abs(symbRef[:L, :]).astype(np.float64) ** 2)
    corr = np.zeros((nModes, nModes))  # (input mode, reference mode)
    # the power is calculated only once, since all the delays use the same samples
    scale = np.sqrt(np.mean(np.abs(sigIn) ** 2))
    power = np.abs(sigIn[: L * SpS + nTaps, :] / (scale + 1e-30)).astype(np.float64) ** 2
    for t in range(nTaps):
        x = _standardizePower(power[t : t + L * SpS : SpS, :][:L])
        corr = np.maximum(corr, np.abs(x.T @ ref) / L)

    _, outMode = linear_sum_assignment(corr, maximize=True)

    # keep the direct association unless there is clear evidence for a permutation
    gain = corr[identity, outMode].sum() - corr[identity, identity].sum()
    return outMode if gain > 6 / np.sqrt(L) else identity
