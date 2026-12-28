"""
===================================================================
Signal synchronization functions (:mod:`optic.dsp.synchronization`)
===================================================================

.. autosummary::
   :toctree: generated/

   syncDataSequences      -- Synchronize received and transmitted data sequences.
"""

"""Functions for synchronization."""
import logging as logg

import numpy as np

from optic.comm.modulation import detector, grayMapping
from optic.dsp.core import (
    _applySymbolSync,
    _symbolSyncParams,
    compensateIQSkew,
    decimate,
    firFilter,
    pnorm,
    pulseShape,
    resample,
    upsample,
)
from optic.dsp.estimation import estimateIQSkewRef
from optic.utils import parameters


def syncDataSequences(rx, tx, param):
    r"""
    Synchronize data sequences with a given reference sequence.

    Parameters
    ----------
    rx : np.array
        Received signal.
    tx : np.array
        Reference signal (or symbols).
    param : optic.utils.parameters object
        Parameters of the synchronization process.

        - param.SpS : samples per symbol of the received signal. [default: 1]
        - param.reference : type of reference used for synchronization ('signal','symbols') [default: 'signal']
        - param.syncMode : use either the real part or the amplitude of the signal to synchronize [default: 'amp']
        - param.pulseType : type of pulse shaping filter. [default: 'rrc']
        - param.rollOff : rolloff of RRC filter. [default: 0.01]
        - param.nFilterTaps : number of filter coefficients. [default: 1024]
        - param.constType : type of constellation [default: 'pam']
        - param.M : modulation order. [default: 4]
        - param.deskewIQ : estimate and compensate the time skew between the Q and I components of each received mode before synchronization (I is taken as reference). [default: False]
        - param.maxSkew : maximum absolute IQ skew searched when param.deskewIQ is True, in samples. If None, skews up to half the length of the transmitted sequence are accepted. [default: None]

    Returns
    -------
    tx_ : np.array
        Synchronized transmitted signal.
    symb : np.array
        Detected transmitted symbols.
    rx_ : np.array
        Only if param.deskewIQ is True: received signal with the IQ skew of each mode
        compensated (I is kept as reference), to which `tx_` and `symb` are
        synchronized. It has the same shape (and dtype) as `rx`. In the last (or
        first, for negative skews) ``ceil(abs(skew))`` samples of each mode, the
        skew-compensated Q component is not available and is set to zero.
    skew : np.array
        Only if param.deskewIQ is True: estimated delay of the Q component with
        respect to the I component of each received mode, in samples (positive: Q
        lags I). Divide by the sampling frequency to obtain the skew in seconds.

    Notes
    -----
    The transmitted sequence is repeated to match the length of the received signal, and its
    circular delay with respect to each received mode :math:`r_n` is estimated from the peak
    of the cross-correlation,

    .. math::
        \left(\hat{m}_n, \hat{\tau}_n\right) = \arg\max_{m,\tau}\left|\sum_k
        f(x_m[k + \tau])\,f(r_n[k])\right|, \tag{1}

    where :math:`x_m` is the transmitted signal of the mode :math:`m` and :math:`f(\cdot)` is its
    amplitude without the mean value or its real part, according to `syncMode` (see
    :func:`optic.dsp.core.symbolSync`). If `reference` is 'symbols', :math:`x_m` is obtained from
    the transmitted symbols with the pulse shaping filter defined in `param`.

    - Signals rx and tx must have the same number of columns (modes).

    - If param.reference is set to 'signal', rx and tx should be sampled at the same rate.

    - A time skew between the I and Q components of the received signal (e.g.,
      caused by the acquisition of the I and Q channels by an oscilloscope)
      changes the amplitude of the received samples, so that the amplitude-based
      synchronization fails for skews of a fraction of a symbol period or more.
      With param.deskewIQ set to True, the skew of each mode is first estimated
      with :func:`optic.dsp.estimation.estimateIQSkewRef`, which uses the
      instantaneous power of the reference and is insensitive to frequency offset,
      phase noise, polarization rotation and conjugation of the received modes, and is then compensated with
      :func:`optic.dsp.core.compensateIQSkew`. Skews of any size are supported,
      with sub-sample precision for two or more samples per symbol.
    """
    SpS = getattr(param, "SpS", 1)
    reference = getattr(param, "reference", "signal")
    syncMode = getattr(param, "syncMode", "amp")
    pulseType = getattr(param, "pulseType", "rrc")
    rollOff = getattr(param, "rollOff", 0.01)
    nFilterTaps = getattr(param, "nFilterTaps", 1024)
    constType = getattr(param, "constType", "pam")
    M = getattr(param, "M", 4)
    deskewIQ = getattr(param, "deskewIQ", False)

    # generate pulse shaping filter
    paramPS = parameters()
    paramPS.pulseType = pulseType
    paramPS.SpS = SpS
    paramPS.rollOff = rollOff
    paramPS.nFilterTaps = nFilterTaps
    pulse = pulseShape(paramPS)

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

    if reference == "symbols":
        # Upsample transmitted signal
        tx = upsample(tx, SpS)
        # periodic pulse-shaped waveform of the transmitted sequence, whose
        # instantaneous power varies for any modulation format and is used as
        # reference for synchronization and skew estimation
        P = tx.shape[0]
        txWave = firFilter(pulse, np.tile(tx, (3, 1)))[P : 2 * P, :]
    else:
        logg.warning(
            "Reference type is set to 'signal'. rx and tx should be sampled at the same rate."
        )
    if deskewIQ:
        # estimate and compensate the IQ skew of each received mode (I as reference)
        paramSkew = parameters()
        paramSkew.SpS = SpS
        paramSkew.rollOff = rollOff
        paramSkew.maxSkew = getattr(param, "maxSkew", None)
        txRef = txWave if reference == "symbols" else tx
        skew = estimateIQSkewRef(rx, txRef, paramSkew)
        # same shape and dtype as the input; the Q samples that are not available
        # at the edges (about |skew| samples) are filled with zeros
        rx = compensateIQSkew(rx, skew).astype(rx.dtype, copy=False)
        rxDeskew = rx.copy()

    # find repetitions of the transmitted signal to match length of received signal"
    repeats = np.ceil(rx.shape[0] / tx.shape[0])
    tx_ = np.tile(tx, (int(repeats), 1))

    # calculate required padding
    padL = tx_.shape[0] - rx.shape[0]

    if padL > 0:
        # pad received signal
        rx = np.pad(rx, ((0, padL), (0, 0)))

    # synchronize signals
    guard = int(np.ceil(2 * SpS))  # two symbol periods, in samples
    if reference == "symbols":
        # estimate the synchronization with the pulse-shaped waveform (correlating
        # with the upsampled symbols is ambiguous by one sample), and apply the same
        # operations to the upsampled symbols and to the waveform
        txWave_ = np.tile(txWave, (int(repeats), 1))
        syncOps = _symbolSyncParams(rx, txWave_, mode=syncMode, guard=guard)
        tx_ = _applySymbolSync(tx_, *syncOps)[0 : rx.shape[0] - padL, :]
        txWave_ = _applySymbolSync(txWave_, *syncOps)[0 : rx.shape[0] - padL, :]
    else:
        syncOps = _symbolSyncParams(rx, tx_, mode=syncMode, guard=guard)
        tx_ = _applySymbolSync(tx_, *syncOps)[0 : rx.shape[0] - padL, :]

    if reference == "symbols":
        nSymb = int(np.ceil(tx_.shape[0] // SpS) + 1)
        symb = np.zeros((nSymb, tx_.shape[1]), dtype=rx.dtype)

        for ind in range(tx_.shape[1]):
            outSymb = tx_[tx_[:, ind] != 0, ind]
            symb[0 : len(outSymb), ind] = pnorm(outSymb)  # extract transmitted symbols

        # synchronized transmitted waveform
        tx_ = pnorm(txWave_)
    elif reference == "signal":
        # resample to 41 samples per symbol
        paramRes = parameters()
        paramRes.inFs = SpS  # samples per symbol before resampling
        paramRes.outFs = 41  # samples per symbol after resampling
        x = resample(tx_, paramRes)

        # decimate to symbol rate
        paramDec = parameters()
        paramDec.SpSin = paramRes.outFs
        paramDec.SpSout = 1
        nSymb = np.floor(x.shape[0] // paramDec.SpSin)
        symb = decimate(x[0 : int(nSymb * paramDec.SpSin), :], paramDec)

        # detect symbols
        constSymb = grayMapping(M, constType)
        constSymb = pnorm(constSymb)
        shap = np.shape(symb)
        symb = symb.flatten()
        symb = detector(pnorm(symb), 0.0001, constSymb, rule="ML")[0]
        symb = symb.reshape(shap)
        symb = pnorm(symb)

    if input1D:
        tx_ = tx_.flatten()

    if deskewIQ:
        if input1D:
            rxDeskew = rxDeskew.flatten()
        return tx_, symb, rxDeskew, skew

    return tx_, symb
