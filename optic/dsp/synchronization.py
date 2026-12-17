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
    compensateIQSkew,
    decimate,
    firFilter,
    pnorm,
    pulseShape,
    resample,
    symbolSync,
    upsample,
)
from optic.dsp.estimation import estimateIQSkewRef
from optic.utils import parameters


def syncDataSequences(rx, tx, param):
    """
    Synchronize data sequences with a given reference sequence.

    Parameters
    ----------
    rx : np.array
        Received signal.
    tx : np.array
        Reference signal (or symbols).
    param : optic.utils.parameters object, optional
        Parameters of the synchronization process.

        - param.SpS : samples per symbol of the received signal. [default: 1]
        - param.reference : type of reference used for synchronization ('signal','symbols') [default: 'signal']
        - param.syncMode : use either the real part or the amplitude of the signal to syncronize [detault: 'amp']
        - param.pulseType : type of pulse shaping filter. [default: 'rrc']
        - param.rollOff : rolloff of RRC filter. [default: 0.01]
        - param.nFilterTaps : number of filter coefficients. [default: 1024]
        - param.constType : type of constellation [Default: 'pam']
        - param.M : modulation order. [default: 4]
        - param.deskewIQ : estimate and compensate the time skew between the Q and I components of each received mode before synchronization (I is taken as reference). [default: False]

    Returns
    -------
    tx_ : np.array
        Synchronized transmitted signal.
    symb : np.array
        Detected transmitted symbols.
    rx_ : np.array
        Only if param.deskewIQ is True: received signal with the IQ skew of each mode
        compensated, to which `tx_` and `symb` are synchronized. The first and/or last
        samples, for which the skew-compensated Q component is not available, are
        discarded (in multiples of SpS, so that the sampling phase is preserved).
    skew : np.array
        Only if param.deskewIQ is True: estimated delay of the Q component with
        respect to the I component of each received mode, in samples (positive: Q
        lags I). Divide by the sampling frequency to obtain the skew in seconds.

    Notes
    -----
        - Signals rx and tx must have the same number of columns (modes).

        - If param.reference is set to 'signal', rx and tx should be sampled at the same rate.

        - A time skew between the I and Q components of the received signal (e.g.,
          caused by the acquisition of the I and Q channels by an oscilloscope)
          changes the amplitude of the received samples, so that the amplitude-based
          synchronization fails for skews of a fraction of a symbol period or more.
          With param.deskewIQ set to True, the skew of each mode is first estimated
          with :func:`optic.dsp.estimation.estimateIQSkewRef`, which uses the
          instantaneous power of the reference and is insensitive to frequency offset,
          phase noise and polarization rotation, and is then compensated with
          :func:`optic.dsp.core.compensateIQSkew`. Skews of any size are supported,
          with sub-sample precision for SpS >= 2.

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
    else:
        logg.warning(
            "Reference type is set to 'signal'. rx and tx should be sampled at the same rate."
        )
    if deskewIQ:
        # estimate and compensate the IQ skew of each received mode (I as reference)
        paramSkew = parameters()
        paramSkew.SpS = SpS
        paramSkew.rollOff = rollOff
        if reference == "symbols":
            # use the (periodic) pulse-shaped waveform as reference, whose
            # instantaneous power varies for any modulation format
            P = tx.shape[0]
            txRef = firFilter(pulse, np.tile(tx, (3, 1)))[P : 2 * P, :]
        else:
            txRef = tx
        skew = estimateIQSkewRef(rx, txRef, paramSkew)
        rx = compensateIQSkew(rx, skew)

        # discard the samples for which the compensated Q component is not available
        # (multiples of SpS, to preserve the sampling phase and the number of samples per symbol)
        nStart = SpS * int(np.ceil(max(0.0, -np.min(skew)) / SpS))
        nEnd = SpS * int(np.ceil(max(0.0, np.max(skew)) / SpS))
        rx = rx[nStart : rx.shape[0] - nEnd, :]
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
    tx_ = symbolSync(rx, tx_, 1, mode=syncMode)
    tx_ = tx_[0 : rx.shape[0] - padL, :]

    if reference == "symbols":
        nSymb = int(np.ceil(tx_.shape[0] // SpS) + 1)
        symb = np.zeros((nSymb, tx_.shape[1]), dtype=rx.dtype)

        for ind in range(tx_.shape[1]):
            outSymb = tx_[tx_[:, ind] != 0, ind]
            symb[0 : len(outSymb), ind] = pnorm(outSymb)  # extract transmitted symbols

        # generate waveform from synchronized symbols
        tx_ = firFilter(pulse, tx_)
        tx_ = pnorm(tx_)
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
