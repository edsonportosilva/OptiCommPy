"""
==============================================================
Advanced models for optical receivers (:mod:`optic.models.rx`)
==============================================================

.. autosummary::
   :toctree: generated/

   coherentWDMRx        -- Coherent receiver (optical front-end + DSP + metrics) for a channel of a WDM signal.
   coherentRxParameters -- Default parameters of the coherent receiver.
"""

import logging as logg

import numpy as np
from scipy.fft import fft, ifft
from scipy.optimize import linear_sum_assignment

from optic.comm.metrics import calcEVM, fastBERcalc, monteCarloGMI, monteCarloMI
from optic.comm.modulation import grayMapping
from optic.dsp.carrierRecovery import cpr
from optic.dsp.core import decimate, pnorm, pulseShape
from optic.dsp.equalization import edc, mimoAdaptEqualizer
from optic.models.devices import basicLaserModel, pdmCoherentReceiver
from optic.plot import pconst
from optic.utils import parameters, setDefaults

try:
    from optic.dsp.coreGPU import checkGPU

    if checkGPU():
        from optic.dsp.coreGPU import firFilter
    else:
        from optic.dsp.core import firFilter
except ImportError:
    from optic.dsp.core import firFilter

# parameter groups, one for each block of the receiver
RX_GROUPS = ("LO", "FE", "PD", "MF", "EDC", "EQ", "CPR")

# constellations that can be plotted by the receiver
RX_PLOTS = ("FE", "MF", "EDC", "EQ", "CPR")

# longest filters for which the time-domain equalizer is faster than the one with FFTs
MAX_TAPS_TD = 64


def coherentRxParameters(paramTx=None, paramCh=None, **kwargs):
    r"""
    Get the parameters of the coherent receiver, filled with default values.

    Parameters
    ----------
    paramTx : optic.utils.parameters object, optional
        Parameters of the transmitter, as returned by
        :func:`optic.models.tx.simpleWDMTx`. The parameters of the signal (modulation
        format, symbol rate, pulse shape, WDM grid, etc.) are taken from this object.
    paramCh : optic.utils.parameters object, optional
        Parameters of the optical channel, from which the accumulated chromatic
        dispersion (`Ltotal` and `D`) is taken.
    **kwargs
        Values that replace the default ones. The general parameters are passed
        directly, e.g. ``chIndex=2``, and the ones of each block as a dictionary or
        parameters object, e.g. ``EQ={"nTaps": 51}, CPR={"N": 75}``.

    Returns
    -------
    param : optic.utils.parameters object
        Parameters of the receiver (see Notes).

    Notes
    -----
    The general parameters describe the signal and the simulation. Their default values
    are used if they are not found in `paramTx`, `paramCh` or `kwargs`:

        - param.M : modulation order [default: 16].
        - param.constType : constellation type [default: 'qam'].
        - param.shapingFactor : shaping factor of the symbols [default: 0].
        - param.pmf : probabilities of the symbols [default: given by shapingFactor].
        - param.Rs : symbol rate [baud][default: 32e9].
        - param.SpS : samples per symbol of the optical signal [default: 16].
        - param.pulseType : pulse shape ['nrz', 'rrc'][default: 'rrc'].
        - param.nFilterTaps : number of coefficients of the pulse shaping filter [default: 1024].
        - param.pulseRollOff : rolloff of the rrc filter [default: 0.01].
        - param.Fc : central frequency of the WDM spectrum [Hz][default: 193.1e12 Hz].
        - param.wdmFreqGrid : frequencies of the WDM channels, relative to Fc [Hz][default: [0]].
        - param.chIndex : index of the channel to be demodulated [default: central channel].
        - param.Ltotal : fiber length used to compensate the dispersion [km][default: 0 km].
        - param.D : chromatic dispersion parameter [ps/nm/km][default: 16 ps/nm/km].
        - param.SpSdsp : samples per symbol of the DSP after the matched filter [default: 2].
        - param.discard : symbols discarded at each end to calculate the metrics [default: 5% of the sequence].
        - param.seed : seed of the random number generators [default: None].
        - param.plots : constellations to be plotted, either a bool or a list with any of 'FE', 'MF', 'EDC', 'EQ' and 'CPR' [default: False].

    The parameters of each block are stored in their own groups, with the names used by
    the function that implements the block. Any other parameter of the function can be
    added to its group:

        - param.LO : laser of the local oscillator (:func:`optic.models.devices.basicLaserModel`)
          [default: P = 10 dBm, lw = 100e3 Hz, RIN_var = 0]. In addition, `freqOffset` is
          the frequency offset with respect to the channel [default: 0 Hz].
        - param.FE : optical front-end (:func:`optic.models.devices.pdmCoherentReceiver`)
          [default: no impairments].
        - param.PD : photodiodes (:func:`optic.models.devices.photodiode`)
          [default: ideal = True, B = Rs].
        - param.MF : matched filter (:func:`optic.dsp.core.pulseShape`)
          [default: pulse shape of the transmitter].
        - param.EDC : chromatic dispersion compensation (:func:`optic.dsp.equalization.edc`)
          [default: L = Ltotal, D = D].
        - param.EQ : adaptive equalizer (:func:`optic.dsp.equalization.mimoAdaptEqualizer`)
          [default: nTaps = 35, numIter = 5, alg = ['cma', 'cma'] for PSK and QPSK or
          ['da-rde', 'rde'] for the other formats, mu = [1e-3, 3e-4]]. If `L` is not given, the last
          algorithm runs over 80% of the symbols. If `domain` is not given, filters with up to 64
          coefficients are applied in the time domain, which is faster, with blocks of
          (Nfft - nTaps + 1)//SpS symbols. The equalizer in the frequency domain uses the same
          blocks, so that the results are the same, except for rounding errors.
        - param.CPR : frequency and phase recovery (:func:`optic.dsp.carrierRecovery.cpr`)
          [default: alg = 'bps', N = 75, B = 64].

    The blocks EDC, EQ and CPR are bypassed with ``param.<block>.enable = False``.

    Examples
    --------
    >>> param = coherentRxParameters(paramTx, paramCh, EQ={"nTaps": 51})
    >>> param.LO.freqOffset = 150e6
    >>> results = coherentWDMRx(sigWDM, symbTx, param)
    """
    param = parameters()
    for source, names in (
        (
            paramTx,
            "M constType shapingFactor pmf Rs SpS pulseType nFilterTaps pulseRollOff Fc wdmFreqGrid",
        ),
        (paramCh, "Ltotal D"),
    ):
        for name in names.split():
            if hasattr(source, name):
                setattr(param, name, getattr(source, name))

    for name, value in kwargs.items():
        if name in RX_GROUPS and isinstance(value, dict):
            group = parameters()
            group.__dict__.update(value)
            value = group
        setattr(param, name, value)

    return _completeParameters(param)


def _completeParameters(param):
    """
    Add the missing parameters of the coherent receiver, with their default values.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters defined by the user, which are not modified.

    Returns
    -------
    optic.utils.parameters object
        Complete set of parameters. The values given by the user always prevail.
    """
    param = param.copy()

    setDefaults(
        param,
        M=16,
        constType="qam",
        shapingFactor=0,
        Rs=32e9,
        SpS=16,
        pulseType="rrc",
        nFilterTaps=1024,
        pulseRollOff=0.01,
        Fc=193.1e12,
        wdmFreqGrid=np.zeros(1),
        Ltotal=0,
        D=16,
        SpSdsp=2,
        discard=None,
        seed=None,
        plots=False,
    )
    setDefaults(param, chIndex=len(param.wdmFreqGrid) // 2)

    if not hasattr(param, "pmf"):
        constSymb = grayMapping(param.M, param.constType)
        pmf = np.exp(-param.shapingFactor * np.abs(constSymb) ** 2)
        param.pmf = pmf / np.sum(pmf)
    param.pmf = np.asarray(param.pmf, dtype=np.float64)

    for name in RX_GROUPS:
        setDefaults(param, **{name: parameters()})

    Fs = param.Rs * param.SpS
    constantModulus = param.constType == "psk" or param.M == 4

    setDefaults(param.LO, P=10, lw=100e3, RIN_var=0, freqOffset=0, Fs=Fs)
    setDefaults(param.FE, Fs=Fs)
    setDefaults(param.PD, ideal=True, B=param.Rs, Fs=Fs)

    if param.seed is not None:
        setDefaults(param.LO, seed=param.seed)
        setDefaults(param.PD, seed=param.seed + 1000)

    setDefaults(
        param.MF,
        pulseType=param.pulseType,
        nFilterTaps=param.nFilterTaps,
        rollOff=param.pulseRollOff,
        SpS=param.SpS,
    )
    setDefaults(
        param.EDC,
        enable=True,
        L=param.Ltotal,
        D=param.D,
        Fc=param.Fc,
        Rs=param.Rs,
        Fs=param.SpSdsp * param.Rs,
    )
    setDefaults(
        param.EQ,
        enable=True,
        alg=["cma", "cma"] if constantModulus else ["da-rde", "rde"],
        nTaps=35,
        numIter=5,
        SpS=param.SpSdsp,
        M=param.M,
        constType=param.constType,
        shapingFactor=param.shapingFactor,
        prgsBar=False,
    )
    if isinstance(param.EQ.alg, str):
        param.EQ.alg = [param.EQ.alg]
    setDefaults(
        param.EQ,
        mu=[1e-3] * (len(param.EQ.alg) - 1) + [3e-4],
        Nfft=max(128, 2 ** int(np.ceil(np.log2(2 * param.EQ.nTaps)))),
    )

    if not hasattr(param.EQ, "domain"):
        if param.EQ.nTaps <= MAX_TAPS_TD:
            # same blocks of the equalizer in the frequency domain
            blockSize = (param.EQ.Nfft - param.EQ.nTaps + 1) // param.EQ.SpS
            setDefaults(param.EQ, domain="time", blockSize=max(1, blockSize))
        else:
            param.EQ.domain = "freq"

    setDefaults(
        param.CPR,
        enable=True,
        alg="bps",
        N=75,
        B=64,
        M=param.M,
        constType=param.constType,
        shapingFactor=param.shapingFactor,
        Ts=1 / param.Rs,
    )

    return param


def _stageLengths(nSymbols, nStages):
    """
    Split a sequence between the training stages of the adaptive equalizer.

    Parameters
    ----------
    nSymbols : int
        Length of the sequence.
    nStages : int
        Number of stages.

    Returns
    -------
    list of int
        Number of symbols of each stage. The last one has 80% of the sequence.
    """
    if nStages == 1:
        return [nSymbols]

    length = int(0.2 * nSymbols) // (nStages - 1)

    return [length] * (nStages - 1) + [nSymbols - length * (nStages - 1)]


def _matchSequences(sigRx, symbTx):
    """
    Find the transmitted sequence and the delay that match each received sequence.

    Parameters
    ----------
    sigRx : np.array
        Received sequences at one sample per symbol, with shape (nSymbols, nModes).
    symbTx : np.array
        Transmitted sequences, with the same shape.

    Returns
    -------
    modes : np.array
        Index of the transmitted sequence assigned to each received one. Each one is
        assigned only once.
    delays : np.array
        Circular delay of each received sequence, in symbols.
    peaks : np.array
        Complex peaks of the circular cross-correlations, with shape (nModes, nModes),
        where the rows correspond to the received sequences.
    """
    # the sequences are the rows, so that the FFTs access contiguous samples
    specRx = fft((sigRx - np.mean(sigRx, axis=0)).T, workers=4)
    specTx = fft((symbTx - np.mean(symbTx, axis=0)).T, workers=4)

    corr = ifft(specRx[:, None] * specTx[None].conj(), workers=4, overwrite_x=True)
    delays = np.argmax(np.abs(corr), axis=-1)
    peaks = np.take_along_axis(corr, delays[..., None], axis=-1)[..., 0]

    rows, modes = linear_sum_assignment(-np.abs(peaks))

    return modes, delays[rows, modes], peaks


def _trainingSymbols(sigRx, symbTx):
    """
    Synchronize the transmitted symbols with the signal at the input of the equalizer.

    Parameters
    ----------
    sigRx : np.array
        Received signal at one sample per symbol, with shape (nSymbols, nModes). The
        samples should be the ones at the central tap of the equalizer, since other
        sampling instants could shift the reference by one symbol.
    symbTx : np.array
        Transmitted symbols, with the same shape.

    Returns
    -------
    np.array
        Reference symbols of each output of the equalizer.

    Notes
    -----
    The amplitudes are used, because they do not depend on the frequency offset and on
    the phase noise, which were not compensated yet.
    """
    modes, delays, _ = _matchSequences(np.abs(sigRx), np.abs(symbTx))

    return np.stack(
        [np.roll(symbTx[:, m], d) for m, d in zip(modes, delays)], axis=1
    )


def _alignSymbols(symbRx, symbTx):
    """
    Remove the ambiguities of polarization, delay and phase of the recovered symbols.

    Parameters
    ----------
    symbRx : np.array
        Recovered symbols, with shape (nSymbols, nModes).
    symbTx : np.array
        Transmitted symbols, with the same shape.

    Returns
    -------
    symbRx : np.array
        Recovered symbols without the constant phase rotation of each mode.
    symbRef : np.array
        Transmitted symbols that correspond to each recovered symbol.

    Notes
    -----
    Blind algorithms recover the symbols up to a permutation of the polarizations, a
    delay and a rotation given by the symmetry of the constellation. The three are
    obtained from the peaks of the cross-correlations between the recovered and the
    transmitted sequences.
    """
    modes, delays, peaks = _matchSequences(symbRx, symbTx)

    if len(set(np.argmax(np.abs(peaks), axis=1))) < len(modes):
        logg.warning(
            "The same transmitted sequence was recovered in more than one polarization."
        )

    rows = np.arange(len(modes))
    symbRef = np.stack(
        [np.roll(symbTx[:, m], d) for m, d in zip(modes, delays)], axis=1
    )

    return symbRx * np.exp(-1j * np.angle(peaks[rows, modes])), symbRef


def _plotConstellation(figs, name, title, symbols, R=1.5):
    """
    Plot the constellation at the output of a block of the receiver, if it was requested.

    Parameters
    ----------
    figs : dict
        Figures requested by the user, identified by the name of the block. The figure of the
        block `name`, if requested, is stored in this dictionary.
    name : str
        Name of the block of the receiver (see `RX_PLOTS`).
    title : str
        Title of the plot.
    symbols : np.array
        Symbols at the output of the block.
    R : float, optional
        Limit of the axes. [default: 1.5]

    Returns
    -------
    None
    """
    if name in figs:
        figs[name], _ = pconst(symbols, R=R, title=title)


def _calcMetric(metric, symbRx, symbTx, param):
    """
    Calculate a performance metric of the recovered symbols.

    Parameters
    ----------
    metric : callable
        Function of :mod:`optic.comm.metrics`, called as ``metric(rx, tx, M, constType, px)``.
    symbRx : np.array
        Recovered symbols.
    symbTx : np.array
        Transmitted symbols.
    param : optic.utils.parameters object
        Parameters of the receiver.

    Returns
    -------
    tuple or np.array
        Outputs of `metric`. The symbols are copied, as they are normalized in place.
    """
    return metric(symbRx.copy(), symbTx.copy(), param.M, param.constType, px=param.pmf)


def coherentWDMRx(sigWDM, symbTx, param=None):
    r"""
    Run a coherent receiver for one channel of a polarization multiplexed WDM signal.

    Parameters
    ----------
    sigWDM : np.array
        Optical signal at the input of the receiver, with shape (nSamples, 2).
    symbTx : np.array
        Transmitted symbols, used to train the equalizer and to calculate the metrics,
        with shape (nSymbols, 2) or, for all the channels of the WDM signal,
        (nSymbols, 2, nChannels).
    param : optic.utils.parameters object, optional
        Parameters of the receiver. The missing ones are replaced by the default values
        described in :func:`coherentRxParameters`. The object is not modified.

    Returns
    -------
    results : optic.utils.parameters object
        Results of the receiver, or None if the inputs are invalid (the error is
        logged), with the attributes:

        - results.BER, results.SER : bit and symbol error rates of each polarization.
        - results.SNR : signal-to-noise ratio of the recovered symbols [dB].
        - results.EVM : rms error vector magnitude [%].
        - results.MI, results.GMI : (generalized) mutual information [bits/symbol].
        - results.NGMI : normalized GMI.
        - results.symbRx : recovered symbols, without the ones discarded at the ends.
        - results.symbTx : transmitted symbols aligned with symbRx.
        - results.figs : dictionary with the figures selected in param.plots.
        - results.param : complete set of parameters used by the receiver.

    Notes
    -----
    This function implements the whole chain of a standard digital coherent receiver:
    optical front-end, digital signal processing (DSP) and calculation of the performance
    metrics. The signal is processed by the following blocks, each one with its own group of
    parameters:

    1. Optical front-end (``LO``, ``FE``, ``PD``): the channel ``chIndex`` is
       down-converted to baseband by the local oscillator in a polarization-diversity
       coherent receiver with balanced detection.
    2. Matched filter (``MF``), which also selects the channel, followed by the
       decimation to ``SpSdsp`` samples per symbol.
    3. Chromatic dispersion compensation (``EDC``).
    4. Adaptive MIMO equalization (``EQ``), which separates the polarizations,
       compensates the residual dispersion and decimates the signal to one sample per
       symbol.
    5. Frequency offset and carrier phase recovery (``CPR``).
    6. Removal of the ambiguities of polarization, delay and phase left by the blind
       algorithms, and calculation of the metrics.

    The signal at the output of the optical front-end, in each polarization
    :math:`p \in \{x, y\}`, is

    .. math::
        r_p(t) = R\,E_p(t)E_{LO}^*(t) + n_p(t), \qquad
        E_{LO}(t) = \sqrt{P_{LO}/2}\;e^{j\left[2\pi f_{LO}t + \phi_{LO}(t)\right]}, \tag{1}

    where :math:`R` is the responsivity of the photodiodes, :math:`f_{LO}` is the frequency
    of the channel plus the offset ``LO.freqOffset`` and :math:`\phi_{LO}` is the phase noise
    of the local oscillator. The digital signal processing inverts the effects of the
    channel and of the lasers. The recovered symbols are

    .. math::
        \hat{s}_p[k] = e^{j\theta_p[k]}\sum_{q \in \{x, y\}} \mathbf{h}_{pq}^T[k]\,\mathbf{r}'_q[k], \tag{2}

    where :math:`\mathbf{r}'_q` are the samples after the matched filter and the dispersion
    compensation, :math:`\mathbf{h}_{pq}` are the filters of the MIMO equalizer (see
    :func:`optic.dsp.equalization.mimoAdaptEqualizer`) and :math:`\theta_p` is the phase
    estimated by :func:`optic.dsp.carrierRecovery.cpr`, which includes the compensation of the
    frequency offset. The metrics are calculated with :func:`optic.comm.metrics.fastBERcalc`,
    :func:`optic.comm.metrics.calcEVM`, :func:`optic.comm.metrics.monteCarloGMI` and
    :func:`optic.comm.metrics.monteCarloMI`.

    References
    ----------
    [1] S. J. Savory, “Digital coherent optical receivers: Algorithms and subsystems”, IEEE Journal on Selected Topics in Quantum Electronics, vol. 16, nº 5, p. 1164–1179, set. 2010, doi: 10.1109/JSTQE.2010.2044751.

    [2] K. Kikuchi, “Fundamentals of Coherent Optical Fiber Communications”, J. Lightwave Technol., JLT, vol. 34, nº 1, p. 157–179, jan. 2016.
    """
    param = _completeParameters(parameters() if param is None else param)

    if sigWDM.ndim != 2 or sigWDM.shape[1] != 2:
        logg.error("The coherent receiver requires a signal with two polarizations.")
        return None
    if symbTx.ndim == 3:
        symbTx = symbTx[:, :, param.chIndex]
    if len(sigWDM) != len(symbTx) * param.SpS:
        logg.error("The length of the signal does not match SpS samples per symbol.")
        return None

    plots = RX_PLOTS if param.plots is True else (param.plots or ())
    if not set(plots) <= set(RX_PLOTS):
        logg.error(f"param.plots should contain only {RX_PLOTS}.")
        return None
    figs = dict.fromkeys(plots)  # figures requested, filled by _plotConstellation

    nSymbols = len(symbTx)
    discard = int(0.05 * nSymbols) if param.discard is None else param.discard
    valid = slice(discard, nSymbols - discard)

    # optical front-end
    paramLO = param.LO.copy()
    paramLO.Ns = len(sigWDM)
    paramLO.freqShift = param.wdmFreqGrid[param.chIndex] + param.LO.freqOffset

    logg.info(
        f"Demodulating channel #{param.chIndex}, "
        f"fc: {(param.Fc + param.wdmFreqGrid[param.chIndex]) / 1e12:.4f} THz"
    )
    sigRx = pdmCoherentReceiver(sigWDM, basicLaserModel(paramLO), param.FE, param.PD)
    _plotConstellation(figs, "FE", "Optical front-end", sigRx[:: param.SpS], R=3)

    # matched filter
    sigRx = firFilter(pulseShape(param.MF), sigRx)
    _plotConstellation(figs, "MF", "Matched filter", sigRx[:: param.SpS], R=3)

    # decimation to the sampling rate of the DSP
    paramDec = parameters()
    paramDec.SpSin, paramDec.SpSout = param.SpS, param.SpSdsp
    sigRx = decimate(sigRx, paramDec)

    # chromatic dispersion compensation
    if param.EDC.enable and param.EDC.L * param.EDC.D != 0:
        sigRx = edc(sigRx, param.EDC)
    _plotConstellation(
        figs, "EDC", "Dispersion compensation", sigRx[:: param.SpSdsp], R=3
    )

    # adaptive equalization
    if param.EQ.enable:
        sigRx = pnorm(sigRx)
        symbRef = pnorm(_trainingSymbols(sigRx[:: param.SpSdsp], symbTx))

        paramEq = param.EQ.copy()
        paramEq.returnResults = False
        if not hasattr(paramEq, "L"):
            paramEq.L = _stageLengths(nSymbols, len(paramEq.alg))

        symbRx = mimoAdaptEqualizer(sigRx, paramEq, symbRef)
    else:
        paramDec.SpSin, paramDec.SpSout = param.SpSdsp, 1
        symbRx = decimate(sigRx, paramDec)
    _plotConstellation(figs, "EQ", "Adaptive equalization", symbRx[valid])

    # frequency offset and phase recovery
    if param.CPR.enable:
        paramCPR = param.CPR.copy()
        paramCPR.returnPhases = False
        symbRx = cpr(symbRx, paramCPR)

    # the edges are discarded after the alignment, which may shift the symbols
    symbRx, symbTx = _alignSymbols(symbRx, symbTx)
    symbRx, symbTx = symbRx[valid], symbTx[valid]
    _plotConstellation(figs, "CPR", "Carrier recovery", symbRx)

    # performance metrics (copies are used because the signals are normalized in place)
    results = parameters()
    results.BER, results.SER, results.SNR = _calcMetric(
        fastBERcalc, symbRx, symbTx, param
    )
    results.GMI, results.NGMI = _calcMetric(monteCarloGMI, symbRx, symbTx, param)
    results.MI = _calcMetric(monteCarloMI, symbRx, symbTx, param)
    results.EVM = 100 * np.sqrt(
        calcEVM(symbRx.copy(), param.M, param.constType, symbTx.copy())
    )
    results.symbRx, results.symbTx = symbRx, symbTx
    results.figs = figs
    results.param = param

    for name in ("BER", "SNR", "GMI"):
        logg.info(f"{name}: " + ", ".join(f"{x:.3g}" for x in getattr(results, name)))

    return results
