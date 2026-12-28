"""
=================================================================
Advanced models for optical transmitters (:mod:`optic.models.tx`)
=================================================================

.. autosummary::
   :toctree: generated/

   simpleWDMTx          -- Generate a WDM signal with a simple optical transmitter.
   pamTransmitter       -- Generate an optical PAM signal.
"""

import numpy as np
from tqdm.auto import tqdm

from optic.comm.modulation import grayMapping
from optic.comm.sources import ssprq, symbolSource
from optic.dsp.core import (
    addWDMChannel,
    lowPassFIR,
    peakAmplitude,
    phaseNoise,
    pnorm,
    pulseShape,
    upsample,
)
from optic.models.devices import iqm, mzm
from optic.utils import dBm2W, lin2dB, parameters

try:
    from optic.dsp.coreGPU import checkGPU

    if checkGPU():
        from optic.dsp.coreGPU import firFilter
    else:
        from optic.dsp.core import firFilter
except ImportError:
    from optic.dsp.core import firFilter

import logging as logg


def simpleWDMTx(param):
    r"""
    Generate a WDM signal with a simple optical transmitter.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters of the WDM transmitter.

        - param.M : modulation order [default: 16].
        - param.constType : 'qam' or 'psk' [default: 'qam'].
        - param.Rs : carrier baud rate [baud][default: 32e9].
        - param.SpS : samples per symbol [default: 16].
        - param.probDist : pmf type of the symbol source, either 'uniform' or 'maxwell-boltzmann' [default: 'uniform'].
        - param.shapingFactor : shaping factor of the symbols [default: 0].
        - param.seed : seed for the random number generator [default: None].
        - param.nBits : total number of bits per carrier [default: 60000].
        - param.pulseType : pulse shape ['nrz', 'rrc'][default: 'rrc'].
        - param.nFilterTaps : number of coefficients of the rrc filter [default: 1024].
        - param.pulseRollOff : rolloff of the rrc filter [default: 0.01].
        - param.mzmScale : MZM modulation scale factor Vrf/Vpi [default: 0.5].
        - param.powerPerChannel : launched power per WDM channel [dBm][default:-3 dBm].
        - param.nChannels : number of WDM channels [default: 5].
        - param.Fc : central frequency of the WDM spectrum [Hz][default: 193.1e12 Hz].
        - param.laserLinewidth : laser linewidth [Hz][default: 0 Hz].
        - param.wdmGridSpacing : frequency spacing of the WDM grid [Hz][default: 50e9 Hz].
        - param.nPolModes : number of polarization modes [default: 1].
        - param.prgsBar : display progress bar? [default: True].

    Returns
    -------
    sigTxWDM : np.array
        WDM signal.
    symbTxWDM : np.array
        Array of symbols per WDM carrier.
    param : optic.utils.parameters object
        System parameters for the WDM transmitter.

    Notes
    -----
    The output is the complex baseband representation of the wavelength division multiplexing
    (WDM) signal, which is the sum of :math:`N_{ch}` independently modulated channels, each one
    centered at a frequency :math:`f_k` of the WDM grid with spacing :math:`\Delta f`, relative
    to the central frequency :math:`F_c`,

    .. math::
        E_{WDM}(t) = \sum_{k=1}^{N_{ch}} \sqrt{P_k}\;s_k(t)\,e^{j2\pi f_k t}, \qquad
        f_k = \left(k - \frac{N_{ch}+1}{2}\right)\Delta f, \tag{1}

    where :math:`P_k` is the launch power of the :math:`k`-th channel and
    :math:`s_k(t)` is its normalized (unit power) optical field. Each channel is
    generated as follows: random symbols, uniformly or Maxwell-Boltzmann distributed,
    are upsampled and pulse shaped, and the resulting baseband signal drives an
    in-phase/quadrature (IQ) modulator (see :func:`optic.models.devices.iqm`) that modulates the
    field of a laser with phase noise of linewidth :math:`\Delta\nu` (see
    :func:`optic.dsp.core.phaseNoise`). With :math:`N_{pol}` polarization modes, each mode
    carries independent symbols and the power :math:`P_k/N_{pol}`.

    The channels are generated one at a time, to limit the use of memory, while the samples of
    each one are processed in parallel. As the output of the in-phase/quadrature modulator (IQM)
    is proportional to the field of the laser, the modulator is simulated with a constant field,
    and the phase noise and the frequency of the carrier are included when the channel is added
    to the WDM signal (see :func:`optic.dsp.core.addWDMChannel`).

    The lasers of the channels are independent, i.e. each one has its own realization of the
    phase noise. If a seed is given, all of them are reproducible: the random number generator
    is initialized only in the first channel, and the phase noise of each of the next channels
    is drawn from the continuation of the same random sequence.

    References
    ----------
    [1] M. Seimetz, High-Order Modulation for Optical Fiber Transmission. em Springer Series in Optical Sciences. Springer Berlin Heidelberg, 2009.

    [2] G. P. Agrawal, Fiber-Optic Communication Systems. Wiley, 2021.
    """
    # check input parameters
    param.M = getattr(param, "M", 16)
    param.constType = getattr(param, "constType", "qam")
    param.Rs = getattr(param, "Rs", 32e9)
    param.SpS = getattr(param, "SpS", 16)
    param.probDist = getattr(param, "probDist", "uniform")
    param.shapingFactor = getattr(param, "shapingFactor", 0)
    param.seed = getattr(param, "seed", None)
    param.nBits = getattr(param, "nBits", 60000)
    param.pulseType = getattr(param, "pulseType", "rrc")
    param.nFilterTaps = getattr(param, "nFilterTaps", 1024)
    param.pulseRollOff = getattr(param, "pulseRollOff", 0.01)
    param.mzmScale = getattr(param, "mzmScale", 0.5)
    param.powerPerChannel = getattr(param, "powerPerChannel", -3)
    param.nChannels = getattr(param, "nChannels", 5)
    param.Fc = getattr(param, "Fc", 193.1e12)
    param.laserLinewidth = getattr(param, "laserLinewidth", 0)
    param.wdmGridSpacing = getattr(param, "wdmGridSpacing", 50e9)
    param.nPolModes = getattr(param, "nPolModes", 1)
    param.prgsBar = getattr(param, "prgsBar", True)

    # transmitter parameters
    Ts = 1 / param.Rs  # symbol period [s]
    Fs = 1 / (Ts / param.SpS)  # sampling frequency [samples/s]
    nSymbols = int(param.nBits / np.log2(param.M))  # number of symbols per mode

    # get constellation pmf
    constSymb = grayMapping(param.M, param.constType)
    if param.probDist == "uniform":
        px = np.ones(param.M) / param.M
    elif param.probDist == "maxwell-boltzmann":
        px = np.exp(-param.shapingFactor * np.abs(constSymb) ** 2)
        px = px / np.sum(px)
    else:
        logg.error("Invalid probability distribution.")
        return None
    param.pmf = px

    # Symbol source parameters
    paramSymb = parameters()
    paramSymb.nSymbols = param.nBits // int(np.log2(param.M))
    paramSymb.M = param.M
    paramSymb.constType = param.constType
    paramSymb.dist = param.probDist
    paramSymb.shapingFactor = param.shapingFactor

    # Pulse shaping filter parameters
    paramPulse = parameters()
    paramPulse.pulseType = param.pulseType
    paramPulse.nFilterTaps = param.nFilterTaps
    paramPulse.rollOff = param.pulseRollOff
    paramPulse.SpS = param.SpS

    # pulse shaping filter
    pulse = pulseShape(paramPulse)

    # central frequencies of the WDM channels
    freqGrid = (
        np.arange(-np.floor(param.nChannels / 2), np.floor(param.nChannels / 2) + 1, 1)
        * param.wdmGridSpacing
    )

    if (param.nChannels % 2) == 0:
        freqGrid += param.wdmGridSpacing / 2

    if type(param.powerPerChannel) == list:
        assert (
            len(param.powerPerChannel) == param.nChannels
        ), "list length of power per channel does not match number of channels."
        Pch = (
            10 ** (np.array(param.powerPerChannel) / 10) * 1e-3
        )  # optical signal power per WDM channel
    else:
        Pch = 10 ** (param.powerPerChannel / 10) * 1e-3
        Pch = Pch * np.ones(param.nChannels)

    # allocate arrays
    nSamples = int(nSymbols * param.SpS)
    sigTxWDM = np.zeros((nSamples, param.nPolModes), dtype="complex")
    symbTxWDM = np.zeros(
        (nSymbols, param.nPolModes, param.nChannels), dtype="complex"
    )

    # powers in dBm, for the log (-inf for the channels without power)
    with np.errstate(divide="ignore"):
        PchdBm = lin2dB(Pch / 1e-3)
        PsigdBm = lin2dB(np.sum(Pch) / 1e-3)

    seed = param.seed

    for indCh in tqdm(range(param.nChannels), disable=not (param.prgsBar)):
        logg.info(
            "channel %d\t fc : %3.4f THz" % (indCh, (param.Fc + freqGrid[indCh]) / 1e12)
        )

        # phase noise of the laser: the generator is seeded only in the first channel, and
        # continues the random sequence in the next ones, whose lasers are independent
        seedLaser = param.seed if indCh == 0 else None
        phiPN = phaseNoise(param.laserLinewidth, nSamples, 1 / Fs, seed=seedLaser)

        PchMode = Pch[indCh] / param.nPolModes  # optical signal power per mode

        for indMode in range(param.nPolModes):
            logg.info(
                "  mode #%d\t power: %.2f dBm"
                % (indMode, PchdBm[indCh] - lin2dB(param.nPolModes))
            )

            # Generate sequence of constellation symbols
            paramSymb.seed = seed
            symbTxWDM[:, indMode, indCh] = symbolSource(paramSymb)

            if param.seed is not None:
                seed += 1  # increment seed for next pol/channel

        # upsampling
        symbolsUp = upsample(symbTxWDM[:, :, indCh], param.SpS)

        # pulse shaping
        sigTx = firFilter(pulse, symbolsUp)

        # optical modulation (driving signal of each mode normalized to amplitude mzmScale)
        sigTx *= param.mzmScale / peakAmplitude(sigTx)
        sigTxCh = iqm(1, sigTx)

        # include the carrier, set the optical power and add the channel to the WDM signal
        addWDMChannel(sigTxWDM, sigTxCh, phiPN, freqGrid[indCh], Fs, PchMode)

        logg.info("channel %d\t power: %.2f dBm\n" % (indCh, PchdBm[indCh]))

    logg.info("total WDM signal power: %.2f dBm" % PsigdBm)

    param.wdmFreqGrid = freqGrid

    return sigTxWDM, symbTxWDM, param


def pamTransmitter(param):
    r"""
    Generate an optical PAM signal.

    Parameters
    ----------
    param : optic.utils.parameters object
        Parameters of the PAM transmitter.

        - param.M : modulation order [default: 4].
        - param.Rs : symbol rate [baud][default: 32e9].
        - param.SpS : samples per symbol [default: 16].
        - param.probDist : pmf type of the symbol source, either 'uniform' or 'maxwell-boltzmann' [default: 'uniform'].
        - param.shapingFactor : shaping factor of the symbols [default: 0].
        - param.pattern : symbol sequence, either 'random' (random symbols drawn by :func:`optic.comm.sources.symbolSource`) or 'ssprq' (IEEE 802.3 SSPRQ test pattern, see :func:`optic.comm.sources.ssprq`; 4-PAM only) [default: 'random'].
        - param.seed : seed for the random number generator [default: None].
        - param.nBits : total number of bits [default: 40000, or one period of the pattern (131070 bits) if pattern is 'ssprq'].
        - param.pulseType : pulse shape ['nrz', 'rrc'][default: 'rrc'].
        - param.nFilterTaps : number of coefficients of the rrc filter [default: 4096].
        - param.pulseRollOff : rolloff do rrc filter [default: 0.01].
        - param.mzmVpi : MZM Vpi [V][default: 3 V].
        - param.mzmVb : MZM bias voltage [V][default: -1.5 V].
        - param.mzmScale : MZM modulation scale factor Vrf/Vpi [default: 0.25].
        - param.mzmER : MZM extinction ratio [dB][default: 80 dB].
        - param.power : optical output power [dBm][default:-3 dBm].
        - param.nPolModes : number of polarization modes [default: 1].
        - param.txBW : 3 dB bandwidth of the driver and modulator [Hz]. If None, no bandwidth limitation is applied [default: None].
        - param.txFilterType : type of the driver and modulator frequency response, as in :func:`optic.dsp.core.lowPassFIR` ('bessel', 'gauss' or 'rect') [default: 'bessel'].
        - param.txFilterOrder : order of the Bessel response [default: 4].
        - param.txFilterTaps : number of coefficients of the driver and modulator filter [default: 16*SpS + 1].
        - param.returnParam : whether to return the parameter object [default: False].

    Returns
    -------
    sigTx : np.array
        PAM signal.
    symbTx : np.array
        Array of symbols.
    param : optic.utils.parameters object
        System parameters for the PAM transmitter.

    Notes
    -----
    The optical pulse amplitude modulation (PAM) signal is generated by intensity modulation of
    a continuous-wave laser with a Mach-Zehnder modulator (see
    :func:`optic.models.devices.mzm`). The PAM symbols are upsampled and pulse shaped, and the
    resulting signal :math:`s(t)`, normalized to unit peak amplitude, drives the Mach-Zehnder
    modulator (MZM) as :math:`u(t) = m V_\pi s(t)`, where :math:`m` is the modulation index
    (``mzmScale``). For an ideal MZM biased at :math:`V_b`, the output field is

    .. math::
        E(t) \propto \cos\left[\frac{\pi}{2}\,\frac{u(t) + V_b}{V_\pi}\right], \tag{1}

    (the finite extinction ratio of the modulator is also taken into account), and it
    is finally scaled to the average optical power :math:`P`. At the quadrature bias,
    :math:`V_b = -V_\pi/2` (the default), the optical power :math:`|E(t)|^2` varies
    approximately linearly with small driving signals.

    If ``txBW`` is given, the limited bandwidth of the driver and modulator is modeled by
    filtering :math:`s(t)` with a low-pass filter of 3 dB bandwidth ``txBW`` (by default
    a 4th-order Bessel response, see :func:`optic.dsp.core.lowPassFIR`) before the MZM,
    i.e., :math:`u(t) = m V_\pi\,[s * h_{tx}](t)`. Together with the nonlinear transfer
    function of the MZM (level compression for large ``mzmScale``), this reproduces the
    main impairments that degrade the eye of a 4-PAM transmitter, as quantified by the
    transmitter and dispersion eye closure quaternary (TDECQ) (see
    :func:`optic.comm.metrics.calcTDECQ`).

    With ``pattern = 'ssprq'`` the transmitted symbols are the short stress pattern random
    quaternary (SSPRQ) test pattern specified by IEEE 802.3 for TDECQ measurements, repeated
    cyclically to fill ``nBits``. Since the TDECQ analysis assumes a cyclic pattern, ``nBits``
    should be a multiple of the pattern period (131070 bits, i.e., 65535 symbols).

    References
    ----------
    [1] M. Seimetz, High-Order Modulation for Optical Fiber Transmission. em Springer Series in Optical Sciences. Springer Berlin Heidelberg, 2009.

    [2] IEEE Standard for Ethernet, IEEE Std 802.3-2022, 2022.
    """
    # check input parameters
    param.M = getattr(param, "M", 4)
    param.Rs = getattr(param, "Rs", 32e9)
    param.SpS = getattr(param, "SpS", 16)
    param.probDist = getattr(param, "probDist", "uniform")
    param.shapingFactor = getattr(param, "shapingFactor", 0)
    param.pattern = getattr(param, "pattern", "random")
    param.seed = getattr(param, "seed", None)
    param.nBits = getattr(param, "nBits", 2 * 65535 if param.pattern == "ssprq" else 40000)
    param.pulseType = getattr(param, "pulseType", "nrz")
    param.nFilterTaps = getattr(param, "nFilterTaps", 256)
    param.pulseRollOff = getattr(param, "pulseRollOff", 0.01)
    param.mzmVpi = getattr(param, "mzmVpi", 3)
    param.mzmVb = getattr(param, "mzmVb", 1.5)
    param.mzmER = getattr(param, "mzmER", 80)
    param.mzmScale = getattr(param, "mzmScale", 0.25)
    param.nPolModes = getattr(param, "nPolModes", 1)
    param.power = getattr(param, "power", -3)
    param.txBW = getattr(param, "txBW", None)
    param.txFilterType = getattr(param, "txFilterType", "bessel")
    param.txFilterOrder = getattr(param, "txFilterOrder", 4)
    param.txFilterTaps = getattr(param, "txFilterTaps", 16 * param.SpS + 1)
    param.returnParam = getattr(param, "returnParam", False)

    if param.pattern not in ("random", "ssprq"):
        logg.error("pattern must be 'random' or 'ssprq'.")
        return None
    if param.pattern == "ssprq" and param.M != 4:
        logg.error("The SSPRQ pattern is defined only for 4-PAM (M = 4).")
        return None

    # Symbol source parameters
    paramSymb = parameters()
    paramSymb.nSymbols = param.nBits // int(np.log2(param.M))
    paramSymb.M = param.M
    paramSymb.constType = "pam"
    paramSymb.dist = param.probDist
    paramSymb.shapingFactor = param.shapingFactor

    # Pulse shaping filter parameters
    paramPulse = parameters()
    paramPulse.pulseType = param.pulseType
    paramPulse.nFilterTaps = param.nFilterTaps
    paramPulse.rollOff = param.pulseRollOff
    paramPulse.SpS = param.SpS

    # MZM parameters
    paramMZM = parameters()
    paramMZM.Vpi = param.mzmVpi
    paramMZM.Vb = -param.mzmVb
    paramMZM.ER = param.mzmER

    # allocate array
    sigTxo = np.zeros(
        ((param.nBits * param.SpS) // int(np.log2(param.M)), param.nPolModes),
        dtype=np.complex128,
    )
    symbTx = np.zeros(
        ((param.nBits) // int(np.log2(param.M)), param.nPolModes), dtype=np.float64
    )

    for indMode in range(param.nPolModes):
        if param.seed is not None:
            seed = param.seed + indMode
        else:
            seed = None

        # generate pseudo-random bit sequence
        paramSymb.seed = seed
        if param.pattern == "ssprq":
            symbTx_ = np.resize(ssprq(), paramSymb.nSymbols)  # cyclic repetition
        else:
            symbTx_ = symbolSource(paramSymb)

        # upsampling
        symbolsUp = upsample(symbTx_, param.SpS)

        # pulse shaping filter
        pulse = pulseShape(paramPulse)

        # pulse shaping
        sigTx = firFilter(pulse, symbolsUp)
        sigTx = param.mzmVpi * sigTx / np.max(np.abs(sigTx))

        # driver and modulator frequency response (optional)
        if param.txBW is not None:
            hTx = lowPassFIR(
                param.txBW,
                param.SpS * param.Rs,
                param.txFilterTaps,
                typeF=param.txFilterType,
                order=param.txFilterOrder,
            )
            sigTx = firFilter(hTx, sigTx)

        # optical modulation
        sigTxo_ = mzm(1, param.mzmScale * sigTx, paramMZM)

        # adjust output power
        sigTxo[:, indMode] = np.sqrt(dBm2W(param.power)) * pnorm(sigTxo_)
        symbTx[:, indMode] = symbTx_

    if param.nPolModes == 1:
        sigTxo = sigTxo.reshape(
            sigTxo.size,
        )

    if param.returnParam:
        return sigTxo, symbTx, param
    else:
        return sigTxo, symbTx
