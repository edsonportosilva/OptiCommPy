# Changelog

All notable changes to OptiCommPy are documented in this file.

## [Unreleased]

### Added
- **Laser model:** `semiconductorLaser` simulates a semiconductor laser with the small-signal rate equations (M. Piels et al., JLT 2015). The phase and intensity noise include the relaxation oscillations, given by the linewidth, linewidth enhancement factor, resonance frequency and K factor, and, optionally, low-frequency noise. The output is equivalent to the one of `basicLaserModel`, and the parameters in common have the same names. The new module `optic.models.laserDynamics` provides the state-space model, its discretization and the theoretical spectra of the frequency and intensity noise.
- **Carrier phase recovery:** `cpr` accepts `alg='ekf'`, an extended Kalman filter based on the laser rate equations (M. Piels et al., JLT 2015), which tracks the phase noise caused by the relaxation oscillations of semiconductor lasers, as well as the frequency offset. By default (`alpha=0`), it is the EKF for lasers with Lorentzian lineshape. For semiconductor lasers, `alpha` has to be provided. The SNR is estimated from the received symbols if it is not provided, and pilot symbols are supported. With `compAmp=True`, the filter also tracks and compensates the amplitude noise of the laser, whose position (transmitter or receiver) is detected from the signal, and `returnAmp=True` returns the estimated amplitude.
- **Laser model estimation:** `estimateLaserModel` estimates an equivalent model of the phase and amplitude noise from a training sequence, with one or two lasers with relaxation oscillations, in the transmitter or in the receiver, plus a Lorentzian phase noise. With `nTrain` (or `laserModel`), the EKF of `cpr` uses this model, so that the parameters of the lasers and the SNR do not have to be provided. With `nSemiBlind`, the model is refined with the decided data symbols, which allows training sequences as short as 256 symbols.
- **Forward error correction (GPU):** the new module `optic.comm.fecGPU` provides `encodeLDPC`, `decodeLDPC`, `encodeHamming` and `par2gen` for NVIDIA GPUs, with the same parameters and results as `optic.comm.fec`. The codewords are encoded and decoded in parallel, in batches, by dedicated kernels, and the ones already decoded are removed from the batch. CuPy arrays are accepted and kept in the GPU, and `param.prec = np.float16` stores the messages in half precision for a faster decoding.
- **Perturbation models:** `perturbationNLIN` accepts `pulseType='rrc'`, which uses the coefficients of root-raised cosine pulses (roll-off `rollOff`) instead of the ones of Gaussian pulses, and includes the terms `x[m]x[n]x[m+n+p]^*` with `|p|` up to `nNeighbors`, which are significant for Nyquist pulses. The new functions `calcPertCoeffRRC` and `calcNLINneighborTerms` calculate these coefficients and terms.
- **Metrics:** `calcTDECQ` computes the transmitter and dispersion eye closure quaternary (TDECQ) of optical or photodetected 4-PAM signals with the IEEE 802.3 reference receiver (4th-order Bessel-Thomson filter and regularized MMSE T-spaced equalizer), returning the TDECQ, the equalizer taps, the noise enhancement coefficient Ceq and the equalized signal. The eye is analyzed after band-limited interpolation, with the time center taken from the crossings of the outer transitions, and its kernels run on Numba.
- **Transmitter models:** `pamTransmitter` accepts the optional parameters `txBW`, `txFilterType`, `txFilterOrder` and `txFilterTaps` to model the limited bandwidth of the driver and modulator (4th-order Bessel response by default) before the MZM. Without `txBW` (default) the output is unchanged.
- **Sources:** `ssprq` generates one period (65535 symbols) of the SSPRQ 4-PAM test pattern of IEEE 802.3 (clause 120.5.11.2.3), with the PRBS31 seeds used as the generator state. `pamTransmitter` can transmit it with `pattern='ssprq'` (default `'random'`, unchanged).
- **DSP:** `lowPassFIR` designs Bessel(-Thomson) filters of any order (`typeF="bessel"`, `order`), with the 3 dB cutoff at `fc` and the group delay compensated.
- **Receiver models:** the new module `optic.models.rx` provides complete receivers. `coherentWDMRx` implements a coherent receiver for a channel of a WDM signal (optical front-end, matched filter, dispersion compensation, adaptive equalization, frequency and phase recovery), and returns the recovered symbols, the performance metrics and, optionally, the constellations after each block. `coherentRxParameters` gives its default parameters, organized by block and derived from the parameters of the transmitter and of the channel.
- **Examples:** the notebook `test_GNmodel_vs_SSF_WDM_transmission` compares the OSNR and the SNR after the DSP, obtained with the split-step Fourier simulation of a WDM link, with the predictions of the GN and EGN models.
- **Examples:** the notebook `test_carrierPhaseRecovery` includes the EKF, and compares the carrier recovery algorithms with the phase noise of a semiconductor laser, including the EKF with compensation of the amplitude noise and with the model of the lasers estimated from a training sequence.
- **Examples:** the notebook `test_WDM_Raman_transmission` compares WDM transmission with EDFA, hybrid Raman + EDFA and all-Raman amplification.
- **Plotting:** `pconst` accepts a `title`, the resolution of the figure (`dpi`) and options to customize the grid of subplots (`nCols`), the texts (`modeTitles`, `xlabel`, `ylabel`, `fontsize`), the axes (`showAxes`, `grid`) and the style of each signal (`labels`, `colors`, `marker`, `markerSize`, `alpha`, `densityDpi` and a list of color maps in `cmap`). The defaults keep the previous style.
- **Raman amplification:** `optic.models.raman` models distributed Raman amplification (pump and signal power profiles, ASE noise and pump power required for a target gain), and `manakovSSFwRaman` (GPU) simulates links with hybrid Raman + EDFA amplification.
- **Channel models:** `manakovSSF` (CPU and GPU) accepts the EDFA gain (`edfaGain`) and an `extraLoss` per span. The defaults keep the previous behavior.
- **Metrics:** `EGNmodelNyquistWDM` calculates the power of the nonlinear interference with the EGN model (A. Carena et al., Optics Express 22(13), 2014), which takes into account the modulation format, and `GNmodelOSNR` uses it with `model="EGN"` (default `"GN"`, unchanged). The self-, cross- and multi-channel interference are integrated numerically in the new module `optic.models.fiberGNmodels`, and `excessMoments` calculates the moments of the constellations.
- **Metrics:** `calcOSNRfromPSD` estimates the OSNR from a power spectral density; `calcLinOSNR` and `GNmodelOSNR` accept losses before and after the EDFAs (`lossIn`, `lossOut`), and `GNmodelOSNR` a finite input OSNR (`OSNRstart`).

### Changed
- **Modulation and metrics:** `minEuclid`, `detector` and `calcLLR` are faster, since no temporary arrays are created for each symbol, and `detector` processes the symbols in parallel. The new function `squaredDistance` is shared by them.
- **Transmitter models:** `simpleWDMTx` is about 2 times faster. The samples of each channel are processed in parallel by the new functions `peakAmplitude` and `addWDMChannel`, and by `calcMZM`, which also makes `mzm` and `iqm` faster.
- **Transmitter models:** with a seed, the lasers of the channels of `simpleWDMTx` have different realizations of the phase noise, which are reproducible. Previously, all of them had the same one. The first channel does not change.
- **DSP:** `firFilter` (CPU) filters the columns of the signal in parallel.
- **Carrier phase recovery:** `bps` and `ddpll` process the modes in parallel.
- **DSP:** `freqShift` is faster, as only a few complex exponentials are calculated, and is used by `fourthPowerFOE`.
- **Clock recovery:** `optic.dsp.clockRecovery` was rewritten to be easier to follow. The NCO is a time pointer, split into an integer index and a fractional interval, and the new functions `farrowCubicInterpolator`, `interpSignal`, `tedGardner`, `tedGardnerNyquist` and `gardnerLoop` implement the blocks of the algorithm. The parameters of `gardnerClockRecovery` are the same, with the new option `SpS` for inputs with more than two samples per symbol. The functions `gardnerTED` and `gardnerTEDnyquist` were replaced by `tedGardner` and `tedGardnerNyquist`, whose arguments are the three samples, in the order late, middle and early, instead of an array. The function `interpolator` was replaced by `farrowCubicInterpolator`, which calculates the same cubic Lagrange polynomial. The loop is compiled with Numba and much faster. The results differ slightly, since the interpolation is always done in the central interval of the four samples; the timing values are between 0 and 1 and have the length of the output, which is no longer shortened by `maxPPM`; and `calcClockDrift` fits a line to the delay, so that it also works for small drifts.
- **Organization:** the auxiliary functions of `optic.dsp.carrierRecovery` and `optic.models.devices` were moved to the modules of their context: `rotationalSymmetry` to `optic.comm.modulation`, and `checkModulatorInputs` and the kernels of `fourthPowerFOE` to `optic.dsp.core`.
- **Organization:** the functions of the GN model, `GNmodelNyquistWDM`, `GNmodelOSNR` and `aseNyquistWDM`, were moved from `optic.comm.metrics` to the new module `optic.models.fiberGNmodels`, together with the EGN model. They should be imported from the new module.
- **Documentation:** the docstrings of the whole package follow the same format, and the ones of the physical models and DSP algorithms describe the models with their equations and references.
- **Naming:** the names in snake_case were replaced by the camelCase used in the package. In `optic.models.amplification`, `get_spectrum` and `get_mode_radius` are now `getSpectrum` and `getModeRadius`, and `power_meter` was replaced by `optic.dsp.core.signalPower`; in the class `parameters`, `to_engineering_notation` and `latex_table` are now `toEngineeringNotation` and `latexTable`. The functions `GN_Model_NyquistWDM`, `ASE_NyquistWDM` and `GNmodel_OSNR` are now `GNmodelNyquistWDM`, `aseNyquistWDM` and `GNmodelOSNR`. The previous names of the functions were removed. The arguments `param_edfa`, `param_edf` and `n2_norm` (amplification), `bf_ratio` (`pumpPowerProfile`), `t_nco_values` (`calcClockDrift`), `bit_width` and `x_bitarray` (`optic.utils`) are now `paramEdfa`, `paramEdf`, `n2Norm`, `bfRatio`, `tNcoValues`, `bitWidth` and `xBits`. The arguments `C_ifwm`, `C_ixpm` and `C_ispm` of `calcNLINperturbation` and `calcNLINperturbationSimplified` are now `coeffIFWM`, `coeffIXPM` and `coeffISPM`. The argument `Ptx_dBm` of `GNmodelNyquistWDM` is now `Ptx`. The new names of the arguments only affect calls that use them as keywords.
- **Naming:** the Greek letters in the names of variables and arguments were replaced by Latin names, e.g. `α`, `β2`, `γ`, `θ`, `λ` and `σ2` are now `alpha`, `beta2`, `gamma`, `theta`, `wavelength` and `sigma2`. In `GNmodelNyquistWDM` and `GNmodelOSNR`, `Δf` is now `wdmGridSpacing`; in `pm`, `Vπ` is now `Vpi`; in `rlsUpBlock` and `ddrlsUpBlock`, `λ` is now `lambdaRLS`. The new names only affect calls that use these arguments as keywords, e.g. `pbs(E, theta=...)` or `calcLLR(..., sigma2=...)`.
- **Perturbation models:** the default of `perturbationNLIN` is now `pulseType='rrc'`, with roll-off 0.01. The results are different from the previous versions, and more accurate for signals with Nyquist pulses. The parameters `pulseWidth` and `powerWeighted` are only used with `pulseType='gaussian'`, which gives the previous model.
- **Perturbation models:** `calcNLINperturbation`, `calcNLINperturbationSimplified` and `perturbationNLIN` are much faster for large matrix orders. The sums over the triplets of symbols are calculated in the frequency domain, in blocks processed in parallel, and the coefficients of the last links are kept in memory.
- `bpsGPU` was rewritten with dedicated GPU kernels: it is much faster, works in single precision and processes the signal in blocks, so that the memory used is small and no longer depends on the size of the constellation.
- `fourthPowerFOE` is about 3 to 4 times faster, and about 10 times faster if the length of the signal has large prime factors. In this case the signal is padded with zeros before the FFT, so the estimate can differ slightly from previous versions. It also accepts one-dimensional signals.
- **Examples:** the notebook `test_WDM_transmission` estimates the OSNR at the input of the receiver from the optical spectrum. The redundant notebook `test_OSNR_calculation` was removed.
- **Manakov models:** the CPU and GPU versions of `manakovSSF`, `manakovSSFwRaman` and `manakovDBP` share a single split-step core (`optic.models.manakovCore`).
- `edc` warns if the filter length is calculated without the symbol rate `Rs`.
- **Metrics:** `GNmodelNyquistWDM` and `GNmodelOSNR` accept scalars or arrays of launch powers, `GNmodelNyquistWDM` and `aseNyquistWDM` accept arrays of numbers of spans, `calcLinOSNR` uses the ASE model of `aseNyquistWDM`, and the documentation of the GN model gives its range of validity and the equations of P. Poggiolini et al. (JLT 2014).
- **Metrics:** the code repeated in the functions of `optic.comm.metrics` was moved to auxiliary functions. `toColumns`, `compensateGain` and `alignSymbols` are in `optic.dsp.core`, and `unitPowerConst` and `grayBitMap` in `optic.comm.modulation`. The unused function `minR` was removed.
- **Metrics:** the first argument of `GNmodelOSNR` and `GNmodelNyquistWDM` is now named `Bch` (channel bandwidth) instead of `Rs`. The new name only affects calls that use it as a keyword.
- **Metrics:** `theoryBER` now returns the exact bit error probability of Gray-mapped square M-QAM, M-PAM (Cho & Yoon) and M-PSK (Pawula's phase distribution) for any SNR, replacing the high-SNR approximations; it accepts arrays of `EbN0` values and runs on Numba-compiled helpers.

### Fixed
- **Plotting:** the functions of `optic.plot` no longer raise the warning "FigureCanvasAgg is non-interactive" with the backends of matplotlib that only write files, and `optic.plot` does not change the warning filters of the user when it is imported.
- **Plotting:** the constellations plotted by `pconst` for signals with several modes are no longer far from each other in wide figures or in figures with a title.
- **Plotting:** `pconst` with `pType="fancy"` failed if there were no symbols in the visible area of the axes, e.g. after zooming in.
- **Transmitter models:** `simpleWDMTx` raised a warning of division by zero if a channel had no power (`-np.inf` dBm).
- **Metrics:** `theoryMI` with `symmetry=True` (default) assumed that all symbols with the same magnitude are equivalent, which is wrong for square QAM with 64 or more symbols and for probabilities that do not depend only on the magnitude. The MI of 64-QAM was overestimated by up to about 0.03 bit. The symbols are now grouped by the new function `symmetryGroups` of `optic.comm.modulation`, according to the rotations and reflections that preserve the constellation and the probabilities.
- **Metrics:** `monteCarloGMI` and `monteCarloMI` modified the arrays of symbols given by the user, and `monteCarloMI` failed with symbol probabilities in single precision.
- **Clock recovery:** with a negative clock drift, `gardnerClockRecovery` left one output sample equal to zero each time the delay exceeded one sample.
- **Carrier phase recovery:** `cpr` shows the available algorithms and returns `None` if `param.alg` is unknown, instead of failing with an `UnboundLocalError`.
- **Perturbation models:** `calcPertCoeffMatrix` and `perturbationNLIN` failed with `powerWeighted=True`. With this option, the coefficients are now calculated by numerical integration of the exact expression for Gaussian pulses (Eq. (6) of Z. Tao et al., JLT 2015), with the exponential power profile of the spans and without the large-dispersion approximation of the standard calculation. The parameter `powerWeightN` is no longer used.
- **Perturbation models:** in `calcNLINperturbation`, `calcNLINperturbationSimplified` and `perturbationNLIN`, the self-phase modulation term used the power of the symbol at the edge of the memory instead of the current symbol, and the additive cross-phase modulation term was `x[0]|y[n]|^2` instead of `y[0]y[m]^*x[m]`. The results are different from the previous versions, and closer to split-step simulations.
- `encodeLDPC` did not find the ALIST file of the codes with rate 9/10.
- `edfaSM` failed with parameter files that give the absorption and emission cross-sections, such as `EDF.dat`.
- `edfaSM` logs an error and returns `None` for the algorithms `Saleh`, `Jopson` and `Inhomogeneous`, which are not implemented, instead of failing with an undefined variable.
- `manakovSSFwRaman` calculated the Raman ASE noise for 193.1 THz, regardless of `param.Fc`.
- `cpr` with `bps` or `bpsGPU`: the estimated phase jumped between equivalent angles for PSK and APSK constellations with more than 4 symbols, and phases outside the interval of π/2 could not be tracked for BPSK. The test phases and the unwrapping now follow the rotational symmetry of the constellation.
- `cpr`: the frequency offset estimation was unreliable for APSK constellations, mainly with 64 or more symbols. The power used is now the order of the rotational symmetry of the constellation instead of `M`, which also increases the estimation range.
- `cpr` with `ddpll` failed for one-dimensional signals, unless two-dimensional reference symbols were given.
- `bpsGPU` failed with some CuPy versions on GPUs with compute capability below 7.0.
- The notebook `benchmarck_GPU_processing` runs with the current API.
- `manakovSSF`, `manakovSSFwRaman` and `manakovDBP` failed with a division by zero for `gamma = 0` with the adaptive step-size (`nlprMethod = True`). Each span is now calculated in a single step in this case.
- `manakovSSF` and `manakovDBP` failed to save the spans of signals with more than one pair of polarizations propagated in parallel.
- **Amplifier noise:** with a fixed `seed`, `manakovSSF` (CPU and GPU) added the same ASE noise to both polarizations, and the CPU `ssfm` and `manakovSSF` repeated it in all spans. The noise is now independent, so seeded results differ from previous versions.
- `GNmodelNyquistWDM`: attenuation and dispersion coefficients and exponent of the number of channels in the coherence factor. The empirical factor of two was removed; the model now agrees with split-step simulations within 0.4 dB (the NLI power was underestimated by about 2 dB).
- The Giles parameter files used by `edfaSM` (`optic/models/ampParams`) are now installed with the package.
- `Qfunc` is computed with `erfc`, so it no longer returns zero for arguments above about 8.3.
- `lowPassFIR` logs an error and returns `None` for an unknown `typeF` instead of failing with an undefined variable.

## [v0.11.0] - 2026-10-15

Changes since v0.10.0-alpha.

### Added
- **Receiver DSP:** feedforward (FFE), decision feedback (DFE) and Volterra equalizers (up to cubic order) for IM-DD links, with samples-per-symbol support, training mode and custom initial coefficients; adaptive filtering cores (NLMS, DD-LMS, CMA, RDE, DA-RDE, RLS, DD-RLS) with time- and frequency-domain MIMO equalization; Levinson recursion, autocorrelation and whitening filter; `optic.dsp.synchronization` module with `syncDataSequences`; frequency shifting (`freqShift`) and M-th power frequency offset estimation.
- **Forward error correction:** LDPC encoding and decoding (edge-based message passing, DVB-S2 codes, ALIST files), Hamming codes, extrinsic LLR metric and MLSE (Viterbi) routine.
- **Devices and models:** DAC model with quantization, ENOB and jitter; ENOB, clipping and noise model in the ADC; extinction ratio support in the MZM and IQ modulator; IQ imbalance and skew (`iqMixing`) and frontend parameters in the coherent receiver; NLIN perturbation models rewritten with Numba kernels.
- **Metrics:** theoretical GMI and mutual information (MI) support.
- **Plotting:** customizable eye diagram and power spectral density plots; `figsize` option in constellation plots; comprehensive plotting tests.
- **Tests and CI:** pytest-based test suite and GitHub Actions workflow running it on Python 3.10-3.13.
- **Packaging:** GitHub Actions workflow that publishes the package to PyPI (Trusted Publishing) when a release is published; the package version is now derived from the Git tag (setuptools-scm).
- `CITATION.cff` metadata and a revamped `README` with full project overview.

### Changed
- Python 3.10 or newer is required.
- Numba caching and `fastmath` enabled in performance-critical DSP, FEC and model routines; FIR filtering uses `fftconvolve`.
- Renamed parameters for consistency (`Ei`/`Eo` to `sigIn`/`sigOut`, `outEq` to `yEq`, `Ipd_sat` to `IpdSat`, `signalRotation` to `polRotation`); `awgn` now takes a `parameters` object.
- Docstrings expanded with equations and theory notes across the `optic` package, now with a Returns section for all documented public functions; Sphinx documentation refreshed and `optic.dsp.coreGPU` added to it.
- Modern NumPy/SciPy/Matplotlib APIs replace deprecated ones.

### Fixed
- AWGN noise variance for real-valued signals.
- Sign handling of LLRs for bit probabilities.
- `ber2Qfactor` dB conversion formula, extinction ratio dB-to-linear conversion in the MZM, and ADC anti-alias filter frequency inputs.
- PRBS-13 taps, CAZAC sequence formula and RRC filter tap scaling with the symbol period.
- Viterbi & Viterbi carrier phase recovery for PSK/APSK constellations.
- Photodiode noise seeds are now independent across receiver channels; PSD labels in single-mode plots.

[Unreleased]: https://github.com/edsonportosilva/OptiCommPy/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/edsonportosilva/OptiCommPy/releases/tag/v0.11.0
