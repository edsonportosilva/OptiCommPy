API reference
=============

The modules are grouped by their role in the simulation of a link. The page of each module
lists its functions, and the page of each function describes its parameters, the equations
of the model and the references. To find a function by its name, use the search or the
:ref:`index <genindex>`.

Digital communications
----------------------

.. list-table::
   :header-rows: 1
   :widths: 28 27 45

   * - Module
     - Topic
     - Content
   * - :mod:`optic.comm.sources`
     - Sources
     - Random bits and symbols, pseudo-random binary sequence (PRBS), constant amplitude
       zero autocorrelation (CAZAC) and short stress pattern random quaternary (SSPRQ)
       sequences.
   * - :mod:`optic.comm.modulation`
     - Modulation
     - Pulse amplitude modulation (PAM), quadrature amplitude modulation (QAM), phase shift
       keying (PSK) and amplitude-phase shift keying (APSK) constellations, Gray mapping and
       probabilistic shaping.
   * - :mod:`optic.comm.ofdm`
     - Orthogonal frequency division multiplexing (OFDM)
     - OFDM modulation and demodulation.
   * - :mod:`optic.comm.fec`
     - Forward error correction
     - Low-density parity-check (LDPC) and Hamming encoding and decoding.
   * - :mod:`optic.comm.shaping`
     - Probabilistic shaping
     - Constant composition distribution matcher (CCDM) and probabilistic amplitude shaping
       (PAS) of PAM and QAM signals with forward error correction.
   * - :mod:`optic.comm.metrics`
     - Metrics
     - Bit error rate (BER), symbol error rate (SER), signal-to-noise ratio (SNR), error
       vector magnitude (EVM), mutual information (MI), generalized mutual information
       (GMI), optical signal-to-noise ratio (OSNR) and transmitter and dispersion eye
       closure quaternary (TDECQ), with their theoretical values.
   * - :mod:`optic.comm.fecGPU`
     - Forward error correction (GPU)
     - LDPC and Hamming codes on NVIDIA graphics processing units (GPUs).
   * - :mod:`optic.comm.shapingGPU`
     - Probabilistic shaping (GPU)
     - CCDM and PAS on NVIDIA GPUs.

Digital signal processing
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 27 45

   * - Module
     - Topic
     - Content
   * - :mod:`optic.dsp.core`
     - Core functions
     - Filtering, pulse shaping, resampling, normalization, noise and signal conditioning.
   * - :mod:`optic.dsp.synchronization`
     - Synchronization
     - Alignment of the received signal with a reference sequence.
   * - :mod:`optic.dsp.clockRecovery`
     - Clock recovery
     - Gardner timing recovery and interpolation.
   * - :mod:`optic.dsp.equalization`
     - Equalization
     - Dispersion compensation, digital backpropagation, multiple-input multiple-output
       (MIMO), feedforward equalizer (FFE), decision feedback equalizer (DFE), Volterra and
       maximum likelihood sequence estimation (MLSE).
   * - :mod:`optic.dsp.adaptiveFiltering`
     - Adaptive filtering
     - Update rules of the adaptive equalizers: constant modulus algorithm (CMA),
       radius-directed equalization (RDE), least mean squares (LMS) and recursive least
       squares (RLS).
   * - :mod:`optic.dsp.carrierRecovery`
     - Carrier recovery
     - Frequency offset and phase recovery: blind phase search (BPS), decision-directed
       phase-locked loop (DD-PLL), extended Kalman filter (EKF) and Viterbi & Viterbi.
   * - :mod:`optic.dsp.estimation`
     - Parameter estimation
     - Estimators of noise, laser and receiver parameters.
   * - :mod:`optic.dsp.coreGPU`
     - Core functions (GPU)
     - Filtering and convolution on NVIDIA GPUs.
   * - :mod:`optic.dsp.carrierRecoveryGPU`
     - Carrier recovery (GPU)
     - Blind phase search on NVIDIA GPUs.

Physical models
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 27 45

   * - Module
     - Topic
     - Content
   * - :mod:`optic.models.devices`
     - Devices
     - Lasers, modulators, photodetectors, coherent receivers, amplifiers and converters.
   * - :mod:`optic.models.laserDynamics`
     - Laser dynamics
     - State-space model of the noise of semiconductor lasers.
   * - :mod:`optic.models.tx`
     - Transmitters
     - Complete wavelength division multiplexing (WDM) and PAM transmitters.
   * - :mod:`optic.models.channels`
     - Fiber channels
     - Linear fiber, nonlinear Schrödinger equation (NLSE) and Manakov split-step models,
       and additive white Gaussian noise (AWGN).
   * - :mod:`optic.models.amplification`
     - Doped-fiber amplifiers
     - Erbium-doped fiber amplifier (EDFA) model based on the rate and propagation equations.
   * - :mod:`optic.models.raman`
     - Raman amplification
     - Distributed amplification in the transmission fiber.
   * - :mod:`optic.models.rx`
     - Receivers
     - Complete coherent WDM receiver, from the front-end to the metrics.
   * - :mod:`optic.models.fiberGNmodels`
     - Gaussian noise (GN) and enhanced Gaussian noise (EGN) models
     - Analytical models of the nonlinear interference.
   * - :mod:`optic.models.perturbation`
     - Perturbation models
     - First-order models of the nonlinear interference.
   * - :mod:`optic.models.manakovCore`
     - Manakov numerical core
     - Split-step functions shared by the central processing unit (CPU) and GPU models.
   * - :mod:`optic.models.modelsGPU`
     - Fiber models (GPU)
     - NLSE, Manakov and backpropagation on NVIDIA GPUs.

Plotting and utilities
----------------------

.. list-table::
   :header-rows: 1
   :widths: 28 27 45

   * - Module
     - Topic
     - Content
   * - :mod:`optic.plot`
     - Plotting
     - Constellations, eye diagrams, spectra and decision boundaries.
   * - :mod:`optic.utils`
     - General utilities
     - The ``parameters`` class, and conversions of units and bits.

.. toctree::
   :hidden:

   comm
   dsp
   models
   Plotting <plot>
   Utilities <utils>
