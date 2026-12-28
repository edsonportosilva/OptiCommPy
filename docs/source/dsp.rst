Digital signal processing
=========================

From the samples of the analog-to-digital converter (ADC) to the recovered symbols.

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
     - Filtering and convolution on NVIDIA graphics processing units (GPUs).
   * - :mod:`optic.dsp.carrierRecoveryGPU`
     - Carrier recovery (GPU)
     - Blind phase search on NVIDIA GPUs.

.. toctree::
   :hidden:

   Core functions <optic.dsp.core>
   Synchronization <optic.dsp.synchronization>
   Clock recovery <optic.dsp.clockRecovery>
   Equalization <optic.dsp.equalization>
   Adaptive filtering <optic.dsp.adaptiveFiltering>
   Carrier recovery <optic.dsp.carrierRecovery>
   Parameter estimation <optic.dsp.estimation>
   Core functions (GPU) <optic.dsp.coreGPU>
   Carrier recovery (GPU) <optic.dsp.carrierRecoveryGPU>
