Digital signal processing
=========================

From the samples of the ADC to the recovered symbols.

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
     - Dispersion compensation, digital backpropagation, MIMO, FFE, DFE, Volterra and MLSE.
   * - :mod:`optic.dsp.adaptiveFiltering`
     - Adaptive filtering
     - Update rules of the adaptive equalizers: CMA, RDE, LMS and RLS.
   * - :mod:`optic.dsp.carrierRecovery`
     - Carrier recovery
     - Frequency offset and phase recovery: BPS, DD-PLL, EKF and Viterbi & Viterbi.
   * - :mod:`optic.dsp.estimation`
     - Parameter estimation
     - Estimators of noise, laser and receiver parameters.
   * - :mod:`optic.dsp.coreGPU`
     - Core functions (GPU)
     - Filtering and convolution on NVIDIA GPUs.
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
