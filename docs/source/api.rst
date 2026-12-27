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
     - Random bits and symbols, PRBS, CAZAC and SSPRQ sequences.
   * - :mod:`optic.comm.modulation`
     - Modulation
     - PAM, QAM, PSK and APSK constellations, Gray mapping and probabilistic shaping.
   * - :mod:`optic.comm.ofdm`
     - OFDM
     - OFDM modulation and demodulation.
   * - :mod:`optic.comm.fec`
     - Forward error correction
     - LDPC and Hamming encoding and decoding.
   * - :mod:`optic.comm.metrics`
     - Metrics
     - BER, SER, SNR, EVM, MI, GMI, OSNR and TDECQ, with their theoretical values.
   * - :mod:`optic.comm.fecGPU`
     - Forward error correction (GPU)
     - LDPC and Hamming codes on NVIDIA GPUs.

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
     - Complete WDM and PAM transmitters.
   * - :mod:`optic.models.channels`
     - Fiber channels
     - Linear fiber, NLSE and Manakov split-step models, and AWGN.
   * - :mod:`optic.models.amplification`
     - Doped-fiber amplifiers
     - EDFA model based on the rate and propagation equations.
   * - :mod:`optic.models.raman`
     - Raman amplification
     - Distributed amplification in the transmission fiber.
   * - :mod:`optic.models.rx`
     - Receivers
     - Complete coherent WDM receiver, from the front-end to the metrics.
   * - :mod:`optic.models.fiberGNmodels`
     - GN and EGN models
     - Analytical models of the nonlinear interference.
   * - :mod:`optic.models.perturbation`
     - Perturbation models
     - First-order models of the nonlinear interference.
   * - :mod:`optic.models.manakovCore`
     - Manakov numerical core
     - Split-step functions shared by the CPU and GPU models.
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
