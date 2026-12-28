Physical models
===============

Devices, fiber propagation and amplification.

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
     - Complete wavelength division multiplexing (WDM) and pulse amplitude modulation (PAM)
       transmitters.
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
     - Split-step functions shared by the central processing unit (CPU) and graphics
       processing unit (GPU) models.
   * - :mod:`optic.models.modelsGPU`
     - Fiber models (GPU)
     - NLSE, Manakov and backpropagation on NVIDIA GPUs.

.. toctree::
   :hidden:

   Devices <optic.models.devices>
   Laser dynamics <optic.models.laserDynamics>
   Transmitters <optic.models.tx>
   Fiber channels <optic.models.channels>
   Doped-fiber amplifiers <optic.models.amplification>
   Raman amplification <optic.models.raman>
   Receivers <optic.models.rx>
   GN and EGN models <optic.models.fiberGNmodels>
   Perturbation models <optic.models.perturbation>
   Manakov numerical core <optic.models.manakovCore>
   Fiber models (GPU) <optic.models.modelsGPU>
