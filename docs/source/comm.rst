Digital communications
======================

Bits, symbols, coding and performance metrics.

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

.. toctree::
   :hidden:

   Sources <optic.comm.sources>
   Modulation <optic.comm.modulation>
   OFDM <optic.comm.ofdm>
   Forward error correction <optic.comm.fec>
   Metrics <optic.comm.metrics>
   Forward error correction (GPU) <optic.comm.fecGPU>
