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

.. toctree::
   :hidden:

   Sources <optic.comm.sources>
   Modulation <optic.comm.modulation>
   OFDM <optic.comm.ofdm>
   Forward error correction <optic.comm.fec>
   Probabilistic shaping <optic.comm.shaping>
   Metrics <optic.comm.metrics>
   Forward error correction (GPU) <optic.comm.fecGPU>
   Probabilistic shaping (GPU) <optic.comm.shapingGPU>
