GPU processing
==============

The most demanding functions have a version for NVIDIA graphics processing units (GPUs), based on
`CuPy <https://cupy.dev/>`__. See :doc:`installation` to install it.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Module
     - Functions
   * - :mod:`optic.models.modelsGPU`
     - Split-step fiber propagation and digital backpropagation
   * - :mod:`optic.comm.fecGPU`
     - Low-density parity-check (LDPC) encoding and decoding, and Hamming encoding
   * - :mod:`optic.comm.shapingGPU`
     - Constant composition distribution matching (CCDM) and probabilistic amplitude shaping (PAS)
   * - :mod:`optic.dsp.carrierRecoveryGPU`
     - Blind phase search
   * - :mod:`optic.dsp.coreGPU`
     - Finite impulse response (FIR) filtering and convolution in blocks

The functions have the same names as the ones for the central processing unit (CPU), so that
a script can use the GPU only if it is available:

.. code-block:: python

   try:
       from optic.dsp.coreGPU import checkGPU

       useGPU = checkGPU()
   except ImportError:  # CuPy is not installed
       useGPU = False

   if useGPU:
       from optic.models.modelsGPU import manakovSSF
   else:
       from optic.models.channels import manakovSSF

The notebook :doc:`/examples/benchmarck_GPU_processing` compares the processing times.
