OptiCommPy
==========

.. container:: home-hero

   .. image:: _static/logo_home_light.webp
      :alt: OptiCommPy: simulate fiber optic communications with Python
      :class: only-light home-logo

   .. only:: not epub

      .. image:: _static/logo_home_dark.webp
         :alt: OptiCommPy: simulate fiber optic communications with Python
         :class: only-dark home-logo

   .. rst-class:: lead

      Open-source simulation of optical links, from the bits at the transmitter to the
      performance metrics at the receiver

   .. button-ref:: getting_started
      :ref-type: doc
      :color: primary

      Getting started

   .. button-ref:: examples
      :ref-type: doc
      :color: primary
      :outline:

      All examples

   .. button-ref:: guide/installation
      :ref-type: doc
      :color: primary
      :outline:

      Installation

**OptiCommPy** is a Python framework to simulate fiber optic communication systems, from the
bits at the transmitter to the performance metrics at the receiver. It brings together
physical models of optical and optoelectronic devices, linear and nonlinear fiber
propagation, optical amplification, digital signal processing (DSP), forward error
correction (FEC) and performance metrics, so that complete **intensity modulation with
direct detection (IM-DD)** and **coherent** links can be built and studied in a few lines of
code.

It is designed for **students** learning optical communications, **researchers** prototyping
and benchmarking new algorithms or system concepts, and **engineers** who need a transparent,
scriptable simulation environment.

.. figure:: ../../figures/DSP.jpg
   :alt: 16-QAM constellations of the received signal: as detected, after dispersion compensation, after adaptive equalization, and after carrier frequency and phase recovery
   :width: 100%

   Simulated 16-ary quadrature amplitude modulation (16-QAM) signal along the DSP of a
   coherent receiver: as detected, and after dispersion compensation, adaptive equalization,
   and frequency and phase recovery. See the notebook
   :doc:`Coherent WDM transmission <test_WDM_transmission>`.

Main characteristics
--------------------

.. include:: ../../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Why OptiCommPy?
   :end-before: ## Features

Structure of a simulation
-------------------------

A simulation follows the path of the signal along the link: the output of each stage is the
input of the next one. The package is organized in the same way, so each stage has its own
modules, with the equations and references of the models, and notebooks that show how to use
them.

.. list-table::
   :header-rows: 1
   :widths: 17 43 20 20
   :class: link-stages

   * - Stage
     - Models and algorithms
     - Modules
     - Examples
   * - **1. Bits and symbols**
     - Random and test sequences, Gray mapping of pulse amplitude modulation (PAM), QAM,
       phase shift keying (PSK) and amplitude-phase shift keying (APSK), probabilistic
       shaping, orthogonal frequency division multiplexing (OFDM), low-density parity-check
       (LDPC) and Hamming codes
     - :mod:`~optic.comm.sources`, :mod:`~optic.comm.modulation`, :mod:`~optic.comm.ofdm`, :mod:`~optic.comm.fec`, :mod:`~optic.comm.shaping`
     - :doc:`Sources <examples/test_sources>`, :doc:`Modulation <examples/test_modulation>`, :doc:`OFDM <examples/test_ofdm>`, :doc:`FEC <examples/test_fec>`, :doc:`Probabilistic shaping <examples/test_shaping>`
   * - **2. Transmitter**
     - Pulse shaping, digital-to-analog converter (DAC), lasers with phase and intensity
       noise, Mach-Zehnder and in-phase/quadrature (IQ) modulators, PAM and wavelength
       division multiplexing (WDM) transmitters
     - :mod:`~optic.models.tx`, :mod:`~optic.models.devices`, :mod:`~optic.models.laserDynamics`
     - :doc:`On-off keying (OOK) <examples/basic_OOK_transmission>`,
       :doc:`PAM <examples/basic_IMDD_PAM_transmission>`
   * - **3. Fiber and amplification**
     - Attenuation, chromatic dispersion and Kerr nonlinearity (nonlinear Schrödinger
       equation (NLSE) and Manakov equations), erbium-doped fiber amplifier (EDFA) and Raman
       amplification, Gaussian noise (GN), enhanced Gaussian noise (EGN) and perturbation
       models
     - :mod:`~optic.models.channels`, :mod:`~optic.models.amplification`, :mod:`~optic.models.raman`, :mod:`~optic.models.fiberGNmodels`, :mod:`~optic.models.perturbation`
     - :doc:`EDFA <examples/basic_EDFA>`, :doc:`Raman <examples/test_WDM_Raman_transmission>`, :doc:`GN model <examples/test_GNmodel_vs_SSF_WDM_transmission>`
   * - **4. Receiver front-end**
     - Photodiodes with shot and thermal noise, optical hybrid, coherent receivers with IQ
       imbalance and skew, analog-to-digital converter (ADC)
     - :mod:`~optic.models.devices`, :mod:`~optic.models.rx`
     - :doc:`Photodiode <examples/test_photodiode_model>`, :doc:`IQ imbalance <examples/test_IQ_imbalance_estimation>`
   * - **5. Digital signal processing**
     - Clock recovery, dispersion compensation, digital backpropagation, adaptive, decision
       feedback and Volterra equalizers, maximum likelihood sequence estimation (MLSE),
       frequency and phase recovery
     - :mod:`~optic.dsp.core`, :mod:`~optic.dsp.clockRecovery`, :mod:`~optic.dsp.equalization`, :mod:`~optic.dsp.carrierRecovery`, :mod:`~optic.dsp.synchronization`, :mod:`~optic.dsp.estimation`
     - :doc:`Clock recovery <examples/test_clockRecovery>`, :doc:`Equalizers <examples/test_equalizers_for_IMDD_transmission>`, :doc:`Phase recovery <examples/test_carrierPhaseRecovery>`
   * - **6. Performance**
     - Bit error rate (BER), symbol error rate (SER), signal-to-noise ratio (SNR), error
       vector magnitude (EVM), mutual information, generalized mutual information (GMI),
       optical signal-to-noise ratio (OSNR) and transmitter and dispersion eye closure
       quaternary (TDECQ), with theoretical values, eye diagrams, constellations and spectra
     - :mod:`~optic.comm.metrics`, :mod:`~optic.plot`
     - :doc:`Metrics <examples/test_metrics>`

The page :doc:`guide/features` has the complete list, and the :doc:`API reference <api>`
describes all the functions.

A first simulation
------------------

The code below goes through these stages for a 10 Gb/s non-return-to-zero (NRZ) OOK signal,
transmitted over 100 km of fiber and detected by a photodiode:

.. literalinclude:: ../../README.md
   :language: python
   :start-after: ```python
   :end-before: ```

The result is a BER of about :math:`10^{-4}`. The notebook
:doc:`Getting started <getting_started>` explains this example step by step, and extends it to
curves of BER versus received power. The page :doc:`guide/concepts` describes the format of the
signals, the units and the configuration of the functions.

Examples
--------

The notebooks are shown in this documentation with their results, and most of them can be run
in the browser with Google Colab. Start with one of these:

.. nblinkgallery::

   Getting started </getting_started>
   PAM transmission </examples/basic_IMDD_PAM_transmission>
   Coherent WDM transmission </test_WDM_transmission>
   Carrier phase recovery </examples/test_carrierPhaseRecovery>

For courses and self-study, the :doc:`learning path <guide/learning_path>` puts the notebooks
in a sequence, from digital modulation to long-haul coherent systems. By topic, they are:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Topic
     - Notebooks
   * - **First steps**
     - :doc:`Getting started <getting_started>`
   * - **IM-DD systems**
     - :doc:`Basic OOK transmission <examples/basic_OOK_transmission>`, :doc:`PAM transmission <examples/basic_IMDD_PAM_transmission>`, :doc:`Equalizers for IM-DD systems <examples/test_equalizers_for_IMDD_transmission>`, :doc:`Photodiode model <examples/test_photodiode_model>`
   * - **Coherent WDM systems**
     - :doc:`Coherent WDM transmission <test_WDM_transmission>`, :doc:`WDM transmission with amplification <examples/test_WDM_amp_transmission>`, :doc:`Raman and hybrid amplification <examples/test_WDM_Raman_transmission>`, :doc:`Digital backpropagation <examples/test_NLC_withDBP_WDM_transmission>`, :doc:`GN and EGN models versus split-step <examples/test_GNmodel_vs_SSF_WDM_transmission>`, :doc:`Perturbation models <examples/test_perturbation_models>`
   * - **Optical amplification**
     - :doc:`EDFA with a WDM signal <examples/basic_EDFA>`, :doc:`OOK transmission with the advanced EDFA model <examples/OOK_transmission_with_advanced_EDFA_model>`
   * - **Digital signal processing**
     - :doc:`Core DSP functions <examples/test_dsp_core_functions>`, :doc:`Clock recovery <examples/test_clockRecovery>`, :doc:`Carrier phase recovery <examples/test_carrierPhaseRecovery>`, :doc:`Sequence synchronization <examples/test_sequence_synchronizer>`, :doc:`IQ imbalance and skew estimation <examples/test_IQ_imbalance_estimation>`
   * - **Communication theory**
     - :doc:`Sources of bits and symbols <examples/test_sources>`, :doc:`Digital modulation <examples/test_modulation>`, :doc:`OFDM <examples/test_ofdm>`, :doc:`Forward error correction <examples/test_fec>`, :doc:`Probabilistic shaping with FEC <examples/test_shaping>`, :doc:`Performance metrics <examples/test_metrics>`
   * - **GPU processing**
     - :doc:`GPU benchmark <examples/benchmarck_GPU_processing>`

Citing OptiCommPy
-----------------

If you use OptiCommPy in your research, please cite the paper:

   Edson Porto da Silva, Adolfo Fernandes Herbster. "OptiCommPy: Open-source Simulation of
   Fiber Optic Communications with Python", *Journal of Open Source Software*, 9(98), 6600,
   (2024). https://doi.org/10.21105/joss.06600

The BibTeX entry is in :doc:`about/citing`. The source code is distributed under the GNU
General Public License v3.0.

.. toctree::
   :hidden:

   guide
   examples
   api
   about
