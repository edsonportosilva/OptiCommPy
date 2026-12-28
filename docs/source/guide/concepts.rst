Conventions
===========

The functions of the package share a few conventions. Knowing them is enough to read the
examples and to connect the blocks of a link.

Configuration of the functions
------------------------------

Most of the functions receive the signal and an object of the class
:class:`~optic.utils.parameters`, whose attributes are the parameters of the model:

.. code-block:: python

   from optic.models.channels import linearFiberChannel
   from optic.utils import parameters

   paramCh = parameters()
   paramCh.L = 100        # fiber length [km]
   paramCh.D = 16         # dispersion [ps/nm/km]
   paramCh.Fs = 160e9     # sampling frequency [Hz]

   sigCh = linearFiberChannel(sigTx, paramCh)

The parameters that are not provided assume the default values given in the page of the
function. ``paramCh.view()`` prints the parameters of the object.

.. tip::

   An attribute with a wrong name is not reported as an error: the function simply uses the
   default value. Check the names in the page of the function if a parameter seems to have
   no effect.

Signals
-------

A signal is a NumPy array with the samples of its complex envelope. Time runs along the
rows, and each column is a mode, such as a polarization:

- ``(N,)``: signal with a single mode;
- ``(N, nModes)``: signal with several modes, e.g. ``(N, 2)`` for two polarizations.

The sampling frequency is the product of the symbol rate and the number of samples per symbol (SpS),

.. math::
   F_s = \mathrm{SpS} \cdot R_s, \tag{1}

and it limits the simulated bandwidth to :math:`F_s`. In a wavelength division multiplexing
(WDM) simulation, :math:`F_s` has to be larger than the total bandwidth of the channels.

The instantaneous power of an optical field :math:`E(t)` is

.. math::
   P(t) = |E(t)|^2 \quad [\mathrm{W}]. \tag{2}

Units and usual names
---------------------

.. list-table::
   :header-rows: 1
   :widths: 22 53 25

   * - Name
     - Quantity
     - Unit
   * - ``Rs``
     - Symbol rate
     - baud
   * - ``SpS``
     - Samples per symbol
     - 
   * - ``Fs``
     - Sampling frequency
     - Hz
   * - ``Fc``
     - Optical carrier frequency
     - Hz
   * - ``L``, ``Ltotal``, ``Lspan``
     - Length of the fiber, of the link and of the span
     - km
   * - ``hz``
     - Step size of the split-step Fourier method
     - km
   * - ``alpha``
     - Fiber attenuation
     - dB/km
   * - ``D``
     - Chromatic dispersion
     - ps/nm/km
   * - ``gamma``
     - Fiber nonlinear coefficient
     - 1/W/km
   * - ``NF``
     - Noise figure
     - dB
   * - ``seed``
     - Seed of the random number generator, for reproducible results
     - 

In the laser models, ``alpha`` is the linewidth enhancement factor.
Use :func:`~optic.utils.dBm2W`, :func:`~optic.utils.dB2lin` and
:func:`~optic.utils.lin2dB` to convert the units.
