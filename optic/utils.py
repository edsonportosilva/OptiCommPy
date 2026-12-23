"""
======================================
General utilities (:mod:`optic.utils`)
======================================

.. autosummary::
   :toctree: generated/

   parameters             -- Class to be used as a struct of parameters.
   setDefaults            -- Add the missing attributes of an object, with their default values.
   lin2dB                 -- Convert linear value to dB (decibels).
   dB2lin                 -- Convert dB (decibels) to a linear value.
   dBm2W                  -- Convert dBm to Watts.
   dec2bitarray           -- Convert decimals to arrays of bits.
   decimal2bitarray       -- Convert decimal to array of bits.
   dotNumba               -- Compute dot product using Numba.
   bitarray2dec           -- Convert array of bits to decimal.
   ber2Qfactor            -- Convert bit error rate (BER) to Q factor in dB.
   llr2bitProb            -- Convert LLRs to bit probabilities using a numerically stable sigmoid.
"""

"""General utilities."""
import copy

import numpy as np
from numba import njit
from scipy.special import erfcinv


class parameters:
    """
    Basic class to be used as a struct of parameters.

    """

    def view(self):
        """
        Print the attributes and their values in either standard or scientific notation.

        """
        for attr, value in self.__dict__.items():
            if isinstance(value, (int, float)) and value > 10000:
                print(f"{attr}: {value:.2e}")
            else:
                print(f"{attr}: {value}")

    def toEngineeringNotation(self, value):
        """
        Convert a numerical value to engineering notation with appropriate prefixes.

        Parameters
        ----------
        value : int or float
            The numerical value to be converted.

        Returns
        -------
        str or value
            The value formatted in engineering notation with a prefix, or the original value if it does not meet the criteria.
        """
        prefixes = {
            -12: "p",  # pico
            -9: "n",  # nano
            -6: "µ",  # micro
            -3: "m",  # milli
            0: "",  # base unit (no prefix)
            3: "k",  # kilo
            6: "M",  # mega
            9: "G",  # giga
            12: "T",  # tera
            15: "P",  # peta
        }

        if isinstance(value, (int, float)) and (
            abs(value) >= 10000 or (0 < abs(value) < 0.0001)
        ):
            exponent = int(np.floor(np.log10(abs(value))))  # Calculate the exponent
            exponent = (exponent // 3) * 3  # Round to nearest multiple of 3

            scaledValue = value / (10**exponent)  # Scale the value
            prefix = prefixes.get(exponent, "")  # Get the corresponding prefix

            return f"{scaledValue:.1f} {prefix}"
        return value

    def table(self):
        """
        Generate a Markdown table of the parameters and their values.

        Returns
        -------
        None
            The table is printed. It is a Markdown table representation of the parameters and their values.
        """
        attributes = vars(self)
        markdown = "| Parameter Name | Value |\n"
        markdown += "|----------------|-----------------|\n"

        for name, value in attributes.items():
            if isinstance(value, (list, np.ndarray, tuple)):
                markdown += f"| {name} | Array |\n"
            else:
                # Apply engineering notation where necessary
                formattedValue = self.toEngineeringNotation(value)
                markdown += f"| {name} | {formattedValue} |\n"

        return print(markdown)

    def latexTable(self):
        """
        Generate a LaTeX table of the parameters and their values.

        Returns
        -------
        None
            The table is printed. It is a LaTeX table representation of the parameters and their values.
        """
        attributes = vars(self)
        latex = "\\begin{tabular}{|c|c|}\n"
        latex += "\\hline\n"
        latex += "Parameter Name & Value \\\\\n"
        latex += "\\hline\n"

        for name, value in attributes.items():
            if isinstance(value, (list, np.ndarray, tuple)):
                latex += f"{name} & Array \\\\\n"
            else:
                # Apply engineering notation where necessary
                formattedValue = self.toEngineeringNotation(value)
                latex += f"{name} & {formattedValue} \\\\\n"
            latex += "\\hline\n"

        latex += "\\end{tabular}"
        return print(latex)

    def copy(self):
        """
        Create a deep copy of the parameters object.

        Returns
        -------
        parameters
            A new instance of the parameters class with copied attributes.
        """
        return copy.deepcopy(self)

    # previous names, kept for backward compatibility
    to_engineering_notation = toEngineeringNotation
    latex_table = latexTable


def setDefaults(obj, **defaults):
    """
    Add the missing attributes of an object, with their default values.

    Parameters
    ----------
    obj : optic.utils.parameters object
        Struct of parameters, which is modified in place.
    defaults : optional
        Default value of each attribute. The attributes that `obj` already has are not changed.

    Examples
    --------
    >>> param = parameters()
    >>> param.Rs = 32e9
    >>> setDefaults(param, Rs=10e9, SpS=16)
    >>> param.Rs, param.SpS
    (32000000000.0, 16)
    """
    for name, value in defaults.items():
        if not hasattr(obj, name):
            setattr(obj, name, value)


def lin2dB(x):
    r"""
    Convert linear value to dB (decibels).

    Parameters
    ----------
    x : float
        The linear value to be converted to dB.

    Returns
    -------
    float
        The value converted to dB, i.e 10log10(x).

    Notes
    -----
    The value in decibels of a (power) ratio :math:`x` is

    .. math::
        x_{dB} = 10\log_{10}x. \tag{1}
    """
    return 10 * np.log10(x)


def dB2lin(x):
    r"""
    Convert dB (decibels) to a linear value.

    Parameters
    ----------
    x : float
        The value in dB to be converted to a linear value.

    Returns
    -------
    float
        The linear value.

    Notes
    -----
    A (power) ratio expressed in decibels is converted to linear units as

    .. math::
        x = 10^{x_{dB}/10}. \tag{1}
    """
    return 10 ** (x / 10)


def dBm2W(x):
    r"""
    Convert dBm to Watts.

    Parameters
    ----------
    x : float
        The power value in dBm to be converted to Watts.

    Returns
    -------
    float
        The power value in Watts.

    Notes
    -----
    The dBm is the power level in decibels relative to 1 mW,

    .. math::
        P_{W} = 10^{-3}\cdot 10^{P_{dBm}/10}, \tag{1}

    so that 0 dBm corresponds to 1 mW and 30 dBm to 1 W.
    """
    return 1e-3 * 10 ** (x / 10)


def dec2bitarray(x, bitWidth):
    r"""
    Convert positive integers to arrays of bits.

    Parameters
    ----------
    x : int or np.array of int
        Positive integer(s) to be converted to a bit array.
    bitWidth : int
        Size of the output bit array.

    Returns
    -------
    bitarray : np.array of int
        Binary representation of the inputs, with one row per integer, or a 1D array if x is
        a scalar.

    Notes
    -----
    The integer :math:`x` is represented with the most significant bit first,

    .. math::
        x = \sum_{i=0}^{n-1} b_i\,2^{n-1-i}, \qquad b_i \in \{0, 1\}, \tag{1}

    where :math:`n` is the number of bits.
    """

    if isinstance(x, int):
        return decimal2bitarray(x, bitWidth)
    result = np.zeros((len(x), bitWidth), dtype=np.int64)
    for pox, number in enumerate(x):
        result[pox] = decimal2bitarray(number, bitWidth)
    return result


# @njit
def decimal2bitarray(x, bitWidth):
    r"""
    Convert a positive integer to an array of bits.

    Parameters
    ----------
    x : int
        Positive integer to be converted to a bit array.
    bitWidth : int
        Size of the output bit array.

    Returns
    -------
    bitarray : np.array of int
        Binary representation of the integer.

    Notes
    -----
    The integer :math:`x` is represented with the most significant bit first,

    .. math::
        x = \sum_{i=0}^{n-1} b_i\,2^{n-1-i}, \qquad b_i \in \{0, 1\}, \tag{1}

    where :math:`n` is the number of bits. This function converts a single integer. See
    :func:`dec2bitarray` to convert several integers.
    """
    result = np.zeros(bitWidth, dtype=np.int64)
    i = 1
    pox = 0
    while i <= x:
        if i & x:
            result[bitWidth - pox - 1] = 1
        i <<= 1
        pox += 1
    return result


# @njit
def bitarray2dec(xBits):
    r"""
    Convert an array of bits to a decimal integer.

    Parameters
    ----------
    xBits : np.array of int
        Array of bits (0 and 1), with the most significant bit first.

    Returns
    -------
    number : int
        Integer represented by the bits.

    Notes
    -----
    This is the inverse of :func:`decimal2bitarray`. The integer is
    :math:`\sum_{i=0}^{n-1} b_i\,2^{n-1-i}`, where :math:`b_i` are the :math:`n` bits.
    """
    number = 0

    for i in range(len(xBits)):
        number = number + xBits[i] * pow(2, len(xBits) - 1 - i)

    return number


@njit(cache=True)
def dotNumba(a, b):
    r"""
    Calculate the dot product of two 1D arrays in a Numba-compatible way.

    Parameters
    ----------
    a : np.array of shape (N,)
        First input array.
    b : np.array of shape (N,)
        Second input array.

    Returns
    -------
    result : complex
        Dot product of `a` and `b`.

    Notes
    -----
    The result is :math:`\sum_{n=1}^{N} a_nb_n`, without conjugation, as in :func:`numpy.dot`.
    Both arrays must have the same length. The result is always complex, in order to support
    complex-valued inputs.
    """
    return np.sum(a * b)


def ber2Qfactor(ber):
    r"""
    Convert a bit error rate (BER) to a Q factor in dB.

    Parameters
    ----------
    ber : float
        The bit error rate to be converted.

    Returns
    -------
    float
        The Q factor in dB, :math:`20\log_{10}Q`, corresponding to the input BER.

    Notes
    -----
    For a binary signal with Gaussian noise, the bit error rate is related to the
    Q-factor by :math:`\mathrm{BER} = \frac{1}{2}\mathrm{erfc}\left(Q/\sqrt{2}\right)`,
    which is inverted as

    .. math::
        Q = \sqrt{2}\,\mathrm{erfc}^{-1}(2\,\mathrm{BER}). \tag{1}

    The value returned is the Q-factor in dB, following the usual convention

    .. math::
        Q_{dB} = 20\log_{10}Q = 10\log_{10}Q^2, \tag{2}

    so that, e.g., :math:`\mathrm{BER} = 10^{-9}` corresponds to
    :math:`Q \approx 6` and :math:`Q_{dB} \approx 15.6` dB.
    """
    return 20 * np.log10(np.sqrt(2) * erfcinv(2 * ber))


@njit(cache=True)
def llr2bitProb(llr, prec=np.float32):
    r"""
    Convert LLRs to bit probabilities using a numerically stable sigmoid.

    Parameters
    ----------
    llr : np.array of shape (numSymb, numBits)
        Log-likelihood ratios (LLRs) of the bits.
    prec : data type, optional
        Precision of the output. The default is np.float32.

    Returns
    -------
    probs : np.array of shape (numSymb, numBits)
        Bit probabilities P(bit = 1).

    Notes
    -----
    With the log-likelihood ratio defined as
    :math:`\Lambda = \ln\left[P(b = 0)/P(b = 1)\right]`, the probability of the bit
    being equal to one is given by the logistic (sigmoid) function,

    .. math::
        P(b = 1) = \frac{1}{1 + e^{\Lambda}}. \tag{1}

    Eq. (1) is evaluated in a numerically stable way, which avoids the overflow of
    the exponential for LLRs of large magnitude.
    """
    n = llr.shape[0]
    k = llr.shape[1]
    probs = np.empty((n, k), dtype=prec)

    for i in range(n):
        for j in range(k):
            x = -llr[i, j]
            # Numerically stable sigmoid
            if x >= 0:
                z = np.exp(-x)
                probs[i, j] = 1.0 / (1.0 + z)
            else:
                z = np.exp(x)
                probs[i, j] = z / (1.0 + z)
    return probs
