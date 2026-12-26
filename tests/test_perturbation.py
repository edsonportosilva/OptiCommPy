# -*- coding: utf-8 -*-
"""
Test functions in the optic.models.perturbation module.

The first-order perturbation model is compared with a literal (loop by loop)
implementation of its equations, which is slow and used here as the reference.

"""

import numpy as np
import pytest
from scipy.constants import c as c_light

from optic.models import perturbation as pert
from optic.utils import parameters


def makeParam(**kwargs):
    base = dict(length=100, lspan=50, matrixOrder=3, Pin=2.0, Rs=32e9)
    base.update(kwargs)
    param = parameters()
    for key, value in base.items():
        setattr(param, key, value)
    return param


def qamSymbols(N, seed=0):
    rng = np.random.default_rng(seed)
    levels = np.array([-3, -1, 1, 3])
    return (rng.choice(levels, N) + 1j * rng.choice(levels, N)) / np.sqrt(10)


def referencePerturbation(coeffIFWM, coeffIXPM, coeffISPM, x, y, ind=None):
    """
    Literal implementation of the first-order perturbation model.

    For each symbol, the fields at the offsets of every coefficient are gathered in
    matrices (Xm = x[t+m], Xn = x[t+n], X_NplusM = x[t+m+n]), flattened, and the
    coefficients at the flat positions `ind` (all, by default) are applied. The XPM
    terms use the row L (n = 0) of coeffIXPM.
    """
    L = (coeffIFWM.shape[0] - 1) // 2
    D = 2 * L
    nOffsets = 2 * L + 1
    ind = np.arange(nOffsets**2) if ind is None else ind

    rows, cols = np.indices((nOffsets, nOffsets))
    mask1 = (rows == L).astype(float)  # row L
    cf = coeffIFWM.flatten()[ind]
    c1 = (coeffIXPM * mask1).flatten()[ind]

    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    y = y / np.sqrt(np.mean(np.abs(y) ** 2))
    N = len(x)
    px = np.zeros(N + 2 * D, dtype=complex)
    py = np.zeros(N + 2 * D, dtype=complex)
    px[D : D + N], py[D : D + N] = x, y

    # window index of the field x[t+m] (matrix Xm), x[t+n] (Xn) and x[t+m+n]
    idxM = (L + cols).flatten()[ind]
    idxN = (3 * L - rows).flatten()[ind]
    idxNM = (2 * L - rows + cols).flatten()[ind]

    dx, dy = np.zeros(N, complex), np.zeros(N, complex)
    phiX, phiY = np.zeros(N), np.zeros(N)
    for t in range(N):
        wx, wy = px[t : t + 2 * D + 1], py[t : t + 2 * D + 1]
        Xm, Xn, Xnm = wx[idxM], wx[idxN], wx[idxNM]
        Ym, Yn, Ynm = wy[idxM], wy[idxN], wy[idxNM]
        A1, A2 = np.abs(Xm) ** 2, np.abs(Ym) ** 2
        M1, M2 = Xn * np.conj(Xnm), Yn * np.conj(Ynm)
        current = np.abs(wx[D]) ** 2 + np.abs(wy[D]) ** 2
        phiX[t] = np.imag(np.dot(2 * A1 + A2, c1) + current * coeffISPM)
        phiY[t] = np.imag(np.dot(2 * A2 + A1, c1) + current * coeffISPM)
        dx[t] = np.dot((M1 + M2) * Xm, cf) + np.dot(M2 * Xm, c1)
        dy[t] = np.dot((M1 + M2) * Ym, cf) + np.dot(M1 * Ym, c1)

    return dx, dy, phiX, phiY


@pytest.fixture(scope="module")
def coefficients():
    _, coeffIFWM, coeffIXPM, coeffISPM = pert.calcPertCoeffMatrix(makeParam())
    return coeffIFWM, coeffIXPM, coeffISPM


def reducedIndexes(coefficients, coeffTol):
    """Flat indexes of the coefficients kept by the reduced-complexity model."""
    coeffIFWM, coeffIXPM, coeffISPM = coefficients
    L = (coeffIFWM.shape[0] - 1) // 2
    C = coeffIFWM + coeffIXPM
    C[L, L] = coeffISPM
    absC = np.abs(C).flatten()
    nKept = int(np.sum(20 * np.log10(absC / absC.max()) > coeffTol))

    return np.argsort(-absC)[:nKept], absC.size


def relError(out, ref):
    return max(np.abs(o - r).max() / np.abs(r).max() for o, r in zip(out, ref))


class TestFirstOrderPerturbation:
    def test_terms_add_up_to_the_additive_model(self, coefficients):
        # to first order, exp(j*phi) = 1 + j*phi and the additive-multiplicative model is the sum
        # over all (m, n) of C[m, n]*(x[n]*x[m+n]^* + y[n]*y[m+n]^*)*x[m]: Eqs. (3) and (5) of
        # Z. Tao, et al., J. Lightw. Technol., vol. 33, no. 10, pp. 2111-2119, 2015
        coeffIFWM, coeffIXPM, coeffISPM = coefficients
        L = (coeffIFWM.shape[0] - 1) // 2
        C = coeffIFWM + coeffIXPM
        C[L, L] = coeffISPM

        x, y = (s / np.sqrt(np.mean(np.abs(s) ** 2)) for s in (qamSymbols(50, 0), qamSymbols(50, 1)))
        dx, dy, phiX, phiY = pert.calcNLINperturbation(coeffIFWM, coeffIXPM, coeffISPM, x, y, np.complex128)

        px, py = np.pad(x, 2 * L), np.pad(y, 2 * L)
        t = np.arange(50) + 2 * L
        ref = np.zeros((2, 50), dtype=complex)
        for m in range(-L, L + 1):
            for n in range(-L, L + 1):
                s = px[t + n] * px[t + m + n].conj() + py[t + n] * py[t + m + n].conj()
                ref += C[L - n, m + L] * s * np.stack([px[t + m], py[t + m]])

        np.testing.assert_allclose(np.stack([dx + 1j * phiX * x, dy + 1j * phiY * y]), ref, rtol=1e-10)

    @pytest.mark.parametrize("N", [5, 40, 1500])
    def test_full_model_matches_the_reference(self, coefficients, N):
        x, y = qamSymbols(N, 0), qamSymbols(N, 1)

        out = pert.calcNLINperturbation(*coefficients, x, y, np.complex128)
        ref = referencePerturbation(*coefficients, x, y)

        assert [o.shape for o in out] == [(N,)] * 4
        assert relError(out, ref) < 1e-12

    def test_reduced_model_with_all_coefficients_is_the_full_model(self, coefficients):
        x, y = qamSymbols(100, 0), qamSymbols(100, 1)

        full = pert.calcNLINperturbation(*coefficients, x, y, np.complex128)
        *reduced, nCoeffs, _ = pert.calcNLINperturbationSimplified(
            *coefficients, x, y, -300, np.complex128
        )

        assert nCoeffs == coefficients[0].size
        for out, ref in zip(reduced, full):
            np.testing.assert_allclose(out, ref, rtol=1e-10)

    @pytest.mark.parametrize("coeffTol", [-10, -15, -30])
    def test_reduced_model_matches_the_reference(self, coefficients, coeffTol):
        x, y = qamSymbols(60, 0), qamSymbols(60, 1)
        out = pert.calcNLINperturbationSimplified(*coefficients, x, y, coeffTol, np.complex128)

        # the retained coefficients: those within coeffTol dB of the largest one
        ind, size = reducedIndexes(coefficients, coeffTol)
        nKept = len(ind)
        ref = referencePerturbation(*coefficients, x, y, ind)

        assert out[4] == nKept
        assert out[5] == pytest.approx(round(100 * (1 - nKept / size), 2))
        assert relError(out[:4], ref) < 1e-12

    def test_single_precision(self, coefficients):
        x, y = qamSymbols(200, 0), qamSymbols(200, 1)

        out = pert.calcNLINperturbation(*coefficients, x, y, np.complex64)
        ref = referencePerturbation(*coefficients, x, y)

        assert out[0].dtype == np.complex64 and out[1].dtype == np.complex64
        assert out[2].dtype == np.float64
        assert relError(out, ref) < 2e-5

    def test_xpm_terms_are_included(self, coefficients):
        """The XPM terms (row/column L of coeffIXPM) must contribute to every output."""
        coeffIFWM, coeffIXPM, coeffISPM = coefficients
        x, y = qamSymbols(100, 0), qamSymbols(100, 1)

        withXPM = pert.calcNLINperturbation(coeffIFWM, coeffIXPM, coeffISPM, x, y, np.complex128)
        without = pert.calcNLINperturbation(coeffIFWM, np.zeros_like(coeffIXPM), coeffISPM, x, y, np.complex128)

        for a, b in zip(withXPM, without):
            assert np.abs(a - b).max() > 1e-3 * np.abs(a).max()

    def test_inputs_are_not_modified(self, coefficients):
        coeffIFWM, coeffIXPM, coeffISPM = (np.copy(c) for c in coefficients)
        x, y = qamSymbols(50, 0) * 3, qamSymbols(50, 1) * 3
        x0, y0 = x.copy(), y.copy()

        pert.calcNLINperturbation(coeffIFWM, coeffIXPM, coeffISPM, x, y)
        pert.calcNLINperturbationSimplified(coeffIFWM, coeffIXPM, coeffISPM, x, y, -10)

        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(y, y0)
        for a, b in zip((coeffIFWM, coeffIXPM), coefficients):
            np.testing.assert_array_equal(a, b)

    def test_symbols_are_power_normalized(self, coefficients):
        x, y = qamSymbols(100, 0), qamSymbols(100, 1)

        a = pert.calcNLINperturbation(*coefficients, x, y, np.complex128)
        b = pert.calcNLINperturbation(*coefficients, 5 * x, 0.2 * y, np.complex128)

        for u, v in zip(a, b):
            np.testing.assert_allclose(u, v, rtol=1e-12, atol=1e-14)


class TestTripletSums:
    @pytest.mark.parametrize("N", [1, 1017, 1018, 1019, 3000])
    def test_matches_the_direct_sums_with_arbitrary_coefficients(self, N):
        # N around the size of the blocks (1024 - 2*L), and coefficients without any symmetry
        L, pValues = 3, [-1, 0, 2]
        rng = np.random.default_rng(5)
        C = rng.normal(size=(3, 7, 7)) + 1j * rng.normal(size=(3, 7, 7))
        x, y = qamSymbols(N, 0), qamSymbols(N, 1)

        ref = np.zeros((2, N), dtype=complex)
        pad = 2 * L + 2
        t = np.arange(N) + pad
        px, py = np.pad(x, pad), np.pad(y, pad)
        for k, p in enumerate(pValues):
            for m in range(-L, L + 1):
                for n in range(-L, L + 1):
                    q = t + m + n + p
                    s = px[t + n] * px[q].conj() + py[t + n] * py[q].conj()
                    ref += C[k, L - n, m + L] * s * np.stack([px[t + m], py[t + m]])

        out = pert._tripletSums(C, pValues, x, y, np.complex128)
        np.testing.assert_allclose(out, ref, atol=1e-12 * max(np.abs(ref).max(), 1))

    @pytest.mark.parametrize("shift, expected", [(0, [1, 2, 3]), (1, [2, 3, 0]), (-2, [0, 0, 1])])
    def test_shift_with_zeros(self, shift, expected):
        np.testing.assert_array_equal(pert._shiftWithZeros(np.array([1, 2, 3]), shift), expected)


def propagatedPulsesCoefficients(L, tau, beta2, alpha, lspan, nSpans):
    """
    Power-weighted integrals obtained from the propagation of the pulses, without Eq. (6) of [1].

    At each position of the link, the Gaussian pulses are dispersed in the frequency domain, the
    product u(t - mT)*u(t - nT)*u(t - (m+n)T)^* is calculated, its dispersion is compensated, and
    the result is sampled at t = 0. Time in units of the symbol period.

    [1] Z. Tao, et al., J. Lightw. Technol., vol. 33, no. 10, pp. 2111-2119, 2015.
    """
    t = (np.arange(4096) - 2048) / 32
    omega = 2 * np.pi * np.fft.fftfreq(t.size, 1 / 32)
    pulses = {k: np.fft.fft(np.exp(-((t - k) ** 2) / (2 * tau**2))) for k in range(-2 * L, 2 * L + 1)}
    nodes, weights = np.polynomial.legendre.leggauss(60)
    offsets = range(-L, L + 1)

    integral = np.zeros((2 * L + 1, 2 * L + 1), dtype=complex)
    for span in range(nSpans):
        for node, weight in zip(nodes, weights):
            zLocal = lspan * (node + 1) / 2
            dispersion = np.exp(0.5j * beta2 * (span * lspan + zLocal) * omega**2)
            u = {k: np.fft.ifft(pulse * dispersion) for k, pulse in pulses.items()}
            for m in offsets:
                for n in offsets:
                    product = np.fft.fft(u[m] * u[n] * u[m + n].conj())
                    sample = np.fft.ifft(product * dispersion.conj())[2048]
                    integral[L - n, m + L] += weight * lspan / 2 * np.exp(-alpha * zLocal) * sample

    return integral


class TestPowerWeightedCoefficients:
    @pytest.mark.parametrize("tau, D", [(0.5, 17), (0.25, 17), (0.5, -8)])
    def test_matches_the_propagation_of_the_pulses(self, tau, D):
        L, Rs, lspan, nSpans, gamma = 2, 32e9, 30, 2, 1.3
        param = makeParam(
            powerWeighted=True, matrixOrder=L, pulseWidth=tau, D=D, Rs=Rs,
            lspan=lspan, length=nSpans * lspan, gamma=gamma, alpha=0.2, Fc=193.1e12,
        )  # fmt: skip
        C, _, _, _ = pert.calcPertCoeffMatrix(param)

        # D [ps/nm/km] = 1e-6 s/m^2, beta2 in T^2/km
        beta2 = -D * 1e-6 * (c_light / 193.1e12) ** 2 / (2 * np.pi * c_light) * 1e3 * Rs**2
        integral = propagatedPulsesCoefficients(L, tau, beta2, 0.2 / (10 * np.log10(np.e)), lspan, nSpans)
        ref = 1j * 8 / 9 * gamma * integral

        np.testing.assert_allclose(C, ref, atol=1e-6 * np.abs(ref).max())

    def test_tends_to_the_standard_coefficients_without_loss_and_with_large_dispersion(self):
        # the symbols interact mostly where the pulses are already strongly dispersed
        kwargs = dict(alpha=1e-9, D=100, pulseWidth=0.1, length=1000, matrixOrder=3)
        _, ifwm, ixpm, ispm = pert.calcPertCoeffMatrix(makeParam(**kwargs))
        _, ifwmW, ixpmW, ispmW = pert.calcPertCoeffMatrix(makeParam(powerWeighted=True, **kwargs))

        np.testing.assert_allclose(ifwmW, ifwm, atol=0.02 * np.abs(ifwm).max())
        np.testing.assert_allclose(ixpmW.imag, ixpm.imag, atol=0.02 * np.abs(ixpm).max())
        assert ispmW.imag == pytest.approx(ispm.imag, rel=0.05)

    def test_structure_of_the_matrices(self):
        L = 6
        C, ifwm, ixpm, ispm = pert.calcPertCoeffMatrix(makeParam(powerWeighted=True, matrixOrder=L))
        _, ifwmStd, ixpmStd, _ = pert.calcPertCoeffMatrix(makeParam(matrixOrder=L))

        np.testing.assert_array_equal(ifwm != 0, ifwmStd != 0)
        np.testing.assert_array_equal(ixpm != 0, ixpmStd != 0)
        np.testing.assert_array_equal(C, C[::-1, ::-1].T)  # C[m, n] = C[n, m]
        np.testing.assert_array_equal(C, C[::-1, ::-1])  # C[m, n] = C[-m, -n]
        assert C[L, L] == ispm

    @pytest.mark.parametrize("Rs, pulseWidth, length", [(32e9, 0.5, 800), (100e9, 0.2, 130)])
    def test_integration_converged(self, Rs, pulseWidth, length):
        # length = 130 km: the last span is shorter than the other ones
        T, lspan, L, alpha, beta2 = 1 / Rs, 50, 20, 0.046, -21.7e-24
        tau = pulseWidth * T
        args = (length, lspan, alpha, tau**2 / abs(beta2), (L * T) ** 2 / abs(beta2))
        offsets = np.arange(L + 1)

        results = []
        for options in ({}, dict(nNodes=40, maxPhase=5, maxStep=3)):
            z, weights = pert._linkQuadrature(*args, **options)
            results.append(
                pert._gaussianPulseKernel(offsets, offsets, beta2 * z / tau**2, weights, (T / tau) ** 2)
            )

        np.testing.assert_allclose(results[0], results[1], atol=1e-10 * np.abs(results[1]).max())

    def test_weights_integrate_the_power_profile(self):
        # 50 + 50 + 30 km
        alpha = 0.046
        z, weights = pert._linkQuadrature(130, 50, alpha, 11.0, 3e4)

        assert np.all((z > 0) & (z < 130)) and np.all(np.diff(z) > 0)
        expected = (2 * (1 - np.exp(-50 * alpha)) + 1 - np.exp(-30 * alpha)) / alpha
        assert weights.sum() == pytest.approx(expected, rel=1e-12)


def propagatedRRCCoefficients(L, P, rollOff, beta2, alpha, lspan, nSpans):
    """
    Integrals of the coefficients of RRC pulses, from the overlap of the pulses along the link.

    Literal implementation of the definition: the pulses are dispersed at each position, and the
    products g_0^* g_m g_n g_{m+n+p}^* are integrated. Time in units of the symbol period.
    """
    SpS, window = 4, 256
    f = np.fft.fftfreq(window * SpS, 1 / SpS)
    spectrum = pert._rrcSpectrum(f, rollOff) * SpS
    nodes, weights = np.polynomial.legendre.leggauss(40)

    integral = np.zeros((2 * P + 1, 2 * L + 1, 2 * L + 1), dtype=complex)
    for span in range(nSpans):
        for node, weight in zip(nodes, weights):
            zLocal = lspan * (node + 1) / 2
            dispersion = np.exp(0.5j * beta2 * (span * lspan + zLocal) * (2 * np.pi * f) ** 2)
            pulse = np.fft.ifft(spectrum * dispersion)
            g = {k: np.roll(pulse, k * SpS) for k in range(-2 * L - P, 2 * L + P + 1)}
            for p, m, n in np.ndindex(2 * P + 1, 2 * L + 1, 2 * L + 1):
                p, m, n = p - P, m - L, n - L
                overlap = np.sum(g[0].conj() * g[m] * g[n] * g[m + n + p].conj()) / SpS
                integral[p + P, L - n, m + L] += weight * lspan / 2 * np.exp(-alpha * zLocal) * overlap

    return integral


def referenceNeighborTerms(C, x, y):
    """Literal implementation of the sums of calcNLINneighborTerms, without the average power."""
    P, L = (C.shape[0] - 1) // 2, (C.shape[1] - 1) // 2
    N, pad = len(x), 2 * L + P
    t = np.arange(N) + pad
    x, y = (np.pad(s / np.sqrt(np.mean(np.abs(s) ** 2)), pad) for s in (x, y))

    dx, dy = np.zeros(N, complex), np.zeros(N, complex)
    for p, m, n in np.ndindex(2 * P + 1, 2 * L + 1, 2 * L + 1):
        p, m, n = p - P, m - L, n - L
        if p != 0:
            c = C[p + P, L - n, m + L]
            s = x[t + n] * x[t + m + n + p].conj() + y[t + n] * y[t + m + n + p].conj()
            dx += c * (s * x[t + m] - (2 * (m == -p) + (n == -p)) * x[t - p])
            dy += c * (s * y[t + m] - (2 * (m == -p) + (n == -p)) * y[t - p])

    return dx, dy


class TestRRCPulses:
    @pytest.mark.parametrize("rollOff, D", [(0.2, 17), (1.0, -8)])
    def test_coefficients_match_the_propagation_of_the_pulses(self, rollOff, D):
        L, P, lspan, nSpans, Rs, gamma = 2, 1, 40, 2, 32e9, 1.3
        param = makeParam(
            matrixOrder=L, nNeighbors=P, rollOff=rollOff, D=D, Rs=Rs,
            lspan=lspan, length=nSpans * lspan, gamma=gamma, alpha=0.2, Fc=193.1e12,
        )  # fmt: skip
        C = pert.calcPertCoeffRRC(param)

        beta2 = -D * 1e-6 * (c_light / 193.1e12) ** 2 / (2 * np.pi * c_light) * 1e3 * Rs**2
        integral = propagatedRRCCoefficients(L, P, rollOff, beta2, 0.2 / (10 * np.log10(np.e)), lspan, nSpans)
        ref = 1j * 8 / 9 * gamma * integral

        assert C.shape == (2 * P + 1, 2 * L + 1, 2 * L + 1)
        np.testing.assert_allclose(C, ref, atol=1e-5 * np.abs(ref).max())

    def test_symmetry_of_the_coefficients(self):
        C = pert.calcPertCoeffRRC(makeParam(matrixOrder=4, nNeighbors=2))

        np.testing.assert_array_equal(C, C[:, ::-1, ::-1].transpose(0, 2, 1))  # C_p[m, n] = C_p[n, m]
        np.testing.assert_allclose(C, C[::-1, ::-1, ::-1], atol=1e-12 * np.abs(C).max())  # C_p[m, n] = C_-p[-m, -n]

    @pytest.mark.parametrize("alpha", [0.0, 0.046])
    def test_efficiency_along_the_link(self, alpha):
        # 50 + 50 + 30 km, compared with the numerical integration
        phaseRate = np.array([[0.0, 0.01], [-0.3, 2 * np.pi / 50]])
        out = pert._fwmEfficiency(phaseRate, alpha, 50, 130)

        nodes, weights = np.polynomial.legendre.leggauss(60)
        ref = np.zeros((2, 2), dtype=complex)
        for zStart, size in ((0, 50), (50, 50), (100, 30)):
            for zLocal, weight in zip(size * (nodes + 1) / 2, size * weights / 2):
                ref += weight * np.exp(-alpha * zLocal + 1j * phaseRate * (zStart + zLocal))
        np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("N, L, P", [(40, 3, 1), (2500, 2, 2), (30, 1, 3)])
    def test_neighbor_terms_match_the_reference(self, N, L, P):
        rng = np.random.default_rng(3)
        shape = (2 * P + 1, 2 * L + 1, 2 * L + 1)
        C = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        x, y = 3 * qamSymbols(N, 0), qamSymbols(N, 1)
        if P > L:
            # the average of |x_m|^2 x_{-p} and the terms with m = -p are not in the sums
            C[[0, -1]] = 0

        ref = referenceNeighborTerms(C, x, y)

        assert relError(pert.calcNLINneighborTerms(C, x, y, np.complex128), ref) < 1e-12
        single = pert.calcNLINneighborTerms(C, x, y)
        assert single[0].dtype == np.complex64
        assert relError(single, ref) < 1e-5

    def test_perturbation_is_the_sum_of_the_terms(self):
        Ein = np.stack([qamSymbols(200, 0), qamSymbols(200, 1)], axis=1)
        kwargs = dict(pulseType="rrc", rollOff=0.1, prec=np.complex128, Pin=3.0, Fc=193.1e12)
        out = pert.perturbationNLIN(Ein.copy(), makeParam(nNeighbors=2, **kwargs))
        central = pert.perturbationNLIN(Ein.copy(), makeParam(nNeighbors=0, **kwargs))

        C = pert.calcPertCoeffRRC(makeParam(nNeighbors=2, rollOff=0.1, Fc=193.1e12))
        terms = pert._splitCoefficients(C[2])
        L = 3
        np.testing.assert_array_equal(terms[0] + terms[1] + terms[2] * (np.eye(7)[L][:, None] * np.eye(7)[L]), C[2])

        dx, dy = pert.calcNLINneighborTerms(C, Ein[:, 0], Ein[:, 1], np.complex128)
        _, _, phiX, phiY = pert.calcNLINperturbation(*terms, Ein[:, 0], Ein[:, 1], np.complex128)
        P = 0.5e-3 * 10**0.3
        neighbors = P**1.5 * np.stack([dx * np.exp(1j * P * phiX), dy * np.exp(1j * P * phiY)], axis=1)
        np.testing.assert_allclose(out, central + neighbors, atol=1e-12 * np.abs(out).max())

    def test_default_pulses_are_rrc_with_roll_off_of_1_percent(self):
        Ein = np.stack([qamSymbols(100, 0), qamSymbols(100, 1)], axis=1)
        default = pert.perturbationNLIN(Ein.copy(), makeParam())
        rrc = pert.perturbationNLIN(Ein.copy(), makeParam(pulseType="rrc", rollOff=0.01, nNeighbors=3))
        gaussian = pert.perturbationNLIN(Ein.copy(), makeParam(pulseType="gaussian"))

        np.testing.assert_array_equal(default, rrc)
        assert not np.allclose(default, gaussian, rtol=1e-2)

    def test_changes_in_the_result_do_not_affect_the_next_calls(self):
        # the integrals are kept in memory
        for function in (pert.calcPertCoeffRRC, pert.calcPertCoeffMatrix):
            first = function(makeParam(powerWeighted=True))
            first = [first] if isinstance(first, np.ndarray) else first[:3]
            copies = [c.copy() for c in first]
            for c in first:
                c[:] = 0
            second = function(makeParam(powerWeighted=True))
            second = [second] if isinstance(second, np.ndarray) else second[:3]
            for out, ref in zip(second, copies):
                np.testing.assert_array_equal(out, ref)

    def test_unknown_pulse_type(self):
        Ein = np.stack([qamSymbols(20, 0), qamSymbols(20, 1)], axis=1)
        assert pert.perturbationNLIN(Ein, makeParam(pulseType="sinc")) is None


class TestPerturbationNLIN:
    @pytest.mark.parametrize("mode", ["AM", "AMR"])
    def test_matches_the_reference(self, mode):
        Ein = np.stack([qamSymbols(120, 0), qamSymbols(120, 1)], axis=1)
        param = makeParam(pulseType="gaussian", mode=mode, coeffTol=-15, prec=np.complex128, Pin=3.0)

        out = pert.perturbationNLIN(Ein.copy(), param)

        # reference: the equations applied to the coefficients of the model
        # (calcPertCoeffMatrix defaults to Fc = 193.2 THz, perturbationNLIN to 193.1 THz)
        _, coeffIFWM, coeffIXPM, coeffISPM = pert.calcPertCoeffMatrix(makeParam(Fc=193.1e12))
        ind = reducedIndexes((coeffIFWM, coeffIXPM, coeffISPM), -15)[0] if mode == "AMR" else None
        dx, dy, phiX, phiY = referencePerturbation(coeffIFWM, coeffIXPM, coeffISPM, Ein[:, 0], Ein[:, 1], ind)
        P = 0.5 * 1e-3 * 10 ** (3.0 / 10)
        xn = Ein[:, 0] / np.sqrt(np.mean(np.abs(Ein[:, 0]) ** 2))
        yn = Ein[:, 1] / np.sqrt(np.mean(np.abs(Ein[:, 1]) ** 2))
        ref = np.stack(
            [
                np.sqrt(P) * xn * (np.exp(1j * P * phiX) - 1) + P**1.5 * dx * np.exp(1j * P * phiX),
                np.sqrt(P) * yn * (np.exp(1j * P * phiY) - 1) + P**1.5 * dy * np.exp(1j * P * phiY),
            ],
            axis=1,
        )

        assert out.shape == (120, 2)
        np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-15)

    def test_nonlinear_perturbation_vanishes_without_nonlinearity(self):
        Ein = np.stack([qamSymbols(100, 0), qamSymbols(100, 1)], axis=1)

        out = pert.perturbationNLIN(Ein, makeParam(gamma=0.0, prec=np.complex128))

        assert np.abs(out).max() < 1e-30
