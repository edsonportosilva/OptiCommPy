"""Tests for the MIMO adaptive equalizer and for the synchronization of its reference."""
import numpy as np
import pytest

from optic.comm.modulation import grayMapping
from optic.dsp.core import (
    finddelay,
    firFilter,
    iqMixing,
    pnorm,
    pulseShape,
    symbolSync,
    upsample,
)
from optic.dsp.equalization import iqOrthogonalization, mimoAdaptEqualizer
from optic.dsp.synchronization import syncDataSequences
from optic.utils import parameters

SpS = 2
DELAY = 1000
DOMAINS = ["time", "freq"]


def rotation(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, -s], [s, c]])


def pdmSignal(mixing, nSymb=20000, M=16, sameSequence=True, seed=1, snr=25):
    """Two polarizations (optionally, delayed copies of one sequence) mixed by a 2x2 matrix."""
    rng = np.random.default_rng(seed)
    const = pnorm(grayMapping(M, "qam").astype(complex))
    s0 = rng.choice(const, nSymb)
    s1 = np.roll(s0, DELAY) if sameSequence else rng.choice(const, nSymb)
    symb = np.stack([s0, s1], axis=1)

    param = parameters()
    param.pulseType, param.SpS, param.nFilterTaps, param.rollOff = "rrc", SpS, 128, 0.1
    pulse = pulseShape(param)
    sig = pnorm(firFilter(pulse, firFilter(pulse, upsample(symb, SpS))))
    noise = rng.normal(size=sig.shape) + 1j * rng.normal(size=sig.shape)
    sig = sig @ np.asarray(mixing).T + np.sqrt(10 ** (-snr / 10) / 2) * noise
    return pnorm(sig), symb


def equalize(sig, ref, **kwargs):
    param = parameters()
    param.M, param.SpS, param.prgsBar = 16, SpS, False
    for name, value in kwargs.items():
        setattr(param, name, value)
    return mimoAdaptEqualizer(sig, param, ref)


def snrPerMode(out, ref):
    """SNR [dB] with respect to the reference, after the removal of a constant complex gain."""
    half = slice(len(ref) // 2, len(ref) - 500)
    out, ref = out[half], ref[half]
    gain = np.sum(out * ref.conj(), axis=0) / np.sum(np.abs(ref) ** 2, axis=0)
    err = np.mean(np.abs(out - gain * ref) ** 2, axis=0)
    return 10 * np.log10(np.abs(gain) ** 2 / err)


class TestReferenceSync:
    # both received modes are dominated by the first transmitted tributary
    mixing = np.array([[1, 0.7], [1, -0.7]])

    @pytest.mark.parametrize("sameSequence", [True, False])
    def test_received_modes_get_distinct_tributaries(self, sameSequence):
        sig, symb = pdmSignal(self.mixing, sameSequence=sameSequence)
        ref = symbolSync(sig, symb, SpS)
        found = [[np.allclose(ref[:, n], symb[:, m]) for m in range(2)] for n in range(2)]
        assert sorted(map(tuple, found)) == [(False, True), (True, False)]

    @pytest.mark.parametrize("domain", DOMAINS)
    @pytest.mark.parametrize("sameSequence", [True, False])
    def test_darde_recovers_both_tributaries(self, domain, sameSequence):
        sig, symb = pdmSignal(self.mixing, sameSequence=sameSequence)
        ref = symbolSync(sig, symb, SpS)
        out = equalize(
            sig, ref, alg=["da-rde"], mu=[1e-3], L=[len(symb)], numIter=3, domain=domain
        )
        assert np.all(snrPerMode(out, ref) > 17)
        assert np.abs(np.vdot(pnorm(out[:, 0]), pnorm(out[:, 1]))) / len(out) < 0.2

    def test_tributaries_with_a_short_relative_delay_are_distinguished(self):
        _, symb = pdmSignal(np.eye(2))
        s0 = symb[:, 0]
        tx = np.stack([s0, np.roll(s0, 5)], axis=1)
        main = np.stack([np.roll(s0, 1), np.roll(s0, 4)], axis=1)
        rx = main + 0.5 * np.stack([np.roll(s0, 5), s0], axis=1)
        np.testing.assert_allclose(symbolSync(rx, tx, 1), main)

    def test_same_tributary_in_all_received_modes_is_preserved(self):
        _, symb = pdmSignal(np.eye(2))
        rx = symb[:, [0, 0]]
        np.testing.assert_allclose(symbolSync(rx, symb, 1), rx)

    @pytest.mark.parametrize("reference", ["symbols", "signal"])
    @pytest.mark.parametrize("sameSequence", [True, False])
    def test_syncDataSequences_with_periodic_oversampled_reference(self, reference, sameSequence):
        # the received signal spans several periods of the transmitted sequence
        SpS, nSymb, delay = 8, 2048, 500
        rng = np.random.default_rng(7)
        const = pnorm(grayMapping(16, "qam").astype(complex))
        s0 = rng.choice(const, nSymb)
        s1 = np.roll(s0, delay) if sameSequence else rng.choice(const, nSymb)
        symb = np.stack([s0, s1], axis=1)

        param = parameters()
        param.pulseType, param.SpS, param.nFilterTaps, param.rollOff = "rrc", SpS, 256, 0.1
        param.constType, param.M, param.reference = "qam", 16, reference
        wave = firFilter(pulseShape(param), np.tile(upsample(symb, SpS), (3, 1)))
        wave = wave[nSymb * SpS : 2 * nSymb * SpS]
        rx = np.roll(np.tile(wave, (3, 1)), 40, axis=0) @ self.mixing.T

        sync, _ = syncDataSequences(rx, symb if reference == "symbols" else wave, param)

        # each synchronized waveform matches a different tributary of the received signal
        tribs = pnorm(np.roll(np.tile(wave, (3, 1)), 40, axis=0))
        gain = np.abs(pnorm(sync).conj().T @ tribs) / len(sync)
        assert np.all(np.sort(gain, axis=1)[:, 1] > 0.98)
        assert set(np.argmax(gain, axis=1)) == {0, 1}

    def test_real_mode_undoes_different_rotations_in_swapped_modes(self):
        rng = np.random.default_rng(3)
        symb = rng.choice([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], size=(4000, 2))
        rx = np.stack([1j * symb[:, 1], -symb[:, 0]], axis=1)
        rx = np.roll(rx, 13, axis=0)
        np.testing.assert_allclose(symbolSync(rx, symb, 1, mode="real"), rx, atol=1e-6)

    def test_finddelay_for_sequences_of_different_lengths(self):
        x = np.random.default_rng(4).normal(size=1000)
        assert finddelay(x, x[100:600]) == 100
        assert finddelay(x[100:600], x) == -100


@pytest.mark.parametrize("domain", DOMAINS)
class TestMimoAdaptEqualizer:
    @pytest.mark.parametrize("sameSequence", [True, False])
    @pytest.mark.parametrize("deg", [0, 30, 60, 90])
    def test_darde_follows_the_reference_for_any_rotation(self, domain, deg, sameSequence):
        sig, symb = pdmSignal(rotation(deg), sameSequence=sameSequence)
        out = equalize(
            sig, symb, alg=["da-rde"], mu=[1e-3], L=[len(symb)], numIter=3, domain=domain
        )
        assert np.all(snrPerMode(out, symb) > 20)

    @pytest.mark.parametrize("alg, mu", [("nlms", 1e-2), ("rls", 0), ("da-rde", 1e-3)])
    @pytest.mark.parametrize("nTaps", [15, 16])
    def test_single_stage_parameters_as_scalars(self, domain, alg, mu, nTaps):
        sig, symb = pdmSignal(rotation(20))
        out = equalize(sig, symb, alg=alg, mu=mu, nTaps=nTaps, lambdaRLS=0.999, domain=domain)
        assert out.shape == symb.shape
        assert np.all(snrPerMode(out, symb) > 20)

    @pytest.mark.parametrize("stage2", ["cma", "rde", "dd-lms", "dd-rls", "static"])
    def test_second_stage_keeps_the_convergence(self, domain, stage2):
        sig, symb = pdmSignal(rotation(20))
        out = equalize(
            sig, symb, alg=["nlms", stage2], mu=[1e-2, 1e-4], L=[8000, 12000],
            numIter=3, lambdaRLS=0.999, domain=domain,
        )
        assert np.all(snrPerMode(out, symb) > 20)

    def test_initial_coefficients_can_be_provided(self, domain):
        sig, symb = pdmSignal(rotation(20))
        kwargs = dict(alg="nlms", mu=1e-2, domain=domain, returnResults=True)
        _, H, _, _ = equalize(sig, symb, **kwargs)
        out, H2, _, _ = equalize(sig, symb, H=H, **{**kwargs, "alg": "static"})
        np.testing.assert_allclose(H, H2)
        assert np.all(snrPerMode(out, symb) > 20)

    def test_nlms_handles_input_without_energy(self, domain):
        sig, symb = pdmSignal(rotation(20))
        sig[4000:4100] = 0
        out = equalize(sig, symb, alg="nlms", mu=1e-2, domain=domain)
        assert np.all(snrPerMode(out, symb) > 20)

    @pytest.mark.parametrize("alg", ["nlms", "da-rde", "rls"])
    def test_data_aided_algorithms_require_a_reference(self, domain, alg, caplog):
        sig, _ = pdmSignal(np.eye(2), nSymb=2000)
        assert equalize(sig, None, alg=alg, mu=1e-3, domain=domain) is None
        assert "symbRef is required" in caplog.text

    def test_invalid_parameters_are_logged(self, domain, caplog):
        sig, symb = pdmSignal(np.eye(2), nSymb=2000)
        assert equalize(sig, symb, alg="nlms", mu=1e-3, domain=domain + "_") is None
        assert "param.domain" in caplog.text
        stages = {"alg": ["nlms", "dd-lms"], "mu": [1e-3], "L": [1000, 1000]}
        assert equalize(sig, symb, domain=domain, **stages) is None
        assert "param.L and param.mu" in caplog.text
        assert equalize(sig, symb, alg="lms", mu=1e-3, domain=domain) is None
        assert "Invalid param.alg" in caplog.text
        if domain == "freq":
            assert equalize(sig, symb, alg="nlms", mu=1e-3, nTaps=15, Nfft=8) is None
            assert "param.Nfft" in caplog.text

    def test_cma_radius_accounts_for_the_constellation_shaping(self, domain):
        # static and ideal channel: errSq is the squared deviation from the CMA radius
        M, shaping = 64, 0.05
        const = grayMapping(M, "qam").astype(complex)
        px = np.exp(-shaping * np.abs(const) ** 2)
        px /= px.sum()
        const /= np.sqrt(np.sum(px * np.abs(const) ** 2))
        symb = np.random.default_rng(5).choice(const, size=(4000, 1), p=px)
        param = parameters()
        param.alg, param.mu, param.M, param.shapingFactor = "cma", 0, M, shaping
        param.SpS, param.nTaps, param.prgsBar, param.domain = 1, 5, False, domain
        param.returnResults = True
        _, _, errSq, _ = mimoAdaptEqualizer(symb, param)
        radius = np.sum(px * np.abs(const) ** 4)
        expected = np.abs(radius - np.abs(symb[:, 0]) ** 2) ** 2
        np.testing.assert_allclose(errSq[0], expected, atol=1e-3)


@pytest.mark.parametrize("alg", ["gsop", "lowdin", "ellipse"])
class TestIqOrthogonalization:
    # (amplitude imbalance [dB], phase imbalance [rad]) of each received mode
    iqImb = [(1.0, np.deg2rad(8)), (-0.7, np.deg2rad(-5))]

    def impair(self, sig):
        out = sig.astype(complex)
        for k in range(sig.shape[1]):
            param = parameters()
            param.ampImb, param.phaseImb = self.iqImb[k]
            param.Fs = 1
            out[:, k] = iqMixing(out[:, k], param)
        return out

    def compensate(self, sig, alg, **kwargs):
        param = parameters()
        param.alg = alg
        for name, value in kwargs.items():
            setattr(param, name, value)
        return iqOrthogonalization(sig, param)

    @staticmethod
    def imageRejection(out, ref):
        """Power ratio [dB] between ref and its conjugate image in out."""
        basis = np.stack([ref, ref.conj()], axis=1)
        a, b = np.linalg.lstsq(basis, out, rcond=None)[0]
        return 20 * np.log10(np.abs(a) / np.abs(b))

    @pytest.mark.parametrize("M", [4, 16, 64])
    def test_estimates_and_compensates_the_imbalance_of_each_mode(self, alg, M):
        ideal, _ = pdmSignal(rotation(30), nSymb=60000, M=M, sameSequence=False)
        rx = self.impair(ideal)
        out, ampImb, phaseImb = self.compensate(rx, alg, returnResults=True)
        for k, (amp, phase) in enumerate(self.iqImb):
            assert ampImb[k] == pytest.approx(amp, abs=0.1)
            assert np.rad2deg(phaseImb[k]) == pytest.approx(np.rad2deg(phase), abs=0.6)
            assert self.imageRejection(rx[:, k], ideal[:, k]) < 25
            assert self.imageRejection(out[:, k], ideal[:, k]) > 38

    def test_output_is_orthogonal_and_preserves_the_power(self, alg):
        ideal, _ = pdmSignal(rotation(30), nSymb=60000, sameSequence=False)
        rx = 0.01 * self.impair(ideal)
        out = self.compensate(rx, alg)
        np.testing.assert_allclose(
            np.mean(np.abs(out) ** 2, axis=0), np.var(rx, axis=0), rtol=1e-3
        )
        tol = 0.02 if alg == "ellipse" else 1e-9
        circularity = np.mean(out**2, axis=0) / np.mean(np.abs(out) ** 2, axis=0)
        assert np.all(np.abs(circularity) < tol)

    def test_constant_envelope_signal_with_dc_offset(self, alg):
        # beating between two lasers: the samples describe an ellipse in the IQ plane
        ideal = np.exp(2j * np.pi * 0.01 * np.arange(10000)).reshape(-1, 1)
        out, ampImb, phaseImb = self.compensate(
            self.impair(ideal) + (0.2 - 0.1j), alg, returnResults=True
        )
        assert ampImb[0] == pytest.approx(self.iqImb[0][0], abs=1e-6)
        assert phaseImb[0] == pytest.approx(self.iqImb[0][1], abs=1e-6)
        assert np.ptp(np.abs(out)) < 1e-6

    def test_dc_component_can_be_preserved(self, alg):
        ideal = np.exp(2j * np.pi * 0.01 * np.arange(10000))
        out = self.compensate(ideal + 0.3, alg, removeDC=False)
        np.testing.assert_allclose(out, ideal + 0.3, atol=1e-6)

    def test_improves_the_performance_of_a_strictly_linear_equalizer(self, alg):
        ideal, symb = pdmSignal(rotation(30), nSymb=40000, sameSequence=False)
        rx = self.impair(ideal)
        snr = [
            snrPerMode(equalize(sig, symb, alg="nlms", mu=5e-3, numIter=2), symb)
            for sig in (rx, self.compensate(rx, alg), ideal)
        ]
        assert np.all(snr[1] > snr[0] + 2)
        assert np.all(snr[1] > snr[2] - 0.3)

    def test_shape_and_dtype_are_preserved(self, alg):
        ideal, _ = pdmSignal(np.eye(2), nSymb=4000)
        rx = self.impair(ideal).astype(np.complex64)
        original = rx.copy()
        out, out1D = self.compensate(rx, alg), self.compensate(rx[:, 0], alg)
        assert (out.shape, out.dtype) == (rx.shape, rx.dtype)
        assert out1D.shape == (len(rx),)
        np.testing.assert_allclose(out1D, out[:, 0], rtol=1e-5)
        np.testing.assert_array_equal(rx, original)

    def test_invalid_inputs_are_logged(self, alg, caplog):
        assert self.compensate(np.ones(10, dtype=complex), alg + "_") is None
        assert "param.alg" in caplog.text
        assert self.compensate(np.ones(10), alg) is None
        assert "complex-valued" in caplog.text

    @pytest.mark.parametrize("shape", ["line", "hyperbola"])
    def test_mode_is_preserved_if_the_imbalance_cannot_be_estimated(self, alg, shape, caplog):
        ideal, _ = pdmSignal(np.eye(2), nSymb=2000)
        rx = self.impair(ideal)
        t = np.random.default_rng(0).uniform(-2, 2, len(rx))
        if shape == "line":
            rx[:, 0] = t * (1 + 1j)
        else:
            if alg != "ellipse":
                pytest.skip("only the ellipse fitting depends on the shape")
            rx[:, 0] = np.sign(t) * np.cosh(t) + 1j * np.sinh(t)
        out, ampImb, phaseImb = self.compensate(rx, alg, returnResults=True)
        assert "mode 0 was not compensated" in caplog.text
        np.testing.assert_array_equal(out[:, 0], rx[:, 0])
        np.testing.assert_array_equal(np.isnan(ampImb), [True, False])
        np.testing.assert_array_equal(np.isnan(phaseImb), [True, False])
        assert not np.allclose(out[:, 1], rx[:, 1])
