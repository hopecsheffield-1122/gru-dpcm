"""Tests for quantizers.py and the Q / Q^-1 blocks in dpcm_structure.py.

Written in a separate chat from the one that wrote the code under test.
Each section has two kinds of test:
  REFERENCE  the code agrees with something it was not derived from
             (librosa, spkit, a closed form from the textbook, a published table)
  BREAK      push the component past where it works and assert HOW it fails

Run from the repo root:
  .venv/bin/python -m pytest scripts/tests/test_quantizers.py -v

Layout: this file is in scripts/tests/, the code under test in scripts/src/.
(It also finds scripts/src/ if this file is in a tests/ folder at the repo root.)

Needs: pytest, librosa, spkit (references only; the project code does not import them).

Refs: Ch4, Ch5 = Ogunfunmi & Narasimha, Principles of Speech Coding.
      Sayood = K. Sayood, Introduction to Data Compression, 3rd ed., Chapter 9.
      Jayant = N. S. Jayant, BSTJ 52(7), 1973, "Adaptive Quantization With a One-Word Memory".
Project files the reference values were read from: Uniform_Quantizer.pdf
(Sayood pp. 233-244, Table 9.3) and Jayant.pdf (Sayood pp. 247-253, Example
9.5.3, Table 9.5, Example 9.5.4).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")          # spkit's own SyntaxWarnings on import
    import librosa
    import spkit

_HERE = Path(__file__).resolve().parent
_CANDIDATES = [_HERE.parent / "src", _HERE.parent / "scripts" / "src"]
_SRC = next((c for c in _CANDIDATES if (c / "quantizers.py").exists()), None)
if _SRC is None:
    raise FileNotFoundError("quantizers.py not found in: " + ", ".join(str(c) for c in _CANDIDATES))
sys.path.insert(0, str(_SRC))
import dpcm_structure as ds  # noqa: E402
import quantizers as q  # noqa: E402
from dpcm_structure import Dequantizer, Quantizer  # noqa: E402

BITS = (2, 3, 4, 5)
V_VALUES = (1.0, 0.25, 0.05)
ALPHA = 0.7
# Jayant multiplier tables the tests run with: the published one and the Eq. 4.94 one.
JAYANT_CASES = [(src, bits) for src in ("1973", "eq494") for bits in BITS]


def jtable(src, bits):
    return q.JAYANT_1973_DPCM[bits] if src == "1973" else q.multipliers_eq494(bits, ALPHA)


def qparam_for(name, bits):
    """A legal qparam for any law: V = 1 for the fixed laws, the 1973 table for jayant."""
    return q.JAYANT_1973_DPCM[bits] if name == "jayant" else 1.0


# ====================================================================== helpers
def laplacian_grid(n, sigma=1.0):
    """n samples at the quantiles of a zero-mean Laplacian, std sigma.
    Deterministic, so a measured MSE has no sampling noise."""
    u = (np.arange(n) + 0.5) / n - 0.5
    return -sigma * np.sign(u) * np.log(1 - 2 * np.abs(u)) / np.sqrt(2)


def shuffled(x, seed=0):
    return x[np.random.default_rng(seed).permutation(len(x))]


def run_q(name, bits, qparam, d):
    """Q on d, then a SEPARATE Q^-1 that is given the codes and nothing else.
    Returns codes, dq, and the step each side used for every sample."""
    quant = Quantizer(name, bits, qparam)
    codes, q_steps = [], []
    for v in d:
        q_steps.append(quant.step)
        codes.append(quant.quantize(float(v)))
    deq = Dequantizer(name, bits, qparam)
    dq, d_steps = [], []
    for c in codes:
        d_steps.append(deq.step)
        dq.append(deq.dequantize(c))
    return np.array(codes), np.array(dq), np.array(q_steps), np.array(d_steps)


def snr_db(x, y):
    return 10 * np.log10(np.sum(x ** 2) / np.sum((x - y) ** 2))


def speech_like(n=4000, seed=1):
    """AR(1) noise with an envelope: silence, quiet, loud, overload burst
    (peaks above 1.0), silence. Exercises both step limits and overload."""
    rng = np.random.default_rng(seed)
    e = rng.laplace(size=n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.9 * x[i - 1] + e[i]
    x /= np.std(x)
    env = np.concatenate([np.zeros(n // 5), np.full(n // 5, 0.003), np.full(n // 5, 0.15),
                          np.full(n // 5, 1.5), np.zeros(n - 4 * (n // 5))])
    return x * env


# ====================================================================== mu-law
class TestMuLaw:
    @pytest.mark.parametrize("v", V_VALUES)
    def test_reference_compress_matches_librosa(self, v):
        x = np.linspace(-v, v, 2001)
        ours = np.array([q.mulaw_compress(float(t), v) for t in x]) / v
        ref = librosa.mu_compress(x / v, mu=255, quantize=False)
        assert np.max(np.abs(ours - ref)) < 1e-12

    @pytest.mark.parametrize("v", V_VALUES)
    def test_reference_expand_matches_librosa(self, v):
        y = np.linspace(-v, v, 2001)
        ours = np.array([q.mulaw_expand(float(t), v) for t in y]) / v
        ref = librosa.mu_expand(y / v, mu=255.0, quantize=False)
        assert np.max(np.abs(ours - ref)) < 1e-12

    def test_reference_slope_at_origin(self):
        """Companding advantage of Eq. 4.33: F'(0) = mu / ln(1 + mu) = 45.99."""
        slope = q.mulaw_compress(1e-9, 1.0) / 1e-9
        assert slope == pytest.approx(255 / np.log(256), rel=1e-6)
        assert slope == pytest.approx(45.99, abs=0.01)

    def test_break_overload_clips_where_librosa_raises(self):
        """Above V the compressor saturates at V. librosa refuses the same input."""
        assert q.mulaw_compress(1.5, 1.0) == q.mulaw_compress(1.0, 1.0) == pytest.approx(1.0)
        assert q.mulaw_compress(-7.0, 1.0) == pytest.approx(-1.0)
        with pytest.raises(librosa.util.exceptions.ParameterError):
            librosa.mu_compress(np.array([1.5]), mu=255, quantize=False)

    def test_break_round_trip_fails_only_by_clipping(self):
        for x in np.linspace(-1, 1, 401):
            assert q.mulaw_expand(q.mulaw_compress(float(x), 1.0), 1.0) == pytest.approx(x, abs=1e-12)
        assert q.mulaw_expand(q.mulaw_compress(1.5, 1.0), 1.0) == pytest.approx(1.0)   # 1.5 comes back as V

    def test_break_expand_does_not_clip(self):
        """The expandor extrapolates past V (1.2 V -> about 3 V). It relies on
        Q^-1 never handing it a level above V; test_top_level_below_v checks that."""
        assert q.mulaw_expand(1.2, 1.0) > 3.0


# ====================================================================== A-law
class TestALaw:
    @staticmethod
    def spkit_alaw(x, companding):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return spkit.A_law(np.asarray(x, dtype=float).copy(), A=87.6, companding=companding)

    @pytest.mark.parametrize("v", V_VALUES)
    def test_reference_compress_matches_spkit(self, v):
        x = np.linspace(-v, v, 2001)
        ours = np.array([q.alaw_compress(float(t), v) for t in x]) / v
        assert np.max(np.abs(ours - self.spkit_alaw(x / v, True))) < 1e-12

    @pytest.mark.parametrize("v", V_VALUES)
    def test_reference_expand_matches_spkit(self, v):
        y = np.linspace(-v, v, 2001)
        ours = np.array([q.alaw_expand(float(t), v) for t in y]) / v
        assert np.max(np.abs(ours - self.spkit_alaw(y / v, False))) < 1e-12

    def test_reference_slope_at_origin(self):
        """Companding advantage of Eq. 4.40: F'(0) = A / (1 + ln A) = 16.0."""
        slope = q.alaw_compress(1e-9, 1.0) / 1e-9
        assert slope == pytest.approx(87.6 / (1 + np.log(87.6)), rel=1e-12)
        assert slope == pytest.approx(16.0, abs=0.01)

    @pytest.mark.parametrize("v", V_VALUES)
    def test_break_continuous_at_the_linear_log_joint(self, v):
        """The two branches of Eq. 4.40 meet at d = V/A, y = V/(1 + ln A).
        A wrong branch condition shows up as a jump here."""
        joint, c = v / 87.6, 1 + np.log(87.6)
        below = q.alaw_compress(joint * (1 - 1e-12), v)
        above = q.alaw_compress(joint * (1 + 1e-12), v)
        assert below == pytest.approx(v / c, rel=1e-10)
        assert above == pytest.approx(v / c, rel=1e-10)
        yj = v / c
        assert q.alaw_expand(yj * (1 - 1e-12), v) == pytest.approx(joint, rel=1e-10)
        assert q.alaw_expand(yj * (1 + 1e-12), v) == pytest.approx(joint, rel=1e-10)

    def test_break_overload_clips_where_spkit_asserts(self):
        assert q.alaw_compress(1.5, 1.0) == q.alaw_compress(1.0, 1.0) == pytest.approx(1.0)
        assert q.alaw_compress(-7.0, 1.0) == pytest.approx(-1.0)
        with pytest.raises(AssertionError):
            self.spkit_alaw([1.5], True)

    def test_break_round_trip_fails_only_by_clipping(self):
        for x in np.linspace(-1, 1, 401):
            assert q.alaw_expand(q.alaw_compress(float(x), 1.0), 1.0) == pytest.approx(x, abs=1e-12)
        assert q.alaw_expand(q.alaw_compress(1.5, 1.0), 1.0) == pytest.approx(1.0)

    def test_break_expand_does_not_clip(self):
        assert q.alaw_expand(1.2, 1.0) > 2.9


# ====================================================================== all three fixed laws
FIXED = ("mulaw", "alaw", "uniform")


class TestFixedLawsInQ:
    @pytest.mark.parametrize("name", FIXED)
    def test_break_compress_is_scalar_only(self, name):
        """The laws take one sample. An array raises; it is not silently
        mis-handled."""
        fn = {"mulaw": q.mulaw_compress, "alaw": q.alaw_compress, "uniform": q.uniform_compress}[name]
        with pytest.raises(ValueError):
            fn(np.array([0.1, 0.2]), 1.0)

    @pytest.mark.parametrize("name", q.QUANTIZERS)
    def test_break_nan_raises_and_emits_no_code(self, name):
        quant = Quantizer(name, 4, qparam_for(name, 4))
        with pytest.raises(ValueError, match="NaN"):
            quant.quantize(float("nan"))

    @pytest.mark.parametrize("name", FIXED)
    @pytest.mark.parametrize("bits", BITS)
    def test_break_overload_pins_to_the_end_codes(self, name, bits):
        """10 V in, top code out; -10 V in, code 0 out. Codes never leave
        0 .. 2^bits - 1, and the overload error is d minus the top level."""
        codes, dq, _, _ = run_q(name, bits, 1.0, [10.0, -10.0, 1.0, -1.0])
        assert list(codes) == [2 ** bits - 1, 0, 2 ** bits - 1, 0]
        assert dq[0] == dq[2] and dq[1] == dq[3] == -dq[0]

    @pytest.mark.parametrize("name", FIXED)
    @pytest.mark.parametrize("bits", BITS)
    def test_top_level_below_v(self, name, bits):
        """Largest value Q^-1 can output is below V, so expand() is never
        asked to extrapolate. For uniform it is exactly V - step/2."""
        top = Dequantizer(name, bits, 1.0).dequantize(2 ** bits - 1)
        assert 0 < top < 1.0
        if name == "uniform":
            assert top == 1.0 - 1.0 / 2 ** bits

    def test_break_companded_top_cell_is_wide(self):
        """4 bits, V = 1: everything from the last decision level up to V
        decodes to about 0.71. That is the price of the fine steps near zero."""
        assert Dequantizer("mulaw", 4, 1.0).dequantize(15) == pytest.approx(0.706, abs=0.001)
        assert Dequantizer("alaw", 4, 1.0).dequantize(15) == pytest.approx(0.710, abs=0.001)

    @pytest.mark.parametrize("name", q.QUANTIZERS)
    @pytest.mark.parametrize("bits", BITS)
    def test_break_midrise_has_no_zero_output(self, name, bits):
        """d = 0 goes to the first POSITIVE level; the smallest negative d goes
        to the first negative level. No code decodes to 0 (idle-channel noise)."""
        qp = qparam_for(name, bits)
        half = 2 ** bits // 2
        assert Quantizer(name, bits, qp).quantize(0.0) == half
        assert Quantizer(name, bits, qp).quantize(-0.0) == half
        assert Quantizer(name, bits, qp).quantize(-1e-300) == half - 1
        for code in range(2 ** bits):
            assert Dequantizer(name, bits, qp).dequantize(code) != 0.0

    @pytest.mark.parametrize("bits", BITS)
    def test_break_not_odd_symmetric_exactly_on_a_decision_level(self, bits):
        """floor() puts a sample that sits exactly on a decision level into the
        cell above it, for both signs. So Q(-d) = -Q(d) everywhere except there."""
        step = 2.0 / 2 ** bits
        _, dq, _, _ = run_q("uniform", bits, 1.0, [0.3 * step, -0.3 * step, step, -step])
        assert dq[0] == -dq[1]                       # inside a cell: odd-symmetric
        assert dq[2] == 1.5 * step and dq[3] == -0.5 * step   # on the level: not

    @pytest.mark.parametrize("name", FIXED)
    @pytest.mark.parametrize("bits", BITS)
    def test_codes_are_monotonic_and_use_every_level(self, name, bits):
        codes, _, _, _ = run_q(name, bits, 1.0, np.linspace(-1, 1, 5001))
        assert np.all(np.diff(codes) >= 0)
        assert set(codes) == set(range(2 ** bits))

    @pytest.mark.parametrize("bad", [16, -1, 255])
    def test_break_out_of_range_code_is_refused(self, bad):
        with pytest.raises(ValueError, match="out of range"):
            Dequantizer("mulaw", 4, 1.0).dequantize(bad)

    @pytest.mark.parametrize("name", FIXED)
    @pytest.mark.parametrize("v", [0.0, -1.0, float("inf"), float("nan")])
    def test_break_bad_v_is_refused_at_construction(self, name, v):
        """V must be positive and finite. Refused when the law is built, in
        Q and in Q^-1, before any sample is processed."""
        for build in (q.Law, Quantizer, Dequantizer):
            with pytest.raises(ValueError, match="overload level V"):
                build(name, 4, v)

    @pytest.mark.parametrize("name", FIXED)
    def test_smallest_useful_v_is_accepted(self, name):
        assert q.Law(name, 4, q.LSB).first_step == 2 * q.LSB / 16


# ====================================================================== optimal step
# Sayood Table 9.3, Laplacian column (step in units of sigma, SNR in dB), read
# from the printed table in the project file Uniform_Quantizer.pdf, p. 240.
SAYOOD_TABLE_9_3_LAPLACIAN = {1: (1.414, 3.00), 2: (1.0873, 7.05), 3: (0.7309, 11.39),
                              4: (0.4609, 15.84), 5: (0.2799, 20.46)}


class TestOptimalStep:
    @pytest.mark.parametrize("bits", (1, 2, 3, 4, 5))
    def test_reference_sayood_table_9_3_step(self, bits):
        """The table is printed to 3 or 4 decimals; the function agrees to
        2.5e-4 (it gives 1.0874, 0.4610, 0.2800 where the table has 1.0873,
        0.4609, 0.2799)."""
        assert q.laplacian_optimal_step(bits) == pytest.approx(SAYOOD_TABLE_9_3_LAPLACIAN[bits][0], abs=2.5e-4)

    @pytest.mark.parametrize("bits", (1, 2, 3, 4, 5))
    def test_reference_sayood_table_9_3_snr_through_the_real_q(self, bits):
        """Sayood's SNR column comes from quantizing a million samples. Laplacian
        samples through Q and Q^-1 at the optimal step land within 0.3 dB of it
        (measured here: slightly ABOVE the table at every size)."""
        d = laplacian_grid(40_000)
        v = (2 ** bits // 2) * q.laplacian_optimal_step(bits)
        measured = snr_db(d, run_q("uniform", bits, v, d)[1])
        assert measured == pytest.approx(SAYOOD_TABLE_9_3_LAPLACIAN[bits][1], abs=0.3)
        assert measured > SAYOOD_TABLE_9_3_LAPLACIAN[bits][1]

    def test_reference_one_bit_closed_form(self):
        """Ch5 Eq. 5.43 / Table 5.4: the 1-bit output level is E|d| = sigma/F,
        F = sqrt(2) for a Laplacian. Midrise level = step/2, so step = sqrt(2) sigma,
        and the SNR is 10 log10(1 / (1 - 1/F^2)) = 3.01 dB."""
        assert q.laplacian_optimal_step(1) == pytest.approx(np.sqrt(2), rel=1e-6)
        d = laplacian_grid(100_000)
        _, dq, _, _ = run_q("uniform", 1, 1 * np.sqrt(2), d)      # V = half * step, half = 1
        assert snr_db(d, dq) == pytest.approx(3.01, abs=0.01)

    @pytest.mark.parametrize("bits", BITS)
    def test_reference_step_is_a_minimum_through_the_real_q(self, bits):
        """Independent of the integral in laplacian_optimal_step: push Laplacian
        samples through Q and Q^-1 and measure. MSE at the optimal step must be
        lower than at 0.9x and at 1.1x."""
        d = laplacian_grid(40_000)
        s, half = q.laplacian_optimal_step(bits), 2 ** bits // 2
        mse = {k: np.mean((d - run_q("uniform", bits, half * k * s, d)[1]) ** 2) for k in (0.9, 1.0, 1.1)}
        assert mse[1.0] < mse[0.9] and mse[1.0] < mse[1.1]

    @pytest.mark.parametrize("bits", BITS)
    def test_decoder_from_codes_only_and_step_never_moves(self, bits):
        """Optimal-step uniform quantizer = uniform law with V = half * step.
        Q^-1 gets only the codes. Its step, and Q's, must equal the design step
        at every sample, including through overload."""
        sigma = 0.05
        step = q.laplacian_optimal_step(bits) * sigma
        v = (2 ** bits // 2) * step
        assert q.Law("uniform", bits, v).first_step == step
        d = np.concatenate([shuffled(laplacian_grid(3000, sigma)), [50 * sigma, -50 * sigma, 0.0]])
        codes, dq, q_steps, d_steps = run_q("uniform", bits, v, d)
        assert np.all(q_steps == step) and np.all(d_steps == step)
        k = codes.astype(int) - 2 ** bits // 2
        assert np.array_equal(dq, (k + 0.5) * step)             # levels are (k + 1/2) step, nothing else
        assert np.max(np.abs(d[:-3] - dq[:-3])[np.abs(d[:-3]) <= v]) <= step / 2 + 1e-15   # granular error <= step/2

    @pytest.mark.parametrize("bits", BITS)
    def test_break_level_mismatch(self, bits):
        """A fixed step is optimal for ONE input level. Input 4x too large
        overloads, 4x too small falls into the bottom cells: both lose SNR.
        (This is the failure Jayant's adaptation removes; see TestJayant.)"""
        s, half = q.laplacian_optimal_step(bits), 2 ** bits // 2
        snr = {}
        for scale in (0.25, 1.0, 4.0):
            d = laplacian_grid(20_000, scale)
            snr[scale] = snr_db(d, run_q("uniform", bits, half * s, d)[1])
        assert snr[1.0] - snr[4.0] > 3.0
        assert snr[1.0] - snr[0.25] > 3.0


# ====================================================================== Jayant
class TestJayantTables:
    """The multiplier table is now an input. These test the three ways
    quantizers.py offers to get one, and the check on any table."""

    @pytest.mark.parametrize("bits", BITS)
    def test_reference_1973_table_has_the_right_shape(self, bits):
        m = q.JAYANT_1973_DPCM[bits]
        assert len(m) == 2 ** bits // 2
        assert m[0] < 1 < m[-1]
        assert all(b >= a for a, b in zip(m, m[1:]))             # never decreasing outward

    def test_reference_1973_table_second_transcription(self):
        """Jayant (1973), Table VIII, "Step-Size Multipliers for Illustrative
        Speech and Picture Signals", DPCM column, speech entries, B = 2 to 5.
        Second transcription, made on 2026-11-23 from the text layer of the
        Internet Archive scan:
          https://ia600408.us.archive.org/20/items/bstj52-7-1119/bstj52-7-1119_text.pdf
        That text layer is OCR and it was read by an automated tool, so this
        is two machine readings agreeing, not a check against the page image.
        The page image is in the same archive.org item (bstj52-7-1119)."""
        assert q.JAYANT_1973_DPCM[2] == (0.8, 1.6)
        assert q.JAYANT_1973_DPCM[3] == (0.9, 0.9, 1.25, 1.75)
        assert q.JAYANT_1973_DPCM[4] == (0.9, 0.9, 0.9, 0.9, 1.2, 1.6, 2.0, 2.4)
        assert q.JAYANT_1973_DPCM[5] == (0.9, 0.9, 0.9, 0.9, 0.95, 0.95, 0.95, 0.95,
                                         1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3)

    @pytest.mark.parametrize("bits", BITS)
    def test_reference_eq494_table(self, bits):
        """Eq. 4.94 by hand: M = sqrt(alpha + (1 - alpha) Q^2), Q = (|I| + 1/2) s."""
        s = q.laplacian_optimal_step(bits)
        m = q.multipliers_eq494(bits, ALPHA)
        assert isinstance(m, tuple) and len(m) == 2 ** bits // 2
        for i, mi in enumerate(m):
            assert mi == pytest.approx((ALPHA + (1 - ALPHA) * ((i + 0.5) * s) ** 2) ** 0.5, rel=1e-12)
        assert m[0] < 1 < m[-1] and all(b > a for a, b in zip(m, m[1:]))

    @pytest.mark.parametrize("alpha", [1.5, -0.5, 1.0000001, -1e-9, float("inf"), float("nan")])
    def test_break_eq494_refuses_bad_alpha(self, alpha):
        with pytest.raises(ValueError, match="alpha must be in"):
            q.multipliers_eq494(3, alpha)

    @pytest.mark.parametrize("bits", BITS)
    def test_break_eq494_alpha_one_gives_a_table_the_law_refuses(self, bits):
        """alpha = 1 is legal for Eq. 4.94 but makes every multiplier 1: the
        step could never move. The Law refuses that table."""
        m = q.multipliers_eq494(bits, 1.0)
        assert m == (1.0,) * (2 ** bits // 2)
        with pytest.raises(ValueError, match="innermost"):
            q.Law("jayant", bits, m)

    @pytest.mark.parametrize("bits", BITS)
    def test_eq494_alpha_zero_is_memoryless_and_accepted(self, bits):
        """alpha = 0: M = Q, the output level itself. Still a usable table."""
        s = q.laplacian_optimal_step(bits)
        m = q.multipliers_eq494(bits, 0.0)
        assert m == pytest.approx([(i + 0.5) * s for i in range(2 ** bits // 2)], rel=1e-12)
        q.Law("jayant", bits, m)

    def test_reference_from_exponents(self):
        """Sayood Eq. 9.24: M_k = gamma^(l_k)."""
        assert q.multipliers_from_exponents(2.0, (-1, 0, 1, 2)) == (0.5, 1.0, 2.0, 4.0)
        assert q.multipliers_from_exponents(1.1, (-1, 3)) == pytest.approx((1 / 1.1, 1.1 ** 3), rel=1e-12)
        assert q.multipliers_from_exponents(2.0, (-1.0, 2.0)) == (0.5, 4.0)      # whole-number floats are fine

    @pytest.mark.parametrize("gamma", [1.0, 0.9, 0.0, -2.0, float("nan")])
    def test_break_from_exponents_refuses_gamma_not_above_one(self, gamma):
        with pytest.raises(ValueError, match="gamma must be greater than 1"):
            q.multipliers_from_exponents(gamma, (-1, 1))

    def test_break_from_exponents_refuses_fractional_exponent(self):
        with pytest.raises(ValueError, match="exponents must be integers"):
            q.multipliers_from_exponents(2.0, (-1, 0.5))

    def test_reference_stability_product_by_hand(self):
        """Sayood Eq. 9.23: product of M_k^(P_k)."""
        assert q.stability_product((0.8, 1.6), (0.75, 0.25)) == pytest.approx(0.8 ** 0.75 * 1.6 ** 0.25, rel=1e-12)
        assert q.stability_product((0.5, 2.0), (0.5, 0.5)) == pytest.approx(1.0, rel=1e-12)   # balanced
        assert q.stability_product((0.9, 0.9, 1.25, 1.75), (1, 0, 0, 0)) == pytest.approx(0.9)   # all inner: shrinks
        assert q.stability_product((0.9, 0.9, 1.25, 1.75), (0, 0, 0, 1)) == pytest.approx(1.75)  # all outer: grows

    def test_break_stability_product_refuses_bad_input(self):
        with pytest.raises(ValueError, match="2 multipliers but 3 probabilities"):
            q.stability_product((0.8, 1.6), (0.5, 0.25, 0.25))
        with pytest.raises(ValueError, match="not 1"):
            q.stability_product((0.8, 1.6), (0.5, 0.25))


class TestJayantLaw:
    """What Law accepts as a table. All refusals happen when the law is built,
    in Q and in Q^-1, before any sample."""

    @pytest.mark.parametrize("bad", [
        (0.9, 0.9, 1.25),                    # one short
        (0.9, 0.9, 1.25, 1.75, 2.0),         # one extra
        0.7,                                 # the OLD interface: a bare alpha
        q.JAYANT_1973_DPCM[4],               # the 4-bit table given to a 3-bit law
    ])
    def test_break_wrong_number_of_multipliers(self, bad):
        for build in (q.Law, Quantizer, Dequantizer):
            with pytest.raises(ValueError, match="need 4 multipliers"):
                build("jayant", 3, bad)

    @pytest.mark.parametrize("bad", [
        (0.9, -0.9, 1.25, 1.75), (0.9, 0.0, 1.25, 1.75),
        (0.9, float("nan"), 1.25, 1.75), (float("nan"), 0.9, 1.25, 1.75), (0.9, 0.9, 1.25, float("inf")),
    ])
    def test_break_multiplier_not_positive_and_finite(self, bad):
        for build in (q.Law, Quantizer, Dequantizer):
            with pytest.raises(ValueError, match="positive and finite"):
                build("jayant", 3, bad)

    @pytest.mark.parametrize("bad", [
        (1.0, 1.0, 1.0, 1.0),                # cannot move
        (1.1, 0.9, 1.25, 1.75),              # cannot shrink on the innermost level
        (0.9, 0.9, 0.95, 0.99),              # cannot grow
        (0.9, 0.9, 1.25, 1.0),               # outermost exactly 1
    ])
    def test_break_table_that_cannot_both_shrink_and_grow(self, bad):
        for build in (q.Law, Quantizer, Dequantizer):
            with pytest.raises(ValueError, match="innermost"):
                build("jayant", 3, bad)

    def test_break_one_bit_jayant_is_impossible(self):
        """1 bit has one level magnitude, so one multiplier, which cannot be
        both below and above 1. (The 1-bit adaptive case is adaptive delta
        modulation, Ch5 Eq. 5.58, which uses two consecutive codes.)"""
        for m in ((0.9,), (1.0,), (1.5,)):
            with pytest.raises(ValueError, match="innermost"):
                q.Law("jayant", 1, m)

    @pytest.mark.parametrize("bits", BITS)
    def test_list_tuple_and_array_are_the_same_table(self, bits):
        """The table reaches the decoder through JSON as a list."""
        t = q.JAYANT_1973_DPCM[bits]
        for form in (t, list(t), np.array(t)):
            assert np.array_equal(q.Law("jayant", bits, form).mult, np.array(t))

    def test_each_q_and_q_inverse_owns_its_law(self, stub_predictor):
        """No Law object is shared: not between a Quantizer and a Dequantizer
        built from the same parameters, and not between encode() and decode().
        Changing one object's law or step must leave every other one alone.
        If Law objects are ever cached or shared, this fails."""
        table = q.JAYANT_1973_DPCM[3]
        a, b, c = Quantizer("jayant", 3, table), Dequantizer("jayant", 3, table), Dequantizer("jayant", 3, table)
        assert a.law is not b.law and b.law is not c.law and a.law is not c.law
        assert a.law.mult is not b.law.mult and b.law.mult is not c.law.mult
        a.step, a.law.step_max, a.law.step_min = 0.5, 1.0, 0.25
        a.law.mult[0] = 123.0
        for other in (b, c):
            assert other.step == q.LSB
            assert (other.law.step_min, other.law.step_max) == (q.LSB, 0.25)
            assert np.array_equal(other.law.mult, np.array(table))
        assert q.JAYANT_1973_DPCM[3] == (0.9, 0.9, 1.25, 1.75)                # the published table is untouched
        fresh = q.Law("jayant", 3, table)
        assert (fresh.step_min, fresh.step_max, fresh.mult[0]) == (q.LSB, 0.25, 0.9)
        seen = []                                                       # the Dequantizer each predictor call was handed
        x = speech_like(400)
        real_make = ds.make_predictor

        def make(spec):
            inner = real_make(spec)

            def predictor(state, xr, n, deq):
                seen.append(deq)
                return inner(state, xr, n, deq)
            return predictor
        ds.make_predictor = make
        try:
            codes = ds.encode(x, "jayant", 3, table, {"a": 0.9})
            ds.decode(codes, "jayant", 3, table, {"a": 0.9})
        finally:
            ds.make_predictor = real_make
        enc_deq, dec_deq = seen[0], seen[-1]
        assert enc_deq is not dec_deq and enc_deq.law is not dec_deq.law
        assert all(d is enc_deq for d in seen[:400]) and all(d is dec_deq for d in seen[400:])

    @pytest.mark.parametrize("bits", BITS)
    def test_limits(self, bits):
        law = q.Law("jayant", bits, q.JAYANT_1973_DPCM[bits])
        assert law.first_step == law.step_min == q.LSB
        assert law.step_max == 2.0 / 2 ** bits                    # top decision level at full scale 1.0


class TestJayantInQ:
    def test_reference_sayood_example_9_5_3(self):
        """Sayood Example 9.5.3 and Table 9.5, p. 249 (project file Jayant.pdf):
        eight levels, M0 = M4 = 0.8, M1 = M5 = 0.9, M2 = M6 = 1, M3 = M7 = 1.2,
        first step 0.5, twelve input samples. Two checks per sample:
          against the PRINTED Table 9.5 (step, level, output). The book rounds
            each step to 4 decimals and carries the rounding forward, so by
            the last rows it is off by up to 3e-4 in the step and 1.2e-3 in the
            output; the tolerances are 5e-4 and 1.5e-3.
          against exact hand arithmetic from Sayood Eq. 9.21, to 1e-12.
        Sayood numbers the levels 0..3 outward on the positive side and 4..7
        outward on the negative side (Fig. 9.16).
        The example needs a first step of 0.5 and steps above this Law's 3-bit
        ceiling of 0.25, so the test sets step = 0.5 and step_max = 1.0 on its
        own two objects. test_each_q_and_q_inverse_owns_its_law shows no other
        object can see that change."""
        mult = (0.8, 0.9, 1.0, 1.2)
        quant, deq = Quantizer("jayant", 3, mult), Dequantizer("jayant", 3, mult)
        for side in (quant, deq):
            side.step = 0.5
            side.law.step_max = 1.0
        x = [0.1, -0.2, 0.2, 0.1, -0.3, 0.1, 0.2, 0.5, 0.9, 1.5, 1.0, 0.9]
        # Table 9.5 as printed
        book_step = [0.5, 0.4, 0.32, 0.256, 0.2048, 0.1843, 0.1475, 0.1328, 0.1594, 0.1913, 0.2296, 0.2755]
        book_level = [0, 4, 0, 0, 5, 0, 1, 3, 3, 3, 3, 3]
        book_out = [0.25, -0.2, 0.16, 0.128, -0.3072, 0.0922, 0.2212, 0.4646, 0.5578, 0.6696, 0.8036, 0.9643]
        # the same recursion without the book's rounding
        m_used = [0.8, 0.8, 0.8, 0.8, 0.9, 0.8, 0.9, 1.2, 1.2, 1.2, 1.2]
        exact_step = [0.5]
        for m in m_used:
            exact_step.append(exact_step[-1] * m)
        exact_out = [0.5 * s for s in exact_step]                                  # innermost level: step / 2
        for n, mag, sign in ((1, 0, -1), (4, 1, -1), (6, 1, 1), (7, 3, 1), (8, 3, 1), (9, 3, 1), (10, 3, 1), (11, 3, 1)):
            exact_out[n] = sign * (mag + 0.5) * exact_step[n]
        for n in range(12):
            assert quant.step == deq.step
            assert quant.step == pytest.approx(book_step[n], abs=5e-4)
            assert quant.step == pytest.approx(exact_step[n], rel=1e-12)
            code = quant.quantize(x[n])
            k = code - 4
            assert (k if k >= 0 else 3 - k) == book_level[n]                       # Sayood's level number
            out = deq.dequantize(code)
            assert out == pytest.approx(book_out[n], abs=1.5e-3)
            assert out == pytest.approx(exact_out[n], rel=1e-12)

    def test_reference_sayood_example_9_5_4(self):
        """Sayood Example 9.5.4, p. 251 (project file Jayant.pdf): a 2-bit
        quantizer with P0 = 0.8, P1 = 0.2 and exponents l0 = -1, l1 = 4
        satisfies Eq. 9.26 (sum of l_k P_k = 0), so for any gamma the
        multipliers M_k = gamma^(l_k) balance: Eq. 9.23 gives 1. The pair
        l0 = -1, l1 = 2 used for the book's Fig. 9.17 does not balance for
        those probabilities: the step shrinks on average."""
        for gamma in (1.1, 1.5, 2.0):
            balanced = q.multipliers_from_exponents(gamma, (-1, 4))
            assert q.stability_product(balanced, (0.8, 0.2)) == pytest.approx(1.0, rel=1e-12)
            assert q.stability_product(q.multipliers_from_exponents(gamma, (-1, 2)), (0.8, 0.2)) < 1.0
            q.Law("jayant", 2, balanced)                                           # and it is a table the Law accepts

    @pytest.mark.parametrize("bits", BITS)
    def test_reference_eq494_table_follows_the_variance_recursion(self, bits):
        """Eq. 4.92 run directly: sigma^2(n+1) = alpha sigma^2(n) + (1 - alpha) dq(n)^2,
        step = s sigma. With the Eq. 4.94 table it must give the same next
        step as the table lookup, clipped to the same limits, at every sample."""
        s = q.laplacian_optimal_step(bits)
        table = q.multipliers_eq494(bits, ALPHA)
        law = q.Law("jayant", bits, table)
        _, dq, _, steps = run_q("jayant", bits, table, speech_like())
        var = ALPHA * (steps[:-1] / s) ** 2 + (1 - ALPHA) * dq[:-1] ** 2
        expected = np.clip(s * np.sqrt(var), law.step_min, law.step_max)
        assert np.allclose(steps[1:], expected, rtol=1e-12, atol=0)

    @pytest.mark.parametrize("src,bits", JAYANT_CASES)
    def test_reference_step_change_equals_the_stability_product(self, src, bits):
        """Sayood Eq. 9.23 tied to the implemented update: over any stretch
        with no clamping, step(end) / step(start) = (product of M_k^(P_k))^N
        with P_k the measured fraction of samples in level magnitude k."""
        table = jtable(src, bits)
        law = q.Law("jayant", bits, table)
        codes, _, _, steps = run_q("jayant", bits, table, shuffled(laplacian_grid(5000, 0.02)))
        n1 = 200
        assert steps[n1:].min() > law.step_min and steps[n1:].max() < law.step_max   # no clamping in the stretch
        k = codes[n1:-1].astype(int) - law.half
        mag = np.where(k >= 0, k, -k - 1)
        p = np.bincount(mag, minlength=law.half) / len(mag)
        assert q.stability_product(table, p) ** len(mag) == pytest.approx(steps[-1] / steps[n1], rel=1e-9)
        assert q.stability_product(table, p) == pytest.approx(1.0, abs=2e-3)          # stationary input: balanced

    @pytest.mark.parametrize("src,bits", JAYANT_CASES)
    def test_decoder_step_sequence_equals_encoder_exactly(self, src, bits):
        """Q^-1 is given the codes only. Its step at every sample must be
        bit-for-bit the step Q used, through silence, overload and both limits."""
        table = jtable(src, bits)
        codes, dq, q_steps, d_steps = run_q("jayant", bits, table, speech_like())
        law = q.Law("jayant", bits, table)
        assert np.array_equal(q_steps, d_steps)
        assert q_steps.min() == law.step_min and q_steps.max() == law.step_max   # the signal did reach both limits
        k = codes.astype(int) - law.half
        assert np.array_equal(dq, (k + 0.5) * d_steps)

    @pytest.mark.parametrize("src,bits", JAYANT_CASES)
    def test_break_silence_sits_on_the_floor(self, src, bits):
        """All-zero input: every sample is the innermost level, the stability
        product is M[0] < 1, so the step stays at step_min = 1 LSB. Every code
        is the first positive level and the output is a constant +LSB/2."""
        codes, dq, q_steps, _ = run_q("jayant", bits, jtable(src, bits), np.zeros(500))
        assert np.all(q_steps == q.LSB)
        assert np.all(codes == 2 ** bits // 2)
        assert np.all(dq == q.LSB / 2)

    @pytest.mark.parametrize("src,bits", JAYANT_CASES)
    def test_break_slope_overload_then_ceiling(self, src, bits):
        """A jump from silence to a level far above range. The step can only
        grow by M[top] per sample, so it takes
            ceil( ln(step_max / step_min) / ln(M[top]) )
        samples to reach the ceiling. Then it stays there and the output
        saturates at (half - 1/2) step_max = 1 - 2^-bits, short of the input."""
        table = jtable(src, bits)
        law = q.Law("jayant", bits, table)
        n_attack = int(np.ceil(np.log(law.step_max / law.step_min) / np.log(law.mult[-1])))
        codes, dq, q_steps, d_steps = run_q("jayant", bits, table, np.full(n_attack + 50, 10.0))
        assert np.all(codes == 2 ** bits - 1)
        assert np.all(q_steps[:n_attack] < law.step_max)        # still climbing
        assert np.all(q_steps[n_attack:] == law.step_max)       # clamped
        assert np.all(np.diff(dq[:n_attack]) > 0)               # output ramps: slope overload
        assert np.all(dq[n_attack:] == 1 - 2.0 ** -bits)
        assert np.array_equal(q_steps, d_steps)

    @pytest.mark.parametrize("src,bits", JAYANT_CASES)
    def test_break_release_time(self, src, bits):
        """From the ceiling back to silence the step shrinks by M[0] per sample:
        ceil( ln(step_max / step_min) / ln(1 / M[0]) ) samples to the floor."""
        table = jtable(src, bits)
        law = q.Law("jayant", bits, table)
        n_attack = int(np.ceil(np.log(law.step_max / law.step_min) / np.log(law.mult[-1])))
        n_release = int(np.ceil(np.log(law.step_max / law.step_min) / np.log(1 / law.mult[0])))
        d = np.concatenate([np.full(n_attack + 5, 10.0), np.zeros(n_release + 50)])
        _, _, q_steps, d_steps = run_q("jayant", bits, table, d)
        tail = q_steps[n_attack + 5:]
        assert tail[0] == law.step_max
        assert np.all(tail[:n_release] > law.step_min)
        assert np.all(tail[n_release:] == law.step_min)
        assert np.array_equal(q_steps, d_steps)

    @pytest.mark.parametrize("src,bits", JAYANT_CASES)
    def test_adapts_where_the_fixed_step_broke(self, src, bits):
        """Same level mismatch as TestOptimalStep.test_break_level_mismatch:
        Jayant's SNR moves by less than 1 dB over a 16:1 range of input level."""
        snr = []
        for sigma in (0.0025, 0.01, 0.04):
            d = shuffled(laplacian_grid(20_000, sigma))
            snr.append(snr_db(d[2000:], run_q("jayant", bits, jtable(src, bits), d)[1][2000:]))
        assert max(snr) - min(snr) < 1.0

    @pytest.mark.parametrize("src", ("1973", "eq494"))
    def test_break_sign_error_in_the_channel_does_not_desync(self, src):
        """Flip one code to the mirror level (same magnitude, other sign).
        The step depends on |I| only, so the decoder's step track is untouched
        and only that one sample is wrong."""
        bits, n0 = 4, 300
        table = jtable(src, bits)
        codes, dq, q_steps, _ = run_q("jayant", bits, table, shuffled(laplacian_grid(1000, 0.02)))
        bad = codes.copy()
        bad[n0] = 2 ** bits - 1 - bad[n0]
        deq, out, steps = Dequantizer("jayant", bits, table), [], []
        for c in bad:
            steps.append(deq.step)
            out.append(deq.dequantize(c))
        assert np.array_equal(steps, q_steps)
        assert np.flatnonzero(np.array(out) != dq).tolist() == [n0]

    @pytest.mark.parametrize("src", ("1973", "eq494"))
    def test_break_magnitude_error_in_the_channel_desyncs_until_a_limit(self, src):
        """Change one code to the outermost level. The decoder's step is then
        wrong by the constant factor M[wrong] / M[right] for as long as neither
        side is at a limit: there is no leakage, so the error does not decay.
        Both sides re-align only when silence drives them onto the floor."""
        bits, n0 = 4, 300
        table = jtable(src, bits)
        law = q.Law("jayant", bits, table)
        half = law.half
        d = np.concatenate([shuffled(laplacian_grid(1000, 0.02)), np.zeros(300)])
        codes, _, q_steps, _ = run_q("jayant", bits, table, d)
        k = int(codes[n0]) - half
        right = k if k >= 0 else -k - 1
        wrong = half - 1 if right != half - 1 else 0
        assert law.mult[wrong] != law.mult[right]
        bad = codes.copy()
        bad[n0] = half + wrong
        deq, steps = Dequantizer("jayant", bits, table), []
        for c in bad:
            steps.append(deq.step)
            deq.dequantize(c)
        steps = np.array(steps)
        assert np.array_equal(steps[:n0 + 1], q_steps[:n0 + 1])            # in sync up to the error
        active = slice(n0 + 1, 1000)
        assert q_steps[active].min() > law.step_min and steps[active].max() < law.step_max
        ratio = steps[active] / q_steps[active]
        assert np.allclose(ratio, law.mult[wrong] / law.mult[right], rtol=1e-9)   # constant offset, no decay
        assert np.array_equal(steps[-20:], q_steps[-20:])                  # re-aligned on the floor
        assert steps[-1] == law.step_min

    def test_break_1973_table_hides_errors_among_its_equal_inner_levels(self):
        """The 4-bit 1973 table has the same multiplier (0.9) for the four
        inner magnitudes. A channel error that swaps one of them for another
        changes that one output sample and leaves the step track intact."""
        bits, table = 4, q.JAYANT_1973_DPCM[4]
        assert table[:4] == (0.9, 0.9, 0.9, 0.9)
        codes, dq, q_steps, _ = run_q("jayant", bits, table, shuffled(laplacian_grid(1000, 0.02)))
        mags = np.where(codes >= 8, codes.astype(int) - 8, 7 - codes.astype(int))
        n0 = 300 + int(np.flatnonzero(mags[300:] <= 3)[0])
        bad = codes.copy()
        bad[n0] = 8 + (mags[n0] + 1) % 4                                   # another inner magnitude, positive side
        deq, out, steps = Dequantizer("jayant", bits, table), [], []
        for c in bad:
            steps.append(deq.step)
            out.append(deq.dequantize(c))
        assert np.array_equal(steps, q_steps)
        assert np.flatnonzero(np.array(out) != dq).tolist() == [n0]


# ====================================================================== encode() / decode()
@pytest.fixture
def stub_predictor(monkeypatch):
    """Replaces make_predictor with a first-order predictor defined here, so
    these tests do not depend on lpc_predictor.py or gru_predictor.py. Each
    call builds a new instance with its own log of the step it was shown, as
    encode() and decode() each build their own."""
    logs = []

    def make(spec):
        log = []
        logs.append(log)

        def predictor(state, xr, n, deq):
            log.append(deq.step)
            return (spec["a"] * xr[n - 1] if n else 0.0), None
        return predictor
    monkeypatch.setattr(ds, "make_predictor", make)
    return logs


CODEC_CASES = ([(name, bits, 0.5) for name in FIXED for bits in BITS]
               + [("jayant", bits, jtable(src, bits)) for src, bits in JAYANT_CASES])
CODEC_IDS = [f"{name}-{bits}" for name in FIXED for bits in BITS] + [f"jayant{src}-{bits}" for src, bits in JAYANT_CASES]


class TestEncodeDecode:
    @pytest.mark.parametrize("name,bits,qparam", CODEC_CASES, ids=CODEC_IDS)
    def test_decoder_reproduces_encoder_from_codes_only(self, stub_predictor, name, bits, qparam):
        """decode() is given the codes and the specification, never x. Its
        output and its step sequence must equal the encoder's local ones
        bit for bit, with the predictor in the loop."""
        x = speech_like(3000)
        trace = {}
        codes = ds.encode(x, name, bits, qparam, {"a": 0.9}, trace=trace)
        xr = ds.decode(codes, name, bits, qparam, {"a": 0.9})
        enc_steps, dec_steps = stub_predictor
        assert codes.dtype == np.uint8 and codes.max() < 2 ** bits
        assert np.array_equal(xr, trace["xr_local"])
        assert enc_steps == dec_steps == list(trace["step"])

    @pytest.mark.parametrize("name,bits,qparam", CODEC_CASES, ids=CODEC_IDS)
    def test_break_wrong_decoder_parameter_is_detected(self, stub_predictor, name, bits, qparam):
        """Negative control: the equality above is able to fail. A decoder
        built with a slightly different quantizer parameter (V off by 1%, or
        the innermost Jayant multiplier off by 1%) does not reproduce the encoder."""
        x = speech_like(3000)
        trace = {}
        codes = ds.encode(x, name, bits, qparam, {"a": 0.9}, trace=trace)
        wrong = (qparam[0] * 1.01,) + tuple(qparam[1:]) if name == "jayant" else qparam * 1.01
        xr = ds.decode(codes, name, bits, wrong, {"a": 0.9})
        assert not np.array_equal(xr, trace["xr_local"])

    def test_break_wrong_decoder_predictor_is_detected(self, stub_predictor):
        x = speech_like(3000)
        trace = {}
        codes = ds.encode(x, "jayant", 4, q.JAYANT_1973_DPCM[4], {"a": 0.9}, trace=trace)
        xr = ds.decode(codes, "jayant", 4, q.JAYANT_1973_DPCM[4], {"a": 0.89})
        assert not np.array_equal(xr, trace["xr_local"])

    @pytest.mark.parametrize("src,bits", JAYANT_CASES)
    def test_jayant_table_survives_the_code_file(self, stub_predictor, tmp_path, src, bits):
        """The decoder gets the multiplier table from the code file's JSON
        header, where it is a list of decimal strings. Decoding from the file
        must still equal the encoder's local reconstruction bit for bit."""
        table = jtable(src, bits)
        x = speech_like(3000)
        trace = {}
        codes = ds.encode(x, "jayant", bits, table, {"a": 0.9}, trace=trace)
        path = tmp_path / "codes.npz"
        ds.write_codes(path, codes, {"fs": 8000, "quantizer": "jayant", "bits": bits,
                                     "qparam": table, "predictor": {"a": 0.9}})
        codes2, h = ds.read_codes(path)
        assert isinstance(h["qparam"], list) and tuple(h["qparam"]) == tuple(table)
        xr = ds.decode(codes2, h["quantizer"], h["bits"], h["qparam"], h["predictor"])
        assert np.array_equal(xr, trace["xr_local"])


class TestCommandLine:
    @pytest.mark.parametrize("quantizer,flag,value,message", [
        ("jayant", "--qparam", ["0.7"], "takes --multipliers, not --qparam"),
        ("mulaw", "--multipliers", ["0.8", "1.6"], "takes --qparam, not --multipliers"),
    ])
    def test_break_wrong_parameter_flag_is_refused(self, tmp_path, monkeypatch, capsys, quantizer, flag, value, message):
        """jayant takes --multipliers; the fixed laws take --qparam. The other
        flag stops the program (exit status 2) before anything is encoded."""
        from scipy.io import wavfile
        wav, out = tmp_path / "in.wav", tmp_path / "out.npz"
        wavfile.write(wav, 8000, np.zeros(80, dtype=np.int16))
        monkeypatch.setattr(sys, "argv", ["dpcm_structure.py", "encode", str(wav), str(out), "--quantizer", quantizer,
                                          "--bits", "2", flag, *value, "--predictor", "fixed",
                                          "--coefs", "unused.npz", "--key", "unused"])
        with pytest.raises(SystemExit) as stop:
            ds.main()
        assert stop.value.code == 2
        assert message in capsys.readouterr().err
        assert not out.exists()
