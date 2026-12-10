"""Tests for lpc_predictor.py (levinson, fixed_lpc, backward_lpc).

Redone Nov 23 2026 for the version of lpc_predictor.py in which
  - levinson follows Oppenheim & Schafer Fig. 11.17 and returns None on a
    zero signal or a prediction error <= 0 (G.728 block 50),
  - fixed_lpc copies its coefficients and refuses unusable ones,
  - backward_lpc takes the white noise correction factor wncf, refits at
    every frame boundary from a zero-filled buffer, and keeps the previous
    coefficients when a refit is skipped or aborted.

Written in a separate chat from the one that wrote the code under test.
Two kinds of test:
  REFERENCE  the code agrees with something it was not derived from
             (scipy.linalg.solve_toeplitz, scipy.signal.lfilter, a closed form,
             a signal whose true coefficients are known)
  BREAK      push the component past where it works and assert HOW it fails
Tests named test_refuses_* check the refusals that the docstrings of
fixed_lpc and backward_lpc state.

Run from the repo root:
  .venv/bin/python -m pytest scripts/tests/test_lpc_predictor.py -v

Layout: this file is in scripts/tests/, the code under test in scripts/src/.
(It also finds scripts/src/ if this file is in a tests/ folder at the repo root.)

Needs: pytest, scipy (references only). lpc_predictor.py imports nothing from
the rest of the project, so dpcm_structure.py is not used here: these tests
run the predictors on a given xr, not inside the encoder/decoder loop.

Sign convention under test: xe(n) = sum_k a_k xr(n-k) (Ch5 Eq. 5.10), so the
normal equations are R a = [r(1) .. r(p)], R = Toeplitz of r(0) .. r(p-1).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve_toeplitz
from scipy.signal import get_window, lfilter

_HERE = Path(__file__).resolve().parent
_CANDIDATES = [_HERE.parent / "src", _HERE.parent / "scripts" / "src"]
_SRC = next((c for c in _CANDIDATES if (c / "lpc_predictor.py").exists()), None)
if _SRC is None:
    raise FileNotFoundError("lpc_predictor.py not found in: " + ", ".join(str(c) for c in _CANDIDATES))
sys.path.insert(0, str(_SRC))
import lpc_predictor as lp  # noqa: E402

# AR(2) with poles at 0.9 exp(+-j pi/4): x(n) = A1 x(n-1) + A2 x(n-2) + e(n)
A1, A2 = 2 * 0.9 * np.cos(np.pi / 4), -0.81
# A second AR(2), poles at 0.8 exp(+-j 2pi/3), for the adaptation test
B1, B2 = 2 * 0.8 * np.cos(2 * np.pi / 3), -0.64
# Settings of the example command in dpcm_structure.py's docstring
ORDER, FRAME, WINDOW = 10, 160, 240
G728 = 257 / 256                       # G.728 Eq. (3-1i) = 1.00390625
WNCFS = (1.0, 1.0001, G728)            # none, Kabal Sec. 2.2.1, G.728


# ====================================================================== helpers
def ar2_rho(n_lags, a1=A1, a2=A2):
    """Exact normalized autocorrelation of an AR(2):
    rho(1) = a1 / (1 - a2), rho(k) = a1 rho(k-1) + a2 rho(k-2)."""
    rho = np.zeros(n_lags)
    rho[0], rho[1] = 1.0, a1 / (1 - a2)
    for k in range(2, n_lags):
        rho[k] = a1 * rho[k - 1] + a2 * rho[k - 2]
    return rho


def ar2_gain_db(a1=A1, a2=A2):
    """Prediction gain of the true predictor on its own AR(2):
    var(x) / var(e) = 1 / (1 - a1 rho(1) - a2 rho(2)), in dB."""
    rho = ar2_rho(3, a1, a2)
    return -10 * np.log10(1 - a1 * rho[1] - a2 * rho[2])


def ar2_signal(n, seed=0, scale=0.1, a1=A1, a2=A2):
    e = np.random.default_rng(seed).standard_normal(n + 500)
    x = lfilter([1.0], [1.0, -a1, -a2], e)[500:]            # drop the start-up transient
    return scale * x / np.std(x)


def random_autocorr(p, seed):
    """Biased autocorrelation of random data: always positive definite."""
    x = np.random.default_rng(seed).standard_normal(200)
    x = lfilter([1.0], [1.0, -0.6], x)
    return np.array([np.dot(x[:len(x) - k], x[k:]) for k in range(p + 1)])


def max_root(a):
    """Largest pole radius of 1 / A(z), A(z) = 1 - sum_k a_k z^-k."""
    return np.max(np.abs(np.roots(np.r_[1.0, -np.asarray(a)])))


def gain_db(x, xe, start=0):
    return 10 * np.log10(np.sum(x[start:] ** 2) / np.sum((x[start:] - xe[start:]) ** 2))


def run(pred, xr, n_end=None):
    """Call pred for n = 0 .. n_end-1 the way encode()/decode() do, threading
    state. Returns the predictions and the state after each call."""
    n_end = len(xr) if n_end is None else n_end
    state, xe, states = None, [], []
    for n in range(n_end):
        e, state = pred(state, xr, n, None)
        xe.append(e)
        states.append(None if state is None else np.copy(state))
    return np.array(xe), states


def independent_backward_fit(xr, n, order, window, wncf):
    """The refit at sample n, written from backward_lpc's docstring and not
    from its code: the last `window` samples before n (zeros before the start
    of the signal), symmetric Hamming window from scipy, autocorrelation by
    np.correlate, r(0) x wncf, Toeplitz solve by scipy."""
    buf = np.r_[np.zeros(window), xr[:n]][-window:]
    w = buf * get_window("hamming", window, fftbins=False)
    r = np.correlate(w, w, mode="full")[window - 1:window + order]
    r[0] *= wncf
    return solve_toeplitz(r[:order], r[1:order + 1])


# ====================================================================== _past
class TestPast:
    @pytest.mark.parametrize("n", [0, 1, 3, 9, 10, 11, 50])
    def test_reference_lag_order_and_zero_fill(self, n):
        xr = np.arange(1.0, 101.0)
        expected = [xr[n - k] if n - k >= 0 else 0.0 for k in range(1, 11)]
        assert np.array_equal(lp._past(xr, n, 10), expected)

    def test_reads_nothing_at_or_after_n(self):
        """Only xr[:n] is valid. Anything from n on is NaN here and must not leak."""
        xr = np.r_[np.arange(1.0, 21.0), np.full(20, np.nan)]
        assert np.all(np.isfinite(lp._past(xr, 20, 10)))


# ====================================================================== levinson
class TestLevinson:
    @pytest.mark.parametrize("p", list(range(1, 13)) + [20])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_reference_matches_solve_toeplitz(self, p, seed):
        """Same normal equations, solved by scipy's own Levinson implementation."""
        r = random_autocorr(p, seed)
        assert np.allclose(lp.levinson(r, p), solve_toeplitz(r[:p], r[1:p + 1]), rtol=1e-10, atol=1e-12)

    def test_reference_first_order_closed_form(self):
        """Order 1: a_1 = r(1) / r(0)."""
        assert lp.levinson(np.array([2.0, 1.3]), 1) == pytest.approx([0.65], rel=1e-15)

    @pytest.mark.parametrize("p", [2, 4, 10])
    def test_reference_exact_ar2_autocorrelation_gives_true_coefficients(self, p):
        """From the exact autocorrelation of an AR(2), order 2 returns (A1, A2)
        and any higher order returns zeros beyond lag 2."""
        a = lp.levinson(ar2_rho(p + 1), p)
        assert np.allclose(a, np.r_[A1, A2, np.zeros(p - 2)], atol=1e-12)

    @pytest.mark.parametrize("p", [1, 4, 10, 20])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_reference_positive_definite_r_gives_minimum_phase(self, p, seed):
        """With a positive-definite r, 1 / A(z) is stable (Kabal Sec. 2)."""
        assert max_root(lp.levinson(random_autocorr(p, seed), p)) < 1.0

    def test_scale_invariant(self):
        """Makhoul p. 566: the solution is unaffected if all r are scaled."""
        r = random_autocorr(10, 0)
        assert np.allclose(lp.levinson(r * 1e-6, 10), lp.levinson(r, 10), rtol=1e-10)

    def test_extra_lags_are_ignored(self):
        r = random_autocorr(15, 0)
        assert np.array_equal(lp.levinson(r, 10), lp.levinson(r[:11], 10))

    def test_break_zero_signal_is_skipped(self):
        """r(0) = 0 (an all-zero window): returns None, with no division and
        no warning. This is the 'skip if zero signal' rule."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert lp.levinson(np.zeros(11), 10) is None

    def test_break_singular_r_is_aborted_and_wncf_prevents_it(self):
        """r = (1, 1, 1) is a constant signal: the first reflection coefficient
        is exactly 1, the prediction error becomes exactly 0, and the
        'abort if ill-conditioned' rule returns None. With r(0) multiplied by
        any correction factor above 1 the same r is solved and stable."""
        r = np.array([1.0, 1.0, 1.0])
        assert lp.levinson(r, 2) is None
        for wncf in (1.0001, G728):
            a = lp.levinson(r * np.array([wncf, 1.0, 1.0]), 2)
            assert a is not None and max_root(a) < 1.0
            assert np.allclose(a, solve_toeplitz([wncf, 1.0], [1.0, 1.0]), rtol=1e-9)


# ====================================================================== fixed_lpc
class TestFixedLPC:
    @pytest.mark.parametrize("a", [[0.9], [A1, A2], list(np.linspace(0.5, -0.4, 10))])
    def test_reference_matches_lfilter(self, a):
        """The prediction is the FIR filter [0, a1 .. ap] run over xr, from
        zero initial conditions. Checked at every n, including n < p."""
        xr = ar2_signal(500)
        xe, _ = run(lp.fixed_lpc(a), xr)
        assert np.allclose(xe, lfilter(np.r_[0.0, a], [1.0], xr), rtol=1e-12, atol=1e-15)

    def test_reference_known_ar2_residual_is_the_innovation(self):
        """Run on the AR(2) itself with the true coefficients: the residual
        x - xe is exactly the white driving noise (after the first 2 samples)."""
        e = np.random.default_rng(3).standard_normal(1000)
        x = lfilter([1.0], [1.0, -A1, -A2], e)
        xe, _ = run(lp.fixed_lpc([A1, A2]), x)
        assert np.allclose((x - xe)[2:], e[2:], atol=1e-12)

    def test_reference_prediction_gain_matches_closed_form(self):
        """Prediction gain var(x) / var(d) of the true predictor on its AR(2):
        closed form 1 / (1 - A1 rho(1) - A2 rho(2)) = 7.60 dB. Second route
        to the same number: var(x) / var(e) is the energy of the impulse
        response of 1 / A(z). Measured on 200 000 samples it must be within
        0.1 dB."""
        h = lfilter([1.0], [1.0, -A1, -A2], np.r_[1.0, np.zeros(999)])
        assert ar2_gain_db() == pytest.approx(10 * np.log10(np.sum(h ** 2)), abs=1e-9)
        assert ar2_gain_db() == pytest.approx(7.60, abs=0.01)
        x = ar2_signal(200_000, seed=20)
        xe, _ = run(lp.fixed_lpc([A1, A2]), x)
        assert gain_db(x, xe) == pytest.approx(ar2_gain_db(), abs=0.1)

    def test_break_wrong_coefficients_lose_gain(self):
        """The other AR(2)'s coefficients on this signal: the gain is negative
        (the 'prediction' is worse than no prediction)."""
        x = ar2_signal(50_000, seed=21)
        xe, _ = run(lp.fixed_lpc([B1, B2]), x)
        assert gain_db(x, xe) < 0.0

    def test_state_passes_through_and_deq_is_unused(self):
        pred = lp.fixed_lpc([0.5, 0.25])
        xr = np.array([1.0, 2.0, 3.0])
        assert pred(None, xr, 2, None) == (0.5 * 2.0 + 0.25 * 1.0, None)
        assert pred("anything", xr, 2, object()) == (1.25, "anything")

    def test_list_tuple_array_are_the_same(self):
        xr = ar2_signal(100)
        outs = [run(lp.fixed_lpc(f), xr)[0] for f in ([A1, A2], (A1, A2), np.array([A1, A2]))]
        assert np.array_equal(outs[0], outs[1]) and np.array_equal(outs[0], outs[2])

    def test_coefficients_are_copied_at_construction(self):
        """Docstring: changing the caller's array afterwards does not change
        the predictor."""
        a = np.array([0.5, 0.25])
        pred = lp.fixed_lpc(a)
        a[0] = 100.0
        assert pred(None, np.array([1.0, 2.0, 3.0]), 2, None)[0] == 1.25

    def test_causal(self):
        xr = np.r_[ar2_signal(50), np.full(50, np.nan)]
        xe, _ = run(lp.fixed_lpc(np.linspace(0.5, -0.4, 10)), xr, n_end=50)
        assert np.all(np.isfinite(xe))

    @pytest.mark.parametrize("bad,message", [
        ([], "one-dimensional, non-empty"),
        (np.array([[0.5], [0.25]]), "one-dimensional, non-empty"),
        (0.5, "one-dimensional, non-empty"),
        ([0.5, np.nan], "must be finite"),
        ([np.inf], "must be finite"),
    ])
    def test_refuses_unusable_coefficients(self, bad, message):
        with pytest.raises(ValueError, match=message):
            lp.fixed_lpc(bad)


# ====================================================================== backward_lpc
class TestBackwardLPC:
    @pytest.mark.parametrize("wncf", WNCFS)
    def test_reference_refit_matches_independent_implementation(self, wncf):
        """At every frame boundary, including the first one where the buffer
        is only partly filled, the coefficients equal an independent fit."""
        xr = ar2_signal(3000, seed=4)
        _, states = run(lp.backward_lpc(ORDER, FRAME, WINDOW, wncf), xr)
        refits = list(range(FRAME, len(xr), FRAME))
        assert len(refits) == 18
        for n in refits:
            ref = independent_backward_fit(xr, n, ORDER, WINDOW, wncf)
            assert np.allclose(states[n], ref, rtol=1e-8, atol=1e-10)

    @pytest.mark.parametrize("wncf", WNCFS)
    def test_reference_recovers_known_ar2_coefficients(self, wncf):
        """Clean AR(2) as xr, order 2, 1 s windows. The white noise correction
        adds (wncf - 1) r(0) to the diagonal, so the fit converges to
        solve_toeplitz of [wncf, rho(1)] and not exactly to (A1, A2) (Kabal
        Sec. 2.2.1). The mean over refits is within 0.01 of that value; for
        wncf = 1 that value is (A1, A2) itself."""
        xr = ar2_signal(80_000, seed=5)
        _, states = run(lp.backward_lpc(2, 8000, 8000, wncf), xr)
        fits = np.array([states[n] for n in range(8000, len(xr), 8000)])
        rho = ar2_rho(3)
        target = solve_toeplitz([wncf, rho[1]], rho[1:3])
        if wncf == 1.0:
            assert np.allclose(target, [A1, A2], atol=1e-12)
        assert np.max(np.abs(fits - target)) < 0.05
        assert np.allclose(fits.mean(axis=0), target, atol=0.01)

    def test_reference_over_order_puts_near_zero_beyond_lag_two(self):
        xr = ar2_signal(80_000, seed=6)
        _, states = run(lp.backward_lpc(ORDER, 8000, 8000, 1.0), xr)
        fits = np.array([states[n] for n in range(8000, len(xr), 8000)]).mean(axis=0)
        assert np.allclose(fits[:2], [A1, A2], atol=0.02)
        assert np.max(np.abs(fits[2:])) < 0.02

    @pytest.mark.parametrize("wncf", WNCFS)
    def test_reference_prediction_gain_approaches_closed_form(self, wncf):
        """On a stationary AR(2) the backward predictor (order 10, 20 ms
        frames, 30 ms window) gets within 1 dB of the 7.60 dB that the true
        predictor achieves, and does not exceed it."""
        x = ar2_signal(40_000, seed=22)
        xe, _ = run(lp.backward_lpc(ORDER, FRAME, WINDOW, wncf), x)
        g = gain_db(x, xe, start=WINDOW + FRAME)
        assert ar2_gain_db() - 1.0 < g < ar2_gain_db()

    def test_reference_adapts_when_the_signal_changes(self):
        """4 s of AR(2) 'A', then 4 s of AR(2) 'B'. Order 2, 0.1 s frames,
        0.25 s window. Before the switch the fits are near A; the last fit
        whose window is still entirely in A is the one at the switch; the
        first fit whose window is entirely in B (one window later) and all
        later ones are near B."""
        n_half, frame, window = 32_000, 800, 2000
        x = np.r_[ar2_signal(n_half, seed=23), ar2_signal(n_half, seed=24, a1=B1, a2=B2)]
        _, states = run(lp.backward_lpc(2, frame, window, 1.0), x)
        before = np.array([states[n] for n in range(window, n_half + 1, frame)])
        after = np.array([states[n] for n in range(n_half + window, len(x), frame)])
        assert np.max(np.abs(before - [A1, A2])) < 0.15
        assert np.max(np.abs(after - [B1, B2])) < 0.15
        assert np.allclose(before.mean(axis=0), [A1, A2], atol=0.03)
        assert np.allclose(after.mean(axis=0), [B1, B2], atol=0.03)

    def test_break_gain_is_lost_for_one_frame_after_a_change(self):
        """The coefficients in use were fit on samples that end at the last
        frame boundary. In the first frame after the switch from A to B they
        are still A's, so the gain there is far below the gain two windows
        later."""
        n_half, frame, window = 32_000, 800, 2000
        x = np.r_[ar2_signal(n_half, seed=23), ar2_signal(n_half, seed=24, a1=B1, a2=B2)]
        xe, _ = run(lp.backward_lpc(2, frame, window, 1.0), x)
        first = slice(n_half, n_half + frame)
        later = slice(n_half + 2 * window, n_half + 2 * window + 8 * frame)
        g_first = 10 * np.log10(np.sum(x[first] ** 2) / np.sum((x[first] - xe[first]) ** 2))
        g_later = 10 * np.log10(np.sum(x[later] ** 2) / np.sum((x[later] - xe[later]) ** 2))
        assert g_first < 0.0 < g_later
        assert g_later == pytest.approx(ar2_gain_db(B1, B2), abs=0.5)

    def test_prediction_uses_the_coefficients_it_returns(self):
        xr = ar2_signal(1000, seed=7)
        xe, states = run(lp.backward_lpc(ORDER, FRAME, WINDOW, G728), xr)
        for n in range(len(xr)):
            assert xe[n] == pytest.approx(np.dot(states[n], lp._past(xr, n, ORDER)), rel=1e-12, abs=1e-15)

    def test_coefficients_change_only_at_frame_boundaries(self):
        xr = ar2_signal(2000, seed=8)
        _, states = run(lp.backward_lpc(ORDER, FRAME, WINDOW, G728), xr)
        changed = [n for n in range(1, len(xr)) if not np.array_equal(states[n], states[n - 1])]
        assert changed == list(range(FRAME, len(xr), FRAME))

    def test_break_start_up_predicts_zero_for_the_first_frame(self):
        """The refit at n = 0 sees an all-zero buffer and is skipped, so the
        coefficients stay at zero and the prediction is exactly 0 for the
        first `frame` samples (DPCM is plain PCM there). The first successful
        refit is at n = frame, from a buffer that is only frame/window full."""
        xr = ar2_signal(1000, seed=9)
        xe, states = run(lp.backward_lpc(ORDER, FRAME, WINDOW, G728), xr)
        assert all(np.all(s == 0) for s in states[:FRAME])
        assert np.all(xe[:FRAME] == 0.0)
        assert xe[FRAME] != 0.0 and np.any(states[FRAME] != 0)

    def test_causal_so_the_decoder_can_run_it(self):
        """Refit and prediction at n read only xr[:n]. With NaN from n on,
        everything up to n stays finite."""
        x = ar2_signal(1000, seed=10)
        for n_end in (FRAME, WINDOW, 320, 481, 999):
            xr = np.r_[x[:n_end], np.full(len(x) - n_end, np.nan)]
            xe, states = run(lp.backward_lpc(ORDER, FRAME, WINDOW, G728), xr, n_end=n_end)
            assert np.all(np.isfinite(xe)) and np.all(np.isfinite(states[-1]))

    def test_two_instances_agree_bit_for_bit(self):
        """encode() and decode() each build their own predictor. Fed the same
        xr they must agree exactly; no state is shared between instances."""
        xr = ar2_signal(3000, seed=11)
        p1, p2 = lp.backward_lpc(ORDER, FRAME, WINDOW, G728), lp.backward_lpc(ORDER, FRAME, WINDOW, G728)
        s1 = s2 = None
        for n in range(len(xr)):
            e1, s1 = p1(s1, xr, n, None)
            e2, s2 = p2(s2, xr, n, None)
            assert e1 == e2 and np.array_equal(s1, s2)

    @pytest.mark.parametrize("scale", [1e-3, 1e-6])
    def test_scale_invariant_at_any_level(self, scale):
        """There is no energy threshold: the same signal 60 dB or 120 dB
        quieter gives the same coefficients."""
        xr = ar2_signal(1000, seed=13)
        _, s_loud = run(lp.backward_lpc(ORDER, FRAME, WINDOW, G728), xr)
        _, s_quiet = run(lp.backward_lpc(ORDER, FRAME, WINDOW, G728), xr * scale)
        assert np.allclose(s_loud[-1], s_quiet[-1], rtol=1e-8, atol=1e-12)

    def test_break_silence_keeps_the_previous_coefficients(self):
        """Signal for 800 samples, then exact zeros. Refits continue while the
        window still holds some signal (n = 800, 960). From n = 1120 the
        window is all zero, the refit is skipped, and the coefficients of
        n = 960 stay in use. They are NOT reset to zero. The prediction is 0
        anyway, because the history is 0. No warning is raised."""
        x = np.r_[ar2_signal(800, seed=14), np.zeros(800)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            xe, states = run(lp.backward_lpc(ORDER, FRAME, WINDOW, G728), x)
        changed = [n for n in range(1, len(x)) if not np.array_equal(states[n], states[n - 1])]
        assert changed == [160, 320, 480, 640, 800, 960]
        assert np.any(states[-1] != 0) and np.array_equal(states[-1], states[960])
        assert np.all(xe[800 + ORDER:] == 0.0)

    def test_break_stale_coefficients_are_used_when_sound_returns(self):
        """Consequence of the test above: after a long silence, the first
        frame of new sound is predicted with coefficients fit BEFORE the
        silence (here A's, on a B signal), not with zeros."""
        x = np.r_[ar2_signal(1600, seed=25), np.zeros(1600), ar2_signal(1600, seed=26, a1=B1, a2=B2)]
        xe, states = run(lp.backward_lpc(2, FRAME, WINDOW, 1.0), x)
        assert np.array_equal(states[3200], states[1760]) and np.any(states[3200] != 0)
        first = slice(3200, 3200 + FRAME)
        assert np.any(xe[first] != 0.0)
        assert np.sum((x[first] - xe[first]) ** 2) > np.sum(x[first] ** 2)   # worse than no prediction

    @pytest.mark.parametrize("wncf", WNCFS)
    def test_reference_every_refit_is_minimum_phase(self, wncf):
        """Autocorrelation method: 1 / A(z) is stable at every refit, on
        noise, on a pure sinusoid and on a step, with and without correction."""
        n = np.arange(4000)
        signals = [ar2_signal(4000, seed=16), 0.3 * np.sin(0.3 * n),
                   np.r_[np.zeros(2000), np.full(2000, 0.5)]]
        for xr in signals:
            _, states = run(lp.backward_lpc(ORDER, FRAME, WINDOW, wncf), xr)
            fitted = [states[k] for k in range(FRAME, len(xr), FRAME) if np.any(states[k] != 0)]
            assert len(fitted) >= 12
            assert all(max_root(a) < 1.0 for a in fitted)

    def test_reference_wncf_reduces_coefficient_size_on_a_sinusoid(self):
        """Kabal Sec. 2: a highly predictable signal gives large coefficients;
        the white noise correction reduces them. Largest |a_k| on a pure
        sinusoid, order 10: decreasing from wncf = 1 to 1.0001 to 257/256."""
        xr = 0.3 * np.sin(0.3 * np.arange(2000))
        size = [np.max(np.abs(run(lp.backward_lpc(ORDER, FRAME, WINDOW, c), xr)[1][-1])) for c in WNCFS]
        assert size[0] > size[1] > size[2]

    def test_break_noisy_history_shrinks_toward_the_noise_corrected_solution(self):
        """xr = x + white noise (what a coarse quantizer hands the predictor).
        The fit is NOT the true (A1, A2): noise power adds to r(0) only, so the
        fit moves to solve_toeplitz(rho + sn2 delta), which is closer to zero.
        This is the same mechanism as wncf, at 10 dB SNR instead of 24 dB+."""
        x = ar2_signal(80_000, seed=17, scale=1.0)
        sn2 = 0.1                                             # 10 dB SNR
        xr = x + np.sqrt(sn2) * np.random.default_rng(18).standard_normal(len(x))
        _, states = run(lp.backward_lpc(2, 8000, 8000, 1.0), xr)
        fit = np.array([states[n] for n in range(8000, len(xr), 8000)]).mean(axis=0)
        rho = ar2_rho(3)
        predicted = solve_toeplitz([1.0 + sn2, rho[1]], rho[1:3])
        assert np.allclose(fit, predicted, atol=0.02)
        assert np.linalg.norm(fit) < np.linalg.norm([A1, A2]) - 0.1

    @pytest.mark.parametrize("order,frame,window,wncf,message", [
        (0, 160, 240, G728, "order must be at least 1"),
        (10, 0, 240, G728, "frame must be at least 1"),
        (10, -160, 240, G728, "frame must be at least 1"),
        (10, 160, 10, G728, "window must be at least order \\+ 1 = 11"),
        (10, 160, 240, 0.999, "wncf must be finite and at least 1"),
        (10, 160, 240, float("nan"), "wncf must be finite and at least 1"),
        (10, 160, 240, float("inf"), "wncf must be finite and at least 1"),
    ])
    def test_refuses_unusable_settings(self, order, frame, window, wncf, message):
        with pytest.raises(ValueError, match=message):
            lp.backward_lpc(order, frame, window, wncf)

    def test_smallest_allowed_window_works(self):
        """window = order + 1 is accepted and runs."""
        xr = ar2_signal(200, seed=27)
        xe, states = run(lp.backward_lpc(2, 10, 3, 1.0), xr)
        assert np.all(np.isfinite(xe)) and np.any(states[-1] != 0)
