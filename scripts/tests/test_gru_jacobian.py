"""Tests for scripts/src/gru_jacobian.py. Written 2026-11-25.

Every test has a known answer that does not come from gru_jacobian.py itself:
a predictor whose taps are known by construction, a finite difference, or the
coder's own output. No trained checkpoint and no speech file is needed; test 5
and test 6 build a GRU with random weights (seed 0) and a synthetic signal.

  1 windowed_linear_predictor   a fixed linear predictor in place of the GRU:
                                the taps must be its coefficients, lag 1 first,
                                with offset 0, spread 0, step sensitivity 0.
  2 stateful_one_pole           a recursion xe(n) = a (xe(n-1) + xr(n-1)) in
                                place of the GRU: the taps must be a^k.
  3 windowed_finite_difference  real WindowedGRU, random weights: taps and step
                                sensitivity against central differences.
  4 stateful_finite_difference  the same for StatefulGRU, from a non-zero state.
  5 matches_coder_windowed      measure() on a synthetic signal: the saved
  6 matches_coder_stateful      predictions equal the coder's xe(n) (measure()
                                stops itself if they do not), and offset equals
                                xe - taps . past recomputed here. Run in chunks
                                of 71 positions, so the 143 positions take
                                three chunks and the last holds one position.
                                The fixed coefficients are read back as saved.
                                summary() must return finite figures, and the
                                run record must go through json.dumps.
  7 backward_coefficients       the helper's coefficients at n equal the state
                                of the backward predictor run sample by sample,
                                and that state is +a_1 .. +a_p, lag 1 first:
                                the predictor's own xe(n) equals
                                state . [xr(n-1), ..., xr(n-p)].
  8 fixed_coefficients_order    the same orientation for the fixed predictor:
                                fixed_lpc(a) gives a . [xr(n-1), ..., xr(n-p)].
  9 summary_short_and_zero      summary() with K = 12 (not more than the 20-lag
                                tail) says the tail share is not given, and a
                                position with all-zero taps is counted and
                                leaves every printed figure finite.
 10 output_stem                 V is in the name for a fixed law, K always.

Changed 2026-11-25 after review: tests 8 to 10 added; 5 to 7 extended.

Run on Elle, from the repo root. Each test is printed by name with its result:
  python3 scripts/tests/test_gru_jacobian.py 2>&1 | tee results/logs/test_gru_jacobian.log
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import codec_settings as cs  # noqa: E402
import gru_jacobian as gj  # noqa: E402
from gru_predictor import (COND_DIM, build_model, conditioning, save_checkpoint)  # noqa: E402
from lpc_predictor import backward_lpc, fixed_lpc  # noqa: E402


# ------------------------------------------------------------------ stand-ins with known taps
class LinearWindowed(nn.Module):
    """xe = sum_k a_k xr(n-k). hist is oldest first, so the weights are a reversed."""
    def __init__(self, a):
        super().__init__()
        self.w = torch.tensor(np.asarray(a, dtype=np.float64)[::-1].copy())

    def forward(self, hist, cond):
        return hist @ self.w


class OnePoleCell(nn.Module):
    hidden = 1

    def __init__(self, a):
        super().__init__()
        self.a = a

    def forward(self, u, h):
        return self.a * (h + u[:, :1])


class OnePole(nn.Module):
    """h(n) = a (h(n-1) + xr(n-1)), xe(n) = h(n), so d xe(n) / d xr(n-k) = a^k."""
    def __init__(self, a):
        super().__init__()
        self.rnn = OnePoleCell(a)
        self.out = nn.Identity()


def random_gru(variant, hidden=8):
    torch.manual_seed(0)
    config = {"variant": variant, "hidden": hidden, "zoneout": cs.GRU_TRAIN["zoneout"]}
    if variant == "windowed":
        config["window"] = cs.GRU_TRAIN["window"]
    model = build_model(config).double().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, config


def synthetic_signal(n=3000):
    """Second-order autoregressive process, scaled to a speech-like level."""
    rng = np.random.default_rng(0)
    e, x = rng.standard_normal(n), np.zeros(n)
    for i in range(2, n):
        x[i] = 1.6 * x[i - 1] - 0.8 * x[i - 2] + e[i]
    return 0.1 * x / np.max(np.abs(x))


# ------------------------------------------------------------------ tests
def test_windowed_linear_predictor():
    a = np.array([1.5, -0.9, 0.3, 0.1, -0.05, 0.02, 0.4, -0.2, 0.07, -0.01])
    rng = np.random.default_rng(1)
    hist = rng.standard_normal((50, len(a)))
    cond = conditioning("jayant", 4, rng.uniform(-12, -3, 50))
    taps, xe, sens = gj.windowed_taps(LinearWindowed(a), hist, cond)
    assert np.allclose(taps, a, atol=1e-12), "taps are not the coefficients, lag 1 first"
    assert np.allclose(xe, hist[:, ::-1] @ a, atol=1e-12), "xe is not a . past"
    assert np.allclose(xe - np.sum(taps * hist[:, ::-1], axis=1), 0, atol=1e-12), "offset is not 0"
    assert np.allclose(taps - taps.mean(axis=0), 0, atol=1e-12), "spread is not 0"
    assert np.all(sens == 0), "step sensitivity is not 0"


def test_stateful_one_pole():
    a, k = 0.8, 30
    rng = np.random.default_rng(2)
    seg = rng.standard_normal((20, k))
    cond = conditioning("jayant", 4, rng.uniform(-12, -3, (20, k)))
    h0 = rng.standard_normal((20, 1))
    taps, xe, sens = gj.stateful_taps(OnePole(a), seg, cond, h0)
    expect = a ** np.arange(1, k + 1)
    assert np.allclose(taps, expect, atol=1e-12), "taps are not a^k, lag 1 first"
    assert np.allclose(xe, seg[:, ::-1] @ expect + a ** k * h0[:, 0], atol=1e-12), "xe is not the recursion's output"
    assert np.all(sens == 0), "step sensitivity is not 0"


def _central(f, v, eps=1e-6):
    """Central difference of the scalar function f at the vector v."""
    g = np.zeros_like(v)
    for i in range(v.size):
        up, dn = v.copy(), v.copy()
        up.flat[i] += eps
        dn.flat[i] -= eps
        g.flat[i] = (f(up) - f(dn)) / (2 * eps)
    return g


def test_windowed_finite_difference():
    model, config = random_gru("windowed")
    rng = np.random.default_rng(3)
    hist = 0.1 * rng.standard_normal((5, config["window"]))
    l2 = rng.uniform(-12, -3, 5)
    taps, _, sens = gj.windowed_taps(model, hist, conditioning("jayant", 4, l2))
    with torch.no_grad():
        for i in range(5):
            f = lambda h: float(model(torch.from_numpy(h)[None], torch.from_numpy(conditioning("jayant", 4, l2[i]))[None]))
            fd = _central(f, hist[i])[::-1]                                  # to lag 1 first
            assert np.allclose(taps[i], fd, rtol=1e-6, atol=1e-9), f"row {i}: taps differ from central differences"
            fs = lambda v: float(model(torch.from_numpy(hist[i])[None], torch.from_numpy(conditioning("jayant", 4, v[0]))[None]))
            fd_s = _central(fs, np.array([l2[i]]))[0]
            assert np.isclose(sens[i], fd_s, rtol=1e-6, atol=1e-9), f"row {i}: step sensitivity differs from central difference"


def test_stateful_finite_difference():
    model, _ = random_gru("stateful")
    k = 12
    rng = np.random.default_rng(4)
    seg = 0.1 * rng.standard_normal((3, k))
    l2 = rng.uniform(-12, -3, (3, k))
    h0 = 0.5 * rng.standard_normal((3, model.rnn.hidden))
    taps, _, sens = gj.stateful_taps(model, seg, conditioning("jayant", 4, l2), h0)

    def run(s, l, h):
        with torch.no_grad():
            pred, _ = model(torch.from_numpy(s)[None], torch.from_numpy(conditioning("jayant", 4, l))[None], torch.from_numpy(h)[None])
        return float(pred[0, -1])
    for i in range(3):
        fd = _central(lambda s: run(s, l2[i], h0[i]), seg[i])[::-1]
        assert np.allclose(taps[i], fd, rtol=1e-6, atol=1e-9), f"row {i}: taps differ from central differences"
        fd_s = _central(lambda l: run(seg[i], l, h0[i]), l2[i])[::-1]
        assert np.allclose(sens[i], fd_s, rtol=1e-6, atol=1e-9), f"row {i}: step sensitivities differ from central differences"


def _matches_coder(variant):
    model, config = random_gru(variant)
    x = synthetic_signal()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "random.pt"
        save_checkpoint(path, model, config, {"note": "random weights for test_gru_jacobian.py"})
        qparam = cs.quantizer_param("gru", "jayant", 4)
        coefs = Path(tmp) / "fixed.npz"
        a_fixed = np.r_[1.6, -0.8, np.zeros(8)]                   # stands in for the fixed coefficient file
        np.savez(coefs, order_10=a_fixed)
        saved = dict(cs.FIXED)
        cs.FIXED.update(coefs=str(coefs), key="order_10")
        try:
            out, info = gj.measure(model, config, x, "jayant", 4, qparam, path, cs.BACKWARD["frame"], 40, chunk=71)
        finally:
            cs.FIXED.clear()
            cs.FIXED.update(saved)
    k = info["lags"]
    assert k == (40 if variant == "stateful" else config["window"]), f"K is {k}"
    assert info["prediction_check"] <= gj.CHECK_TOL, "prediction check above the limit"
    assert np.allclose(out["xe"], out["xe_coder"], rtol=0, atol=1e-9), "saved xe is not the coder's xe"
    past = np.stack([out["xr"][n - k:n][::-1] for n in out["n"]])
    assert np.allclose(out["offset"], out["xe"] - np.sum(out["taps"] * past, axis=1), atol=1e-12), "offset is not xe - taps . past"
    assert out["taps"].shape == (len(out["n"]), k), f"taps shape {out['taps'].shape}"
    assert np.all(out["n"] % cs.BACKWARD["frame"] == 0), "positions are not multiples of the backward frame"
    assert len(out["n"]) == 143 and len(out["n"]) % 71 == 1, f"{len(out['n'])} positions: the last chunk is not a single position"
    assert np.array_equal(out["a_fixed"], a_fixed), "fixed coefficients are not the ones in the file"
    if variant == "stateful":
        assert out["step_sens_lag"].shape == (len(out["n"]), k), f"step_sens_lag shape {out['step_sens_lag'].shape}"
    lines = gj.summary(out, config)
    assert len(lines) >= 5 and not any("nan" in line or "inf" in line for line in lines), f"summary has a non-finite figure: {lines}"
    json.dumps({"qparam": qparam, "config": config, "backward": cs.BACKWARD, "info": info, "summary": lines})


def test_matches_coder_windowed():
    _matches_coder("windowed")


def test_matches_coder_stateful():
    _matches_coder("stateful")


def test_backward_coefficients():
    spec = cs.BACKWARD
    xr = synthetic_signal(1500)
    pred = backward_lpc(spec["order"], spec["frame"], spec["window"], spec["wncf"])
    state, held = None, {}
    for n in range(len(xr)):                                      # the predictor as the coder runs it
        xe, state = pred(state, xr, n, None)
        held[n] = state.copy()
        if n >= spec["order"]:                                    # sign and order of the stored coefficients
            assert np.isclose(xe, state @ xr[n - spec["order"]:n][::-1], rtol=1e-12, atol=1e-15), \
                f"n = {n}: the predictor's xe is not state . past with lag 1 first"
    positions = np.arange(spec["window"], len(xr), 3 * spec["frame"])
    got = gj.backward_coefficients(xr, positions, spec)
    for row, n in zip(got, positions):
        assert np.array_equal(row, held[int(n)]), f"n = {n}: coefficients differ from the sample-by-sample run"
    assert np.any(got != 0), "all coefficients are zero: no refit happened"


def test_fixed_coefficients_order():
    a = np.array([1.5, -0.9, 0.3, 0.1, -0.05, 0.02, 0.4, -0.2, 0.07, -0.01])
    xr = synthetic_signal(200)
    pred = fixed_lpc(a)
    for n in (10, 57, 199):
        xe, _ = pred(None, xr, n, None)
        assert np.isclose(xe, a @ xr[n - 10:n][::-1], rtol=1e-12, atol=1e-15), f"n = {n}: fixed_lpc is not a . past with lag 1 first"


def test_summary_short_and_zero():
    rng = np.random.default_rng(5)
    n_pos, k = 30, 12
    taps = rng.standard_normal((n_pos, k))
    taps[3] = 0.0                                                 # one position with no taps at all
    out = {"n": np.arange(n_pos) * 20, "taps": taps, "xe": rng.standard_normal(n_pos),
           "offset": rng.standard_normal(n_pos), "step_sens": rng.standard_normal(n_pos),
           "ref_rms": np.full(n_pos, 0.1)}
    for variant in ("stateful", "windowed"):
        lines = gj.summary(out, {"variant": variant})
        text = " | ".join(lines)
        assert "all taps exactly zero: 1 " in text, f"{variant}: the all-zero position is not counted: {lines}"
        assert "nan" not in text and "inf" not in text, f"{variant}: non-finite figure: {lines}"
        if variant == "stateful":
            assert "not given, K = 12" in text, f"tail share is given for K = 12: {lines}"


def test_output_stem():
    assert gj.output_stem("data/a/84-121123-0000.wav", "jayant", 4, [0.9, 1.6], 120) == "84-121123-0000_jayant4_K120"
    assert gj.output_stem("data/a/84-121123-0000.wav", "uniform", 3, 0.25, 10) == "84-121123-0000_uniform3_V0.25_K10"
    assert gj.output_stem("x.wav", "mulaw", 2, 0.4, 10) != gj.output_stem("x.wav", "mulaw", 2, 0.8, 10)


TESTS = [test_windowed_linear_predictor, test_stateful_one_pole, test_windowed_finite_difference,
         test_stateful_finite_difference, test_matches_coder_windowed, test_matches_coder_stateful,
         test_backward_coefficients, test_fixed_coefficients_order, test_summary_short_and_zero,
         test_output_stem]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
        except Exception as e:                                    # an error is reported, not hidden
            failed += 1
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed} of {len(TESTS)} passed")
    sys.exit(1 if failed else 0)
