"""Tests for scripts/src/gru_loop_eigen.py. Written 2026-11-26 by the testing
chat (not the chat that wrote the script).

Written against gru_loop_eigen.py with SHA-256 starting fa41af52e8f6 and the
handoff "HANDOFF: tests for scripts/src/gru_loop_eigen.py (2026-11-26)". The
numbers in the test names (p01 .. p33) are the handoff's promise numbers. A
test named "extra" is not in the handoff's list; the reason for it is in its
docstring. The first lines of the output give the hashes found on this machine.

Where each expected answer comes from (none comes from gru_loop_eigen.py):
  - arithmetic done by hand in the docstring (roots of a quadratic, log2);
  - a stand-in model whose Jacobian is known by construction;
  - central differences of the model itself;
  - an explicit companion matrix handed to numpy.linalg.eigvals;
  - the coder's own output (dpcm_structure.encode) and quantizers.Law;
  - the regression table in the handoff (Hope's run on Elle, 2026-11-26).
Settings are read from codec_settings.py; none is copied here.

What needs Elle:
  - p08 needs the fixed LPC coefficient file named in codec_settings.FIXED;
  - the 18 regression tests need the pilot checkpoints in results/gru/ and
    data/wav8k/dev-clean/84/121123/84-121123-0000.wav.
A test whose file is missing is printed as "NOT RUN" with the missing path. It
is not counted as passed, and the run ends with exit code 1.
All other tests build what they need in a temporary folder: GRUs with random
weights (seed 0), a synthetic signal, a stand-in fixed coefficient file. The
regression runs write to a temporary folder too, so nothing in results/ is
overwritten.

Tolerances are choices of this file, not from a source: 1e-12 where the answer
is exact arithmetic, 1e-8 for central differences (the handoff's figure in
promise 10), 1e-9 for eigenvalues against numpy.linalg.eigvals.

Run on Elle, from the repo root. Each test is printed by name with its result:
  python3 scripts/tests/test_gru_loop_eigen.py 2>&1 | tee results/logs/test_gru_loop_eigen.log
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.io import wavfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "src"))
import codec_settings as cs  # noqa: E402
import gru_jacobian as gj  # noqa: E402
import gru_loop_eigen as le  # noqa: E402
import quantizers as q  # noqa: E402
from dpcm_structure import encode  # noqa: E402
from gru_predictor import COND_DIM, build_model, conditioning, save_checkpoint  # noqa: E402

TARGET_SHA = "fa41af52e8f6"            # handoff, TARGET
SETTINGS_SHA = "69cd9ff2dba7"          # handoff, WHAT THE SCRIPT IMPORTS
REGRESSION_WAV = "data/wav8k/dev-clean/84/121123/84-121123-0000.wav"    # handoff, REGRESSION BASELINE
# handoff, REGRESSION BASELINE: checkpoint, quantizer, bits, fixed point largest |eta| of M, fixed point bits, along file largest bits
REGRESSION = [
    ("pilot_stateful_dirty_h16", "mulaw", 2, "0.9894", "0.000", "1.326"),
    ("pilot_stateful_dirty_h16", "mulaw", 3, "0.9941", "0.000", "0.878"),
    ("pilot_stateful_dirty_h16", "jayant", 2, "1.1666", "0.445", "0.821"),
    ("pilot_stateful_dirty_h32", "mulaw", 2, "0.9929", "0.000", "1.362"),
    ("pilot_stateful_dirty_h32", "mulaw", 3, "0.9933", "0.000", "0.561"),
    ("pilot_stateful_dirty_h32", "jayant", 2, "1.0177", "0.051", "0.562"),
    ("pilot_stateful_dirty_h48", "mulaw", 2, "0.9877", "0.000", "1.731"),
    ("pilot_stateful_dirty_h48", "mulaw", 3, "0.9888", "0.000", "0.523"),
    ("pilot_stateful_dirty_h48", "jayant", 2, "1.0308", "0.088", "0.588"),
    ("pilot_stateful_dirty_h64", "mulaw", 2, "0.9938", "0.000", "1.858"),
    ("pilot_stateful_dirty_h64", "mulaw", 3, "0.9929", "0.000", "0.722"),
    ("pilot_stateful_dirty_h64", "jayant", 2, "1.0135", "0.053", "0.663"),
    ("pilot_stateful_dirty_h80", "mulaw", 2, "0.9928", "0.000", "1.709"),
    ("pilot_stateful_dirty_h80", "mulaw", 3, "0.9920", "0.000", "0.544"),
    ("pilot_stateful_dirty_h80", "jayant", 2, "0.9912", "0.000", "0.625"),
    ("pilot_windowed_dirty_h80", "mulaw", 2, "1.0161", "0.023", "1.713"),
    ("pilot_windowed_dirty_h80", "mulaw", 3, "0.9094", "0.000", "0.704"),
    ("pilot_windowed_dirty_h80", "jayant", 2, "1.0138", "0.020", "0.897"),
]
REGRESSION_SAMPLES, REGRESSION_POSITIONS, REGRESSION_ACTIVE = 16720, 829, 595          # handoff, REGRESSION BASELINE
REGRESSION_FIXED = ("0.8341", 0, "0.000")                                              # handoff: largest |root|, roots outside, bits


class NotRun(Exception):
    """A file that only exists on Elle is missing."""


# ------------------------------------------------------------------ stand-ins with known Jacobians
class LinearWindowed(nn.Module):
    """xe = sum_k a_k xr(n-k). hist is oldest first, so the weights are a reversed."""
    def __init__(self, a):
        super().__init__()
        self.w = torch.tensor(np.asarray(a, dtype=np.float64)[::-1].copy())

    def forward(self, hist, cond):
        return hist @ self.w


class Cell(nn.Module):
    """A recurrent cell given as a function fn(u, h) -> new h, with u = [sample, conditioning]."""
    def __init__(self, fn, hidden):
        super().__init__()
        self.fn, self.hidden = fn, hidden

    def forward(self, u, h):
        return self.fn(u, h)


class TanhSum(nn.Module):
    """A nonlinear output layer: xe = sum_i tanh(h_i), so d xe / d h_i = 1 - tanh(h_i)^2."""
    def forward(self, h):
        return torch.tanh(h).sum(dim=-1, keepdim=True)


class StandIn(nn.Module):
    """Has what gru_loop_eigen uses of StatefulGRU: .rnn(u, h), .rnn.hidden and .out(h)."""
    def __init__(self, fn, hidden=1, out=None):
        super().__init__()
        self.rnn = Cell(fn, hidden)
        self.out = nn.Identity() if out is None else out


def one_pole(a):
    """h(n) = a (h(n-1) + sample), xe = h. A_h = a, b = a, c = 1, so M = 2a."""
    return StandIn(lambda u, h: a * (h + u[:, :1]))


def random_gru(variant, hidden=8):
    torch.manual_seed(0)
    config = {"variant": variant, "hidden": hidden, "zoneout": cs.GRU_TRAIN["zoneout"]}
    if variant == "windowed":
        config["window"] = cs.GRU_TRAIN["window"]
    model = build_model(config).double().eval()
    for p in model.parameters():
        p.requires_grad_(False)                                   # as gru_loop_eigen.main() does
    return model, config


def synthetic_signal(n=3000):
    """Second-order autoregressive process at a speech-like level, on the int16 grid."""
    rng = np.random.default_rng(0)
    e, x = rng.standard_normal(n), np.zeros(n)
    for i in range(2, n):
        x[i] = 1.6 * x[i - 1] - 0.8 * x[i - 2] + e[i]
    return np.round(0.1 * x / np.max(np.abs(x)) * 32768).astype(np.int16)


def rnn_step(model, sample, cond, h):
    """One step of model.rnn in numpy: h (hidden,) -> new h (hidden,)."""
    with torch.no_grad():
        u = torch.cat([torch.tensor([[float(sample)]], dtype=torch.float64), torch.as_tensor(cond, dtype=torch.float64)[None]], dim=-1)
        return model.rnn(u, torch.as_tensor(h, dtype=torch.float64)[None])[0].numpy()


def central(f, v, eps=1e-6):
    """Central differences of the vector function f at the vector v: J[i, j] = d f_i / d v_j."""
    cols = []
    for j in range(v.size):
        up, dn = v.copy(), v.copy()
        up[j] += eps
        dn[j] -= eps
        cols.append((np.atleast_1d(f(up)) - np.atleast_1d(f(dn))) / (2 * eps))
    return np.stack(cols, axis=1)


def bits_by_hand(eig):
    """sum of log2 |eta| over |eta| >= 1, and the count, written without gru_loop_eigen."""
    mag = np.abs(np.asarray(eig))
    return np.sum(np.log2(np.maximum(mag, 1.0)), axis=-1), np.sum(mag >= 1.0, axis=-1)


def same_set(a, b, tol=1e-9):
    """Two lists of complex numbers are the same up to order."""
    a, b = np.sort_complex(np.asarray(a, dtype=complex)), np.sort_complex(np.asarray(b, dtype=complex))
    return a.shape == b.shape and np.allclose(a, b, rtol=0, atol=tol)


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def stand_in_fixed(path):
    """codec_settings.FIXED pointed at a stand-in coefficient file for the length of a test."""
    saved = dict(cs.FIXED)
    cs.FIXED.update(coefs=str(path), key="order_2")
    try:
        yield
    finally:
        cs.FIXED.clear()
        cs.FIXED.update(saved)


def run_main(argv):
    """gru_loop_eigen.main() with a command line. Returns (exit code or message, stdout, stderr); 0 = ran to the end."""
    out, err, code, old = io.StringIO(), io.StringIO(), 0, sys.argv
    sys.argv = ["gru_loop_eigen.py"] + [str(a) for a in argv]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            le.main()
    except SystemExit as e:
        code = 0 if e.code is None else e.code
    finally:
        sys.argv = old
    return code, out.getvalue(), err.getvalue()


def files_under(folder):
    return sorted(str(p) for p in Path(folder).rglob("*") if p.is_file()) if Path(folder).exists() else []


# ------------------------------------------------------------------ a temporary folder with random checkpoints and a wav
class Work:
    """Built on first use. Stand-in fixed coefficients are [1.5, 1.0] (roots 2 and -0.5, 1 bit)."""
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tgle_")
        self.dir = Path(self.tmp.name).resolve()
        self.raw = synthetic_signal()
        self.x = self.raw.astype(np.float64) / 32768.0
        self.wav = self.dir / "synthetic.wav"
        wavfile.write(self.wav, gj.FS, self.raw)
        self.fixed = self.dir / "fixed_stand_in.npz"
        np.savez(self.fixed, order_2=np.array([1.5, 1.0]))
        self.model, self.config, self.ckpt = {}, {}, {}
        for variant in ("stateful", "windowed"):
            self.model[variant], self.config[variant] = random_gru(variant)
            folder = self.dir / "ckpt" / f"random_{variant}_h8"
            folder.mkdir(parents=True)
            self.ckpt[variant] = folder / "best.pt"
            save_checkpoint(self.ckpt[variant], self.model[variant], self.config[variant], {"note": "random weights for test_gru_loop_eigen.py"})
        self.runs = {}

    def run(self, variant, quantizer, bits, hop=None):
        """One command-line run, kept. Returns (code, stdout, stderr, npz as a dict, _run.json, out-dir)."""
        key = (variant, quantizer, bits, hop)
        if key not in self.runs:
            out_dir = self.dir / f"out_hop{hop}"
            argv = ["--model", self.ckpt[variant], "--wav", self.wav, "--quantizer", quantizer, "--bits", bits, "--out-dir", out_dir]
            if hop is not None:
                argv += ["--hop", hop]
            with stand_in_fixed(self.fixed):
                code, out, err = run_main(argv)
            stem = out_dir / f"random_{variant}_h8" / f"synthetic_{quantizer}{bits}"
            npz, run = None, None
            if code == 0:
                with np.load(f"{stem}.npz") as z:
                    npz = {k: z[k] for k in z.files}
                with open(f"{stem}_run.json") as f:
                    run = json.load(f)
            self.runs[key] = (code, out, err, npz, run, out_dir)
        return self.runs[key]


_WORK = None


def work():
    global _WORK
    if _WORK is None:
        _WORK = Work()
    return _WORK


def good_run(variant, quantizer, bits, hop=None):
    code, out, err, npz, run, out_dir = work().run(variant, quantizer, bits, hop)
    assert code == 0, f"the run stopped: {code!r} {err.strip()[-300:]}"
    return npz, run, out_dir


RUNS = [("stateful", "mulaw", 3), ("stateful", "jayant", 4), ("windowed", "mulaw", 3), ("windowed", "jayant", 4)]


# ================================================================== bits_needed (promises 1 to 5)
def test_p01_bits_needed_2_and_half():
    """log2(2) = 1; 0.5 is inside the circle and adds nothing."""
    bits, count = le.bits_needed(np.array([2.0, 0.5]))
    assert abs(bits - 1.0) < 1e-12 and count == 1, f"bits {bits}, count {count}"


def test_p02_bits_needed_all_inside():
    bits, count = le.bits_needed(np.array([0.9, -0.5, 0.3 + 0.4j, 0.0]))
    assert bits == 0.0 and count == 0, f"bits {bits}, count {count}"


def test_p03_bits_needed_on_the_circle():
    """|eta| = 1 exactly: log2(1) = 0 bits, and it is counted (>=)."""
    bits, count = le.bits_needed(np.array([1.0, -1.0, 1j, 0.5]))
    assert bits == 0.0 and count == 3, f"bits {bits}, count {count}"


def test_p04_bits_needed_complex_pair():
    """A conjugate pair of magnitude 2: log2(2) + log2(2) = 2 bits, count 2."""
    pair = 2.0 * np.exp(1j * np.array([0.7, -0.7]))
    bits, count = le.bits_needed(pair)
    assert abs(bits - 2.0) < 1e-12 and count == 2, f"bits {bits}, count {count}"


def test_p05_bits_needed_one_value_per_row():
    eig = np.array([[2.0, 0.5], [0.9, 0.1], [4.0, 2.0], [1.0, 8.0]])
    bits, count = le.bits_needed(eig)
    assert bits.shape == (4,) and count.shape == (4,), f"shapes {bits.shape}, {count.shape}"
    assert np.allclose(bits, [1.0, 0.0, 3.0, 3.0], atol=1e-12), f"bits {bits}"       # log2: 1; 0; 2 + 1; 0 + 3
    assert np.array_equal(count, [1, 0, 2, 2]), f"count {count}"


# ================================================================== companion_eig (promises 6 to 8)
def test_p06_companion_eig_lag_order():
    """taps [1.5, 1.0], lag 1 first: z^2 - 1.5 z - 1 = (z - 2)(z + 0.5). The
    reversed order would give z^2 - z - 1.5, roots (1 +- sqrt 7) / 2 = 1.82, -0.82."""
    roots = le.companion_eig(np.array([1.5, 1.0]))[0]
    assert same_set(roots, [2.0, -0.5]), f"roots {roots}"
    assert not same_set(roots, [(1 + np.sqrt(7)) / 2, (1 - np.sqrt(7)) / 2], tol=1e-3), "roots are those of the reversed taps"


def test_p07_companion_eig_1d_and_2d():
    taps = np.array([0.9, -0.2, 0.05])
    one, two = le.companion_eig(taps), le.companion_eig(taps[None])
    assert one.shape == (1, 3) and two.shape == (1, 3), f"shapes {one.shape}, {two.shape}"
    assert same_set(one[0], two[0], tol=0), "1-D and 2-D input give different roots"


def test_extra_companion_eig_is_the_companion_matrix():
    """Extra. The header says the windowed loop's M is the companion matrix of
    the taps. Here that matrix is written out (state = the last W samples,
    newest first: first row the taps, ones below the diagonal) and handed to
    numpy.linalg.eigvals, which does not go through numpy.roots."""
    rng = np.random.default_rng(5)
    taps = rng.uniform(-0.6, 0.6, (6, 10))
    taps[2, 6:] = 0.0                                             # a predictor shorter than the window: the missing roots are 0
    got = le.companion_eig(taps)
    assert got.shape == (6, 10), f"shape {got.shape}"
    for row, g in zip(taps, got):
        m = np.zeros((10, 10))
        m[0] = row
        m[np.arange(1, 10), np.arange(9)] = 1.0
        assert same_set(g, np.linalg.eigvals(m), tol=1e-7), "roots differ from the eigenvalues of the companion matrix"


def test_p08_fixed_lpc_roots_on_elle():
    """The fixed LPC coefficients (codec_settings.FIXED): all roots inside the
    unit circle, largest |root| 0.8341 (handoff, promise 8)."""
    if not Path(cs.FIXED["coefs"]).exists():
        raise NotRun(f"missing {cs.FIXED['coefs']}")
    roots = le.companion_eig(gj.fixed_coefficients())[0]
    assert np.all(np.abs(roots) < 1.0), f"largest |root| {np.max(np.abs(roots)):.4f}"
    assert f"{np.max(np.abs(roots)):.4f}" == REGRESSION_FIXED[0], f"largest |root| {np.max(np.abs(roots)):.4f}, expected {REGRESSION_FIXED[0]}"
    assert le.bits_needed(roots)[0] == 0.0, "bits needed is not 0"


# ================================================================== windowed_taps -> companion_eig (promise 9)
def test_p09_linear_windowed_through_taps_and_roots():
    """xe = 1.5 xr(n-1) + 1.0 xr(n-2), history passed oldest first: taps
    [1.5, 1.0], roots 2 and -0.5, 1 bit."""
    rng = np.random.default_rng(1)
    hist = rng.standard_normal((7, 2))                            # columns: xr(n-2), xr(n-1)
    taps, xe, _ = gj.windowed_taps(LinearWindowed([1.5, 1.0]), hist, conditioning("mulaw", 2, np.full(7, -4.0)))
    assert np.allclose(xe, 1.5 * hist[:, 1] + 1.0 * hist[:, 0], atol=1e-12), "the stand-in is not the predictor described"
    assert np.allclose(taps, [1.5, 1.0], atol=1e-12), f"taps {taps[0]}"
    eig = le.companion_eig(taps)
    for row in eig:
        assert same_set(row, [2.0, -0.5]), f"roots {row}"
    bits, count = le.bits_needed(eig)
    assert np.allclose(bits, 1.0, atol=1e-9) and np.all(count == 1), f"bits {bits}, count {count}"


# ================================================================== loop_jacobian (promises 10 to 15)
def _gru_case(n=4):
    model, _ = random_gru("stateful")
    rng = np.random.default_rng(6)
    sample = 0.1 * rng.standard_normal(n)
    cond = conditioning("mulaw", 2, rng.uniform(-10, -2, n))
    h_prev = 0.5 * rng.standard_normal((n, model.rnn.hidden))
    return model, sample, cond, h_prev


def test_p10_a_h_and_b_against_central_differences():
    """Real StatefulGRU, random weights, float64, four rows at once."""
    model, sample, cond, h_prev = _gru_case()
    _, a_h, b, _, _ = le.loop_jacobian(model, sample, cond, h_prev)
    for i in range(len(sample)):
        fd_a = central(lambda h: rnn_step(model, sample[i], cond[i], h), h_prev[i])
        fd_b = central(lambda s: rnn_step(model, s[0], cond[i], h_prev[i]), np.array([sample[i]]))[:, 0]
        err_a, err_b = np.max(np.abs(a_h[i] - fd_a)), np.max(np.abs(b[i] - fd_b))
        assert err_a <= 1e-8, f"row {i}: A_h differs from central differences by {err_a:.2e}"
        assert err_b <= 1e-8, f"row {i}: b differs from central differences by {err_b:.2e}"


def test_p11_m_is_a_h_plus_outer_b_c():
    model, sample, cond, h_prev = _gru_case()
    m, a_h, b, c, _ = le.loop_jacobian(model, sample, cond, h_prev)
    assert m.shape == (4, 8, 8) and a_h.shape == (4, 8, 8) and b.shape == (4, 8) and c.shape == (4, 8), "shapes"
    for i in range(4):
        assert np.allclose(m[i], a_h[i] + np.outer(b[i], c[i]), rtol=0, atol=1e-14), f"row {i}: M is not A_h + outer(b, c)"
    assert np.allclose(c, model.out.weight.detach().numpy()[0], atol=1e-14), "c is not the output layer's weight row"


def test_extra_m_against_the_free_running_loop():
    """Extra. Promise 11 checks the sum, not that the sum is the loop's Jacobian.
    Here the loop is run with the quantizer silent, h -> rnn([out(h), cond], h),
    and differenced directly; that never forms A_h, b or c. The header's F(h, u)
    with u = 0."""
    model, _, cond, h_prev = _gru_case()

    def loop(h, cond_row):
        with torch.no_grad():
            xe = float(model.out(torch.as_tensor(h)[None]).reshape(-1)[0])
        return rnn_step(model, xe, cond_row, h)
    with torch.no_grad():
        sample = model.out(torch.as_tensor(h_prev)).reshape(-1).numpy()         # the sample the silent loop feeds back
    m, _, _, _, _ = le.loop_jacobian(model, sample, cond, h_prev)
    for i in range(len(sample)):
        err = np.max(np.abs(m[i] - central(lambda h: loop(h, cond[i]), h_prev[i])))
        assert err <= 1e-8, f"row {i}: M differs from central differences of the free-running loop by {err:.2e}"


def test_extra_loop_jacobian_rows_do_not_mix():
    """Extra. The script computes a whole batch with one gradient call per
    state value ("the rows of the batch are independent"). Each row of a batch
    must equal the same row computed alone."""
    model, sample, cond, h_prev = _gru_case()
    batch = le.loop_jacobian(model, sample, cond, h_prev)
    for i in range(len(sample)):
        alone = le.loop_jacobian(model, sample[i:i + 1], cond[i:i + 1], h_prev[i:i + 1])
        for name, got, want in zip(("M", "A_h", "b", "c", "h"), batch, alone):
            assert np.allclose(got[i], want[0], rtol=0, atol=1e-14), f"row {i}: {name} changes when computed in a batch"


def test_p12_c_is_taken_at_h_prev():
    """Output layer xe = sum tanh(h_i): c_i = 1 - tanh(h_i)^2, different at
    h_prev and at the new state. Cell: h' = 0.5 h + 0.3 sample."""
    model = StandIn(lambda u, h: 0.5 * h + 0.3 * u[:, :1], hidden=2, out=TanhSum())
    h_prev, sample = np.array([[0.8, -1.5], [0.2, 2.0]]), np.array([1.0, -2.0])
    m, a_h, b, c, h = le.loop_jacobian(model, sample, np.zeros((2, COND_DIM)), h_prev)
    at_prev, at_new = 1 - np.tanh(h_prev) ** 2, 1 - np.tanh(h) ** 2
    assert np.max(np.abs(at_prev - at_new)) > 0.1, "the stand-in does not separate the two cases"
    assert np.allclose(c, at_prev, atol=1e-12), f"c is not d out / d h at h_prev: {c}"
    assert np.allclose(a_h, 0.5 * np.eye(2), atol=1e-12) and np.allclose(b, 0.3, atol=1e-12), "A_h or b of the stand-in"
    for i in range(2):
        assert np.allclose(m[i], 0.5 * np.eye(2) + 0.3 * np.outer(np.ones(2), at_prev[i]), atol=1e-12), f"row {i}: M"


def test_p13_one_pole():
    """h(n) = 0.8 (h(n-1) + sample), out = h: A_h = 0.8, b = 0.8, c = 1,
    M = 1.6, bits = log2(1.6) = 0.678."""
    m, a_h, b, c, h = le.loop_jacobian(one_pole(0.8), [0.3, -0.1], conditioning("jayant", 4, np.array([-8.0, -5.0])), np.array([[0.2], [0.7]]))
    assert np.allclose(a_h, 0.8, atol=1e-12) and np.allclose(b, 0.8, atol=1e-12) and np.allclose(c, 1.0, atol=1e-12), f"A_h {a_h.ravel()}, b {b.ravel()}, c {c.ravel()}"
    assert np.allclose(m, 1.6, atol=1e-12), f"M {m.ravel()}"
    bits, count = le.bits_needed(np.linalg.eigvals(m))
    assert np.allclose(bits, np.log2(1.6), atol=1e-12) and np.all(count == 1), f"bits {bits}"
    assert f"{bits[0]:.3f}" == "0.678", f"bits print as {bits[0]:.3f}"


def test_p14_returned_h_is_the_rnn_step():
    model, sample, cond, h_prev = _gru_case()
    h = le.loop_jacobian(model, sample, cond, h_prev)[4]
    for i in range(len(sample)):
        assert np.allclose(h[i], rnn_step(model, sample[i], cond[i], h_prev[i]), rtol=0, atol=1e-15), f"row {i}: h is not model.rnn([sample, cond], h_prev)"


def test_p15_parameters_untouched():
    model, sample, cond, h_prev = _gru_case()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    le.loop_jacobian(model, sample, cond, h_prev)
    for name, p in model.named_parameters():
        assert p.grad is None, f"{name} received a gradient"
        assert not p.requires_grad, f"{name} was switched to requires_grad"
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), f"{k} changed"


# ================================================================== settle (promises 16 and 17)
def test_p16_settle_contracting():
    """h' = 0.5 h + 7 sample + cond[0]. On zero input with cond[0] = 0.25 the
    fixed point is 0.5. With any other sample input, or without the
    conditioning, it would settle somewhere else."""
    model = StandIn(lambda u, h: 0.5 * h + 7.0 * u[:, :1] + u[:, 1:2])
    cond_row = np.full(COND_DIM, 0.25)
    result = le.settle(model, cond_row)
    assert len(result) == 4, f"settle returns {len(result)} values, expected 4"
    h0, steps, settled, last = result
    assert settled is True, "not settled"
    assert last <= le.SETTLE_TOL, f"last change {last:.2e} above {le.SETTLE_TOL:.0e}"
    assert h0.shape == (1,) and abs(h0[0] - 0.5) < 1e-11, f"h0 = {h0}, expected 0.5"
    assert np.max(np.abs(rnn_step(model, 0.0, cond_row, h0) - h0)) <= le.SETTLE_TOL, "h0 is not a fixed point of the zero-input step"
    assert 1 < steps < le.SETTLE_MAX, f"steps {steps}"


def test_p17_settle_period_two():
    """h' = 1 - h from 0: 1, 0, 1, 0, ... moves by 1 every step."""
    with patched(le, "SETTLE_MAX", 50):
        h0, steps, settled, last = le.settle(StandIn(lambda u, h: 1.0 - h + 0.0 * u[:, :1]), np.zeros(COND_DIM))
    assert settled is False and steps == 50, f"settled {settled}, steps {steps}"
    assert last > le.SETTLE_TOL and abs(last - 1.0) < 1e-12, f"last change {last}"


def test_p17_settle_growing():
    """h' = 2 h + 1 from 0: 1, 3, 7, ... never settles."""
    with patched(le, "SETTLE_MAX", 50):
        h0, steps, settled, last = le.settle(StandIn(lambda u, h: 2.0 * h + 1.0 + 0.0 * u[:, :1]), np.zeros(COND_DIM))
    assert settled is False and steps == 50, f"settled {settled}, steps {steps}"
    assert last > le.SETTLE_TOL, f"last change {last}"


# ================================================================== reach (promises 18 to 20)
def test_p18_reach_empty():
    assert len(le.reach(np.diag([0.5, -0.9]), np.array([1.0, 1.0]))) == 0, "not empty with every |eta| < 1"
    assert len(le.reach(np.diag([2.0, 0.5]), np.zeros(2))) == 0, "not empty with b all zero"


def test_p19_reach_diagonal():
    """m = diag(2, 3, 0.5), b along the second axis: the mode with eta = 2 gets
    0, the mode with eta = 3 gets 1, and 0.5 is not listed."""
    r = le.reach(np.diag([2.0, 3.0, 0.5]), np.array([0.0, 1.0, 0.0]))
    assert r.shape == (2,), f"{len(r)} values, expected 2"
    assert np.allclose(np.sort(r), [0.0, 1.0], atol=1e-12), f"reach {r}"


def test_extra_reach_uses_left_eigenvectors():
    """Extra. On a diagonal matrix left and right eigenvectors are the same, so
    promise 19 cannot tell them apart. m = [[2, 1], [0, 0.5]]: for eta = 2 the
    left eigenvector is (3, 2) (check: (3, 2) m = (6, 4)), the right one is
    (1, 0). b = (2, -3) is orthogonal to the left one, so the answer is 0; with
    the right eigenvector it would be 2 / sqrt(13) = 0.555."""
    m, b = np.array([[2.0, 1.0], [0.0, 0.5]]), np.array([2.0, -3.0])
    assert np.allclose(np.array([3.0, 2.0]) @ m, 2.0 * np.array([3.0, 2.0])), "the docstring's left eigenvector is wrong"
    r = le.reach(m, b)
    assert r.shape == (1,) and abs(r[0]) < 1e-12, f"reach {r}, expected 0"
    r = le.reach(m, np.array([3.0, 2.0]))                         # b along the left eigenvector: 1
    assert abs(r[0] - 1.0) < 1e-12, f"reach {r}, expected 1"


def test_p20_reach_between_0_and_1():
    """Random matrices scaled to have eigenvalues outside the circle, and a
    rotation scaled by 1.2 (a complex pair, complex eigenvectors)."""
    rng = np.random.default_rng(7)
    cases = [(1.5 * rng.standard_normal((6, 6)), rng.standard_normal(6)) for _ in range(20)]
    th = 0.9
    cases.append((1.2 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]), np.array([1.0, 0.0])))
    seen = 0
    for m, b in cases:
        r = le.reach(m, b)
        assert len(r) == int(np.sum(np.abs(np.linalg.eigvals(m)) >= 1.0)), "one value per eigenvalue with |eta| >= 1"
        assert np.all(np.isreal(r)) and np.all(r >= 0.0) and np.all(r <= 1.0 + 1e-12), f"reach outside [0, 1]: {r}"
        seen += len(r)
    assert seen > 20, "too few eigenvalues outside the circle for the test to mean anything"
    assert np.allclose(le.reach(*cases[-1]), 1 / np.sqrt(2), atol=1e-12), "rotation: |w^T b| / (|w| |b|) is 1 / sqrt 2 for w = (1, +-i)"


# ================================================================== measure with stand-ins: known answers end to end
def _measure(model, config, quantizer, bits, hop, x=None):
    w = work()
    with stand_in_fixed(w.fixed):
        return le.measure(model, config, w.x if x is None else x, quantizer, bits, cs.quantizer_param("gru", quantizer, bits), "unused.pt", hop)


def test_extra_measure_one_pole_end_to_end():
    """Extra. Promise 13 through measure(): with the one-pole stand-in in place
    of the GRU, EVERY position of a signal must give M = 1.6 and 0.678 bits,
    A_h = 0.8, and the silent fixed point is h = 0 with M = 1.6 and reach 1
    (b = 0.8 lies along the only mode). The stand-in fixed coefficients
    [1.5, 1.0] must come out as roots 2 and -0.5."""
    out, info = _measure(one_pole(0.8), {"variant": "stateful"}, "mulaw", 2, 20)
    assert np.allclose(out["eig_loop"], 1.6, atol=1e-12) and out["eig_loop"].shape == (len(out["n"]), 1), "eig_loop is not 1.6 everywhere"
    assert np.allclose(out["eig_open"], 0.8, atol=1e-12), "eig_open is not 0.8 everywhere"
    assert np.allclose(out["bits_needed"], np.log2(1.6), atol=1e-12) and np.all(out["n_outside"] == 1), "bits_needed is not log2(1.6) everywhere"
    fp = info["fixed_point"]
    assert fp["settled"] is True and abs(fp["prediction_at_silence"]) < 1e-12, f"fixed point {fp}"
    assert np.allclose(out["fp_eig_loop"], 1.6, atol=1e-12) and np.allclose(out["fp_eig_open"], 0.8, atol=1e-12), "fixed-point eigenvalues"
    assert np.allclose(out["fp_reach"], 1.0, atol=1e-12), f"fp_reach {out['fp_reach']}"
    assert info["state_check"] <= le.CHECK_TOL, f"state_check {info['state_check']}"
    assert np.array_equal(out["a_fixed"], [1.5, 1.0]) and same_set(out["eig_fixed"], [2.0, -0.5]), "fixed LPC control"
    lines = le.summary(out, info, 2, "stateful")
    assert any("eigenvalues with |eta| >= 1: 1; bits needed: 0.678" in s for s in lines), "summary, section 1"
    assert any("bits needed exceeds R = 2: 0 (0.0%)" in s for s in lines), "summary, section 2"
    assert any("roots with |z| >= 1: 1; bits needed: 1.000" in s for s in lines), "summary, section 3"


def test_extra_measure_linear_windowed_end_to_end():
    """Extra. Promise 9 through measure(): a linear windowed predictor with
    taps [1.5, 1.0] must give those taps, roots 2 and -0.5 and 1 bit at every
    position and at the silent fixed point."""
    out, info = _measure(LinearWindowed([1.5, 1.0]), {"variant": "windowed", "window": 2}, "mulaw", 2, 20)
    assert np.allclose(out["taps"], [1.5, 1.0], atol=1e-12), "taps"
    assert all(same_set(row, [2.0, -0.5]) for row in out["eig_loop"]), "eig_loop"
    assert np.allclose(out["bits_needed"], 1.0, atol=1e-9) and np.all(out["n_outside"] == 1), "bits_needed"
    assert same_set(out["fp_eig_loop"], [2.0, -0.5]), "fp_eig_loop"
    assert "eig_open" not in out and "fp_eig_open" not in out and "fp_reach" not in out, "stateful-only arrays in a windowed result"


def test_extra_measure_when_silence_does_not_settle():
    """Extra. The header says: "If the zero-input run does not settle, that is
    printed and no fixed-point figures are given." Cell h' = 1 - h never
    settles (promise 17). Along the file its M is -1 at every position:
    |eta| = 1, counted, 0 bits."""
    model = StandIn(lambda u, h: 1.0 - h + 0.0 * u[:, :1])
    with patched(le, "SETTLE_MAX", 50):
        out, info = _measure(model, {"variant": "stateful"}, "mulaw", 2, 20)
        lines = le.summary(out, info, 2, "stateful")
    fp = info["fixed_point"]
    assert fp["settled"] is False and fp["settle_steps"] == 50, f"fixed point {fp}"
    assert not [k for k in out if k.startswith("fp_")], f"fixed-point arrays saved without a fixed point: {[k for k in out if k.startswith('fp_')]}"
    assert any("did not settle in 50 steps" in s and "no fixed-point figures" in s for s in lines), "summary does not say it did not settle"
    assert np.allclose(out["eig_loop"], -1.0, atol=1e-12) and np.all(out["n_outside"] == 1) and np.all(out["bits_needed"] == 0.0), "along the file"


# ================================================================== measure and the output files (promises 21 to 29)
def _expected_positions(window, hop, length):
    m = max(window, cs.SEGSNR["segment"])
    first = next(n for n in range(0, length + hop, hop) if n >= m)
    return np.arange(first, length, hop)


def test_p21_positions():
    """Default hop and hop 64, both model types; then a window longer than the
    segment (131 against 128) with hop 2, where the window must set the start:
    132, not 128."""
    w = work()
    seg = cs.SEGSNR["segment"]
    for variant in ("stateful", "windowed"):
        window = 1 if variant == "stateful" else w.config[variant]["window"]
        for hop in (None, 64):
            npz, run, _ = good_run(variant, "mulaw", 3, hop)
            step = run["hop"]
            assert step == (20 if hop is None else hop), f"hop recorded as {step}"
            n = npz["n"]
            assert np.array_equal(n, _expected_positions(window, step, len(w.x))), f"{variant}, hop {step}: positions start {n[:3]}, end {n[-1]}"
            assert np.all(n % step == 0) and n[0] >= max(window, seg) and n[0] - step < max(window, seg) and n[-1] < len(w.x) <= n[-1] + step, f"{variant}, hop {step}"
    a = np.zeros(131)
    a[:2] = [0.5, 0.2]
    out, _ = _measure(LinearWindowed(a), {"variant": "windowed", "window": 131}, "mulaw", 3, 2)
    assert seg < 131, "codec_settings SEGSNR segment is 131 or more: this case needs a longer window"
    assert out["n"][0] == 132 and np.array_equal(out["n"], _expected_positions(131, 2, len(w.x))), f"window 131, hop 2: first position {out['n'][0]}"


def _no_coder(variant, quantizer):
    w = work()
    bits = 3
    qparam = cs.quantizer_param("gru", quantizer, bits)

    def refuse(*a, **k):
        raise AssertionError("encode() was called")
    with patched(le, "encode", refuse), stand_in_fixed(w.fixed):
        out, info = le.measure(w.model[variant], w.config[variant], w.x, quantizer, bits, qparam, w.ckpt[variant], 20)
    first = q.Law(quantizer, bits, qparam).first_step
    assert out["step"].shape == w.x.shape and np.all(out["step"] == first), f"{quantizer}: step is not Law.first_step = {first} everywhere"
    assert info["linearized_on"] == "the clean signal, constant step", f"linearized_on: {info['linearized_on']!r}"
    assert info["fixed_point"]["silent_step"] == first, f"silent_step {info['fixed_point']['silent_step']}, expected {first}"
    assert "encode_seconds_wall_clock" not in info, "an encode time is recorded"
    assert np.array_equal(out["x"], w.x), "x in the output is not the input"


def test_p22_fixed_laws_run_no_coder_stateful():
    for quantizer in ("mulaw", "alaw", "uniform"):
        _no_coder("stateful", quantizer)


def test_p22_fixed_laws_run_no_coder_windowed():
    for quantizer in ("mulaw", "alaw", "uniform"):
        _no_coder("windowed", quantizer)


def _jayant(variant):
    w = work()
    bits = 4
    qparam = cs.quantizer_param("gru", "jayant", bits)
    calls = []

    def counting(*a, **k):
        calls.append(a)
        return encode(*a, **k)
    with patched(le, "encode", counting):
        npz, run, _ = good_run(variant, "jayant", bits)
    if calls:                                                     # empty when another test already made this run
        assert len(calls) == 1, f"encode() called {len(calls)} times"
    trace = {}
    encode(w.x, "jayant", bits, qparam, {"kind": "gru", "model": str(w.ckpt[variant])}, trace)
    assert np.array_equal(npz["step"], trace["step"]), "step is not the coder's step sequence"
    assert len(np.unique(npz["step"])) > 1, "the coder's step never changed: the test signal does not exercise Jayant"
    assert run["linearized_on"] == "the coder's reconstruction and steps", f"linearized_on: {run['linearized_on']!r}"
    assert run["fixed_point"]["silent_step"] == q.Law("jayant", bits, qparam).step_min, f"silent_step {run['fixed_point']['silent_step']}"
    assert "encode_seconds_wall_clock" in run, "no encode time recorded"
    return npz, run, trace


def test_p23_jayant_runs_the_coder_stateful():
    """Also: the Jacobians are taken on the coder's reconstruction. The saved
    eigenvalues are recomputed here at three positions from the trace of a
    separate encode() call."""
    w = work()
    npz, run, trace = _jayant("stateful")
    xr, model = trace["xr_local"], w.model["stateful"]
    states = gj.stateful_states(model, xr, trace["step"], "jayant", 4)
    for i in (0, len(npz["n"]) // 2, len(npz["n"]) - 1):
        n = int(npz["n"][i])
        m = le.loop_jacobian(model, [xr[n - 1]], conditioning("jayant", 4, np.log2(trace["step"][n]))[None], states[n - 1][None])[0][0]
        assert same_set(npz["eig_loop"][i], np.linalg.eigvals(m), tol=1e-9), f"n = {n}: eig_loop is not the Jacobian on the coder's reconstruction"


def test_p23_jayant_runs_the_coder_windowed():
    w = work()
    npz, run, trace = _jayant("windowed")
    xr, win = trace["xr_local"], w.config["windowed"]["window"]
    for i in (0, len(npz["n"]) // 2, len(npz["n"]) - 1):
        n = int(npz["n"][i])
        taps, _, _ = gj.windowed_taps(w.model["windowed"], xr[n - win:n][None], conditioning("jayant", 4, np.log2(trace["step"][n]))[None])
        assert np.allclose(npz["taps"][i], taps[0], rtol=0, atol=1e-12), f"n = {n}: taps are not taken on the coder's reconstruction"


def test_p24_state_check_recorded():
    for quantizer, bits in (("mulaw", 3), ("jayant", 4)):
        _, run, _ = good_run("stateful", quantizer, bits)
        assert "state_check" in run and run["state_check"] <= le.CHECK_TOL, f"{quantizer}: state_check {run.get('state_check')}"


def test_p24_misaligned_states_stop_the_run():
    """The states handed to the Jacobian are shifted by one sample. The run
    must stop with "Nothing saved" and write no file."""
    w = work()
    out_dir = w.dir / "out_misaligned"
    real = le.stateful_states
    with patched(le, "stateful_states", lambda *a, **k: np.roll(real(*a, **k), 1, axis=0)), stand_in_fixed(w.fixed):
        code, out, err = run_main(["--model", w.ckpt["stateful"], "--wav", w.wav, "--quantizer", "mulaw", "--bits", 3, "--out-dir", out_dir])
    assert isinstance(code, str) and "Nothing saved" in code and "misaligned" in code, f"ended with {code!r}"
    assert not files_under(out_dir), f"files written: {files_under(out_dir)}"


def test_p25_arrays_in_the_npz():
    both = {"n", "x", "step", "ref_rms", "bits_needed", "n_outside", "a_fixed", "eig_fixed", "eig_loop"}
    w = work()
    for variant, quantizer, bits in RUNS:
        npz, run, _ = good_run(variant, quantizer, bits)
        want = set(both)
        if variant == "stateful":
            want |= {"eig_open"}
            if run["fixed_point"]["settled"]:
                want |= {"fp_eig_loop", "fp_eig_open", "fp_reach"}
        else:
            want |= {"taps", "fp_eig_loop"}
        assert set(npz) == want, f"{variant} {quantizer}: missing {sorted(want - set(npz))}, not expected {sorted(set(npz) - want)}"
        n, hidden = len(npz["n"]), w.config[variant]["hidden"]
        width = hidden if variant == "stateful" else w.config[variant]["window"]
        assert npz["eig_loop"].shape == (n, width), f"{variant} {quantizer}: eig_loop shape {npz['eig_loop'].shape}"
        assert npz["bits_needed"].shape == (n,) and npz["n_outside"].shape == (n,) and npz["ref_rms"].shape == (n,), "one value per position"
        seg = cs.SEGSNR["segment"]
        rms = np.array([np.sqrt(np.mean(w.x[k - seg:k] ** 2)) for k in npz["n"]])
        assert np.allclose(npz["ref_rms"], rms, rtol=1e-12, atol=0), f"{variant} {quantizer}: ref_rms is not the RMS of the {seg} samples before n"
        assert np.array_equal(npz["x"], w.x), f"{variant} {quantizer}: x"
        assert np.array_equal(npz["a_fixed"], [1.5, 1.0]) and same_set(npz["eig_fixed"], [2.0, -0.5]), f"{variant} {quantizer}: fixed LPC control"


def test_p26_bits_needed_matches_saved_eigenvalues():
    for variant, quantizer, bits in RUNS:
        npz, _, _ = good_run(variant, quantizer, bits)
        again_bits, again_count = le.bits_needed(npz["eig_loop"])
        hand_bits, hand_count = bits_by_hand(npz["eig_loop"])
        assert np.array_equal(npz["bits_needed"], again_bits) and np.array_equal(npz["n_outside"], again_count), f"{variant} {quantizer}: not bits_needed(eig_loop)"
        assert np.allclose(npz["bits_needed"], hand_bits, rtol=0, atol=1e-12) and np.array_equal(npz["n_outside"], hand_count), f"{variant} {quantizer}: not the sum written by hand"


def test_p27_windowed_silent_fixed_point():
    """The zero window with the silent conditioning: recomputed here from the
    model. mulaw: the step is Law.first_step; jayant: Law.step_min."""
    w = work()
    model, win = w.model["windowed"], w.config["windowed"]["window"]
    for quantizer, bits in (("mulaw", 3), ("jayant", 4)):
        npz, run, _ = good_run("windowed", quantizer, bits)
        fp = run["fixed_point"]
        assert fp["settled"] is True and fp["settle_steps"] == 0 and fp["settle_last_moved"] == 0.0, f"{quantizer}: {fp}"
        law = q.Law(quantizer, bits, cs.quantizer_param("gru", quantizer, bits))
        step = law.step_min if quantizer == "jayant" else law.first_step
        assert fp["silent_step"] == step, f"{quantizer}: silent_step {fp['silent_step']}, expected {step}"
        taps, xe, _ = gj.windowed_taps(model, np.zeros((1, win)), conditioning(quantizer, bits, np.log2(step))[None])
        assert abs(fp["prediction_at_silence"] - xe[0]) <= 1e-15, f"{quantizer}: prediction_at_silence"
        m = np.zeros((win, win))
        m[0] = taps[0]
        m[np.arange(1, win), np.arange(win - 1)] = 1.0
        assert same_set(npz["fp_eig_loop"], np.linalg.eigvals(m), tol=1e-7), f"{quantizer}: fp_eig_loop is not the zero window's companion matrix"


def test_extra_stateful_silent_fixed_point():
    """Extra. Promise 27's counterpart for the stateful model. The header says
    the fixed point is the state the model comes to on zero input with the
    silent conditioning, and M is taken there with sample input 0. Recomputed
    here by running the cell 5000 steps from zero and differencing the
    free-running loop with its output offset removed (u* = -out(h0))."""
    w = work()
    model = w.model["stateful"]
    for quantizer, bits in (("mulaw", 3), ("jayant", 4)):
        npz, run, _ = good_run("stateful", quantizer, bits)
        fp = run["fixed_point"]
        assert fp["settled"] is True, f"{quantizer}: the random GRU did not settle, so this test cannot check the fixed point: {fp}"
        law = q.Law(quantizer, bits, cs.quantizer_param("gru", quantizer, bits))
        step = law.step_min if quantizer == "jayant" else law.first_step
        assert fp["silent_step"] == step, f"{quantizer}: silent_step {fp['silent_step']}, expected {step}"
        cond = conditioning(quantizer, bits, np.log2(step))
        h0 = np.zeros(model.rnn.hidden)
        for _ in range(5000):
            h0 = rnn_step(model, 0.0, cond, h0)
        assert np.max(np.abs(rnn_step(model, 0.0, cond, h0) - h0)) < 1e-12, f"{quantizer}: 5000 steps did not reach the fixed point here"
        with torch.no_grad():
            xe0 = float(model.out(torch.as_tensor(h0)[None]).reshape(-1)[0])
        assert abs(fp["prediction_at_silence"] - xe0) < 1e-9, f"{quantizer}: prediction_at_silence {fp['prediction_at_silence']}, here {xe0}"

        def loop(h):
            with torch.no_grad():
                xe = float(model.out(torch.as_tensor(h)[None]).reshape(-1)[0])
            return rnn_step(model, xe - xe0, cond, h)
        assert same_set(npz["fp_eig_loop"], np.linalg.eigvals(central(loop, h0)), tol=1e-6), f"{quantizer}: fp_eig_loop"
        assert same_set(npz["fp_eig_open"], np.linalg.eigvals(central(lambda h: rnn_step(model, 0.0, cond, h), h0)), tol=1e-6), f"{quantizer}: fp_eig_open"
        assert len(npz["fp_reach"]) == int(np.sum(np.abs(npz["fp_eig_loop"]) >= 1.0)), f"{quantizer}: fp_reach has {len(npz['fp_reach'])} values"


def test_p28_qparam_comes_from_codec_settings():
    w = work()
    for variant, quantizer, bits in RUNS:
        _, run, _ = good_run(variant, quantizer, bits)
        assert run["qparam"] == cs.quantizer_param("gru", quantizer, bits), f"{variant} {quantizer} {bits}: qparam {run['qparam']}"
    out_dir = w.dir / "out_qparam"
    code, out, err = run_main(["--model", w.ckpt["stateful"], "--wav", w.wav, "--quantizer", "mulaw", "--bits", 3, "--qparam", 0.5, "--out-dir", out_dir])
    assert code == 2 and "--qparam" in err, f"a V given on the command line was not refused: {code!r} {err.strip()[-200:]}"
    assert not files_under(out_dir), "files written"


def test_p29_output_files():
    w = work()
    for variant, quantizer, bits in RUNS:
        npz, run, out_dir = good_run(variant, quantizer, bits)
        folder = out_dir / f"random_{variant}_h8"
        want = sorted(str(folder / f"synthetic_{quantizer}{bits}{end}") for end in (".npz", "_run.json"))
        got = [f for f in files_under(folder) if f"_{quantizer}{bits}" in f]
        assert got == want, f"{variant} {quantizer}: files {got}"
        for key in ("model_sha256", "hop", "qparam", "fixed_point", "summary"):
            assert key in run, f"{variant} {quantizer}: _run.json has no {key}"
        with open(w.ckpt[variant], "rb") as f:
            assert run["model_sha256"] == hashlib.sha256(f.read()).hexdigest(), f"{variant} {quantizer}: model_sha256 is not the checkpoint's"
        assert run["hop"] == 20 and run["quantizer"] == quantizer and run["bits"] == bits, f"{variant} {quantizer}: hop, quantizer or bits"
        assert run["active_rms"] == cs.SEGSNR["discard_rms"], f"{variant} {quantizer}: active_rms"
        code, out, _, _, _, _ = w.run(variant, quantizer, bits)
        assert run["summary"] == [s for s in out.splitlines() if s in run["summary"]], f"{variant} {quantizer}: the summary in _run.json is not what was printed"


# ================================================================== refusals (promises 30 to 33)
def _refused(argv, out_dir, words, code_wanted=2):
    with stand_in_fixed(work().fixed):
        code, out, err = run_main(argv)
    text = err if code_wanted == 2 else str(code)
    assert (code == 2) if code_wanted == 2 else isinstance(code, str), f"ended with {code!r}; stderr: {err.strip()[-200:]}"
    for word in words:
        assert word in text, f"the message does not say {word!r}: {text.strip()[-300:]}"
    assert not files_under(out_dir), f"files written: {files_under(out_dir)}"


def _args(model=None, wav=None, out_dir=None, extra=()):
    w = work()
    return ["--model", model or w.ckpt["stateful"], "--wav", wav or w.wav, "--quantizer", "mulaw", "--bits", 3, "--out-dir", out_dir, *extra]


def test_p30_hop_0_refused():
    out_dir = work().dir / "out_hop0"
    _refused(_args(out_dir=out_dir, extra=["--hop", 0]), out_dir, ["--hop must be at least 1"])


def _test_clean_tree():
    """<tmp>/test-clean/ with a copy of the checkpoint and the wav, and <tmp>/alias -> test-clean."""
    w = work()
    real, alias = w.dir / "test-clean", w.dir / "alias"
    if not real.exists():
        (real / "random_stateful_h8").mkdir(parents=True)
        (real / "random_stateful_h8" / "best.pt").write_bytes(w.ckpt["stateful"].read_bytes())
        (real / "synthetic.wav").write_bytes(w.wav.read_bytes())
        (real / "out").mkdir()
        os.symlink(real, alias, target_is_directory=True)
    return real, alias


def test_p31_test_clean_refused_in_each_path():
    real, _ = _test_clean_tree()
    out_dir = work().dir / "out_tc"
    _refused(_args(model=real / "random_stateful_h8" / "best.pt", out_dir=out_dir), out_dir, ["test-clean"])
    _refused(_args(wav=real / "synthetic.wav", out_dir=out_dir), out_dir, ["test-clean"])
    _refused(_args(out_dir=real / "out"), real / "out", ["test-clean"])


def test_p31_test_clean_refused_through_a_symlink():
    """The paths on the command line do not contain "test-clean"; what they point to does."""
    real, alias = _test_clean_tree()
    assert "test-clean" not in str(alias), "the temporary folder's own name contains test-clean"
    out_dir = work().dir / "out_tc_link"
    _refused(_args(model=alias / "random_stateful_h8" / "best.pt", out_dir=out_dir), out_dir, ["test-clean"])
    _refused(_args(wav=alias / "synthetic.wav", out_dir=out_dir), out_dir, ["test-clean"])
    _refused(_args(out_dir=alias / "out"), real / "out", ["test-clean"])


def test_p32_wav_format_refused():
    w = work()
    out_dir = w.dir / "out_wav"
    cases = {
        "float32.wav": (gj.FS, (w.x).astype(np.float32), "expected 16-bit mono"),
        "int32.wav": (gj.FS, w.raw.astype(np.int32) * 65536, "expected 16-bit mono"),
        "stereo.wav": (gj.FS, np.column_stack([w.raw, w.raw]), "expected 16-bit mono"),
        "rate16000.wav": (16000, w.raw, "sampling rate is 16000 Hz"),
    }
    for name, (fs, data, words) in cases.items():
        wavfile.write(w.dir / name, fs, data)
        _refused(_args(wav=w.dir / name, out_dir=out_dir), out_dir, [words])


def test_p33_file_too_short():
    """100 samples: fewer than the 128 before the first position."""
    w = work()
    assert 100 < cs.SEGSNR["segment"], "codec_settings SEGSNR segment is 100 or less: this case needs a shorter file"
    wavfile.write(w.dir / "short.wav", gj.FS, w.raw[:100])
    for variant in ("stateful", "windowed"):
        out_dir = w.dir / f"out_short_{variant}"
        _refused(_args(model=w.ckpt[variant], wav=w.dir / "short.wav", out_dir=out_dir), out_dir, ["file too short", "100 samples"], code_wanted="message")


# ================================================================== regression baseline (handoff; Elle only)
def make_regression(folder, quantizer, bits, fp_eta, fp_bits, file_bits):
    def test():
        ckpt = Path("results/gru") / folder / "best.pt"
        for path in (ckpt, Path(REGRESSION_WAV), Path(cs.FIXED["coefs"])):
            if not path.exists():
                raise NotRun(f"missing {path}")
        with tempfile.TemporaryDirectory(prefix="tgle_reg_") as tmp:
            code, out, err = run_main(["--model", ckpt, "--wav", REGRESSION_WAV, "--quantizer", quantizer, "--bits", bits, "--out-dir", tmp])
            assert code == 0, f"the run stopped: {code!r} {err.strip()[-300:]}"
            stem = Path(tmp) / folder / f"{Path(REGRESSION_WAV).stem}_{quantizer}{bits}"
            with np.load(f"{stem}.npz") as z:
                npz = {k: z[k] for k in z.files}
            with open(f"{stem}_run.json") as f:
                run = json.load(f)
        act = npz["ref_rms"] >= cs.SEGSNR["discard_rms"]
        got = (len(npz["x"]), len(npz["n"]), int(act.sum()))
        assert got == (REGRESSION_SAMPLES, REGRESSION_POSITIONS, REGRESSION_ACTIVE), f"samples, positions, active: {got}"
        assert run["hop"] == 20, f"hop {run['hop']}"
        assert "fp_eig_loop" in npz, f"no fixed point: {run['fixed_point']}"
        got = (f"{np.max(np.abs(npz['fp_eig_loop'])):.4f}", f"{float(bits_by_hand(npz['fp_eig_loop'])[0]):.3f}", f"{np.max(npz['bits_needed'][act]):.3f}")
        assert got == (fp_eta, fp_bits, file_bits), f"fixed point |eta| and bits, along-file largest bits: {got}, expected {(fp_eta, fp_bits, file_bits)}"
        fb, fc = bits_by_hand(npz["eig_fixed"])
        got = (f"{np.max(np.abs(npz['eig_fixed'])):.4f}", int(fc), f"{float(fb):.3f}")
        assert got == REGRESSION_FIXED, f"fixed LPC control: {got}, expected {REGRESSION_FIXED}"
    test.__name__ = f"test_regression_{folder}_{quantizer}{bits}"
    return test


TESTS = [
    test_p01_bits_needed_2_and_half, test_p02_bits_needed_all_inside, test_p03_bits_needed_on_the_circle,
    test_p04_bits_needed_complex_pair, test_p05_bits_needed_one_value_per_row,
    test_p06_companion_eig_lag_order, test_p07_companion_eig_1d_and_2d, test_extra_companion_eig_is_the_companion_matrix,
    test_p08_fixed_lpc_roots_on_elle, test_p09_linear_windowed_through_taps_and_roots,
    test_p10_a_h_and_b_against_central_differences, test_p11_m_is_a_h_plus_outer_b_c,
    test_extra_m_against_the_free_running_loop, test_extra_loop_jacobian_rows_do_not_mix, test_p12_c_is_taken_at_h_prev,
    test_p13_one_pole, test_p14_returned_h_is_the_rnn_step, test_p15_parameters_untouched,
    test_p16_settle_contracting, test_p17_settle_period_two, test_p17_settle_growing,
    test_p18_reach_empty, test_p19_reach_diagonal, test_extra_reach_uses_left_eigenvectors, test_p20_reach_between_0_and_1,
    test_extra_measure_one_pole_end_to_end, test_extra_measure_linear_windowed_end_to_end,
    test_extra_measure_when_silence_does_not_settle,
    test_p21_positions, test_p22_fixed_laws_run_no_coder_stateful, test_p22_fixed_laws_run_no_coder_windowed,
    test_p23_jayant_runs_the_coder_stateful, test_p23_jayant_runs_the_coder_windowed,
    test_p24_state_check_recorded, test_p24_misaligned_states_stop_the_run, test_p25_arrays_in_the_npz,
    test_p26_bits_needed_matches_saved_eigenvalues, test_p27_windowed_silent_fixed_point,
    test_extra_stateful_silent_fixed_point, test_p28_qparam_comes_from_codec_settings, test_p29_output_files,
    test_p30_hop_0_refused, test_p31_test_clean_refused_in_each_path, test_p31_test_clean_refused_through_a_symlink,
    test_p32_wav_format_refused, test_p33_file_too_short,
] + [make_regression(*row) for row in REGRESSION]


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


if __name__ == "__main__":
    os.chdir(REPO)                                                # the script's paths (codec_settings.FIXED, results/gru) are from the repo root
    print(f"repo root: {REPO}")
    for path, want in ((Path(le.__file__), TARGET_SHA), (Path(cs.__file__), SETTINGS_SHA)):
        got = _sha(path)
        print(f"{path.name}: SHA-256 starts {got} ({'as in the handoff' if got == want else f'DIFFERENT from the handoff, which has {want}'})")
    print(f"gru_jacobian.py: SHA-256 starts {_sha(gj.__file__)}; torch {torch.__version__}; numpy {np.__version__}")
    passed = failed = not_run = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            passed += 1
            result, why = "PASS   ", ""
        except NotRun as e:
            not_run += 1
            result, why = "NOT RUN", f": {e}"
        except AssertionError as e:
            failed += 1
            result, why = "FAIL   ", f": {e}"
        except SystemExit as e:                                   # the script stopped itself inside a test that did not expect it
            failed += 1
            result, why = "FAIL   ", f": the script stopped with: {e.code}"
        except Exception as e:                                    # an error is reported, not hidden
            failed += 1
            result, why = "ERROR  ", f": {type(e).__name__}: {e}"
        print(f"{result} {t.__name__}  [{time.time() - t0:.1f} s (wall clock time)]{why}", flush=True)
    if _WORK is not None:
        _WORK.tmp.cleanup()
    print(f"{passed} passed, {failed} failed, {not_run} not run, of {len(TESTS)}")
    sys.exit(1 if failed or not_run else 0)
