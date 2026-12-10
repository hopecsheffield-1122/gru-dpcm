"""Tests for the ceiling of the level of the gain-normalized GRU (step 1 of
claude/handoff_2026-11-28_1105.md, section 3).

Written 2026-11-28 by the testing chat. It did not write any of the code under
test. Written against these eight files of scripts/src (first 12 characters of
SHA-256, as uploaded in step1_ceiling_2026-11-28.tar.gz):
    codec_settings.py   d8ed00a86981      gru_predictor.py   b1a9c198e21c
    dpcm_structure.py   932211e60461      evaluate_coder.py  60c292d29e6e
    train_gru.py        77198105bd97      gru_jacobian.py    a65cff2501c6
    gru_gates.py        72aec31e885e      gain_by_level.py   ecc0dcf7b8fd
The run prints the hashes of the files it finds and says which differ.
quantizers.py and lpc_predictor.py were not sent; the tests call them only
through dpcm_structure, codec_settings and gru_jacobian, as the scripts do.

Run on Elle, from ~/speech_final (the venv's Python, because torch is there):
    .venv/bin/python scripts/tests/test_norm_ceiling.py 2>&1 | tee results/logs/test_norm_ceiling_2026-11-28_elle.log
Every test is printed by name as PASS, FAIL, ERROR or NOT RUN, then one line
of totals. FAIL = the code did not do what the test expects. ERROR = the test
could not finish, or could not set up the condition it needs (the line says
which). NOT RUN = a file the test needs is not there; the line names the file.
To run a part of the tests, add pieces of test names after the file name, for
example "level_ model_"; with nothing added, all tests run.
The tests write only inside a temporary folder, removed at the end. Nothing
under ~/speech_final is written or changed. No test reads test-clean.

What is tested, and where each expectation comes from. "header" = the header
of the named source file; "handoff" = claude/handoff_2026-11-28_1105.md.
  level_     gru_predictor.norm_level_step and norm_level, the one definition
             of the level (handoff 3, design points 1 and 4; gru_predictor.py
             header, "Changed 2026-11-28"): the recursion against one written
             here in plain Python; the upper limit on p inside the recursion;
             the lower limit on g only; bit-for-bit the earlier numbers while
             p stays below ceiling^2; gradients pass through it.
  model_     gru_predictor.NormStatefulGRU with the ceiling: the refusals of
             its constructor; the output against a rebuild by hand; one call
             against step-by-step calls (promise 4 of the Nov 27 handoff,
             which handoff 5e says must still hold); the output can no longer
             grow without bound; scaling (promise 5) holds between the limits
             and stops holding at the ceiling.
  load_ spec_ predictor_   the three rules of load_checkpoint, coder_spec,
             and the refusals of gru_predictor() (handoff 3, points 2 and 3).
  coder_ cli_   dpcm_structure: the ceiling travels in the code-file header,
             decode() reproduces the encoder exactly where the ceiling acts,
             and uses the header's ceiling and nothing else.
  eval_      evaluate_coder: the three new columns against values recomputed
             here, the summary, the run record, the refusals.
  train_     train_gru: the ceiling in a new checkpoint comes from
             codec_settings.GRU_NORM and is not a copy.
  jac_ gates_ gbl_   gru_jacobian, gru_gates, gain_by_level: they use the one
             level function, and their own prediction checks pass on a signal
             where the ceiling acts (handoff 3: without the ceiling in them
             "their own prediction check fails wherever the ceiling acts").
  settings_  codec_settings.GRU_NORM.
  real_      Elle only: the two normalized checkpoints trained before the
             change, one dev-clean file, and rows of the Nov 27 evaluation
             reproduced exactly where the level stays below the ceiling.

Values. The ceiling, floor, alpha, hidden size, zoneout, window, V and the
Jayant tables are read from codec_settings; the log2-step range from
gru_predictor. None is typed here. What IS typed here are test constructs,
each marked "test construct" on its line: made-up signals, untrained models
with random weights, a second ceiling (half the chosen one) to show that the
value given is the value used, and 1e30 as a stand-in for "no ceiling".
The models are untrained: these tests say nothing about prediction quality.

Why some inputs are above full scale: with the ceiling at the largest level a
signal in [-1, 1] can have, the ceiling acts only when the reconstruction has
left [-1, 1], which is the runaway it was added for. The "runaway" test model
is built to do that: its output layer is given a large bias, so its prediction
is many times the level and the level feeds back on itself.

pytest can also collect this file (a NOT RUN is then a "skipped"), but the
command above is the one to use: only it prints what each test found.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                               # one numpy thread, as evaluate_coder.py sets for itself
import atexit
import contextlib
import csv
import functools
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

REPO = Path(__file__).resolve().parents[2]                      # ~/speech_final: this file is in scripts/tests
SRC = REPO / "scripts" / "src"
sys.path.insert(0, str(SRC))
os.chdir(REPO)                                                   # the scripts are run from the repo root (their headers)

import codec_settings as cs  # noqa: E402
import dpcm_structure as ds  # noqa: E402
import gru_predictor as gp  # noqa: E402

torch.set_num_threads(1)

WRITTEN_AGAINST = {"codec_settings.py": "d8ed00a86981", "gru_predictor.py": "b1a9c198e21c", "dpcm_structure.py": "932211e60461",
                   "evaluate_coder.py": "60c292d29e6e", "train_gru.py": "77198105bd97", "gru_jacobian.py": "a65cff2501c6",
                   "gru_gates.py": "72aec31e885e", "gain_by_level.py": "ecc0dcf7b8fd"}
NOT_SENT = ("quantizers.py", "lpc_predictor.py")

# ---- settings, read and not typed
NORM = cs.gru_norm()
ALPHA, FLOOR, CEIL = float(NORM["alpha"]), float(NORM["floor"]), float(NORM["ceiling"])
LO, HI = gp.LOG2_STEP_LO, gp.LOG2_STEP_HI
HIDDEN = cs.GRU_HIDDEN_GRID[0]                                   # the smallest size of the pilot grid: the tests need a model, not a good one
ZONEOUT = cs.GRU_TRAIN["zoneout"]
FS = 8000                                                        # the project's rate; gru_jacobian.FS is compared with it in a test

# ---- test constructs (not project values)
HALF_CEIL = CEIL / 2                                             # test construct: a second ceiling, to show the value given is the value used
NO_CEIL = 1e30                                                   # test construct: stand-in for "no ceiling", to show a signal runs away without one
RUNAWAY_BIAS = 50.0                                              # test construct: output bias of the "runaway" model (file header)
SEEDS = {"stable": 11, "runaway": 12, "plain": 13, "windowed": 14}   # test construct: seeds of the random weights

# ---- files on Elle used by the real_ tests; paths from the handoffs of Nov 27 and Nov 28
REAL_NORM = ("results/gru/stateful_dirty_h48_norm_a099/best.pt", "results/gru/stateful_clean_h48_norm_a099/best.pt")
REAL_PLAIN = ("results/gru/pilot_stateful_dirty_h48/best.pt", "results/gru/stateful_clean_h48/best.pt")
REAL_NOV27_CSV = "results/eval/stateful_h48_four_models_100.csv"
REAL_DEV_FILE = "data/wav8k/dev-clean/84/121123/84-121123-0000.wav"

try:
    import pytest
    NotRun = pytest.skip.Exception                               # under pytest a NOT RUN shows as a skip
except ImportError:
    class NotRun(BaseException):
        pass

TESTS = []
TMP = Path(tempfile.mkdtemp(prefix="test_norm_ceiling_"))
atexit.register(shutil.rmtree, TMP, True)
_cache = {}


def register(fn):
    """Lists the test for the runner at the end of the file. What it hands back to the module is
    a copy that returns nothing, which is what pytest wants from a test function."""
    TESTS.append(fn)

    @functools.wraps(fn)
    def for_pytest():
        fn()
    return for_pytest


def cached(key, make):
    if key not in _cache:
        _cache[key] = make()
    return _cache[key]


# ====================================================================== small helpers
def check(ok, message):
    if not ok:
        raise AssertionError(message)


def setup(ok, message):
    """A condition the test needs before it can test anything. Not met = ERROR, not FAIL."""
    if not ok:
        raise RuntimeError("test set-up: " + message)


def refused(exc, part, fn):
    """fn() must raise exc with `part` in its message. Returns the message."""
    try:
        fn()
    except exc as e:
        check(part in str(e), f"refused, but the message does not contain {part!r}: {e}")
        return str(e)
    raise AssertionError(f"not refused (expected {exc.__name__} with {part!r})")


def rel_err(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    check(a.shape == b.shape, f"shapes differ: {a.shape} and {b.shape}")
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if a.size else 0.0


def need(path):
    if not Path(path).exists():
        raise NotRun(f"{path} not found")
    return path


def sha12(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def ref_level(u, p0=None, alpha=ALPHA, floor=FLOOR, ceiling=CEIL):
    """The level written out in plain Python, from the equations of the
    gru_predictor.py header:
        p(n) = min(alpha p(n-1) + (1 - alpha) u(n)^2, ceiling^2),  p before the first step = floor^2
        g(n) = max(sqrt(p(n)), floor)
    Returns g and p after every step."""
    p = floor * floor if p0 is None else float(p0)
    g_all, p_all = [], []
    for v in u:
        v = float(v)
        p = min(alpha * p + (1.0 - alpha) * (v * v), ceiling * ceiling)
        g_all.append(max(math.sqrt(p), floor))
        p_all.append(p)
    return np.array(g_all), np.array(p_all)


def earlier_level(prev, alpha, floor):
    """The level as it was before 2026-11-28 (handoff 2026-11-27, section 4:
    p(n) = alpha p(n-1) + (1 - alpha) u(n)^2, g(n) = max(sqrt(p(n)), floor),
    p starts at floor^2), in torch, with no upper limit. prev (B, T)."""
    p = prev.new_full((prev.shape[0],), floor ** 2)
    levels = []
    for t in range(prev.shape[1]):
        p = alpha * p + (1.0 - alpha) * prev[:, t] ** 2
        levels.append(p.sqrt().clamp_min(floor))
    return torch.stack(levels, dim=1), p


def speech_like(n, rms, seed):
    """Test construct: a second-order autoregressive noise, x(i) = 1.3 x(i-1) - 0.6 x(i-2) + e(i),
    scaled to the given RMS and rounded to the int16 grid, as the project's wav files are."""
    e = np.random.default_rng(seed).standard_normal(n)
    x = np.zeros(n)
    for i in range(n):
        x[i] = e[i] + (1.3 * x[i - 1] if i >= 1 else 0.0) - (0.6 * x[i - 2] if i >= 2 else 0.0)
    x *= rms / np.sqrt(np.mean(x ** 2))
    return np.round(np.clip(x, -1.0, 32767 / 32768) * 32768) / 32768


def over_range_signal(n, seed):
    """Test construct: silence, then speech-like at RMS 0.05 with two stretches far above full
    scale, so that the floor, the ceiling and the range between them all occur."""
    u = speech_like(n, 0.05, seed)
    u[:n // 8] = 0.0
    u[n // 2:n // 2 + n // 10] *= 400.0
    u[3 * n // 4:3 * n // 4 + 5] = 1e6
    return u


def shifted(xr):
    """The model's input: step n is fed xr(n-1), 0 at n = 0 (gru_predictor.gru_predictor)."""
    return np.concatenate([[0.0], np.asarray(xr)[:-1]])


def new_model(kind, ceiling=CEIL):
    torch.manual_seed(SEEDS[kind])
    if kind == "plain":
        return gp.StatefulGRU(HIDDEN, ZONEOUT)
    if kind == "windowed":
        return gp.WindowedGRU(HIDDEN, ZONEOUT, cs.GRU_TRAIN["window"])
    m = gp.NormStatefulGRU(HIDDEN, ZONEOUT, ALPHA, FLOOR, ceiling)
    with torch.no_grad():
        if kind == "runaway":
            m.out.bias.fill_(RUNAWAY_BIAS)
        else:                                                    # "stable": a small output layer, so the loop does not feed on itself
            m.out.weight.mul_(0.1)
            m.out.bias.zero_()
    return m


RUN_INFO = {"settings": [[q, b] for q in gp.QUANT_ORDER for b in cs.BITS], "history": "clean",
            "best": {"check": 1, "updates": 1, "val_loss": 0.0}, "training_settings": cs.gru_training()}


def ckpt(kind, recorded=None):
    """A checkpoint of a test model, written with gru_predictor.save_checkpoint.
    recorded: the ceiling written into config["norm"]; None = no "ceiling" key,
    as in the two normalized checkpoints trained before 2026-11-28."""
    def make():
        name = kind if kind in ("plain", "windowed") else f"{kind}_{'no_ceiling' if recorded is None else 'ceiling_%g' % recorded}"
        path = TMP / "ckpt" / name / "best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        config = {"variant": "windowed" if kind == "windowed" else "stateful", "hidden": HIDDEN, "zoneout": ZONEOUT}
        if kind == "windowed":
            config["window"] = cs.GRU_TRAIN["window"]
        if kind in ("stable", "runaway"):
            config["norm"] = {"alpha": ALPHA, "floor": FLOOR}
            if recorded is not None:
                config["norm"]["ceiling"] = float(recorded)
        gp.save_checkpoint(path, new_model(kind), config, json.loads(json.dumps(RUN_INFO)))
        return str(path)
    return cached(("ckpt", kind, recorded), make)


def coded(kind, quantizer, bits, recorded=None, spec_ceiling=CEIL, n=1200):
    """x through encode -> code file -> read back -> decode, as evaluate_coder.run_one does.
    Returns a dict: x, trace, y (decoder output), header (as read back), path, spec."""
    def make():
        x = speech_like(n, 0.05, 1)
        spec = {"kind": "gru", "model": ckpt(kind, recorded)}
        if spec_ceiling is not None:
            spec["norm_ceiling"] = float(spec_ceiling)
        qparam = cs.quantizer_param("gru", quantizer, bits)
        trace = {}
        codes = ds.encode(x, quantizer, bits, qparam, spec, trace=trace)
        path = TMP / "codes" / f"{kind}_{recorded}_{spec_ceiling}_{quantizer}{bits}.npz"
        ds.write_codes(path, codes, {"fs": FS, "quantizer": quantizer, "bits": bits, "qparam": qparam, "predictor": spec})
        codes_back, h = ds.read_codes(path)
        y = ds.decode(codes_back, h["quantizer"], h["bits"], h["qparam"], h["predictor"])
        return {"x": x, "trace": trace, "y": y, "header": h, "path": path, "spec": spec, "codes": codes_back}
    return cached(("coded", kind, quantizer, bits, recorded, spec_ceiling, n), make)


def level_of(trace, ceiling=CEIL):
    return ref_level(shifted(trace["xr_local"]), ceiling=ceiling)[0]


def at_ceiling(g, ceiling=CEIL):
    return float(np.max(g)) == math.sqrt(ceiling * ceiling)


def wav_file(name, x):
    path = TMP / "wav" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, FS, np.round(np.asarray(x) * 32768).astype(np.int16))
    return str(path)


def run_script(name, args, cwd=REPO):
    """A source script as a command, with this Python."""
    return subprocess.run([sys.executable, str(SRC / name)] + [str(a) for a in args], cwd=str(cwd),
                          capture_output=True, text=True)


def ok_run(r, what):
    check(r.returncode == 0, f"{what} ended with exit code {r.returncode}: {(r.stderr or r.stdout).strip()[-600:]}")
    return r


def refused_run(r, part, what):
    check(r.returncode != 0, f"{what} was not refused")
    check(part in r.stderr, f"{what} was refused, but the message does not contain {part!r}: {r.stderr.strip()[-400:]}")


def double_eval(model):
    model = model.double().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def output_bound(model, ceiling=CEIL):
    """The hidden state is inside (-1, 1), so |xe| = g |w . h + b| <= ceiling * (sum |w| + |b|)."""
    w, b = model.out.weight.detach(), model.out.bias.detach()
    return ceiling * (float(w.abs().sum()) + abs(float(b)))


def cond_for(quantizer, bits, log2_step):
    return torch.from_numpy(gp.conditioning(quantizer, bits, log2_step))


def by_hand(model, prev, cond_of_level, g, h=None):
    """NormStatefulGRU's output rebuilt from the header of gru_predictor.py with the level g GIVEN:
    input u / g, conditioning of log2(step / g), GRU cell, the zoneout line outside training,
    the output layer, times g. prev (T,) tensor; cond_of_level: the conditioning rows already
    built for log2(step / g), (T, COND_DIM); g (T,) tensor. Returns xe (T,) and the last state."""
    z = model.core.zoneout
    h = prev.new_zeros(1, model.hidden) if h is None else h
    xe = []
    for t in range(len(prev)):
        u = torch.cat([(prev[t] / g[t]).reshape(1, 1), cond_of_level[t].reshape(1, -1)], dim=-1)
        h = z * h + (1.0 - z) * model.core.cell(u, h)
        xe.append(model.out(h).reshape(()) * g[t])
    return torch.stack(xe), h


# ====================================================================== level_
@register
def test_level_equals_the_recursion_written_out():
    u = np.stack([over_range_signal(900, s) for s in (2, 3, 4)])
    g, p = gp.norm_level(torch.from_numpy(u), None, ALPHA, FLOOR, CEIL)
    worst = 0.0
    for row in range(3):
        g_ref, p_ref = ref_level(u[row])
        worst = max(worst, rel_err(g[row].numpy(), g_ref), rel_err(p[row].item(), p_ref[-1]))
        setup(np.min(g_ref) == FLOOR and at_ceiling(g_ref), "the signal does not reach both limits")
    check(worst <= 1e-13, f"level differs from the plain-Python recursion by {worst:.2e} (relative)")
    return f"3 signals of 900 samples that reach floor and ceiling; largest relative difference {worst:.1e}"


@register
def test_level_is_never_above_the_ceiling():
    u = torch.from_numpy(np.stack([over_range_signal(900, 5), np.full(900, 1e6), np.full(900, -1e150)]))
    g, p = gp.norm_level(u, None, ALPHA, FLOOR, CEIL)
    check(bool(torch.isfinite(g).all()), "the level is not finite")
    check(float(g.max()) == math.sqrt(CEIL ** 2), f"largest level is {float(g.max())!r}, expected the ceiling {CEIL!r}")
    check(float(p.max()) <= CEIL ** 2, f"p after the last step is {float(p.max())!r}, above ceiling^2")
    return f"inputs up to 1e150: largest level {float(g.max())!r} = the ceiling"


@register
def test_level_upper_limit_is_on_p_inside_the_recursion():
    """Handoff 3, design point 1: after a burst the level comes off the ceiling at once. With p held
    at ceiling^2 during the burst, k zero samples later p = ceiling^2 alpha^k exactly as the
    recursion gives it. A limit on g alone would leave p far above ceiling^2 and hold the level."""
    burst, tail = 300, 400
    u = np.concatenate([np.full(burst, 20.0), np.zeros(tail)])   # test construct: 20 = far above full scale
    g = gp.norm_level(torch.from_numpy(u)[None], None, ALPHA, FLOOR, CEIL)[0][0].numpy()
    setup(g[burst - 1] == math.sqrt(CEIL ** 2), "the burst did not reach the ceiling")
    check(g[burst] < CEIL, f"first sample after the burst: level {g[burst]!r} is still at the ceiling")
    k = np.arange(1, tail + 1)
    expected = np.maximum(CEIL * ALPHA ** (k / 2), FLOOR)
    worst = rel_err(g[burst:], expected)
    check(worst <= 1e-12, f"after the burst the level is not ceiling * alpha^(k/2): relative difference {worst:.2e}")
    p_unlimited = earlier_level(torch.from_numpy(u)[None], ALPHA, FLOOR)[1]   # what p would be with no limit on it
    held = math.log(float(p_unlimited) / ALPHA ** tail / CEIL ** 2) / -math.log(ALPHA)
    return (f"level {g[burst]:.6f} one sample after the burst, {g[burst + 99]:.4f} after 100; "
            f"a limit on g alone would have held it at the ceiling for about {held:.0f} samples after this burst")


@register
def test_level_lower_limit_is_on_g_only():
    """Handoff 3, design point 1: "The lower limit stays on g only". p itself falls below floor^2
    in silence, and the level after the silence is the one the unlimited p gives."""
    silence = 500
    u = np.concatenate([np.zeros(silence), speech_like(400, 0.05, 6)])
    g, _ = gp.norm_level(torch.from_numpy(u)[None], None, ALPHA, FLOOR, CEIL)
    _, p_mid = gp.norm_level(torch.from_numpy(u[:silence])[None], None, ALPHA, FLOOR, CEIL)
    check(bool((g[0, :silence] == FLOOR).all()), "the level is not the floor during silence from the start")
    e = rel_err(float(p_mid), FLOOR ** 2 * ALPHA ** silence)
    check(e <= 1e-12 and float(p_mid) < FLOOR ** 2, f"p after {silence} zero samples is {float(p_mid)!r}; expected floor^2 alpha^{silence}")
    worst = rel_err(g[0].numpy(), ref_level(u)[0])
    check(worst <= 1e-13, f"level after the silence differs from the recursion by {worst:.2e}")
    return f"p after {silence} zeros = {float(p_mid):.3e} (floor^2 = {FLOOR ** 2:.3e}); level = floor throughout the silence"


@register
def test_level_starts_at_the_floor():
    u = torch.from_numpy(speech_like(300, 0.05, 7))[None]
    u[0, 0] = 0.0                                                # the coder's first input is 0
    g_none, p_none = gp.norm_level(u, None, ALPHA, FLOOR, CEIL)
    g_given, p_given = gp.norm_level(u, u.new_full((1,), FLOOR ** 2), ALPHA, FLOOR, CEIL)
    check(torch.equal(g_none, g_given) and torch.equal(p_none, p_given), "p = None is not the same as p = floor^2")
    check(float(g_none[0, 0]) == FLOOR, f"g(0) is {float(g_none[0, 0])!r}, expected the floor {FLOOR!r}")
    return f"g(0) = {float(g_none[0, 0])!r}; starting with p = None equals starting with p = floor^2 exactly"


def _bit_for_bit(dtype):
    """gru_predictor.py header: "wherever p stays below ceiling^2 the numbers are the same as
    before the change, bit for bit". Signals inside [-1, 1]; then one outside, where they must differ."""
    n = 6000
    inside = np.stack([speech_like(n, 0.05, 8), speech_like(n, 0.3, 9),
                       np.sin(2 * np.pi * 440 * np.arange(n) / FS),                    # a full-scale sine
                       np.where(np.arange(n) % 2000 < 1000, -1.0, 0.25)])             # full scale for 1000 samples at a time
    t = torch.from_numpy(inside).to(dtype)
    g_new, p_new = gp.norm_level(t, None, ALPHA, FLOOR, CEIL)
    g_old, p_old = earlier_level(t, ALPHA, FLOOR)
    check(g_new.dtype == dtype, f"the level is {g_new.dtype}, the input {dtype}")
    check(torch.equal(g_new, g_old) and torch.equal(p_new, p_old),
          f"the level differs from the earlier formula on signals inside [-1, 1]: largest difference {float((g_new - g_old).abs().max()):.2e}")
    outside = torch.from_numpy(over_range_signal(900, 10)).to(dtype)[None]
    check(not torch.equal(gp.norm_level(outside, None, ALPHA, FLOOR, CEIL)[0], earlier_level(outside, ALPHA, FLOOR)[0]),
          "the level equals the earlier formula on a signal far above full scale: the ceiling did nothing")
    return f"4 signals of {n} samples inside [-1, 1], largest level {float(g_new.max()):.4f}: identical to the earlier formula; differs above full scale, as expected"


@register
def test_level_unchanged_bit_for_bit_below_the_ceiling_float64():
    return _bit_for_bit(torch.float64)


@register
def test_level_unchanged_bit_for_bit_below_the_ceiling_float32():
    return _bit_for_bit(torch.float32)                           # training and validation run in float32 (train_gru.py header)


@register
def test_level_one_sequence_equals_steps_and_split_calls():
    u = torch.from_numpy(np.stack([over_range_signal(600, 11), over_range_signal(600, 12)]))
    g_all, p_all = gp.norm_level(u, None, ALPHA, FLOOR, CEIL)
    g_a, p_a = gp.norm_level(u[:, :251], None, ALPHA, FLOOR, CEIL)
    g_b, p_b = gp.norm_level(u[:, 251:], p_a, ALPHA, FLOOR, CEIL)
    check(torch.equal(torch.cat([g_a, g_b], dim=1), g_all) and torch.equal(p_b, p_all), "two calls with p passed on differ from one call")
    p = u.new_full((2,), FLOOR ** 2)
    for t in range(u.shape[1]):
        p, g = gp.norm_level_step(p, u[:, t], ALPHA, FLOOR, CEIL)
        check(torch.equal(g, g_all[:, t]), f"norm_level_step differs from norm_level at step {t}")
    return "norm_level = norm_level_step once per step, and a sequence cut in two with p passed on gives the same numbers exactly"


@register
def test_level_uses_the_ceiling_it_is_given():
    u = over_range_signal(900, 13)
    g = gp.norm_level(torch.from_numpy(u)[None], None, ALPHA, FLOOR, HALF_CEIL)[0][0].numpy()
    worst = rel_err(g, ref_level(u, ceiling=HALF_CEIL)[0])
    check(float(g.max()) == math.sqrt(HALF_CEIL ** 2) and worst <= 1e-13,
          f"with a ceiling of {HALF_CEIL} the largest level is {float(g.max())!r}; difference from the recursion {worst:.2e}")
    return f"called with half the chosen ceiling ({HALF_CEIL:g}, a test value): largest level {float(g.max())!r}"


@register
def test_level_gradient_between_the_limits():
    """gru_predictor.norm_level_step "does not switch gradients off": gru_jacobian.py differentiates
    through it. One step between the limits: g = sqrt(alpha p + (1 - alpha) u^2), so
    dg/du = (1 - alpha) u / g and dg/dp = alpha / (2 g)."""
    p = torch.tensor([0.01, 0.2], dtype=torch.float64, requires_grad=True)
    u = torch.tensor([0.3, -0.5], dtype=torch.float64, requires_grad=True)
    p_new, g = gp.norm_level_step(p, u, ALPHA, FLOOR, CEIL)
    check(g.requires_grad and p_new.requires_grad, "the result carries no gradient")
    dg_du, dg_dp = torch.autograd.grad(g.sum(), (u, p))
    e1 = rel_err(dg_du.numpy(), ((1 - ALPHA) * u / g).detach().numpy())
    e2 = rel_err(dg_dp.numpy(), (ALPHA / (2 * g)).detach().numpy())
    check(e1 <= 1e-12 and e2 <= 1e-12, f"gradient of the level differs from the formula: {e1:.2e} (input), {e2:.2e} (p)")
    return f"dg/du and dg/dp equal the formulas to {max(e1, e2):.1e}"


@register
def test_level_gradient_is_zero_where_a_limit_holds_it():
    """gru_jacobian.py header: "Where p is held at ceiling^2 the level at that step does not move
    with the past samples, as below the floor"."""
    p = torch.tensor([CEIL ** 2, FLOOR ** 2 / 4], dtype=torch.float64, requires_grad=True)
    u = torch.tensor([30.0, FLOOR / 4], dtype=torch.float64, requires_grad=True)   # test construct: one step held at the ceiling, one below the floor
    p_new, g = gp.norm_level_step(p, u, ALPHA, FLOOR, CEIL)
    setup(g[0].item() == math.sqrt(CEIL ** 2) and g[1].item() == FLOOR, "the two steps are not at the ceiling and at the floor")
    dg_du, dg_dp = torch.autograd.grad(g.sum(), (u, p), retain_graph=True)
    dp_du, = torch.autograd.grad(p_new.sum(), u)
    check(float(dg_du[0]) == 0.0 and float(dg_dp[0]) == 0.0 and float(dp_du[0]) == 0.0, "at the ceiling the level or p still moves with the input")
    check(float(dg_du[1]) == 0.0 and float(dg_dp[1]) == 0.0, "below the floor the level still moves with the input")
    check(float(dp_du[1]) != 0.0, "below the floor p does not move with the input: p must not be limited at the bottom")
    return "at the ceiling: dg/du = dg/dp = dp/du = 0. Below the floor: dg/du = 0 while p still follows the input (the lower limit is on g only)"


# ====================================================================== model_
@register
def test_model_refuses_a_ceiling_that_cannot_work():
    """NormStatefulGRU.__init__: "norm ceiling must be finite and above the floor"; "also refuses NaN"."""
    said = []
    for bad in (FLOOR, FLOOR / 2, 0.0, -CEIL, float("inf"), float("nan")):
        said.append(f"{bad!r}")
        refused(ValueError, "norm ceiling must be finite and above the floor", lambda: gp.NormStatefulGRU(HIDDEN, ZONEOUT, ALPHA, FLOOR, bad))
    m = gp.NormStatefulGRU(HIDDEN, ZONEOUT, ALPHA, FLOOR, CEIL)
    check(m.ceiling == CEIL and isinstance(m.ceiling, float), f"the model holds ceiling {m.ceiling!r}, given {CEIL!r}")
    return "refused: " + ", ".join(said) + f"; accepted: {CEIL!r}"


@register
def test_model_output_equals_a_rebuild_by_hand():
    """Promise 3 of the Nov 27 handoff, with the level of the file header (ceiling included):
    divide the input by g, give the cell the conditioning of log2(step / g), run the cell, apply
    the output layer, multiply by g."""
    model = double_eval(new_model("stable"))
    u = over_range_signal(700, 14)
    log2_step = np.random.default_rng(15).uniform(-12.0, -2.0, size=len(u))   # test construct: a step that changes every sample, as with Jayant
    pred, state = model(torch.from_numpy(u)[None], cond_for("jayant", 3, log2_step)[None])
    g_ref, p_ref = ref_level(u)
    setup(np.min(g_ref) == FLOOR and at_ceiling(g_ref), "the signal does not reach both limits")
    xe, h = by_hand(model, torch.from_numpy(u), cond_for("jayant", 3, log2_step - np.log2(g_ref)), torch.from_numpy(g_ref))
    scale = float(np.sqrt(np.mean(xe.numpy() ** 2)))
    e = float(np.max(np.abs(pred[0].numpy() - xe.numpy()))) / scale
    check(e <= 1e-12, f"the model's output differs from the rebuild by {e:.2e} of its RMS")
    es = max(float((state[0, :-1] - h[0]).abs().max()), rel_err(float(state[0, -1]), p_ref[-1]))
    check(state.shape == (1, HIDDEN + 1) and es <= 1e-12, f"the state returned is not [h, p]: shape {tuple(state.shape)}, difference {es:.2e}")
    return f"700 samples through floor and ceiling: output within {e:.1e} of its RMS; state is (1, hidden + 1) with p last"


@register
def test_model_one_call_equals_step_by_step_calls():
    """Promise 4 of the Nov 27 handoff; handoff 5e: "one call on a sequence must still equal the
    same sequence called step by step"."""
    model = double_eval(new_model("runaway"))
    u = torch.from_numpy(over_range_signal(500, 16))[None]
    cond = cond_for("mulaw", 2, np.full(500, -3.0))[None]
    pred_all, state_all = model(u, cond)
    state, preds = None, []
    for t in range(u.shape[1]):
        pr, state = model(u[:, t:t + 1], cond[:, t:t + 1], state)
        preds.append(pr[0, 0])
    e = rel_err(torch.stack(preds).numpy(), pred_all[0].numpy())
    es = float((state - state_all).abs().max())
    check(e <= 1e-12 and es <= 1e-12, f"step-by-step calls differ from one call: predictions {e:.2e} (relative), state {es:.2e}")
    check(float(state[0, -1]) <= CEIL ** 2, "p in the state is above ceiling^2")
    return f"500 samples through the ceiling: predictions agree to {e:.1e}, final state to {es:.1e}"


@register
def test_model_output_cannot_grow_without_bound():
    """What the ceiling is for (handoff 1: without it the level "grows without bound"). The hidden
    state is inside (-1, 1), so |xe| = g |w . h + b| <= ceiling * (sum |w| + |b|) whatever the input.
    With 1e30 in place of the ceiling the same model on the same input goes far beyond that."""
    u = torch.from_numpy(np.concatenate([speech_like(200, 0.05, 17), np.full(300, 1e6)]))[None]   # test construct
    cond = cond_for("mulaw", 2, np.full(500, -3.0))[None]
    model = double_eval(new_model("runaway"))
    bound = output_bound(model)
    top = float(model(u, cond)[0].abs().max())
    check(top <= bound * (1 + 1e-12), f"largest |xe| is {top:.4g}, above the bound {bound:.4g}")
    loose = double_eval(new_model("runaway", ceiling=NO_CEIL))
    top_loose = float(loose(u, cond)[0].abs().max())
    setup(top_loose > 1e3 * bound, f"with a ceiling of {NO_CEIL:g} the output only reached {top_loose:.4g}")
    return f"input 1e6: largest |xe| {top:.4g} <= bound {bound:.4g}; with {NO_CEIL:g} as the ceiling the same model gives {top_loose:.3g}"


@register
def test_model_scaling_holds_between_the_limits_and_stops_at_the_ceiling():
    """Promise 5 of the Nov 27 handoff: input and step both multiplied by c, level inside the
    limits throughout, gives c times the prediction. The ceiling is where that must stop holding:
    a level held at the ceiling cannot follow the input up."""
    model = double_eval(new_model("stable"))
    T, level0 = 200, 0.05
    u = torch.from_numpy(speech_like(T, level0, 18))[None]
    log2_step = np.full(T, -6.0)

    def run(c):
        state = torch.cat([u.new_zeros(1, HIDDEN), u.new_full((1, 1), (c * level0) ** 2)], dim=-1)   # the level power scaled with the signal
        return model(c * u, cond_for("jayant", 4, log2_step + math.log2(c))[None], state)[0][0].numpy()
    base = run(1.0)
    g = ref_level(3.0 * u[0].numpy(), p0=(3.0 * level0) ** 2)[0]
    setup(FLOOR < g.min() and g.max() < CEIL, "the level is not between the limits")
    e = rel_err(run(3.0), 3.0 * base)
    check(e <= 1e-9, f"between the limits, 3 x input and step does not give 3 x prediction: relative difference {e:.2e}")
    big = 100.0                                                  # test construct: takes the input far above full scale
    setup(at_ceiling(ref_level(big * u[0].numpy(), p0=(big * level0) ** 2)[0]), "the scaled signal does not reach the ceiling")
    off = float(np.max(np.abs(run(big) - big * base)) / np.max(np.abs(big * base)))
    check(off > 1e-3, f"at the ceiling the prediction still scales with the input (difference {off:.2e}): the ceiling is not acting on the model's input")
    return f"x3 between the limits: prediction x3 to {e:.1e}. x100, level at the ceiling: off by {off:.2f} of the scaled prediction, as expected"


@register
def test_model_learns_nothing_through_the_level():
    """NormStatefulGRU.forward: "the level is data, not something to learn through". The gradient
    of the output with respect to the input is the one with the level held."""
    model = double_eval(new_model("stable"))
    u = speech_like(40, 0.05, 19)
    log2_step = np.full(40, -6.0)
    g_ref = ref_level(u)[0]
    a = torch.from_numpy(u).clone().requires_grad_(True)
    grad_model, = torch.autograd.grad(model(a[None], cond_for("jayant", 4, log2_step)[None])[0][0, -1], a)
    b = torch.from_numpy(u).clone().requires_grad_(True)
    grad_held, = torch.autograd.grad(by_hand(model, b, cond_for("jayant", 4, log2_step - np.log2(g_ref)), torch.from_numpy(g_ref))[0][-1], b)
    e = float((grad_model - grad_held).abs().max() / grad_held.abs().max())
    check(e <= 1e-10, f"the gradient through the model differs from the level-held gradient by {e:.2e}")
    return f"d xe(39) / d input over 40 samples equals the level-held gradient to {e:.1e}"


@register
def test_model_float32_level_stays_within_the_ceiling():
    model = new_model("runaway").eval()
    u = torch.from_numpy(over_range_signal(600, 20)).float()[None]
    with torch.no_grad():
        pred, state = model(u, cond_for("mulaw", 2, np.full(600, -3.0)).float()[None])
    check(pred.dtype == torch.float32 and bool(torch.isfinite(pred).all()), "float32 output is not finite")
    check(float(state[0, -1]) <= np.float32(CEIL ** 2), f"p in the float32 state is {float(state[0, -1])!r}, above ceiling^2")
    bound = output_bound(model)
    check(float(pred.abs().max()) <= bound * (1 + 1e-5), f"largest |xe| {float(pred.abs().max()):.4g} is above the bound {bound:.4g}")
    return f"training arithmetic (float32): largest |xe| {float(pred.abs().max()):.4g} <= bound {bound:.4g}"


@register
def test_model_rnn_is_still_refused():
    refused(RuntimeError, "gain normalization", lambda: new_model("stable").rnn)
    return "model.rnn raises RuntimeError on a gain-normalized model"


# ====================================================================== build_ load_ spec_ predictor_
def _norm_config(ceiling="absent"):
    norm = {"alpha": ALPHA, "floor": FLOOR}
    if ceiling != "absent":
        norm["ceiling"] = ceiling
    return {"variant": "stateful", "hidden": HIDDEN, "zoneout": ZONEOUT, "norm": norm}


@register
def test_build_model_refuses_normalization_without_a_ceiling():
    m1 = refused(ValueError, "needs a ceiling", lambda: gp.build_model(_norm_config()))
    refused(ValueError, "needs a ceiling", lambda: gp.build_model(_norm_config(None)))
    check("codec_settings.GRU_NORM" in m1, f"the message does not say where the value is: {m1}")
    return 'refused with no "ceiling" key and with "ceiling": None; the message names codec_settings.GRU_NORM'


@register
def test_build_model_classes():
    m = gp.build_model(_norm_config(CEIL))
    check(type(m) is gp.NormStatefulGRU and m.ceiling == CEIL and m.alpha == ALPHA and m.floor == FLOOR, "norm config did not give a NormStatefulGRU with its three values")
    plain = {"variant": "stateful", "hidden": HIDDEN, "zoneout": ZONEOUT}
    check(type(gp.build_model(plain)) is gp.StatefulGRU, "a config without norm did not give StatefulGRU")
    check(type(gp.build_model({**plain, "norm": None})) is gp.StatefulGRU, '"norm": None did not give StatefulGRU')
    w = {"variant": "windowed", "hidden": HIDDEN, "zoneout": ZONEOUT, "window": cs.GRU_TRAIN["window"]}
    refused(ValueError, "stateful model only", lambda: gp.build_model({**w, "norm": {"alpha": ALPHA, "floor": FLOOR, "ceiling": CEIL}}))
    return "norm with ceiling -> NormStatefulGRU; no norm -> StatefulGRU; norm with the windowed model refused"


@register
def test_load_checkpoint_from_before_the_ceiling_is_refused_without_one():
    m = refused(ValueError, "no ceiling", lambda: gp.load_checkpoint(ckpt("stable")))
    check("codec_settings.GRU_NORM" in m, f"the message does not say where the value is: {m}")
    return "a normalized checkpoint with no ceiling in its config, loaded with no ceiling given: refused"


@register
def test_load_checkpoint_from_before_the_ceiling_takes_the_callers():
    path = ckpt("stable")
    before = sha12(path)
    model, config, info = gp.load_checkpoint(path, CEIL)
    check(type(model) is gp.NormStatefulGRU and model.ceiling == CEIL, f"the model's ceiling is {getattr(model, 'ceiling', None)!r}")
    check(config["norm"] == {"alpha": ALPHA, "floor": FLOOR, "ceiling": CEIL}, f"the config returned is {config['norm']}")
    check(gp.load_checkpoint(path, HALF_CEIL)[0].ceiling == HALF_CEIL, "another ceiling given by the caller was not used")
    check(sha12(path) == before and "ceiling" not in gp.read_config(path)["norm"], "loading changed the checkpoint file or its recorded config")
    saved = new_model("stable").state_dict()
    check(all(torch.equal(v, saved[k]) for k, v in model.state_dict().items()), "the weights loaded are not the weights saved")
    check(info["history"] == RUN_INFO["history"], "the training record returned is not the one saved")
    return "the caller's ceiling is the model's and is in the config returned; the file on disk is unchanged; weights as saved"


@register
def test_load_checkpoint_with_a_recorded_ceiling_uses_it():
    path = ckpt("stable", HALF_CEIL)
    model, config, _ = gp.load_checkpoint(path)
    check(model.ceiling == HALF_CEIL and config["norm"]["ceiling"] == HALF_CEIL, "the recorded ceiling was not used")
    check(gp.load_checkpoint(path, HALF_CEIL)[0].ceiling == HALF_CEIL, "the same ceiling given by the caller was not accepted")
    return f"a checkpoint recording {HALF_CEIL:g} (test value) loads with {HALF_CEIL:g}, with no ceiling given or the same one given"


@register
def test_load_checkpoint_refuses_a_ceiling_that_differs_from_the_recorded_one():
    m = refused(ValueError, "records a ceiling", lambda: gp.load_checkpoint(ckpt("stable", HALF_CEIL), CEIL))
    return "recorded " + f"{HALF_CEIL:g}, given {CEIL:g}: refused ({m.split(': ', 1)[-1]})"


@register
def test_load_checkpoint_refuses_a_ceiling_for_a_model_without_normalization():
    for kind in ("plain", "windowed"):
        refused(ValueError, "without gain normalization", lambda: gp.load_checkpoint(ckpt(kind), CEIL))
    return "stateful and windowed checkpoints without normalization: a ceiling is refused"


@register
def test_load_checkpoint_without_normalization_is_as_before():
    model, config, _ = gp.load_checkpoint(ckpt("plain"))
    check(type(model) is gp.StatefulGRU and "norm" not in config, "a plain stateful checkpoint did not load as StatefulGRU")
    model_w, config_w, _ = gp.load_checkpoint(ckpt("windowed"))
    check(type(model_w) is gp.WindowedGRU and "norm" not in config_w, "a windowed checkpoint did not load as WindowedGRU")
    return "StatefulGRU and WindowedGRU checkpoints load with no ceiling and no norm in the config"


@register
def test_read_config_reads_a_checkpoint_from_before_the_ceiling():
    c = gp.read_config(ckpt("runaway"))
    check(c["norm"] == {"alpha": ALPHA, "floor": FLOOR}, f"read_config returned {c['norm']}")
    check(gp.read_config(ckpt("runaway", CEIL))["norm"]["ceiling"] == CEIL, "read_config does not show a recorded ceiling")
    return "the recorded config is returned as it is, with no model built"


@register
def test_spec_holds_the_ceiling_for_normalized_checkpoints_only():
    for path in (ckpt("stable"), ckpt("stable", CEIL)):
        s = gp.coder_spec(path, CEIL)
        check(s == {"kind": "gru", "model": path, "norm_ceiling": CEIL} and isinstance(s["norm_ceiling"], float), f"coder_spec returned {s}")
    for kind in ("plain", "windowed"):
        s = gp.coder_spec(ckpt(kind), CEIL)
        check(s == {"kind": "gru", "model": ckpt(kind)}, f"coder_spec for a {kind} checkpoint returned {s}")
    check(gp.coder_spec(Path(ckpt("stable")), CEIL)["model"] == ckpt("stable"), "the model path in the specification is not a string")
    return 'normalized (with or without a recorded ceiling): "norm_ceiling" present; without normalization: absent'


@register
def test_predictor_refuses_a_normalized_model_without_a_ceiling():
    """gru_predictor() header: refused "also when the checkpoint records a ceiling": the decoder
    must get the ceiling from the code-file header alone."""
    for path in (ckpt("stable"), ckpt("stable", CEIL)):
        refused(ValueError, "norm_ceiling", lambda: gp.gru_predictor(path))
    return "refused for a checkpoint without a recorded ceiling and for one with it"


@register
def test_predictor_refuses_a_ceiling_it_must_not_get():
    refused(ValueError, "without gain normalization", lambda: gp.gru_predictor(ckpt("plain"), CEIL))
    refused(ValueError, "without gain normalization", lambda: gp.gru_predictor(ckpt("windowed"), CEIL))
    refused(ValueError, "records a ceiling", lambda: gp.gru_predictor(ckpt("stable", HALF_CEIL), CEIL))
    return "a ceiling for a model without normalization, and one that differs from the recorded ceiling: refused"


@register
def test_predictor_equals_the_model_sample_by_sample():
    xr = over_range_signal(400, 21)
    deq = types.SimpleNamespace(name="mulaw", bits=2, step=2.0 ** -3)   # test construct: what a predictor reads from the Dequantizer
    predictor = gp.gru_predictor(ckpt("runaway"), CEIL)
    state, xe = None, []
    for n in range(len(xr)):
        v, state = predictor(state, xr, n, deq)
        xe.append(v)
    model = double_eval(gp.load_checkpoint(ckpt("runaway"), CEIL)[0])
    want = model(torch.from_numpy(shifted(xr))[None], cond_for("mulaw", 2, np.full(len(xr), -3.0))[None])[0][0].numpy()
    e = rel_err(xe, want)
    setup(at_ceiling(ref_level(shifted(xr))[0]), "the signal does not reach the ceiling")
    check(e <= 1e-12, f"the predictor function differs from the model by {e:.2e} (relative)")
    return f"400 samples through the ceiling: the coder's predictor equals the model to {e:.1e}"


# ====================================================================== coder_
@register
def test_coder_refuses_a_normalized_model_without_a_ceiling_in_the_spec():
    x = speech_like(50, 0.05, 1)
    spec = {"kind": "gru", "model": ckpt("stable", CEIL)}
    refused(ValueError, "norm_ceiling", lambda: ds.make_predictor(spec))
    refused(ValueError, "norm_ceiling", lambda: ds.encode(x, "jayant", 4, cs.quantizer_param("gru", "jayant", 4), spec))
    return "make_predictor and encode refuse the specification, also when the checkpoint records a ceiling"


def _decoder_at_ceiling(quantizer):
    def body():
        r = coded("runaway", quantizer, 2)
        g = level_of(r["trace"])
        setup(at_ceiling(g), f"the level only reached {g.max():.4g}, not the ceiling")
        check(r["header"]["predictor"].get("norm_ceiling") == CEIL, f"the code-file header holds {r['header']['predictor']}")
        check(np.array_equal(r["y"], r["trace"]["xr_local"]),
              f"decoder output differs from the encoder's reconstruction: largest difference {np.max(np.abs(r['y'] - r['trace']['xr_local'])):.3e}")
        return (f"{int(np.sum(g == g.max()))} of {len(g)} samples at the ceiling; decoder output from the code file alone "
                f"= encoder's reconstruction exactly (largest |xr| {np.max(np.abs(r['y'])):.3g})")
    body.__name__ = f"test_coder_decoder_reproduces_the_encoder_at_the_ceiling_{quantizer}_2_bits"
    body.__doc__ = "Promise 6 of the Nov 27 handoff, on a signal where the ceiling acts (handoff 3, design point 3)."
    globals()[body.__name__] = register(body)


for _q in gp.QUANT_ORDER:
    _decoder_at_ceiling(_q)


@register
def test_coder_decoder_reproduces_the_encoder_below_the_ceiling():
    said = []
    for quantizer, bits in (("jayant", 4), ("mulaw", 3), ("uniform", 5)):
        r = coded("stable", quantizer, bits)
        g = level_of(r["trace"])
        setup(g.max() < CEIL, f"the stable model reached the ceiling with {quantizer} {bits}")
        check(np.array_equal(r["y"], r["trace"]["xr_local"]), f"{quantizer} {bits} bits: decoder output differs from the encoder's reconstruction")
        said.append(f"{quantizer} {bits} bits (largest level {g.max():.4f})")
    return "exact for " + ", ".join(said)


@register
def test_coder_decoder_uses_the_ceiling_in_the_header():
    """Handoff 3, design point 3: decode() applies the header's ceiling. With the header's ceiling
    changed, the decoder no longer reproduces an encoder whose level reached the ceiling, and still
    reproduces one whose level stayed below both ceilings."""
    r = coded("runaway", "mulaw", 2)
    changed = json.loads(json.dumps(r["header"]))
    changed["predictor"]["norm_ceiling"] = HALF_CEIL
    y = ds.decode(r["codes"], changed["quantizer"], changed["bits"], changed["qparam"], changed["predictor"])
    diff = float(np.max(np.abs(y - r["trace"]["xr_local"])))
    check(diff > 0, "a decoder given another ceiling still reproduced the encoder exactly: it is not using the header's ceiling")
    s = coded("stable", "mulaw", 3)
    setup(level_of(s["trace"]).max() < HALF_CEIL, "the stable model's level is not below half the ceiling")
    changed = json.loads(json.dumps(s["header"]))
    changed["predictor"]["norm_ceiling"] = HALF_CEIL
    y2 = ds.decode(s["codes"], changed["quantizer"], changed["bits"], changed["qparam"], changed["predictor"])
    check(np.array_equal(y2, s["trace"]["xr_local"]), "below both ceilings the decoder's output changed with the header's ceiling")
    return f"header ceiling changed to {HALF_CEIL:g}: output moves by up to {diff:.3g} where the level reached the ceiling, not at all where it stayed below"


@register
def test_coder_decoder_refuses_a_header_without_the_ceiling():
    r = coded("runaway", "mulaw", 2)
    h = json.loads(json.dumps(r["header"]))
    del h["predictor"]["norm_ceiling"]
    refused(ValueError, "norm_ceiling", lambda: ds.decode(r["codes"], h["quantizer"], h["bits"], h["qparam"], h["predictor"]))
    return 'decode() with "norm_ceiling" taken out of the header: refused'


@register
def test_coder_prediction_stays_bounded_with_the_ceiling():
    """The runaway of the first test-clean evaluation, in small: in the closed loop with mu-law at
    2 bits the prediction stays within ceiling * (sum |w| + |b|); with 1e30 in place of the ceiling
    the same model on the same signal runs away."""
    model = new_model("runaway")
    bound = output_bound(model)
    r = coded("runaway", "mulaw", 2)
    top = float(np.max(np.abs(r["trace"]["xe"])))
    check(np.all(np.isfinite(r["y"])) and top <= bound * (1 + 1e-12), f"largest |xe| in the coder is {top:.4g}, above the bound {bound:.4g}")
    loose = coded("runaway", "mulaw", 2, spec_ceiling=NO_CEIL)
    top_loose = float(np.max(np.abs(loose["trace"]["xe"])))
    setup(top_loose > 1e3 * bound, f"with {NO_CEIL:g} as the ceiling the prediction only reached {top_loose:.4g}")
    return f"largest |xe| {top:.4g} <= bound {bound:.4g}; with {NO_CEIL:g} as the ceiling: {top_loose:.3g}"


@register
def test_coder_model_without_normalization_is_as_before():
    x = speech_like(600, 0.05, 1)
    spec = {"kind": "gru", "model": ckpt("plain")}
    qparam = cs.quantizer_param("gru", "jayant", 4)
    trace = {}
    codes = ds.encode(x, "jayant", 4, qparam, spec, trace=trace)
    check(np.array_equal(ds.decode(codes, "jayant", 4, qparam, spec), trace["xr_local"]), "plain GRU: decoder differs from the encoder")
    refused(ValueError, "without gain normalization", lambda: ds.encode(x, "jayant", 4, qparam, {**spec, "norm_ceiling": CEIL}))
    return 'a specification without "norm_ceiling" codes and decodes exactly; with it, a model without normalization is refused'


# ====================================================================== cli_
@register
def test_cli_encode_and_decode_carry_the_ceiling_in_the_code_file():
    r = coded("runaway", "mulaw", 2)
    wav = wav_file("cli.wav", r["x"])
    code, out = TMP / "cli" / "a.npz", TMP / "cli" / "a.wav"
    ok_run(run_script("dpcm_structure.py", ["encode", wav, code, "--quantizer", "mulaw", "--bits", 2, "--qparam",
                                             cs.quantizer_param("gru", "mulaw", 2), "--predictor", "gru", "--model", r["spec"]["model"],
                                             "--norm-ceiling", repr(CEIL)]), "encode")
    codes, h = ds.read_codes(code)
    check(h["predictor"] == {"kind": "gru", "model": r["spec"]["model"], "norm_ceiling": CEIL}, f"the header's predictor is {h['predictor']}")
    check(np.array_equal(codes, r["codes"]), "the command's codes differ from encode() called directly")
    ok_run(run_script("dpcm_structure.py", ["decode", code, out]), "decode")
    fs, y16 = wavfile.read(out)
    want = np.clip(np.round(r["y"] * 32768), -32768, 32767).astype(np.int16)
    check(fs == FS and np.array_equal(y16, want), "the decoded wav is not the decoder's output rounded to 16 bits")
    return "encode --norm-ceiling writes it to the header; decode needs the code file only and gives the same samples"


@register
def test_cli_refuses_the_ceiling_for_another_predictor():
    code = TMP / "cli" / "b.npz"
    r = run_script("dpcm_structure.py", ["encode", wav_file("cli.wav", speech_like(1200, 0.05, 1)), code, "--quantizer", "mulaw", "--bits", 2,
                                          "--qparam", 0.4, "--predictor", "backward", "--order", 10, "--frame", 160, "--window", 240,
                                          "--wncf", 1.0, "--norm-ceiling", repr(CEIL)])   # test construct: the backward values are placeholders, the command stops before using them
    refused_run(r, "--norm-ceiling is for --predictor gru only", "encode --predictor backward --norm-ceiling")
    check(not code.exists(), "a code file was written")
    return "--norm-ceiling with --predictor backward: refused, nothing written"


@register
def test_cli_normalized_model_without_the_ceiling_fails():
    code = TMP / "cli" / "c.npz"
    r = run_script("dpcm_structure.py", ["encode", wav_file("cli.wav", speech_like(1200, 0.05, 1)), code, "--quantizer", "mulaw", "--bits", 2,
                                          "--qparam", cs.quantizer_param("gru", "mulaw", 2), "--predictor", "gru", "--model", ckpt("runaway")])
    refused_run(r, "norm_ceiling", "encode of a normalized model without --norm-ceiling")
    check(not code.exists(), "a code file was written")
    return "encode of a normalized checkpoint without --norm-ceiling stops with the message, nothing written"


# ====================================================================== eval_
def _ec():
    import evaluate_coder
    return evaluate_coder


def _run_one(kind, quantizer, bits, n=1200):
    def make():
        ec = _ec()
        x = speech_like(n, 0.05, 1)
        wav = wav_file(f"eval_{n}.wav", x)
        path = ckpt(kind)
        normalized = kind in ("stable", "runaway")
        spec = gp.coder_spec(path, CEIL)
        norm = gp.load_checkpoint(path, CEIL if normalized else None)[1].get("norm") or None
        qparam = cs.quantizer_param("gru", quantizer, bits)
        row = ec.run_one((wav, bits, quantizer, qparam, "gru", path, spec, norm, cs.segsnr_settings(), str(TMP)))
        trace = {}
        ds.encode(x, quantizer, bits, qparam, spec, trace=trace)   # the same call again, for the trace run_one does not return
        return row, trace
    return cached(("run_one", kind, quantizer, bits, n), make)


def _level_columns(trace):
    g = level_of(trace)
    c = (np.log2(trace["step"] / g) - LO) / (HI - LO)            # the step entry of the conditioning of log2(step / g), written directly
    return g, float(np.min(c)), float(np.max(c))


@register
def test_eval_three_new_columns_and_where_they_are():
    f = list(_ec().ROW_FIELDS)
    i = f.index("cond_in_range")
    check(f[i + 1:i + 5] == ["norm_cond_min", "norm_cond_max", "g_max", "enc_dec_max_diff"], f"columns after cond_in_range: {f[i + 1:i + 5]}")
    check(len(f) == len(set(f)), "a column name is listed twice")
    return f"{len(f)} columns; norm_cond_min, norm_cond_max, g_max follow cond_in_range"


@register
def test_eval_level_columns_where_the_ceiling_acts():
    row, trace = _run_one("runaway", "mulaw", 2)
    g, cmin, cmax = _level_columns(trace)
    setup(at_ceiling(g), "the level did not reach the ceiling")
    check(row["g_max"] == repr(CEIL), f"g_max is {row['g_max']}, expected {CEIL!r} (the file reached the ceiling)")
    e = max(rel_err(float(row["norm_cond_min"]), cmin), rel_err(float(row["norm_cond_max"]), cmax))
    check(e <= 1e-12, f"norm_cond_min / norm_cond_max {row['norm_cond_min']} / {row['norm_cond_max']}, recomputed {cmin!r} / {cmax!r}")
    check(float(row["enc_dec_max_diff"]) == 0.0, f"enc_dec_max_diff is {row['enc_dec_max_diff']}")
    return f"g_max = {row['g_max']} = the ceiling; norm_cond_min {cmin:.4f}, norm_cond_max {cmax:.4f} as recomputed here; enc_dec_max_diff 0"


@register
def test_eval_level_columns_below_the_ceiling():
    row, trace = _run_one("stable", "jayant", 4)
    g, cmin, cmax = _level_columns(trace)
    setup(g.max() < CEIL, "the stable model reached the ceiling")
    e = max(rel_err(float(row["g_max"]), g.max()), rel_err(float(row["norm_cond_min"]), cmin), rel_err(float(row["norm_cond_max"]), cmax))
    check(e <= 1e-12, f"level columns differ from the values recomputed here by {e:.2e}")
    return f"g_max {float(row['g_max']):.5f} (below the ceiling), norm_cond_min {cmin:.4f}, norm_cond_max {cmax:.4f}: as recomputed here"


@register
def test_eval_fixed_law_largest_conditioning_value_is_the_first_sample():
    """evaluate_coder.py header: with a constant step "the largest value is the one at the first
    sample and is above 1 in every file", because g(0) is the floor. cond_in_range keeps testing
    the raw step."""
    said = []
    for quantizer, bits in (("mulaw", 2), ("mulaw", 3), ("uniform", 5)):
        row, trace = _run_one("stable" if bits > 2 else "runaway", quantizer, bits)
        step = float(trace["step"][0])
        setup(np.all(trace["step"] == step), f"the {quantizer} step is not constant")
        first = (math.log2(step / FLOOR) - LO) / (HI - LO)
        check(rel_err(float(row["norm_cond_max"]), first) <= 1e-12 and first > 1.0,
              f"{quantizer} {bits}: norm_cond_max {row['norm_cond_max']}, value at the first sample {first!r}")
        check(row["cond_in_range"] is True or row["cond_in_range"] == "True", f"{quantizer} {bits}: cond_in_range is {row['cond_in_range']}")
        check(row["cond_in_range"] == bool(LO <= math.log2(float(row["step_min"])) and math.log2(float(row["step_max"])) <= HI), "cond_in_range is not the test on the raw step")
        said.append(f"{quantizer} {bits}: {first:.4f}")
    return "norm_cond_max = the value at the first sample, above 1 (" + "; ".join(said) + "); cond_in_range is still True, from the raw step"


@register
def test_eval_level_columns_are_empty_without_normalization():
    row, _ = _run_one("plain", "jayant", 4)
    got = (row["norm_cond_min"], row["norm_cond_max"], row["g_max"])
    check(got == ("", "", ""), f"the three cells are {got}, expected empty")
    check(set(row) == set(_ec().ROW_FIELDS), "the row's keys are not ROW_FIELDS")
    return "a GRU without gain normalization: three empty cells; the row has exactly the columns of ROW_FIELDS"


def _fake_row(file, model, level):
    ec = _ec()
    row = {k: "0" for k in ec.ROW_FIELDS}
    row.update(file=file, predictor="gru", model=model, bits=2, quantizer="mulaw", qparam="0.2", n_samples=256, fs=FS,
               signal_energy="2.0", output_energy="2.0", error_energy="1.0", difference_energy="1.0", snr_db=repr(ec.db(2.0, 1.0)),
               pred_gain_db=repr(ec.db(2.0, 1.0)), segments=2, segments_discarded=0, segsnr_sum_db="6.0", segsnr_db="3.0",
               cond_in_range=True)
    row.update(dict(zip(("norm_cond_min", "norm_cond_max", "g_max"), level)))
    return row


@register
def test_eval_summary_level_columns():
    ec = _ec()
    rows = [_fake_row("a.wav", "m_norm", ("0.4", "1.5", "0.25")), _fake_row("b.wav", "m_norm", ("0.1", "1.6", "1.0")),
            _fake_row("c.wav", "m_norm", ("0.3", "1.2", "0.5")),                       # test construct: made-up cells
            _fake_row("a.wav", "m_plain", ("", "", "")), _fake_row("b.wav", "m_plain", ("", "", ""))]
    out = ec.write_summary(rows, TMP / "summary_test.csv", 3, ["m_norm", "m_plain"], ["mulaw"], {})
    by = {s["model"]: s for s in out}
    got = (by["m_norm"]["norm_cond_min"], by["m_norm"]["norm_cond_max"], by["m_norm"]["g_max"])
    check(got == (0.1, 1.6, 1.0), f"summary of three files: (min, max, g_max) = {got}, expected (0.1, 1.6, 1.0)")
    got = (by["m_plain"]["norm_cond_min"], by["m_plain"]["norm_cond_max"], by["m_plain"]["g_max"])
    check(got == ("", "", ""), f"summary without normalization: {got}, expected empty cells")
    with open(TMP / "summary_test.csv", newline="") as f:
        written = {r["model"]: r for r in csv.DictReader(f)}
    check(written["m_norm"]["g_max"] == "1.0" and written["m_plain"]["g_max"] == "", "the summary file does not hold the same cells")
    return "over the files of a model: smallest norm_cond_min, largest norm_cond_max, largest g_max; empty for a model without normalization"


def _eval_main(tag, models, extra=(), quantizers=("mulaw", "jayant"), out=None):
    def make():
        files = [wav_file(f"evalmain_{i}.wav", speech_like(500, 0.05, 30 + i)) for i in range(2)]
        lst = TMP / "evalmain_files.txt"
        lst.write_text("\n".join(files) + "\n")
        o = out or TMP / "eval" / f"{tag}.csv"
        r = run_script("evaluate_coder.py", ["--file-list", lst, "--out", o, "--predictor", "gru", "--model", *models,
                                              "--quantizers", *quantizers, "--bits", 2, "--jobs", 2, *extra])
        return r, o
    return make() if out else cached(("eval_main", tag), make)


def _eval_outputs(o):
    with open(o, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(o.with_name(o.stem + "_summary.csv"), newline="") as f:
        summary = list(csv.DictReader(f))
    return rows, summary, json.loads(o.with_name(o.stem + "_run.json").read_text())


@register
def test_eval_command_gives_a_checkpoint_from_before_the_ceiling_the_settings_ceiling():
    old, plain = ckpt("runaway"), ckpt("plain")
    r, o = _eval_main("mixed", [old, plain])
    ok_run(r, "evaluate_coder.py")
    rows, summary, run = _eval_outputs(o)
    check(run["settings"]["predictors"][0] == {"kind": "gru", "model": old, "norm_ceiling": CEIL}, f"specification in the run record: {run['settings']['predictors'][0]}")
    rec = run["settings"]["checkpoints"][old]
    check(rec["norm"] == {"alpha": ALPHA, "floor": FLOOR, "ceiling": CEIL}, f"norm in the run record: {rec['norm']}")
    check(rec["norm_ceiling_from"] == "codec_settings.GRU_NORM", f"norm_ceiling_from is {rec['norm_ceiling_from']!r}")
    mine = [x for x in rows if x["model"] == old]
    check(len(mine) == 4 and all(x["g_max"] != "" and x["norm_cond_max"] != "" and x["norm_cond_min"] != "" for x in mine), "level cells are missing in the rows of the normalized model")
    check(all(float(x["g_max"]) <= CEIL and float(x["enc_dec_max_diff"]) == 0.0 for x in mine), "a row has g_max above the ceiling or a decoder that differs")
    setup(any(float(x["g_max"]) == CEIL for x in mine), "no row of the runaway model reached the ceiling")
    for s in (x for x in summary if x["model"] == old):
        want = max(float(x["g_max"]) for x in mine if x["quantizer"] == s["quantizer"])
        check(float(s["g_max"]) == want, f"summary g_max {s['g_max']} for {s['quantizer']}, rows give {want!r}")
    check(f"ceiling {CEIL:g}" in r.stdout, "the printout does not name the ceiling")
    return f"run record: norm_ceiling {CEIL!r} from codec_settings.GRU_NORM; 4 rows with level cells, g_max up to {max(float(x['g_max']) for x in mine)!r}; summary g_max = largest of its rows"


@register
def test_eval_command_leaves_a_model_without_normalization_alone():
    plain = ckpt("plain")
    r, o = _eval_main("mixed", [ckpt("runaway"), plain])
    ok_run(r, "evaluate_coder.py")
    rows, summary, run = _eval_outputs(o)
    check(run["settings"]["predictors"][1] == {"kind": "gru", "model": plain}, f"specification in the run record: {run['settings']['predictors'][1]}")
    rec = run["settings"]["checkpoints"][plain]
    check(rec["norm"] is None and rec["norm_ceiling_from"] is None, f"norm entries for the plain model: {rec['norm']}, {rec['norm_ceiling_from']}")
    mine = [x for x in rows if x["model"] == plain]
    check(len(mine) == 4 and all((x["norm_cond_min"], x["norm_cond_max"], x["g_max"]) == ("", "", "") for x in mine), "level cells of the plain model are not empty")
    check(all(s["g_max"] == "" for s in summary if s["model"] == plain), "summary g_max of the plain model is not empty")
    return 'same run, the model without normalization: no "norm_ceiling" in its specification, norm None, empty level cells in rows and summary'


@register
def test_eval_command_says_when_the_ceiling_is_the_checkpoints():
    new = ckpt("stable", CEIL)
    r, o = _eval_main("recorded", [new], quantizers=("jayant",))
    ok_run(r, "evaluate_coder.py")
    _, _, run = _eval_outputs(o)
    rec = run["settings"]["checkpoints"][new]
    check(rec["norm_ceiling_from"] == "the checkpoint" and rec["norm"]["ceiling"] == CEIL, f"run record: {rec['norm_ceiling_from']!r}, {rec['norm']}")
    return 'a checkpoint that records the ceiling: norm_ceiling_from = "the checkpoint"'


@register
def test_eval_command_refuses_a_checkpoint_that_records_another_ceiling():
    r, o = _eval_main("other_ceiling", [ckpt("stable", HALF_CEIL)], quantizers=("jayant",))
    refused_run(r, "records a ceiling", "a checkpoint recording another ceiling")
    check(not o.exists() and not o.with_name(o.stem + "_run.json").exists(), "an output file was written")
    return f"checkpoint records {HALF_CEIL:g}, codec_settings has {CEIL:g}: refused, nothing written"


@register
def test_eval_command_has_no_argument_for_the_ceiling():
    r, o = _eval_main("argument", [ckpt("stable")], extra=("--norm-ceiling", repr(HALF_CEIL)), quantizers=("jayant",))
    refused_run(r, "unrecognized arguments", "--norm-ceiling on evaluate_coder.py")
    check(not o.exists(), "an output file was written")
    return "--norm-ceiling is not an argument of evaluate_coder.py (the ceiling is read from codec_settings)"


def _finished_copy(name):
    r, o = _eval_main("recorded", [ckpt("stable", CEIL)], quantizers=("jayant",))
    ok_run(r, "evaluate_coder.py")
    new = TMP / "eval" / f"{name}.csv"
    shutil.copy(o, new)
    shutil.copy(o.with_name(o.stem + "_run.json"), new.with_name(new.stem + "_run.json"))
    return new


@register
def test_eval_command_continues_a_run_with_the_same_ceiling():
    o = _finished_copy("again")
    r, _ = _eval_main("again", [ckpt("stable", CEIL)], quantizers=("jayant",), out=o)
    ok_run(r, "continuing a finished run")
    check("2 already in" in r.stdout and "0 to do" in r.stdout, f"the printout does not say 2 rows are there and 0 to do: {r.stdout.strip()[:200]}")
    return "same command on a finished run: 2 rows already there, 0 to do"


@register
def test_eval_command_does_not_continue_a_csv_from_before_the_new_columns():
    o = _finished_copy("old_columns")
    with open(o, newline="") as f:
        rows = list(csv.DictReader(f))
    earlier = [c for c in _ec().ROW_FIELDS if c not in ("norm_cond_min", "norm_cond_max", "g_max")]
    with open(o, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=earlier, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows[:1])
    before = o.read_bytes()
    r, _ = _eval_main("old_columns", [ckpt("stable", CEIL)], quantizers=("jayant",), out=o)
    refused_run(r, "different columns", "continuing a CSV without the three columns")
    check(o.read_bytes() == before, "the earlier CSV was changed")
    return "a CSV without the three columns is not continued and is left as it was"


@register
def test_eval_command_does_not_continue_a_run_made_with_another_ceiling():
    o = _finished_copy("other_run")
    rj = o.with_name(o.stem + "_run.json")
    run = json.loads(rj.read_text())
    run["settings"]["predictors"][0]["norm_ceiling"] = HALF_CEIL
    rj.write_text(json.dumps(run, indent=1))
    before = o.read_bytes()
    r, _ = _eval_main("other_run", [ckpt("stable", CEIL)], quantizers=("jayant",), out=o)
    refused_run(r, "different settings", "continuing a run whose record holds another ceiling")
    check("predictors" in r.stderr and o.read_bytes() == before, "the message does not name the predictors, or the CSV was changed")
    return f"run record edited to a ceiling of {HALF_CEIL:g}: the run is not continued"


# ====================================================================== train_
def _dataset():
    """Test construct: a made-up dataset in the layout train_gru.read_dataset reads (three files
    of 4,000 samples to train on, one to validate on, two settings)."""
    def make():
        settings = [["jayant", 4, cs.quantizer_param("fixed", "jayant", 4)], ["mulaw", 2, cs.quantizer_param("fixed", "mulaw", 2)]]
        rng = np.random.default_rng(40)
        out = {}
        for name, n_files in (("train", 3), ("val", 1)):
            folder, data_dir = TMP / "dataset" / name, str(TMP / "dataset_wav" / name)
            wavs = [f"{data_dir}/s{i}/f{i}.wav" for i in range(n_files)]
            for i, w in enumerate(wavs):
                x = speech_like(4000, 0.05, 41 + i + (10 if name == "val" else 0))
                arrays = {"x": x}
                for q, b, qp in settings:
                    arrays[f"xr_{q}_{b}"] = x + 0.005 * rng.standard_normal(len(x))
                    arrays[f"step_{q}_{b}"] = 2.0 ** rng.uniform(-10, -4, size=len(x)) if q == "jayant" else np.array(2 * qp / 2 ** b)
                npz = folder / Path(w).relative_to(data_dir).with_suffix(".npz")
                npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez(npz, **arrays)
            with open(folder / "_files.csv", "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["file", "n_samples"])
                wr.writerows([[w, 4000] for w in wavs])
            (folder / "_run.json").write_text(json.dumps({
                "reason_ended": "completed", "data_dir": data_dir, "fs": [FS],
                "settings": {"files": wavs, "predictor": "fixed", "coefs_sha256": "made up for the test", "settings": settings,
                             "dtype": "float64", "source_sha256": {s: "made up for the test" for s in ("dpcm_structure.py", "quantizers.py", "lpc_predictor.py")}}}))
            out[name] = str(folder)
        return out
    return cached("dataset", make)


def _train(tag, norm, timing, patch_ceiling=None):
    """train_gru.main() in this process, so that codec_settings can be changed for the length of
    the call and put back. timing False: check_every and max_checks are set to 1 for the call
    (test construct), so one update is followed by one validation check and a best.pt."""
    def make():
        import train_gru as tg
        d, out = _dataset(), TMP / "train" / tag
        argv = ["train_gru.py", "--train-dir", d["train"], "--val-dir", d["val"], "--n-train-files", "3", "--n-val-files", "1",
                "--variant", "stateful", "--history", "clean", "--hidden", str(HIDDEN), "--files-in-memory", "3",
                "--device", "cpu", "--jobs", "1", "--out-dir", str(out)]
        argv += ["--norm"] if norm else []
        argv += ["--time-updates", "1"] if timing else []
        keep = (dict(cs.GRU_TRAIN), dict(cs.GRU_NORM), sys.argv, torch.get_num_threads())
        buf = io.StringIO()
        try:
            if not timing:
                cs.GRU_TRAIN.update(check_every=1, max_checks=1)
            if patch_ceiling is not None:
                cs.GRU_NORM["ceiling"] = patch_ceiling
            sys.argv = argv
            with contextlib.redirect_stdout(buf):
                tg.main()
        except SystemExit as e:
            raise RuntimeError(f"train_gru.py stopped (exit {e.code}): {buf.getvalue()[-400:]}") from None
        finally:
            cs.GRU_TRAIN.clear()
            cs.GRU_TRAIN.update(keep[0])
            cs.GRU_NORM.clear()
            cs.GRU_NORM.update(keep[1])
            sys.argv = keep[2]
            torch.set_num_threads(keep[3])
        return out, json.loads((out / "_run.json").read_text()), buf.getvalue()
    return cached(("train", tag), make)


@register
def test_train_norm_checkpoint_records_the_ceiling_of_the_settings():
    out, run, _ = _train("norm_checkpoint", norm=True, timing=False)
    want = {"alpha": ALPHA, "floor": FLOOR, "ceiling": CEIL}
    check(run["config"]["norm"] == want, f"_run.json config norm: {run['config']['norm']}")
    check(run["norm_settings"] == NORM, f"_run.json norm_settings: {run['norm_settings']}")
    best = need(out / "best.pt")
    check(gp.read_config(best)["norm"] == want, f"best.pt config norm: {gp.read_config(best)['norm']}")
    model, config, _ = gp.load_checkpoint(best)                  # no ceiling given: the checkpoint records it
    check(type(model) is gp.NormStatefulGRU and model.ceiling == CEIL and config["norm"] == want, "best.pt does not load as a model with the ceiling")
    return f"one update and one check on made-up files: best.pt records alpha, floor and ceiling {CEIL!r} and loads with no ceiling given"


@register
def test_train_ceiling_is_read_from_the_settings_not_copied():
    """Project rule: settings are read from codec_settings.py. With GRU_NORM["ceiling"] changed for
    the length of one timing run, the run's config must hold the changed value."""
    _, run, printed = _train("norm_patched", norm=True, timing=True, patch_ceiling=HALF_CEIL)
    check(run["config"]["norm"]["ceiling"] == HALF_CEIL, f"with GRU_NORM ceiling set to {HALF_CEIL}, the run's config holds {run['config']['norm']['ceiling']!r}")
    check(f"ceiling {HALF_CEIL:g}" in printed, "the printed line does not show the ceiling in use")
    check(cs.gru_norm()["ceiling"] == CEIL, "test: codec_settings was not put back")
    return f"GRU_NORM ceiling set to {HALF_CEIL:g} for one timing run: the run's config holds {HALF_CEIL:g}; setting put back"


@register
def test_train_run_without_norm_has_no_norm_in_its_config():
    _, run, _ = _train("plain_timing", norm=False, timing=True)
    check("norm" not in run["config"], f"config of a run without --norm: {run['config']}")
    check(run["training_loss"] == "mean squared error", f"training_loss: {run['training_loss']}")
    return 'without --norm the config has no "norm" entry and the loss is the mean squared error'


@register
def test_train_norm_checkpoint_runs_in_the_coder():
    out, _, _ = _train("norm_checkpoint", norm=True, timing=False)
    best = str(need(out / "best.pt"))
    spec = gp.coder_spec(best, CEIL)
    check(spec.get("norm_ceiling") == CEIL, f"coder_spec: {spec}")
    x, qparam, trace = speech_like(600, 0.05, 1), cs.quantizer_param("gru", "jayant", 4), {}
    codes = ds.encode(x, "jayant", 4, qparam, spec, trace=trace)
    check(np.array_equal(ds.decode(codes, "jayant", 4, qparam, spec), trace["xr_local"]), "decoder differs from the encoder")
    return "the checkpoint train_gru.py wrote codes and decodes exactly with the specification coder_spec builds"


@register
def test_train_refuses_norm_with_the_windowed_model():
    d = _dataset()
    r = run_script("train_gru.py", ["--train-dir", d["train"], "--val-dir", d["val"], "--n-train-files", 3, "--n-val-files", 1,
                                     "--variant", "windowed", "--history", "clean", "--hidden", HIDDEN, "--norm", "--files-in-memory", 3,
                                     "--device", "cpu", "--jobs", 1, "--out-dir", TMP / "train" / "windowed_norm"])
    refused_run(r, "stateful model only", "--norm with --variant windowed")
    check(not (TMP / "train" / "windowed_norm").exists(), "an output folder was made")
    return "--norm with --variant windowed: refused, no folder made (promise 8 of the Nov 27 handoff)"


# ====================================================================== jac_
def _gj():
    import gru_jacobian
    return gru_jacobian


def _window(k_pinned, k_free, seed):
    """Test construct: one window of k_pinned + k_free steps. The first k_pinned inputs are about
    3 (above the ceiling: p stays held at ceiling^2), the rest about 0.3 (p comes off it)."""
    rng = np.random.default_rng(seed)
    seg = np.concatenate([rng.uniform(2.5, 3.5, k_pinned) * rng.choice([-1, 1], k_pinned), rng.uniform(0.2, 0.5, k_free) * rng.choice([-1, 1], k_free)])[None]
    k = seg.shape[1]
    cond = gp.conditioning("jayant", 3, rng.uniform(-9.0, -3.0, size=(1, k)))
    h0 = rng.uniform(-0.5, 0.5, size=(1, HIDDEN))
    return seg, cond, h0, np.array([CEIL ** 2])


def _forward_last(model, seg, cond, h0, p0):
    """xe at the target sample from the model's OWN forward (it recomputes the level from seg)."""
    state = torch.cat([torch.from_numpy(h0), torch.from_numpy(p0)[:, None]], dim=-1)
    return float(model(torch.from_numpy(seg), torch.from_numpy(cond), state)[0][0, -1])


def _finite_differences(f, seg, eps=1e-6):
    out = np.zeros(seg.shape[1])
    for j in range(seg.shape[1]):
        up, dn = seg.copy(), seg.copy()
        up[0, j] += eps
        dn[0, j] -= eps
        out[j] = (f(up) - f(dn)) / (2 * eps)
    return out[::-1]                                             # lag 1 first, as the taps


@register
def test_jac_gates_eval_call_the_one_level_function():
    """Handoff 3, design point 4: the level is computed by ONE function in gru_predictor.py."""
    gj = _gj()
    check(gj.norm_level_step is gp.norm_level_step, "gru_jacobian.norm_level_step is not gru_predictor's")
    check(_ec().gp is gp, "evaluate_coder does not use this gru_predictor module")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return "gru_jacobian uses gru_predictor.norm_level_step; gru_gates not looked at (matplotlib is not installed)"
    import gru_gates as gg
    check(gg.norm_level is gp.norm_level, "gru_gates.norm_level is not gru_predictor's")
    check(gj.FS == FS, f"gru_jacobian.FS is {gj.FS}")
    return "gru_jacobian.norm_level_step and gru_gates.norm_level are gru_predictor's own functions"


@register
def test_jac_taps_function_reproduces_the_model_where_the_ceiling_acts():
    gj = _gj()
    model = double_eval(new_model("stable"))
    seg, cond, h0, p0 = _window(6, 6, 50)
    want = _forward_last(model, seg, cond, h0, p0)
    g_ref = ref_level(seg[0], p0=p0[0])[0]
    setup(g_ref[5] == math.sqrt(CEIL ** 2) and g_ref[-1] < CEIL, "the window is not at the ceiling first and below it after")
    for through in (False, True):
        _, xe, _, level = gj.norm_stateful_taps(model, seg, cond, h0, p0, through_level=through)
        e = abs(float(xe[0]) - want) / abs(want)
        check(e <= 1e-12, f"through_level={through}: xe differs from the model's forward by {e:.2e}")
        check(rel_err(level, g_ref[-1:]) <= 1e-13, f"through_level={through}: the level returned is {level}, the recursion gives {g_ref[-1]!r}")
    return "xe and the level from norm_stateful_taps equal the model's forward and the recursion (window: 6 steps at the ceiling, 6 below)"


@register
def test_jac_level_held_taps_equal_finite_differences():
    gj = _gj()
    model = double_eval(new_model("stable"))
    seg, cond, h0, p0 = _window(6, 6, 51)
    taps = gj.norm_stateful_taps(model, seg, cond, h0, p0, through_level=False)[0][0]
    g = torch.from_numpy(ref_level(seg[0], p0=p0[0])[0])
    c = torch.from_numpy(cond[0]).clone()
    c[:, -1] -= torch.log2(g) / (HI - LO)                        # the level, and with it the conditioning, held at the values of the unmoved window

    def held(s):
        return float(by_hand(model, torch.from_numpy(s[0]), c, g, torch.from_numpy(h0))[0][-1])
    fd = _finite_differences(held, seg)
    e = float(np.max(np.abs(taps - fd)) / np.max(np.abs(fd)))
    check(e <= 1e-6, f"level-held taps differ from finite differences by {e:.2e} of the largest tap")
    return f"12 taps against central differences of the rebuild with the level held: within {e:.1e} of the largest tap"


@register
def test_jac_through_level_taps_equal_finite_differences_of_the_model():
    gj = _gj()
    model = double_eval(new_model("stable"))
    seg, cond, h0, p0 = _window(6, 6, 52)
    taps = gj.norm_stateful_taps(model, seg, cond, h0, p0, through_level=True)[0][0]
    fd = _finite_differences(lambda s: _forward_last(model, s, cond, h0, p0), seg)
    e = float(np.max(np.abs(taps - fd)) / np.max(np.abs(fd)))
    check(e <= 1e-6, f"through-level taps differ from finite differences of the model's forward by {e:.2e} of the largest tap")
    return f"12 taps against central differences of NormStatefulGRU.forward itself (level recomputed, ceiling included): within {e:.1e}"


@register
def test_jac_level_route_carries_nothing_through_steps_held_at_the_ceiling():
    """gru_jacobian.py header: "Where p is held at ceiling^2 ... the level route through that step
    carries no derivative." Lags whose step is held: the two sets of taps are equal. Lags after
    the level came off the ceiling: they differ."""
    gj = _gj()
    model = double_eval(new_model("stable"))
    seg, cond, h0, p0 = _window(6, 6, 53)
    held = gj.norm_stateful_taps(model, seg, cond, h0, p0, through_level=False)[0][0]
    full = gj.norm_stateful_taps(model, seg, cond, h0, p0, through_level=True)[0][0]
    scale = float(np.max(np.abs(held)))
    pinned, free = np.abs(full[6:] - held[6:]) / scale, np.abs(full[:6] - held[:6]) / scale   # lags 7..12 are the six held steps
    check(pinned.max() <= 1e-12, f"lags 7 to 12 (steps held at the ceiling): the two sets of taps differ by {pinned.max():.2e}")
    check(free.max() > 1e-6, f"lags 1 to 6 (level below the ceiling): the two sets of taps do not differ ({free.max():.2e}); the level route is missing")
    all_held = _window(12, 0, 54)
    a = gj.norm_stateful_taps(model, *all_held, through_level=False)[0][0]
    b = gj.norm_stateful_taps(model, *all_held, through_level=True)[0][0]
    e = float(np.max(np.abs(a - b)) / np.max(np.abs(a)))
    check(e <= 1e-12, f"a window held at the ceiling throughout: the two sets of taps differ by {e:.2e}")
    return f"held steps: taps equal to {pinned.max():.1e}; steps below the ceiling: they differ by up to {free.max():.2e} of the largest tap; window held throughout: equal"


def _jac_measure(kind, quantizer, bits):
    def make():
        gj = _gj()
        need(cs.FIXED["coefs"])                                  # measure() saves the fixed coefficients with its output
        path = ckpt(kind)
        model, config, _ = gp.load_checkpoint(path, CEIL)
        x = speech_like(1200, 0.05, 1)
        try:
            return gj.measure(double_eval(model), config, x, quantizer, bits, cs.quantizer_param("gru", quantizer, bits), path, cs.BACKWARD["frame"], 60)
        except SystemExit as e:
            raise AssertionError(f"gru_jacobian.measure stopped: {e}") from None
    return cached(("jac_measure", kind, quantizer, bits), make)


@register
def test_jac_measure_passes_its_own_check_where_the_ceiling_acts():
    """Handoff 3: without the ceiling in gru_jacobian.py "their own prediction check fails wherever
    the ceiling acts"."""
    gj = _gj()
    out, info = _jac_measure("runaway", "mulaw", 2)
    g_ref = ref_level(shifted(out["xr"]))[0]
    setup(at_ceiling(g_ref), "the level did not reach the ceiling")
    check(info["prediction_check"] <= gj.CHECK_TOL, f"prediction check {info['prediction_check']:.2e} is above {gj.CHECK_TOL:.0e}")
    e = rel_err(out["level"], g_ref[out["n"]])
    check(e <= 1e-12 and out["level"].max() <= CEIL, f"the saved level differs from the recursion by {e:.2e}, or is above the ceiling")
    held = out["level"] == math.sqrt(CEIL ** 2)
    return f"{len(out['n'])} positions, {int(held.sum())} with the level at the ceiling: prediction check {info['prediction_check']:.1e} (limit {gj.CHECK_TOL:.0e}); saved level = the recursion"


@register
def test_jac_measure_below_the_ceiling():
    gj = _gj()
    out, info = _jac_measure("stable", "jayant", 4)
    g_ref = ref_level(shifted(out["xr"]))[0]
    setup(g_ref.max() < CEIL, "the stable model reached the ceiling")
    check(info["prediction_check"] <= gj.CHECK_TOL and rel_err(out["level"], g_ref[out["n"]]) <= 1e-12, f"prediction check {info['prediction_check']:.2e}, or the level differs")
    return f"{len(out['n'])} positions, level up to {out['level'].max():.4f}: prediction check {info['prediction_check']:.1e}"


@register
def test_jac_command_gives_a_checkpoint_from_before_the_ceiling_the_settings_ceiling():
    need(cs.FIXED["coefs"])
    wav = wav_file("jac.wav", speech_like(1200, 0.05, 1))
    out = TMP / "jac_out"
    ok_run(run_script("gru_jacobian.py", ["--model", ckpt("runaway"), "--wav", wav, "--quantizer", "jayant", "--bits", 2, "--lags", 60, "--out-dir", out]), "gru_jacobian.py")
    folder = out / Path(ckpt("runaway")).parent.name
    run = json.loads((folder / "jac_jayant2_K60_run.json").read_text())
    check(run["config"]["norm"] == {"alpha": ALPHA, "floor": FLOOR, "ceiling": CEIL}, f"config norm in the run record: {run['config']['norm']}")
    with np.load(folder / "jac_jayant2_K60.npz") as z:
        top = float(z["level"].max())
    check(top <= CEIL, f"largest saved level {top!r} is above the ceiling")
    r = run_script("gru_jacobian.py", ["--model", ckpt("stable", HALF_CEIL), "--wav", wav, "--quantizer", "jayant", "--bits", 2, "--lags", 60, "--out-dir", out])
    refused_run(r, "records a ceiling", "a checkpoint recording another ceiling")
    return f"the run record holds ceiling {CEIL!r}; largest saved level {top:.4g}; a checkpoint recording {HALF_CEIL:g} is refused"


# ====================================================================== gates_
def _gg():
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise NotRun("matplotlib is not installed (gru_gates.py needs it)") from None
    import gru_gates
    return gru_gates


def _gates_measure(kind, quantizer, bits):
    def make():
        gg = _gg()
        path = ckpt(kind)
        normalized = kind in ("stable", "runaway")
        model, config, _ = gp.load_checkpoint(path, CEIL if normalized else None)
        x = speech_like(1200, 0.05, 1)
        try:
            return gg.measure(model.double().eval(), config, x, quantizer, bits, cs.quantizer_param("gru", quantizer, bits), path, 700, 1100)
        except SystemExit as e:
            raise AssertionError(f"gru_gates.measure stopped: {e}") from None
    return cached(("gates_measure", kind, quantizer, bits), make)


@register
def test_gates_measure_passes_its_checks_where_the_ceiling_acts():
    gg = _gg()
    out, info = _gates_measure("runaway", "mulaw", 2)
    r = coded("runaway", "mulaw", 2)                             # the same signal, model and setting through the coder
    g_ref = level_of(r["trace"])[700:1100]
    setup(at_ceiling(g_ref), "the level is not at the ceiling in the stretch")
    check(info["prediction_check"] <= gg.CHECK_TOL and info["manual_step_check"] <= gg.MANUAL_TOL,
          f"prediction check {info['prediction_check']:.2e}, manual step check {info['manual_step_check']:.2e}")
    e = rel_err(out["level"], g_ref)
    check(e <= 1e-12 and out["level"].max() <= CEIL, f"the saved level differs from the recursion by {e:.2e}, or is above the ceiling")
    return f"400 samples, level at the ceiling: prediction check {info['prediction_check']:.1e}, manual step check {info['manual_step_check']:.1e}; saved level = the recursion"


@register
def test_gates_measure_below_the_ceiling_and_without_normalization():
    gg = _gg()
    out, info = _gates_measure("stable", "jayant", 4)
    g_ref = level_of(coded("stable", "jayant", 4)["trace"])[700:1100]
    check(g_ref.max() < CEIL and rel_err(out["level"], g_ref) <= 1e-12 and info["prediction_check"] <= gg.CHECK_TOL,
          f"below the ceiling: prediction check {info['prediction_check']:.2e}, or the level differs")
    plain, info_p = _gates_measure("plain", "jayant", 4)
    check(np.all(plain["level"] == 1.0) and info_p["prediction_check"] <= gg.CHECK_TOL, "model without normalization: the level is not all ones, or its check is above the limit")
    return f"normalized, level up to {out['level'].max():.4f}: check {info['prediction_check']:.1e}; model without normalization: level saved as ones, check {info_p['prediction_check']:.1e}"


@register
def test_gates_command_gives_a_checkpoint_from_before_the_ceiling_the_settings_ceiling():
    _gg()
    wav = wav_file("gates.wav", speech_like(1200, 0.05, 1))
    out = TMP / "gates_out"
    ok_run(run_script("gru_gates.py", ["--model", ckpt("runaway"), "--wav", wav, "--quantizer", "mulaw", "--bits", 2, "--qparam",
                                        cs.quantizer_param("gru", "mulaw", 2), "--start", 0.1, "--dur", 0.03, "--out-dir", out]), "gru_gates.py")
    folder = out / Path(ckpt("runaway")).parent.name
    runs = sorted(folder.glob("*_run.json"))
    check(len(runs) == 1 and len(list((folder / "figures").glob("*.png"))) == 2, f"expected one run record and two figures in {folder}")
    run = json.loads(runs[0].read_text())
    check(run["config"]["norm"] == {"alpha": ALPHA, "floor": FLOOR, "ceiling": CEIL}, f"config norm in the run record: {run['config']['norm']}")
    r = run_script("gru_gates.py", ["--model", ckpt("stable", HALF_CEIL), "--wav", wav, "--quantizer", "mulaw", "--bits", 2, "--qparam",
                                     cs.quantizer_param("gru", "mulaw", 2), "--start", 0.1, "--dur", 0.03, "--out-dir", out])
    refused_run(r, "records a ceiling", "a checkpoint recording another ceiling")
    return f"the run record holds ceiling {CEIL!r}, both figures are written; a checkpoint recording {HALF_CEIL:g} is refused"


# ====================================================================== gbl_
def _trained(recorded):
    """The checkpoint of the train_ test; recorded "none" = the same with the ceiling taken out of
    its config, as the two checkpoints trained before the change; a number = that ceiling recorded."""
    def make():
        out, _, _ = _train("norm_checkpoint", norm=True, timing=False)
        best = need(out / "best.pt")
        if recorded == "as written":
            return str(best)
        ck = torch.load(best, map_location="cpu")
        for c in (ck["config"], ck["run_info"]["config"]):
            if recorded == "none":
                del c["norm"]["ceiling"]
            else:
                c["norm"]["ceiling"] = recorded
        path = TMP / "ckpt" / f"trained_{recorded}" / "best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, path)
        return str(path)
    return cached(("trained", recorded), make)


def _gbl(tag, recorded):
    need(cs.FIXED["coefs"])                                      # gain_by_level.py compares with the fixed predictor
    out = TMP / "gbl" / tag
    r = run_script("gain_by_level.py", ["--val-dir", _dataset()["val"], "--n-files", 1, "--model", _trained(recorded),
                                         "--device", "cpu", "--jobs", 1, "--out-dir", out])
    return r, out


@register
def test_gbl_command_loads_a_checkpoint_from_before_the_ceiling():
    """gain_by_level.py header, "Changed 2026-11-28": the checkpoint is loaded with the ceiling of
    codec_settings.GRU_NORM when it is gain-normalized."""
    r, out = _gbl("before", "none")
    ok_run(r, "gain_by_level.py")
    run = json.loads((out / "_run.json").read_text())
    check(run["checkpoint_config"]["norm"] == {"alpha": ALPHA, "floor": FLOOR, "ceiling": CEIL}, f"checkpoint_config norm: {run['checkpoint_config']['norm']}")
    with open(out / "per_file.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 2 and all(np.isfinite(float(x["gain_gru_db"])) for x in rows), "per_file.csv does not hold two rows with a finite GRU gain")
    return f"a normalized checkpoint with no recorded ceiling runs; its record holds ceiling {CEIL!r}; per_file.csv has its 2 rows"


@register
def test_gbl_command_with_a_recorded_ceiling_and_with_another_one():
    r, out = _gbl("recorded", "as written")
    ok_run(r, "gain_by_level.py")
    check(json.loads((out / "_run.json").read_text())["checkpoint_config"]["norm"]["ceiling"] == CEIL, "the record does not hold the recorded ceiling")
    r2, out2 = _gbl("other", HALF_CEIL)
    refused_run(r2, "records a ceiling", "a checkpoint recording another ceiling")
    check(not out2.exists(), "an output folder was made")
    return f"a checkpoint recording {CEIL:g} runs; one recording {HALF_CEIL:g} is refused, nothing written"


# ====================================================================== settings_
@register
def test_settings_gru_norm_has_the_three_values_and_is_a_copy():
    n = cs.gru_norm()
    check(set(n) == {"alpha", "floor", "ceiling"}, f"gru_norm() keys: {sorted(n)}")
    n["ceiling"] = HALF_CEIL
    check(cs.gru_norm()["ceiling"] == CEIL and cs.GRU_NORM["ceiling"] == CEIL, "changing the copy changed the setting")
    check(cs.GRU_NORM["floor"] == cs.SEGSNR["discard_rms"], "the floor is no longer the SEGSNR discard level")
    return "alpha, floor, ceiling; gru_norm() returns a copy; the floor is still SEGSNR discard_rms"


@register
def test_settings_ceiling_is_the_value_decided():
    """Hope, 2026-11-28 10:39 (handoff 2): the ceiling is 1.0. The comment on the line says it is
    63 dB above the floor."""
    check(CEIL == 1.0, f'GRU_NORM["ceiling"] is {CEIL!r}; decided: 1.0')
    span = 20 * math.log10(CEIL / FLOOR)
    check(round(span) == 63, f"the ceiling is {span:.2f} dB above the floor; the comment says 63")
    check(FLOOR < CEIL < float("inf"), "the ceiling is not finite and above the floor")
    gp.NormStatefulGRU(HIDDEN, ZONEOUT, ALPHA, FLOOR, CEIL)      # the model accepts the three chosen values
    return f"ceiling {CEIL!r}; {span:.2f} dB above the floor {FLOOR!r}"


@register
def test_settings_full_scale_input_stays_within_the_ceiling():
    """codec_settings line "ceiling": "1.0 is the largest level a signal on this project's [-1, 1]
    scale can have". A constant at full scale for 20,000 samples: the level approaches the ceiling
    from below and the earlier formula gives the same numbers to rounding."""
    u = torch.full((1, 20000), -1.0, dtype=torch.float64)
    g = gp.norm_level(u, None, ALPHA, FLOOR, CEIL)[0]
    g_old = earlier_level(u, ALPHA, FLOOR)[0]
    d = float((g - g_old).abs().max())
    check(float(g.max()) <= CEIL and d <= 4e-16, f"largest level {float(g.max())!r}; differs from the earlier formula by {d:.2e}")
    return f"constant -1.0: largest level {float(g.max())!r}, largest difference from the earlier formula {d:.1e}"


# ====================================================================== real_ (Elle)
@register
def test_real_normalized_checkpoints_load_only_with_a_ceiling():
    said = []
    for path in REAL_NORM:
        need(path)
        recorded = gp.read_config(path)["norm"]
        if recorded.get("ceiling") is None:
            refused(ValueError, "no ceiling", lambda: gp.load_checkpoint(path))
            said.append(f"{Path(path).parent.name}: no ceiling recorded, refused without one")
        else:
            said.append(f"{Path(path).parent.name}: records ceiling {recorded['ceiling']!r}")
        model, config, _ = gp.load_checkpoint(path, CEIL)
        check(type(model) is gp.NormStatefulGRU and model.ceiling == CEIL, f"{path}: not loaded with the ceiling {CEIL!r}")
        check((config["norm"]["alpha"], config["norm"]["floor"]) == (ALPHA, FLOOR), f"{path}: trained with {config['norm']}, codec_settings has alpha {ALPHA}, floor {FLOOR}")
        check(gp.coder_spec(path, CEIL)["norm_ceiling"] == CEIL, f"{path}: coder_spec has no norm_ceiling")
    return "; ".join(said) + f"; both load with the ceiling of codec_settings ({CEIL!r})"


@register
def test_real_checkpoints_without_normalization_refuse_a_ceiling():
    for path in REAL_PLAIN:
        need(path)
        refused(ValueError, "without gain normalization", lambda: gp.load_checkpoint(path, CEIL))
        check(type(gp.load_checkpoint(path)[0]) is gp.StatefulGRU, f"{path} did not load as StatefulGRU")
        check(gp.coder_spec(path, CEIL) == {"kind": "gru", "model": path}, f"{path}: coder_spec holds a ceiling")
    return "the two models without normalization load as before and refuse a ceiling"


@register
def test_real_level_of_a_dev_clean_file_is_unchanged_bit_for_bit():
    fs, raw = wavfile.read(need(REAL_DEV_FILE))
    x = raw.astype(np.float64) / 32768.0
    said = []
    for dtype in (torch.float64, torch.float32):
        u = torch.from_numpy(shifted(x)).to(dtype)[None]         # the clean history: the model's input is x(n-1)
        g_new, p_new = gp.norm_level(u, None, ALPHA, FLOOR, CEIL)
        g_old, p_old = earlier_level(u, ALPHA, FLOOR)
        check(torch.equal(g_new, g_old) and torch.equal(p_new, p_old), f"{dtype}: the level differs from the earlier formula by up to {float((g_new - g_old).abs().max()):.2e}")
        said.append(f"{str(dtype).split('.')[-1]} largest level {float(g_new.max()):.4f}")
    return f"{Path(REAL_DEV_FILE).name}, {len(x)} samples, clean history: identical to the earlier formula ({', '.join(said)})"


COMPARED = ("n_samples", "qparam", "signal_energy", "output_energy", "error_energy", "difference_energy", "snr_db", "pred_gain_db",
            "segments", "segments_discarded", "segsnr_sum_db", "segsnr_db", "outer_fraction", "step_min", "step_max", "cond_in_range",
            "enc_dec_max_diff")


def _real_rerun():
    """The two shortest files of the Nov 27 evaluation, both normalized models, Jayant and mu-law
    at 2 and 4 bits, run again through evaluate_coder.py as a command (8 x 2 = 16 rows)."""
    def make():
        with open(need(REAL_NOV27_CSV), newline="") as f:
            old = list(csv.DictReader(f))
        models = []
        for path in REAL_NORM:
            names = sorted({r["model"] for r in old if Path(r["model"]).parent.name == Path(path).parent.name})
            if len(names) != 1:
                raise NotRun(f"{REAL_NOV27_CSV} has {len(names)} model names for {Path(path).parent.name}")
            models.append(need(names[0]))
        shortest = sorted({(int(r["n_samples"]), r["file"]) for r in old})[:2]
        files = [need(f) for _, f in shortest]
        lst = TMP / "real_files.txt"
        lst.write_text("\n".join(files) + "\n")
        out = TMP / "real" / "rerun.csv"
        r = run_script("evaluate_coder.py", ["--file-list", lst, "--out", out, "--predictor", "gru", "--model", *models,
                                              "--quantizers", "jayant", "mulaw", "--bits", 2, 4, "--jobs", 8])
        ok_run(r, "evaluate_coder.py on two dev-clean files")
        rows, _, run = _eval_outputs(out)
        key = lambda x: (x["file"], x["model"], x["bits"], x["quantizer"])  # noqa: E731
        return rows, {key(x): x for x in old}, key, run, models
    return cached("real_rerun", make)


@register
def test_real_rows_below_the_ceiling_equal_the_nov27_evaluation_exactly():
    """gru_predictor.py header: "wherever p stays below ceiling^2 the numbers are the same as before
    the change, bit for bit". Rows whose g_max is below the ceiling must equal the rows of
    results/eval/stateful_h48_four_models_100.csv character for character. Rows that reached the
    ceiling are listed and not compared: they are the ones the ceiling is meant to change."""
    rows, old, key, _, _ = _real_rerun()
    compared, reached, bad = 0, [], []
    for x in rows:
        o = old.get(key(x))
        check(o is not None, f"no row in {REAL_NOV27_CSV} for {key(x)}")
        label = f"{Path(x['model']).parent.name} {x['quantizer']} {x['bits']} {Path(x['file']).stem}"
        if float(x["g_max"]) >= CEIL:
            reached.append(f"{label} (SNR {float(o['snr_db']):.2f} dB then, {float(x['snr_db']):.2f} dB now)")
            continue
        compared += 1
        diff = [c for c in COMPARED if str(x[c]) != str(o[c])]
        if diff:
            bad.append(f"{label}: {', '.join(diff)} (error energy {o['error_energy']} then, {x['error_energy']} now)")
    check(not bad, f"{len(bad)} of {compared} rows below the ceiling differ from Nov 27: " + " | ".join(bad[:4]))
    if compared == 0:
        raise NotRun("every row reached the ceiling, so there was nothing to compare: " + "; ".join(reached))
    return (f"{compared} rows below the ceiling: {len(COMPARED)} columns each identical to Nov 27. "
            + (f"{len(reached)} rows reached the ceiling and were not compared: " + "; ".join(reached) if reached else "No row reached the ceiling."))


@register
def test_real_run_record_and_decoder_for_the_two_normalized_models():
    rows, _, _, run, models = _real_rerun()
    for m in models:
        rec = run["settings"]["checkpoints"][m]
        check(rec["norm"]["ceiling"] == CEIL, f"{m}: run record ceiling {rec['norm']['ceiling']!r}")
        check(rec["norm_ceiling_from"] in ("codec_settings.GRU_NORM", "the checkpoint"), f"{m}: norm_ceiling_from {rec['norm_ceiling_from']!r}")
    check(all(s.get("norm_ceiling") == CEIL for s in run["settings"]["predictors"]), "a specification in the run record has no norm_ceiling")
    worst = max(float(x["enc_dec_max_diff"]) for x in rows)
    top = max(float(x["g_max"]) for x in rows)
    check(worst == 0.0 and top <= CEIL, f"largest enc_dec_max_diff {worst!r}, largest g_max {top!r}")
    src = sorted({run["settings"]["checkpoints"][m]["norm_ceiling_from"] for m in models})
    return f"{len(rows)} rows: decoder = encoder exactly in every row, largest g_max {top!r}; ceiling taken from: {', '.join(src)}"


# ====================================================================== runner
def main():
    print("test_norm_ceiling.py (testing chat, 2026-11-28)")
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}, numpy {np.__version__}; repo {REPO}")
    print(f"ceiling {CEIL!r}, floor {FLOOR!r}, alpha {ALPHA!r} (read from codec_settings.GRU_NORM)")
    print("source files in scripts/src (first 12 characters of SHA-256):")
    for name, want in WRITTEN_AGAINST.items():
        have = sha12(SRC / name) if (SRC / name).is_file() else "not found"
        print(f"  {name:<20} {have}  " + ("the file these tests were written against" if have == want else f"DIFFERS from the file these tests were written against ({want})"))
    for name in NOT_SENT:
        print(f"  {name:<20} {sha12(SRC / name) if (SRC / name).is_file() else 'not found'}  (not sent to the testing chat)")
    print()
    chosen = [fn for fn in TESTS if not sys.argv[1:] or any(part in fn.__name__ for part in sys.argv[1:])]
    if sys.argv[1:]:
        print(f"only the tests whose name contains one of {sys.argv[1:]}: {len(chosen)} of {len(TESTS)}\n")
    counts = {"PASS": 0, "FAIL": 0, "ERROR": 0, "NOT RUN": 0}
    t_all = time.time()
    for fn in chosen:
        t0 = time.time()
        try:
            detail, result = fn() or "", "PASS"
        except NotRun as e:
            detail, result = str(e), "NOT RUN"
        except AssertionError as e:
            detail, result = str(e), "FAIL"
        except Exception as e:                                   # the test itself could not finish
            detail, result = f"{type(e).__name__}: {e}", "ERROR"
        counts[result] += 1
        print(f"{result:<8}{fn.__name__}  [{time.time() - t0:.1f} s (wall clock time)]: {' '.join(str(detail).split())}", flush=True)
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['ERROR']} errors, {counts['NOT RUN']} not run, of {len(chosen)}"
          f"  [{time.time() - t_all:.0f} s (wall clock time)]")
    return 0 if counts["FAIL"] == 0 and counts["ERROR"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
