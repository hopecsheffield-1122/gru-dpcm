"""Tests for scripts/src/evaluate_coder.py.

Written 2026-11-27 against the file whose SHA-256 starts 8897bba661b3 (handoff
of 2026-11-27, section 2). Updated 2026-11-28 for the file whose SHA-256 starts
60c292d29e6e (the ceiling change, handoff of 2026-11-28, section 3); what was
updated is listed below. The run prints the SHA-256 of the installed file and
says whether it is that one.

Updated 2026-11-28, four places, because the script changed and these tests
described the earlier script. No expectation about a measure was changed.
  - a_row(): the three columns norm_cond_min, norm_cond_max, g_max, empty as
    for a predictor without gain normalization.
  - job_for(): the job has a tenth value, norm (None for the LPC predictors),
    in the position run_one() reads it from.
  - test_refuse_checkpoint_not_trained_on_the_setting: the script now reads
    the checkpoint's config before loading it, so the test writes a real
    (untrained) checkpoint trained on jayant at 3 bits and runs the script as
    a command. Nothing is replaced inside the script any more.
  - the gru_ tests: for the two gain-normalized checkpoints the recorded
    specification now holds "norm_ceiling", read from codec_settings.GRU_NORM.
Added: run_one's three level cells are empty for the LPC predictors.
The tests of the ceiling itself are in test_norm_ceiling.py.

Run from ~/speech_final:
    .venv/bin/python scripts/tests/test_evaluate_coder.py 2>&1 | tee results/logs/test_evaluate_coder.log

Every test is printed by name as PASS, FAIL, ERROR or NOT RUN, then one line
of totals. NOT RUN means a file the test needs is not there (a checkpoint, the
fixed-LPC coefficients, data/wav8k/dev-clean); the line says which.

What the tests check is what the script's own header and the two handoffs
(2026-11-24 evening, 2026-11-27 morning) say it does. Each test's first line
names the sentence it checks. Nothing here is a test of the quantizers, the
predictors or dpcm_structure.py: those have their own test files.

How the other project files are used. Only the calls evaluate_coder.py itself
makes are made here, with the same arguments:
    codec_settings.quantizer_param(kind, quantizer, bits), .predictor_spec(kind),
    .segsnr_settings();  quantizers.QUANTIZERS;  gru_predictor.LOG2_STEP_LO / _HI;
    dpcm_structure.encode(x, quantizer, bits, qparam, spec, trace=trace) and
    .decode(codes, quantizer, bits, qparam, spec).
No setting is copied into this file.

Audio. Most tests use short synthetic wav files written to a temporary folder
(noise through a two-pole filter, with a quiet stretch so that some segments
fall under the SEGSNR discard level). The regression tests at the end read
data/wav8k/dev-clean. No test reads LibriSpeech's test-clean set; the refusal
tests make an empty-of-speech folder of their own that is only *named*
"test-clean".

Groups, in the order they run:
  db_...           the dB helper
  segsnr_...       segmental_snr() against hand arithmetic and a plain loop
  summary_...      write_summary() against hand arithmetic
  run_one_...      one file through the real coder, every column recomputed
  threads_...      the one-thread limits
  main_...         the script as a command (a child process), outputs, resume
  refuse_...       every refusal the header lists; nothing may be written
  gru_...          the four hidden-size-48 checkpoints of handoff section 3
  regression_...   pooled SNR as printed in handoff 2026-11-27, section 6

Not tested here, and why:
  - Ctrl-C during a run ("interrupted by the user"): it depends on timing, so
    a test of it would pass or fail by chance.
  - The draw being the same as sweep_quantizers.py's: that file was not given
    to this chat. The draw is checked against the rule on the script's line.
"""
import contextlib
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]                       # ~/speech_final: this file is scripts/tests/test_evaluate_coder.py
SRC = REPO / "scripts" / "src"
sys.path.insert(0, str(SRC))

import evaluate_coder as ec                                      # first, before numpy: the script sets the numpy thread limits when it is imported

import numpy as np
import torch
from scipy.io import wavfile

import codec_settings as cs
import gru_predictor as gp
import quantizers as q
from dpcm_structure import decode, encode

TARGET_SHA = "60c292d29e6e"                                      # evaluate_coder.py of the ceiling change, 2026-11-28
SCRIPT = SRC / "evaluate_coder.py"
FS = 8000                                                        # the project's sampling rate (handoff 2026-11-24, section 2)
BITS = (2, 3, 4, 5)                                              # the bit depths of the commands in the script's header
LPC_KINDS = ("backward", "fixed")
TIMING = ("seconds_encode", "seconds_decode")                    # the only columns that differ between two runs of the same job

# handoff 2026-11-27, section 3: checkpoint, best check, and whether it is a gain-normalized model
CHECKPOINTS = (
    ("dirty", "results/gru/pilot_stateful_dirty_h48/best.pt", 59, False),
    ("clean", "results/gru/stateful_clean_h48/best.pt", 59, False),
    ("dirty_norm", "results/gru/stateful_dirty_h48_norm_a099/best.pt", 58, True),
    ("clean_norm", "results/gru/stateful_clean_h48_norm_a099/best.pt", 59, True),
)
# handoff 2026-11-27, section 6: pooled SNR in dB as printed (two decimals), 100 dev-clean files, seed 0
REGRESSION = (
    ("fixed_jayant", "fixed", None, "jayant", {2: "12.07", 5: "25.22"}),
    ("fixed_mulaw", "fixed", None, "mulaw", {2: "6.37", 3: "11.76"}),
    ("fixed_alaw", "fixed", None, "alaw", {2: "6.50"}),
    ("gru_dirty_jayant", "gru", "results/gru/pilot_stateful_dirty_h48/best.pt", "jayant", {2: "16.48", 5: "30.30"}),
)
REGRESSION_DATA = "data/wav8k/dev-clean"                         # the --data-dir of the commands in the script's header
REGRESSION_JOBS = 20                                             # as in those commands; the number of workers does not change a result


class NotRun(Exception):
    """A file this test needs is not on this computer."""


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
_TMP = None


def work():
    """The temporary folder of this run (removed at the end)."""
    global _TMP
    if _TMP is None:
        _TMP = tempfile.TemporaryDirectory(prefix="evalcoder_")
    return Path(_TMP.name)


def fresh(name):
    """A new empty folder inside the temporary folder."""
    d = work() / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def synthetic(n, seed):
    """int16 test signal: white noise through 1 / (1 - 1.3 z^-1 + 0.6 z^-2),
    RMS about 0.05 of full scale, with the middle fifth 60 dB down (RMS about
    5e-5) so that some whole segments are under the SEGSNR discard level."""
    e = np.random.default_rng(seed).standard_normal(n)
    x = np.zeros(n)
    for i in range(n):                                           # x(i) = 1.3 x(i-1) - 0.6 x(i-2) + e(i), zero before the start
        x[i] = e[i] + (1.3 * x[i - 1] if i >= 1 else 0.0) - (0.6 * x[i - 2] if i >= 2 else 0.0)
    x *= 0.05 / np.sqrt(np.mean(x ** 2))
    x[2 * n // 5: 3 * n // 5] *= 1e-3
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)


def write_wavs(folder, lengths, first_seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, n in enumerate(lengths):
        p = folder / f"syn{first_seed + i:02d}.wav"
        wavfile.write(p, FS, synthetic(n, first_seed + i))
        paths.append(str(p))
    return paths


_FILES = None


def files3():
    """Three synthetic files; none is a whole number of segments long."""
    global _FILES
    if _FILES is None:
        _FILES = write_wavs(work() / "wav", (4000, 3333, 2500))
    return _FILES


def file_list(paths, name):
    p = work() / name
    p.write_text("\n".join(paths) + "\n")
    return str(p)


def read_x(wav):
    fs, x16 = wavfile.read(wav)
    return fs, x16.astype(np.float64) / 32768.0                  # the script's header: "x = reference (the wav, int16 / 32768)"


def need_fixed():
    coefs = Path(cs.predictor_spec("fixed")["coefs"])
    if not coefs.is_file():
        raise NotRun(f"the fixed-LPC coefficient file {coefs} is not there")


def job_for(wav, kind, quantizer, bits, tmp_dir, model="", spec=None):
    """A job tuple, built the way main() builds it."""
    if kind == "fixed":
        need_fixed()
    return (wav, bits, quantizer, cs.quantizer_param(kind, quantizer, bits), kind, model,
            cs.predictor_spec(kind) if spec is None else spec, None,   # norm: None for a predictor without gain normalization, as main() gives the LPC predictors
            cs.segsnr_settings(), str(tmp_dir))


_CODED = {}


def coded(kind, quantizer, bits):
    """One synthetic file through run_one(), and separately through encode()
    and decode() called from here. Returns (row, x, codes, y, trace)."""
    key = (kind, quantizer, bits)
    if key not in _CODED:
        wav = files3()[0]
        tmp = work() / "codes"
        tmp.mkdir(exist_ok=True)
        job = job_for(wav, kind, quantizer, bits, tmp)
        row = ec.run_one(job)
        _, x = read_x(wav)
        trace = {}
        codes = encode(x, quantizer, bits, job[3], job[6], trace=trace)
        y = decode(codes, quantizer, bits, job[3], job[6])
        _CODED[key] = (row, x, codes, y, trace)
    return _CODED[key]


def lpc_settings():
    """Both LPC predictors, every quantizer, 2 and 5 bits (fixed left out when its coefficient file is missing)."""
    kinds = [k for k in LPC_KINDS if k == "backward" or Path(cs.predictor_spec("fixed")["coefs"]).is_file()]
    return [(k, name, b) for k in kinds for name in q.QUANTIZERS for b in (2, 5)]


def same(a, b, rel=1e-9):
    """Two numbers agree: both nan, the same infinity, or within rel."""
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)


def loop_segsnr(x, y, J, discard_rms, compare_rms):
    """Scagliola 1979, Sec. 4.1.2, Eq. 5, p. 1374, written as plain loops,
    with the handoff's decisions (2026-11-24, 6a item 4): whole segments only,
    a segment left out when the reference segment's RMS is below discard_rms,
    no limits on a segment's value, no rescaling, no filter."""
    values, discarded, at_compare, zero = [], 0, 0, 0
    m = len(x) // J
    for s in range(m):
        num = den = 0.0
        for j in range(s * J, (s + 1) * J):
            num += x[j] ** 2
            den += (x[j] - y[j]) ** 2
        rms = math.sqrt(num / J)
        if rms < compare_rms:
            at_compare += 1
        if rms < discard_rms:
            discarded += 1
            continue
        if den == 0.0:
            zero += 1
            values.append(float("inf"))
        else:
            values.append(10.0 * math.log10(num / den))
    return {"segments": m, "samples_after_last_segment": len(x) - m * J, "segments_discarded": discarded,
            "segments_discarded_at_compare": at_compare, "segments_zero_error": zero,
            "segsnr_sum_db": sum(values) if values else 0.0,
            "segsnr_db": sum(values) / len(values) if values else float("nan")}


def check_segsnr(got, want, where=""):
    for k, v in want.items():
        if k in ("segsnr_sum_db", "segsnr_db"):
            assert same(got[k], v), f"{where}{k}: the script has {got[k]}, the loop has {v!r}"
        else:
            assert got[k] == v, f"{where}{k}: the script has {got[k]}, the loop has {v}"


@contextlib.contextmanager
def patched(obj, name, new):
    old = getattr(obj, name)
    setattr(obj, name, new)
    try:
        yield
    finally:
        setattr(obj, name, old)


def script(*args, cwd=None):
    """Run evaluate_coder.py as a command, from the repo root unless cwd is given."""
    return subprocess.run([sys.executable, str(SCRIPT), *[str(a) for a in args]],
                          cwd=str(cwd or REPO), capture_output=True, text=True)


def outputs(out):
    out = Path(out)
    return out, out.with_name(out.stem + "_run.json"), out.with_name(out.stem + "_summary.csv")


def read_csv(path):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or ()), list(rd)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ok(p, what="the run"):
    assert p.returncode == 0, f"{what} ended with exit status {p.returncode}: {p.stderr.strip()[-400:]}"


def refused(p, phrase, out=None):
    """The command was refused by the argument parser (exit status 2) with this phrase, and wrote nothing."""
    assert p.returncode == 2, f"exit status {p.returncode}, expected 2 (refused). Last lines: {(p.stderr or p.stdout).strip()[-300:]}"
    assert phrase in p.stderr, f"the message does not have '{phrase}': {p.stderr.strip().splitlines()[-1]}"
    if out is not None:
        made = [str(o) for o in outputs(out) if o.exists()]
        assert not made, f"refused, but these were written: {made}"


LPC_ARGS = ("--predictor", "backward", "--quantizers", "jayant", "--bits", "4", "--jobs", "2")

_FULL = None


def full_run():
    """One complete run, used by several tests: backward LPC, 3 files, jayant and mulaw, 3 and 4 bits = 12 rows."""
    global _FULL
    if _FULL is None:
        out = fresh("full") / "full.csv"
        fl = file_list(files3(), "full_list.txt")
        p = script("--file-list", fl, "--out", out, "--predictor", "backward",
                   "--quantizers", "jayant", "mulaw", "--bits", "3", "4", "--jobs", "2")
        ok(p, "the 12-row run")
        _FULL = (out, fl, p)
    return _FULL


FULL_ARGS = ("--predictor", "backward", "--quantizers", "jayant", "mulaw", "--bits", "3", "4", "--jobs", "2")


def copy_of_full(name):
    """A copy of the complete run's OUT.csv and OUT_run.json under a new --out (the run record does not hold the --out path)."""
    out, fl, _ = full_run()
    new = fresh(name) / f"{name}.csv"
    shutil.copy(out, new)
    shutil.copy(outputs(out)[1], outputs(new)[1])
    return new, fl


# ----------------------------------------------------------------------------
# db()
# ----------------------------------------------------------------------------
def test_db_is_ten_log10_of_the_ratio():
    """db(): "10 log10(num/den)"."""
    for num, den, want in ((100.0, 1.0, 20.0), (1.0, 100.0, -20.0), (2.0, 1.0, 10.0 * math.log10(2.0)), (5.0, 5.0, 0.0)):
        assert same(ec.db(num, den), want), f"db({num}, {den}) = {ec.db(num, den)}, expected {want}"


def test_db_zero_denominator():
    """db(): "inf when den is 0 and num is not, nan when both are 0"."""
    assert ec.db(1.0, 0.0) == float("inf"), f"db(1, 0) = {ec.db(1.0, 0.0)}"
    assert math.isnan(ec.db(0.0, 0.0)), f"db(0, 0) = {ec.db(0.0, 0.0)}"


# ----------------------------------------------------------------------------
# segmental_snr()
# ----------------------------------------------------------------------------
HAND = {"segment": 4, "discard_rms": 0.1, "compare_rms": 0.2}    # small numbers of this test's own, so the arithmetic can be done by hand;
                                                                 # the project's values are used in segsnr_matches_plain_loop_with_project_settings


def hand_case():
    # segment:     1 (RMS 1)      2 (RMS 2)       3 (RMS 0.01)   4 (RMS 0.15)     tail
    x = np.array([1.0] * 4 + [2.0] * 4 + [0.01] * 4 + [0.15] * 4 + [1.0, 1.0])
    y = x.copy()
    y[0:4] = 0.9                                                 # error 0.1 on signal 1:     10 log10(4 / 0.04)      = 20 dB
    y[4:8] = 1.98                                                # error 0.02 on signal 2:    10 log10(16 / 0.0016)   = 40 dB
    y[8:12] = 5.0                                                # under the discard level: left out, however large the error
    y[12:16] = 0.135                                             # error 0.015 on 0.15:       10 log10(0.09 / 0.0009) = 20 dB
    y[16:] = -3.0                                                # after the last whole segment: left out
    return x, y


def test_segsnr_hand_case():
    """Eq. 5 by hand: segments of 20, 40 and 20 dB kept, one quiet segment and a 2-sample tail left out. Mean 80 / 3 dB."""
    x, y = hand_case()
    r = ec.segmental_snr(x, y, HAND)
    assert r["segments"] == 4 and r["samples_after_last_segment"] == 2, f"segments {r['segments']}, tail {r['samples_after_last_segment']}; expected 4 and 2"
    assert r["segments_discarded"] == 1, f"segments_discarded {r['segments_discarded']}, expected 1"
    assert r["segments_discarded_at_compare"] == 2, f"segments_discarded_at_compare {r['segments_discarded_at_compare']}, expected 2 (RMS 0.01 and 0.15 are below 0.2)"
    assert r["segments_zero_error"] == 0
    assert same(r["segsnr_sum_db"], 80.0, 1e-9), f"segsnr_sum_db {r['segsnr_sum_db']}, expected 80"
    assert same(r["segsnr_db"], 80.0 / 3.0, 1e-9), f"segsnr_db {r['segsnr_db']}, expected {80 / 3}"


def test_segsnr_matches_plain_loop_with_project_settings():
    """segmental_snr() with codec_settings.segsnr_settings() equals Eq. 5 written as loops, on a signal with quiet segments."""
    S = cs.segsnr_settings()
    x = synthetic(5000, 11).astype(np.float64) / 32768.0
    y = x + 0.003 * np.random.default_rng(12).standard_normal(len(x))
    want = loop_segsnr(x, y, S["segment"], S["discard_rms"], S["compare_rms"])
    assert 0 < want["segments_discarded"] < want["segments"], "the test signal should have some segments left out and some kept"
    check_segsnr(ec.segmental_snr(x, y, S), want)


def test_segsnr_settings_are_the_handoffs():
    """Handoff 2026-11-24, 6a item 4: 128-sample segments, discard below RMS 7.07e-4, the count at 1.00e-3 alongside."""
    S = cs.segsnr_settings()
    assert S["segment"] == 128, f"segment is {S['segment']}"
    assert math.isclose(S["discard_rms"], 7.07e-4, rel_tol=1e-3), f"discard_rms is {S['discard_rms']!r}"
    assert math.isclose(S["compare_rms"], 1.00e-3, rel_tol=1e-3), f"compare_rms is {S['compare_rms']!r}"


def test_segsnr_tail_is_left_out():
    """Header: "the samples after the last whole segment are left out". Changing the output there changes nothing."""
    S = cs.segsnr_settings()
    J = S["segment"]
    x = synthetic(3 * J + 50, 13).astype(np.float64) / 32768.0
    y = x + 0.002 * np.random.default_rng(14).standard_normal(len(x))
    a = ec.segmental_snr(x, y, S)
    y2 = y.copy()
    y2[3 * J:] += 0.5
    b = ec.segmental_snr(x, y2, S)
    assert a["samples_after_last_segment"] == 50, f"samples_after_last_segment is {a['samples_after_last_segment']}, expected 50"
    assert a == b, "a change of the output after the last whole segment changed the result"


def test_segsnr_discard_threshold_is_on_the_reference_rms():
    """A reference segment just under discard_rms is left out, one just over is kept; the output's level plays no part."""
    S = cs.segsnr_settings()
    J = S["segment"]
    sign = np.where(np.arange(J) % 2 == 0, 1.0, -1.0)
    for factor, discarded in ((0.999, 1), (1.001, 0)):
        x = np.concatenate([0.1 * sign, factor * S["discard_rms"] * sign])
        y = np.concatenate([0.09 * sign, 0.3 * sign])            # second segment: a loud output on a quiet reference
        r = ec.segmental_snr(x, y, S)
        assert r["segments_discarded"] == discarded, f"reference RMS at {factor} x discard_rms: segments_discarded is {r['segments_discarded']}, expected {discarded}"


def test_segsnr_compare_threshold_only_counts():
    """Header: segments_discarded_at_compare is "not used for segsnr_db". A segment between the two levels is kept and counted."""
    S = cs.segsnr_settings()
    J = S["segment"]
    sign = np.where(np.arange(J) % 2 == 0, 1.0, -1.0)
    mid = math.sqrt(S["discard_rms"] * S["compare_rms"])         # between the two thresholds
    x = np.concatenate([0.1 * sign, mid * sign])
    y = np.concatenate([0.09 * sign, 0.5 * mid * sign])          # 20 dB, and 10 log10(1 / 0.25) = 6.02 dB
    r = ec.segmental_snr(x, y, S)
    assert r["segments_discarded"] == 0 and r["segments_discarded_at_compare"] == 1, \
        f"discarded {r['segments_discarded']}, at compare {r['segments_discarded_at_compare']}; expected 0 and 1"
    assert same(r["segsnr_db"], (20.0 + 10.0 * math.log10(4.0)) / 2.0, 1e-9), f"segsnr_db is {r['segsnr_db']}"


def test_segsnr_has_no_limits_and_no_rescaling():
    """Handoff 6a item 4: "Limits on a segment's value: none", "Rescaling of the output: none".
    Segments of -30 dB and +60 dB count as -30 and +60 (no -10 / 35 dB limits); an output at half level is 6.02 dB, not rescaled."""
    S = cs.segsnr_settings()
    J = S["segment"]
    sign = np.where(np.arange(J) % 2 == 0, 1.0, -1.0)
    x = np.concatenate([0.1 * sign, 0.1 * sign, 0.1 * sign])
    y = np.concatenate([0.1 * sign * (1 + 10 ** 1.5), 0.1 * sign * (1 - 1e-3), 0.05 * sign])   # -30 dB, +60 dB, +6.02 dB
    r = ec.segmental_snr(x, y, S)
    want = (-30.0 + 60.0 + 10.0 * math.log10(4.0)) / 3.0
    assert same(r["segsnr_db"], want, 1e-7), f"segsnr_db is {r['segsnr_db']}, expected {want}"


def test_segsnr_has_no_mean_removal():
    """Header: "Energies are plain sums of squares, no mean removal". A constant offset in the output is error."""
    S = cs.segsnr_settings()
    J = S["segment"]
    sign = np.where(np.arange(J) % 2 == 0, 1.0, -1.0)
    x = 0.1 * sign
    r = ec.segmental_snr(x, x + 0.01, S)                         # error 0.01 on RMS 0.1: 20 dB
    assert same(r["segsnr_db"], 20.0, 1e-9), f"segsnr_db is {r['segsnr_db']}, expected 20"


def test_segsnr_zero_error_segment_is_counted_and_infinite():
    """Header: segments kept whose error energy is exactly 0: "Their value is +infinity and so is segsnr_db ... counted and reported, not altered"."""
    S = cs.segsnr_settings()
    J = S["segment"]
    sign = np.where(np.arange(J) % 2 == 0, 1.0, -1.0)
    x = np.concatenate([0.1 * sign, 0.1 * sign])
    y = np.concatenate([0.09 * sign, 0.1 * sign])
    r = ec.segmental_snr(x, y, S)
    assert r["segments_zero_error"] == 1, f"segments_zero_error is {r['segments_zero_error']}"
    assert float(r["segsnr_db"]) == float("inf") and float(r["segsnr_sum_db"]) == float("inf"), f"segsnr_db {r['segsnr_db']}, sum {r['segsnr_sum_db']}"


def test_segsnr_no_segment_kept_is_nan():
    """Header: "files with no segment kept (shorter than one segment, or every segment too quiet; their segsnr_db is nan)"."""
    S = cs.segsnr_settings()
    J = S["segment"]
    short = 0.1 * np.ones(J - 1)
    r = ec.segmental_snr(short, 0.9 * short, S)
    assert r["segments"] == 0 and r["samples_after_last_segment"] == J - 1, f"short file: segments {r['segments']}, tail {r['samples_after_last_segment']}"
    assert math.isnan(float(r["segsnr_db"])) and float(r["segsnr_sum_db"]) == 0.0, f"short file: segsnr_db {r['segsnr_db']}, sum {r['segsnr_sum_db']}"
    quiet = 0.5 * S["discard_rms"] * np.ones(2 * J)
    r = ec.segmental_snr(quiet, 0.9 * quiet, S)
    assert r["segments"] == 2 and r["segments_discarded"] == 2, f"quiet file: segments {r['segments']}, discarded {r['segments_discarded']}"
    assert math.isnan(float(r["segsnr_db"])), f"quiet file: segsnr_db {r['segsnr_db']}"


# ----------------------------------------------------------------------------
# write_summary()
# ----------------------------------------------------------------------------
def a_row(file, bits=4, quantizer="jayant", kind="backward", model="", sig=1.0, err=1.0, dif=1.0,
          segments=0, discarded=0, seg_sum=0.0, at_compare=0, zero=0, tail=0, outer=0.0, cond=True, diff=0.0):
    """A per-file row with the types run_one() returns."""
    kept = segments - discarded
    row = {"file": file, "n_samples": 1000, "fs": FS, "predictor": kind, "model": model, "bits": bits,
           "quantizer": quantizer, "qparam": "1.0",
           "signal_energy": repr(float(sig)), "output_energy": repr(float(sig)), "error_energy": repr(float(err)),
           "difference_energy": repr(float(dif)), "snr_db": repr(ec.db(sig, err)), "pred_gain_db": repr(ec.db(sig, dif)),
           "segments": segments, "samples_after_last_segment": tail, "segments_discarded": discarded,
           "segments_discarded_at_compare": at_compare, "segments_zero_error": zero,
           "segsnr_sum_db": repr(float(seg_sum)), "segsnr_db": repr(seg_sum / kept if kept else float("nan")),
           "outer_fraction": repr(float(outer)), "step_min": repr(0.01), "step_max": repr(0.1), "cond_in_range": cond,
           "norm_cond_min": "", "norm_cond_max": "", "g_max": "",   # empty: no gain normalization (evaluate_coder.py header)
           "enc_dec_max_diff": repr(float(diff)), "seconds_encode": "0.100", "seconds_decode": "0.200"}
    assert tuple(row) == ec.ROW_FIELDS, "the test's row does not have the script's columns"
    return row


def summarize(rows, n_files, models=("",), quantizers=("jayant",), records=None, name="summary.csv"):
    path = work() / name
    return ec.write_summary(rows, path, n_files, list(models), list(quantizers), records or {}), path


def hand_rows():
    return [a_row("a.wav", sig=100.0, err=1.0, dif=10.0, segments=10, discarded=2, seg_sum=160.0, at_compare=3, tail=5, outer=0.1),   # 20 dB; SEGSNR 20
            a_row("b.wav", sig=300.0, err=300.0, dif=60.0, segments=5, discarded=0, seg_sum=50.0, tail=7, outer=0.3),                 # 0 dB;  SEGSNR 10
            a_row("c.wav", sig=1.0, err=10.0, dif=1.0, segments=0, tail=9, outer=0.2)]                                                # -10 dB; no segment


def test_summary_snr_columns_by_hand():
    """Header: pooled_snr_db is "total signal energy over total error energy across the files"; mean_snr_db, min_snr_db, files_below_0db "over the per-file SNR values"."""
    (s,), _ = summarize(hand_rows(), 3)
    assert same(s["pooled_snr_db"], 10.0 * math.log10(401.0 / 311.0)), f"pooled_snr_db {s['pooled_snr_db']}"
    assert same(s["mean_snr_db"], 10.0 / 3.0), f"mean_snr_db {s['mean_snr_db']}, expected (20 + 0 - 10) / 3"
    assert same(s["min_snr_db"], -10.0), f"min_snr_db {s['min_snr_db']}"
    assert s["files_below_0db"] == 1, f"files_below_0db {s['files_below_0db']}, expected 1 (a file at exactly 0 dB is not below)"
    assert s["files_without_snr"] == 0
    assert same(s["pooled_pred_gain_db"], 10.0 * math.log10(401.0 / 71.0)), f"pooled_pred_gain_db {s['pooled_pred_gain_db']}"
    assert s["n_files"] == 3 and s["complete"] is True


def test_summary_segsnr_columns_by_hand():
    """Header: mean_segsnr_db is the "plain mean of the per-file segsnr_db", a file with no segment kept left out and counted;
    pooled_segsnr_db is the "mean over all kept segments of all files"."""
    (s,), _ = summarize(hand_rows(), 3)
    assert same(s["mean_segsnr_db"], 15.0), f"mean_segsnr_db {s['mean_segsnr_db']}, expected (20 + 10) / 2"
    assert s["files_without_segsnr"] == 1, f"files_without_segsnr {s['files_without_segsnr']}"
    assert same(s["pooled_segsnr_db"], 210.0 / 13.0), f"pooled_segsnr_db {s['pooled_segsnr_db']}, expected 210 / 13"
    assert (s["segments"], s["segments_discarded"], s["segments_discarded_at_compare"], s["samples_after_last_segment"]) == (15, 2, 3, 21), \
        f"segment totals {s['segments']}, {s['segments_discarded']}, {s['segments_discarded_at_compare']}, {s['samples_after_last_segment']}; expected 15, 2, 3, 21"
    assert same(s["mean_outer_fraction"], 0.2), f"mean_outer_fraction {s['mean_outer_fraction']}"
    assert same(s["seconds_encode"], 0.3) and same(s["seconds_decode"], 0.6)


def test_summary_file_without_snr_is_left_out_and_counted():
    """Header: files_without_snr: "files whose signal and error energy are both 0 (their SNR is nan); left out of mean_snr_db and min_snr_db"."""
    rows = hand_rows() + [a_row("d.wav", sig=0.0, err=0.0, dif=0.0)]
    (s,), _ = summarize(rows, 4)
    assert s["files_without_snr"] == 1, f"files_without_snr {s['files_without_snr']}"
    assert same(s["mean_snr_db"], 10.0 / 3.0) and same(s["min_snr_db"], -10.0), f"mean {s['mean_snr_db']}, min {s['min_snr_db']}: the file without SNR was not left out"
    assert same(s["pooled_snr_db"], 10.0 * math.log10(401.0 / 311.0)) and s["n_files"] == 4


def test_summary_no_segment_at_all_is_nan():
    """pooled_segsnr_db and mean_segsnr_db are nan when no file has a segment kept."""
    (s,), _ = summarize([a_row("a.wav"), a_row("b.wav", segments=3, discarded=3)], 2)
    assert math.isnan(s["pooled_segsnr_db"]) and math.isnan(s["mean_segsnr_db"]), f"pooled {s['pooled_segsnr_db']}, mean {s['mean_segsnr_db']}"
    assert s["files_without_segsnr"] == 2


def test_summary_one_row_per_setting_in_the_given_order():
    """Header: OUT_summary.csv has "one row per (predictor, model, quantizer, bits)". Order: models as given to --model, quantizers as given, bits rising."""
    models, quants = ["b.pt", "a.pt"], ["mulaw", "jayant"]
    rows = [a_row(f, bits=b, quantizer=n, kind="gru", model=m)
            for b in (5, 2) for n in ("jayant", "mulaw") for m in ("a.pt", "b.pt") for f in ("x.wav", "y.wav")]
    out, _ = summarize(rows, 2, models, quants)
    got = [(s["model"], s["quantizer"], s["bits"]) for s in out]
    want = [(m, n, b) for m in models for n in quants for b in (2, 5)]
    assert got == want, f"order is {got}"
    assert all(s["n_files"] == 2 and s["complete"] for s in out)


def test_summary_complete_flag():
    """The "complete" column is False for a setting with fewer rows than files (an interrupted run)."""
    rows = [a_row("a.wav", bits=3), a_row("b.wav", bits=3), a_row("a.wav", bits=4)]
    out, _ = summarize(rows, 2)
    flags = {s["bits"]: (s["n_files"], s["complete"]) for s in out}
    assert flags == {3: (2, True), 4: (1, False)}, f"(n_files, complete) per bits: {flags}"


def test_summary_rows_read_back_and_new_rows_are_one_group():
    """A continued run mixes rows read back from OUT.csv (all text) with new rows (numbers). They must land in the same summary row."""
    rows = hand_rows()
    path = work() / "mixed_rows.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ec.ROW_FIELDS)
        w.writeheader()
        w.writerows(rows[:2])
    _, old = read_csv(path)
    out, _ = summarize(old + rows[2:], 3)
    assert len(out) == 1, f"{len(out)} summary rows, expected 1"
    s = out[0]
    assert s["n_files"] == 3 and s["complete"] and s["cond_in_range"] is True, f"n_files {s['n_files']}, complete {s['complete']}, cond_in_range {s['cond_in_range']}"
    assert same(s["pooled_snr_db"], 10.0 * math.log10(401.0 / 311.0))


def test_summary_cond_in_range_and_max_diff():
    """cond_in_range is True only if it is True for every file; enc_dec_max_diff is the largest over the files."""
    rows = [a_row("a.wav", diff=0.0), a_row("b.wav", cond=False, diff=0.25), a_row("c.wav", diff=0.125)]
    (s,), _ = summarize(rows, 3)
    assert s["cond_in_range"] is False, f"cond_in_range {s['cond_in_range']}"
    assert s["enc_dec_max_diff"] == 0.25, f"enc_dec_max_diff {s['enc_dec_max_diff']}"


def test_summary_checkpoint_columns_and_file():
    """The summary carries each checkpoint's variant, history, hidden size and best check, and the file on disk holds the returned rows."""
    records = {"m.pt": {"variant": "stateful", "history": "dirty", "hidden": 48, "best_check": 59}}
    rows = [a_row("a.wav", kind="gru", model="m.pt"), a_row("b.wav", kind="gru", model="m.pt")]
    out, path = summarize(rows, 2, ["m.pt"], ["jayant"], records, "summary_ckpt.csv")
    s = out[0]
    assert (s["variant"], s["history"], s["hidden"], s["best_check"]) == ("stateful", "dirty", 48, 59), f"{s['variant']}, {s['history']}, {s['hidden']}, {s['best_check']}"
    fields, on_disk = read_csv(path)
    assert fields == list(s.keys()) and len(on_disk) == 1, f"the file has {len(on_disk)} rows and columns {fields}"
    assert on_disk[0]["model"] == "m.pt" and on_disk[0]["hidden"] == "48" and on_disk[0]["n_files"] == "2"


# ----------------------------------------------------------------------------
# run_one(): one file through the real coder
# ----------------------------------------------------------------------------
def test_run_one_columns_are_the_csv_columns():
    """Header: "one row per (file, predictor, model, bits, quantizer)". The row has exactly ROW_FIELDS and names its file and setting."""
    wav = files3()[0]
    fs, x = read_x(wav)
    for kind, name, bits in lpc_settings():
        row = coded(kind, name, bits)[0]
        where = f"{kind}, {name}, {bits} bits: "
        assert set(row) == set(ec.ROW_FIELDS), where + f"columns differ: {set(row) ^ set(ec.ROW_FIELDS)}"
        assert (row["file"], row["n_samples"], row["fs"]) == (wav, len(x), fs), where + f"file, n_samples, fs are {row['file']}, {row['n_samples']}, {row['fs']}"
        assert (row["predictor"], row["model"], row["bits"], row["quantizer"]) == (kind, "", bits, name), where + "predictor, model, bits or quantizer is wrong"
        want = json.loads(json.dumps(cs.quantizer_param(kind, name, bits)))
        assert json.loads(row["qparam"]) == want, where + f"qparam is {row['qparam']}, codec_settings has {want}"
        level = (row["norm_cond_min"], row["norm_cond_max"], row["g_max"])
        assert level == ("", "", ""), where + f"the three level cells are {level}; expected empty for a predictor without gain normalization"


def test_run_one_energies_and_snr():
    """Header: signal_energy, output_energy, error_energy are "sum x^2, sum y^2, sum (x - y)^2"; snr_db is 10 log10(sum x^2 / sum (x - y)^2)
    (Scagliola 1979, Eq. 4), with y the decoder's output in float."""
    for kind, name, bits in lpc_settings():
        row, x, _, y, _ = coded(kind, name, bits)
        where = f"{kind}, {name}, {bits} bits: "
        sig, out, err = math.fsum(x * x), math.fsum(y * y), math.fsum((x - y) ** 2)
        assert same(row["signal_energy"], sig), where + f"signal_energy {row['signal_energy']}, expected {sig!r}"
        assert same(row["output_energy"], out), where + f"output_energy {row['output_energy']}, expected {out!r}"
        assert same(row["error_energy"], err), where + f"error_energy {row['error_energy']}, expected {err!r}"
        assert same(row["snr_db"], 10.0 * math.log10(sig / err)), where + f"snr_db {row['snr_db']}, expected {10 * math.log10(sig / err)!r}"


def test_run_one_prediction_gain():
    """Header: pred_gain_db is 10 log10(sum x^2 / sum d^2), d the encoder's difference signal (Ogunfunmi & Narasimha Ch5, Eq. 5.20)."""
    for kind, name, bits in lpc_settings():
        row, x, _, _, trace = coded(kind, name, bits)
        where = f"{kind}, {name}, {bits} bits: "
        dif = math.fsum(np.asarray(trace["d"], dtype=np.float64) ** 2)
        assert same(row["difference_energy"], dif), where + f"difference_energy {row['difference_energy']}, expected {dif!r}"
        want = 10.0 * math.log10(math.fsum(x * x) / dif)
        assert same(row["pred_gain_db"], want), where + f"pred_gain_db {row['pred_gain_db']}, expected {want!r}"


def test_run_one_segsnr_columns():
    """The seven SEGSNR columns of a row equal Eq. 5 written as loops on (reference, decoder output), with codec_settings' SEGSNR settings."""
    S = cs.segsnr_settings()
    for kind, name, bits in lpc_settings():
        row, x, _, y, _ = coded(kind, name, bits)
        want = loop_segsnr(x, y, S["segment"], S["discard_rms"], S["compare_rms"])
        check_segsnr(row, want, f"{kind}, {name}, {bits} bits: ")
    assert want["segments_discarded"] > 0 and want["samples_after_last_segment"] > 0, "the test file should have quiet segments and a tail"


def test_run_one_cosine_can_be_recovered():
    """Handoff 2026-11-24, 6a item 5: from the three energies the waveform cosine is (E_x + E_y - E_xy) / (2 sqrt(E_x E_y)), "No rerun is needed"."""
    for kind, name, bits in lpc_settings():
        row, x, _, y, _ = coded(kind, name, bits)
        ex, ey, exy = float(row["signal_energy"]), float(row["output_energy"]), float(row["error_energy"])
        from_row = (ex + ey - exy) / (2.0 * math.sqrt(ex * ey))
        direct = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
        assert math.isclose(from_row, direct, rel_tol=1e-9, abs_tol=1e-9), f"{kind}, {name}, {bits} bits: {from_row!r} from the row, {direct!r} from the signals"


def test_run_one_code_and_step_columns():
    """outer_fraction is the share of codes at the lowest or highest level; step_min / step_max are the smallest and largest step of the encoder;
    cond_in_range says whether log2 of both is inside gru_predictor's range."""
    for kind, name, bits in lpc_settings():
        row, _, codes, _, trace = coded(kind, name, bits)
        where = f"{kind}, {name}, {bits} bits: "
        codes = np.asarray(codes)
        outer = sum(1 for c in codes.tolist() if c == 0 or c == 2 ** bits - 1) / len(codes)
        assert same(row["outer_fraction"], outer), where + f"outer_fraction {row['outer_fraction']}, expected {outer!r}"
        lo, hi = float(np.min(trace["step"])), float(np.max(trace["step"]))
        assert same(row["step_min"], lo) and same(row["step_max"], hi), where + f"step_min, step_max {row['step_min']}, {row['step_max']}; expected {lo!r}, {hi!r}"
        inside = gp.LOG2_STEP_LO <= math.log2(lo) and math.log2(hi) <= gp.LOG2_STEP_HI
        assert row["cond_in_range"] is inside, where + f"cond_in_range {row['cond_in_range']}, expected {inside}"


def test_run_one_enc_dec_max_diff_column():
    """Header: enc_dec_max_diff is the "largest |encoder's local reconstruction - decoder output|"."""
    for kind, name, bits in lpc_settings():
        row, _, _, y, trace = coded(kind, name, bits)
        want = float(np.max(np.abs(np.asarray(trace["xr_local"]) - y)))
        assert same(row["enc_dec_max_diff"], want), f"{kind}, {name}, {bits} bits: enc_dec_max_diff {row['enc_dec_max_diff']}, expected {want!r}"


def test_run_one_decoder_reproduces_the_encoder_exactly():
    """Header: enc_dec_max_diff is "a check of our own that the separate decoder reproduces the encoder's reconstruction".
    For both LPC predictors, every quantizer, 2 and 5 bits, it is exactly 0."""
    bad = [f"{kind} {name} {bits} bits: {coded(kind, name, bits)[0]['enc_dec_max_diff']}"
           for kind, name, bits in lpc_settings() if float(coded(kind, name, bits)[0]["enc_dec_max_diff"]) != 0.0]
    assert not bad, "not exactly 0 for: " + "; ".join(bad)


def test_run_one_decoder_gets_what_was_read_from_the_code_file():
    """Header: "The decoder gets the code file and nothing else". decode() is called with the codes and the header read back from the file."""
    seen = {}
    real_read, real_decode = ec.read_codes, ec.decode

    def spy_read(path):
        seen["file_was_there"] = Path(path).is_file()
        seen["read"] = real_read(path)
        return seen["read"]

    def spy_decode(*a, **k):
        seen["decode"] = (a, k)
        return real_decode(*a, **k)

    tmp = fresh("spy")
    with patched(ec, "read_codes", spy_read), patched(ec, "decode", spy_decode):
        ec.run_one(job_for(files3()[1], "backward", "jayant", 4, tmp))
    assert seen.get("file_was_there"), "read_codes was not given a file that exists"
    codes_back, h = seen["read"]
    a, k = seen["decode"]
    assert not k and len(a) == 5, f"decode() was called with {len(a)} positional and {len(k)} keyword arguments"
    assert a[0] is codes_back, "the codes given to decode() are not the array read from the code file"
    for i, key in enumerate(("quantizer", "bits", "qparam", "predictor"), 1):
        assert a[i] is h[key], f"decode()'s {key} is not the one read from the code file's header"


def test_run_one_removes_its_code_file():
    """The code file is a temporary file next to --out; it is removed after the row is made, and also when the decoder stops with an error."""
    tmp = fresh("removal")
    ec.run_one(job_for(files3()[1], "backward", "jayant", 4, tmp))
    assert list(tmp.iterdir()) == [], f"left behind after a normal run: {[p.name for p in tmp.iterdir()]}"

    def broken(*a, **k):
        raise RuntimeError("decoder stopped (made by the test)")

    with patched(ec, "decode", broken):
        try:
            ec.run_one(job_for(files3()[1], "backward", "jayant", 4, tmp))
        except RuntimeError:
            pass
        else:
            raise AssertionError("the decoder's error did not come through run_one()")
    assert list(tmp.iterdir()) == [], f"left behind after a decoder error: {[p.name for p in tmp.iterdir()]}"


def test_run_one_refuses_a_wav_that_is_not_16_bit_mono():
    """run_one(): "expected 16-bit mono". A 32-bit float wav and a two-channel wav each stop with a ValueError naming the file."""
    folder = fresh("formats")
    x16 = synthetic(1000, 21)
    cases = {"float32": (x16 / 32768.0).astype(np.float32), "stereo": np.stack([x16, x16], axis=1)}
    for label, data in cases.items():
        p = folder / f"{label}.wav"
        wavfile.write(p, FS, data)
        try:
            ec.run_one(job_for(str(p), "backward", "jayant", 4, folder))
        except ValueError as e:
            assert "expected 16-bit mono" in str(e) and str(p) in str(e), f"{label}: the message is '{e}'"
        else:
            raise AssertionError(f"{label}: accepted")
    assert sorted(p.name for p in folder.iterdir()) == ["float32.wav", "stereo.wav"], "a code file was left behind"


# ----------------------------------------------------------------------------
# thread limits
# ----------------------------------------------------------------------------
def test_threads_numpy_limits_are_set_on_import():
    """Header, change of 2026-11-25: "the thread limit on numpy". Importing the script sets the three variables to 1."""
    got = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    assert all(v == "1" for v in got.values()), f"{got}"


def test_threads_worker_start_up_sets_pytorch_to_one():
    """Header: "Each worker process holds PyTorch to one thread". one_thread() is the workers' start-up function."""
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        ec.one_thread()
        assert torch.get_num_threads() == 1, f"PyTorch threads after one_thread(): {torch.get_num_threads()}"
    finally:
        torch.set_num_threads(before)


# ----------------------------------------------------------------------------
# main(): the script as a command
# ----------------------------------------------------------------------------
def test_main_complete_run_writes_the_three_outputs():
    """Header, "Outputs": OUT.csv with one row per (file, predictor, model, bits, quantizer), OUT_summary.csv with one row per setting, OUT_run.json."""
    out, fl, p = full_run()
    out_csv, run_json, summary_csv = outputs(out)
    fields, rows = read_csv(out_csv)
    assert tuple(fields) == ec.ROW_FIELDS, "OUT.csv does not have the script's columns"
    keys = sorted(ec.row_key(r) for r in rows)
    want = sorted((f, "backward", "", b, n) for f in files3() for n in ("jayant", "mulaw") for b in (3, 4))
    assert keys == want, f"OUT.csv has {len(rows)} rows ({len(set(keys))} different); expected the 12 of 3 files x 2 quantizers x 2 bit depths"
    _, summary = read_csv(summary_csv)
    got = [(s["quantizer"], s["bits"], s["n_files"], s["complete"]) for s in summary]
    assert got == [(n, str(b), "3", "True") for n in ("jayant", "mulaw") for b in (3, 4)], f"summary rows: {got}"
    run = json.loads(run_json.read_text())
    assert run["reason_ended"] == "completed" and run["rows_written"] == 12, f"reason_ended {run['reason_ended']}, rows_written {run.get('rows_written')}"
    assert run["started_utc"] and run["ended_utc"] and run["started_utc"] <= run["ended_utc"], "start or end time missing"
    assert run["n_files"] == 3 and run["jobs"] == 2 and run["file_list"] == fl and run["data_dir"] is None and run["seed"] is None
    assert "evaluate_coder.py" in run["command"] and "--file-list" in run["command"], f"command is '{run['command']}'"
    assert "completed. 12/12 rows" in p.stdout, "the printed result does not say 'completed. 12/12 rows'"


def test_main_run_record_holds_the_settings_read():
    """Header: OUT_run.json holds the "settings read from codec_settings.py ... file list ... SHA-256 of the source files"."""
    out, _, _ = full_run()
    s = json.loads(outputs(out)[1].read_text())["settings"]
    rt = lambda v: json.loads(json.dumps(v))
    assert s["predictor"] == "backward" and s["predictors"] == [rt(cs.predictor_spec("backward"))], f"predictor record: {s['predictors']}"
    want = [[n, b, rt(cs.quantizer_param("backward", n, b))] for n in ("jayant", "mulaw") for b in (3, 4)]
    assert s["settings"] == want, f"settings record: {s['settings']}"
    assert s["segsnr"] == rt(cs.segsnr_settings()), f"segsnr record: {s['segsnr']}"
    assert s["files"] == files3() and s["checkpoints"] == {}
    want = {name: sha(SRC / name) for name in ec.SOURCES}
    assert s["source_sha256"] == want, "source_sha256 is not the SHA-256 of the files in scripts/src"
    assert "evaluate_coder.py" in want and "codec_settings.py" in want and "dpcm_structure.py" in want


def test_main_rows_equal_run_one_called_here():
    """A row written by a worker process equals the row run_one() returns in this process, in every column but the two timings."""
    out, _, _ = full_run()
    _, rows = read_csv(outputs(out)[0])
    tmp = fresh("rows_here")
    for r in rows:
        here = ec.run_one(job_for(r["file"], "backward", r["quantizer"], int(r["bits"]), tmp))
        diff = [k for k in ec.ROW_FIELDS if k not in TIMING and str(here[k]) != r[k]]
        assert not diff, f"{Path(r['file']).name}, {r['quantizer']}, {r['bits']} bits: differs in {diff}"


def test_main_summary_equals_sums_over_the_rows():
    """The pooled and mean columns of OUT_summary.csv, recomputed here from OUT.csv."""
    out, _, _ = full_run()
    _, rows = read_csv(outputs(out)[0])
    _, summary = read_csv(outputs(out)[2])
    for s in summary:
        rs = [r for r in rows if r["quantizer"] == s["quantizer"] and r["bits"] == s["bits"]]
        where = f"{s['quantizer']}, {s['bits']} bits: "
        total = lambda col: math.fsum(float(r[col]) for r in rs)
        assert same(s["pooled_snr_db"], 10.0 * math.log10(total("signal_energy") / total("error_energy"))), where + "pooled_snr_db"
        assert same(s["pooled_pred_gain_db"], 10.0 * math.log10(total("signal_energy") / total("difference_energy"))), where + "pooled_pred_gain_db"
        assert same(s["mean_snr_db"], total("snr_db") / len(rs)), where + "mean_snr_db"
        assert same(s["mean_segsnr_db"], total("segsnr_db") / len(rs)), where + "mean_segsnr_db"
        kept = sum(int(r["segments"]) - int(r["segments_discarded"]) for r in rs)
        assert same(s["pooled_segsnr_db"], total("segsnr_sum_db") / kept), where + "pooled_segsnr_db"
        assert int(s["segments_discarded"]) == sum(int(r["segments_discarded"]) for r in rs) > 0, where + "segments_discarded"


def test_main_data_dir_draw():
    """--data-dir: the folder is searched recursively, and the files are those at the sorted indices drawn by
    numpy.random.default_rng(seed).choice(number found, size=n, replace=False) from the sorted list (the rule on the script's line)."""
    folder = fresh("pool")
    write_wavs(folder / "spk1" / "ch1", (600, 700, 800), 30)
    write_wavs(folder / "spk2", (600, 700, 800, 900), 40)
    out = fresh("draw") / "draw.csv"
    ok(script("--data-dir", folder, "--n-files", 3, "--seed", 5, "--out", out, *LPC_ARGS))
    run = json.loads(outputs(out)[1].read_text())
    found = sorted(str(p) for p in folder.rglob("*.wav"))
    assert len(found) == 7
    pick = np.random.default_rng(5).choice(7, size=3, replace=False)
    want = [found[i] for i in sorted(pick)]
    assert run["settings"]["files"] == want, f"drew {[Path(f).name for f in run['settings']['files']]}, expected {[Path(f).name for f in want]}"
    assert run["seed"] == 5 and run["n_files"] == 3 and run["data_dir"] == str(folder)
    _, rows = read_csv(outputs(out)[0])
    assert sorted(r["file"] for r in rows) == want, "OUT.csv does not hold exactly the drawn files"


def test_main_fixed_predictor_runs():
    """--predictor fixed: the spec, coefficient file included, is codec_settings.predictor_spec("fixed")."""
    need_fixed()
    out = fresh("fixed") / "fixed.csv"
    ok(script("--file-list", file_list(files3()[:2], "fixed_list.txt"), "--out", out,
              "--predictor", "fixed", "--quantizers", "jayant", "--bits", "4", "--jobs", "2"))
    run = json.loads(outputs(out)[1].read_text())
    assert run["settings"]["predictors"] == [json.loads(json.dumps(cs.predictor_spec("fixed")))], f"{run['settings']['predictors']}"
    _, rows = read_csv(outputs(out)[0])
    assert len(rows) == 2 and all(r["predictor"] == "fixed" and r["model"] == "" for r in rows)


def test_main_resume_continues_an_interrupted_run():
    """Header: "Re-running with the same --out continues an interrupted run". With 5 of 12 rows on disk, the other 7 are added,
    the 5 are not touched, and the summary equals that of the run that was never interrupted."""
    out, fl = copy_of_full("resume")
    out_csv, run_json, summary_csv = outputs(out)
    lines = out_csv.read_bytes().splitlines(keepends=True)
    assert len(lines) == 13
    kept = b"".join(lines[:6])                                   # the header and 5 rows
    out_csv.write_bytes(kept)
    before = json.loads(run_json.read_text())
    p = script("--file-list", fl, "--out", out, *FULL_ARGS)
    ok(p, "the continued run")
    assert "5 already in" in p.stdout and "7 to do" in p.stdout, f"the first printed line is: {p.stdout.splitlines()[0] if p.stdout else ''}"
    assert out_csv.read_bytes().startswith(kept), "the 5 rows that were on disk were changed"
    _, rows = read_csv(out_csv)
    assert len(rows) == 12 and len({ec.row_key(r) for r in rows}) == 12, f"{len(rows)} rows, {len({ec.row_key(r) for r in rows})} different"
    after = json.loads(run_json.read_text())
    assert len(after.get("resumed_utc", [])) == 1 and after["started_utc"] == before["started_utc"], "resumed_utc or started_utc is wrong"
    assert after["reason_ended"] == "completed" and after["rows_written"] == 12
    drop = lambda rs: [{k: v for k, v in r.items() if k not in TIMING} for r in rs]
    assert drop(read_csv(summary_csv)[1]) == drop(read_csv(outputs(full_run()[0])[2])[1]), "the summary differs from the uninterrupted run's"


def test_main_resume_of_a_finished_run_adds_nothing():
    """Re-running a finished run with the same command does no job and leaves OUT.csv as it is."""
    out, fl = copy_of_full("again")
    before = outputs(out)[0].read_bytes()
    p = script("--file-list", fl, "--out", out, *FULL_ARGS)
    ok(p)
    assert "12 already in" in p.stdout and "0 to do" in p.stdout, f"the first printed line is: {p.stdout.splitlines()[0] if p.stdout else ''}"
    assert outputs(out)[0].read_bytes() == before, "OUT.csv was changed"


def test_main_worker_error_is_recorded():
    """main(): an error in a worker is "recorded, then re-raised". A two-channel wav passes the checks before the run and stops run_one()."""
    folder = fresh("werr")
    bad = folder / "stereo.wav"
    x16 = synthetic(1000, 22)
    wavfile.write(bad, FS, np.stack([x16, x16], axis=1))
    out = folder / "werr.csv"
    p = script("--file-list", file_list([str(bad)], "werr_list.txt"), "--out", out, *LPC_ARGS)
    assert p.returncode not in (0, 2), f"exit status {p.returncode}; expected the error to end the run"
    run = json.loads(outputs(out)[1].read_text())
    assert str(run["reason_ended"]).startswith("error: ValueError") and "expected 16-bit mono" in run["reason_ended"], f"reason_ended is '{run['reason_ended']}'"
    assert run["ended_utc"], "ended_utc is missing"
    assert read_csv(outputs(out)[0])[1] == [], "OUT.csv has rows"


# ----------------------------------------------------------------------------
# refusals: exit status 2, the stated message, nothing written
# ----------------------------------------------------------------------------
def _good_list():
    return file_list(files3(), "good_list.txt")


def refusal(name, phrase, args, doc):
    """A test that one command is refused. args(folder) returns the arguments after --out."""
    def test():
        folder = fresh("refuse_" + name)
        out = folder / "o.csv"
        refused(script("--out", out, *args(folder)), phrase, out)
    test.__name__ = "test_refuse_" + name
    test.__doc__ = doc
    return test


def _pool(folder, n=3):
    write_wavs(folder / "pool", (600,) * n, 50)
    return folder / "pool"


def _empty_wav(folder):
    p = folder / "empty.wav"
    wavfile.write(p, FS, np.zeros(0, dtype=np.int16))
    return file_list(files3()[:1] + [str(p)], "empty_list.txt")


def _not_a_wav(folder):
    p = folder / "notes.wav"
    p.write_text("this is not audio\n")
    return file_list(files3()[:1] + [str(p)], "notwav_list.txt")


def _named_test_clean(folder, n=2):
    """A folder that is only named test-clean, holding synthetic files. Not LibriSpeech."""
    d = folder / "test-clean"
    write_wavs(d, (600,) * n, 60)
    return d


def _link(folder, target, name):
    link = folder / name
    os.symlink(target, link)
    return link


REFUSALS = [
    refusal("n_files_below_1", "--n-files must be at least 1",
            lambda d: ("--data-dir", _pool(d), "--n-files", 0, "--seed", 0, *LPC_ARGS),
            'Header: "--n-files below 1" is refused.'),
    refusal("n_files_above_found", "fewer than --n-files",
            lambda d: ("--data-dir", _pool(d), "--n-files", 4, "--seed", 0, *LPC_ARGS),
            "--data-dir with fewer wav files than --n-files asks for."),
    refusal("data_dir_without_n_files", "--data-dir needs --n-files and --seed",
            lambda d: ("--data-dir", _pool(d), "--seed", 0, *LPC_ARGS),
            "--data-dir 'needs --n-files and --seed': --n-files missing."),
    refusal("data_dir_without_seed", "--data-dir needs --n-files and --seed",
            lambda d: ("--data-dir", _pool(d), "--n-files", 2, *LPC_ARGS),
            "--data-dir 'needs --n-files and --seed': --seed missing."),
    refusal("file_list_with_n_files", "do not pass --n-files or --seed",
            lambda d: ("--file-list", _good_list(), "--n-files", 2, *LPC_ARGS),
            "--file-list is 'used exactly as given': --n-files with it is refused."),
    refusal("file_list_with_duplicates", "the file list has duplicates",
            lambda d: ("--file-list", file_list(files3() + files3()[:1], "dup_list.txt"), *LPC_ARGS),
            "A file listed twice would be counted twice in every pooled figure."),
    refusal("file_list_empty", "the file list is empty",
            lambda d: ("--file-list", file_list([], "none_list.txt"), *LPC_ARGS),
            "A file list with no lines."),
    refusal("file_list_missing_file", "file(s) not found",
            lambda d: ("--file-list", file_list(files3() + [str(d / "gone.wav")], "gone_list.txt"), *LPC_ARGS),
            "A listed file that is not on disk."),
    refusal("empty_wav", "the file has no samples",
            lambda d: ("--file-list", _empty_wav(d), *LPC_ARGS),
            'Header: "A wav file with no samples is refused before any job starts".'),
    refusal("file_that_is_not_a_wav", "cannot be read as a wav file",
            lambda d: ("--file-list", _not_a_wav(d), *LPC_ARGS),
            "A listed file that is not a wav file is refused before any job starts."),
    refusal("test_clean_data_dir", "is for the final evaluation only",
            lambda d: ("--data-dir", _named_test_clean(d), "--n-files", 1, "--seed", 0, *LPC_ARGS),
            'Header: "Any path containing "test-clean" is refused": --data-dir.'),
    refusal("test_clean_data_dir_through_a_link", "is for the final evaluation only",
            lambda d: ("--data-dir", _link(d, _named_test_clean(d), "linked"), "--n-files", 1, "--seed", 0, *LPC_ARGS),
            'Header: "also after links are resolved": --data-dir is a link to a folder named test-clean.'),
    refusal("test_clean_file_list_name", "is for the final evaluation only",
            lambda d: ("--file-list", file_list(files3(), "test-clean_list.txt"), *LPC_ARGS),
            "test-clean in the path of the --file-list file itself."),
    refusal("test_clean_in_file_list", "the file list holds test-clean files",
            lambda d: ("--file-list", file_list(files3() + [str(p) for p in sorted(_named_test_clean(d).glob("*.wav"))], "mixed_list.txt"), *LPC_ARGS),
            "A test-clean path among the lines of the file list."),
    refusal("test_clean_in_file_list_through_a_link", "the file list holds test-clean files",
            lambda d: ("--file-list", file_list([str(_link(d, sorted(_named_test_clean(d).glob("*.wav"))[0], "innocent.wav"))], "linked_list.txt"), *LPC_ARGS),
            'Header, change of 2026-11-25: "the resolved test-clean check on --file-list": a listed file is a link into test-clean.'),
    refusal("test_clean_model", "is for the final evaluation only",
            lambda d: ("--file-list", _good_list(), "--predictor", "gru", "--model", d / "test-clean" / "best.pt",
                       "--quantizers", "jayant", "--bits", "4", "--jobs", "2"),
            "test-clean in a --model path."),
    refusal("jobs_below_1", "--jobs must be at least 1",
            lambda d: ("--file-list", _good_list(), "--predictor", "backward", "--quantizers", "jayant", "--bits", "4", "--jobs", "0"),
            "--jobs 0."),
    refusal("bits_listed_twice", "a value is listed twice",
            lambda d: ("--file-list", _good_list(), "--predictor", "backward", "--quantizers", "jayant", "--bits", "4", "4", "--jobs", "2"),
            "A bit depth given twice would write every row twice."),
    refusal("quantizer_listed_twice", "a value is listed twice",
            lambda d: ("--file-list", _good_list(), "--predictor", "backward", "--quantizers", "jayant", "jayant", "--bits", "4", "--jobs", "2"),
            "A quantizer given twice would write every row twice."),
    refusal("model_with_an_lpc_predictor", "--model is for --predictor gru only",
            lambda d: ("--file-list", _good_list(), "--model", d / "best.pt", *LPC_ARGS),
            "--model with --predictor backward."),
    refusal("gru_without_model", "--predictor gru needs --model",
            lambda d: ("--file-list", _good_list(), "--predictor", "gru", "--quantizers", "jayant", "--bits", "4", "--jobs", "2"),
            'Header: "The GRU checkpoint is always a parameter": --predictor gru with no --model.'),
    refusal("gru_model_not_found", "file not found",
            lambda d: ("--file-list", _good_list(), "--predictor", "gru", "--model", d / "best.pt", "--quantizers", "jayant", "--bits", "4", "--jobs", "2"),
            "A --model path with no file."),
    refusal("gru_model_listed_twice", "a checkpoint is listed twice",
            lambda d: ("--file-list", _good_list(), "--predictor", "gru", "--model", d / "best.pt", d / "best.pt", "--quantizers", "jayant", "--bits", "4", "--jobs", "2"),
            "The same checkpoint given twice."),
]


def test_refuse_out_under_test_clean():
    """test-clean in the --out path."""
    folder = fresh("refuse_out_tc")
    out = folder / "test-clean" / "o.csv"
    refused(script("--file-list", _good_list(), "--out", out, *LPC_ARGS), "is for the final evaluation only")
    assert not (folder / "test-clean").exists(), "the test-clean output folder was made"


def test_refuse_out_that_is_not_csv():
    """--out "must end in .csv" (the other two output names are built from it)."""
    folder = fresh("refuse_out_ext")
    refused(script("--file-list", _good_list(), "--out", folder / "o.txt", *LPC_ARGS), "--out must end in .csv")
    assert list(folder.iterdir()) == [], f"written: {[p.name for p in folder.iterdir()]}"


def test_refuse_setting_without_a_value_in_codec_settings():
    """Header: "A setting that codec_settings.quantizer_param has no value for is refused before anything runs".
    codec_settings is asked here which of a few settings it has no value for; the script must refuse each of those."""
    tried = [("backward", "jayant", 6), ("fixed", "uniform", 6)] + [("gru", name, 3) for name in q.QUANTIZERS]
    without = []
    for kind, name, bits in tried:
        try:
            cs.quantizer_param(kind, name, bits)
        except Exception:
            without.append((kind, name, bits))
    if not without:
        raise NotRun("codec_settings.quantizer_param has a value for every setting tried: " + ", ".join(f"{k} {n} {b} bits" for k, n, b in tried))
    for kind, name, bits in without:
        folder = fresh("refuse_noval")
        out = folder / "o.csv"
        p = script("--file-list", _good_list(), "--out", out, "--predictor", kind, "--quantizers", name, "--bits", bits, "--jobs", "2")
        refused(p, f"{kind}, {name}, {bits} bits:", out)
    return "codec_settings has no value for, and the script refused: " + "; ".join(f"{k} {n} {b} bits" for k, n, b in without)


def test_refuse_checkpoint_not_trained_on_the_setting():
    """Header: "A GRU checkpoint is also refused for a (quantizer, bits) it was not trained on".
    A real, untrained checkpoint whose record says it was trained on jayant at 3 bits only; jayant at 4 bits is asked for."""
    folder = fresh("refuse_untrained")
    ckpt = folder / "best.pt"
    config = {"variant": "stateful", "hidden": cs.GRU_HIDDEN_GRID[0], "zoneout": cs.GRU_TRAIN["zoneout"]}   # values read from codec_settings; the model is never run
    gp.save_checkpoint(ckpt, gp.build_model(config), config, {"settings": [["jayant", 3]], "history": "dirty", "best": {"check": 1}})
    out = folder / "o.csv"
    p = script("--file-list", _good_list(), "--out", out, "--predictor", "gru", "--model", ckpt,
               "--quantizers", "jayant", "--bits", "4", "--jobs", "2")
    refused(p, "was not trained on jayant at 4 bits", out)
    ok(script("--file-list", file_list(files3()[2:], "trained_list.txt"), "--out", out, "--predictor", "gru", "--model", ckpt,
              "--quantizers", "jayant", "--bits", "3", "--jobs", "2"), "the same checkpoint at the setting it was trained on")


def test_refuse_fixed_predictor_outside_the_repo_root():
    """main(): the fixed predictor's coefficient file "not found; run from the repo root". The command is started from another folder."""
    coefs = cs.predictor_spec("fixed")["coefs"]
    if Path(coefs).is_absolute():
        raise NotRun(f"the coefficient path {coefs} is absolute, so the starting folder does not matter")
    folder = fresh("refuse_cwd")
    out = folder / "o.csv"
    p = script("--file-list", _good_list(), "--out", out, "--predictor", "fixed", "--quantizers", "jayant", "--bits", "4", "--jobs", "2", cwd=folder)
    refused(p, "not found; run from the repo root", out)


def resume_refusal(name, phrase, change, doc):
    """A test that a finished run is not continued after `change`. change(out, file list) returns the --file-list to use."""
    def test():
        out, fl = copy_of_full("resume_" + name)
        fl = change(out, fl) or fl
        out_csv, run_json, summary_csv = outputs(out)
        before = (out_csv.read_bytes() if out_csv.exists() else None, run_json.read_bytes() if run_json.exists() else None)
        args = ("--predictor", "backward", "--quantizers", "jayant", "mulaw", "--bits", "3", "5", "--jobs", "2") if name == "other_bits" else FULL_ARGS
        refused(script("--file-list", fl, "--out", out, *args), phrase)
        after = (out_csv.read_bytes() if out_csv.exists() else None, run_json.read_bytes() if run_json.exists() else None)
        assert after == before, "OUT.csv or OUT_run.json was changed by the refused command"
        assert not summary_csv.exists(), "a summary was written"
    test.__name__ = "test_refuse_resume_" + name
    test.__doc__ = doc
    return test


def _change_source_hash(out, fl):
    run_json = outputs(out)[1]
    run = json.loads(run_json.read_text())
    run["settings"]["source_sha256"]["dpcm_structure.py"] = "0" * 64   # as if dpcm_structure.py had been another version when the run started
    run_json.write_text(json.dumps(run, indent=1))


def _change_header(out, fl):
    out_csv = outputs(out)[0]
    text = out_csv.read_text()
    assert text.count(",snr_db,") == 1
    out_csv.write_text(text.replace(",snr_db,", ",snr,", 1))


RESUME_REFUSALS = [
    resume_refusal("other_bits", "was made with different settings (settings)", lambda out, fl: None,
                   'Header: "It refuses to continue if the settings in OUT_run.json differ from the command line": --bits 3 5 on a run made with 3 4.'),
    resume_refusal("other_files", "was made with different settings (files)", lambda out, fl: file_list(files3()[:2], "two_list.txt"),
                   "The same --out with a different file list."),
    resume_refusal("other_source_version", "was made with different settings (source_sha256)", _change_source_hash,
                   "The run record's SHA-256 of a source file is not that of the file now in scripts/src."),
    resume_refusal("csv_without_run_record", "only one of", lambda out, fl: outputs(out)[1].unlink(),
                   "OUT.csv is there and OUT_run.json is not."),
    resume_refusal("run_record_without_csv", "only one of", lambda out, fl: outputs(out)[0].unlink(),
                   "OUT_run.json is there and OUT.csv is not."),
    resume_refusal("csv_with_other_columns", "has different columns from this version of the script", _change_header,
                   "OUT.csv was written with other columns."),
]


# ----------------------------------------------------------------------------
# the four hidden-size-48 checkpoints (handoff 2026-11-27, section 3)
# ----------------------------------------------------------------------------
def make_gru_test(label, ckpt, best_check, normalized):
    def test():
        if not (REPO / ckpt).is_file():
            raise NotRun(f"{ckpt} is not there")
        out = fresh("gru_" + label) / "gru.csv"
        p = script("--file-list", file_list(files3()[1:], "gru_list.txt"), "--out", out,
                   "--predictor", "gru", "--model", ckpt, "--quantizers", "jayant", "--bits", "4", "--jobs", "2")
        ok(p)
        run = json.loads(outputs(out)[1].read_text())
        want_spec = {"kind": "gru", "model": ckpt}
        if normalized:
            want_spec["norm_ceiling"] = cs.gru_norm()["ceiling"]   # evaluate_coder.py header: read from codec_settings.GRU_NORM for a gain-normalized checkpoint
        assert run["settings"]["predictors"] == [want_spec], f"predictor record: {run['settings']['predictors']}, expected {[want_spec]}"
        rec = run["settings"]["checkpoints"][ckpt]
        assert rec["sha256"] == sha(REPO / ckpt), "the recorded SHA-256 is not the checkpoint file's"
        assert rec["hidden"] == 48, f"hidden is {rec['hidden']}"
        assert rec["best_check"] == best_check, f"best_check is {rec['best_check']}, the handoff has {best_check}"
        if not normalized:
            assert rec["variant"] == "stateful", f"variant is {rec['variant']}"
        assert set(run["checkpoint_records"][ckpt]) == {"config", "best"}, "checkpoint_records does not hold the config and the best check"
        _, rows = read_csv(outputs(out)[0])
        assert len(rows) == 2 and all(r["predictor"] == "gru" and r["model"] == ckpt for r in rows), "rows do not name the checkpoint"
        bad = [f"{Path(r['file']).name}: {r['enc_dec_max_diff']}" for r in rows if float(r["enc_dec_max_diff"]) != 0.0]
        assert not bad, "decoder output differs from the encoder's reconstruction: " + "; ".join(bad)
        _, summary = read_csv(outputs(out)[2])
        assert len(summary) == 1 and summary[0]["hidden"] == "48" and summary[0]["best_check"] == str(best_check) and summary[0]["complete"] == "True"
        return "pooled SNR on the two synthetic files %.2f dB, cond_in_range %s" % (float(summary[0]["pooled_snr_db"]), summary[0]["cond_in_range"])
    test.__name__ = f"test_gru_{label}_checkpoint_runs_and_is_recorded"
    test.__doc__ = (f"{ckpt}: the checkpoint path is the --model parameter, its SHA-256, hidden size and best check are recorded "
                    "(handoff 2026-11-24, 6a item 6), and the decoder reproduces the encoder exactly (handoff 2026-11-27, section 5, promise 6).")
    return test


# ----------------------------------------------------------------------------
# regression: pooled SNR as printed in handoff 2026-11-27, section 6
# ----------------------------------------------------------------------------
def make_regression(label, predictor, model, quantizer, expected):
    def test():
        if not (REPO / REGRESSION_DATA).is_dir():
            raise NotRun(f"{REGRESSION_DATA} is not there")
        if model is not None and not (REPO / model).is_file():
            raise NotRun(f"{model} is not there")
        if predictor == "fixed":
            need_fixed()
        out = fresh("regression_" + label) / "r.csv"
        ok(script("--data-dir", REGRESSION_DATA, "--n-files", 100, "--seed", 0, "--out", out, "--predictor", predictor,
                  *(("--model", model) if model else ()), "--quantizers", quantizer, "--bits", *sorted(expected), "--jobs", REGRESSION_JOBS))
        _, summary = read_csv(outputs(out)[2])
        got = {int(s["bits"]): "%.2f" % float(s["pooled_snr_db"]) for s in summary}
        assert all(s["n_files"] == "100" and s["complete"] == "True" for s in summary), "not all 100 files are in the summary"
        assert got == expected, f"pooled SNR by bits: {got}; the handoff has {expected}"
        return "pooled SNR by bits: " + ", ".join(f"{b}: {v} dB" for b, v in sorted(got.items()))
    test.__name__ = f"test_regression_{label}"
    test.__doc__ = f"Handoff 2026-11-27, section 6: pooled SNR of {predictor} with {quantizer} on the 100 dev-clean files (seed 0), as printed there: {expected}."
    return test


TESTS = [
    test_db_is_ten_log10_of_the_ratio, test_db_zero_denominator,
    test_segsnr_hand_case, test_segsnr_matches_plain_loop_with_project_settings, test_segsnr_settings_are_the_handoffs,
    test_segsnr_tail_is_left_out, test_segsnr_discard_threshold_is_on_the_reference_rms, test_segsnr_compare_threshold_only_counts,
    test_segsnr_has_no_limits_and_no_rescaling, test_segsnr_has_no_mean_removal,
    test_segsnr_zero_error_segment_is_counted_and_infinite, test_segsnr_no_segment_kept_is_nan,
    test_summary_snr_columns_by_hand, test_summary_segsnr_columns_by_hand, test_summary_file_without_snr_is_left_out_and_counted,
    test_summary_no_segment_at_all_is_nan, test_summary_one_row_per_setting_in_the_given_order, test_summary_complete_flag,
    test_summary_rows_read_back_and_new_rows_are_one_group, test_summary_cond_in_range_and_max_diff, test_summary_checkpoint_columns_and_file,
    test_run_one_columns_are_the_csv_columns, test_run_one_energies_and_snr, test_run_one_prediction_gain, test_run_one_segsnr_columns,
    test_run_one_cosine_can_be_recovered, test_run_one_code_and_step_columns, test_run_one_enc_dec_max_diff_column,
    test_run_one_decoder_reproduces_the_encoder_exactly, test_run_one_decoder_gets_what_was_read_from_the_code_file,
    test_run_one_removes_its_code_file, test_run_one_refuses_a_wav_that_is_not_16_bit_mono,
    test_threads_numpy_limits_are_set_on_import, test_threads_worker_start_up_sets_pytorch_to_one,
    test_main_complete_run_writes_the_three_outputs, test_main_run_record_holds_the_settings_read, test_main_rows_equal_run_one_called_here,
    test_main_summary_equals_sums_over_the_rows, test_main_data_dir_draw, test_main_fixed_predictor_runs,
    test_main_resume_continues_an_interrupted_run, test_main_resume_of_a_finished_run_adds_nothing, test_main_worker_error_is_recorded,
] + REFUSALS + [
    test_refuse_out_under_test_clean, test_refuse_out_that_is_not_csv, test_refuse_setting_without_a_value_in_codec_settings,
    test_refuse_checkpoint_not_trained_on_the_setting, test_refuse_fixed_predictor_outside_the_repo_root,
] + RESUME_REFUSALS + [make_gru_test(*c) for c in CHECKPOINTS] + [make_regression(*r) for r in REGRESSION]


if __name__ == "__main__":
    os.chdir(REPO)                                               # the fixed predictor's coefficient path and the checkpoint paths are from the repo root
    assert len({t.__name__ for t in TESTS}) == len(TESTS), "two tests have the same name"
    got = sha(SCRIPT)[:12]
    print(f"repo root: {REPO}")
    print(f"evaluate_coder.py: SHA-256 starts {got} "
          f"({'the file these tests were updated for on 2026-11-28' if got == TARGET_SHA else f'DIFFERENT from the file these tests were updated for on 2026-11-28, which is {TARGET_SHA}'})")
    print("; ".join(f"{name}: {sha(SRC / name)[:12]}" for name in ec.SOURCES if name != "evaluate_coder.py"))
    print(f"python {sys.version.split()[0]}; numpy {np.__version__}; torch {torch.__version__}; temporary folder {work()}")
    passed = failed = not_run = 0
    for t in TESTS:
        t0 = time.time()
        note = ""
        try:
            note = t() or ""
            passed += 1
            result, why = "PASS   ", f": {note}" if note else ""
        except NotRun as e:
            not_run += 1
            result, why = "NOT RUN", f": {e}"
        except AssertionError as e:
            failed += 1
            result, why = "FAIL   ", f": {e}"
        except SystemExit as e:                                  # the script refused something inside a test that did not expect it
            failed += 1
            result, why = "FAIL   ", f": the script stopped with: {e.code}"
        except Exception as e:                                   # an error is reported, not hidden
            failed += 1
            result, why = "ERROR  ", f": {type(e).__name__}: {e}"
        print(f"{result} {t.__name__}  [{time.time() - t0:.1f} s (wall clock time)]{why}", flush=True)
    _TMP.cleanup()
    print(f"{passed} passed, {failed} failed, {not_run} not run, of {len(TESTS)}")
    sys.exit(1 if failed or not_run else 0)
