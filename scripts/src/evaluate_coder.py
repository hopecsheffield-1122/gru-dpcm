"""Run the coder over a file set and measure the decoder's output.

One predictor kind per run:
  --predictor backward        the backward LPC of codec_settings.BACKWARD
  --predictor fixed           the fixed LPC of codec_settings.FIXED
  --predictor gru --model CHECKPOINT [CHECKPOINT ...]
                              one GRU per checkpoint (best.pt from train_gru.py)
The GRU checkpoint is always a parameter (Hope, 2026-11-24): this script builds
{"kind": "gru", "model": <path>} for dpcm_structure.make_predictor. No
checkpoint path is kept in codec_settings.py. Every other setting is read from
codec_settings.py: the LPC predictor specs, V or the Jayant table of each
(predictor, quantizer, bits), the SEGSNR settings, and the ceiling of the
level of a gain-normalized GRU (GRU_NORM). None is copied here.
For a gain-normalized checkpoint the specification also holds
"norm_ceiling", read from codec_settings.GRU_NORM; there is no command-line
argument for it. It is written to OUT_run.json with the specification, so a
run is not continued with another ceiling. A checkpoint that records a
different ceiling is refused.

Use for the hidden-size comparison (handoff 2026-11-24, 6a item 2): give the
ten pilot checkpoints to --model. The script reports the measures; it does not
pick a hidden size.

For every (predictor or checkpoint) x quantizer x bits x file:
    wav -> encode() -> code file (.npz) -> read back -> decode() -> measure
The decoder gets the code file and nothing else, as in sweep_quantizers.py.
A setting that codec_settings.quantizer_param has no value for is refused
before anything runs. A GRU checkpoint is also refused for a (quantizer, bits)
it was not trained on.

Measures, per file and setting. x = reference (the wav, int16 / 32768),
y = the decoder's output in float, before the 16-bit rounding of a written wav.
Energies are plain sums of squares, no mean removal.
  signal_energy, output_energy, error_energy
        sum x^2, sum y^2, sum (x - y)^2. The three energies of handoff 6a
        item 5: with them the waveform cosine can be recovered without a rerun.
  snr_db        10 log10( sum x^2 / sum (x - y)^2 ).
                Scagliola 1979, Sec. 4.1.1, Eq. 4, p. 1374.
  pred_gain_db  10 log10( sum x^2 / sum d^2 ), d = the encoder's difference
                signal. Ogunfunmi & Narasimha Ch5, G = var(x) / var(d), used in
                Eq. 5.20, p. 115; same quantity as sweep_quantizers.py.
  segsnr_db     Scagliola 1979, Sec. 4.1.2, Eq. 5, p. 1374: the mean, over the
                segments kept, of 10 log10( sum x^2 / sum (x - y)^2 ) taken
                over each segment. Segment length, the discard threshold and
                our departures from Scagliola (no filter; the samples after
                the last whole segment are left out) are in
                codec_settings.SEGSNR, with the source on each line.
  segments                       whole segments in the file
  samples_after_last_segment     samples left out at the end of the file
  segments_discarded             segments left out as too quiet (discard_rms)
  segments_discarded_at_compare  segments the other threshold reading
                                 (compare_rms) would leave out; not used for
                                 segsnr_db (Hope, 2026-11-24 22:19)
  segments_zero_error            segments kept whose error energy is exactly 0.
                                 Their value is +infinity and so is segsnr_db.
                                 No source says what to do with them; they are
                                 counted and reported, not altered.
  segsnr_sum_db                  sum of the kept segments' dB values, so a mean
                                 over all segments of a file set can be formed
  outer_fraction, step_min, step_max, cond_in_range   as in sweep_quantizers.py;
                the log2(step) range is read from gru_predictor. cond_in_range
                tests the RAW step. For a gain-normalized model that is not
                the value the model is fed (it is fed the step relative to the
                level); the column is kept as it is so that it stays
                comparable with every earlier CSV (Hope, 2026-11-28 10:55).
  norm_cond_min, norm_cond_max, g_max   gain-normalized GRU only; empty cells
                for every other predictor, because the level does not exist
                there (Hope, 2026-11-28 11:24 and 11:27).
                g_max: the largest level g(n) in the file. A value equal to
                the ceiling means the file reached it.
                norm_cond_min, norm_cond_max: the smallest and largest value
                in the file of the step entry of the conditioning as the
                model is fed it, (log2(step / g) - LO) / (HI - LO), with LO
                and HI the range of gru_predictor. 0..1 is the range the entry
                has without normalization. Two numbers instead of a True /
                False: g(0) is the floor in every file, so for mulaw, alaw and
                uniform (constant step) the largest value is the one at the
                first sample and is above 1 in every file, and a test against
                0..1 would read False on every row.
                The level is recomputed from the encoder's reconstruction
                with gru_predictor.norm_level, the function the model uses.
  enc_dec_max_diff  largest |encoder's local reconstruction - decoder output|.
                Not a measure from a source: a check of our own that the
                separate decoder reproduces the encoder's reconstruction.
  seconds_encode, seconds_decode   (wall clock time) of the two calls in the
                worker process, for planning later runs.

Outputs (OUT is the --out path without its extension):
  OUT.csv           one row per (file, predictor, model, bits, quantizer)
  OUT_summary.csv   one row per (predictor, model, quantizer, bits)
  OUT_run.json      command line, settings read from codec_settings.py, the
                    record of each checkpoint, file list, seed, SHA-256 of the
                    source files, start and end time, reason the run ended
  In the summary:
  pooled_snr_db, pooled_pred_gain_db   total signal energy over total error
                    (difference) energy across the files
  mean_snr_db, min_snr_db, files_below_0db   over the per-file SNR values
  files_without_snr     files whose signal and error energy are both 0 (their
                    SNR is nan); left out of mean_snr_db and min_snr_db
  mean_segsnr_db    plain mean of the per-file segsnr_db
  files_without_segsnr  files with no segment kept (shorter than one segment,
                    or every segment too quiet; their segsnr_db is nan); left
                    out of mean_segsnr_db (Hope, 2026-11-25; not from a source)
  pooled_segsnr_db  mean over all kept segments of all files
        Scagliola's Eq. 5 is per utterance. How to combine utterances is not
        from Scagliola; both ways are written and neither is chosen here.

Each worker process holds PyTorch to one thread (the handoff's coder timings
are for one thread; without this the workers compete for the cores).

Any path containing "test-clean" is refused, also after links are resolved,
unless --final-evaluation is given: that set is for the final evaluation only.
The flag is written to OUT_run.json as final_evaluation, and a run is not
continued with a different value of it. A wav file with no samples is refused
before any job starts, and so is --n-files below 1.
Changed 2026-11-25 (Hope's go, 12:43) after a review of the file: the two
files_without_* columns, the refusals above, the resolved test-clean check on
--file-list, and the thread limit on numpy. The per-file columns are unchanged.
Changed 2026-11-27 (Hope's go, 10:12): the --final-evaluation flag and its
final_evaluation entry in OUT_run.json; and the sentence above on settings
without a value no longer names the GRU with mulaw, alaw or uniform (out of
date). No measure, column or summary is changed.
Changed 2026-11-28 (Hope's go, 11:27): the ceiling of a gain-normalized
checkpoint (above), and the three columns norm_cond_min, norm_cond_max, g_max
in OUT.csv and OUT_summary.csv. No earlier column is changed. A CSV written
before this change has other columns, so it is not continued: use a new --out.
Re-running with the same --out continues an interrupted run. It refuses to
continue if the settings in OUT_run.json differ from the command line.

Commands (from ~/speech_final; the results/eval/... names are suggestions).
Hidden-size comparison, the Jayant settings, the 100 dev-clean files of the
LPC sweeps (same draw: --n-files 100 --seed 0):
  python3 scripts/src/evaluate_coder.py --data-dir data/wav8k/dev-clean --n-files 100 --seed 0 --out results/eval/pilot_hidden_jayant_100.csv --predictor gru --model results/gru/pilot_windowed_dirty_h16/best.pt results/gru/pilot_windowed_dirty_h32/best.pt results/gru/pilot_windowed_dirty_h48/best.pt results/gru/pilot_windowed_dirty_h64/best.pt results/gru/pilot_windowed_dirty_h80/best.pt results/gru/pilot_stateful_dirty_h16/best.pt results/gru/pilot_stateful_dirty_h32/best.pt results/gru/pilot_stateful_dirty_h48/best.pt results/gru/pilot_stateful_dirty_h64/best.pt results/gru/pilot_stateful_dirty_h80/best.pt --quantizers jayant --bits 2 3 4 5 --jobs 20
The fixed LPC on the same files, all four quantizers:
  python3 scripts/src/evaluate_coder.py --data-dir data/wav8k/dev-clean --n-files 100 --seed 0 --out results/eval/fixed_100.csv --predictor fixed --quantizers mulaw alaw uniform jayant --bits 2 3 4 5 --jobs 20
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                                         # one numpy thread per worker; must be set before numpy is imported
                                                                 # (same lines as fit_fixed_lpc.py and make_gru_dataset.py)
import argparse
import csv
import hashlib
import json
import sys
import tempfile
import time
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

import codec_settings as cs
import gru_predictor as gp
import quantizers as q
from dpcm_structure import decode, encode, read_codes, write_codes

SOURCES = ("evaluate_coder.py", "dpcm_structure.py", "quantizers.py", "lpc_predictor.py",
           "gru_predictor.py", "codec_settings.py")
REFUSED = "test-clean"                                           # handoff rule: not touched until the final evaluation; refused unless --final-evaluation is given
ROW_FIELDS = ("file", "n_samples", "fs", "predictor", "model", "bits", "quantizer", "qparam",
              "signal_energy", "output_energy", "error_energy", "difference_energy", "snr_db", "pred_gain_db",
              "segments", "samples_after_last_segment", "segments_discarded", "segments_discarded_at_compare",
              "segments_zero_error", "segsnr_sum_db", "segsnr_db",
              "outer_fraction", "step_min", "step_max", "cond_in_range",
              "norm_cond_min", "norm_cond_max", "g_max", "enc_dec_max_diff",
              "seconds_encode", "seconds_decode")


def db(num, den):
    """10 log10(num/den); inf when den is 0 and num is not, nan when both are 0."""
    if den == 0:
        return float("nan") if num == 0 else float("inf")
    return float(10.0 * np.log10(num / den))


def segmental_snr(x, y, S):
    """Segmental SNR of the output y against the reference x.
    S = codec_settings.segsnr_settings(). Returns a dict of the SEGSNR columns.

    Scagliola 1979, Sec. 4.1.2, Eq. 5, p. 1374:
        SNRseg = (1/M) sum_m 10 log10( sum_j s0^2(j + mJ) / sum_j [s0(j + mJ) - r0(j + mJ)]^2 )
    with s0 the reference, r0 the output, J samples per segment, and the
    segments whose signal power is below a threshold left out of the average."""
    J = S["segment"]                                             # Scagliola p. 1374: adjacent segments of J samples
    m = len(x) // J                                              # whole segments only; the rest of the file is left out (codec_settings.SEGSNR, second departure)
    xs = x[:m * J].reshape(m, J)
    es = (x[:m * J] - y[:m * J]).reshape(m, J)                   # noise = reference minus output, sample by sample (Scagliola p. 1374)
    ex = np.sum(xs ** 2, axis=1)                                 # numerator of Eq. 5, per segment
    ee = np.sum(es ** 2, axis=1)                                 # denominator of Eq. 5, per segment
    keep = ex >= J * S["discard_rms"] ** 2                       # left out when the reference segment's RMS, sqrt(ex / J), is below discard_rms (Scagliola p. 1374: power below -54 dBm)
    at_compare = int(np.sum(ex < J * S["compare_rms"] ** 2))     # count only: the other reading of the threshold
    zero = keep & (ee == 0)
    with np.errstate(divide="ignore"):
        vals = 10.0 * np.log10(ex[keep] / ee[keep])              # dB per kept segment; +inf where the error energy is 0
    kept = int(np.sum(keep))
    total = float(np.sum(vals)) if kept else 0.0
    return {"segments": m, "samples_after_last_segment": len(x) - m * J,
            "segments_discarded": m - kept, "segments_discarded_at_compare": at_compare,
            "segments_zero_error": int(np.sum(zero)), "segsnr_sum_db": repr(total),
            "segsnr_db": repr(total / kept if kept else float("nan"))}   # Eq. 5: the mean over the M segments kept; nan when none is kept


def one_thread():
    """Start-up of each worker process: PyTorch on one thread."""
    torch.set_num_threads(1)


def run_one(job):
    """One file with one predictor and one setting, through a code file."""
    wav, bits, quantizer, qparam, kind, model, spec, norm, S, tmp_dir = job
    fs, x16 = wavfile.read(wav)
    if x16.dtype != np.int16 or x16.ndim != 1:
        raise ValueError(f"{wav}: expected 16-bit mono")
    x = x16.astype(np.float64) / 32768.0

    trace = {}
    t0 = time.time()
    codes = encode(x, quantizer, bits, qparam, spec, trace=trace)
    t1 = time.time()
    fd, code_path = tempfile.mkstemp(suffix=".npz", dir=tmp_dir)
    os.close(fd)
    try:
        write_codes(code_path, codes, {"fs": int(fs), "quantizer": quantizer, "bits": bits,
                                       "qparam": qparam, "predictor": spec})
        codes_back, h = read_codes(code_path)                    # the decoder gets the file and nothing else
        t2 = time.time()
        y = decode(codes_back, h["quantizer"], h["bits"], h["qparam"], h["predictor"])
        t3 = time.time()
    finally:
        os.unlink(code_path)

    sig = float(np.sum(x ** 2))
    out = float(np.sum(y ** 2))
    err = float(np.sum((x - y) ** 2))
    dif = float(np.sum(trace["d"] ** 2))
    smin, smax = float(np.min(trace["step"])), float(np.max(trace["step"]))
    in_range = gp.LOG2_STEP_LO <= np.log2(smin) and np.log2(smax) <= gp.LOG2_STEP_HI   # the range gru_predictor.conditioning maps to [0, 1]
    outer = float(np.mean((codes == 0) | (codes == 2 ** bits - 1)))
    if norm is None:                                             # no gain normalization: there is no level, the cells stay empty
        level_cols = {"norm_cond_min": "", "norm_cond_max": "", "g_max": ""}
    else:
        prev = np.concatenate([[0.0], trace["xr_local"][:-1]])   # the model's input: step n is fed xr(n-1), 0 at n = 0 (gru_predictor.gru_predictor)
        with torch.no_grad():
            g = gp.norm_level(torch.from_numpy(prev)[None], None, norm["alpha"], norm["floor"], norm["ceiling"])[0][0].numpy()
        c = (gp.conditioning(quantizer, bits, np.log2(trace["step"]))[:, -1]
             - np.log2(g) / (gp.LOG2_STEP_HI - gp.LOG2_STEP_LO))  # the step entry as NormStatefulGRU.forward feeds it: conditioning() of log2(step / g)
        level_cols = {"norm_cond_min": repr(float(np.min(c))), "norm_cond_max": repr(float(np.max(c))),
                      "g_max": repr(float(np.max(g)))}
    return {"file": wav, "n_samples": len(x), "fs": int(fs), "predictor": kind, "model": model, "bits": bits,
            "quantizer": quantizer, "qparam": json.dumps(qparam),
            "signal_energy": repr(sig), "output_energy": repr(out), "error_energy": repr(err),
            "difference_energy": repr(dif), "snr_db": repr(db(sig, err)), "pred_gain_db": repr(db(sig, dif)),
            **segmental_snr(x, y, S),
            "outer_fraction": repr(outer), "step_min": repr(smin), "step_max": repr(smax),
            "cond_in_range": bool(in_range), **level_cols,
            "enc_dec_max_diff": repr(float(np.max(np.abs(trace["xr_local"] - y))) if len(x) else 0.0),
            "seconds_encode": f"{t1 - t0:.3f}", "seconds_decode": f"{t3 - t2:.3f}"}


def row_key(row):
    return (row["file"], row["predictor"], row["model"], int(row["bits"]), row["quantizer"])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_summary(rows, path, n_files, models, quantizers, records):
    groups = {}
    for r in rows:
        groups.setdefault(row_key(r)[1:], []).append(r)
    out = []
    for (kind, model, bits, quantizer), rs in groups.items():
        rs = sorted(rs, key=lambda r: r["file"])                 # fixed order, so the sums do not depend on run order
        sig = sum(float(r["signal_energy"]) for r in rs)
        err = sum(float(r["error_energy"]) for r in rs)
        dif = sum(float(r["difference_energy"]) for r in rs)
        snr_all = [float(r["snr_db"]) for r in rs]
        seg_all = [float(r["segsnr_db"]) for r in rs]
        snr = [v for v in snr_all if not np.isnan(v)]            # a file whose signal and error energy are both 0 has no SNR: left out and counted (files_without_snr)
        seg = [v for v in seg_all if not np.isnan(v)]            # a file with no segment kept has no SEGSNR: left out of the mean and counted (files_without_segsnr). Hope, 2026-11-25; not from a source
        n_seg = sum(int(r["segments"]) for r in rs)
        n_disc = sum(int(r["segments_discarded"]) for r in rs)
        rec = records.get(model, {})
        has_level = all(r["g_max"] != "" for r in rs)            # the rows of one model: all have the level columns or none has
        out.append({"predictor": kind, "model": model, "variant": rec.get("variant", ""), "history": rec.get("history", ""),
                    "hidden": rec.get("hidden", ""), "best_check": rec.get("best_check", ""),
                    "quantizer": quantizer, "bits": bits, "qparam": rs[0]["qparam"],
                    "n_files": len(rs), "complete": len(rs) == n_files,
                    "pooled_snr_db": db(sig, err),
                    "mean_snr_db": float(np.mean(snr)) if snr else float("nan"),
                    "min_snr_db": min(snr) if snr else float("nan"),
                    "files_without_snr": len(snr_all) - len(snr),
                    "files_below_0db": sum(s < 0 for s in snr),
                    "pooled_pred_gain_db": db(sig, dif),
                    "mean_segsnr_db": float(np.mean(seg)) if seg else float("nan"),
                    "files_without_segsnr": len(seg_all) - len(seg),
                    "pooled_segsnr_db": (sum(float(r["segsnr_sum_db"]) for r in rs) / (n_seg - n_disc)
                                         if n_seg > n_disc else float("nan")),
                    "segments": n_seg, "segments_discarded": n_disc,
                    "segments_discarded_at_compare": sum(int(r["segments_discarded_at_compare"]) for r in rs),
                    "segments_zero_error": sum(int(r["segments_zero_error"]) for r in rs),
                    "samples_after_last_segment": sum(int(r["samples_after_last_segment"]) for r in rs),
                    "mean_outer_fraction": float(np.mean([float(r["outer_fraction"]) for r in rs])),
                    "cond_in_range": all(str(r["cond_in_range"]) == "True" for r in rs),
                    "norm_cond_min": min(float(r["norm_cond_min"]) for r in rs) if has_level else "",   # over the files; empty without gain normalization
                    "norm_cond_max": max(float(r["norm_cond_max"]) for r in rs) if has_level else "",
                    "g_max": max(float(r["g_max"]) for r in rs) if has_level else "",
                    "enc_dec_max_diff": max(float(r["enc_dec_max_diff"]) for r in rs),
                    "seconds_encode": sum(float(r["seconds_encode"]) for r in rs),
                    "seconds_decode": sum(float(r["seconds_decode"]) for r in rs)})
    out.sort(key=lambda s: (models.index(s["model"]), quantizers.index(s["quantizer"]), s["bits"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    return out


def main():
    ap = argparse.ArgumentParser(description="Run the coder (encode -> code file -> decode) over a file set and "
                                             "measure SNR, prediction gain and SEGSNR on the decoder's output.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="directory searched recursively for .wav files; needs --n-files and --seed")
    src.add_argument("--file-list", help="text file with one wav path per line; used exactly as given")
    ap.add_argument("--n-files", type=int, help="with --data-dir: how many files to draw")
    ap.add_argument("--seed", type=int, help="with --data-dir: seed of the draw")
    ap.add_argument("--out", required=True, help="output .csv path")
    ap.add_argument("--predictor", required=True, choices=("backward", "fixed", "gru"))
    ap.add_argument("--model", nargs="+", help="gru: checkpoint(s) written by train_gru.py (best.pt)")
    ap.add_argument("--quantizers", required=True, nargs="+", choices=q.QUANTIZERS)
    ap.add_argument("--bits", required=True, type=int, nargs="+")
    ap.add_argument("--jobs", required=True, type=int, help="worker processes")
    ap.add_argument("--final-evaluation", action="store_true",
                    help="allow test-clean paths; without this flag they are refused")
    args = ap.parse_args()

    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    if len(set(args.quantizers)) != len(args.quantizers) or len(set(args.bits)) != len(args.bits):
        ap.error("--quantizers or --bits: a value is listed twice")
    for pth in [args.data_dir, args.file_list, args.out] + (args.model or []):
        if not args.final_evaluation and pth is not None and (REFUSED in str(pth) or REFUSED in str(Path(pth).resolve())):
            ap.error(f"{pth}: {REFUSED} is for the final evaluation only")

    # the settings, all from codec_settings.py; refused here if it has no value
    settings = []                                                # (quantizer, bits, qparam)
    for name in args.quantizers:
        for bits in args.bits:
            try:
                settings.append((name, bits, cs.quantizer_param(args.predictor, name, bits)))
            except ValueError as e:
                ap.error(f"{args.predictor}, {name}, {bits} bits: {e}")
    S = cs.segsnr_settings()

    # the predictors: (model column, spec for dpcm_structure.make_predictor)
    records = {}
    if args.predictor == "gru":
        if not args.model:
            ap.error("--predictor gru needs --model")
        if len(set(args.model)) != len(args.model):
            ap.error("--model: a checkpoint is listed twice")
        predictors = []
        for m in args.model:
            if not Path(m).is_file():
                ap.error(f"--model {m}: file not found")
            try:
                spec = gp.coder_spec(m, cs.gru_norm()["ceiling"])   # holds "norm_ceiling" when the checkpoint is gain-normalized, and only then
                recorded = gp.read_config(m).get("norm") or {}
                _, config, info = gp.load_checkpoint(m, spec.get("norm_ceiling"))   # refuses a checkpoint that records another ceiling
            except ValueError as e:
                ap.error(str(e))
            norm = config.get("norm") or None
            trained = [tuple(s) for s in info["settings"]]
            for name, bits, _ in settings:
                if (name, bits) not in trained:
                    ap.error(f"--model {m} was not trained on {name} at {bits} bits")
            records[m] = {"sha256": sha256(m), "variant": config["variant"], "hidden": config["hidden"],
                          "history": info["history"], "best_check": info["best"]["check"],
                          "norm": norm,                           # alpha, floor and the ceiling the coder is run with; None without gain normalization
                          "norm_ceiling_from": None if norm is None else
                                               "the checkpoint" if recorded.get("ceiling") is not None else "codec_settings.GRU_NORM",
                          "config": config, "best": info["best"]}
            predictors.append((m, spec, norm))                    # the checkpoint path is a parameter (Hope, 2026-11-24)
    else:
        if args.model:
            ap.error("--model is for --predictor gru only")
        spec = cs.predictor_spec(args.predictor)
        if args.predictor == "fixed" and not Path(spec["coefs"]).is_file():
            ap.error(f"{spec['coefs']} not found; run from the repo root")
        predictors = [("", spec, None)]
    models = [p[0] for p in predictors]

    if args.data_dir:
        if args.n_files is None or args.seed is None:
            ap.error("--data-dir needs --n-files and --seed")
        found = sorted(str(p) for p in Path(args.data_dir).rglob("*.wav"))
        if args.n_files < 1:
            ap.error("--n-files must be at least 1")
        if len(found) < args.n_files:
            ap.error(f"{args.data_dir}: found {len(found)} wav files, fewer than --n-files {args.n_files}")
        pick = np.random.default_rng(args.seed).choice(len(found), size=args.n_files, replace=False)
        files = [found[i] for i in sorted(pick)]                 # same draw as sweep_quantizers.py and sweep_backward_lpc.py
    else:
        if args.n_files is not None or args.seed is not None:
            ap.error("--file-list is used as given; do not pass --n-files or --seed with it")
        files = [ln.strip() for ln in Path(args.file_list).read_text().splitlines() if ln.strip()]
        missing = [f for f in files if not Path(f).is_file()]
        if missing:
            ap.error(f"--file-list: {len(missing)} file(s) not found, first: {missing[0]}")
    if len(set(files)) != len(files):
        ap.error("the file list has duplicates")
    if not files:
        ap.error("the file list is empty")
    if not args.final_evaluation and any(REFUSED in f or REFUSED in str(Path(f).resolve()) for f in files):   # resolved too, so a link into test-clean is caught
        ap.error(f"the file list holds {REFUSED} files; that set is for the final evaluation only")
    for f in files:                                              # an empty file has no step, no segment and no SNR: refused before any job starts
        try:
            with wave.open(f, "rb") as wf:
                frames = wf.getnframes()
        except (wave.Error, EOFError, OSError) as e:
            ap.error(f"{f}: cannot be read as a wav file ({e})")
        if frames == 0:
            ap.error(f"{f}: the file has no samples")

    out_csv = Path(args.out)
    if out_csv.suffix != ".csv":
        ap.error("--out must end in .csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    run_json = out_csv.with_name(out_csv.stem + "_run.json")
    summary_csv = out_csv.with_name(out_csv.stem + "_summary.csv")
    src_dir = Path(__file__).resolve().parent
    run_settings = {"predictor": args.predictor, "predictors": [p[1] for p in predictors],
                    "checkpoints": {m: {k: records[m][k] for k in ("sha256", "variant", "hidden", "history", "best_check",
                                                                    "norm", "norm_ceiling_from")}
                                    for m in records},
                    "settings": [[n, b, qp] for n, b, qp in settings], "segsnr": S,
                    "files": files, "source_sha256": {s: sha256(src_dir / s) for s in SOURCES}}

    done = []
    if out_csv.exists() or run_json.exists():
        if not (out_csv.exists() and run_json.exists()):
            ap.error(f"only one of {out_csv} and {run_json} exists; move them away or restore the other")
        old = json.loads(run_json.read_text())
        if old["settings"] != json.loads(json.dumps(run_settings)):
            diff = [k for k in run_settings if old["settings"].get(k) != json.loads(json.dumps(run_settings[k]))]
            ap.error(f"{run_json} was made with different settings ({', '.join(diff)}); use another --out")
        if old.get("final_evaluation", False) != args.final_evaluation:   # a run record from before 2026-11-27 has no entry: read as False
            ap.error(f"{run_json} was made {'with' if old.get('final_evaluation', False) else 'without'} --final-evaluation; use another --out")
        with open(out_csv, newline="") as f:
            rd = csv.DictReader(f)
            if tuple(rd.fieldnames or ()) != ROW_FIELDS:
                ap.error(f"{out_csv} has different columns from this version of the script; use another --out")
            done = list(rd)
        run = old
        run["resumed_utc"] = run.get("resumed_utc", []) + [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())]
        run["final_evaluation"] = args.final_evaluation
    else:
        run = {"command": " ".join(sys.argv), "settings": run_settings,
               "checkpoint_records": {m: {"config": records[m]["config"], "best": records[m]["best"]} for m in records},
               "data_dir": args.data_dir, "file_list": args.file_list, "n_files": len(files), "seed": args.seed,
               "jobs": args.jobs, "final_evaluation": args.final_evaluation, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "ended_utc": None, "reason_ended": None}
        with open(out_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=ROW_FIELDS).writeheader()
    run_json.write_text(json.dumps(run, indent=1))

    have = {row_key(r) for r in done}
    jobs = [(f, b, n, qp, args.predictor, m, spec, norm, S, str(out_csv.parent))
            for (m, spec, norm) in predictors for (n, b, qp) in settings for f in files
            if (f, args.predictor, m, b, n) not in have]
    total = len(predictors) * len(settings) * len(files)
    print(f"{len(predictors)} predictor(s) x {len(settings)} settings x {len(files)} files = {total} runs; "
          f"{len(done)} already in {out_csv}, {len(jobs)} to do", flush=True)

    rows, reason, t0 = list(done), "completed", time.time()
    try:
        with Pool(args.jobs, initializer=one_thread) as pool, open(out_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
            for i, row in enumerate(pool.imap_unordered(run_one, jobs), 1):
                w.writerow(row)
                f.flush()
                rows.append(row)
                if i % max(1, len(jobs) // 50) == 0 or i == len(jobs):
                    el = time.time() - t0
                    print(f"  {i}/{len(jobs)}  {el / 60:.1f} min elapsed, about {el / i * (len(jobs) - i) / 60:.1f} min left "
                          f"(wall clock time)", flush=True)
    except KeyboardInterrupt:
        reason = "interrupted by the user"
    except Exception as e:                                       # recorded, then re-raised
        run["reason_ended"] = f"error: {type(e).__name__}: {e}"
        run["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        run_json.write_text(json.dumps(run, indent=1))
        raise
    run["reason_ended"], run["ended_utc"] = reason, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run["rows_written"] = len(rows)
    run_json.write_text(json.dumps(run, indent=1))

    if rows:
        summary = write_summary(rows, summary_csv, len(files), models, list(args.quantizers), records)
        print(f"\n{reason}. {len(rows)}/{total} rows in {out_csv}\nsummary: {summary_csv}\nrun record: {run_json}\n")
        print(f"segments are {S['segment']} samples; a segment is left out below RMS {S['discard_rms']:g}; "
              f"'at cmp' counts those below {S['compare_rms']:g}"
              + ("" if reason == "completed" else "  (INCOMPLETE run)"))
        print(f"{'predictor':<34} {'quantizer':>9} {'bits':>4} {'files':>5} {'pooled SNR':>10} {'mean SNR':>9} {'min SNR':>8} "
              f"{'<0 dB':>5} {'pooled G':>9} {'SEGSNR':>7} {'left out':>8} {'at cmp':>7} {'cond ok':>7} {'g max':>8}")
        for s in summary:
            label = args.predictor if not s["model"] else Path(s["model"]).parent.name or s["model"]
            print(f"{label:<34} {s['quantizer']:>9} {s['bits']:>4} {s['n_files']:>5} {s['pooled_snr_db']:>10.2f} "
                  f"{s['mean_snr_db']:>9.2f} {s['min_snr_db']:>8.2f} {s['files_below_0db']:>5} {s['pooled_pred_gain_db']:>9.2f} "
                  f"{s['mean_segsnr_db']:>7.2f} {s['segments_discarded']:>8} {s['segments_discarded_at_compare']:>7} "
                  f"{str(s['cond_in_range']):>7} {'' if s['g_max'] == '' else format(s['g_max'], '.4f'):>8}")
        print("SEGSNR column: mean of the per-file values (mean_segsnr_db in the summary).")
        print(f"g max: the largest level of a gain-normalized model over the files (ceiling {cs.gru_norm()['ceiling']:g}); empty for other predictors.")


if __name__ == "__main__":
    main()
