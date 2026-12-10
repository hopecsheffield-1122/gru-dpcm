"""Sweep of the backward LPC predictor settings on a fixed list of files.

For every combination of order, frame, window and wncf, and every file:
    wav -> encode() -> code file (.npz) -> read back -> decode() -> measure
The decoder sees the code file only. Nothing here has a default value: the
quantizer, the grids and the number of files are all given on the command
line and are all written to the output.

This is for dev-clean. Do not point it at test-clean; that set is for the
final evaluation only.

Measurements, per file (energies are plain sums of squares, no mean removal):
  snr_db        10 log10( sum x^2 / sum (x - xr)^2 ),  xr from the decoder
                (float output, before the 16-bit rounding of a written wav)
  pred_gain_db  10 log10( sum x^2 / sum d^2 ),  d = encoder difference signal;
                the closed-loop form of the prediction gain G = var(x)/var(d),
                Ch5 Eq. 5.9 (Ogunfunmi & Narasimha, Principles of Speech Coding)

Outputs (OUT is the --out path without its extension):
  OUT.csv           one row per (file, combination), written as each finishes
  OUT_summary.csv   one row per combination, best pooled SNR first
  OUT_run.json      command line, grids, quantizer, file list, seed, SHA-256
                    of the source files, start and end time

Per combination the summary gives two averages, because they can disagree:
  pooled_*  total signal energy over total error energy across all files
            (long and loud files weigh more)
  mean_*    plain mean of the per-file dB values (every file weighs the same)

Re-running with the same --out continues an interrupted sweep: rows already
in OUT.csv are not recomputed. It refuses to continue if the settings in
OUT_run.json differ from the command line.

Command (from the repo root; the grid values are candidates, not choices):
  python3 scripts/src/sweep_backward_lpc.py --data-dir data/wav8k/dev-clean --n-files 20 --seed 0 --out results/sweeps/backward_lpc_jayant4.csv --quantizer jayant --bits 4 --multipliers 0.9 0.9 0.9 0.9 1.2 1.6 2.0 2.4 --order 4 10 16 --frame 20 40 80 160 --window 120 160 240 --wncf 1 1.0001 1.00390625 --jobs 8
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import quantizers as q
from dpcm_structure import decode, encode, read_codes, write_codes
from lpc_predictor import backward_lpc

REFUSED = "test-clean"                                           # handoff rule: test-clean is not touched until the final evaluation
SOURCES = ("dpcm_structure.py", "quantizers.py", "lpc_predictor.py", "sweep_backward_lpc.py")
ROW_FIELDS = ("file", "n_samples", "fs", "quantizer", "bits", "qparam", "order", "frame", "window", "wncf",
              "signal_energy", "error_energy", "difference_energy", "snr_db", "pred_gain_db")
KEY_FIELDS = ("file", "order", "frame", "window", "wncf")


def db(num, den):
    """10 log10(num/den); inf when den is 0 and num is not, nan when both are 0."""
    if den == 0:
        return float("nan") if num == 0 else float("inf")
    return float(10.0 * np.log10(num / den))


def run_one(job):
    """One file with one combination, through a code file."""
    wav, quantizer, bits, qparam, order, frame, window, wncf, tmp_dir = job
    fs, x16 = wavfile.read(wav)
    if x16.dtype != np.int16 or x16.ndim != 1:
        raise ValueError(f"{wav}: expected 16-bit mono")
    x = x16.astype(np.float64) / 32768.0
    spec = {"kind": "backward", "order": order, "frame": frame, "window": window, "wncf": wncf}

    trace = {}
    codes = encode(x, quantizer, bits, qparam, spec, trace=trace)
    fd, code_path = tempfile.mkstemp(suffix=".npz", dir=tmp_dir)
    os.close(fd)
    try:
        write_codes(code_path, codes, {"fs": int(fs), "quantizer": quantizer, "bits": bits,
                                       "qparam": qparam, "predictor": spec})
        codes_back, h = read_codes(code_path)                    # the decoder gets the file and nothing else
        xr = decode(codes_back, h["quantizer"], h["bits"], h["qparam"], h["predictor"])
    finally:
        os.unlink(code_path)

    sig = float(np.sum(x ** 2))
    err = float(np.sum((x - xr) ** 2))
    dif = float(np.sum(trace["d"] ** 2))
    return {"file": wav, "n_samples": len(x), "fs": int(fs), "quantizer": quantizer, "bits": bits,
            "qparam": json.dumps(qparam), "order": order, "frame": frame, "window": window, "wncf": repr(wncf),
            "signal_energy": repr(sig), "error_energy": repr(err), "difference_energy": repr(dif),
            "snr_db": repr(db(sig, err)), "pred_gain_db": repr(db(sig, dif))}


def row_key(row):
    return (row["file"], int(row["order"]), int(row["frame"]), int(row["window"]), float(row["wncf"]))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_summary(rows, path, n_files):
    groups = {}
    for r in rows:
        groups.setdefault(row_key(r)[1:], []).append(r)
    out = []
    for (order, frame, window, wncf), rs in groups.items():
        sig = sum(float(r["signal_energy"]) for r in rs)
        err = sum(float(r["error_energy"]) for r in rs)
        dif = sum(float(r["difference_energy"]) for r in rs)
        out.append({"order": order, "frame": frame, "window": window, "wncf": repr(wncf),
                    "n_files": len(rs), "complete": len(rs) == n_files,
                    "pooled_snr_db": db(sig, err), "mean_snr_db": float(np.mean([float(r["snr_db"]) for r in rs])),
                    "min_snr_db": min(float(r["snr_db"]) for r in rs),
                    "pooled_pred_gain_db": db(sig, dif),
                    "mean_pred_gain_db": float(np.mean([float(r["pred_gain_db"]) for r in rs]))})
    out.sort(key=lambda s: -s["pooled_snr_db"] if np.isfinite(s["pooled_snr_db"]) else float("inf"))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    return out


def main():
    ap = argparse.ArgumentParser(description="Sweep the backward LPC predictor settings through encode -> code file -> decode.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="directory searched recursively for .wav files; needs --n-files and --seed")
    src.add_argument("--file-list", help="text file with one wav path per line; used exactly as given")
    ap.add_argument("--n-files", type=int, help="with --data-dir: how many files to draw")
    ap.add_argument("--seed", type=int, help="with --data-dir: seed of the draw")
    ap.add_argument("--out", required=True, help="output .csv path")
    ap.add_argument("--quantizer", required=True, choices=["mulaw", "alaw", "uniform", "jayant"])
    ap.add_argument("--bits", type=int, required=True)
    ap.add_argument("--qparam", type=float, help="mulaw, alaw, uniform: overload level V")
    ap.add_argument("--multipliers", type=float, nargs="+", help="jayant: multiplier table, innermost first")
    ap.add_argument("--order", type=int, nargs="+", required=True)
    ap.add_argument("--frame", type=int, nargs="+", required=True, help="samples between refits")
    ap.add_argument("--window", type=int, nargs="+", required=True, help="analysis window, samples")
    ap.add_argument("--wncf", type=float, nargs="+", required=True, help="white noise correction factor (1 = none)")
    ap.add_argument("--jobs", type=int, required=True, help="worker processes")
    args = ap.parse_args()

    if args.quantizer == "jayant":
        if args.multipliers is None or args.qparam is not None:
            ap.error("--quantizer jayant takes --multipliers, not --qparam")
        qparam = args.multipliers
    else:
        if args.qparam is None or args.multipliers is not None:
            ap.error(f"--quantizer {args.quantizer} takes --qparam, not --multipliers")
        qparam = args.qparam

    # checked before anything is written or any worker starts
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    for name in ("order", "frame", "window", "wncf"):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            ap.error(f"--{name}: a value is listed twice")       # a repeated value would write every row of its combinations twice
    try:
        q.Law(args.quantizer, args.bits, qparam)
    except (ValueError, KeyError) as e:
        ap.error(f"quantizer refused: {e}")
    for pth in (args.data_dir, args.file_list, args.out):
        if pth is not None and (REFUSED in str(pth) or REFUSED in str(Path(pth).resolve())):
            ap.error(f"{pth}: {REFUSED} is for the final evaluation only")

    if args.data_dir:
        if args.n_files is None or args.seed is None:
            ap.error("--data-dir needs --n-files and --seed")
        if args.n_files < 1:
            ap.error("--n-files must be at least 1")
        found = sorted(str(p) for p in Path(args.data_dir).rglob("*.wav"))
        if len(found) < args.n_files:
            ap.error(f"{args.data_dir}: found {len(found)} wav files, fewer than --n-files {args.n_files}")
        pick = np.random.default_rng(args.seed).choice(len(found), size=args.n_files, replace=False)
        files = [found[i] for i in sorted(pick)]
    else:
        if args.n_files is not None or args.seed is not None:
            ap.error("--file-list is used as given; do not pass --n-files or --seed with it")
        files = [ln.strip() for ln in Path(args.file_list).read_text().splitlines() if ln.strip()]
        missing = [f for f in files if not Path(f).is_file()]
        if missing:
            ap.error(f"--file-list: {len(missing)} file(s) not found, first: {missing[0]}")
    if len(set(files)) != len(files):
        ap.error("the file list has duplicates")
    if any(REFUSED in f or REFUSED in str(Path(f).resolve()) for f in files):
        ap.error(f"the file list holds {REFUSED} files; that set is for the final evaluation only")

    combos = [c for c in itertools.product(args.order, args.frame, args.window, args.wncf)]
    skipped = [c for c in combos if c[2] < c[0] + 1]             # backward_lpc refuses window < order + 1
    combos = [c for c in combos if c[2] >= c[0] + 1]
    if not combos:
        ap.error("no valid combination: every window is shorter than order + 1")
    try:
        for c in combos:
            backward_lpc(*c)                                     # every remaining combination is built once, so a refused value stops the run here
    except ValueError as e:
        ap.error(f"combination refused: {e}")

    out_csv = Path(args.out)
    if out_csv.suffix != ".csv":
        ap.error("--out must end in .csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    run_json = out_csv.with_name(out_csv.stem + "_run.json")
    summary_csv = out_csv.with_name(out_csv.stem + "_summary.csv")
    src_dir = Path(__file__).resolve().parent
    settings = {"quantizer": args.quantizer, "bits": args.bits, "qparam": qparam,
                "order": args.order, "frame": args.frame, "window": args.window, "wncf": args.wncf,
                "files": files, "source_sha256": {s: sha256(src_dir / s) for s in SOURCES}}

    done = []
    if out_csv.exists() or run_json.exists():
        if not (out_csv.exists() and run_json.exists()):
            ap.error(f"only one of {out_csv} and {run_json} exists; move them away or restore the other")
        old = json.loads(run_json.read_text())
        if old["settings"] != settings:
            diff = [k for k in settings if old["settings"].get(k) != settings[k]]
            ap.error(f"{run_json} was made with different settings ({', '.join(diff)}); use another --out")
        with open(out_csv, newline="") as f:
            done = list(csv.DictReader(f))
        run = old
        run["resumed_utc"] = run.get("resumed_utc", []) + [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())]
    else:
        run = {"command": " ".join(sys.argv), "settings": settings, "data_dir": args.data_dir,
               "file_list": args.file_list, "n_files": len(files), "seed": args.seed,
               "combinations_skipped_window_too_short": skipped,
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ended_utc": None,
               "reason_ended": None}
        with open(out_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=ROW_FIELDS).writeheader()
    run_json.write_text(json.dumps(run, indent=1))

    have = {row_key(r) for r in done}
    jobs = [(f, args.quantizer, args.bits, qparam, o, fr, w, c, str(out_csv.parent))
            for (o, fr, w, c) in combos for f in files if (f, o, fr, w, float(c)) not in have]
    total = len(combos) * len(files)
    print(f"{len(combos)} combinations x {len(files)} files = {total} runs; {len(done)} already in {out_csv}, {len(jobs)} to do")
    if skipped:
        print(f"{len(skipped)} combination(s) left out because window < order + 1: {skipped}")

    rows, reason, t0 = list(done), "completed", time.time()
    try:
        with Pool(args.jobs) as pool, open(out_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
            for i, row in enumerate(pool.imap_unordered(run_one, jobs), 1):
                w.writerow(row)
                f.flush()
                rows.append(row)
                if i % max(1, len(jobs) // 50) == 0 or i == len(jobs):
                    el = time.time() - t0
                    print(f"  {i}/{len(jobs)}  {el / 60:.1f} min elapsed, about {el / i * (len(jobs) - i) / 60:.1f} min left", flush=True)
    except KeyboardInterrupt:
        reason = "interrupted by the user"
    except Exception as e:                                       # recorded, then re-raised
        reason = f"error: {type(e).__name__}: {e}"
        run["reason_ended"], run["ended_utc"] = reason, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        run_json.write_text(json.dumps(run, indent=1))
        raise
    run["reason_ended"], run["ended_utc"] = reason, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run["rows_written"] = len(rows)
    run_json.write_text(json.dumps(run, indent=1))

    if rows:
        summary = write_summary(rows, summary_csv, len(files))
        print(f"\n{reason}. {len(rows)}/{total} rows in {out_csv}\nsummary: {summary_csv}\nrun record: {run_json}\n")
        print("best 10 by pooled SNR" + ("" if reason == "completed" else " (INCOMPLETE sweep)") + ":")
        print(f"{'order':>5} {'frame':>5} {'window':>6} {'wncf':>11} {'files':>5} {'pooled SNR':>10} {'mean SNR':>9} {'min SNR':>8} {'pooled G':>9}")
        for s in summary[:10]:
            print(f"{s['order']:>5} {s['frame']:>5} {s['window']:>6} {s['wncf']:>11} {s['n_files']:>5} "
                  f"{s['pooled_snr_db']:>10.2f} {s['mean_snr_db']:>9.2f} {s['min_snr_db']:>8.2f} {s['pooled_pred_gain_db']:>9.2f}")


if __name__ == "__main__":
    main()
