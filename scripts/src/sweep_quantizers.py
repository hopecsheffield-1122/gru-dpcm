"""Sweep of the quantizer parameters, with the predictor settings held.

The predictor is one of:
  backward LPC   --order --frame --window --wncf      (one predictor)
  fixed LPC      --coefs FILE.npz --key KEY [KEY ...] (one predictor per key;
                 the file comes from fit_fixed_lpc.py, keys order_<N>)
Give one group or the other, not both. With several keys every quantizer
candidate is run with every key, so the order of the fixed predictor is chosen
in closed loop, on the same files as the quantizer settings.

For every bit depth, every quantizer candidate and every file:
    wav -> encode() -> code file (.npz) -> read back -> decode() -> measure
The decoder sees the code file only. Nothing here has a default value: the
predictor settings, the bit depths, every candidate and the number of files
are given on the command line and are written to the output.

Candidates:
  --mulaw-v, --alaw-v, --uniform-v   overload levels V to try for that law
  --jayant                           multiplier tables to try, each given as
        1973             the table JAYANT_1973_DPCM[bits] in quantizers.py
        eq494:ALPHA      quantizers.multipliers_eq494(bits, ALPHA)   (Ch4 Eq. 4.94)
        exp:GAMMA:l0,l1,...   quantizers.multipliers_from_exponents(GAMMA, (l0, l1, ...))
                         (Sayood Eq. 9.24); used only at the bit depth whose
                         number of level magnitudes equals the number of exponents
The uniform law is a uniform midrise quantizer with step 2V / 2^bits. The V
kept is the best one in this sweep; it is not the Sayood Eq. 9.19 step.

This is for dev-clean. Do not point it at test-clean; that set is for the
final evaluation only.

Measurements, per file (energies are plain sums of squares, no mean removal):
  snr_db          10 log10( sum x^2 / sum (x - xr)^2 ),  xr from the decoder
                  (float output, before the 16-bit rounding of a written wav)
  pred_gain_db    10 log10( sum x^2 / sum d^2 ),  d = encoder difference signal
                  (closed-loop prediction gain, Ch5 Eq. 5.9)
  outer_fraction  fraction of samples coded with the lowest or highest code
                  (the two outermost levels, where overload shows up)
  step_min, step_max   smallest and largest quantizer step used in the file
  cond_in_range   True when log2(step) stayed inside [-15, -1], the range that
                  gru_predictor.conditioning maps to [0, 1]

Outputs (OUT is the --out path without its extension):
  OUT.csv           one row per (file, predictor, bits, quantizer, candidate)
  OUT_summary.csv   one row per (predictor, bits, quantizer, candidate), best
                    pooled SNR first within each (predictor, bits, quantizer)
  The predictor column is "backward" or the --key of the fixed predictor.
  OUT_run.json      command line, settings, file list, seed, SHA-256 of the
                    source files, start and end time, reason the run ended

  pooled_*  total signal energy over total error energy across all files
  mean_*    plain mean of the per-file dB values

Re-running with the same --out continues an interrupted sweep. It refuses to
continue if the settings in OUT_run.json differ from the command line.

Command (from the repo root; the V and Jayant values are candidates, not choices):
  python3 scripts/src/sweep_quantizers.py --data-dir data/wav8k/dev-clean --n-files 20 --seed 0 --out results/sweeps/quantizers_A.csv --order 50 --frame 20 --window 120 --wncf 1.0001 --bits 2 3 4 5 --mulaw-v 0.0125 0.025 0.05 0.1 0.2 0.4 0.8 --alaw-v 0.0125 0.025 0.05 0.1 0.2 0.4 0.8 --uniform-v 0.0125 0.025 0.05 0.1 0.2 0.4 0.8 --jayant 1973 eq494:0.5 eq494:0.7 eq494:0.9 --jobs 8
Fixed LPC (the V and Jayant values are candidates, not choices):
  python3 scripts/src/sweep_quantizers.py --data-dir data/wav8k/dev-clean --n-files 100 --seed 0 --out results/sweeps/quantizers_fixed_100.csv --coefs results/fixed_lpc/fixed_lpc_train_joined.npz --key order_1 order_2 order_3 order_4 order_8 order_10 order_16 order_32 order_50 --bits 2 3 4 5 --mulaw-v 0.1 0.2 0.4 0.6 0.8 --alaw-v 0.1 0.2 0.4 0.6 0.8 --uniform-v 0.1 0.2 0.4 0.6 0.8 --jayant 1973 eq494:0.7 --jobs 8
"""
import argparse
import csv
import hashlib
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

SOURCES = ("dpcm_structure.py", "quantizers.py", "lpc_predictor.py", "sweep_quantizers.py")
ROW_FIELDS = ("file", "n_samples", "fs", "predictor", "bits", "quantizer", "candidate", "qparam",
              "order", "frame", "window", "wncf", "coefs", "key",
              "signal_energy", "error_energy", "difference_energy", "snr_db", "pred_gain_db",
              "outer_fraction", "step_min", "step_max", "cond_in_range")
COND_LOG2_RANGE = (-15.0, -1.0)                                  # gru_predictor.conditioning maps this to [0, 1]


def db(num, den):
    """10 log10(num/den); inf when den is 0 and num is not, nan when both are 0."""
    if den == 0:
        return float("nan") if num == 0 else float("inf")
    return float(10.0 * np.log10(num / den))


def jayant_table(spec, bits):
    """The multiplier table a --jayant candidate names at this bit depth, as a
    list, or None when an exp: candidate has a different number of exponents."""
    half = 2 ** bits // 2
    if spec == "1973":
        if bits not in q.JAYANT_1973_DPCM:
            raise ValueError(f"--jayant 1973: quantizers.JAYANT_1973_DPCM has no table for {bits} bits")
        return [float(m) for m in q.JAYANT_1973_DPCM[bits]]
    kind, _, rest = spec.partition(":")
    if kind == "eq494" and rest:
        return [float(m) for m in q.multipliers_eq494(bits, float(rest))]
    if kind == "exp" and rest.count(":") == 1:
        gamma, exps = rest.split(":")
        exps = [int(e) for e in exps.split(",")]
        if len(exps) != half:
            return None
        return [float(m) for m in q.multipliers_from_exponents(float(gamma), exps)]
    raise ValueError(f"--jayant {spec}: expected 1973, eq494:ALPHA or exp:GAMMA:l0,l1,...")


def run_one(job):
    """One file with one quantizer candidate, through a code file."""
    wav, bits, quantizer, candidate, qparam, label, spec, tmp_dir = job
    fs, x16 = wavfile.read(wav)
    if x16.dtype != np.int16 or x16.ndim != 1:
        raise ValueError(f"{wav}: expected 16-bit mono")
    x = x16.astype(np.float64) / 32768.0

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
    smin, smax = float(np.min(trace["step"])), float(np.max(trace["step"]))
    in_range = COND_LOG2_RANGE[0] <= np.log2(smin) and np.log2(smax) <= COND_LOG2_RANGE[1]
    outer = float(np.mean((codes == 0) | (codes == 2 ** bits - 1)))
    if spec["kind"] == "backward":
        pcols = {"order": spec["order"], "frame": spec["frame"], "window": spec["window"],
                 "wncf": repr(spec["wncf"]), "coefs": "", "key": ""}
    else:                                                        # fixed: order = length of the stored vector
        pcols = {"order": int(len(np.load(spec["coefs"])[spec["key"]])), "frame": "", "window": "", "wncf": "",
                 "coefs": spec["coefs"], "key": spec["key"]}
    return {"file": wav, "n_samples": len(x), "fs": int(fs), "predictor": label, "bits": bits,
            "quantizer": quantizer, "candidate": candidate, "qparam": json.dumps(qparam), **pcols,
            "signal_energy": repr(sig), "error_energy": repr(err), "difference_energy": repr(dif),
            "snr_db": repr(db(sig, err)), "pred_gain_db": repr(db(sig, dif)),
            "outer_fraction": repr(outer), "step_min": repr(smin), "step_max": repr(smax),
            "cond_in_range": bool(in_range)}


def row_key(row):
    return (row["file"], row["predictor"], int(row["bits"]), row["quantizer"], row["candidate"])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_summary(rows, path, n_files, labels):
    groups = {}
    for r in rows:
        groups.setdefault(row_key(r)[1:], []).append(r)
    out = []
    for (label, bits, quantizer, candidate), rs in groups.items():
        rs = sorted(rs, key=lambda r: r["file"])                 # fixed order, so the sums do not depend on run order
        sig = sum(float(r["signal_energy"]) for r in rs)
        err = sum(float(r["error_energy"]) for r in rs)
        dif = sum(float(r["difference_energy"]) for r in rs)
        out.append({"predictor": label, "order": rs[0]["order"], "bits": bits, "quantizer": quantizer,
                    "candidate": candidate, "qparam": rs[0]["qparam"],
                    "n_files": len(rs), "complete": len(rs) == n_files,
                    "pooled_snr_db": db(sig, err), "mean_snr_db": float(np.mean([float(r["snr_db"]) for r in rs])),
                    "min_snr_db": min(float(r["snr_db"]) for r in rs),
                    "pooled_pred_gain_db": db(sig, dif),
                    "mean_pred_gain_db": float(np.mean([float(r["pred_gain_db"]) for r in rs])),
                    "mean_outer_fraction": float(np.mean([float(r["outer_fraction"]) for r in rs])),
                    "step_min": min(float(r["step_min"]) for r in rs),
                    "step_max": max(float(r["step_max"]) for r in rs),
                    "cond_in_range": all(str(r["cond_in_range"]) == "True" for r in rs)})
    out.sort(key=lambda s: (labels.index(s["predictor"]), s["bits"], q.QUANTIZERS.index(s["quantizer"]),
                            -s["pooled_snr_db"] if np.isfinite(s["pooled_snr_db"]) else float("inf")))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    return out


def main():
    ap = argparse.ArgumentParser(description="Sweep the quantizer parameters through encode -> code file -> decode, "
                                             "with the predictor settings held.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="directory searched recursively for .wav files; needs --n-files and --seed")
    src.add_argument("--file-list", help="text file with one wav path per line; used exactly as given")
    ap.add_argument("--n-files", type=int, help="with --data-dir: how many files to draw")
    ap.add_argument("--seed", type=int, help="with --data-dir: seed of the draw")
    ap.add_argument("--out", required=True, help="output .csv path")
    ap.add_argument("--order", type=int, help="backward LPC order")
    ap.add_argument("--frame", type=int, help="backward LPC: samples between refits")
    ap.add_argument("--window", type=int, help="backward LPC: analysis window, samples")
    ap.add_argument("--wncf", type=float, help="backward LPC: white noise correction factor")
    ap.add_argument("--coefs", help="fixed LPC: npz of coefficient vectors from fit_fixed_lpc.py")
    ap.add_argument("--key", nargs="+", help="fixed LPC: keys in --coefs to try, e.g. order_1 order_3")
    ap.add_argument("--bits", type=int, nargs="+", required=True)
    ap.add_argument("--mulaw-v", type=float, nargs="+", help="overload levels V to try for mu-law")
    ap.add_argument("--alaw-v", type=float, nargs="+", help="overload levels V to try for A-law")
    ap.add_argument("--uniform-v", type=float, nargs="+", help="overload levels V to try for the uniform law")
    ap.add_argument("--jayant", nargs="+", help="tables to try: 1973, eq494:ALPHA, exp:GAMMA:l0,l1,...")
    ap.add_argument("--jobs", type=int, required=True, help="worker processes")
    args = ap.parse_args()

    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    for pth in (args.data_dir, args.file_list, args.out, args.coefs):
        if pth is not None and (REFUSED in str(pth) or REFUSED in str(Path(pth).resolve())):
            ap.error(f"{pth}: {REFUSED} is for the final evaluation only")
    back = (args.order, args.frame, args.window, args.wncf)
    n_back = sum(v is not None for v in back)
    if args.coefs is not None or args.key is not None:
        if n_back:
            ap.error("give the backward settings (--order --frame --window --wncf) or the fixed ones (--coefs --key), not both")
        if args.coefs is None or args.key is None:
            ap.error("fixed LPC needs both --coefs and --key")
        if not Path(args.coefs).is_file():
            ap.error(f"--coefs {args.coefs}: file not found")
        if len(set(args.key)) != len(args.key):
            ap.error("--key: a key is listed twice")
        with np.load(args.coefs) as stored:
            absent = [k for k in args.key if k not in stored.files]
            if absent:
                ap.error(f"--coefs {args.coefs} has no key {absent[0]}; it has {', '.join(stored.files)}")
        predictors = [(k, {"kind": "fixed", "coefs": args.coefs, "key": k}) for k in args.key]   # (label, spec)
        coefs_sha = sha256(args.coefs)
    else:
        if n_back != 4:
            ap.error("backward LPC needs all of --order --frame --window --wncf (or give --coefs and --key for fixed LPC)")
        try:
            backward_lpc(*back)                                  # built once here, so a refused value stops the run before anything is written
        except ValueError as e:
            ap.error(f"backward LPC settings refused: {e}")
        predictors = [("backward", {"kind": "backward", "order": args.order, "frame": args.frame,
                                    "window": args.window, "wncf": args.wncf})]
        coefs_sha = None
    labels = [p[0] for p in predictors]
    fixed = {"mulaw": args.mulaw_v, "alaw": args.alaw_v, "uniform": args.uniform_v}
    if not any(fixed.values()) and not args.jayant:
        ap.error("nothing to sweep: give at least one of --mulaw-v, --alaw-v, --uniform-v, --jayant")

    # every candidate, checked by building its Law before anything is encoded
    candidates, unused_exp = [], []                              # (bits, quantizer, label, qparam)
    try:
        for bits in args.bits:
            for name in ("mulaw", "alaw", "uniform"):
                for v in fixed[name] or []:
                    q.Law(name, bits, v)
                    candidates.append((bits, name, f"V={v!r}", v))
            for js in args.jayant or []:
                table = jayant_table(js, bits)
                if table is None:
                    continue
                q.Law("jayant", bits, table)
                candidates.append((bits, "jayant", js, table))
        for js in args.jayant or []:
            if js.startswith("exp:") and not any(c[2] == js for c in candidates):
                unused_exp.append(js)
    except (ValueError, KeyError) as e:
        ap.error(f"candidate refused: {e}")
    if unused_exp:
        ap.error(f"--jayant {unused_exp[0]}: its number of exponents matches none of the bit depths {args.bits}")
    if len({c[:3] for c in candidates}) != len(candidates):
        ap.error("a candidate is listed twice")

    if args.data_dir:
        if args.n_files is None or args.seed is None:
            ap.error("--data-dir needs --n-files and --seed")
        if args.n_files < 1:
            ap.error("--n-files must be at least 1")
        found = sorted(str(p) for p in Path(args.data_dir).rglob("*.wav"))
        if len(found) < args.n_files:
            ap.error(f"{args.data_dir}: found {len(found)} wav files, fewer than --n-files {args.n_files}")
        pick = np.random.default_rng(args.seed).choice(len(found), size=args.n_files, replace=False)
        files = [found[i] for i in sorted(pick)]                 # same draw as sweep_backward_lpc.py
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

    out_csv = Path(args.out)
    if out_csv.suffix != ".csv":
        ap.error("--out must end in .csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    run_json = out_csv.with_name(out_csv.stem + "_run.json")
    summary_csv = out_csv.with_name(out_csv.stem + "_summary.csv")
    src_dir = Path(__file__).resolve().parent
    settings = {"predictors": [p[1] for p in predictors], "coefs_sha256": coefs_sha, "bits": args.bits, "mulaw_v": args.mulaw_v, "alaw_v": args.alaw_v,
                "uniform_v": args.uniform_v, "jayant": args.jayant,
                "candidates": [[b, n, lab, qp] for b, n, lab, qp in candidates],
                "files": files, "source_sha256": {s: sha256(src_dir / s) for s in SOURCES}}

    done = []
    if out_csv.exists() or run_json.exists():
        if not (out_csv.exists() and run_json.exists()):
            ap.error(f"only one of {out_csv} and {run_json} exists; move them away or restore the other")
        old = json.loads(run_json.read_text())
        if old["settings"] != json.loads(json.dumps(settings)):
            diff = [k for k in settings if old["settings"].get(k) != json.loads(json.dumps(settings[k]))]
            ap.error(f"{run_json} was made with different settings ({', '.join(diff)}); use another --out")
        with open(out_csv, newline="") as f:
            rd = csv.DictReader(f)
            if tuple(rd.fieldnames or ()) != ROW_FIELDS:
                ap.error(f"{out_csv} has different columns from this version of the script; use another --out")
            done = list(rd)
        run = old
        run["resumed_utc"] = run.get("resumed_utc", []) + [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())]
    else:
        run = {"command": " ".join(sys.argv), "settings": settings, "data_dir": args.data_dir,
               "file_list": args.file_list, "n_files": len(files), "seed": args.seed,
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ended_utc": None,
               "reason_ended": None}
        with open(out_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=ROW_FIELDS).writeheader()
    run_json.write_text(json.dumps(run, indent=1))

    have = {row_key(r) for r in done}
    jobs = [(f, b, n, lab, qp, plab, pspec, str(out_csv.parent))
            for (plab, pspec) in predictors for (b, n, lab, qp) in candidates for f in files
            if (f, plab, b, n, lab) not in have]
    total = len(predictors) * len(candidates) * len(files)
    print(f"{len(predictors)} predictor(s) x {len(candidates)} candidates x {len(files)} files = {total} runs; {len(done)} already in {out_csv}, {len(jobs)} to do")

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
        run["reason_ended"] = f"error: {type(e).__name__}: {e}"
        run["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        run_json.write_text(json.dumps(run, indent=1))
        raise
    run["reason_ended"], run["ended_utc"] = reason, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run["rows_written"] = len(rows)
    run_json.write_text(json.dumps(run, indent=1))

    if rows:
        summary = write_summary(rows, summary_csv, len(files), labels)
        print(f"\n{reason}. {len(rows)}/{total} rows in {out_csv}\nsummary: {summary_csv}\nrun record: {run_json}\n")
        print("best candidate per predictor, bit depth and quantizer, by pooled SNR"
              + ("" if reason == "completed" else " (INCOMPLETE sweep)") + ":")
        print(f"{'predictor':>9} {'bits':>4} {'quantizer':>9} {'candidate':>16} {'files':>5} {'pooled SNR':>10} {'mean SNR':>9} "
              f"{'min SNR':>8} {'pooled G':>9} {'outer':>6} {'cond ok':>7} {'at edge':>8}")
        seen = set()
        for s in summary:                                        # sorted: best first within (bits, quantizer)
            if (s["predictor"], s["bits"], s["quantizer"]) in seen:
                continue
            seen.add((s["predictor"], s["bits"], s["quantizer"]))
            edge = ""
            grid = fixed.get(s["quantizer"])
            if grid and len(grid) > 1:
                v = json.loads(s["qparam"])
                edge = "lowest V" if v == min(grid) else "highest V" if v == max(grid) else ""
            print(f"{s['predictor']:>9} {s['bits']:>4} {s['quantizer']:>9} {s['candidate']:>16} {s['n_files']:>5} {s['pooled_snr_db']:>10.2f} "
                  f"{s['mean_snr_db']:>9.2f} {s['min_snr_db']:>8.2f} {s['pooled_pred_gain_db']:>9.2f} "
                  f"{s['mean_outer_fraction']:>6.3f} {str(s['cond_in_range']):>7} {edge:>8}")


if __name__ == "__main__":
    main()
