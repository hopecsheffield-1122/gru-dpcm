"""GRU training data: clean and dirty histories from one coder run per setting.

For every chosen wav and every (quantizer, bits) setting:
    wav -> encode() with the chosen predictor -> keep the encoder's local
    reconstruction xr(n) and the step used for every sample
The decoder is not run here. xr is the encoder's local reconstruction (Ch5
Fig. 5.3 of Ogunfunmi & Narasimha: xr(n) = xe(n) + dq(n)), which is what the
decoder rebuilds from the codes.

Why a coder with a linear predictor makes the history (decision 2.2 in
chat_log_2026-11-24.md, 2026-11-24):
  - Sheferaw et al., EURASIP J. Audio, Speech, Music Process. 2024:6,
    Sec. 2.3 and 2.3.1, Table 1: the GRU is trained on the output of the ADPCM
    coder with its fixed predictor; the target is the original sample.
  - Khalil, IEEE Trans. Image Process. 10(11), Nov. 2001, p. 1766, Sec. II-B
    and II-C: a design made on clean data meets a mismatch in closed-loop
    operation; a fixed, pre-computed reconstruction set is the stable way to
    train for it. (Quantizer design for video; applies here by analogy.
    Authors and title to be checked against the PDF before citing.)
  - Valin, LPCNet (2019), Sec. 3.8 and Fig. 2: noisy history as the input,
    clean signal as the target. (Their noise is synthetic. Authors, title and
    year to be checked against the PDF before citing.)

No setting is written in this file. The predictor specification and every
overload level V or Jayant multiplier table are read from codec_settings.py.
Which predictor, which quantizers, which bit depths, which files and how many
are given on the command line; nothing has a default.

This is for train-clean-100 and dev-clean. Any path containing "test-clean"
is refused; that set is for the final evaluation only.

Which files (--data-dir, searched recursively for .wav, sorted by path):
  --all-files            every file, in sorted order
  --n-files N --seed S   the first N files of numpy's
                         default_rng(S).permutation(number of files found).
                         With the same seed and the same folder, the files of
                         a smaller N are the first files of a larger N, so
                         subsets of increasing size are nested. This is NOT
                         the draw of the sweep scripts (rng.choice, then
                         sorted), which does not promise nesting.
The file list is written to _run.json in draw order, so a training script can
take the first M files of a dataset built once at the largest size.

Output, under --out-dir:
  <same relative path as the wav>.npz, one per wav, float64 throughout (the
  precision the codec computes in), with these arrays:
    x                        the clean signal, int16 / 32768
    xr_<quantizer>_<bits>    the dirty history: encoder reconstruction
    step_<quantizer>_<bits>  jayant: the step used for each sample, one value
                             per sample. mulaw, alaw, uniform: one value (the
                             step never changes; the script checks that).
    meta                     JSON: source wav, fs, predictor specification,
                             and for every setting its qparam, SNR and the
                             smallest and largest step
  Alignment, for predicting sample n (the same as dpcm_structure.encode and
  gru_predictor.gru_predictor):
    target        x[n]
    history       x[:n] (clean) or xr_...[:n] (dirty)
    conditioning  quantizer, bits, and step[n], the step that is used to code
                  sample n. It depends on the codes before n only.
  No windows are cut here; the training script cuts them.

  _files.csv   one row per (file, quantizer, bits), written as each file ends
  _run.json    command, settings as read from codec_settings.py, file list in
               draw order, SHA-256 of the source files and of the fixed
               coefficient file, start and end time, why the run ended, and
               per setting the pooled SNR, the number of files below 0 dB and
               the smallest and largest step

  snr_db  10 log10( sum x^2 / sum (x - xr)^2 ), plain sums, no mean removal
          (the same measurement as the sweep scripts)
  pooled  total signal energy over total error energy across the files

Re-running with the same command continues an interrupted run: files that are
already written and listed in _files.csv are not encoded again. It refuses to
continue if the settings in _run.json differ from the command line.

Command (from ~/speech_final; 100 files is a size for trying the script out,
not the chosen dataset size):
  python3 scripts/src/make_gru_dataset.py --data-dir data/wav8k/train-clean-100 --n-files 100 --seed 0 --out-dir data/gru_dataset/check_train_100 --predictor fixed --quantizer mulaw alaw uniform jayant --bits 2 3 4 5 --jobs 8
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                                         # one numpy thread per worker, as in fit_fixed_lpc.py; set before numpy is imported
import argparse
import csv
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import codec_settings as cs
import quantizers as q
from dpcm_structure import encode

SOURCES = ("dpcm_structure.py", "quantizers.py", "lpc_predictor.py", "codec_settings.py", "make_gru_dataset.py")
ROW_FIELDS = ("file", "out", "n_samples", "fs", "quantizer", "bits", "qparam",
              "signal_energy", "error_energy", "snr_db", "step_min", "step_max")
REFUSED = "test-clean"                                           # handoff rule: test-clean is not touched until the final evaluation
PREDICTORS = ("fixed", "backward")                               # the predictors codec_settings.predictor_spec has settings for


def db(num, den):
    """10 log10(num/den); inf when den is 0 and num is not, nan when both are 0."""
    if den == 0:
        return float("nan") if num == 0 else float("inf")
    return float(10.0 * np.log10(num / den))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_one(job):
    """One wav through the encoder once per setting; writes its .npz."""
    wav, out_path, out_rel, spec, settings = job
    fs, x16 = wavfile.read(wav)
    if x16.dtype != np.int16 or x16.ndim != 1:
        raise ValueError(f"{wav}: expected 16-bit mono")
    if len(x16) == 0:
        raise ValueError(f"{wav}: no samples")
    x = x16.astype(np.float64) / 32768.0                         # same scaling as dpcm_structure.py and the sweep scripts
    sig = float(np.sum(x ** 2))

    arrays, per_setting, rows = {"x": x}, [], []
    for quantizer, bits, qparam in settings:
        trace = {}
        encode(x, quantizer, bits, qparam, spec, trace=trace)    # the codes are not kept; the decoder is not run here
        xr = trace["xr_local"]                                   # Ch5 Fig. 5.3: xr(n) = xe(n) + dq(n), the encoder's local reconstruction
        step = trace["step"]                                     # step[n] = Dequantizer.step read before sample n is coded (dpcm_structure.encode)
        name = f"{quantizer}_{bits}"
        arrays["xr_" + name] = xr
        if quantizer == "jayant":
            arrays["step_" + name] = step                        # one value per sample: the GRU conditioning needs the sequence
        else:
            if not np.all(step == step[0]):                      # quantizers.Law.next_step returns the step unchanged unless jayant
                raise ValueError(f"{wav}: the step of {quantizer} changed during the file; expected a constant")
            arrays["step_" + name] = np.float64(step[0])
        err = float(np.sum((x - xr) ** 2))
        smin, smax = float(np.min(step)), float(np.max(step))
        per_setting.append({"quantizer": quantizer, "bits": bits, "qparam": qparam,
                            "snr_db": db(sig, err), "step_min": smin, "step_max": smax})
        rows.append({"file": wav, "out": out_rel, "n_samples": len(x), "fs": int(fs),
                     "quantizer": quantizer, "bits": bits, "qparam": json.dumps(qparam),
                     "signal_energy": repr(sig), "error_energy": repr(err), "snr_db": repr(db(sig, err)),
                     "step_min": repr(smin), "step_max": repr(smax)})
    arrays["meta"] = np.array(json.dumps({"wav": wav, "fs": int(fs), "n_samples": len(x),
                                          "predictor": spec, "settings": per_setting}))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.stem + ".part.npz")       # written under another name, then renamed, so a
    np.savez(part, **arrays)                                     #   half-written file is never taken for a finished one
    os.replace(part, out_path)
    return rows


def summarize(rows, settings, n_files):
    """Per setting: pooled SNR, files below 0 dB, smallest and largest step."""
    out = []
    for quantizer, bits, qparam in settings:
        rs = sorted((r for r in rows if r["quantizer"] == quantizer and int(r["bits"]) == bits),
                    key=lambda r: r["file"])                     # fixed order, so the sums do not depend on run order
        if not rs:
            continue
        sig = sum(float(r["signal_energy"]) for r in rs)
        err = sum(float(r["error_energy"]) for r in rs)
        snrs = [float(r["snr_db"]) for r in rs]
        out.append({"quantizer": quantizer, "bits": bits, "qparam": qparam,
                    "n_files": len(rs), "complete": len(rs) == n_files,
                    "pooled_snr_db": db(sig, err), "min_snr_db": min(snrs),
                    "files_below_0_db": sum(s < 0 for s in snrs),
                    "step_min": min(float(r["step_min"]) for r in rs),
                    "step_max": max(float(r["step_max"]) for r in rs)})
    return out


def main():
    ap = argparse.ArgumentParser(description="Clean and dirty GRU training histories from one coder run per setting.")
    ap.add_argument("--data-dir", required=True, help="directory searched recursively for .wav files")
    ap.add_argument("--all-files", action="store_true", help="use every wav found")
    ap.add_argument("--n-files", type=int, help="number of files: the first N of the seeded permutation")
    ap.add_argument("--seed", type=int, help="seed of the permutation; needed with --n-files")
    ap.add_argument("--out-dir", required=True, help="output directory")
    ap.add_argument("--predictor", required=True, choices=PREDICTORS,
                    help="the coder's predictor; its settings are read from codec_settings.py")
    ap.add_argument("--quantizer", required=True, nargs="+", choices=q.QUANTIZERS)
    ap.add_argument("--bits", required=True, type=int, nargs="+", choices=cs.BITS)
    ap.add_argument("--jobs", required=True, type=int, help="worker processes")
    args = ap.parse_args()

    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    if len(set(args.quantizer)) != len(args.quantizer) or len(set(args.bits)) != len(args.bits):
        ap.error("--quantizer and --bits: each value once")
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    if REFUSED in str(data_dir) or REFUSED in str(data_dir.resolve()):
        ap.error(f"--data-dir {args.data_dir}: {REFUSED} is for the final evaluation only")
    if not data_dir.is_dir():
        ap.error(f"--data-dir {args.data_dir}: not a directory")

    found = sorted(str(p) for p in data_dir.rglob("*.wav"))
    if not found:
        ap.error(f"{args.data_dir}: no wav files found")
    if any(REFUSED in f for f in found):
        ap.error(f"{args.data_dir} contains a path with {REFUSED}; that set is for the final evaluation only")
    if args.all_files:
        if args.n_files is not None or args.seed is not None:
            ap.error("--all-files takes every file; do not pass --n-files or --seed with it")
        files, draw = found, "every wav found, sorted by path"
    else:
        if args.n_files is None or args.seed is None:
            ap.error("give --all-files, or both --n-files and --seed")
        if not 1 <= args.n_files <= len(found):
            ap.error(f"{args.data_dir}: found {len(found)} wav files; --n-files must be between 1 and that")
        order = np.random.default_rng(args.seed).permutation(len(found))   # a prefix of one permutation: nested subsets
        files = [found[i] for i in order[:args.n_files]]
        draw = f"first {args.n_files} of numpy default_rng({args.seed}).permutation({len(found)}) over the sorted paths"

    # the settings, read from codec_settings.py and nowhere else
    spec = cs.predictor_spec(args.predictor)
    settings = [(name, bits, cs.quantizer_param(args.predictor, name, bits))
                for name in args.quantizer for bits in args.bits]
    coefs_sha = None
    if spec["kind"] == "fixed":
        if not Path(spec["coefs"]).is_file():
            ap.error(f"{spec['coefs']} not found; codec_settings.py gives it relative to the repo root, so run from there")
        coefs_sha = sha256(spec["coefs"])

    out_dir.mkdir(parents=True, exist_ok=True)
    run_json, files_csv = out_dir / "_run.json", out_dir / "_files.csv"
    src_dir = Path(__file__).resolve().parent
    run_settings = {"predictor": spec, "coefs_sha256": coefs_sha, "quantizers": args.quantizer, "bits": args.bits,
                    "settings": [[name, bits, qp] for name, bits, qp in settings],
                    "dtype": "float64", "files": files,
                    "source_sha256": {s: sha256(src_dir / s) for s in SOURCES}}

    done_rows = []
    if run_json.exists() or files_csv.exists():
        if not (run_json.exists() and files_csv.exists()):
            ap.error(f"only one of {run_json} and {files_csv} exists; move them away or restore the other")
        old = json.loads(run_json.read_text())
        new = json.loads(json.dumps(run_settings))
        if old["settings"] != new:
            diff = [k for k in new if old["settings"].get(k) != new[k]]
            ap.error(f"{run_json} was made with different settings ({', '.join(diff)}); use another --out-dir")
        with open(files_csv, newline="") as f:
            rd = csv.DictReader(f)
            if tuple(rd.fieldnames or ()) != ROW_FIELDS:
                ap.error(f"{files_csv} has different columns from this version of the script; use another --out-dir")
            done_rows = list(rd)
        run = old
        run["resumed_utc"] = run.get("resumed_utc", []) + [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())]
    else:
        if any(out_dir.rglob("*.npz")):
            ap.error(f"{out_dir} already holds .npz files but no _run.json; use another --out-dir")
        run = {"command": " ".join(sys.argv), "settings": run_settings, "data_dir": args.data_dir,
               "all_files": args.all_files, "n_files": len(files), "seed": args.seed, "draw": draw,
               "n_wav_found": len(found),
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ended_utc": None,
               "reason_ended": None}
        with open(files_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=ROW_FIELDS).writeheader()
    run_json.write_text(json.dumps(run, indent=1))

    # a file is finished when its .npz exists and all of its rows are in _files.csv
    n_rows = {}
    for r in done_rows:
        n_rows[r["file"]] = n_rows.get(r["file"], 0) + 1
    out_of = {f: Path(f).relative_to(data_dir).with_suffix(".npz") for f in files}
    finished = {f for f in files if n_rows.get(f, 0) == len(settings) and (out_dir / out_of[f]).is_file()}
    rows = [r for r in done_rows if r["file"] in finished]
    if len(rows) != len(done_rows):                              # rows of a file that has to be redone are dropped
        with open(files_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
            w.writeheader()
            w.writerows(rows)
    jobs = [(f, str(out_dir / out_of[f]), str(out_of[f]), spec, settings) for f in files if f not in finished]
    print(f"{len(files)} files x {len(settings)} settings; {len(finished)} files already in {out_dir}, {len(jobs)} to do")

    reason, t0 = "completed", time.time()
    try:
        with Pool(args.jobs) as pool, open(files_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
            for i, file_rows in enumerate(pool.imap_unordered(run_one, jobs), 1):
                w.writerows(file_rows)
                f.flush()
                rows.extend(file_rows)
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

    rates = sorted({int(r["fs"]) for r in rows})
    if len(rates) > 1:
        reason = f"error: the files have more than one sample rate: {rates}"
    summary = summarize(rows, settings, len(files))
    run["reason_ended"], run["ended_utc"] = reason, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run["files_written"] = len({r["file"] for r in rows})
    run["n_samples"] = sum(int(r["n_samples"]) for r in rows) // len(settings)
    run["fs"] = rates
    run["summary"] = summary
    run_json.write_text(json.dumps(run, indent=1))

    print(f"\n{reason}. {run['files_written']}/{len(files)} files in {out_dir}\nper-file rows: {files_csv}\nrun record: {run_json}\n")
    if summary:
        print("per setting" + ("" if reason == "completed" else " (INCOMPLETE run)") + ":")
        print(f"{'quantizer':>9} {'bits':>4} {'files':>6} {'pooled SNR':>10} {'min SNR':>8} {'below 0 dB':>10} {'step min':>12} {'step max':>12}")
        for s in summary:
            print(f"{s['quantizer']:>9} {s['bits']:>4} {s['n_files']:>6} {s['pooled_snr_db']:>10.2f} {s['min_snr_db']:>8.2f} "
                  f"{s['files_below_0_db']:>10} {s['step_min']:>12.6g} {s['step_max']:>12.6g}")
    if reason.startswith("error"):
        sys.exit(1)


if __name__ == "__main__":
    main()
