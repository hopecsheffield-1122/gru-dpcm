"""8 kHz, 16-bit wav files from the LibriSpeech .flac files, with SoX.

Every .flac under SRC/<set> is converted with one SoX command and written to
the same relative path under OUT/<set>, with the extension .wav:

    sox -D <in>.flac -r <rate> -b <bits> <out>.wav

What that command does, from the manual of the SoX on Elle (SoX_ng
v14.7.0.9; `man sox` and `man soxeffect`, read 2026-11-24):
  -r <rate>   "The rate effect is invoked automatically if SoX's -r option
              specifies a rate that is different to that of the input
              file(s)."                                  (soxeffect, rate)
  rate        "If no quality option is given, the quality level used is
              `high' when processing audio". The table gives `high' a
              bandwidth of 95% and a rejection of 125 dB. "By default, all
              algorithms have a linear phase response". All but `quick' "use
              band-limited interpolation".                (soxeffect, rate)
  -D          "Disable automatic dither ... This may be useful to ensure that
              SoX produces the same output in successive runs".  (sox, -D)
              Without -D, "SoX automatically adds TPDF dither when the output
              bit-depth is less than 24" and "an effect has increased the
              effective bit-depth within the internal processing chain"; that
              dither is random, so two runs differ.     (sox, Dithering)
  -b <bits>   the output sample size.

Checked on Elle, 2026-11-24, on dev-clean/84/121123/84-121123-0000: two runs
with -D gave byte-identical files; `sox -V` showed the chain input -> rate ->
output with no dither stage.

Why this script exists (decision 2.4 in chat_log_2026-11-24.md): the 8 kHz
files used until 2026-11-24 were made on 2026-11-16 with the same command
without -D, so they carry dither that cannot be reproduced. They are replaced
by the output of this script.

Why 8 kHz: the project's sampling rate (ECEN 421 Week 1 lecture, slide 10:
A/D at 8 kHz after an anti-aliasing filter, as in G.711). The rate and the
sample size are still given on the command line; nothing has a default.

test-clean is converted here like the other sets. Converting reads the files
and measures nothing on them. The rule that test-clean is not used until the
final evaluation is about coding and measuring, and still holds.

--compare-dir DIR (leave it out to skip): after each file is written, the
file at the same relative path under DIR is read and the largest sample
difference is recorded. Used once, to compare with the 2026-11-16 files.

Output, under --out-dir:
  <set>/.../<name>.wav       the converted files
  <set>_wav_sha256.txt       SHA-256 of every wav. Check with:
                               cd <out-dir> && sha256sum -c <set>_wav_sha256.txt
  <set>_flac_sha256.txt      SHA-256 of every source .flac, paths relative to SRC
  _resample_run.json         command, SoX version, the SoX command line, the
                             effects chain SoX reports, per set the number of
                             files, samples and hours, the comparison summary,
                             SHA-256 of this script, start and end time

It refuses to start if OUT/<set> or OUT/_resample_run.json already exists.
After an interrupted run, remove the output folder and start again (the whole
conversion takes about ten minutes).

Command (from ~/speech_final):
  python3 scripts/src/resample_librispeech.py --src-dir data/LibriSpeech --out-dir data/wav8k --split dev-clean test-clean train-clean-100 --rate 8000 --bits 16 --jobs 8 --compare-dir data/wav8k_dithered_2026-11-16
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SOX = "sox"
MANUAL = {
    "rate invoked by -r": "soxeffect(7), rate: 'The rate effect is invoked automatically if SoX's -r option "
                          "specifies a rate that is different to that of the input file(s).'",
    "rate default quality": "soxeffect(7), rate: 'If no quality option is given, the quality level used is `high' "
                            "when processing audio'; table: high, bandwidth 95%, rejection 125 dB; 'By default, "
                            "all algorithms have a linear phase response'",
    "-D": "sox(1): 'Disable automatic dither ... This may be useful to ensure that SoX produces the same output "
          "in successive runs'",
}


def sox_args(src, dst, rate, bits):
    """The one SoX command of this script."""
    return [SOX, "-D", str(src), "-r", str(rate), "-b", str(bits), str(dst)]   # -D: no dither (sox(1), -D); -r: rate effect (soxeffect(7))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def convert(job):
    """One file: convert, check the result, hash input and output, compare if asked."""
    src, dst, rate, bits, cmp_path = job
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(sox_args(src, dst, rate, bits), capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"sox failed on {src}: {done.stderr.strip()}")
    fs, x = wavfile.read(dst)
    if fs != rate or x.ndim != 1 or x.dtype.itemsize * 8 != bits:
        raise ValueError(f"{dst}: expected {rate} Hz, {bits}-bit, mono; got {fs} Hz, {x.dtype}, shape {x.shape}")
    diff = None
    if cmp_path is not None:
        if not Path(cmp_path).is_file():
            diff = "missing"
        else:
            fs_old, y = wavfile.read(cmp_path)
            if fs_old != fs or y.shape != x.shape:
                diff = "different length or rate"
            else:
                diff = int(np.max(np.abs(x.astype(np.int64) - y.astype(np.int64)))) if len(x) else 0
    return sha256(dst), sha256(src), int(len(x)), diff


def main():
    ap = argparse.ArgumentParser(description="Convert LibriSpeech .flac files to wav with SoX, without dither.")
    ap.add_argument("--src-dir", required=True, help="folder that holds the sets, e.g. data/LibriSpeech")
    ap.add_argument("--out-dir", required=True, help="output folder; the sets are written under it")
    ap.add_argument("--split", required=True, nargs="+", help="set names, e.g. dev-clean test-clean train-clean-100")
    ap.add_argument("--rate", required=True, type=int, help="output sampling rate in Hz")
    ap.add_argument("--bits", required=True, type=int, help="output sample size in bits")
    ap.add_argument("--jobs", required=True, type=int, help="worker processes")
    ap.add_argument("--compare-dir", help="folder with earlier files at the same relative paths; leave out to skip")
    args = ap.parse_args()

    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    if len(set(args.split)) != len(args.split):
        ap.error("--split: each set once")
    src_dir, out_dir = Path(args.src_dir), Path(args.out_dir)
    cmp_dir = Path(args.compare_dir) if args.compare_dir else None
    if cmp_dir is not None and not cmp_dir.is_dir():
        ap.error(f"--compare-dir {args.compare_dir}: not a directory")
    run_json = out_dir / "_resample_run.json"
    if run_json.exists():
        ap.error(f"{run_json} exists; this script does not overwrite, use another --out-dir")
    for s in args.split:
        if not (src_dir / s).is_dir():
            ap.error(f"{src_dir / s}: not a directory")
        if (out_dir / s).exists():
            ap.error(f"{out_dir / s} exists; this script does not overwrite, move it away or use another --out-dir")

    try:
        version = subprocess.run([SOX, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        ap.error(f"cannot run `{SOX} --version`: {e}")

    flacs = {s: sorted((src_dir / s).rglob("*.flac")) for s in args.split}
    for s, fl in flacs.items():
        if not fl:
            ap.error(f"{src_dir / s}: no .flac files found")
    out_dir.mkdir(parents=True, exist_ok=True)

    # what SoX itself says it does, for the record: the effects chain of one conversion
    first = flacs[args.split[0]][0]
    fd, probe = tempfile.mkstemp(suffix=".wav", dir=out_dir)
    os.close(fd)
    try:
        cmd = sox_args(first, probe, args.rate, args.bits)
        shown = subprocess.run([cmd[0], "-V"] + cmd[1:], capture_output=True, text=True)
        if shown.returncode != 0:
            ap.error(f"sox failed on {first}: {shown.stderr.strip()}")
        chain = [ln.strip() for ln in shown.stderr.splitlines() if "effects chain" in ln]
    finally:
        os.unlink(probe)
    if any("dither" in ln for ln in chain):
        ap.error(f"SoX reports a dither stage although -D was given: {chain}")

    t0 = time.time()
    run = {"command": " ".join(sys.argv), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
           "sox_version": version, "sox_command": " ".join(sox_args("<in>.flac", "<out>.wav", args.rate, args.bits)),
           "sox_effects_chain": chain, "effects_chain_file": str(first), "manual": MANUAL,
           "src_dir": args.src_dir, "out_dir": args.out_dir, "rate": args.rate, "bits": args.bits,
           "compare_dir": args.compare_dir,
           "source_sha256": {"resample_librispeech.py": sha256(__file__)}, "sets": {}}
    print(f"{version}\n{run['sox_command']}\n" + "\n".join(chain))

    with Pool(args.jobs) as pool:
        for s in args.split:
            rels = [f.relative_to(src_dir) for f in flacs[s]]                # <set>/<speaker>/<chapter>/<name>.flac
            jobs = [(str(f), str(out_dir / r.with_suffix(".wav")), args.rate, args.bits,
                     None if cmp_dir is None else str(cmp_dir / r.with_suffix(".wav")))
                    for f, r in zip(flacs[s], rels)]
            res = pool.map(convert, jobs, chunksize=16)                      # pool.map keeps file order
            (out_dir / f"{s}_wav_sha256.txt").write_text(
                "".join(f"{h[0]}  {r.with_suffix('.wav').as_posix()}\n" for h, r in zip(res, rels)))
            (out_dir / f"{s}_flac_sha256.txt").write_text(
                "".join(f"{h[1]}  {r.as_posix()}\n" for h, r in zip(res, rels)))
            n_samples = sum(h[2] for h in res)
            info = {"n_files": len(res), "n_samples": n_samples, "hours": n_samples / args.rate / 3600}
            line = f"{s}: {len(res)} files, {n_samples} samples, {info['hours']:.2f} hours"
            if cmp_dir is not None:
                diffs = [h[3] for h in res]
                counts = {}
                for d in diffs:
                    key = d if isinstance(d, str) else f"largest difference {d}"
                    counts[key] = counts.get(key, 0) + 1
                info["compare"] = dict(sorted(counts.items()))
                line += "\n  against " + str(cmp_dir / s) + ": " + ", ".join(f"{k}: {v} files" for k, v in sorted(counts.items()))
            run["sets"][s] = info
            print(line, flush=True)

    run["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run["seconds"] = round(time.time() - t0, 1)
    run_json.write_text(json.dumps(run, indent=1))
    print(f"wrote {run_json} and the SHA-256 lists in {out_dir}  ({run['seconds']} s)")


if __name__ == "__main__":
    main()
