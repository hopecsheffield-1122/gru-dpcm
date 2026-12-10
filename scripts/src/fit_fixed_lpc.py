"""Fixed (time-invariant) LPC coefficients, fitted once from a set of wav files.

Method: Sayood, Introduction to Data Compression, 3rd ed., Sec. 11.4,
Example 11.4.1 (pp. 334-335):
  1. estimate the autocorrelation of the ORIGINAL signal x, Eq. (11.35):
         Rxx(k) = 1/(M-k) * sum_{i=1}^{M-k} x_i x_{i+k}
  2. build R (Eq. 11.31) and P (Eq. 11.33) and solve  A = R^-1 P  (Eq. 11.34)
  3. report the ratio of the source variance to the residual variance for
     each order (Example 11.4.1, p. 335: 2.04, 3.37, 6.28 for orders 1, 2, 3)

Many files: Sayood's example has one sequence of M data points. The files are
joined end to end, in sorted path order, into ONE sequence, and Eq. (11.35) is
applied to that sequence exactly as printed: M is the total number of samples
and the sum runs over every pair x_i, x_{i+k} of the joined sequence,
including the pairs that straddle two files. Fitting one fixed predictor to
one body of speech is what the literature does: Sayood Example 11.4.1 (one
segment); Honig & Messerschmitt (1982), IEEE Trans. Commun. COM-30(7),
Sec. II-B ("long-term statistics" of the input speech file); McDonald (1966),
BSTJ 45(7), pp. 1132-1134 (one tape of speech). None of them gives a rule for
combining separate recordings, so none is used here.

The residual for the variance ratio is the residual of the same joined
sequence, from the original signal with no quantizer, as in the example.
Not stated in Sayood: what the predictor sees before the first sample of the
sequence. Zeros are used (G.728 Table 2 start-up, as in lpc_predictor._past).
That touches the first <order> samples of the whole sequence only.

Every order is solved on its own from the same Rxx values, so the coefficient
vector for order 3 is not the first 3 values of the vector for order 10.

Nothing has a default. Outputs:
  OUT.npz        one vector per order, key "order_<N>", lag 1 first. This is
                 the file dpcm_structure.py takes as --coefs, with --key order_<N>
  OUT_run.json   command, file list, SHA-256 of this script, Rxx, and for each
                 order the coefficients, variance ratio and the same in dB

Example (from ~/speech_final):
  python3 scripts/src/fit_fixed_lpc.py --data-dir data/wav8k/train-clean-100 --all-files --out results/fixed_lpc/fixed_lpc_train_joined.npz --order 1 2 3 4 8 10 16 32 50 --jobs 8
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                                         # one numpy thread per worker; must be set before numpy is imported.
                                                                 # Without it np.dot on a whole file starts a thread pool in every worker.
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter


def load(wav):
    fs, x16 = wavfile.read(wav)
    if x16.dtype != np.int16 or x16.ndim != 1:
        raise ValueError(f"{wav}: expected 16-bit mono")
    return int(fs), x16.astype(np.float64) / 32768.0             # same scaling as the sweep scripts


def lag_sums(job):
    """One file: sum_i x_i x_{i+k} for the pairs inside the file, k = 0..max_lag, plus its first and last max_lag samples."""
    wav, max_lag = job
    fs, x = load(wav)
    m = len(x)
    if m <= max_lag:
        raise ValueError(f"{wav}: {m} samples, need more than the largest order {max_lag}")
    s = np.array([np.dot(x[:m - k], x[k:]) for k in range(max_lag + 1)])
    return fs, m, s, float(np.sum(x)), x[:max_lag].copy(), x[m - max_lag:].copy()


def residual_sums(job):
    """One file: sum of e and of e^2 for each coefficient vector, e(n) = x(n) - sum_k a_k x(n-k),
    where the samples before the file are the end of the previous file in the joined sequence."""
    wav, vectors, before = job
    _, x = load(wav)
    joined = np.concatenate((before, x))
    out = []
    for a in vectors:
        e = lfilter(np.concatenate(([1.0], -np.asarray(a))), [1.0], joined)[len(before):]
        out.append((float(np.sum(e)), float(np.dot(e, e))))
    return out


def solve(rxx, n):
    """Coefficients a_1..a_N from Rxx(0..N): A = R^-1 P, Sayood Eq. (11.34)."""
    R = np.array([[rxx[abs(i - j)] for j in range(n)] for i in range(n)])    # Eq. (11.31)
    P = rxx[1:n + 1]                                                           # Eq. (11.33)
    return np.linalg.solve(R, P)                                               # Eq. (11.34)


def main():
    ap = argparse.ArgumentParser(description="Fit fixed LPC coefficients (Sayood Example 11.4.1).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="directory searched recursively for .wav files; needs --all-files, or --n-files and --seed")
    src.add_argument("--file-list", help="text file with one wav path per line; used exactly as given")
    ap.add_argument("--all-files", action="store_true", help="with --data-dir: use every wav found")
    ap.add_argument("--n-files", type=int, help="with --data-dir: number of files drawn")
    ap.add_argument("--seed", type=int, help="with --data-dir and --n-files: seed of the draw")
    ap.add_argument("--order", type=int, nargs="+", required=True, help="predictor orders to fit")
    ap.add_argument("--out", required=True, help="output .npz; must not exist")
    ap.add_argument("--jobs", type=int, required=True, help="worker processes")
    args = ap.parse_args()

    if min(args.order) < 1 or len(set(args.order)) != len(args.order):
        ap.error("--order: each order once, and at least 1")
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    for pth in (args.data_dir, args.file_list, args.out):
        if pth is not None and ("test-clean" in str(pth) or "test-clean" in str(Path(pth).resolve())):
            ap.error(f"{pth}: test-clean is for the final evaluation only")   # handoff rule
    out_npz = Path(args.out)
    if out_npz.suffix != ".npz":
        ap.error("--out must end in .npz")
    run_json = out_npz.with_name(out_npz.stem + "_run.json")
    for p in (out_npz, run_json):
        if p.exists():
            ap.error(f"{p} exists; this script does not overwrite, use another --out")

    if args.data_dir:
        found = sorted(str(p) for p in Path(args.data_dir).rglob("*.wav"))
        if not found:
            ap.error(f"{args.data_dir}: no wav files found")
        if args.all_files:
            if args.n_files is not None or args.seed is not None:
                ap.error("--all-files takes every file; do not pass --n-files or --seed with it")
            files = found
        else:
            if args.n_files is None or args.seed is None:
                ap.error("--data-dir needs --all-files, or --n-files and --seed")
            if args.n_files < 1:
                ap.error("--n-files must be at least 1")
            if len(found) < args.n_files:
                ap.error(f"{args.data_dir}: found {len(found)} wav files, fewer than --n-files {args.n_files}")
            pick = np.random.default_rng(args.seed).choice(len(found), size=args.n_files, replace=False)
            files = [found[i] for i in sorted(pick)]             # same draw rule as the sweep scripts
    else:
        if args.all_files or args.n_files is not None or args.seed is not None:
            ap.error("--file-list is used as given; do not pass --all-files, --n-files or --seed with it")
        files = [ln.strip() for ln in Path(args.file_list).read_text().splitlines() if ln.strip()]
        missing = [f for f in files if not Path(f).is_file()]
        if missing:
            ap.error(f"--file-list: {len(missing)} file(s) not found, first: {missing[0]}")
    if len(set(files)) != len(files):
        ap.error("the file list has duplicates")
    if any("test-clean" in f or "test-clean" in str(Path(f).resolve()) for f in files):
        ap.error("the file list holds test-clean files; that set is for the final evaluation only")

    t0 = time.time()
    orders = sorted(args.order)
    max_lag = orders[-1]
    with Pool(args.jobs) as pool:
        # pass 1: autocorrelation of the original signal. pool.map keeps file order, so the sums are repeatable.
        first = pool.map(lag_sums, [(f, max_lag) for f in files], chunksize=16)
        rates = sorted({r[0] for r in first})
        if len(rates) != 1:
            ap.error(f"the files have more than one sample rate: {rates}")
        n_samples = sum(r[1] for r in first)
        s = np.sum([r[2] for r in first], axis=0)
        x_sum = sum(r[3] for r in first)
        for prev, nxt in zip(first[:-1], first[1:]):             # pairs that straddle two files of the joined sequence
            tail, head = prev[5], nxt[4]
            for k in range(1, max_lag + 1):
                s[k] += np.dot(tail[max_lag - k:], head[:k])
        rxx = s / (n_samples - np.arange(max_lag + 1))           # Sayood Eq. (11.35): 1/(M-k) * sum over the joined sequence
        vectors = [solve(rxx, n) for n in orders]                # Sayood Eq. (11.34)
        for n, a in zip(orders, vectors):
            if not np.all(np.isfinite(a)):
                ap.error(f"order {n}: the solution is not finite")
        # pass 2: residual of each order, for the variance ratio of Example 11.4.1
        before = [np.zeros(max_lag)] + [r[5] for r in first[:-1]]  # zeros before the first sample of the sequence
        second = pool.map(residual_sums, [(f, vectors, b) for f, b in zip(files, before)], chunksize=16)

    x_var = s[0] / n_samples - (x_sum / n_samples) ** 2
    per_order = {}
    print(f"{len(files)} files, {n_samples} samples ({n_samples / rates[0] / 60:.1f} min at {rates[0]} Hz)")
    print(f"{'order':>5} {'variance ratio':>15} {'dB':>7}")
    for j, (n, a) in enumerate(zip(orders, vectors)):
        e_sum = sum(r[j][0] for r in second)
        e_sq = sum(r[j][1] for r in second)
        e_var = e_sq / n_samples - (e_sum / n_samples) ** 2
        ratio = float(x_var / e_var)                             # Example 11.4.1: source variance / residual variance
        per_order[f"order_{n}"] = {"order": n, "coefficients": [float(v) for v in a],
                                   "variance_ratio": ratio, "variance_ratio_db": float(10 * np.log10(ratio))}
        print(f"{n:>5} {ratio:>15.3f} {10 * np.log10(ratio):>7.2f}")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **{f"order_{n}": a for n, a in zip(orders, vectors)})
    record = {"command": " ".join(sys.argv), "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
              "seconds": round(time.time() - t0, 1),
              "method": "Sayood 3rd ed. Example 11.4.1: files joined in the listed order into one sequence, Rxx by Eq. (11.35), A = R^-1 P by Eq. (11.34)",
              "source_sha256": {"fit_fixed_lpc.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
              "data_dir": args.data_dir, "file_list": args.file_list, "all_files": args.all_files,
              "n_files": len(files), "seed": args.seed, "fs": rates[0], "n_samples": n_samples,
              "source_variance": float(x_var), "rxx": [float(v) for v in rxx],
              "orders": per_order, "files": files}
    run_json.write_text(json.dumps(record, indent=1))
    print(f"wrote {out_npz} and {run_json}")


if __name__ == "__main__":
    main()
