"""Gates slide: do the gates and memory lengths move with the recording's
background before the speech starts?

Reads one gru_gates.py run: the .npz and the _run.json beside it. No model is
loaded and no coder is run.

Two spans of the run's stretch are compared (seconds from the start of the
file): --quiet, before the speech starts, and --voiced. The defaults are for
84-121123-0000, 0.475 to 0.725 s, and are choices of this script, not from a
source: quiet 0.475 to 0.535 s, voiced 0.575 to 0.675 s (inside the voiced
windows gates_pitch_check.py reports for that run).

Printed for each span:
  reference RMS       RMS of x, with the floor of the level (config.norm.floor
                      of the run record) beside it
  level               median of the level g
  input RMS           RMS of the GRU's sample input xr(n-1) / g(n), as
                      gru_gates.stateful_gates feeds it
  SNR                 10 log10(sum x^2 / sum (xr - x)^2) over the span
  memory              -1 / ln(w), w = the run's old_state_weight (gru_gates.py).
                      Units whose median memory is under 3 samples, and over
                      100. Swing: the standard deviation over time of
                      log10(memory) for each unit, then the median over the
                      units, given as a factor (10 to that power).
  z and the input     for each unit, the squared correlation coefficient
                      between z(n) and the two parts of the previous input
                      sample, x(n-1) / g(n) and (xr - x)(n-1) / g(n): the
                      recording and the quantization error. Median over the
                      units. Previous sample only and linear: a rough measure.
"3 samples", "100 samples" and the swing measure are this script's own.

Written 2026-12-01. Run in the chat that wrote it on the .npz and _run.json
Hope uploaded; that is a check, not a result.

Command (from ~/speech_final):
  python3 scripts/src/gates_background_check.py results/gru_gates/stateful_iter1_h48_norm_a099/84-121123-0000_jayant4_0.475-0.725s.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--quiet", type=float, nargs=2, default=(0.475, 0.535))
    ap.add_argument("--voiced", type=float, nargs=2, default=(0.575, 0.675))
    args = ap.parse_args()
    npz = Path(args.npz)
    run = json.loads(npz.with_name(npz.stem + "_run.json").read_text())
    fs, floor = run["fs"], float(run["config"]["norm"]["floor"])
    with np.load(npz) as f:
        s, z, w, x, xr, level = (f[k] for k in ("sample", "z", "old_state_weight", "x", "xr", "level"))
    t = s / fs
    mem = -1.0 / np.log(np.clip(w, 1e-300, 1 - 1e-16))
    e = xr - x
    idx = np.arange(1, len(s))                                   # the first sample of the stretch has no previous sample in the file
    print(f"{npz.name}: {z.shape[1]} units; floor of the level {floor:g}")
    for name, (t0, t1) in (("quiet", args.quiet), ("voiced", args.voiced)):
        m = idx[(t[idx] >= t0) & (t[idx] < t1)]
        u_x, u_e = x[m - 1] / level[m], e[m - 1] / level[m]
        med = np.median(mem[m], axis=0)
        swing = 10 ** np.median(np.log10(mem[m]).std(axis=0))
        moving = [k for k in range(z.shape[1]) if z[m, k].std() > 1e-12]
        r2 = lambda v: float(np.median([np.corrcoef(z[m, k], v)[0, 1] ** 2 for k in moving]))
        print(f"{name}, {t0:.3f} to {t1:.3f} s ({len(m)} samples)\n"
              f"  reference RMS {np.sqrt(np.mean(x[m] ** 2)):.2e} (floor {floor:.2e}); level median {np.median(level[m]):.2e}; "
              f"input RMS {np.sqrt(np.mean((xr[m - 1] / level[m]) ** 2)):.2f}; SNR {10 * np.log10(np.sum(x[m] ** 2) / np.sum(e[m] ** 2)):.1f} dB\n"
              f"  memory: {int((med < 3).sum())} units under 3 samples, {int((med > 100).sum())} over 100; swing over time x{swing:.2f}\n"
              f"  z and the previous input sample, share of z's movement (r^2, median over units): recording {r2(u_x):.3f}, quantization error {r2(u_e):.3f}")


if __name__ == "__main__":
    main()
