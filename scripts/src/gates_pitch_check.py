"""Gates slide: do the gates repeat at the pitch period, and does the update
gate follow the signal level?

Reads one gru_gates.py run: the .npz and the _run.json beside it (for fs).
No model is loaded and no coder is run.

Part 1, per window of WIN samples (hop HOP) over the stretch of the run:
  pitch lag   the lag, LAG_LO to LAG_HI samples, with the largest normalized
              autocorrelation of the reconstruction xr in the window (mean
              removed), and that autocorrelation. A window counts as voiced
              when it is VOICED or more.
  r, z        the number of the hidden units whose gate, treated the same
              way, has its largest autocorrelation within TOL samples of the
              pitch lag, with a value of UNIT_AC or more
  mean z      the update gate averaged over the window and the units
  log2 level  log2 of the level g, averaged over the window
Part 2, over the samples from the start of the first voiced window to the end
of the last: for each unit, the correlation coefficient between z and
log2(level), both smoothed with a moving average of SMOOTH samples (longer
than a pitch period, so the pitch-rate movement is averaged out). Printed:
how many units are below -0.5, above +0.5, and the median.

All of the constants below are choices of this script, not from a source.
The autocorrelation method of pitch detection: Rabiner, IEEE Trans. ASSP
25(1), 1977 (cited from memory, not read for this script).

Written 2026-12-01. Run in the chat that wrote it on the .npz and _run.json
Hope uploaded; that is a check, not a result.

Command (from ~/speech_final):
  python3 scripts/src/gates_pitch_check.py results/gru_gates/stateful_iter1_h48_norm_a099/84-121123-0000_jayant4_0.475-0.725s.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

WIN, HOP = 320, 160                 # 40 ms windows, 20 ms apart at 8 kHz
LAG_LO, LAG_HI = 15, 80             # 533 to 100 Hz at 8 kHz
VOICED, UNIT_AC, TOL = 0.5, 0.5, 1
SMOOTH = 32


def repeat_lag(v):
    """(lag of the largest normalized autocorrelation in LAG_LO..LAG_HI, its value); (0, 0) for a constant."""
    v = v - v.mean()
    e = float(np.dot(v, v))
    if e <= 1e-20:
        return 0, 0.0
    a = np.correlate(v, v, "full")[len(v) - 1:] / e
    lag = LAG_LO + int(np.argmax(a[LAG_LO:LAG_HI + 1]))
    return lag, float(a[lag])


def main():
    npz = Path(sys.argv[1])
    fs = json.loads(npz.with_name(npz.stem + "_run.json").read_text())["fs"]
    with np.load(npz) as f:
        s, r, z, xr, level = (f[k] for k in ("sample", "r", "z", "xr", "level"))
    units = r.shape[1]
    print(f"{npz.name}: samples {s[0]} to {s[-1]}, {units} units")
    print("window (s)       pitch lag      autocorr   r units   z units   mean z   log2 level")
    voiced = []
    for i0 in range(0, len(s) - WIN + 1, HOP):
        i1 = i0 + WIN
        lag, ac = repeat_lag(xr[i0:i1])
        count = lambda g: sum(abs(l - lag) <= TOL and a >= UNIT_AC for l, a in (repeat_lag(g[i0:i1, u]) for u in range(units)))
        if ac >= VOICED:
            voiced.append((i0, i1))
        print(f"{s[i0] / fs:.3f} to {(s[i1 - 1] + 1) / fs:.3f}   {lag:2d} ({fs / lag:3.0f} Hz)    {ac:5.2f} {'v' if ac >= VOICED else ' '}   "
              f"{count(r):2d} of {units}  {count(z):2d} of {units}   {z[i0:i1].mean():.3f}   {np.log2(level[i0:i1]).mean():7.2f}")
    if not voiced:
        sys.exit("no voiced window: part 2 is not computed")
    a, b = voiced[0][0], voiced[-1][1]
    box = np.ones(SMOOTH) / SMOOTH
    ll = np.convolve(np.log2(level[a:b]), box, "valid")
    c = np.array([np.corrcoef(np.convolve(z[a:b, u], box, "valid"), ll)[0, 1] for u in range(units)])
    print(f"voiced windows (v): {len(voiced)}, {s[a] / fs:.3f} to {(s[b - 1] + 1) / fs:.3f} s")
    print(f"z against log2(level) there, per unit, both smoothed over {SMOOTH} samples: "
          f"{int((c < -0.5).sum())} units below -0.5, {int((c > 0.5).sum())} above +0.5, median {np.median(c):+.2f}")


if __name__ == "__main__":
    main()
