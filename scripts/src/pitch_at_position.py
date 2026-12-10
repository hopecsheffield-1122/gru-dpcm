"""Tap-split slide: is the comb in the full taps the pitch of the speech?

Reads one gru_jacobian.py run: the .npz and the _run.json beside it. No model
is loaded and no coder is run. The taps of that run are the "full" taps of
gru_tap_split.py (that script stops if the two differ).

Position: the active position with the largest reference RMS, which is
gru_tap_split.py's rule for the position its lower panels show
("figure_position_rule" in its _run.json); or --at SECONDS (nearest position).

Printed:
  pitch lag    the lag, between LAG_LO and LAG_HI samples, with the largest
               normalized autocorrelation of the WIN samples before the
               position (mean removed), for the reconstruction xr (what the
               GRU is fed) and for the reference x. The autocorrelation
               method of pitch detection (Rabiner, IEEE Trans. ASSP 25(1),
               1977: cited from memory, not read for this script).
  taps         the taps at the pitch lag and two lags either side, and the
               six largest |taps| beyond lag 15
  envelope     peaks of 20 log10 of 1/|A| of the taps
               (plot_gru_jacobian.envelope_db, as in the figures) with a
               prominence of PROM dB or more, in Hz and as multiples of
               F0 = fs / pitch lag
Choices of this script, not from a source: LAG_LO, LAG_HI (400 to 67 Hz at
8 kHz), WIN (40 ms), PROM, and "beyond lag 15".

Written 2026-12-01. Run in the chat that wrote it on the .npz and _run.json
Hope uploaded; that is a check, not a result.

Command (from ~/speech_final):
  python3 scripts/src/pitch_at_position.py results/gru_jacobian/stateful_iter1_h48_norm_a099/84-121123-0000_jayant4_K120.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_gru_jacobian as pj  # noqa: E402

LAG_LO, LAG_HI, WIN, PROM = 20, 120, 320, 3.0


def pitch_lag(sig, k):
    s = sig[k - WIN:k] - np.mean(sig[k - WIN:k])
    r = np.correlate(s, s, "full")[WIN - 1:]
    r = r / r[0]
    lag = LAG_LO + int(np.argmax(r[LAG_LO:LAG_HI + 1]))
    return lag, float(r[lag])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--at", type=float, help="seconds; the nearest position is used")
    args = ap.parse_args()
    npz = Path(args.npz)
    run = json.loads(npz.with_name(npz.stem + "_run.json").read_text())
    fs = run["fs"]
    with np.load(npz) as z:
        n, taps, x, xr, ref_rms = (z[k] for k in ("n", "taps", "x", "xr", "ref_rms"))
    act = ref_rms >= float(run["active_rms"])
    i = int(np.argmin(np.abs(n / fs - args.at))) if args.at is not None else int(np.flatnonzero(act)[np.argmax(ref_rms[act])])
    k = int(n[i])
    if k < WIN:
        sys.exit(f"position {k} is less than {WIN} samples into the file")
    print(f"{npz.name}: {run['model']}; position {k} = {k / fs:.3f} s, reference RMS {ref_rms[i]:.4f}")
    for name, sig in (("reconstruction xr", xr), ("reference x", x)):
        lag, r = pitch_lag(sig, k)
        print(f"pitch lag of the {name}: {lag} samples = {fs / lag:.0f} Hz (autocorrelation {r:.2f})")
    lag, _ = pitch_lag(xr, k)
    f0, t = fs / lag, taps[i]
    print("taps at lags", ", ".join(f"{j}: {t[j - 1]:+.3f}" for j in range(lag - 2, lag + 3)))
    big = 15 + np.argsort(-np.abs(t[15:]))[:6]
    print("six largest |taps| beyond lag 15:", ", ".join(f"lag {j + 1}: {t[j]:+.3f}" for j in big))
    env = pj.envelope_db(t)[0]
    freq = np.arange(len(env)) * fs / (2 * (len(env) - 1))
    pk, _ = find_peaks(env, prominence=PROM)
    print(f"envelope peaks (prominence >= {PROM:g} dB), Hz:      ", ", ".join(f"{f:.0f}" for f in freq[pk]))
    print(f"the same as multiples of F0 = {f0:.0f} Hz:", ", ".join(f"{f / f0:.2f}" for f in freq[pk]))


if __name__ == "__main__":
    main()
