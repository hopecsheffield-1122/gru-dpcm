"""Step and level slide: how closely does the step follow the level, and how
much does the prediction depend on the step it is told?

Reads one gru_jacobian.py run of a gain-normalized model: the .npz and the
_run.json beside it. No model is loaded and no coder is run.

Active positions: the run's own rule ("active_rule" in _run.json).
Printed, over the active positions:
  step and level   correlation coefficient between log2(step) and log2(level);
                   the spread of the level and of step / level, each as the
                   factor between its 10th and 90th percentile and between its
                   smallest and largest value; the median of step / level
  step sensitivity the run's step_sens (d xe / d log2(step) through the
                   conditioning of sample n) and the sum of step_sens_lag over
                   its lags (the step doubled at all of the last K samples
                   together), each as RMS divided by the RMS of the prediction
                   xe: the change of the prediction per doubling of the step,
                   as a fraction of the prediction's size
  for scale        the median of |tap 1| x step / level: how far the
                   prediction moves, relative to the level, when the previous
                   reconstructed sample moves by one quantizer step; and the
                   median of |step_sens| / level, the same for a doubling of
                   the step
The comparison "one quantizer step of the previous sample" is this script's
own choice of yardstick, not from a source.

Written 2026-12-01. Run in the chat that wrote it on the .npz and _run.json
Hope uploaded; that is a check, not a result.

Command (from ~/speech_final):
  python3 scripts/src/step_conditioning_check.py results/gru_jacobian/stateful_iter1_h48_norm_a099/84-121123-0000_jayant4_K120.npz
"""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    npz = Path(sys.argv[1])
    run = json.loads(npz.with_name(npz.stem + "_run.json").read_text())
    with np.load(npz) as f:
        if "level" not in f.files:
            sys.exit("this run is not of a gain-normalized model: there is no level")
        n, xe, sens, sens_lag, level, step, ref_rms, taps = (f[k] for k in ("n", "xe", "step_sens", "step_sens_lag", "level", "step", "ref_rms", "taps"))
    act = ref_rms >= float(run["active_rms"])
    st, lv = step[n][act], level[act]
    ratio = st / lv
    rms = lambda v: float(np.sqrt(np.mean(v ** 2)))
    spread = lambda v: (float(np.percentile(v, 90) / np.percentile(v, 10)), float(v.max() / v.min()))
    k = sens_lag.shape[1]
    print(f"{npz.name}: {run['model']}, {run['quantizer']} {run['bits']} bits; active positions {int(act.sum())} of {len(n)}")
    print(f"step and level: correlation of log2(step) with log2(level) {np.corrcoef(np.log2(st), np.log2(lv))[0, 1]:.3f}")
    print("  level:        10th to 90th percentile a factor of %.1f; smallest to largest a factor of %.0f" % spread(lv))
    print("  step / level: 10th to 90th percentile a factor of %.1f; smallest to largest a factor of %.0f; median %.4f (1 / %.1f)"
          % (*spread(ratio), np.median(ratio), 1 / np.median(ratio)))
    print(f"step sensitivity, per doubling of the step, as a fraction of the prediction's RMS:\n"
          f"  step of sample n only {rms(sens[act]) / rms(xe[act]):.4f}; step of all of the last {k} samples {rms(sens_lag[act].sum(axis=1)) / rms(xe[act]):.4f}")
    print(f"for scale, relative to the level (median): previous sample moved by one quantizer step {np.median(np.abs(taps[act][:, 0]) * st / lv):.4f}; "
          f"step doubled {np.median(np.abs(sens[act]) / lv):.4f}")


if __name__ == "__main__":
    main()
