"""Envelope slide: are the GRU's inputs pinned at the silent positions, and how
much does each envelope move there?

Reads one gru_jacobian.py run: the .npz and the _run.json beside it. No model
is loaded and no coder is run.

Question (Hope, 2026-12-01): in silence the GRU's envelope holds steady while
the backward LPC envelope is erratic. Is that because of the limits on the
gain-normalized model's inputs?

  silent position   not active by the run's own rule (_run.json "active_rule"):
                    reference RMS of the 128 samples before n below "active_rms"
  level at floor    the run's "level" equals config.norm.floor of the run record
                    (the lower limit of g, gru_predictor.norm_level_step)
  step at minimum   the step used for sample n equals quantizers.Law(...).step_min
                    for the run's quantizer, bits and qparam (jayant: 1 LSB)

Envelopes: plot_gru_jacobian.envelope_db, the function the envelope figure
uses, for the GRU's taps (level held) and for the backward LPC coefficients
of the same run.
  variation over time   for a group of positions: the log spectral distance
                        (plot_gru_jacobian.lsd) of each position's envelope
                        from the group's mean envelope, then the RMS over the
                        positions. 0 = the envelope is the same at every
                        position of the group.
  peak to valley        largest minus smallest value of one position's
                        envelope over frequency; the median over the group.
Both are this script's own summaries, not from a source.

Written 2026-12-01. Run in the chat that wrote it on the .npz and _run.json
Hope uploaded; that is a check, not a result.

Command (from ~/speech_final):
  python3 scripts/src/jacobian_silence_check.py results/gru_jacobian/stateful_iter1_h48_norm_a099/84-121123-0000_jayant4_K120.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_gru_jacobian as pj  # noqa: E402
import quantizers as q  # noqa: E402


def main():
    npz = Path(sys.argv[1])
    run = json.loads(npz.with_name(npz.stem + "_run.json").read_text())
    norm = run["config"].get("norm")
    if not norm:
        sys.exit("this run is not of a gain-normalized model: there is no level")
    floor, active_rms = float(norm["floor"]), float(run["active_rms"])
    step_min = q.Law(run["quantizer"], run["bits"], run["qparam"]).step_min
    with np.load(npz) as z:
        n, taps, a_b, level, step, ref_rms = (z[k] for k in ("n", "taps", "a_backward", "level", "step", "ref_rms"))
    act = ref_rms >= active_rms
    at_floor, at_min = level == floor, step[n] == step_min
    env_g, env_b = pj.envelope_db(taps), pj.envelope_db(a_b)

    def variation(env, m):
        return float(np.sqrt(np.mean(pj.lsd(env[m], env[m].mean(axis=0)) ** 2)))

    def peak_to_valley(env, m):
        return float(np.median(env[m].max(axis=1) - env[m].min(axis=1)))

    print(f"{npz.name}: {run['model']}, {run['quantizer']} {run['bits']} bits; floor {floor:g}, step minimum {step_min:.6g}")
    for name, m in (("silent", ~act), ("active", act)):
        print(f"{name} positions: {int(m.sum())}\n"
              f"  level at the floor: {int(at_floor[m].sum())}; step at its minimum: {int(at_min[m].sum())}; both: {int((at_floor & at_min)[m].sum())}\n"
              f"  GRU envelope           variation over time {variation(env_g, m):.2f} dB; peak to valley {peak_to_valley(env_g, m):.1f} dB\n"
              f"  backward LPC envelope  variation over time {variation(env_b, m):.2f} dB; peak to valley {peak_to_valley(env_b, m):.1f} dB")
    rest = ~act & ~(at_floor & at_min)
    print("silent positions without both limits, time in s:", ", ".join(f"{t:.3f}" for t in n[rest] / run["fs"]) or "none")


if __name__ == "__main__":
    main()
