"""Rerun the fixed LPC fit and the sweeps on the regenerated 8 kHz files, and
compare every result with the earlier one.

Why (decision 2.4 in chat_log_2026-11-24.md): the fit and the sweeps were run
on 8 kHz files made on 2026-11-16 with dither that cannot be reproduced. Those
files were replaced on 2026-11-24 by resample_librispeech.py (SoX, no dither).
Every file differs from its earlier version by at most 1 int16 step.

No command is written in this file. Each rerun executes the command recorded
in the earlier run's _run.json ("command"), unchanged, so the new run uses the
same arguments, the same file draw and the same output path as the earlier
one. The script file is the CURRENT one: where a script was edited after the
earlier run, the report names it, because a difference can then come from the
code as well as from the audio.

If a call of this script stops part way, call it again with a new --report:
outputs that are already complete are not run again, only compared. The earlier results must first be moved aside:

    mv results/sweeps results/sweeps_wav8k_dithered_2026-11-16
    mv results/fixed_lpc results/fixed_lpc_wav8k_dithered_2026-11-16

Order: the fit first (the fixed-predictor sweeps read its coefficients), then
the sweeps in the order given by --sweep.

Comparison, written to --report and printed:
  fit      for every order, the largest coefficient difference and the change
           in the open-loop gain (variance_ratio_db)
  sweeps   from OUT_summary.csv: the largest change in pooled, mean and
           minimum SNR over all rows, and where it occurs
           whether the best row by pooled SNR changed: per (predictor, bits,
           quantizer) for the quantizer sweeps, overall for the backward LPC
           sweeps
           from OUT.csv: per row of the summary, the number of files below
           0 dB before and after, listed where it differs
A changed ranking or count is reported, not acted on. codec_settings.py is not
read or changed here.

dev-clean and train-clean-100 only, because that is what the recorded
commands use. A recorded command that names test-clean is refused.

Command (from ~/speech_final; about 50 minutes, from the earlier run times):
  python3 scripts/src/rerun_after_resample.py --old-fixed results/fixed_lpc_wav8k_dithered_2026-11-16 --fit fixed_lpc_train_joined --old-sweeps results/sweeps_wav8k_dithered_2026-11-16 --sweep backward_lpc_jayant4 backward_lpc_jayant4_b backward_lpc_jayant4_c quantizers_A quantizers_order10 quantizers_A_100 quantizers_fixed_100 quantizers_fixed_order10_100 quantizers_backward_order3_100 quantizers_backward_order10_100 --report results/rerun_compare_2026-11-24.txt
"""
import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REFUSED = "test-clean"
SNR_COLUMNS = ("pooled_snr_db", "mean_snr_db", "min_snr_db")


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def key_columns(old_rows, new_rows):
    """The columns that name one row, kept to those present in BOTH files.
    The earliest quantizer sweeps were made before sweep_quantizers.py had a
    `predictor` column (it was added with the fixed predictor), so their files
    are matched on (bits, quantizer, candidate). That is only safe when the new
    file holds a single predictor, which is checked."""
    if not old_rows or not new_rows:
        raise SystemExit("cannot match rows: one of the two files has no rows")
    if "candidate" in old_rows[0]:
        wanted = ("predictor", "bits", "quantizer", "candidate")     # sweep_quantizers.py
    else:
        wanted = ("order", "frame", "window", "wncf")                # sweep_backward_lpc.py
    keys = tuple(c for c in wanted if c in old_rows[0] and c in new_rows[0])
    dropped = [c for c in wanted if c not in keys]
    if dropped and len({r.get("predictor") for r in new_rows}) > 1:
        raise SystemExit(f"cannot match rows: column(s) {dropped} are missing from one file and the new file has several predictors")
    for label, rows in (("earlier", old_rows), ("new", new_rows)):   # whichever column was dropped: the remaining ones must still name one row each
        if len({tuple(r[c] for c in keys) for r in rows}) != len(rows):
            raise SystemExit(f"cannot match rows: in the {label} file the columns {list(keys)} do not name one row each")
    return keys, dropped


def recorded_command(run_json):
    """The earlier run's command as an argument list, and where its output went."""
    cmd = shlex.split(json.loads(Path(run_json).read_text())["command"])
    if not Path(cmd[0]).is_file():
        raise SystemExit(f"{run_json}: recorded script {cmd[0]} not found from here; run from the repo root")
    if any(REFUSED in a for a in cmd):
        raise SystemExit(f"{run_json}: the recorded command names {REFUSED}; refused")
    return cmd, Path(cmd[cmd.index("--out") + 1])


def run(cmd, say):
    say(f"\n$ python3 {' '.join(cmd)}")
    t0 = time.time()
    done = subprocess.run([sys.executable] + cmd)
    if done.returncode != 0:
        raise SystemExit(f"the command failed with exit code {done.returncode}; stopped")
    say(f"  finished in {time.time() - t0:.0f} s")


def compare_fit(old_npz, new_npz, say):
    old, new = np.load(old_npz), np.load(new_npz)
    old_run = json.loads(Path(str(old_npz)[:-4] + "_run.json").read_text())["orders"]
    new_run = json.loads(Path(str(new_npz)[:-4] + "_run.json").read_text())["orders"]
    if sorted(old.files) != sorted(new.files):
        say(f"  DIFFERENT KEYS: before {sorted(old.files)}, after {sorted(new.files)}")
    say(f"  {'key':>10} {'largest coefficient change':>27} {'gain before (dB)':>17} {'gain after (dB)':>16}")
    for k in sorted(set(old.files) & set(new.files), key=lambda s: int(s.split("_")[1])):
        say(f"  {k:>10} {float(np.max(np.abs(old[k] - new[k]))):>27.3e} "
            f"{old_run[k]['variance_ratio_db']:>17.4f} {new_run[k]['variance_ratio_db']:>16.4f}")


def below_zero(rows, keys):
    count = {}
    for r in rows:
        k = tuple(r[c] for c in keys)
        count[k] = count.get(k, 0) + (float(r["snr_db"]) < 0)
    return count


def compare_sweep(name, old_dir, new_dir, say):
    """Returns the number of rankings and below-0-dB counts that changed."""
    old = read_rows(old_dir / f"{name}_summary.csv")
    new = read_rows(new_dir / f"{name}_summary.csv")
    keys, dropped = key_columns(old, new)
    if dropped:
        say(f"  the earlier file has no column {dropped}; rows matched on {list(keys)}")
    sha_old = json.loads((old_dir / f"{name}_run.json").read_text()).get("settings", {}).get("source_sha256")
    sha_new = json.loads((new_dir / f"{name}_run.json").read_text()).get("settings", {}).get("source_sha256")
    if not sha_old or not sha_new:
        say("  source files changed since the earlier run: not recorded in one of the run records")
    else:
        edited = sorted(f for f in sha_new if sha_old.get(f) != sha_new[f])
        say("  source files changed since the earlier run: " + (", ".join(edited) if edited else "none"))
    o = {tuple(r[c] for c in keys): r for r in old}
    n = {tuple(r[c] for c in keys): r for r in new}
    both = [k for k in o if k in n]
    say(f"  rows: {len(o)} before, {len(n)} after, {len(both)} in both")
    if len(both) != len(o) or len(both) != len(n):
        say("  ROWS DO NOT MATCH")
    for col in SNR_COLUMNS:
        d = {k: float(n[k][col]) - float(o[k][col]) for k in both
             if np.isfinite(float(o[k][col])) and np.isfinite(float(n[k][col]))}
        if d:
            worst = max(d, key=lambda k: abs(d[k]))
            say(f"  largest change in {col:<14} {d[worst]:+.4f} dB at {dict(zip(keys, worst))}")

    changed = 0
    group = (lambda k: k[:-1]) if "candidate" in keys else (lambda k: ())      # every key but the candidate, or one group
    best_old, best_new = {}, {}
    for table, best in ((o, best_old), (n, best_new)):
        for k, r in table.items():
            v = float(r["pooled_snr_db"])
            if np.isfinite(v) and (group(k) not in best or v > best[group(k)][1]):
                best[group(k)] = (k, v)
    for g in best_old:
        if g not in best_new:                                    # a group with a best row before and none after is a change, not "unchanged"
            changed += 1
            say(f"  BEST ROW MISSING AFTER {dict(zip(keys, g))}: before {dict(zip(keys, best_old[g][0]))} {best_old[g][1]:.3f} dB")
        elif best_old[g][0] != best_new[g][0]:
            changed += 1
            say(f"  BEST ROW CHANGED {dict(zip(keys, g))}: before {dict(zip(keys, best_old[g][0]))} {best_old[g][1]:.3f} dB, "
                f"after {dict(zip(keys, best_new[g][0]))} {best_new[g][1]:.3f} dB")
    for g in best_new:
        if g not in best_old:
            changed += 1
            say(f"  BEST ROW ONLY AFTER {dict(zip(keys, g))}: after {dict(zip(keys, best_new[g][0]))} {best_new[g][1]:.3f} dB")
    groups = set(best_old) | set(best_new)
    say(f"  best row by pooled SNR: {len(groups) - changed} of {len(groups)} group(s) unchanged")

    bo = below_zero(read_rows(old_dir / f"{name}.csv"), keys)        # the per-file files have the same key columns as their summaries
    bn = below_zero(read_rows(new_dir / f"{name}.csv"), keys)
    moved = [k for k in sorted(set(bo) | set(bn)) if bo.get(k) != bn.get(k)]   # a row present on one side only counts as changed
    for k in moved:
        say(f"  FILES BELOW 0 dB CHANGED {dict(zip(keys, k))}: before {bo.get(k, 'no such row')}, after {bn.get(k, 'no such row')}")
    rows_bz = set(bo) | set(bn)
    say(f"  files below 0 dB: {len(rows_bz) - len(moved)} of {len(rows_bz)} row(s) unchanged")
    return changed + len(moved)


def main():
    ap = argparse.ArgumentParser(description="Rerun the fit and the sweeps from their recorded commands and compare.")
    ap.add_argument("--old-fixed", required=True, help="folder the earlier results/fixed_lpc was moved to")
    ap.add_argument("--fit", required=True, help="name of the fit, without .npz, e.g. fixed_lpc_train_joined")
    ap.add_argument("--old-sweeps", required=True, help="folder the earlier results/sweeps was moved to")
    ap.add_argument("--sweep", required=True, nargs="+", help="sweep names, without .csv, in the order to run")
    ap.add_argument("--report", required=True, help="text file for the comparison; must not exist")
    args = ap.parse_args()

    old_fixed, old_sweeps, report = Path(args.old_fixed), Path(args.old_sweeps), Path(args.report)
    if report.exists():
        ap.error(f"{report} exists; this script does not overwrite, use another --report")
    if len(set(args.sweep)) != len(args.sweep):
        ap.error("--sweep: each name once")

    # read every recorded command before anything is run
    fit_cmd, fit_out = recorded_command(old_fixed / f"{args.fit}_run.json")
    sweeps = [(s,) + recorded_command(old_sweeps / f"{s}_run.json") for s in args.sweep]
    for name, _, out in [(args.fit, fit_cmd, fit_out)] + sweeps:
        for old_dir in (old_fixed, old_sweeps):
            if out.parent.resolve() == old_dir.resolve():
                ap.error(f"{name}: its recorded output folder {out.parent} is the folder of the earlier results; "
                         "they must be moved aside first (see the top of this file)")

    def already_rerun(old_run_json, out):
        """True when `out` is the finished output of the same recorded command (from an earlier,
        interrupted call of this script). Anything else at that path is refused."""
        if not out.exists():
            return False
        new_run_json = out.with_name(out.stem + "_run.json")
        if not new_run_json.exists():
            ap.error(f"{out} exists without {new_run_json}; move it away")
        old_r, new_r = json.loads(Path(old_run_json).read_text()), json.loads(new_run_json.read_text())
        if new_r["command"] != old_r["command"]:
            ap.error(f"{out} was made by a different command than the recorded one; move it away")
        if "reason_ended" in new_r and new_r["reason_ended"] != "completed":       # sweeps record why they ended
            ap.error(f"{out} is from a run that ended with: {new_r['reason_ended']}; rerun that command by hand, it continues")
        return True

    fit_done = already_rerun(old_fixed / f"{args.fit}_run.json", fit_out)
    sweep_done = {s: already_rerun(old_sweeps / f"{s}_run.json", out) for s, _, out in sweeps}

    report.parent.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(text):
        print(text, flush=True)
        lines.append(text)
        report.write_text("\n".join(lines) + "\n")

    say(f"rerun after resampling, started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"earlier results: {old_fixed} and {old_sweeps}")
    total = 0

    if fit_done:
        say(f"\n{fit_out} is already there from the recorded command; not run again")
    else:
        run(fit_cmd, say)
    say(f"FIT {args.fit}")
    compare_fit(old_fixed / f"{args.fit}.npz", fit_out, say)

    for name, cmd, out in sweeps:
        if sweep_done[name]:
            say(f"\n{out} is already there from the recorded command and completed; not run again")
        else:
            run(cmd, say)
        say(f"SWEEP {name}")
        total += compare_sweep(name, old_sweeps, out.parent, say)

    say(f"\nfinished {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"{total} ranking or below-0-dB count(s) changed across {len(sweeps)} sweeps"
        + ("" if total else ": none"))
    say(f"report: {report}")


if __name__ == "__main__":
    main()
