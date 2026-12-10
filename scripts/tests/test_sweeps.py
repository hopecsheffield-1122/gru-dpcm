"""Tests for sweep_backward_lpc.py and sweep_quantizers.py.

The chosen codec settings come from these two scripts, so what they write has
to be right. Each script is run as its own process on two small synthetic wav
files with a tiny grid, and every row it writes is recomputed here with
encode() and decode() called directly.

  REFERENCE  agrees with something it was not derived from
  BREAK      how it refuses, and what an interrupted or changed run does

Run from the repo root:
  .venv/bin/python -m pytest scripts/tests/test_sweeps.py -v

Synthetic input: these tests check the bookkeeping (which runs are made, what
is measured, how files are pooled, resuming), not codec quality.

NOT COVERED: the sweeps that were actually run (results/sweeps/*.csv) are not
re-run or re-checked here.
"""
import csv
import json

import numpy as np
import pytest

from _common_synthetic import A1, A2, read_float, run_script, write_wavs
import dpcm_structure as ds
import quantizers as q
import sweep_backward_lpc as sb
import sweep_quantizers as sq

J3 = (0.9, 0.9, 1.25, 1.75)                                    # the 1973 3-bit table, as command-line values


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def measure(wav, quantizer, bits, qparam, spec):
    """snr, prediction gain, energies, and the codes and steps, straight from
    encode() and decode()."""
    x = read_float(wav)
    trace = {}
    codes = ds.encode(x, quantizer, bits, qparam, spec, trace=trace)
    xr = ds.decode(codes, quantizer, bits, qparam, spec)
    sig, err, dif = np.sum(x ** 2), np.sum((x - xr) ** 2), np.sum(trace["d"] ** 2)
    return {"sig": sig, "err": err, "dif": dif, "snr": 10 * np.log10(sig / err), "gain": 10 * np.log10(sig / dif),
            "codes": codes, "step": trace["step"], "n": len(x)}


@pytest.fixture(scope="module")
def wavs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sweep_wavs")
    files = write_wavs(tmp, (1600, 2400))
    listing = tmp / "list.txt"
    listing.write_text("\n".join(files) + "\n")
    return files, listing


# ====================================================================== shared arithmetic
class TestDbAndPooling:
    @pytest.mark.parametrize("mod", (sb, sq), ids=("backward", "quantizers"))
    def test_reference_db(self, mod):
        assert mod.db(100.0, 1.0) == pytest.approx(20.0)
        assert mod.db(1.0, 0.0) == float("inf")                  # perfect reconstruction
        assert np.isnan(mod.db(0.0, 0.0))                        # silent file, no error

    def test_reference_pooled_and_mean_by_hand_backward(self, tmp_path):
        """Two files: energies 100/1 (20 dB) and 1/1 (0 dB). Mean of the dB
        values is 10. Pooled is 10 log10(101 / 2) = 17.03: the loud file dominates."""
        rows = [{"file": f, "order": "2", "frame": "20", "window": "40", "wncf": "1.0", "signal_energy": s,
                 "error_energy": "1.0", "difference_energy": d, "snr_db": snr, "pred_gain_db": g}
                for f, s, d, snr, g in (("a", "100.0", "10.0", "20.0", "10.0"), ("b", "1.0", "1.0", "0.0", "0.0"))]
        (s,) = sb.write_summary(rows, tmp_path / "s.csv", 2)
        assert s["mean_snr_db"] == pytest.approx(10.0) and s["min_snr_db"] == 0.0
        assert s["pooled_snr_db"] == pytest.approx(10 * np.log10(101 / 2))
        assert s["pooled_pred_gain_db"] == pytest.approx(10 * np.log10(101 / 11)) and s["mean_pred_gain_db"] == pytest.approx(5.0)
        assert s["n_files"] == 2 and s["complete"] is True
        assert sb.write_summary(rows[:1], tmp_path / "s1.csv", 2)[0]["complete"] is False


class TestJayantCandidates:
    def test_reference_named_tables(self):
        assert sq.jayant_table("1973", 3) == list(q.JAYANT_1973_DPCM[3])
        assert sq.jayant_table("eq494:0.7", 4) == list(q.multipliers_eq494(4, 0.7))
        assert sq.jayant_table("exp:2.0:-1,1", 2) == [0.5, 2.0]

    def test_exponent_table_applies_only_where_the_count_fits(self):
        assert sq.jayant_table("exp:2.0:-1,1", 3) is None        # 3 bits has 4 level magnitudes, not 2

    @pytest.mark.parametrize("bad", ("1974", "eq494", "eq494:", "exp:2.0", "table:1,2"))
    def test_break_unknown_candidate_form(self, bad):
        with pytest.raises(ValueError):
            sq.jayant_table(bad, 3)

    def test_break_1973_has_no_table_outside_2_to_5_bits(self):
        with pytest.raises(ValueError, match="no table for 6 bits"):
            sq.jayant_table("1973", 6)


# ====================================================================== sweep_backward_lpc.py
BACK_ARGS = ["--quantizer", "jayant", "--bits", 3, "--multipliers", *J3,
             "--order", 2, 4, "--frame", 20, "--window", 3, 40, "--wncf", 1, 1.0001, "--jobs", 2]


@pytest.fixture(scope="module")
def back_run(wavs, tmp_path_factory):
    """orders {2, 4} x frame {20} x windows {3, 40} x wncf {1, 1.0001} on 2 files.
    Window 3 is the shortest allowed for order 2 (order + 1) and must run;
    window 3 with order 4 is impossible. So 6 of the 8 combinations run: 12 rows."""
    files, listing = wavs
    tmp = tmp_path_factory.mktemp("back")
    done = run_script("sweep_backward_lpc.py", ["--file-list", listing, "--out", tmp / "out.csv", *BACK_ARGS], tmp)
    assert done.returncode == 0, done.stderr
    return tmp, files, listing, done


class TestSweepBackward:
    def test_runs_every_valid_combination_once_per_file(self, back_run):
        tmp, files, _, _ = back_run
        rows = read_csv(tmp / "out.csv")
        keys = {sb.row_key(r) for r in rows}
        expected = {(f, o, 20, w, c) for f in files for o in (2, 4) for w in (3, 40) for c in (1.0, 1.0001) if (o, w) != (4, 3)}
        assert len(rows) == 12 and keys == expected

    def test_impossible_combinations_are_recorded_not_dropped_silently(self, back_run):
        tmp, _, _, done = back_run
        run = json.loads((tmp / "out_run.json").read_text())
        assert run["combinations_skipped_window_too_short"] == [[4, 20, 3, 1.0], [4, 20, 3, 1.0001]]
        assert "left out because window < order + 1" in done.stdout
        assert run["reason_ended"] == "completed" and run["rows_written"] == 12

    def test_reference_every_row_equals_a_direct_encode_and_decode(self, back_run):
        tmp, _, _, _ = back_run
        for r in read_csv(tmp / "out.csv"):
            spec = {"kind": "backward", "order": int(r["order"]), "frame": int(r["frame"]),
                    "window": int(r["window"]), "wncf": float(r["wncf"])}
            m = measure(r["file"], "jayant", 3, list(J3), spec)
            assert int(r["n_samples"]) == m["n"] and int(r["fs"]) == 8000
            assert json.loads(r["qparam"]) == list(J3) and r["quantizer"] == "jayant" and int(r["bits"]) == 3
            assert float(r["signal_energy"]) == pytest.approx(m["sig"], rel=1e-12)
            assert float(r["error_energy"]) == pytest.approx(m["err"], rel=1e-12)
            assert float(r["difference_energy"]) == pytest.approx(m["dif"], rel=1e-12)
            assert float(r["snr_db"]) == pytest.approx(m["snr"], rel=1e-10)
            assert float(r["pred_gain_db"]) == pytest.approx(m["gain"], rel=1e-10)

    def test_reference_summary_is_pooled_from_the_rows_and_sorted(self, back_run):
        tmp, _, _, _ = back_run
        rows, summary = read_csv(tmp / "out.csv"), read_csv(tmp / "out_summary.csv")
        assert len(summary) == 6
        for s in summary:
            mine = [r for r in rows if (r["order"], r["window"], float(r["wncf"])) == (s["order"], s["window"], float(s["wncf"]))]
            sig, err = sum(float(r["signal_energy"]) for r in mine), sum(float(r["error_energy"]) for r in mine)
            assert len(mine) == 2 and s["n_files"] == "2" and s["complete"] == "True"
            assert float(s["pooled_snr_db"]) == pytest.approx(10 * np.log10(sig / err), rel=1e-10)
            assert float(s["mean_snr_db"]) == pytest.approx(np.mean([float(r["snr_db"]) for r in mine]), rel=1e-10)
            assert float(s["min_snr_db"]) == min(float(r["snr_db"]) for r in mine)
        pooled = [float(s["pooled_snr_db"]) for s in summary]
        assert pooled == sorted(pooled, reverse=True)

    def test_run_record_holds_the_settings_and_source_hashes(self, back_run):
        tmp, files, _, _ = back_run
        st = json.loads((tmp / "out_run.json").read_text())["settings"]
        assert st["files"] == files and st["quantizer"] == "jayant" and st["bits"] == 3 and st["qparam"] == list(J3)
        assert (st["order"], st["frame"], st["window"], st["wncf"]) == ([2, 4], [20], [3, 40], [1.0, 1.0001])
        assert set(st["source_sha256"]) == {"dpcm_structure.py", "quantizers.py", "lpc_predictor.py", "sweep_backward_lpc.py"}

    def test_no_code_files_are_left_behind(self, back_run):
        tmp, _, _, _ = back_run
        assert sorted(p.name for p in tmp.iterdir()) == ["out.csv", "out_run.json", "out_summary.csv"]


class TestSweepBackwardResumeAndRefusals:
    def run(self, tmp, listing, extra=(), base=BACK_ARGS):
        return run_script("sweep_backward_lpc.py", ["--file-list", listing, "--out", tmp / "out.csv", *base, *extra], tmp)

    def test_rerun_of_a_finished_sweep_computes_nothing(self, wavs, tmp_path):
        _, listing = wavs
        assert self.run(tmp_path, listing).returncode == 0
        before = (tmp_path / "out.csv").read_bytes()
        again = self.run(tmp_path, listing)
        assert again.returncode == 0 and "12 already in" in again.stdout and "0 to do" in again.stdout
        assert (tmp_path / "out.csv").read_bytes() == before

    def test_interrupted_sweep_continues_with_the_missing_rows_only(self, wavs, tmp_path):
        """Cut the csv back to its first 5 rows, as an interruption would leave
        it. The re-run does the other 7 and the result has the same 12 rows."""
        _, listing = wavs
        assert self.run(tmp_path, listing).returncode == 0
        full = read_csv(tmp_path / "out.csv")
        lines = (tmp_path / "out.csv").read_text().splitlines(keepends=True)
        (tmp_path / "out.csv").write_text("".join(lines[:6]))
        again = self.run(tmp_path, listing)
        assert again.returncode == 0 and "5 already in" in again.stdout and "7 to do" in again.stdout
        resumed = read_csv(tmp_path / "out.csv")
        assert resumed[:5] == full[:5]
        assert sorted(map(sb.row_key, resumed)) == sorted(map(sb.row_key, full))
        assert {sb.row_key(r): r["snr_db"] for r in resumed} == {sb.row_key(r): r["snr_db"] for r in full}

    def test_break_same_out_with_different_settings(self, wavs, tmp_path):
        _, listing = wavs
        assert self.run(tmp_path, listing).returncode == 0
        before = (tmp_path / "out.csv").read_bytes()
        changed = [a if a != 1.0001 else 1.001 for a in BACK_ARGS]
        again = self.run(tmp_path, listing, base=changed)
        assert again.returncode == 2 and "was made with different settings (wncf)" in again.stderr
        assert (tmp_path / "out.csv").read_bytes() == before

    def test_break_csv_without_its_run_record(self, wavs, tmp_path):
        _, listing = wavs
        assert self.run(tmp_path, listing).returncode == 0
        (tmp_path / "out_run.json").unlink()
        again = self.run(tmp_path, listing)
        assert again.returncode == 2 and "only one of" in again.stderr

    def test_break_jayant_with_qparam(self, wavs, tmp_path):
        _, listing = wavs
        done = run_script("sweep_backward_lpc.py", ["--file-list", listing, "--out", tmp_path / "o.csv", "--quantizer", "jayant",
                                                    "--bits", 3, "--qparam", 0.5, "--order", 2, "--frame", 20, "--window", 40,
                                                    "--wncf", 1, "--jobs", 1], tmp_path)
        assert done.returncode == 2 and "takes --multipliers, not --qparam" in done.stderr and not (tmp_path / "o.csv").exists()

    def test_break_every_window_too_short(self, wavs, tmp_path):
        _, listing = wavs
        done = run_script("sweep_backward_lpc.py", ["--file-list", listing, "--out", tmp_path / "o.csv", "--quantizer", "uniform",
                                                    "--bits", 3, "--qparam", 0.5, "--order", 10, "--frame", 20, "--window", 8,
                                                    "--wncf", 1, "--jobs", 1], tmp_path)
        assert done.returncode == 2 and "no valid combination" in done.stderr and not (tmp_path / "o.csv").exists()

    def test_break_data_dir_without_n_files_and_seed(self, wavs, tmp_path):
        files, _ = wavs
        done = run_script("sweep_backward_lpc.py", ["--data-dir", tmp_path, "--out", tmp_path / "o.csv", *BACK_ARGS], tmp_path)
        assert done.returncode == 2 and "--data-dir needs --n-files and --seed" in done.stderr


# ====================================================================== sweep_quantizers.py
Q_BACK = ["--order", 2, "--frame", 20, "--window", 40, "--wncf", 1.0001]
Q_SPEC = {"kind": "backward", "order": 2, "frame": 20, "window": 40, "wncf": 1.0001}
Q_CAND = ["--bits", 2, 3, "--uniform-v", 0.5, 2.0, "--mulaw-v", 0.5, "--jayant", "1973", "exp:2.0:-1,1", "--jobs", 2]


@pytest.fixture(scope="module")
def quant_run(wavs, tmp_path_factory):
    """Backward predictor held; candidates: uniform V in {0.5, 2.0}, mu-law V 0.5,
    Jayant 1973 and one exponent table with 2 entries (fits 2 bits only).
    2 bits: 5 candidates, 3 bits: 4. Times 2 files: 18 rows."""
    files, listing = wavs
    tmp = tmp_path_factory.mktemp("quant")
    done = run_script("sweep_quantizers.py", ["--file-list", listing, "--out", tmp / "out.csv", *Q_BACK, *Q_CAND], tmp)
    assert done.returncode == 0, done.stderr
    return tmp, files, done


class TestSweepQuantizers:
    def test_runs_every_candidate_once_per_file(self, quant_run):
        tmp, files, _ = quant_run
        rows = read_csv(tmp / "out.csv")
        per_bits = {2: {("uniform", "V=0.5"), ("uniform", "V=2.0"), ("mulaw", "V=0.5"), ("jayant", "1973"), ("jayant", "exp:2.0:-1,1")},
                    3: {("uniform", "V=0.5"), ("uniform", "V=2.0"), ("mulaw", "V=0.5"), ("jayant", "1973")}}
        expected = {(f, "backward", b, n, c) for f in files for b, cands in per_bits.items() for n, c in cands}
        assert len(rows) == 18 and {sq.row_key(r) for r in rows} == expected

    def test_reference_every_row_equals_a_direct_encode_and_decode(self, quant_run):
        tmp, _, _ = quant_run
        for r in read_csv(tmp / "out.csv"):
            bits, qparam = int(r["bits"]), json.loads(r["qparam"])
            m = measure(r["file"], r["quantizer"], bits, qparam, Q_SPEC)
            assert float(r["signal_energy"]) == pytest.approx(m["sig"], rel=1e-12)
            assert float(r["error_energy"]) == pytest.approx(m["err"], rel=1e-12)
            assert float(r["snr_db"]) == pytest.approx(m["snr"], rel=1e-10)
            assert float(r["pred_gain_db"]) == pytest.approx(m["gain"], rel=1e-10)
            top = 2 ** bits - 1
            assert float(r["outer_fraction"]) == pytest.approx(np.mean([c in (0, top) for c in m["codes"]]), rel=1e-12)
            assert float(r["step_min"]) == m["step"].min() and float(r["step_max"]) == m["step"].max()
            assert (r["order"], r["frame"], r["window"], float(r["wncf"]), r["coefs"], r["key"]) == ("2", "20", "40", 1.0001, "", "")

    def test_reference_candidate_parameters_are_the_ones_named(self, quant_run):
        tmp, _, _ = quant_run
        for r in read_csv(tmp / "out.csv"):
            qparam, bits = json.loads(r["qparam"]), int(r["bits"])
            if r["quantizer"] != "jayant":
                assert r["candidate"] == f"V={qparam!r}"
            elif r["candidate"] == "1973":
                assert qparam == list(q.JAYANT_1973_DPCM[bits])
            else:
                assert qparam == [0.5, 2.0] and bits == 2

    def test_break_step_outside_the_gru_conditioning_range_is_flagged(self, quant_run):
        """Uniform V = 2.0 at 2 bits is a step of 1.0: log2 = 0, above the -1
        that gru_predictor.conditioning maps to 1. Flagged False there and
        nowhere else in this run."""
        tmp, _, _ = quant_run
        for r in read_csv(tmp / "out.csv"):
            bad = (r["quantizer"], r["candidate"], r["bits"]) == ("uniform", "V=2.0", "2")
            assert r["cond_in_range"] == str(not bad)
        flags = {(s["bits"], s["quantizer"], s["candidate"]): s["cond_in_range"] for s in read_csv(tmp / "out_summary.csv")}
        assert flags[("2", "uniform", "V=2.0")] == "False" and flags[("3", "uniform", "V=2.0")] == "True"

    def test_reference_summary_is_pooled_and_best_first_within_each_group(self, quant_run):
        tmp, _, _ = quant_run
        rows, summary = read_csv(tmp / "out.csv"), read_csv(tmp / "out_summary.csv")
        assert len(summary) == 9
        for s in summary:
            mine = [r for r in rows if (r["bits"], r["quantizer"], r["candidate"]) == (s["bits"], s["quantizer"], s["candidate"])]
            sig, err = sum(float(r["signal_energy"]) for r in mine), sum(float(r["error_energy"]) for r in mine)
            assert len(mine) == 2 and s["complete"] == "True" and s["predictor"] == "backward"
            assert float(s["pooled_snr_db"]) == pytest.approx(10 * np.log10(sig / err), rel=1e-10)
            assert float(s["mean_outer_fraction"]) == pytest.approx(np.mean([float(r["outer_fraction"]) for r in mine]), rel=1e-10)
        groups = [(s["bits"], s["quantizer"]) for s in summary]
        assert groups == sorted(groups, key=lambda g: (int(g[0]), q.QUANTIZERS.index(g[1])))
        for g in set(groups):
            pooled = [float(s["pooled_snr_db"]) for s in summary if (s["bits"], s["quantizer"]) == g]
            assert pooled == sorted(pooled, reverse=True)

    def test_rerun_of_a_finished_sweep_computes_nothing(self, quant_run, wavs):
        tmp, _, _ = quant_run
        before = (tmp / "out.csv").read_bytes()
        again = run_script("sweep_quantizers.py", ["--file-list", wavs[1], "--out", tmp / "out.csv", *Q_BACK, *Q_CAND], tmp)
        assert again.returncode == 0 and "18 already in" in again.stdout and "0 to do" in again.stdout
        assert (tmp / "out.csv").read_bytes() == before


class TestSweepQuantizersFixedPredictor:
    def test_one_predictor_per_key_and_rows_match_direct_runs(self, wavs, tmp_path):
        files, listing = wavs
        coefs = tmp_path / "coefs.npz"
        np.savez(coefs, order_1=np.array([0.9]), order_2=np.array([A1, A2]))
        done = run_script("sweep_quantizers.py", ["--file-list", listing, "--out", tmp_path / "out.csv", "--coefs", coefs,
                                                  "--key", "order_1", "order_2", "--bits", 3, "--uniform-v", 0.5, "--jobs", 2], tmp_path)
        assert done.returncode == 0, done.stderr
        rows = read_csv(tmp_path / "out.csv")
        assert {sq.row_key(r) for r in rows} == {(f, k, 3, "uniform", "V=0.5") for f in files for k in ("order_1", "order_2")}
        for r in rows:
            assert (r["order"], r["key"], r["coefs"], r["frame"], r["wncf"]) == (r["predictor"][-1], r["predictor"], str(coefs), "", "")
            m = measure(r["file"], "uniform", 3, 0.5, {"kind": "fixed", "coefs": str(coefs), "key": r["key"]})
            assert float(r["snr_db"]) == pytest.approx(m["snr"], rel=1e-10)
        summary = read_csv(tmp_path / "out_summary.csv")
        assert [s["predictor"] for s in summary] == ["order_1", "order_2"]            # in the order the keys were given
        # the true AR(2) predictor has the higher prediction gain on an AR(2) signal
        gain = {s["predictor"]: float(s["pooled_pred_gain_db"]) for s in summary}
        assert gain["order_2"] > gain["order_1"]
        st = json.loads((tmp_path / "out_run.json").read_text())["settings"]
        assert len(st["coefs_sha256"]) == 64 and [p["key"] for p in st["predictors"]] == ["order_1", "order_2"]

    def test_break_coefficient_file_changed_between_runs(self, wavs, tmp_path):
        """The run record holds the SHA-256 of the coefficient file. A re-run
        with the same path but different contents is refused."""
        _, listing = wavs
        coefs = tmp_path / "coefs.npz"
        args = ["--file-list", listing, "--out", tmp_path / "out.csv", "--coefs", coefs, "--key", "order_1",
                "--bits", 3, "--uniform-v", 0.5, "--jobs", 1]
        np.savez(coefs, order_1=np.array([0.9]))
        assert run_script("sweep_quantizers.py", args, tmp_path).returncode == 0
        np.savez(coefs, order_1=np.array([0.8]))
        again = run_script("sweep_quantizers.py", args, tmp_path)
        assert again.returncode == 2 and "different settings (coefs_sha256)" in again.stderr


class TestSweepQuantizersRefusals:
    def refused(self, tmp, listing, args, text):
        done = run_script("sweep_quantizers.py", ["--file-list", listing, "--out", tmp / "o.csv", *args, "--jobs", 1], tmp)
        assert done.returncode == 2, done.stderr
        assert text in done.stderr
        assert not (tmp / "o.csv").exists()

    def test_break_both_predictor_groups(self, wavs, tmp_path):
        np.savez(tmp_path / "c.npz", order_1=np.array([0.9]))
        self.refused(tmp_path, wavs[1], [*Q_BACK, "--coefs", tmp_path / "c.npz", "--key", "order_1", "--bits", 3, "--uniform-v", 0.5], "not both")

    def test_break_incomplete_backward_group(self, wavs, tmp_path):
        self.refused(tmp_path, wavs[1], ["--order", 2, "--frame", 20, "--window", 40, "--bits", 3, "--uniform-v", 0.5],
                     "backward LPC needs all of --order --frame --window --wncf")

    def test_break_key_not_in_the_coefficient_file(self, wavs, tmp_path):
        np.savez(tmp_path / "c.npz", order_1=np.array([0.9]))
        self.refused(tmp_path, wavs[1], ["--coefs", tmp_path / "c.npz", "--key", "order_3", "--bits", 3, "--uniform-v", 0.5],
                     "has no key order_3; it has order_1")

    def test_break_coefficient_file_missing(self, wavs, tmp_path):
        self.refused(tmp_path, wavs[1], ["--coefs", tmp_path / "none.npz", "--key", "order_1", "--bits", 3, "--uniform-v", 0.5], "file not found")

    def test_break_nothing_to_sweep(self, wavs, tmp_path):
        self.refused(tmp_path, wavs[1], [*Q_BACK, "--bits", 3], "nothing to sweep")

    def test_break_candidate_the_law_refuses(self, wavs, tmp_path):
        self.refused(tmp_path, wavs[1], [*Q_BACK, "--bits", 3, "--uniform-v", -1.0], "candidate refused")
        self.refused(tmp_path, wavs[1], [*Q_BACK, "--bits", 3, "--jayant", "eq494:1.0"], "candidate refused")
        self.refused(tmp_path, wavs[1], [*Q_BACK, "--bits", 6, "--jayant", "1973"], "candidate refused")

    def test_break_exponent_table_fits_no_bit_depth(self, wavs, tmp_path):
        self.refused(tmp_path, wavs[1], [*Q_BACK, "--bits", 3, "--jayant", "exp:2.0:-1,1"], "matches none of the bit depths")

    def test_break_candidate_listed_twice(self, wavs, tmp_path):
        self.refused(tmp_path, wavs[1], [*Q_BACK, "--bits", 3, "--uniform-v", 0.5, 0.5], "a candidate is listed twice")


# ====================================================================== refusals added 2026-11-25
B_ONE = ["--quantizer", "uniform", "--bits", 3, "--qparam", 0.5, "--order", 2, "--frame", 20, "--window", 40, "--wncf", 1]
Q_ONE = [*Q_BACK, "--bits", 3, "--uniform-v", 0.5]


class TestRefusalsAdded2026_11_25:
    """Checks added to both sweep scripts on 2026-11-25. Each is refused before
    anything is written: exit status 2 and no output file."""

    def refused(self, script, tmp, args, text):
        done = run_script(script, [*args, "--out", tmp / "o.csv"], tmp)
        assert done.returncode == 2, done.stderr
        assert text in done.stderr
        assert not (tmp / "o.csv").exists() and not (tmp / "o_run.json").exists()

    @pytest.mark.parametrize("script,one", [("sweep_backward_lpc.py", B_ONE), ("sweep_quantizers.py", Q_ONE)], ids=("backward", "quantizers"))
    def test_break_jobs_below_one(self, wavs, tmp_path, script, one):
        self.refused(script, tmp_path, ["--file-list", wavs[1], *one, "--jobs", 0], "--jobs must be at least 1")

    @pytest.mark.parametrize("script,one", [("sweep_backward_lpc.py", B_ONE), ("sweep_quantizers.py", Q_ONE)], ids=("backward", "quantizers"))
    @pytest.mark.parametrize("n", (0, -1))
    def test_break_n_files_below_one(self, tmp_path, script, one, n):
        write_wavs(tmp_path / "d", (800, 800))
        self.refused(script, tmp_path, ["--data-dir", tmp_path / "d", "--n-files", n, "--seed", 0, *one, "--jobs", 1], "--n-files must be at least 1")

    @pytest.mark.parametrize("script,one", [("sweep_backward_lpc.py", B_ONE), ("sweep_quantizers.py", Q_ONE)], ids=("backward", "quantizers"))
    def test_break_data_dir_is_test_clean_or_a_link_to_it(self, tmp_path, script, one):
        write_wavs(tmp_path / "test-clean" / "61", (800, 800))
        (tmp_path / "other-name").symlink_to(tmp_path / "test-clean", target_is_directory=True)
        for folder in ("test-clean", "other-name"):
            self.refused(script, tmp_path, ["--data-dir", tmp_path / folder, "--n-files", 2, "--seed", 0, *one, "--jobs", 1],
                         "test-clean is for the final evaluation only")

    @pytest.mark.parametrize("script,one", [("sweep_backward_lpc.py", B_ONE), ("sweep_quantizers.py", Q_ONE)], ids=("backward", "quantizers"))
    def test_break_file_list_holds_a_test_clean_file(self, tmp_path, script, one):
        files = write_wavs(tmp_path / "dev", (800,)) + write_wavs(tmp_path / "test-clean", (800,), first_seed=5)
        listing = tmp_path / "list.txt"
        listing.write_text("\n".join(files))
        self.refused(script, tmp_path, ["--file-list", listing, *one, "--jobs", 1], "the file list holds test-clean files")

    @pytest.mark.parametrize("flag", ("--order", "--frame", "--window", "--wncf"))
    def test_break_backward_sweep_grid_value_listed_twice(self, wavs, tmp_path, flag):
        """A repeated grid value would write every row of its combinations twice."""
        args = [str(a) for a in B_ONE]
        i = args.index(flag)
        args.insert(i + 2, args[i + 1])
        self.refused("sweep_backward_lpc.py", tmp_path, ["--file-list", wavs[1], *args, "--jobs", 1], f"{flag}: a value is listed twice")

    def test_break_backward_sweep_quantizer_the_law_refuses(self, wavs, tmp_path):
        args = [a if a != 0.5 else -0.5 for a in B_ONE]
        self.refused("sweep_backward_lpc.py", tmp_path, ["--file-list", wavs[1], *args, "--jobs", 1], "quantizer refused")

    def test_break_backward_sweep_combination_the_predictor_refuses(self, wavs, tmp_path):
        """wncf below 1 is refused by backward_lpc; the sweep stops before any run."""
        self.refused("sweep_backward_lpc.py", tmp_path, ["--file-list", wavs[1], *B_ONE[:-1], 0.5, "--jobs", 1], "combination refused")

    def test_break_quantizer_sweep_backward_settings_the_predictor_refuses(self, wavs, tmp_path):
        bad = ["--order", 2, "--frame", 20, "--window", 40, "--wncf", 0.5, "--bits", 3, "--uniform-v", 0.5]
        self.refused("sweep_quantizers.py", tmp_path, ["--file-list", wavs[1], *bad, "--jobs", 1], "backward LPC settings refused")

    def test_break_quantizer_sweep_coefficient_file_under_test_clean(self, wavs, tmp_path):
        (tmp_path / "test-clean").mkdir()
        np.savez(tmp_path / "test-clean" / "c.npz", order_1=np.array([0.9]))
        self.refused("sweep_quantizers.py", tmp_path, ["--file-list", wavs[1], "--coefs", tmp_path / "test-clean" / "c.npz", "--key", "order_1",
                                                       "--bits", 3, "--uniform-v", 0.5, "--jobs", 1], "test-clean is for the final evaluation only")


# ====================================================================== the three scripts draw the same files
def test_same_data_dir_n_files_and_seed_give_the_same_files_in_all_three_scripts(tmp_path):
    """The predictor sweep, the quantizer sweep and the fit draw files by the
    same rule, so settings chosen in one are judged on the same files in the other."""
    write_wavs(tmp_path / "d" / "b", (800,) * 4)
    write_wavs(tmp_path / "d" / "a", (800,) * 4, first_seed=20)
    pick = ["--data-dir", tmp_path / "d", "--n-files", 3, "--seed", 0]
    a = run_script("sweep_backward_lpc.py", [*pick, "--out", tmp_path / "a.csv", "--quantizer", "uniform", "--bits", 3, "--qparam", 0.5,
                                             "--order", 2, "--frame", 20, "--window", 40, "--wncf", 1, "--jobs", 1], tmp_path)
    b = run_script("sweep_quantizers.py", [*pick, "--out", tmp_path / "b.csv", *Q_BACK, "--bits", 3, "--uniform-v", 0.5, "--jobs", 1], tmp_path)
    c = run_script("fit_fixed_lpc.py", [*pick, "--out", tmp_path / "c.npz", "--order", 1, "--jobs", 1], tmp_path)
    for done in (a, b, c):
        assert done.returncode == 0, done.stderr
    fa = json.loads((tmp_path / "a_run.json").read_text())["settings"]["files"]
    fb = json.loads((tmp_path / "b_run.json").read_text())["settings"]["files"]
    fc = json.loads((tmp_path / "c_run.json").read_text())["files"]
    assert fa == fb == fc == sorted(fa) and len(fa) == 3
