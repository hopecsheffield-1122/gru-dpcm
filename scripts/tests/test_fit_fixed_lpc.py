"""Tests for fit_fixed_lpc.py (Sayood Example 11.4.1 applied to joined files).

The script is run as its own process on small synthetic wav files whose true
predictor is known (an AR(2)), and its outputs are compared with values
computed here from the joined sequence directly.

  REFERENCE  agrees with something it was not derived from
  BREAK      how it refuses

Run from the repo root:
  .venv/bin/python -m pytest scripts/tests/test_fit_fixed_lpc.py -v

Synthetic input is the right input here: the checks need a signal with a known
answer. The coefficient file made from real speech is checked in
test_codec_settings.py.

NOT COVERED: Sayood's own numbers for Example 11.4.1 (2.04, 3.37, 6.28): they
are for his test sequence, which is not in the project.
"""
import json

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.linalg import solve_toeplitz

from _common_synthetic import A1, A2, read_float, run_script, write_wavs

ORDERS = (1, 2, 4)
LENGTHS = (20000, 30000, 25000)


def fit(tmp_path, args, name="out"):
    out = tmp_path / f"{name}.npz"
    done = run_script("fit_fixed_lpc.py", [*args, "--out", out], tmp_path)
    return done, out, tmp_path / f"{name}_run.json"


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """One fit of three files given as a file list, orders 1, 2, 4."""
    tmp = tmp_path_factory.mktemp("fit")
    files = write_wavs(tmp / "wavs", LENGTHS)
    listing = tmp / "list.txt"
    listing.write_text("\n".join(files) + "\n")
    done, out, run = fit(tmp, ["--file-list", listing, "--order", *ORDERS, "--jobs", 2])
    assert done.returncode == 0, done.stderr
    joined = np.concatenate([read_float(f) for f in files])
    return files, np.load(out), json.loads(run.read_text()), joined


class TestOutputs:
    def test_one_vector_per_order_lag_one_first(self, fitted):
        _, stored, run, _ = fitted
        assert sorted(stored.files) == [f"order_{n}" for n in ORDERS]
        for n in ORDERS:
            assert stored[f"order_{n}"].shape == (n,)
            assert list(stored[f"order_{n}"]) == run["orders"][f"order_{n}"]["coefficients"]

    def test_run_record_describes_the_run(self, fitted):
        files, _, run, joined = fitted
        assert run["files"] == files and run["n_files"] == 3
        assert run["n_samples"] == len(joined) == sum(LENGTHS) and run["fs"] == 8000
        assert len(run["rxx"]) == max(ORDERS) + 1


class TestAgainstTheJoinedSequence:
    def test_reference_rxx_is_eq_11_35_on_the_joined_sequence(self, fitted):
        """Rxx(k) = 1/(M-k) sum x_i x_{i+k} over the files joined end to end,
        computed here on the joined array in one piece."""
        _, _, run, j = fitted
        m = len(j)
        expected = [np.dot(j[:m - k], j[k:]) / (m - k) for k in range(max(ORDERS) + 1)]
        assert np.allclose(run["rxx"], expected, rtol=1e-10, atol=0)

    def test_break_leaving_out_the_pairs_across_file_joins_is_detected(self, fitted):
        """Negative control for the test above: summing inside each file only,
        without the pairs that straddle two files, gives a different Rxx."""
        files, _, run, j = fitted
        m = len(j)
        inside = np.zeros(max(ORDERS) + 1)
        for f in files:
            x = read_float(f)
            inside += [np.dot(x[:len(x) - k], x[k:]) for k in range(max(ORDERS) + 1)]
        inside /= m - np.arange(max(ORDERS) + 1)
        assert inside[0] == pytest.approx(run["rxx"][0], rel=1e-12)       # lag 0 has no straddling pairs
        assert not np.allclose(run["rxx"][1:], inside[1:], rtol=1e-10, atol=0)

    @pytest.mark.parametrize("n", ORDERS)
    def test_reference_coefficients_solve_eq_11_34(self, fitted, n):
        """A = R^-1 P, checked with SciPy's Toeplitz solver on the recorded Rxx."""
        _, stored, run, _ = fitted
        rxx = np.array(run["rxx"])
        assert np.allclose(stored[f"order_{n}"], solve_toeplitz(rxx[:n], rxx[1:n + 1]), rtol=1e-9, atol=1e-12)

    def test_each_order_is_solved_on_its_own(self, fitted):
        _, stored, _, _ = fitted
        assert not np.allclose(stored["order_4"][:1], stored["order_1"], rtol=1e-6)

    @pytest.mark.parametrize("n", ORDERS)
    def test_reference_variance_ratio(self, fitted, n):
        """Source variance over residual variance, residual of the joined
        sequence with zeros before its first sample, computed here by shifting."""
        _, stored, run, j = fitted
        a = stored[f"order_{n}"]
        e = j.copy()
        for k in range(1, n + 1):
            e[k:] -= a[k - 1] * j[:-k]
        ratio = np.var(j) / np.var(e)
        rec = run["orders"][f"order_{n}"]
        assert rec["variance_ratio"] == pytest.approx(ratio, rel=1e-9)
        assert rec["variance_ratio_db"] == pytest.approx(10 * np.log10(ratio), rel=1e-9)
        assert run["source_variance"] == pytest.approx(np.var(j), rel=1e-9)


class TestAgainstTheKnownSignal:
    def test_reference_recovers_the_ar2_coefficients(self, fitted):
        _, stored, _, _ = fitted
        assert np.allclose(stored["order_2"], [A1, A2], atol=0.03)
        assert np.allclose(stored["order_4"], [A1, A2, 0.0, 0.0], atol=0.03)

    def test_reference_variance_ratio_matches_the_closed_form(self, fitted):
        """For an AR(2) predicted with its true coefficients the ratio is
        1 / (1 - A1 rho1 - A2 rho2), rho1 = A1 / (1 - A2), rho2 = A1 rho1 + A2.
        Order 1 reaches only 1 / (1 - rho1^2) (Ch5 Eq. 5.9)."""
        _, _, run, _ = fitted
        rho1 = A1 / (1 - A2)
        rho2 = A1 * rho1 + A2
        assert run["orders"]["order_2"]["variance_ratio"] == pytest.approx(1 / (1 - A1 * rho1 - A2 * rho2), rel=0.05)
        assert run["orders"]["order_1"]["variance_ratio"] == pytest.approx(1 / (1 - rho1 ** 2), rel=0.05)
        assert run["orders"]["order_4"]["variance_ratio"] >= run["orders"]["order_2"]["variance_ratio"] * 0.999


class TestFileSelection:
    def test_all_files_joins_in_sorted_path_order(self, tmp_path):
        files = write_wavs(tmp_path / "d" / "b", (3000, 3000)) + write_wavs(tmp_path / "d" / "a", (3000,), first_seed=9)
        done, _, run = fit(tmp_path, ["--data-dir", tmp_path / "d", "--all-files", "--order", 2, "--jobs", 1])
        assert done.returncode == 0, done.stderr
        assert json.loads(run.read_text())["files"] == sorted(files)

    def test_break_join_order_changes_the_result(self, tmp_path):
        """The join order is part of the method: the same files in another
        order give a (slightly) different Rxx, through the straddling pairs."""
        files = write_wavs(tmp_path / "w", (3000, 4000, 5000))
        rxx = []
        for name, order in (("fwd", files), ("rev", files[::-1])):
            listing = tmp_path / f"{name}.txt"
            listing.write_text("\n".join(order))
            done, _, run = fit(tmp_path, ["--file-list", listing, "--order", 2, "--jobs", 1], name)
            assert done.returncode == 0, done.stderr
            rxx.append(json.loads(run.read_text())["rxx"])
        assert rxx[0][0] == pytest.approx(rxx[1][0], rel=1e-12)
        assert rxx[0][1] != rxx[1][1]

    def test_n_files_draw_is_repeatable_and_sorted(self, tmp_path):
        files = write_wavs(tmp_path / "d", (2000,) * 6)
        picks = []
        for name in ("one", "two"):
            done, _, run = fit(tmp_path, ["--data-dir", tmp_path / "d", "--n-files", 3, "--seed", 0, "--order", 1, "--jobs", 1], name)
            assert done.returncode == 0, done.stderr
            picks.append(json.loads(run.read_text())["files"])
        assert picks[0] == picks[1] == sorted(picks[0]) and len(picks[0]) == 3 and set(picks[0]) <= set(files)


class TestRefusals:
    @pytest.fixture
    def wavs(self, tmp_path):
        return write_wavs(tmp_path / "d", (2000, 2000))

    def refused(self, done, text, out):
        assert done.returncode != 0
        assert text in done.stderr
        assert not out.exists()

    def test_break_does_not_overwrite(self, tmp_path, wavs):
        args = ["--data-dir", tmp_path / "d", "--all-files", "--order", 1, "--jobs", 1]
        first, out, _ = fit(tmp_path, args)
        assert first.returncode == 0, first.stderr
        before = out.read_bytes()
        second, _, _ = fit(tmp_path, args)
        assert second.returncode == 2 and "does not overwrite" in second.stderr
        assert out.read_bytes() == before

    def test_break_all_files_with_n_files(self, tmp_path, wavs):
        done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "d", "--all-files", "--n-files", 1, "--seed", 0, "--order", 1, "--jobs", 1])
        self.refused(done, "--all-files takes every file", out)

    def test_break_data_dir_without_a_selection(self, tmp_path, wavs):
        done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "d", "--order", 1, "--jobs", 1])
        self.refused(done, "--data-dir needs --all-files, or --n-files and --seed", out)

    def test_break_more_files_asked_for_than_found(self, tmp_path, wavs):
        done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "d", "--n-files", 5, "--seed", 0, "--order", 1, "--jobs", 1])
        self.refused(done, "fewer than --n-files 5", out)

    def test_break_order_listed_twice_or_below_one(self, tmp_path, wavs):
        for orders in ((2, 2), (0,)):
            done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "d", "--all-files", "--order", *orders, "--jobs", 1])
            self.refused(done, "--order: each order once, and at least 1", out)

    def test_break_out_is_not_npz(self, tmp_path, wavs):
        done = run_script("fit_fixed_lpc.py", ["--data-dir", tmp_path / "d", "--all-files", "--order", 1, "--jobs", 1,
                                               "--out", tmp_path / "out.csv"], tmp_path)
        self.refused(done, "--out must end in .npz", tmp_path / "out.csv")

    def test_break_duplicate_in_the_file_list(self, tmp_path, wavs):
        listing = tmp_path / "list.txt"
        listing.write_text("\n".join([wavs[0], wavs[1], wavs[0]]))
        done, out, _ = fit(tmp_path, ["--file-list", listing, "--order", 1, "--jobs", 1])
        self.refused(done, "the file list has duplicates", out)

    def test_break_file_in_the_list_is_missing(self, tmp_path, wavs):
        listing = tmp_path / "list.txt"
        listing.write_text("\n".join([wavs[0], str(tmp_path / "nothing.wav")]))
        done, out, _ = fit(tmp_path, ["--file-list", listing, "--order", 1, "--jobs", 1])
        self.refused(done, "1 file(s) not found", out)

    def test_break_two_sample_rates(self, tmp_path, wavs):
        write_wavs(tmp_path / "d" / "other", (2000,), fs=16000)
        done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "d", "--all-files", "--order", 1, "--jobs", 1])
        self.refused(done, "more than one sample rate", out)

    def test_break_file_shorter_than_the_largest_order(self, tmp_path, wavs):
        write_wavs(tmp_path / "d" / "short", (5,))
        done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "d", "--all-files", "--order", 10, "--jobs", 1])
        self.refused(done, "need more than the largest order 10", out)

    def test_break_stereo_file(self, tmp_path, wavs):
        wavfile.write(tmp_path / "d" / "stereo.wav", 8000, np.zeros((2000, 2), dtype=np.int16))
        done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "d", "--all-files", "--order", 1, "--jobs", 1])
        self.refused(done, "expected 16-bit mono", out)


class TestRefusalsAdded2026_11_25:
    """Checks added to fit_fixed_lpc.py on 2026-11-25: test-clean is refused
    wherever it appears, and --n-files must be at least 1."""

    def refused(self, done, text, out):
        assert done.returncode == 2, done.stderr
        assert text in done.stderr
        assert not out.exists()

    @pytest.mark.parametrize("n", (0, -1))
    def test_break_n_files_below_one(self, tmp_path, n):
        write_wavs(tmp_path / "d", (2000, 2000))
        done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "d", "--n-files", n, "--seed", 0, "--order", 1, "--jobs", 1])
        self.refused(done, "--n-files must be at least 1", out)

    def test_break_data_dir_is_test_clean(self, tmp_path):
        write_wavs(tmp_path / "test-clean" / "61", (2000, 2000))
        done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "test-clean", "--all-files", "--order", 1, "--jobs", 1])
        self.refused(done, "test-clean is for the final evaluation only", out)

    def test_break_data_dir_is_a_link_to_test_clean(self, tmp_path):
        """A folder with another name that points at test-clean is refused too."""
        write_wavs(tmp_path / "test-clean" / "61", (2000, 2000))
        (tmp_path / "other-name").symlink_to(tmp_path / "test-clean", target_is_directory=True)
        done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / "other-name", "--all-files", "--order", 1, "--jobs", 1])
        self.refused(done, "test-clean is for the final evaluation only", out)

    def test_break_file_list_holds_a_test_clean_file(self, tmp_path):
        good = write_wavs(tmp_path / "train", (2000,))
        bad = write_wavs(tmp_path / "test-clean", (2000,), first_seed=5)
        listing = tmp_path / "list.txt"
        listing.write_text("\n".join(good + bad))
        done, out, _ = fit(tmp_path, ["--file-list", listing, "--order", 1, "--jobs", 1])
        self.refused(done, "the file list holds test-clean files", out)

    def test_break_out_is_under_test_clean(self, tmp_path):
        write_wavs(tmp_path / "d", (2000, 2000))
        out = tmp_path / "test-clean" / "out.npz"
        done = run_script("fit_fixed_lpc.py", ["--data-dir", tmp_path / "d", "--all-files", "--order", 1, "--jobs", 1, "--out", out], tmp_path)
        self.refused(done, "test-clean is for the final evaluation only", out)

    def test_other_folder_names_are_not_refused(self, tmp_path):
        """Negative control: dev-clean and train-clean-100 in the path still run."""
        for name in ("dev-clean", "train-clean-100"):
            write_wavs(tmp_path / name, (2000, 2000))
            done, out, _ = fit(tmp_path, ["--data-dir", tmp_path / name, "--all-files", "--order", 1, "--jobs", 1], name)
            assert done.returncode == 0, done.stderr
            assert out.exists()
