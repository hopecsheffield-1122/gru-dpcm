"""Tests for codec_settings.py: the chosen settings are usable by the code that
reads them, and the fixed-LPC coefficient file they point to is what its own
run record says it is.

The chosen NUMBERS are not repeated here (codec_settings.py says nothing else
should carry a copy). These tests check properties every chosen value must have.

  REFERENCE  agrees with something it was not derived from
  BREAK      asked for something that has no chosen setting: how it refuses

Run from the repo root:
  .venv/bin/python -m pytest scripts/tests/test_codec_settings.py -v

Needs on disk (paths from the repo root, taken from codec_settings.FIXED):
  results/fixed_lpc/fixed_lpc_train_joined.npz
  results/fixed_lpc/fixed_lpc_train_joined_run.json
  scripts/src/fit_fixed_lpc.py

NOT COVERED: whether each chosen value is the one the sweep files under
results/sweeps/ support (the reasons written in codec_settings.py). That needs
the rule for each choice stated exactly enough to test, and is checked by hand
against the "Predictor Settings" document for now.
"""
import hashlib
import json

import numpy as np
import pytest

from _common_real_speech import REPO, SRC
import codec_settings as cs
import dpcm_structure as ds
import lpc_predictor as lp
import quantizers as q

PREDICTORS = ("backward", "fixed")
ALL = [(p, name, bits) for p in PREDICTORS for name in q.QUANTIZERS for bits in cs.BITS]
ALL_IDS = [f"{p}-{name}-{bits}" for p, name, bits in ALL]


# ====================================================================== predictor specifications
class TestPredictorSpec:
    def test_backward_spec_is_accepted_by_the_predictor_and_the_codec(self):
        spec = cs.predictor_spec("backward")
        assert set(spec) == {"kind", "order", "frame", "window", "wncf"} and spec["kind"] == "backward"
        lp.backward_lpc(spec["order"], spec["frame"], spec["window"], spec["wncf"])   # raises if a value is refused
        ds.make_predictor(spec)

    def test_fixed_spec_has_the_keys_the_codec_reads(self):
        spec = cs.predictor_spec("fixed")
        assert set(spec) == {"kind", "coefs", "key"} and spec["kind"] == "fixed"

    @pytest.mark.parametrize("predictor", PREDICTORS)
    def test_each_call_returns_its_own_copy(self, predictor):
        """A caller that edits its spec must not change the chosen settings."""
        first = cs.predictor_spec(predictor)
        kept = dict(first)
        first["kind"] = "changed"
        first["extra"] = 1
        assert cs.predictor_spec(predictor) == kept

    @pytest.mark.parametrize("predictor", ("lms", ""))
    def test_break_predictor_with_no_chosen_settings(self, predictor):
        with pytest.raises(ValueError, match="no chosen settings for predictor"):
            cs.predictor_spec(predictor)
        for quantizer in ("mulaw", "jayant"):
            with pytest.raises(ValueError, match="no chosen settings for predictor"):
                cs.quantizer_param(predictor, quantizer, 4)


class TestGruSettings:
    """The GRU is a known predictor: it has the Jayant tables and, since
    2026-11-25, a V for the fixed laws. No checkpoint is chosen here
    (codec_settings.py, comments above V["gru"] and above PREDICTORS)."""

    def test_gru_is_listed_as_a_predictor(self):
        assert "gru" in cs.PREDICTORS and set(PREDICTORS) <= set(cs.PREDICTORS)

    def test_break_no_checkpoint_is_chosen_here(self):
        """predictor_spec has no answer for the GRU: the checkpoint path is a
        parameter of the script that runs the coder."""
        with pytest.raises(ValueError, match="no chosen settings for predictor"):
            cs.predictor_spec("gru")

    @pytest.mark.parametrize("bits", cs.BITS)
    def test_gru_jayant_table_is_the_one_the_other_predictors_use(self, bits):
        """Its training data is made by the fixed coder with these tables, so
        the GRU must get the same table as the fixed predictor at every bit depth."""
        table = cs.quantizer_param("gru", "jayant", bits)
        assert table == cs.quantizer_param("fixed", "jayant", bits) == cs.quantizer_param("backward", "jayant", bits)
        ds.Quantizer("jayant", bits, table)
        ds.Dequantizer("jayant", bits, table)

    @pytest.mark.parametrize("name", ("mulaw", "alaw", "uniform"))
    @pytest.mark.parametrize("bits", cs.BITS)
    def test_gru_v_for_the_fixed_laws_is_the_fixed_predictors(self, name, bits):
        """Hope, 2026-11-25 19:05 (codec_settings.py, comment above V["gru"]): the
        GRU's V is not swept. It is held at the V of its training data, which the
        fixed coder made, so at every law and bit depth it must equal the fixed
        predictor's V. Replaces test_break_gru_has_no_v_for_the_fixed_laws_yet
        (2026-11-28), which was written before that decision."""
        v = cs.quantizer_param("gru", name, bits)
        assert v == cs.quantizer_param("fixed", name, bits)
        ds.Quantizer(name, bits, v)
        ds.Dequantizer(name, bits, v)


# ====================================================================== quantizer parameters
class TestQuantizerParam:
    def test_bit_depths_are_the_project_range(self):
        assert tuple(cs.BITS) == (2, 3, 4, 5)

    @pytest.mark.parametrize("predictor,name,bits", ALL, ids=ALL_IDS)
    def test_every_chosen_value_builds_q_and_q_inverse(self, predictor, name, bits):
        qparam = cs.quantizer_param(predictor, name, bits)
        ds.Quantizer(name, bits, qparam)
        ds.Dequantizer(name, bits, qparam)

    @pytest.mark.parametrize("predictor,name,bits", ALL, ids=ALL_IDS)
    def test_every_chosen_value_survives_the_code_file_header(self, predictor, name, bits):
        """The decoder gets qparam from JSON. It must come back equal, so the
        decoder builds the same quantizer."""
        qparam = cs.quantizer_param(predictor, name, bits)
        assert json.loads(json.dumps(qparam)) == qparam

    @pytest.mark.parametrize("predictor,name,bits", ALL, ids=ALL_IDS)
    def test_every_step_stays_inside_the_gru_conditioning_range(self, predictor, name, bits):
        """gru_predictor.conditioning maps log2(step) from [-15, -1] to [0, 1]
        and does not clip. Every step these settings can produce must be inside."""
        law = q.Law(name, bits, cs.quantizer_param(predictor, name, bits))
        steps = (law.step_min, law.step_max) if name == "jayant" else (law.first_step,)
        for step in steps:
            assert -15.0 <= np.log2(step) <= -1.0

    @pytest.mark.parametrize("predictor", PREDICTORS)
    def test_reference_jayant_tables_are_the_ones_named(self, predictor):
        """2 bits: the 1973 table. 3, 4, 5 bits: Ch4 Eq. 4.94 with JAYANT_ALPHA."""
        assert cs.quantizer_param(predictor, "jayant", 2) == list(q.JAYANT_1973_DPCM[2])
        for bits in (3, 4, 5):
            assert cs.quantizer_param(predictor, "jayant", bits) == list(q.multipliers_eq494(bits, cs.JAYANT_ALPHA))

    def test_each_jayant_call_returns_its_own_list(self):
        first = cs.quantizer_param("backward", "jayant", 4)
        first[0] = 99.0
        assert cs.quantizer_param("backward", "jayant", 4)[0] != 99.0

    @pytest.mark.parametrize("bits", (1, 6, 0))
    @pytest.mark.parametrize("name", q.QUANTIZERS)
    def test_break_bit_depth_with_no_chosen_settings(self, name, bits):
        with pytest.raises(ValueError, match="no chosen settings for"):
            cs.quantizer_param("backward", name, bits)

    def test_break_quantizer_with_no_chosen_settings(self):
        with pytest.raises(ValueError, match="no chosen settings for quantizer"):
            cs.quantizer_param("fixed", "lloydmax", 4)


# ====================================================================== the fixed-LPC coefficient file
@pytest.fixture(scope="module")
def fixed_file():
    spec = cs.predictor_spec("fixed")
    npz = REPO / spec["coefs"]
    run = npz.with_name(npz.stem + "_run.json")
    for p in (npz, run):
        if not p.exists():
            pytest.fail(f"not found: {p}")
    return spec, np.load(npz), json.loads(run.read_text())


# (hash of the script that made the coefficient file, hash of the script now in the repo): what differs.
REVIEWED_FIT_SCRIPT_CHANGES = {
    ("14068155d70ea8651eec39b6e6625011e0ff413e788cf4ff34ac28bf2dd06cff",
     "fae1569801e92be9e4576709000682804127440aa73d5eba336628b8789917cc"):
        "Read 2026-11-25 (diff of the 2026-11-23 20:47 file against the 2026-11-25 16:09 file): 7 lines added, "
        "none changed or removed. All 7 are refusals before any file is read: paths or listed files containing "
        "test-clean, and --n-files below 1. lag_sums, residual_sums, solve and the Rxx line are untouched.",
}


class TestFixedCoefficientFile:
    def test_the_chosen_key_is_in_the_file_and_usable(self, fixed_file):
        spec, stored, _ = fixed_file
        assert spec["key"] in stored.files
        a = stored[spec["key"]]
        assert a.ndim == 1 and len(a) == int(spec["key"].split("_")[1]) and np.all(np.isfinite(a))
        lp.fixed_lpc(a)

    def test_reference_the_decoder_filter_is_stable(self, fixed_file):
        """The decoder runs 1 / (1 - sum a_k z^-k) on these coefficients for the
        whole utterance. Every pole must be inside the unit circle. Sayood's
        Eq. 11.35 estimate does not guarantee this by construction, so it is
        checked on the stored vector."""
        spec, stored, _ = fixed_file
        poles = np.roots(np.concatenate([[1.0], -stored[spec["key"]]]))
        assert np.max(np.abs(poles)) < 1.0

    def test_the_file_matches_its_run_record(self, fixed_file):
        """The coefficients in the .npz are the ones written in the run record,
        and they solve Sayood Eq. 11.34 for the Rxx written there."""
        spec, stored, run = fixed_file
        a = stored[spec["key"]]
        n = len(a)
        assert list(a) == run["orders"][spec["key"]]["coefficients"]
        rxx = np.array(run["rxx"])
        R = np.array([[rxx[abs(i - j)] for j in range(n)] for i in range(n)])
        assert np.allclose(R @ a, rxx[1:n + 1], rtol=1e-9, atol=1e-15)

    def test_the_file_was_made_by_the_fit_script_now_in_the_repo(self, fixed_file):
        """The run record holds the SHA-256 of fit_fixed_lpc.py at the time of
        the fit. It must equal the script now in scripts/src, or be a pair listed
        in REVIEWED_FIT_SCRIPT_CHANGES: an earlier version whose difference from
        the CURRENT script has been read and does not touch the fit. The table is
        keyed on both hashes, so any further edit to the script fails this test
        again until the new difference has been read and listed."""
        _, _, run = fixed_file
        now = hashlib.sha256((SRC / "fit_fixed_lpc.py").read_bytes()).hexdigest()
        made_by = run["source_sha256"]["fit_fixed_lpc.py"]
        assert made_by == now or (made_by, now) in REVIEWED_FIT_SCRIPT_CHANGES, (
            f"coefficients made by fit_fixed_lpc.py {made_by[:12]}, script in the repo is {now[:12]}; "
            "read the difference, then refit or list the pair in REVIEWED_FIT_SCRIPT_CHANGES")

    def test_the_fit_used_training_speech_only(self, fixed_file):
        """The fixed predictor is fitted on train-clean-100. No dev-clean or
        test-clean file may be in the list, or the evaluation sets leak into it."""
        _, _, run = fixed_file
        assert run["fs"] == 8000 and run["n_files"] == len(run["files"]) > 0
        assert all("train-clean-100" in f for f in run["files"])
        assert not any("dev-clean" in f or "test-clean" in f for f in run["files"])
        assert run["files"] == sorted(run["files"])                # joined in sorted path order
