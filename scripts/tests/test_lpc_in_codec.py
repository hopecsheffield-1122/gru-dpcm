"""lpc_predictor.py inside dpcm_structure.py, on real speech, and the command line end to end.

This file does NOT unit-test lpc_predictor.py; test_lpc_predictor.py (written in
another chat) does that on synthetic signals without dpcm_structure.py. This
file covers what that one cannot: the real linear predictors going through
encode() and decode() with the real quantizers, on a LibriSpeech file.

  REFERENCE  the code agrees with something it was not derived from
  BREAK      push it past where it works and assert HOW it fails

Run from the repo root:
  .venv/bin/python -m pytest scripts/tests/test_lpc_in_codec.py -v

Every setting is read from codec_settings.py (the chosen settings): the backward
predictor specification, the fixed predictor specification and its coefficient
file, and the quantizer parameter for each predictor, law and bit depth. No
setting is repeated in this file. Speech: the file named in the example command
at the top of dpcm_structure.py, data/wav8k/dev-clean/84/121123/84-121123-0000.wav.

Needs on disk: that wav file, and the coefficient file codec_settings.FIXED
names (results/fixed_lpc/fixed_lpc_train_joined.npz, from fit_fixed_lpc.py).

NOT COVERED in either LPC test file (listed by the other chat, still open):
  prediction gain against a closed-form answer; a signal whose coefficients
  change partway (adaptation speed); the backward fit under real quantization
  noise against an expected value (here it is only checked to be stable, and
  to be identical in encoder and decoder).

Refs: Ch5 = Ogunfunmi & Narasimha, Principles of Speech Coding, Chapter 5.
"""
import sys

import numpy as np
import pytest

from _common_real_speech import REPO, WAV, command_line_round_trip, read_speech
import codec_settings as cs
import dpcm_structure as ds
import lpc_predictor as lp
import quantizers as q

BACKWARD = cs.predictor_spec("backward")
FIXED = cs.predictor_spec("fixed")
ORDER, FRAME, WINDOW, WNCF = (BACKWARD[k] for k in ("order", "frame", "window", "wncf"))


def cases(predictor, bit_depths):
    return [(name, bits, cs.quantizer_param(predictor, name, bits)) for name in q.QUANTIZERS for bits in bit_depths]


CASES = cases("backward", cs.BITS)
IDS = [f"{name}-{bits}" for name, bits, _ in CASES]
CASES_FIXED = cases("fixed", cs.BITS)
CASES_2_AND_4 = cases("backward", (2, 4))
IDS_2_AND_4 = [f"{name}-{bits}" for name, bits, _ in CASES_2_AND_4]
JAYANT4 = cs.quantizer_param("backward", "jayant", 4)


@pytest.fixture(autouse=True)
def from_the_repo_root(monkeypatch):
    """codec_settings.FIXED names its coefficient file relative to the repo root."""
    monkeypatch.chdir(REPO)


@pytest.fixture(scope="module")
def speech():
    return read_speech()


@pytest.fixture(scope="module")
def x(speech):
    return speech[1].astype(np.float64) / 32768.0


@pytest.fixture(scope="module")
def fixed_spec():
    path = REPO / FIXED["coefs"]
    if not path.exists():
        pytest.fail(f"fixed-LPC coefficient file not found: {path}")
    return dict(FIXED)


@pytest.fixture
def refit_log(monkeypatch):
    """Wraps make_predictor so that each predictor instance's coefficients are
    recorded at every refit instant (n a multiple of FRAME). refit_log[0] is the
    encoder's predictor, refit_log[1] the decoder's. The predictor itself is the
    real one and is not changed."""
    real = ds.make_predictor
    log = []

    def make(spec):
        inner, states = real(spec), []
        log.append(states)

        def predictor(state, xr, n, deq):
            xe, new = inner(state, xr, n, deq)
            if n % FRAME == 0:
                states.append(np.array(new, copy=True))
            return xe, new
        return predictor
    monkeypatch.setattr(ds, "make_predictor", make)
    return log


def max_pole(a):
    """Largest pole radius of 1 / (1 - sum_k a_k z^-k)."""
    return float(np.max(np.abs(np.roots(np.concatenate([[1.0], -np.asarray(a)])))))


# ====================================================================== decoder = encoder
class TestDecoderReproducesEncoder:
    @pytest.mark.parametrize("name,bits,qparam", CASES, ids=IDS)
    def test_backward_lpc(self, x, name, bits, qparam):
        """decode() gets the codes and the specification, never x. With the
        real backward LPC in the loop, its output must equal the encoder's
        local reconstruction bit for bit, over the whole utterance."""
        trace = {}
        codes = ds.encode(x, name, bits, qparam, BACKWARD, trace=trace)
        xr = ds.decode(codes, name, bits, qparam, BACKWARD)
        assert codes.dtype == np.uint8 and len(codes) == len(x) and int(codes.max()) < 2 ** bits
        assert np.all(np.isfinite(trace["xr_local"])) and np.all(np.isfinite(trace["xe"]))
        assert np.array_equal(xr, trace["xr_local"])

    @pytest.mark.parametrize("name,bits,qparam", CASES_FIXED, ids=IDS)
    def test_fixed_lpc(self, x, fixed_spec, name, bits, qparam):
        trace = {}
        codes = ds.encode(x, name, bits, qparam, fixed_spec, trace=trace)
        xr = ds.decode(codes, name, bits, qparam, fixed_spec)
        assert np.all(np.isfinite(trace["xr_local"]))
        assert np.array_equal(xr, trace["xr_local"])

    def test_encoding_twice_gives_identical_codes(self, x):
        """Each encode() builds a new predictor. If the predictor kept anything
        between instances, the second run would differ from the first."""
        assert np.array_equal(ds.encode(x, "jayant", 4, JAYANT4, BACKWARD), ds.encode(x, "jayant", 4, JAYANT4, BACKWARD))

    @pytest.mark.parametrize("change", [{"order": ORDER - 2}, {"frame": 2 * FRAME}, {"window": WINDOW + 40},
                                        {"wncf": 1.0 if WNCF != 1.0 else 1.0001}],
                             ids=["order", "frame", "window", "wncf"])
    def test_break_decoder_with_a_different_backward_setting_is_detected(self, x, change):
        """Negative control: the bit-for-bit equality is able to fail. A decoder
        whose backward LPC differs in order, refit interval, window or white
        noise correction does not reproduce the encoder."""
        trace = {}
        codes = ds.encode(x, "jayant", 4, JAYANT4, BACKWARD, trace=trace)
        xr = ds.decode(codes, "jayant", 4, JAYANT4, {**BACKWARD, **change})
        assert not np.array_equal(xr, trace["xr_local"])

    def test_break_decoder_with_the_other_predictor_is_detected(self, x, fixed_spec):
        trace = {}
        codes = ds.encode(x, "jayant", 4, JAYANT4, BACKWARD, trace=trace)
        assert not np.array_equal(ds.decode(codes, "jayant", 4, JAYANT4, fixed_spec), trace["xr_local"])


# ====================================================================== the backward fit inside the coder
class TestBackwardFitInsideTheCoder:
    @pytest.mark.parametrize("name,bits,qparam", CASES_2_AND_4, ids=IDS_2_AND_4)
    def test_decoder_refits_equal_encoder_refits_and_all_are_stable(self, x, refit_log, name, bits, qparam):
        """Inside the coder the backward fit sees reconstructed samples, with
        the real quantizer's noise in them. At every refit instant the decoder's
        coefficients must equal the encoder's exactly, be finite, and put every
        pole of 1 / A(z) inside the unit circle (or the decoder's feedback loop
        could grow without bound)."""
        codes = ds.encode(x, name, bits, qparam, BACKWARD)
        ds.decode(codes, name, bits, qparam, BACKWARD)
        enc, dec = refit_log
        assert len(enc) == len(dec) == -(-len(x) // FRAME)
        assert all(np.array_equal(a, b) for a, b in zip(enc, dec))
        assert all(np.all(np.isfinite(a)) for a in enc)
        nonzero = [a for a in enc if np.any(a)]
        assert len(nonzero) >= 50
        assert max(max_pole(a) for a in nonzero) < 1.0

    def test_break_coarse_quantization_moves_the_fit_away_from_the_clean_one(self, x, refit_log):
        """The fit on reconstructed samples is not the fit on the clean signal.
        Measured as the mean distance between the two coefficient sets over all
        refits, 2-bit coding is further from the clean-history fit than 5-bit
        coding. (How far it should be is the open item in the header.)"""
        clean, state = [], None
        pred = lp.backward_lpc(ORDER, FRAME, WINDOW, WNCF)
        for n in range(len(x)):
            _, state = pred(state, x, n, None)
            if n % FRAME == 0:
                clean.append(np.array(state, copy=True))
        distance = {}
        for bits in (2, 5):
            del refit_log[:]
            ds.encode(x, "jayant", bits, cs.quantizer_param("backward", "jayant", bits), BACKWARD)
            distance[bits] = np.mean([np.linalg.norm(a - c) for a, c in zip(refit_log[0], clean)])
        assert distance[5] > 0.0
        assert distance[2] > distance[5]

    def test_prediction_gain_is_above_one_on_speech(self, x):
        """The trace gives d(n). With the backward LPC on speech the difference
        signal has less power than the input (prediction gain above 1), which
        is the reason for differential coding (Ch5 Eq. 5.9 and the text after
        Eq. 5.12). A sanity check, not a comparison with a known value."""
        trace = {}
        ds.encode(x, "jayant", 4, JAYANT4, BACKWARD, trace=trace)
        assert np.array_equal(trace["d"], x - trace["xe"])
        assert np.var(x) / np.var(trace["d"]) > 1.0


# ====================================================================== make_predictor
class TestMakePredictor:
    def test_backward_specification_builds_the_backward_predictor(self, x):
        """Same output as backward_lpc() called directly with the four settings."""
        built = ds.make_predictor(BACKWARD)
        direct = lp.backward_lpc(ORDER, FRAME, WINDOW, WNCF)
        s1 = s2 = None
        start = max(int(np.argmax(np.abs(x))) - 400, 0)
        seg = x[start:start + 800]
        for n in range(800):
            e1, s1 = built(s1, seg, n, None)
            e2, s2 = direct(s2, seg, n, None)
            assert e1 == e2

    def test_fixed_specification_loads_the_coefficients_by_key(self, x, fixed_spec):
        built = ds.make_predictor(fixed_spec)
        a = np.load(fixed_spec["coefs"])[fixed_spec["key"]]
        for n in (0, 5, 500):
            past = np.array([x[n - k] if n - k >= 0 else 0.0 for k in range(1, len(a) + 1)])
            assert built(None, x, n, None)[0] == pytest.approx(float(np.dot(a, past)), rel=1e-12, abs=1e-15)

    def test_break_unknown_kind(self):
        with pytest.raises(ValueError, match="unknown predictor"):
            ds.make_predictor({"kind": "lms"})

    def test_break_backward_specification_without_wncf(self):
        """A specification written before wncf existed (order, frame, window
        only) is refused with a KeyError naming the missing setting. A code
        file made with the earlier dpcm_structure.py therefore cannot be
        decoded by this one."""
        old = {"kind": "backward", "order": ORDER, "frame": FRAME, "window": WINDOW}
        with pytest.raises(KeyError, match="wncf"):
            ds.make_predictor(old)

    def test_break_fixed_key_not_in_the_file(self, fixed_spec):
        with pytest.raises(KeyError):
            ds.make_predictor({**fixed_spec, "key": "not_a_key"})

    def test_break_fixed_file_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ds.make_predictor({"kind": "fixed", "coefs": str(tmp_path / "nothing_here.npz"), "key": FIXED["key"]})


# ====================================================================== command line
class TestCommandLine:
    JAYANT_FLAGS = ["--multipliers", *[repr(m) for m in JAYANT4]]
    BACKWARD_FLAGS = ["--predictor", "backward", "--order", str(ORDER), "--frame", str(FRAME), "--window", str(WINDOW),
                      "--wncf", repr(WNCF)]
    FIXED_FLAGS = ["--predictor", "fixed", "--coefs", FIXED["coefs"], "--key", FIXED["key"]]

    def test_encode_then_decode_jayant_backward(self, tmp_path):
        """encode and decode as separate processes at the chosen settings. The
        header check inside compares the whole specification, wncf included."""
        raw, decoded = command_line_round_trip(tmp_path, WAV, "jayant", 4, self.JAYANT_FLAGS, JAYANT4, self.BACKWARD_FLAGS, BACKWARD)
        # The decoded file is the speech, not just a self-consistent signal:
        # its error power is below the signal power (SNR above 0 dB).
        err = raw.astype(np.float64) - decoded.astype(np.float64)
        assert np.sum(err ** 2) < np.sum(raw.astype(np.float64) ** 2)

    def test_encode_then_decode_mulaw_backward(self, tmp_path):
        v = cs.quantizer_param("backward", "mulaw", 4)
        command_line_round_trip(tmp_path, WAV, "mulaw", 4, ["--qparam", repr(v)], v, self.BACKWARD_FLAGS, BACKWARD)

    def test_encode_then_decode_jayant_fixed(self, tmp_path, fixed_spec):
        table = cs.quantizer_param("fixed", "jayant", 4)
        command_line_round_trip(tmp_path, WAV, "jayant", 4, ["--multipliers", *[repr(m) for m in table]], table,
                                self.FIXED_FLAGS, fixed_spec)

    def test_break_backward_without_wncf_is_refused(self, tmp_path, monkeypatch, capsys):
        """wncf has no default. Leaving it off stops the program (exit status 2)
        before anything is encoded."""
        out = tmp_path / "out.npz"
        monkeypatch.setattr(sys, "argv", ["dpcm_structure.py", "encode", str(WAV), str(out), "--quantizer", "jayant",
                                          "--bits", "4", *self.JAYANT_FLAGS, *self.BACKWARD_FLAGS[:-2]])
        with pytest.raises(SystemExit) as stop:
            ds.main()
        assert stop.value.code == 2
        assert "--predictor backward needs --wncf" in capsys.readouterr().err
        assert not out.exists()
