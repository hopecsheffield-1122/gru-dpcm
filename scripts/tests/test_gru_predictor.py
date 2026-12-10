"""Tests for gru_predictor.py, alone and inside dpcm_structure.py, on real speech.

Rewritten 2026-11-25 for the 2026-11-24 version of gru_predictor.py: zoneout on
the hidden state in place of dropout, a loop over torch.nn.GRUCell in place of
torch.nn.GRU, checkpoint config key "zoneout", hidden state of shape (1, hidden).

NO TRAINED MODEL IS USED. Each test builds a GRU with PyTorch's random initial
weights, saves it with gru_predictor.save_checkpoint and loads it the way the
codec does. That is enough for what these tests are for: the GRU step and the
zoneout rule are the ones in the file header, the encoder's and the decoder's
predictor do identical arithmetic, the hidden state is handed on correctly, and
the conditioning is what the header says. It says nothing about how well a GRU
predicts speech.

  REFERENCE  the code agrees with something it was not derived from
  BREAK      push it past where it works and assert HOW it fails

Run from the repo root:
  .venv/bin/python -m pytest scripts/tests/test_gru_predictor.py -v

Values used, and where each comes from:
  hidden   the smallest value of codec_settings.GRU_HIDDEN_GRID
  window   codec_settings.gru_training()["window"]
  zoneout  0.25, ON PURPOSE not the chosen training value. It has to be well
           above 0 so that a predictor left in training mode gives different
           output on every call, and it must not be 0.5, where swapping p and
           1 - p would go unnoticed.
  Jayant   codec_settings.quantizer_param("gru", "jayant", bits)
  V        1.0 for mu-law, A-law and uniform: codec_settings has no V for the
           GRU yet. These tests check exactness, which does not depend on V.

Speech: one second (samples 8000 to 15999) of
data/wav8k/dev-clean/84/121123/84-121123-0000.wav. One second because the GRU
is called once per sample from Python.

NOT COVERED: a trained checkpoint; training (train_gru.py, make_gru_dataset.py);
the GPU. The predictor runs on the CPU in float64 by design, so GPU run-to-run
differences do not enter encode()/decode().
"""
import numpy as np
import pytest
import torch
from scipy.io import wavfile

from _common_real_speech import command_line_round_trip, read_speech
import codec_settings as cs
import dpcm_structure as ds
import gru_predictor as gp
import quantizers as q

HIDDEN, WINDOW, ZONEOUT = min(cs.GRU_HIDDEN_GRID), cs.gru_training()["window"], 0.25
INPUT = 1 + gp.COND_DIM
CONFIGS = {"windowed": {"variant": "windowed", "hidden": HIDDEN, "zoneout": ZONEOUT, "window": WINDOW},
           "stateful": {"variant": "stateful", "hidden": HIDDEN, "zoneout": ZONEOUT}}
RUN_INFO = {"note": "UNTRAINED: random initial weights, for tests only", "seed": 0}
JAYANT4 = cs.quantizer_param("gru", "jayant", 4)


def gru_step_by_hand(cell, u, h):
    """One GRU step written out from the equations in the gru_predictor.py
    header, in NumPy, from the cell's weights. u (I,), h (H,) -> g (H,)."""
    w_ih, w_hh = cell.weight_ih.detach().numpy(), cell.weight_hh.detach().numpy()
    b_ih, b_hh = cell.bias_ih.detach().numpy(), cell.bias_hh.detach().numpy()
    hid = len(h)
    gi, gh = w_ih @ u + b_ih, w_hh @ h + b_hh
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))
    r = sig(gi[:hid] + gh[:hid])
    z = sig(gi[hid:2 * hid] + gh[hid:2 * hid])
    n = np.tanh(gi[2 * hid:] + r * gh[2 * hid:])
    return (1 - z) * n + z * h


@pytest.fixture(scope="module")
def excerpt():
    """One second of the speech file, as int16."""
    _, raw = read_speech()
    cut = raw[8000:16000]
    assert np.any(cut != 0)
    return cut


@pytest.fixture(scope="module")
def x(excerpt):
    return excerpt.astype(np.float64) / 32768.0


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """Untrained checkpoints: checkpoints[variant][seed] -> path."""
    folder = tmp_path_factory.mktemp("untrained_gru")
    paths = {}
    for variant, config in CONFIGS.items():
        paths[variant] = {}
        for seed in (0, 1):
            torch.manual_seed(seed)
            path = folder / f"untrained_{variant}_seed{seed}.pt"
            gp.save_checkpoint(path, gp.build_model(config), config, {**RUN_INFO, "seed": seed})
            paths[variant][seed] = str(path)
    return paths


def run_predictor(predictor, xr, n_samples, deq, poison=False):
    out, state = [], None
    for n in range(n_samples):
        seen = xr
        if poison:
            seen = xr.copy()
            seen[n:] = 1e6
        xe, state = predictor(state, seen, n, deq)
        out.append(xe)
    return np.array(out), state


def fixed_step_deq():
    """A Dequantizer whose step never changes (uniform, 4 bits, V = 1: step 0.125)."""
    return ds.Dequantizer("uniform", 4, 1.0)


# ====================================================================== conditioning
class TestConditioning:
    def test_reference_by_hand(self):
        """one-hot over (mulaw, alaw, uniform, jayant); (bits - 2) / 3;
        log2(step) mapped so that 2^-15 -> 0 and 2^-1 -> 1."""
        assert gp.QUANT_ORDER == ds.QUANTIZERS == ("mulaw", "alaw", "uniform", "jayant")
        assert gp.COND_DIM == 6
        assert gp.conditioning("mulaw", 2, -15.0).tolist() == [1, 0, 0, 0, 0.0, 0.0]
        assert gp.conditioning("jayant", 5, -1.0).tolist() == [0, 0, 0, 1, 1.0, 1.0]
        c = gp.conditioning("uniform", 4, -8.0)
        assert c.tolist() == pytest.approx([0, 0, 1, 0, 2 / 3, 0.5], rel=1e-12)
        assert c.dtype == np.float64

    def test_reference_array_of_steps(self):
        c = gp.conditioning("alaw", 3, np.array([-15.0, -8.0, -1.0]))
        assert c.shape == (3, 6)
        assert c[:, 1].tolist() == [1, 1, 1] and c[:, 5].tolist() == pytest.approx([0.0, 0.5, 1.0])

    @pytest.mark.parametrize("name", ds.QUANTIZERS)
    @pytest.mark.parametrize("bits", (2, 3, 4, 5))
    def test_every_step_the_codec_can_produce_maps_into_0_to_1(self, name, bits):
        """With V = 1 for the fixed laws and Jayant's own limits, the smallest
        and largest step of each configuration stay inside the mapped range."""
        law = q.Law(name, bits, q.JAYANT_1973_DPCM[bits] if name == "jayant" else 1.0)
        steps = (law.step_min, law.step_max) if name == "jayant" else (law.first_step,)
        for step in steps:
            assert 0.0 <= gp.conditioning(name, bits, np.log2(step))[5] <= 1.0

    def test_break_out_of_range_inputs_are_not_clipped(self):
        """Nothing limits the conditioning to 0..1. A step above 0.5 (a fixed
        law with V above 1 at 2 bits), a step below 1 LSB, or a bit depth
        outside 2..5 gives a value the GRU never saw in training."""
        assert gp.conditioning("uniform", 2, np.log2(1.0))[5] == pytest.approx(15 / 14)
        assert gp.conditioning("uniform", 5, np.log2(2.0 ** -17))[5] == pytest.approx(-2 / 14)
        assert gp.conditioning("jayant", 1, -8.0)[4] == pytest.approx(-1 / 3)
        assert gp.conditioning("jayant", 8, -8.0)[4] == pytest.approx(2.0)

    def test_break_unknown_quantizer(self):
        with pytest.raises(ValueError):
            gp.conditioning("lloydmax", 4, -8.0)


# ====================================================================== checkpoint
class TestCheckpoint:
    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_save_then_load_returns_the_same_model(self, checkpoints, variant):
        torch.manual_seed(0)
        original = gp.build_model(CONFIGS[variant])
        model, config, run_info = gp.load_checkpoint(checkpoints[variant][0])
        assert config == CONFIGS[variant]
        assert run_info == RUN_INFO
        assert type(model) is type(original)
        for (name_a, a), (name_b, b) in zip(original.state_dict().items(), model.state_dict().items()):
            assert name_a == name_b and torch.equal(a, b)

    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_layout_is_one_gru_cell_and_one_linear_layer(self, checkpoints, variant):
        """rnn is the ZoneoutGRUCell, rnn.cell a torch.nn.GRUCell with input
        size 1 + 6: weight_ih is (3 * hidden, 7), rows in the order r, z, n.
        No dropout layer is left anywhere in the model."""
        model, _, _ = gp.load_checkpoint(checkpoints[variant][0])
        assert isinstance(model.rnn, gp.ZoneoutGRUCell) and isinstance(model.rnn.cell, torch.nn.GRUCell)
        assert model.rnn.zoneout == ZONEOUT and model.rnn.hidden == HIDDEN
        assert tuple(model.rnn.cell.weight_ih.shape) == (3 * HIDDEN, INPUT)
        assert tuple(model.rnn.cell.weight_hh.shape) == (3 * HIDDEN, HIDDEN)
        assert tuple(model.out.weight.shape) == (1, HIDDEN)
        assert not any(isinstance(m, torch.nn.Dropout) for m in model.modules())
        assert sorted(model.state_dict()) == ["out.bias", "out.weight", "rnn.cell.bias_hh", "rnn.cell.bias_ih",
                                              "rnn.cell.weight_hh", "rnn.cell.weight_ih"]

    def test_break_unknown_variant(self):
        with pytest.raises(ValueError, match="unknown GRU variant"):
            gp.build_model({"variant": "lstm", "hidden": 8, "zoneout": 0.0})

    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_break_config_from_before_zoneout_does_not_build(self, variant):
        """A config with the old "dropout" key and no "zoneout" is refused with
        a KeyError naming the missing key, so a checkpoint from the earlier
        gru_predictor.py cannot be loaded by mistake."""
        old = {"variant": variant, "hidden": HIDDEN, "dropout": 0.5, "window": WINDOW}
        with pytest.raises(KeyError, match="zoneout"):
            gp.build_model(old)

    @pytest.mark.parametrize("bad", (1.0, 1.5, -0.1, float("nan")))
    def test_break_zoneout_outside_0_to_1_is_refused(self, bad):
        """Zoneout 1 would freeze the state forever; refused when the model is built."""
        with pytest.raises(ValueError, match="zoneout must be in"):
            gp.build_model({"variant": "stateful", "hidden": HIDDEN, "zoneout": bad})
        with pytest.raises(ValueError, match="zoneout must be in"):
            gp.ZoneoutGRUCell(INPUT, HIDDEN, bad)


# ====================================================================== the GRU step and zoneout
class TestZoneoutGRUCell:
    """The recurrence itself, against two things it was not built from: the
    equations written out in NumPy, and torch.nn.GRU."""

    @staticmethod
    def cell(p, seed=0):
        torch.manual_seed(seed)
        return gp.ZoneoutGRUCell(INPUT, HIDDEN, p).double()

    @staticmethod
    def inputs(batch, seed=1):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((batch, INPUT)), rng.standard_normal((batch, HIDDEN))

    def test_reference_zoneout_zero_is_the_gru_step_of_the_header(self):
        """p = 0: h' = g = (1 - z) n + z h, with r, z, n as in the header."""
        cell = self.cell(0.0).eval()
        u, h = self.inputs(4)
        with torch.no_grad():
            out = cell(torch.from_numpy(u), torch.from_numpy(h)).numpy()
        for i in range(4):
            assert np.allclose(out[i], gru_step_by_hand(cell.cell, u[i], h[i]), rtol=1e-12, atol=1e-14)

    def test_reference_outside_training_is_the_expectation_of_the_mask(self):
        """eval: h' = p h + (1 - p) g (Krueger et al. 2017, Sec. 1), with p the
        weight of the OLD state. Checked at p = 0.25, where swapping p and
        1 - p gives a different answer."""
        cell = self.cell(0.25).eval()
        u, h = self.inputs(4)
        with torch.no_grad():
            out = cell(torch.from_numpy(u), torch.from_numpy(h)).numpy()
        for i in range(4):
            g = gru_step_by_hand(cell.cell, u[i], h[i])
            assert np.allclose(out[i], 0.25 * h[i] + 0.75 * g, rtol=1e-12, atol=1e-14)
            assert not np.allclose(out[i], 0.75 * h[i] + 0.25 * g, rtol=1e-6, atol=1e-9)

    def test_reference_in_training_each_unit_is_the_old_value_or_the_new_one(self):
        """train: every unit of h' is exactly h (zoned out) or exactly g, never
        a mix and never scaled (Krueger Sec. 3). Over 400 x hidden units the
        fraction that kept the old value is p = 0.25 within 0.03."""
        cell = self.cell(0.25).train()
        u, h = self.inputs(400)
        torch.manual_seed(0)
        with torch.no_grad():
            out = cell(torch.from_numpy(u), torch.from_numpy(h)).numpy()
        g = np.array([gru_step_by_hand(cell.cell, u[i], h[i]) for i in range(400)])
        kept_old, took_new = out == h, np.isclose(out, g, rtol=1e-12, atol=1e-14)
        assert np.all(kept_old | took_new)
        assert np.mean(kept_old) == pytest.approx(0.25, abs=0.03)

    def test_break_training_mode_draws_a_new_mask_on_every_call(self):
        cell = self.cell(0.25).train()
        u, h = (torch.from_numpy(a) for a in self.inputs(4))
        with torch.no_grad():
            assert not torch.equal(cell(u, h), cell(u, h))

    def test_zoneout_zero_is_the_same_in_training_and_outside(self):
        """With p = 0 no mask is drawn, so train() and eval() agree exactly."""
        cell = self.cell(0.0)
        u, h = (torch.from_numpy(a) for a in self.inputs(4))
        with torch.no_grad():
            assert torch.equal(cell.train()(u, h), cell.eval()(u, h))

    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_reference_zoneout_zero_model_equals_torch_nn_gru(self, x, variant):
        """The file header says the loop over GRUCell with zoneout 0 is
        torch.nn.GRU. Same weights copied into a torch.nn.GRU, same input:
        the predictions agree to 1e-12."""
        torch.manual_seed(0)
        config = {**CONFIGS[variant], "zoneout": 0.0}
        model = gp.build_model(config).double().eval()
        ref = torch.nn.GRU(INPUT, HIDDEN, batch_first=True).double()
        with torch.no_grad():
            ref.weight_ih_l0.copy_(model.rnn.cell.weight_ih)
            ref.weight_hh_l0.copy_(model.rnn.cell.weight_hh)
            ref.bias_ih_l0.copy_(model.rnn.cell.bias_ih)
            ref.bias_hh_l0.copy_(model.rnn.cell.bias_hh)
            t_len = 300
            cond = torch.from_numpy(np.tile(gp.conditioning("uniform", 4, np.log2(0.125)), (t_len, 1)))
            if variant == "stateful":
                prev = torch.from_numpy(np.concatenate([[0.0], x[:t_len - 1]]))
                ours, h_last = model(prev[None], cond[None])
                y, h_ref = ref(torch.cat([prev[:, None], cond], dim=-1)[None])
                expected = model.out(y)[0, :, 0]
                assert torch.allclose(h_last, h_ref[0], rtol=1e-12, atol=1e-14)
                assert torch.allclose(ours[0], expected, rtol=1e-12, atol=1e-14)
            else:
                hist = torch.from_numpy(x[100:100 + WINDOW].copy())
                ours = model(hist[None], cond[:1])
                y, _ = ref(torch.cat([hist[:, None], cond[:WINDOW]], dim=-1)[None])
                assert torch.allclose(ours, model.out(y[:, -1])[:, 0], rtol=1e-12, atol=1e-14)


# ====================================================================== the predictor function
class TestPredictor:
    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_returns_a_python_float_and_the_right_state(self, checkpoints, x, variant):
        predictor = gp.gru_predictor(checkpoints[variant][0])
        deq = fixed_step_deq()
        xe, state = predictor(None, x, 0, deq)
        assert type(xe) is float and np.isfinite(xe)
        if variant == "stateful":
            assert tuple(state.shape) == (1, HIDDEN) and state.dtype == torch.float64
        else:
            assert state is None                                   # the windowed GRU keeps nothing between samples

    def test_reference_stateful_step_by_step_equals_one_pass_over_the_sequence(self, checkpoints, x):
        """Carrying the hidden state from call to call must give the same
        predictions as PyTorch running the whole sequence in one forward pass
        from a zero state. Checks the state hand-off and the input at n = 0."""
        t_len = 400
        deq = fixed_step_deq()
        stepwise, _ = run_predictor(gp.gru_predictor(checkpoints["stateful"][0]), x, t_len, deq)
        model, _, _ = gp.load_checkpoint(checkpoints["stateful"][0])
        model = model.double().eval()
        prev = np.concatenate([[0.0], x[:t_len - 1]])
        cond = np.tile(gp.conditioning("uniform", 4, np.log2(0.125)), (t_len, 1))
        with torch.no_grad():
            whole, _ = model(torch.from_numpy(prev)[None], torch.from_numpy(cond)[None])
        assert np.allclose(stepwise, whole[0].numpy(), rtol=1e-9, atol=1e-12)

    @pytest.mark.parametrize("n", (0, 3, 10, 57))
    def test_reference_windowed_input_is_the_last_window_oldest_first(self, checkpoints, x, n):
        """The window handed to the GRU is xr[n-10 .. n-1], oldest first, with
        zeros before the start of the signal."""
        deq = fixed_step_deq()
        xe, _ = gp.gru_predictor(checkpoints["windowed"][0])(None, x, n, deq)
        hist = np.zeros(WINDOW)
        for lag in range(1, WINDOW + 1):                           # built lag by lag, not by slicing
            if n - lag >= 0:
                hist[WINDOW - lag] = x[n - lag]
        model, _, _ = gp.load_checkpoint(checkpoints["windowed"][0])
        model = model.double().eval()
        cond = torch.from_numpy(gp.conditioning("uniform", 4, np.log2(0.125)))
        with torch.no_grad():
            expected = float(model(torch.from_numpy(hist)[None], cond[None]))
        assert xe == pytest.approx(expected, rel=1e-12, abs=1e-15)

    def test_windowed_prediction_does_not_depend_on_earlier_calls(self, checkpoints, x):
        """The windowed GRU starts from a zero state for every prediction. The
        answer for sample 57 from a predictor that has already been called for
        samples 0 to 56 equals the answer from a predictor called for 57 only."""
        deq = fixed_step_deq()
        used = gp.gru_predictor(checkpoints["windowed"][0])
        run_predictor(used, x, 57, deq)
        fresh = gp.gru_predictor(checkpoints["windowed"][0])
        assert used(None, x, 57, deq)[0] == fresh(None, x, 57, deq)[0]

    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_break_never_reads_a_sample_it_should_not_have(self, checkpoints, x, variant):
        """The prediction for sample n uses xr[:n] only. The decoder has
        nothing else, and the bit-exact encoder/decoder tests cannot see a
        look-ahead (both sides hold zeros there)."""
        deq = fixed_step_deq()
        clean, _ = run_predictor(gp.gru_predictor(checkpoints[variant][0]), x, 300, deq)
        poisoned, _ = run_predictor(gp.gru_predictor(checkpoints[variant][0]), x, 300, deq, poison=True)
        assert np.array_equal(clean, poisoned)

    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_two_instances_give_identical_output(self, checkpoints, x, variant):
        """Zoneout is 0.25 in these checkpoints. Two predictors loaded from the
        same file agree exactly only because the predictor runs in eval mode."""
        deq = fixed_step_deq()
        a, _ = run_predictor(gp.gru_predictor(checkpoints[variant][0]), x, 300, deq)
        b, _ = run_predictor(gp.gru_predictor(checkpoints[variant][0]), x, 300, deq)
        assert np.array_equal(a, b)

    def test_break_training_mode_is_not_repeatable(self, checkpoints, x):
        """What the test above protects against: the same model left in
        training mode gives a different answer on the second call."""
        model, _, _ = gp.load_checkpoint(checkpoints["windowed"][0])
        model = model.double().train()
        hist = torch.from_numpy(x[100:100 + WINDOW].copy())[None]
        cond = torch.from_numpy(gp.conditioning("uniform", 4, np.log2(0.125)))[None]
        torch.manual_seed(0)
        with torch.no_grad():
            first, second = float(model(hist, cond)), float(model(hist, cond))
        assert first != second

    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_the_predictor_uses_the_zoneout_value_in_the_checkpoint(self, checkpoints, x, tmp_path, variant):
        """The coder's prediction with zoneout 0.25 differs from the same
        weights run with zoneout 0: the zoneout value in the checkpoint is
        part of the predictor, in the encoder and in the decoder."""
        deq = fixed_step_deq()
        with_zoneout, _ = run_predictor(gp.gru_predictor(checkpoints[variant][0]), x, 100, deq)
        model, config, _ = gp.load_checkpoint(checkpoints[variant][0])
        plain = gp.build_model({**config, "zoneout": 0.0})
        plain.load_state_dict(model.state_dict())
        path = str(tmp_path / "zoneout0.pt")
        gp.save_checkpoint(path, plain, {**config, "zoneout": 0.0}, RUN_INFO)
        without, _ = run_predictor(gp.gru_predictor(path), x, 100, deq)
        assert not np.allclose(with_zoneout[WINDOW:], without[WINDOW:], rtol=1e-6, atol=1e-9)

    def test_break_float32_arithmetic_does_not_match_float64(self, checkpoints, x):
        """The codec's predictor is float64. The same weights run in float32
        (what a GPU training loop uses) agree to about 1e-6 but not bit for
        bit, so a decoder in a different precision would not reproduce the
        encoder."""
        t_len = 400
        prev = np.concatenate([[0.0], x[:t_len - 1]])
        cond = np.tile(gp.conditioning("uniform", 4, np.log2(0.125)), (t_len, 1))
        model, _, _ = gp.load_checkpoint(checkpoints["stateful"][0])
        with torch.no_grad():
            lo, _ = model.float().eval()(torch.from_numpy(prev).float()[None], torch.from_numpy(cond).float()[None])
            lo = lo[0].double().numpy()
            hi, _ = model.double().eval()(torch.from_numpy(prev)[None], torch.from_numpy(cond)[None])
            hi = hi[0].numpy()
        assert not np.array_equal(lo, hi)
        assert np.max(np.abs(lo - hi)) < 1e-4


# ====================================================================== in the codec, real speech
CODEC_CASES = ([(variant, name, 4) for variant in ("windowed", "stateful") for name in ds.QUANTIZERS]
               + [("stateful", "jayant", bits) for bits in (2, 3, 5)])
CODEC_IDS = [f"{variant}-{name}-{bits}" for variant, name, bits in CODEC_CASES]


class TestInTheCodec:
    @pytest.mark.parametrize("variant,name,bits", CODEC_CASES, ids=CODEC_IDS)
    def test_decoder_reproduces_encoder(self, checkpoints, x, variant, name, bits):
        """decode() gets the codes and the specification, never x. It loads its
        own copy of the checkpoint and starts from its own zero state. Its
        output must equal the encoder's local reconstruction bit for bit."""
        qparam = cs.quantizer_param("gru", "jayant", bits) if name == "jayant" else 1.0
        spec = {"kind": "gru", "model": checkpoints[variant][0]}
        trace = {}
        codes = ds.encode(x, name, bits, qparam, spec, trace=trace)
        xr = ds.decode(codes, name, bits, qparam, spec)
        assert np.all(np.isfinite(trace["xr_local"])) and np.all(np.isfinite(trace["xe"]))
        assert np.array_equal(xr, trace["xr_local"])

    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_encoding_twice_gives_identical_codes(self, checkpoints, x, variant):
        """A second encode() must start from a fresh zero hidden state, not
        from where the first one ended."""
        spec = {"kind": "gru", "model": checkpoints[variant][0]}
        first = ds.encode(x, "jayant", 4, JAYANT4, spec)
        second = ds.encode(x, "jayant", 4, JAYANT4, spec)
        assert np.array_equal(first, second)

    @pytest.mark.parametrize("variant", ("windowed", "stateful"))
    def test_break_decoder_with_different_weights_is_detected(self, checkpoints, x, variant):
        """Negative control: the bit-for-bit equality is able to fail."""
        trace = {}
        codes = ds.encode(x, "jayant", 4, JAYANT4, {"kind": "gru", "model": checkpoints[variant][0]}, trace=trace)
        xr = ds.decode(codes, "jayant", 4, JAYANT4, {"kind": "gru", "model": checkpoints[variant][1]})
        assert not np.array_equal(xr, trace["xr_local"])

    def test_break_decoder_with_the_other_variant_is_detected(self, checkpoints, x):
        trace = {}
        codes = ds.encode(x, "jayant", 4, JAYANT4, {"kind": "gru", "model": checkpoints["stateful"][0]}, trace=trace)
        xr = ds.decode(codes, "jayant", 4, JAYANT4, {"kind": "gru", "model": checkpoints["windowed"][0]})
        assert not np.array_equal(xr, trace["xr_local"])

    def test_the_step_reaches_the_gru_through_the_conditioning(self, checkpoints, x):
        """With Jayant the step changes every sample. If the conditioning did
        not carry it, the prediction would be the same whatever the step; here
        two different steps give two different predictions for the same history."""
        predictor = gp.gru_predictor(checkpoints["windowed"][0])
        a, b = ds.Dequantizer("jayant", 4, JAYANT4), ds.Dequantizer("jayant", 4, JAYANT4)
        b.step = 64 * a.step
        assert predictor(None, x, 50, a)[0] != predictor(None, x, 50, b)[0]


# ====================================================================== command line
def test_command_line_encode_then_decode_with_a_gru(tmp_path, checkpoints, excerpt):
    """encode and decode as two separate processes, each loading the
    checkpoint named in the code file's header."""
    wav_in = tmp_path / "excerpt.wav"
    wavfile.write(wav_in, 8000, excerpt)
    model = checkpoints["stateful"][0]
    command_line_round_trip(tmp_path, wav_in, "jayant", 4, ["--multipliers", *[repr(m) for m in JAYANT4]], JAYANT4,
                            ["--predictor", "gru", "--model", model], {"kind": "gru", "model": model})
