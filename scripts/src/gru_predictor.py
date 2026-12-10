"""GRU predictors for the DPCM encoder and decoder in dpcm_structure.py.

Everything GRU-related except training is here: the two model definitions,
the conditioning vector, checkpoint save/load, and the predictor function
that the encoder and the decoder call. train_gru.py (separate file) imports
the model definitions and conditioning from here, so there is one definition
of each.

Changed 2026-11-24 (chat_log_2026-11-24.md, section 6b):
  - zoneout on the hidden state replaces the dropout layer on the GRU output.
    Standard dropout is gone from this file (Hope: its 1 / (1 - p) scaling
    makes xe noisy in training).
  - torch.nn.GRU has no zoneout, so the recurrence is now a loop over
    torch.nn.GRUCell, one step per sample.
  - checkpoint config: "zoneout" replaces "dropout". Checkpoints written by
    the earlier version of this file do not load; none were kept.
Run in the chat that wrote it only as a smoke check on the CPU (shapes, and
that zoneout 0 gives the same numbers as torch.nn.GRU). That is not a test.

Two variants (config["variant"]):
  windowed  input = the last `window` reconstructed samples, oldest first;
            the GRU starts from a zero state for every prediction.
  stateful  input = the previous reconstructed sample; the hidden state is
            carried from sample to sample for the whole utterance.
Neither uses gain normalization.

Added 2026-11-26 (Hope, 12:03 and 12:13): gain normalization for the stateful
model, as a third model class, NormStatefulGRU. A checkpoint is of that class
when its config has "norm": {"alpha": ..., "floor": ..., "ceiling": ...}
(written by train_gru.py --norm from codec_settings.GRU_NORM, where the
sources are). Checkpoints without "norm" load and run exactly as before. With
u(n) = the model's input at step n (the previous reconstructed sample, 0 at
n = 0):
  p(n) = min(alpha * p(n-1) + (1 - alpha) * u(n)^2, ceiling^2)
                                                    p before the first step = floor^2
  g(n) = max(sqrt(p(n)), floor)                     the level; decoded samples only
  input to the GRU     u(n) / g(n)
  conditioning         the step value is that of log2(step(n) / g(n)); the
                       other five values are unchanged. This value is no
                       longer within 0..1: it is above 1 when the step is
                       more than half the level (about 1.6 for a step of 0.2
                       at the floor). Training and coder use this same line.
  xe(n) = g(n) * Linear(h')
Called with the same arguments as StatefulGRU, on raw samples and the usual
conditioning; the normalization is inside. The state it returns and takes back
is (B, hidden + 1): the hidden state with p in the last column. Callers carry
it from call to call without looking inside, as they do with StatefulGRU's.
gru_jacobian.py and gru_loop_eigen.py reach into model.rnn and model.out,
which would leave the normalization out; for this class model.rnn stops with
a message instead.
Run in the chat that wrote it only as a smoke check on the CPU. Not a test.

The p(n) and g(n) lines above are norm_level_step() below, the ONE definition of the level:
NormStatefulGRU, evaluate_coder.py, gru_jacobian.py and gru_gates.py call it.

Changed 2026-11-28 (Hope's go, 11:27): the ceiling. Until then p had no upper
limit: with a saturated quantizer the level fed back on itself and grew
without bound (the dirty-history normalized model on test-clean). Decided by
Hope, 2026-11-28 10:39 and 10:55:
  - the upper limit is on p, inside the recursion, so the level comes off the
    ceiling as soon as the signal drops. The lower limit stays on g only, so
    the behaviour after silence is unchanged.
  - wherever p stays below ceiling^2 the numbers are the same as before the
    change, bit for bit (min() with a larger number returns its input).
  - a normalized checkpoint with no "ceiling" in its config (the two trained
    before this change) is refused unless the caller supplies one
    (load_checkpoint). A ceiling that differs from one recorded in the
    checkpoint is refused, and so is a ceiling for a model without
    normalization.
  - in the coder the ceiling travels in the predictor specification
    ({"kind": "gru", "model": ..., "norm_ceiling": ...}), which is in the
    code-file header, so decode() applies the encoder's ceiling from the code
    file alone. gru_predictor() refuses a normalized model without it.
The value and its sources: codec_settings.GRU_NORM, line "ceiling".
Run in the chat that wrote it only as a smoke check on the CPU. Not a test.

Added 2026-11-28 (Hope's go, 12:42): a second way to run NormStatefulGRU,
forward_fast(), for training and validation only (train_gru.py --norm). It is
"variant B" of handoff_2026-11-28, section 5d:
  - the recurrence runs in chunks of FAST_CHUNK steps, one function call per
    chunk (_norm_chunk), which train_gru.py has compiled by torch.compile on
    the GPU;
  - the GRU cell is written out in that function (equations below, the same
    as torch.nn.GRUCell), so that the part of the input projection that does
    not depend on the level, W_i [0, cond] + b_i, is computed once per chunk
    for all its steps;
  - the level is still norm_level_step(), one call per step, inside the chunk:
    with the upper limit it is not a linear filter, so it stays a recursion;
  - the zoneout mask of a call is drawn once, for all its steps, before the
    first chunk. This is a different order of random numbers from forward(),
    which draws per step: the same seed does not give the same weights.
forward() is NOT changed and is still what the coder runs (gru_predictor()),
one sample at a time in float64, so no number of an existing checkpoint in the
coder changes. forward_fast() computes the same quantities in another order of
operations; the two agree to rounding, not bit for bit.
conditioning_table() and conditioning_from_table() build the conditioning on
the GPU from a setting index and log2 of the step; they hold the same mapping
as conditioning() and are here so that the mapping stays in this file.
Run in the chat that wrote it only as a smoke check on the CPU, without
torch.compile on a GPU. Not a test.
Changed 2026-11-28 after the reviewer ran it on Elle (its report, 13:19):
  - torch.compile keeps a limited number of compiled versions of one
    function (8 by default) and runs the function uncompiled once that is
    used up. With one compiled function for everything, training used the
    versions up and validation then ran uncompiled (measured by the reviewer:
    28.6 s against 3.3 s for one group of 64 files). Now there is one compiled
    function per use, each with its own count: training with gradient, the
    training warm-up (no gradient), and validation (_compiled_chunk).
  - forward_fast() detaches the level power it is handed in `state`, so the
    level is never part of a gradient graph, as in forward().
  - this header: the notes of 2026-11-28 had been put in the middle of the
    equations above; they are below them now, and the sentence that
    points at the p(n) and g(n) lines says so.

One GRU step, with the gate order of torch.nn.GRUCell
(u = [sample input, conditioning], h = state before the step):
  r = sigmoid(W_ir u + b_ir + W_hr h + b_hr)
  z = sigmoid(W_iz u + b_iz + W_hz h + b_hz)
  n = tanh(W_in u + b_in + r * (W_hn h + b_hn))
  g = (1 - z) * n + z * h          the cell's new state. Note the convention:
                                   z is the weight of the OLD state here.
Zoneout with probability p (Krueger et al. 2017, arXiv 1606.01305v4, Sec. 3:
a zoned-out unit keeps its previous value; mask per unit and per step):
  training    h' = h where the mask is 1 (probability p), g elsewhere
  otherwise   h' = p * h + (1 - p) * g     (Krueger Sec. 1: the expectation
                                            of the mask is used at test time)
With p = 0 both lines are h' = g, the plain GRU.
Then xe = Linear(h').

The encoder and the decoder run the "otherwise" line: gru_predictor() puts
the model in eval mode, so nothing in the coder is random.

Conditioning (6 values, all available to the decoder from past codes):
  quantizer one-hot over QUANT_ORDER                       4 values
  bits: (bits - 2) / 3, so 2..5 bits -> 0..1               1 value
  log2 of the step used for the coming sample, mapped so
  that 2^-15 (1 LSB) -> 0 and 2^-1 (largest step) -> 1     1 value

Predictor interface (same as lpc_predictor.py):
    xe, state = predictor(state, xr, n, deq)
"""
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QUANT_ORDER = ("mulaw", "alaw", "uniform", "jayant")     # one-hot order; same names as dpcm_structure.QUANTIZERS
COND_DIM = len(QUANT_ORDER) + 2
LOG2_STEP_LO, LOG2_STEP_HI = -15.0, -1.0                  # 1 LSB .. full scale / 2 (2-bit step at V = 1)


def conditioning(quantizer, bits, log2_step):
    """Conditioning vector(s). log2_step may be a scalar or an array; the
    result has shape log2_step.shape + (COND_DIM,), float64."""
    log2_step = np.asarray(log2_step, dtype=np.float64)
    c = np.zeros(log2_step.shape + (COND_DIM,))
    c[..., QUANT_ORDER.index(quantizer)] = 1.0
    c[..., len(QUANT_ORDER)] = (bits - 2) / 3
    c[..., len(QUANT_ORDER) + 1] = (log2_step - LOG2_STEP_LO) / (LOG2_STEP_HI - LOG2_STEP_LO)
    return c


def conditioning_table(settings):
    """The conditioning values that do not depend on the step, one row per
    (quantizer, bits) of settings: (S, COND_DIM - 1), float64. Taken from
    conditioning(), so there is one definition."""
    return np.stack([conditioning(q, b, 0.0)[:-1] for q, b in settings])


def conditioning_from_table(table, s, log2_step):
    """conditioning() for a batch, in torch, on whatever device the arguments
    are on. table (S, COND_DIM - 1): conditioning_table() as a tensor;
    s (B,) long: the setting of each row; log2_step (B, T).
    Returns (B, T, COND_DIM) in the dtype of log2_step. The step entry is the
    line of conditioning(), computed in that dtype (conditioning() computes it
    in float64, so a float32 result can differ from it in the last bit)."""
    fixed = table[s][:, None, :].expand(-1, log2_step.shape[1], -1)
    step = (log2_step - LOG2_STEP_LO) / (LOG2_STEP_HI - LOG2_STEP_LO)
    return torch.cat([fixed, step.unsqueeze(-1)], dim=-1)


class ZoneoutGRUCell(nn.Module):
    """One GRU step followed by zoneout on the hidden state (equations in the
    file header)."""
    def __init__(self, input_size, hidden, zoneout):
        super().__init__()
        if not 0.0 <= zoneout < 1.0:
            raise ValueError(f"zoneout must be in [0, 1), got {zoneout}")
        self.hidden, self.zoneout = hidden, float(zoneout)
        self.cell = nn.GRUCell(input_size, hidden)

    def forward(self, u, h):
        """u (B, input_size), h (B, hidden) -> new h (B, hidden)."""
        g = self.cell(u, h)
        p = self.zoneout
        if p == 0.0:
            return g
        if self.training:
            keep_old = torch.rand_like(h) < p                    # Krueger Sec. 3: Bernoulli mask per unit and per time step
            return torch.where(keep_old, h, g)
        return p * h + (1.0 - p) * g                             # Krueger Sec. 1: expectation of the mask outside training


class WindowedGRU(nn.Module):
    def __init__(self, hidden, zoneout, window):
        super().__init__()
        self.window = window
        self.rnn = ZoneoutGRUCell(1 + COND_DIM, hidden, zoneout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, hist, cond):
        """hist (B, window) past samples, oldest first. cond (B, COND_DIM).
        Returns (B,): the prediction of the next sample."""
        h = hist.new_zeros(hist.shape[0], self.rnn.hidden)       # zero state for every prediction
        for t in range(hist.shape[1]):
            h = self.rnn(torch.cat([hist[:, t:t + 1], cond], dim=-1), h)
        return self.out(h).squeeze(-1)


class StatefulGRU(nn.Module):
    def __init__(self, hidden, zoneout):
        super().__init__()
        self.rnn = ZoneoutGRUCell(1 + COND_DIM, hidden, zoneout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, prev, cond, h=None):
        """prev (B, T): previous sample at each step. cond (B, T, COND_DIM).
        h: hidden state to start from, (B, hidden) (None = zeros).
        Returns predictions (B, T) and the final hidden state (B, hidden)."""
        if h is None:
            h = prev.new_zeros(prev.shape[0], self.rnn.hidden)
        u = torch.cat([prev.unsqueeze(-1), cond], dim=-1)
        states = []
        for t in range(prev.shape[1]):
            h = self.rnn(u[:, t], h)
            states.append(h)
        return self.out(torch.stack(states, dim=1)).squeeze(-1), h


def norm_level_step(p, u, alpha, floor, ceiling):
    """One step of the level of the gain-normalized model: THE definition, the
    only place these two lines are written (Hope, 2026-11-28 10:55).
    p: the level power before the step; u: the model's input at this step (the
    previous reconstructed sample). Tensors of the same shape. Returns
    (p after the step, the level g of this step).
    It does not switch gradients off: gru_jacobian.py differentiates through
    it. NormStatefulGRU.forward wraps its own call in torch.no_grad()."""
    p = alpha * p + (1.0 - alpha) * u ** 2                       # Ogunfunmi & Narasimha Eq. 4.92, on the model's input
    p = p.clamp(max=ceiling ** 2)                                # upper limit, on p, inside the recursion (codec_settings.GRU_NORM "ceiling")
    return p, p.sqrt().clamp_min(floor)                          # lower limit, on g only (codec_settings.GRU_NORM "floor")


def norm_level(prev, p, alpha, floor, ceiling):
    """The level over a sequence: norm_level_step once per step, in order.
    prev (B, T): the model's input at each step. p (B,): the level power
    before the first step, or None at the start of a signal (floor^2).
    Returns g (B, T) and p (B,) after the last step.
    A per-step recursion on purpose: with the upper limit on p inside it, the
    level is not a linear one-pole filter wherever the limit acts."""
    if p is None:
        p = prev.new_full((prev.shape[0],), floor ** 2)
    levels = []
    for t in range(prev.shape[1]):
        p, g = norm_level_step(p, prev[:, t], alpha, floor, ceiling)
        levels.append(g)
    return torch.stack(levels, dim=1), p


FAST_CHUNK = 40      # steps per call of _norm_chunk. The value the reviewer timed (handoff_2026-11-28, section 5d, "chunks of 40 steps");
                     # not timed by the chat that wrote this line. It sets speed and compile time, not what is computed
_COMPILED_CHUNKS = {}   # (training mode, gradient on) -> torch.compile of a copy of _norm_chunk


def _compiled_chunk(training, grad):
    """_norm_chunk compiled by torch.compile, one compiled function per use
    (file header, "Changed 2026-11-28 after the reviewer ran it"). Each is a
    copy of _norm_chunk with its own code object, because torch.compile counts
    and limits the compiled versions per code object."""
    key = (bool(training), bool(grad))
    if key not in _COMPILED_CHUNKS:
        name = "_norm_chunk_%s_%s" % ("train" if key[0] else "eval", "grad" if key[1] else "nograd")
        copy = types.FunctionType(_norm_chunk.__code__.replace(co_name=name), _norm_chunk.__globals__, name)
        _COMPILED_CHUNKS[key] = torch.compile(copy)
    return _COMPILED_CHUNKS[key]


def _norm_chunk(prev, cond, keep_old, h, p, w_ih, b_ih, w_hh, b_hh, alpha, floor, ceiling, zoneout):
    """FAST_CHUNK steps of NormStatefulGRU for forward_fast(): the level, the
    GRU cell written out, and zoneout. One function so that torch.compile can
    turn the whole chunk into one piece of code.
    prev (B, K) input samples, cond (B, K, COND_DIM) the usual conditioning,
    keep_old (B, K, hidden) bool zoneout mask or None (None = not training),
    h (B, hidden), p (B,) the state before the chunk; the rest are the cell's
    weights and the settings. Returns the hidden state after every step
    (B, K, hidden), the level g (B, K) and the level power p (B, K).
    The cell (torch.nn.GRUCell documentation; rows of the weights: r, z, n):
      r = sigmoid(W_ir u + b_ir + W_hr h + b_hr)
      z = sigmoid(W_iz u + b_iz + W_hz h + b_hz)
      n = tanh(W_in u + b_in + r * (W_hn h + b_hn))
      new = (1 - z) * n + z * h
    with u = [prev / g, cond with its step entry lowered by log2(g) / (HI - LO)],
    as in NormStatefulGRU.forward. W_i u is split into the part that needs the
    level (two columns of W_i) and the part that does not (computed once here,
    for all K steps)."""
    hid = h.shape[1]
    proj = F.linear(cond, w_ih[:, 1:], b_ih)                     # (B, K, 3 hidden): W_i [0, cond] + b_i, the step entry not yet relative to the level
    w_x = w_ih[:, 0]                                             # column of the input sample
    w_s = w_ih[:, -1] / (LOG2_STEP_HI - LOG2_STEP_LO)            # column of the step entry, with conditioning()'s scale
    states, levels, powers = [], [], []
    for t in range(prev.shape[1]):
        p, g = norm_level_step(p, prev[:, t], alpha, floor, ceiling)             # the one definition of the level
        gi = proj[:, t] + (prev[:, t] / g).unsqueeze(-1) * w_x - torch.log2(g).unsqueeze(-1) * w_s
        gh = F.linear(h, w_hh, b_hh)
        r = torch.sigmoid(gi[:, :hid] + gh[:, :hid])
        z = torch.sigmoid(gi[:, hid:2 * hid] + gh[:, hid:2 * hid])
        n = torch.tanh(gi[:, 2 * hid:] + r * gh[:, 2 * hid:])
        new = (1.0 - z) * n + z * h
        if keep_old is not None:
            h = torch.where(keep_old[:, t], h, new)              # training: Krueger Sec. 3, as ZoneoutGRUCell
        elif zoneout == 0.0:
            h = new
        else:
            h = zoneout * h + (1.0 - zoneout) * new              # otherwise: the expectation of the mask, as ZoneoutGRUCell
        states.append(h)
        levels.append(g)
        powers.append(p)
    return torch.stack(states, dim=1), torch.stack(levels, dim=1), torch.stack(powers, dim=1)


class NormStatefulGRU(nn.Module):
    """StatefulGRU with gain normalization (equations in the file header)."""
    def __init__(self, hidden, zoneout, alpha, floor, ceiling):
        super().__init__()
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"norm alpha must be in [0, 1), got {alpha}")
        if not floor > 0.0:
            raise ValueError(f"norm floor must be above 0, got {floor}")
        if not floor < ceiling < float("inf"):                   # also refuses NaN
            raise ValueError(f"norm ceiling must be finite and above the floor {floor}, got {ceiling}")
        self.hidden, self.alpha, self.floor, self.ceiling = hidden, float(alpha), float(floor), float(ceiling)
        self.core = ZoneoutGRUCell(1 + COND_DIM, hidden, zoneout)
        self.out = nn.Linear(hidden, 1)

    @property
    def rnn(self):
        raise RuntimeError("this checkpoint was trained with gain normalization (config['norm']); code that steps "
                           "model.rnn itself would leave the normalization out. Call the model instead.")

    def forward(self, prev, cond, state=None):
        """prev (B, T): previous sample at each step, in signal units.
        cond (B, T, COND_DIM): gru_predictor.conditioning of the step of each sample.
        state: (B, hidden + 1) from an earlier call (None = start of a signal).
        Returns predictions (B, T) in signal units and the new state."""
        B, T = prev.shape
        if state is None:
            h = prev.new_zeros(B, self.hidden)
            p = None                                             # start of a signal: norm_level starts p at floor^2
        else:
            h, p = state[:, :-1], state[:, -1]
        with torch.no_grad():                                    # the level is data, not something to learn through
            g, p = norm_level(prev.detach(), p, self.alpha, self.floor, self.ceiling)   # (B, T), (B,)
        c = cond.clone()
        c[..., -1] = cond[..., -1] - torch.log2(g) / (LOG2_STEP_HI - LOG2_STEP_LO)   # conditioning() of log2(step / g)
        u = torch.cat([(prev / g).unsqueeze(-1), c], dim=-1)
        states = []
        for t in range(T):
            h = self.core(u[:, t], h)
            states.append(h)
        pred = self.out(torch.stack(states, dim=1)).squeeze(-1) * g
        return pred, torch.cat([h, p.unsqueeze(-1)], dim=-1)

    def forward_fast(self, prev, cond, state=None, compiled=False):
        """Same arguments and same results as forward(), to rounding, for
        training and validation (file header, "Added 2026-11-28"). The coder
        does not call this. compiled: run the chunks through torch.compile
        (train_gru.py sets it on the GPU); False runs the same function as
        plain PyTorch.
        A last chunk shorter than FAST_CHUNK is filled up with zeros and the
        extra steps are thrown away, so that every call of the chunk function
        has the same number of steps and it is compiled once, not once per
        length."""
        B, T = prev.shape
        prev = prev.detach()                                     # the level is data, not something to learn through
        if state is None:
            h = prev.new_zeros(B, self.hidden)
            p = prev.new_full((B,), self.floor ** 2)
        else:
            h, p = state[:, :-1], state[:, -1].detach()          # detach: as forward(), which computes the level under torch.no_grad()
        chunk = _compiled_chunk(self.training, torch.is_grad_enabled()) if compiled else _norm_chunk
        cell, zo = self.core.cell, self.core.zoneout
        keep_all = None
        if self.training and zo > 0.0:                           # the mask of all T steps, drawn once before the first chunk
            keep_all = torch.rand(B, T, self.hidden, device=prev.device, dtype=prev.dtype) < zo
        states, levels = [], []
        for t0 in range(0, T, FAST_CHUNK):
            n = min(T, t0 + FAST_CHUNK) - t0
            pc, cc = prev[:, t0:t0 + n], cond[:, t0:t0 + n]
            kc = None if keep_all is None else keep_all[:, t0:t0 + n]
            if n < FAST_CHUNK:                                   # fill up with zeros; the extra steps are dropped below
                pc = F.pad(pc, (0, FAST_CHUNK - n))
                cc = F.pad(cc, (0, 0, 0, FAST_CHUNK - n))
                kc = None if kc is None else F.pad(kc, (0, 0, 0, FAST_CHUNK - n))
            hs, gs, ps = chunk(pc, cc, kc, h, p, cell.weight_ih, cell.bias_ih, cell.weight_hh, cell.bias_hh,
                               self.alpha, self.floor, self.ceiling, zo)
            h, p = hs[:, n - 1], ps[:, n - 1]                    # the state after the last real step
            states.append(hs[:, :n])
            levels.append(gs[:, :n])
        g = torch.cat(levels, dim=1)
        pred = self.out(torch.cat(states, dim=1)).squeeze(-1) * g
        return pred, torch.cat([h, p.unsqueeze(-1)], dim=-1)


def build_model(config):
    """config: variant, hidden, zoneout, window (windowed only), and norm
    ({"alpha", "floor", "ceiling"}; stateful only; absent or None = no gain
    normalization). A norm without "ceiling" is refused here; load_checkpoint
    is where a checkpoint from before 2026-11-28 is given one."""
    norm = config.get("norm")
    if config["variant"] == "windowed":
        if norm:
            raise ValueError("gain normalization is defined for the stateful model only")
        return WindowedGRU(config["hidden"], config["zoneout"], config["window"])
    if config["variant"] == "stateful":
        if norm:
            if norm.get("ceiling") is None:
                raise ValueError("gain normalization needs a ceiling (config['norm']['ceiling']); "
                                 "the value is in codec_settings.GRU_NORM")
            return NormStatefulGRU(config["hidden"], config["zoneout"], norm["alpha"], norm["floor"], norm["ceiling"])
        return StatefulGRU(config["hidden"], config["zoneout"])
    raise ValueError(f"unknown GRU variant {config['variant']}")


def save_checkpoint(path, model, config, run_info):
    """config rebuilds the model; run_info is the training record (history
    type, data folder, every training parameter, why the run ended)."""
    torch.save({"config": config, "run_info": run_info, "state_dict": model.state_dict()}, path)


def read_config(path):
    """The config of a checkpoint as it is recorded in the file. No model is
    built, so this also reads a normalized checkpoint that has no ceiling."""
    return torch.load(path, map_location="cpu")["config"]


def load_checkpoint(path, norm_ceiling=None):
    """Model, config and training record of a checkpoint.
    norm_ceiling: the ceiling of the level, from the caller (the scripts take
    it from codec_settings.GRU_NORM; the coder takes it from the predictor
    specification). Rules (Hope, 2026-11-28 10:55):
      normalized, no ceiling in the checkpoint   norm_ceiling is used; refused without one
      normalized, ceiling in the checkpoint      the checkpoint's is used; a different norm_ceiling is refused
      not normalized                             a norm_ceiling is refused
    The config returned always holds the ceiling the model was built with."""
    ck = torch.load(path, map_location="cpu")
    config = dict(ck["config"])
    if config.get("norm"):
        norm = dict(config["norm"])
        if norm.get("ceiling") is None:
            if norm_ceiling is None:
                raise ValueError(f"{path}: trained with gain normalization before the level had a ceiling, and no ceiling "
                                 "was given. The value is in codec_settings.GRU_NORM")
            norm["ceiling"] = float(norm_ceiling)
        elif norm_ceiling is not None and float(norm_ceiling) != float(norm["ceiling"]):
            raise ValueError(f"{path}: the checkpoint records a ceiling of {norm['ceiling']}, but {norm_ceiling} was given")
        config["norm"] = norm
    elif norm_ceiling is not None:
        raise ValueError(f"{path}: a ceiling ({norm_ceiling}) was given for a model without gain normalization")
    model = build_model(config)
    model.load_state_dict(ck["state_dict"])
    return model, config, ck["run_info"]


def coder_spec(model_path, norm_ceiling):
    """The predictor specification dpcm_structure.make_predictor takes for a
    checkpoint. norm_ceiling: the caller's ceiling setting
    (codec_settings.GRU_NORM["ceiling"]). It goes into the specification only
    when the checkpoint is gain-normalized, because gru_predictor() refuses a
    ceiling for any other model."""
    spec = {"kind": "gru", "model": str(model_path)}
    if read_config(model_path).get("norm"):
        spec["norm_ceiling"] = float(norm_ceiling)
    return spec


def gru_predictor(model_path, norm_ceiling=None):
    """Predictor function for the encoder and decoder, from a checkpoint.
    Runs on the CPU in float64, one sample at a time, so the encoder's and
    the decoder's instances do the same arithmetic in the same order.
    eval() selects the fixed zoneout line, so no random number is drawn.
    norm_ceiling: the "norm_ceiling" of the predictor specification. A
    gain-normalized model is refused without it, also when the checkpoint
    records a ceiling: the specification is what the code-file header holds,
    and the decoder must get the encoder's ceiling from that header alone."""
    if norm_ceiling is None and read_config(model_path).get("norm"):
        raise ValueError(f"{model_path}: a gain-normalized model needs \"norm_ceiling\" in the predictor specification")
    model, config, _ = load_checkpoint(model_path, norm_ceiling)
    model = model.double().eval()
    stateful = config["variant"] == "stateful"

    @torch.no_grad()
    def predictor(state, xr, n, deq):
        cond = torch.from_numpy(conditioning(deq.name, deq.bits, np.log2(deq.step)))
        if stateful:
            prev = xr[n - 1] if n > 0 else 0.0
            pred, h = model(torch.tensor([[prev]], dtype=torch.float64), cond[None, None], state)
            return float(pred), h
        w = config["window"]
        hist = np.zeros(w)                                       # zeros before the start of the signal
        m = min(n, w)
        if m:
            hist[w - m:] = xr[n - m:n]                           # oldest first
        return float(model(torch.from_numpy(hist)[None], cond[None])), state
    return predictor
