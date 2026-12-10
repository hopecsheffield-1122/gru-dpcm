"""GRU predictors for the DPCM encoder and decoder in dpcm_structure.py.

Everything GRU-related except training is here: the two model definitions,
the conditioning vector, checkpoint save/load, and the predictor function
that the encoder and the decoder call. train_gru.py (separate file) imports
the model definitions and conditioning from here, so there is one definition
of each.

NOT executed in the chat that wrote it (no PyTorch there).

Two variants (config["variant"]):
  windowed  input = the last `window` reconstructed samples, oldest first;
            the GRU starts from a zero state for every prediction.
  stateful  input = the previous reconstructed sample; the hidden state is
            carried from sample to sample for the whole utterance.
Neither uses gain normalization.

GRU equations and gate order are PyTorch's torch.nn.GRU:
  r = sigmoid(W_ir u + b_ir + W_hr h + b_hr)
  z = sigmoid(W_iz u + b_iz + W_hz h + b_hz)
  n = tanh(W_in u + b_in + r * (W_hn h + b_hn))
  h' = (1 - z) * n + z * h
then xe = Linear(dropout(h')). u = [sample input, conditioning].

Conditioning (6 values, all available to the decoder from past codes):
  quantizer one-hot over QUANT_ORDER                       4 values
  bits: (bits - 2) / 3, so 2..5 bits -> 0..1               1 value
  log2 of the step used for the coming sample, mapped so
  that 2^-15 (1 LSB) -> 0 and 2^-1 (largest step) -> 1     1 value

Predictor interface (same as lpc_predictor.py):
    xe, state = predictor(state, xr, n, deq)
"""
import numpy as np
import torch
import torch.nn as nn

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


class WindowedGRU(nn.Module):
    def __init__(self, hidden, dropout, window):
        super().__init__()
        self.window = window
        self.gru = nn.GRU(1 + COND_DIM, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, hist, cond):
        """hist (B, window) past samples, oldest first. cond (B, COND_DIM).
        Returns (B,): the prediction of the next sample."""
        c = cond.unsqueeze(1).expand(-1, hist.shape[1], -1)
        y, _ = self.gru(torch.cat([hist.unsqueeze(-1), c], dim=-1))
        return self.out(self.drop(y[:, -1])).squeeze(-1)


class StatefulGRU(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.gru = nn.GRU(1 + COND_DIM, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, prev, cond, h=None):
        """prev (B, T): previous sample at each step. cond (B, T, COND_DIM).
        h: hidden state to start from (None = zeros).
        Returns predictions (B, T) and the final hidden state."""
        y, h = self.gru(torch.cat([prev.unsqueeze(-1), cond], dim=-1), h)
        return self.out(self.drop(y)).squeeze(-1), h


def build_model(config):
    """config: variant, hidden, dropout, and window (windowed only)."""
    if config["variant"] == "windowed":
        return WindowedGRU(config["hidden"], config["dropout"], config["window"])
    if config["variant"] == "stateful":
        return StatefulGRU(config["hidden"], config["dropout"])
    raise ValueError(f"unknown GRU variant {config['variant']}")


def save_checkpoint(path, model, config, run_info):
    """config rebuilds the model; run_info is the training record (history
    type, data folder, every training parameter, why the run ended)."""
    torch.save({"config": config, "run_info": run_info, "state_dict": model.state_dict()}, path)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu")
    model = build_model(ck["config"])
    model.load_state_dict(ck["state_dict"])
    return model, ck["config"], ck["run_info"]


def gru_predictor(model_path):
    """Predictor function for the encoder and decoder, from a checkpoint.
    Runs on the CPU in float64, one sample at a time, so the encoder's and
    the decoder's instances do the same arithmetic in the same order."""
    model, config, _ = load_checkpoint(model_path)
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
