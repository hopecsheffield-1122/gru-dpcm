"""Gates and hidden state of a trained GRU predictor inside the DPCM coder,
over a stretch of one file: measurement and figure.

Lettering changed 2026-11-26 (Hope): the candidate is n, as in PyTorch (it was
c in the first version); the sample index saved in the .npz is "sample"; the
figure shows the update gate z itself (the first version drew the weight
p + (1 - p) z and called it "keep").

Design: Claude Doc "GRU Jacobian Analysis Redesign", section 6. Written
2026-11-26. Run in the chat that wrote it only as a smoke check on random
weights and a synthetic signal. That is not a test, and this chat wrote no
test file for it.

What it does, for ONE checkpoint, ONE wav file and ONE quantizer setting:
  1. Runs dpcm_structure.encode() with the GRU predictor and keeps the
     encoder's trace (xe, xr, step), as gru_jacobian.py does.
  2. Repeats the GRU's steps with manual_step(), which writes the GRU cell out
     by hand from the checkpoint's weights so that the gates can be read:
         r = sigmoid(W_ir u + b_ir + W_hr h + b_hr)          reset gate
         z = sigmoid(W_iz u + b_iz + W_hz h + b_hz)          update gate
         n = tanh(W_in u + b_in + r * (W_hn h + b_hn))       candidate
         g = (1 - z) * n + z * h                             GRU cell output
     (torch.nn.GRUCell documentation, its lettering: n is the candidate, not a
     sample index; gate order r, z, n in the weights), then
     the zoneout line of gru_predictor.ZoneoutGRUCell outside training,
         h_new = p * h + (1 - p) * g
     The figure shows z, PyTorch's update gate, as it is. With zoneout the
     weight on the old state is not exactly z: putting the two lines together,
         h_new = w * h + (1 - w) * n,    w = p + (1 - p) * z
     (algebra on the lines above, not from a source). At p = 0.05, w is
     within 0.05 of z. w is saved in the .npz as "old_state_weight" and is not
     drawn.
  3. Stateful GRU: one pass over the file from the zero state; gates are kept
     for the samples of the stretch. Windowed GRU: for every sample of the
     stretch, the window's 10 steps from a zero state; gates are kept for all
     10 steps (step 0 = oldest sample, xr(n-10); step 9 = xr(n-1)).

Checks before anything is saved (the script stops if one fails):
  - manual_step()'s new state equals the model's own step (model.rnn) at every
    step it is used, to MANUAL_TOL;
  - the predictions from those states equal the coder's xe(n) over the stretch
    to gru_jacobian.CHECK_TOL of their RMS.

Gain-normalized checkpoints (config["norm"], gru_predictor.NormStatefulGRU):
the GRU cell is model.core and it is fed what that class feeds it: the input
sample divided by the level g(n), and the step value of the conditioning taken
relative to g(n); xe = g(n) * Linear(h). The level is recomputed here with
gru_predictor.norm_level, the one definition of the level (2026-11-28,
Hope's go 11:27; put back 2026-11-30, Hope's go 08:40, after the --qparam
version of 2026-11-27 replaced the file without it), over the whole file from
p = floor^2. A normalized checkpoint that records no ceiling is given the one
of codec_settings.GRU_NORM, and the coder is run with it. The prediction
check below is what shows it is the coder's level. The gates are read the
same way. "level" is saved in the .npz and drawn on the waveform panel as
g(n) and -g(n).
A checkpoint whose config has any key other than variant, hidden, zoneout,
window, norm is refused.

The stretch: --start and --dur in seconds. Without --start it is centred on
the 128-sample segment of the reference with the most energy (the SEGSNR
segment length of codec_settings); that rule and the default length of 0.25 s
are choices of this script.

Figure (five panels on one time axis): reference x and reconstruction xr;
reset gate r; update gate z; candidate n; hidden state h (PyTorch's names).
One row per hidden unit, the units sorted by their median z over the stretch,
same order in every panel.
Windowed GRU: the panels show the last window step, the one whose state makes
the prediction. Colours: one blue ramp for r and z (0 to 1); blue, grey,
red for n and h (-1 to 1, grey at 0).

Second figure, "detail" (added 2026-11-26; same run, same unit order), for
what the first one shows only faintly. On a 0-to-1 colour scale the gates
look nearly constant in time, because the differences BETWEEN units are much
larger than a unit's movement over time, and the units near z = 1 all look
alike although their memories differ by orders of magnitude. Four panels:
  waveform;
  r minus each unit's median r over the stretch;
  z minus each unit's median z over the stretch
      (both on DETAIL_RANGE, blue below the unit's median, red above, grey
      at it; values outside take the end colours);
  memory length tau = -1 / ln(w) in samples, w = p + (1 - p) z the weight on
      the old state (item 2), on a logarithmic colour scale TAU_RANGE. For a
      weight held constant, w^k = exp(-k / tau): after tau samples a unit's
      old state is down to 1/e. That is algebra, not from a source; for w
      near 1 it is the 1 / (1 - w) of Tallec & Ollivier 2018 (their gate is
      1 - w; project file 1804.11188v1.pdf, p. 4). The gates here change
      from sample to sample, so tau is the memory the unit would have if its
      gate stayed where it is, not a measured decay.
DETAIL_RANGE, TAU_RANGE and taking the median as each unit's reference are
display choices of this script.

Quantizer parameter (changed 2026-11-27, Hope): read from
codec_settings.quantizer_param("gru", quantizer, bits) for all four
quantizers, as gru_jacobian.py does; there is no --qparam. V stays in the
output name for mulaw, alaw and uniform.

Output, in results/gru_gates/<checkpoint folder name>/:
  <wav stem>_<quantizer><bits>[_V<qparam>]_<start>-<end>s.npz       r, z, n, h, old_state_weight, the signals, and "sample" (the sample index of each row)
  <wav stem>_<quantizer><bits>[_V<qparam>]_<start>-<end>s_run.json  what was run, checkpoint SHA-256
  figures/<the same name>_gates.png
  figures/<the same name>_gates_detail.png

Commands (from the repo root):
  python3 scripts/src/gru_gates.py --model results/gru/pilot_stateful_dirty_h48/best.pt --wav data/wav8k/dev-clean/84/121123/84-121123-0000.wav --quantizer jayant --bits 4 2>&1 | tee results/logs/gru_gates_pilot_stateful_dirty_h48_jayant4.log
  python3 scripts/src/gru_gates.py --model results/gru/pilot_stateful_dirty_h48/best.pt --wav data/wav8k/dev-clean/84/121123/84-121123-0000.wav --quantizer jayant --bits 4 --start 1.45 --dur 0.25 2>&1 | tee results/logs/gru_gates_pilot_stateful_dirty_h48_jayant4_1.45-1.7s.log
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from scipy.io import wavfile  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec_settings as cs  # noqa: E402
from dpcm_structure import encode  # noqa: E402
from gru_jacobian import CHECK_TOL, FS, sha256  # noqa: E402
from gru_predictor import LOG2_STEP_HI, LOG2_STEP_LO, coder_spec, conditioning, load_checkpoint, norm_level  # noqa: E402

MANUAL_TOL = 1e-10                              # manual_step() against model.rnn, largest absolute difference in a state
DETAIL_RANGE = 0.3                              # detail figure: colour scale of r and z minus the unit's median, +/- this
TAU_RANGE = (0.3, 1000.0)                       # detail figure: colour scale of the memory length, samples (0.33 is tau at w = 0.05)
KNOWN_CONFIG = {"variant", "hidden", "zoneout", "window", "norm"}
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f4a9a8", "#e34948", "#a12d2c"])


# ------------------------------------------------------------------ the cell, written out
def manual_step(rnn, u, h):
    """One step of gru_predictor.ZoneoutGRUCell outside training, written out
    (equations in the file header). rnn: the ZoneoutGRUCell; u (B, input),
    h (B, hidden). Returns r, z, n, h_new, each (B, hidden)."""
    cell, hid, p = rnn.cell, rnn.hidden, rnn.zoneout
    gi = u @ cell.weight_ih.T + cell.bias_ih                     # rows of the weights: r, z, n (torch.nn.GRUCell)
    gh = h @ cell.weight_hh.T + cell.bias_hh
    r = torch.sigmoid(gi[:, :hid] + gh[:, :hid])
    z = torch.sigmoid(gi[:, hid:2 * hid] + gh[:, hid:2 * hid])
    n = torch.tanh(gi[:, 2 * hid:] + r * gh[:, 2 * hid:])
    g = (1.0 - z) * n + z * h
    return r, z, n, p * h + (1.0 - p) * g


def old_state_weight(z, zoneout):
    """w in h_new = w * h + (1 - w) * n, zoneout counted (file header)."""
    return zoneout + (1.0 - zoneout) * z


@torch.no_grad()
def stateful_gates(model, xr, steps, quantizer, bits, lo, hi, norm=False):
    """Gates for samples lo .. hi-1 of the coder's run. Returns r, z, n, h
    (hi - lo, hidden), the predictions xe (hi - lo,), the largest difference
    between manual_step() and the model's own cell over those samples, and the
    level g (hi - lo,) (ones for a model without gain normalization)."""
    prev = np.concatenate([[0.0], xr[:-1]])                      # step m is fed xr(m-1), as gru_predictor() does
    cond = conditioning(quantizer, bits, np.log2(steps))
    if norm:
        cell = model.core
        g = norm_level(torch.from_numpy(prev)[None], None, model.alpha, model.floor, model.ceiling)[0][0].numpy()   # from the start of the signal
        cond[:, -1] -= np.log2(g) / (LOG2_STEP_HI - LOG2_STEP_LO)   # conditioning() of log2(step / g), as NormStatefulGRU.forward
    else:
        cell, g = model.rnn, np.ones(len(prev))
    u = torch.from_numpy(np.column_stack([prev / g, cond]))
    h = u.new_zeros(1, cell.hidden)
    keep, worst = {k: [] for k in "rznh"}, 0.0
    for m in range(hi):
        h_model = cell(u[m:m + 1], h)                            # the model's own cell carries the state
        if m >= lo:
            r, z, n, h_manual = manual_step(cell, u[m:m + 1], h)
            worst = max(worst, float((h_manual - h_model).abs().max()))
            for k, v in zip("rznh", (r, z, n, h_model)):
                keep[k].append(v[0].numpy())
        h = h_model
    out = {k: np.stack(v) for k, v in keep.items()}
    xe = model.out(torch.from_numpy(out["h"])).squeeze(-1).numpy() * g[lo:hi]
    return out["r"], out["z"], out["n"], out["h"], xe, worst, g[lo:hi]


@torch.no_grad()
def windowed_gates(model, xr, steps, quantizer, bits, lo, hi, window):
    """Gates for samples lo .. hi-1. Returns r, z, n, h (hi - lo, window,
    hidden) with step 0 = the oldest sample of the window, xe (hi - lo,), and
    the largest difference between manual_step() and model.rnn."""
    pos = np.arange(lo, hi)
    hist = np.zeros((len(pos), window))
    for i, t in enumerate(pos):                                    # zeros before the start of the signal, as gru_predictor()
        m = min(t, window)
        if m:
            hist[i, window - m:] = xr[t - m:t]
    hist = torch.from_numpy(hist)
    cond = torch.from_numpy(conditioning(quantizer, bits, np.log2(steps[pos])))
    h = hist.new_zeros(len(pos), model.rnn.hidden)
    keep, worst = {k: [] for k in "rznh"}, 0.0
    for t in range(window):
        u = torch.cat([hist[:, t:t + 1], cond], dim=-1)
        h_model = model.rnn(u, h)
        r, z, n, h_manual = manual_step(model.rnn, u, h)
        worst = max(worst, float((h_manual - h_model).abs().max()))
        for k, v in zip("rznh", (r, z, n, h_model)):
            keep[k].append(v.numpy())
        h = h_model
    out = {k: np.stack(v, axis=1) for k, v in keep.items()}
    return out["r"], out["z"], out["n"], out["h"], model.out(h).squeeze(-1).numpy(), worst


# ------------------------------------------------------------------ one run
def pick_stretch(x, start, dur, fs):
    """Sample range [lo, hi) of the stretch (rule in the file header)."""
    length = int(round(dur * fs))
    if start is None:
        seg = cs.SEGSNR["segment"]
        energy = [np.sum(x[i:i + seg] ** 2) for i in range(0, len(x) - seg + 1, seg)]
        centre = int(np.argmax(energy)) * seg + seg // 2
        lo = centre - length // 2
    else:
        lo = int(round(start * fs))
    lo = max(0, min(lo, len(x) - length))
    return lo, lo + length


def measure(model, config, x, quantizer, bits, qparam, model_path, lo, hi):
    trace = {}
    spec = {"kind": "gru", "model": str(model_path)}
    if config.get("norm"):
        spec["norm_ceiling"] = config["norm"]["ceiling"]         # the ceiling the model was loaded with (gru_predictor.load_checkpoint)
    encode(x, quantizer, bits, qparam, spec, trace)
    xr, steps, xe_coder = trace["xr_local"], trace["step"], trace["xe"][lo:hi]
    norm = bool(config.get("norm"))
    cell = model.core if norm else model.rnn
    if config["variant"] == "stateful":
        r, z, n, h, xe, worst, level = stateful_gates(model, xr, steps, quantizer, bits, lo, hi, norm)
    else:
        r, z, n, h, xe, worst = windowed_gates(model, xr, steps, quantizer, bits, lo, hi, config["window"])
        level = np.ones(hi - lo)
    if worst > MANUAL_TOL:
        sys.exit(f"manual_step() differs from the model's own step by {worst:.2e} (limit {MANUAL_TOL:.0e}): "
                 "the written-out cell is not the model's cell. Nothing saved.")
    err = float(np.max(np.abs(xe - xe_coder)) / max(np.sqrt(np.mean(xe_coder ** 2)), 1e-300))
    if err > CHECK_TOL:
        sys.exit(f"recomputed prediction differs from the coder's by {err:.2e} of its RMS "
                 f"(limit {CHECK_TOL:.0e}): inputs or states are misaligned. Nothing saved.")
    out = {"sample": np.arange(lo, hi), "r": r, "z": z, "old_state_weight": old_state_weight(z, cell.zoneout), "n": n, "h": h,
           "xe": xe, "x": x[lo:hi], "xr": xr[lo:hi], "step": steps[lo:hi], "level": level}
    return out, {"manual_step_check": worst, "prediction_check": err}


# ------------------------------------------------------------------ figure
def draw(out, config, name, fs, path):
    last = (lambda a: a) if config["variant"] == "stateful" else (lambda a: a[:, -1])
    r, z, n, h = last(out["r"]), last(out["z"]), last(out["n"]), last(out["h"])
    order = np.argsort(np.median(z, axis=0))
    t = out["sample"] / fs
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})
    fig, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [1, 1.2, 1.2, 1.2, 1.2]})
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=9)
    axes[0].grid(True, color=GRID, linewidth=0.8)
    axes[0].set_axisbelow(True)
    axes[0].plot(t, out["x"], color=INK2, linewidth=1.4, label="reference x")
    axes[0].plot(t, out["xr"], color=BLUE, linewidth=1.0, label="reconstruction xr")
    if config.get("norm"):                                       # the level the model divides by, as an envelope
        axes[0].plot(t, out["level"], color=ORANGE, linewidth=1.2, linestyle=(0, (4, 2)), label="level g(n) and -g(n)")
        axes[0].plot(t, -out["level"], color=ORANGE, linewidth=1.2, linestyle=(0, (4, 2)))
    axes[0].legend(loc="upper right", ncol=3, fontsize=9, labelcolor=INK2, frameon=True, facecolor=SURFACE,
                   edgecolor="none", framealpha=0.9)             # on a surface-coloured patch, so the lines behind do not run through the labels
    axes[0].set_title(f"{name}, {t[0]:.3f} to {t[-1]:.3f} s", loc="left", fontsize=10, color=INK)
    blank = fig.colorbar(plt.cm.ScalarMappable(cmap=RAMP), ax=axes[0], pad=0.01, fraction=0.035)
    blank.ax.set_visible(False)                                   # keeps the line panel as wide as the heat maps
    step = "" if config["variant"] == "stateful" else "  (last window step)"
    half = 0.5 / fs
    panels = ((r, RAMP, 0, 1, "Reset gate r (0 = the candidate n ignores the old state)"),
              (z, RAMP, 0, 1, "Update gate z (1 = old state kept, 0 = replaced by the candidate n)"),
              (n, DIVERGING, -1, 1, "Candidate n"),
              (h, DIVERGING, -1, 1, "Hidden state h"))
    for ax, (v, cmap, lo, hi, text) in zip(axes[1:], panels):
        im = ax.imshow(v[:, order].T, aspect="auto", origin="lower", interpolation="nearest",
                       extent=[t[0] - half, t[-1] + half, -0.5, v.shape[1] - 0.5], cmap=cmap, vmin=lo, vmax=hi)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.035)
        cb.ax.tick_params(labelsize=8, colors=INK2)
        cb.outline.set_visible(False)
        ax.set_ylabel("unit (sorted by median z)", color=INK2, fontsize=9)
        ax.set_title(text + step, loc="left", fontsize=10, color=INK)
    axes[-1].set_xlabel("time (s)", color=INK2, fontsize=9)
    axes[-1].set_xlim(t[0], t[-1])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def draw_detail(out, config, name, fs, path):
    """The second figure (file header): gate movement about each unit's median, and memory length."""
    last = (lambda a: a) if config["variant"] == "stateful" else (lambda a: a[:, -1])
    r, z, w = last(out["r"]), last(out["z"]), last(out["old_state_weight"])
    order = np.argsort(np.median(z, axis=0))
    t = out["sample"] / fs
    tau = -1.0 / np.log(np.clip(w, 1e-12, 1.0 - 1e-12))
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [1, 1.2, 1.2, 1.2]})
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=9)
    axes[0].grid(True, color=GRID, linewidth=0.8)
    axes[0].set_axisbelow(True)
    axes[0].plot(t, out["x"], color=INK2, linewidth=1.0)
    axes[0].set_ylabel("x(n)", color=INK2, fontsize=9)
    axes[0].set_title(f"{name}, {t[0]:.3f} to {t[-1]:.3f} s\nReference waveform", loc="left", fontsize=10, color=INK)
    blank = fig.colorbar(plt.cm.ScalarMappable(cmap=RAMP), ax=axes[0], pad=0.01, fraction=0.035)
    blank.ax.set_visible(False)
    step = "" if config["variant"] == "stateful" else "  (last window step)"
    half = 0.5 / fs
    extent = [t[0] - half, t[-1] + half, -0.5, r.shape[1] - 0.5]
    for ax, v, text in ((axes[1], r, "Reset gate r minus the unit's median r over the stretch"),
                        (axes[2], z, "Update gate z minus the unit's median z over the stretch")):
        dev = v - np.median(v, axis=0)
        im = ax.imshow(dev[:, order].T, aspect="auto", origin="lower", interpolation="nearest", extent=extent,
                       cmap=DIVERGING, vmin=-DETAIL_RANGE, vmax=DETAIL_RANGE)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.035)
        cb.ax.tick_params(labelsize=8, colors=INK2)
        cb.outline.set_visible(False)
        ax.set_title(text + step, loc="left", fontsize=10, color=INK)
    im = axes[3].imshow(tau[:, order].T, aspect="auto", origin="lower", interpolation="nearest", extent=extent,
                        cmap=RAMP, norm=LogNorm(*TAU_RANGE))
    cb = fig.colorbar(im, ax=axes[3], pad=0.01, fraction=0.035)
    cb.set_label(f"samples (8 = 1 ms at {fs} Hz)", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    cb.outline.set_visible(False)
    axes[3].set_title(f"Memory length -1 / ln(w), w = p + (1 - p) z, p = {config['zoneout']:g}: samples until the old state is down to 1/e "
                      f"if the gate stayed put" + step, loc="left", fontsize=10, color=INK)
    for ax in axes[1:]:
        ax.set_ylabel("unit (sorted by median z)", color=INK2, fontsize=9)
    axes[-1].set_xlabel("time (s)", color=INK2, fontsize=9)
    axes[-1].set_xlim(t[0], t[-1])
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="GRU checkpoint (.pt)")
    ap.add_argument("--wav", required=True, help="8 kHz 16-bit mono file")
    ap.add_argument("--quantizer", required=True, choices=["mulaw", "alaw", "uniform", "jayant"])
    ap.add_argument("--bits", required=True, type=int, choices=cs.BITS)
    ap.add_argument("--start", type=float, default=None, help="start of the stretch, s (default: centred on the loudest segment)")
    ap.add_argument("--dur", type=float, default=0.25, help="length of the stretch, s")
    ap.add_argument("--out-dir", default="results/gru_gates")
    args = ap.parse_args()

    qparam = cs.quantizer_param("gru", args.quantizer, args.bits)   # the V the GRU was trained with, or the Jayant table; no override
    fs, raw = wavfile.read(args.wav)
    if raw.dtype != np.int16 or raw.ndim != 1:
        ap.error(f"{args.wav}: expected 16-bit mono")
    if fs != FS:
        ap.error(f"{args.wav}: sampling rate is {fs} Hz, expected {FS} Hz")
    x = raw.astype(np.float64) / 32768.0
    if args.dur <= 0 or round(args.dur * fs) > len(x):
        ap.error(f"--dur must be positive and no longer than the file ({len(x) / fs:.3f} s)")
    if args.start is not None and not 0 <= args.start < len(x) / fs:
        ap.error(f"--start must be inside the file (0 to {len(x) / fs:.3f} s)")

    try:                                                         # the ceiling: codec_settings.GRU_NORM, for a gain-normalized checkpoint only
        model, config, _ = load_checkpoint(args.model, coder_spec(args.model, cs.gru_norm()["ceiling"]).get("norm_ceiling"))
    except ValueError as e:
        ap.error(str(e))
    extra = set(config) - KNOWN_CONFIG
    if extra:
        sys.exit(f"checkpoint config has {sorted(extra)}, which this script does not know how to feed (file header)")
    model = model.double().eval()
    lo, hi = pick_stretch(x, args.start, args.dur, fs)
    print(f"{args.model}: {config['variant']}, hidden {config['hidden']}, zoneout {config['zoneout']}"
          + (f", gain normalization {config['norm']}" if config.get("norm") else ""))
    print(f"{args.wav}: {args.quantizer} {args.bits} bits, qparam {qparam}; samples {lo} to {hi - 1} ({lo / fs:.3f} to {hi / fs:.3f} s)")
    out, info = measure(model, config, x, args.quantizer, args.bits, qparam, args.model, lo, hi)

    folder = Path(args.out_dir) / Path(args.model).resolve().parent.name
    folder.mkdir(parents=True, exist_ok=True)
    v = "" if args.quantizer == "jayant" else f"_V{qparam:g}"
    stem = f"{Path(args.wav).stem}_{args.quantizer}{args.bits}{v}_{lo / fs:g}-{hi / fs:g}s"
    np.savez(folder / f"{stem}.npz", **out)
    run = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "model": str(args.model), "model_sha256": sha256(args.model),
           "config": config, "wav": str(args.wav), "fs": int(fs), "quantizer": args.quantizer, "bits": args.bits,
           "qparam": qparam, "first_sample": int(lo), "last_sample": int(hi - 1),
           "stretch_rule": "given by --start" if args.start is not None else
                           f"centred on the {cs.SEGSNR['segment']}-sample segment of the reference with the most energy",
           "torch": torch.__version__, **info}
    with open(folder / f"{stem}_run.json", "w") as f:
        json.dump(run, f, indent=1)
    name = f"{folder.name}, {args.quantizer} {args.bits} bits, {Path(args.wav).stem}" + (" (gain-normalized model)" if config.get("norm") else "")
    figure = folder / "figures" / f"{stem}_gates.png"
    draw(out, config, name, fs, figure)
    detail = figure.with_name(f"{stem}_gates_detail.png")
    draw_detail(out, config, name, fs, detail)
    print(f"manual step check {info['manual_step_check']:.2e}; prediction check {info['prediction_check']:.2e} of RMS")
    print(f"wrote {folder / (stem + '.npz')}\nwrote {folder / (stem + '_run.json')}\nwrote {figure}\nwrote {detail}")


if __name__ == "__main__":
    main()
