"""Do the GRU's gates act like filter taps? Each Jacobian tap is split by the
route it takes through the GRU cell. Measurement and figure.

Design: Claude Doc "GRU Jacobian Analysis Redesign", section 6. Written
2026-11-26. Run in the chat that wrote it only as a smoke check on random
weights and synthetic signals. That is not a test, and this chat wrote no
test file for it.

The taps are those of gru_jacobian.py: g_k(n) = d xe(n) / d xr(n-k), for the
same checkpoint, file, setting and positions (gru_jacobian.measure is called
for them; gain-normalized model: the level held). They are computed three
times, with the GRU step written out by hand (gru_gates.py has the equations;
PyTorch's names) and the gradient cut at chosen places. The numbers going
forward are the same in all three; only what the derivative may pass through
differs.

  kernel   The gates r and z are held at their values, and the candidate n
           sees the past only through the input sample (its W_hn h term is
           held too). What is left is the gates' own kernel: an input sample
           enters a unit's state through n with weight (1 - w), and is then
           carried from step to step with weight w, where w = p + (1 - p) z
           is the weight on the old state. These are the taps the model would
           have if each unit were a one-pole smoother with the coefficient its
           update gate sets, read out by the output weights.
  frozen   The gates are still held, but the candidate also sees the old
           state through r * (W_hn h). A linear time-varying filter whose
           coefficients are the gate values: "the gates act like filter
           coefficients".
  full     Nothing held: the gates are functions of the input and of the
           state, and the derivative passes through them. These must equal
           gru_jacobian.py's taps; the script stops if they do not (limit
           FULL_TOL of the largest tap).

Per position, for kernel and for frozen against full:
  explained   1 - sum_k (full_k - X_k)^2 / sum_k full_k^2. 1 = the same taps;
              0 = no better than all-zero taps; below 0 = worse than that.
  distance    log spectral distance in dB between the envelopes 1/|A| of X
              and of full (plot_gru_jacobian.lsd).
Reading: frozen close to full (explained near 1, small distance) = the gates
behave as slowly varying filter coefficients. A large gap = the gates are in
the signal path: what a past sample does to the prediction goes largely
through how it moves the gates.
The split into these three is this script's own; it follows the idea of
splitting a gated network's output by route (Murdoch, Liu & Yu, ICLR 2018,
for LSTMs; Arras et al. 2017 hold gates constant when attributing), both
listed in the redesign doc. Neither paper was read for this exact procedure.

Figure: the waveform with the chosen position marked; "explained" over time
for kernel and frozen (active positions; drawn no lower than -1); the three
tap sets at the chosen position (lags 1 to SHOW_LAGS); their three envelopes.
Chosen position: --at seconds (nearest position), otherwise the active
position whose reference RMS is largest. Active: as in gru_jacobian.py.

Gain-normalized checkpoints (changed 2026-11-30, Hope's go 08:40): the level
is computed with gru_predictor.norm_level_step, the one definition of the
level, which has the ceiling of 2026-11-28; until then this file repeated the
equations without it. A normalized checkpoint that records no ceiling is given
the one of codec_settings.GRU_NORM; gru_jacobian.measure runs the coder with
it. Before this change the script stopped on every normalized checkpoint.

Quantizer parameter (changed 2026-11-27, Hope): read from
codec_settings.quantizer_param("gru", quantizer, bits) for all four
quantizers, as gru_jacobian.py does; there is no --qparam.

Output, in results/gru_tap_split/<checkpoint folder name>/, named as
gru_jacobian.py names its files:
  <stem>.npz, <stem>_run.json, figures/<stem>_tap_split.png

Commands (from the repo root):
  python3 scripts/src/gru_tap_split.py --model results/gru/pilot_stateful_dirty_h48/best.pt --wav data/wav8k/dev-clean/84/121123/84-121123-0000.wav --quantizer jayant --bits 4 2>&1 | tee results/logs/gru_tap_split_pilot_stateful_dirty_h48_jayant4_K120.log
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec_settings as cs  # noqa: E402
import gru_jacobian as gj  # noqa: E402
from gru_predictor import coder_spec, conditioning, load_checkpoint, norm_level_step  # noqa: E402
from plot_gru_jacobian import envelope_db, lsd  # noqa: E402  (also selects matplotlib's file-only backend)
import matplotlib.pyplot as plt  # noqa: E402

PATHS = ("kernel", "frozen", "full")
FULL_TOL = 1e-8                                 # "full" against gru_jacobian's taps, relative to the largest tap
SHOW_LAGS = 40                                  # figure: lags drawn in the tap panel
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOUR = {"full": "#257de0", "frozen": "#f47230", "kernel": "#00b894"}       # the palette's first three series colours
LABEL = {"full": "full (nothing held)", "frozen": "frozen (gates held)", "kernel": "kernel (gates held, n from the input only)"}


# ------------------------------------------------------------------ the cell with the gradient cut
def split_step(rnn, u, h, path):
    """One step of gru_predictor.ZoneoutGRUCell outside training, written out
    as gru_gates.manual_step, with the gradient cut for `path` (file header).
    The value returned is the same for every path."""
    cell, hid, p = rnn.cell, rnn.hidden, rnn.zoneout
    gi = u @ cell.weight_ih.T + cell.bias_ih
    gh = h @ cell.weight_hh.T + cell.bias_hh
    r = torch.sigmoid(gi[:, :hid] + gh[:, :hid])
    z = torch.sigmoid(gi[:, hid:2 * hid] + gh[:, hid:2 * hid])
    gh_n = gh[:, 2 * hid:]
    if path != "full":
        r, z = r.detach(), z.detach()                            # gates held at their values
    if path == "kernel":
        gh_n = gh_n.detach()                                     # the candidate does not see the old state
    n = torch.tanh(gi[:, 2 * hid:] + r * gh_n)
    return p * h + (1.0 - p) * ((1.0 - z) * n + z * h)


def split_taps(model, config, seg, cond, h0, p0, path):
    """Taps (N, K), lag 1 first, and xe (N,), for one path.
    seg (N, K) the K past samples oldest first; cond (N, K, COND_DIM) the
    conditioning of each step; h0 (N, hidden) the state before the first step;
    p0 (N,) the level power before it (gain-normalized model) or None."""
    seg = torch.as_tensor(np.asarray(seg), dtype=torch.float64).clone().requires_grad_(True)
    cond = torch.as_tensor(np.asarray(cond), dtype=torch.float64)
    h = torch.as_tensor(np.asarray(h0), dtype=torch.float64)
    norm = bool(config.get("norm"))
    rnn = model.core if norm else model.rnn
    if norm:                                                     # the level, held (as gru_jacobian's main taps)
        p = torch.as_tensor(np.asarray(p0), dtype=torch.float64)
        pick = torch.zeros(cond.shape[-1], dtype=torch.float64)
        pick[gj.STEP_INDEX] = 1.0
    g = None
    for t in range(seg.shape[1]):
        if norm:
            p, g = norm_level_step(p, seg[:, t].detach(), model.alpha, model.floor, model.ceiling)   # the one definition of the level; held (detach)
            u = torch.cat([(seg[:, t] / g)[:, None], cond[:, t] - pick * (torch.log2(g) / gj.STEP_SCALE)[:, None]], dim=-1)
        else:
            u = torch.cat([seg[:, t:t + 1], cond[:, t]], dim=-1)
        h = split_step(rnn, u, h, path)
    xe = model.out(h).squeeze(-1)
    if norm:
        xe = xe * g
    (grad,) = torch.autograd.grad(xe.sum(), seg)
    return grad.numpy()[:, ::-1].copy(), xe.detach().numpy()


# ------------------------------------------------------------------ one run
def measure(model, config, x, quantizer, bits, qparam, model_path, hop, lags, chunk=512):
    base, info = gj.measure(model, config, x, quantizer, bits, qparam, model_path, hop, lags, chunk)
    xr, steps, positions, k = base["xr"], base["step"], base["n"], info["lags"]
    stateful, norm = config["variant"] == "stateful", bool(config.get("norm"))
    power = None
    if norm:
        states, power = gj.norm_stateful_states(model, xr, steps, quantizer, bits)
    elif stateful:
        states = gj.stateful_states(model, xr, steps, quantizer, bits)
    taps = {path: [] for path in PATHS}
    for s in range(0, len(positions), chunk):
        pos = positions[s:s + chunk]
        if stateful:
            idx = np.stack([np.arange(n - k + 1, n + 1) for n in pos])        # the K steps ending at n, as gru_jacobian.measure
            seg, cond = xr[idx - 1], conditioning(quantizer, bits, np.log2(steps[idx]))
            h0, p0 = states[pos - k], (power[pos - k] if norm else None)
        else:
            seg = np.stack([xr[n - k:n] for n in pos])
            cond = np.repeat(conditioning(quantizer, bits, np.log2(steps[pos]))[:, None], k, axis=1)   # one conditioning for the window
            h0, p0 = np.zeros((len(pos), model.rnn.hidden)), None
        for path in PATHS:
            g, xe = split_taps(model, config, seg, cond, h0, p0, path)
            taps[path].append(g)
            if path == "full" and np.max(np.abs(xe - base["xe"][s:s + chunk])) > gj.CHECK_TOL * max(np.sqrt(np.mean(base["xe"] ** 2)), 1e-300):
                sys.exit("the written-out cell does not reproduce gru_jacobian's predictions. Nothing saved.")
    taps = {path: np.concatenate(v) for path, v in taps.items()}
    worst = float(np.max(np.abs(taps["full"] - base["taps"])) / max(np.max(np.abs(base["taps"])), 1e-300))
    if worst > FULL_TOL:
        sys.exit(f"the 'full' taps differ from gru_jacobian's by {worst:.2e} of the largest tap (limit {FULL_TOL:.0e}). Nothing saved.")

    out = {"n": positions, "x": x, "ref_rms": base["ref_rms"]}
    energy = np.sum(taps["full"] ** 2, axis=1)
    env_full = envelope_db(taps["full"])
    for path in PATHS:
        out[f"taps_{path}"] = taps[path]
    for path in ("kernel", "frozen"):
        miss = np.sum((taps["full"] - taps[path]) ** 2, axis=1)
        out[f"explained_{path}"] = np.where(energy > 0, 1.0 - miss / np.where(energy > 0, energy, 1.0), np.nan)
        out[f"lsd_{path}"] = lsd(envelope_db(taps[path]), env_full)
    info["full_check"] = worst
    return out, info


def summary(out):
    act = out["ref_rms"] >= cs.SEGSNR["discard_rms"]
    lines = [f"positions: {len(out['n'])}, active: {int(act.sum())}"]
    if not act.any():
        return lines + ["no active positions: no summary"]
    for path in ("kernel", "frozen"):
        e, d = out[f"explained_{path}"][act], out[f"lsd_{path}"][act]
        e = e[np.isfinite(e)]
        lines.append(f"{path:<7} against full, active positions: explained median {np.median(e):.3f} "
                     f"(10th to 90th percentile {np.percentile(e, 10):.3f} to {np.percentile(e, 90):.3f}); "
                     f"envelope distance median {np.median(d):.2f} dB")
    return lines


# ------------------------------------------------------------------ figure
def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw(out, name, fs, chosen, path):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})
    fig = plt.figure(figsize=(11, 9.5), facecolor=SURFACE)
    grid = fig.add_gridspec(3, 2, height_ratios=[0.7, 0.9, 1.3], hspace=0.42, wspace=0.18)
    ax_w, ax_e = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])
    ax_t, ax_s = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    for ax in (ax_w, ax_e, ax_t, ax_s):
        style(ax)
    t, tp = np.arange(len(out["x"])) / fs, out["n"] / fs
    act = out["ref_rms"] >= cs.SEGSNR["discard_rms"]
    ax_w.plot(t, out["x"], color=INK2, linewidth=0.6)
    for ax in (ax_w, ax_e):
        ax.axvline(tp[chosen], color=INK, linewidth=1.0, linestyle=(0, (4, 2)))
        ax.set_xlim(t[0], t[-1])
    ax_w.set_ylabel("x(n)", color=INK2, fontsize=9)
    ax_w.set_title(f"{name}\nReference waveform (dashed line: the position of the two lower panels, {tp[chosen]:.3f} s)",
                   loc="left", fontsize=10, color=INK)
    for p in ("frozen", "kernel"):
        ax_e.plot(tp, np.where(act, np.clip(out[f"explained_{p}"], -1.0, None), np.nan), color=COLOUR[p], linewidth=1.4, label=LABEL[p])
    ax_e.axhline(1.0, color=AXIS, linewidth=1)
    ax_e.set_ylim(-1.05, 1.08)
    ax_e.set_ylabel("explained", color=INK2, fontsize=9)
    ax_e.set_xlabel("time (s)", color=INK2, fontsize=9)
    ax_e.set_title("Share of the full taps' energy that each reduced set reproduces (1 = same taps; active positions; drawn no lower than -1)",
                   loc="left", fontsize=10, color=INK)
    ax_e.legend(loc="lower right", bbox_to_anchor=(1.0, 1.08), ncol=2, frameon=False, fontsize=9, labelcolor=INK2)
    k = out["taps_full"].shape[1]
    lags = np.arange(1, min(k, SHOW_LAGS) + 1)
    freq = np.fft.rfftfreq(512, 1 / fs)
    for p in PATHS:
        g = out[f"taps_{p}"][chosen]
        ax_t.plot(lags, g[:len(lags)], color=COLOUR[p], linewidth=1.6, marker="o", markersize=3.5, label=LABEL[p])
        ax_s.plot(freq, envelope_db(g)[0], color=COLOUR[p], linewidth=1.6)
    ax_t.axhline(0, color=AXIS, linewidth=1)
    ax_t.set_xlabel("lag k (samples)", color=INK2, fontsize=9)
    ax_t.set_ylabel("d xe(n) / d xr(n-k)", color=INK2, fontsize=9)
    ax_t.set_title(f"Taps at {tp[chosen]:.3f} s, lags 1 to {len(lags)} of {k}", loc="left", fontsize=10, color=INK)
    ax_t.legend(loc="upper center", bbox_to_anchor=(1.08, -0.16), ncol=3, frameon=False, fontsize=9, labelcolor=INK2)
    ax_s.set_xlabel("frequency (Hz)", color=INK2, fontsize=9)
    ax_s.set_ylabel("dB", color=INK2, fontsize=9)
    ax_s.set_title("Their envelopes 1/|A| (all lags)", loc="left", fontsize=10, color=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="GRU checkpoint (.pt)")
    ap.add_argument("--wav", required=True, help="8 kHz 16-bit mono file")
    ap.add_argument("--quantizer", required=True, choices=["mulaw", "alaw", "uniform", "jayant"])
    ap.add_argument("--bits", required=True, type=int, choices=cs.BITS)
    ap.add_argument("--hop", type=int, default=cs.BACKWARD["frame"], help="samples between positions (a multiple of the backward frame)")
    ap.add_argument("--lags", type=int, default=cs.BACKWARD["window"], help="stateful only: number of lags K")
    ap.add_argument("--at", type=float, default=None, help="figure: time in s of the position shown (default: the loudest active position)")
    ap.add_argument("--out-dir", default="results/gru_tap_split")
    args = ap.parse_args()
    if args.hop < 1 or args.hop % cs.BACKWARD["frame"]:
        ap.error(f"--hop must be a positive multiple of the backward frame {cs.BACKWARD['frame']}")
    if args.lags < 1:
        ap.error(f"--lags must be at least 1, got {args.lags}")
    qparam = cs.quantizer_param("gru", args.quantizer, args.bits)   # the V the GRU was trained with, or the Jayant table; no override
    fs, raw = wavfile.read(args.wav)
    if raw.dtype != np.int16 or raw.ndim != 1:
        ap.error(f"{args.wav}: expected 16-bit mono")
    if fs != gj.FS:
        ap.error(f"{args.wav}: sampling rate is {fs} Hz, expected {gj.FS} Hz")
    x = raw.astype(np.float64) / 32768.0
    try: # the ceiling: codec_settings.GRU_NORM, for a gain-normalized checkpoint only
        model, config, _ = load_checkpoint(args.model, coder_spec(args.model, cs.gru_norm()["ceiling"]).get("norm_ceiling"))
    except ValueError as e:
        ap.error(str(e))
    model = model.double().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    print(f"{args.model}: {config['variant']}, hidden {config['hidden']}, zoneout {config['zoneout']}"
          + (f", gain normalization {config['norm']} (level held)" if config.get("norm") else ""))
    out, info = measure(model, config, x, args.quantizer, args.bits, qparam, args.model, args.hop, args.lags)
    act = out["ref_rms"] >= cs.SEGSNR["discard_rms"]
    if args.at is not None:
        chosen, rule = int(np.argmin(np.abs(out["n"] / fs - args.at))), f"nearest position to --at {args.at}"
    else:
        chosen, rule = int(np.argmax(np.where(act, out["ref_rms"], -1.0))), "the active position with the largest reference RMS"
    out["chosen"] = np.array(chosen)

    folder = Path(args.out_dir) / Path(args.model).resolve().parent.name
    folder.mkdir(parents=True, exist_ok=True)
    stem = gj.output_stem(args.wav, args.quantizer, args.bits, qparam, info["lags"])
    np.savez(folder / f"{stem}.npz", **out)
    lines = summary(out)
    run = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "model": str(args.model), "model_sha256": gj.sha256(args.model),
           "config": config, "wav": str(args.wav), "fs": int(fs), "quantizer": args.quantizer, "bits": args.bits,
           "qparam": qparam, "hop": args.hop, "active_rms": cs.SEGSNR["discard_rms"],
           "figure_position_s": float(out["n"][chosen] / fs), "figure_position_rule": rule,
           "torch": torch.__version__, **info, "summary": lines}
    with open(folder / f"{stem}_run.json", "w") as f:
        json.dump(run, f, indent=1)
    name = (f"{folder.name}, {args.quantizer} {args.bits} bits, {Path(args.wav).stem}"
            + (" (gain-normalized model, level held)" if config.get("norm") else ""))
    figure = folder / "figures" / f"{stem}_tap_split.png"
    draw(out, name, fs, chosen, figure)
    print(f"'full' against gru_jacobian's taps: {info['full_check']:.2e} of the largest tap; K = {info['lags']}; figure position: {rule}")
    print("\n".join(lines))
    print(f"wrote {folder / (stem + '.npz')}\nwrote {folder / (stem + '_run.json')}\nwrote {figure}")


if __name__ == "__main__":
    main()
