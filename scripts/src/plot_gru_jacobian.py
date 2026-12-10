"""Figures from one gru_jacobian.py run. Reads the run's .npz and _run.json and
nothing else: no model is loaded and no coder is run here.

Written 2026-11-25. Run in the chat that wrote it only as a smoke check on
random weights and a synthetic signal, to see that every figure is drawn.

Subcommands (one figure each; "all" draws every one that applies):

  envelopes  Four panels on one time axis:
             speech spectrogram of the reference x;
             backward LPC envelope 1/|A| per position (codec_settings.BACKWARD,
             fitted on the GRU coder's reconstruction);
             the GRU's envelope from its Jacobian taps,
             A(e^jw) = 1 - sum_k g_k(n) e^-jwk, all K taps;
             log spectral distance of the GRU envelope from the backward LPC
             envelope and from the fixed LPC envelope, active positions only.
             Distance: RMS over frequency of the difference of the two
             envelopes in dB (the rms log spectral measure of Gray & Markel,
             IEEE Trans. ASSP 24(5), 1976). That measure is an average over
             the whole circle, -pi to pi; on the 257 points from 0 to fs/2
             the two end points (0 and fs/2) occur once on the circle and
             every other point twice, so they get half the weight (lsd()).
             The envelopes are compared as they are, with no gain term and no
             level matching. Both heat maps show 20 log10 of 1/|A| itself on
             one colour scale, ENV_RANGE dB; values outside it take the end
             colours. (Until 2026-11-26 each position was scaled to its own
             peak. Where 1 - sum g_k e^-jwk comes close to zero at one
             frequency the peak is a narrow spike, and that scaling turned the
             rest of the column white: the vertical stripes in the first
             figures from real weights.)
             Stateful GRU: the K taps are the first K terms of an impulse
             response that goes on. If it has not died out by lag K, cutting
             it there puts ripple into the envelope. The panel title gives the
             share of tap energy in the last 20 lags (median over the active
             positions shown); the envelope is only as good as that is small.
  poles      Windowed GRU only. Roots of A(z) from the taps in the z-plane,
             coloured by time, with the backward LPC roots (grey) and the fixed
             LPC roots (orange rings). Roots on or outside the unit circle get a
             dark outline. At most --max-frames active positions, evenly spaced.
             Not drawn for the stateful GRU: its 120 taps are a truncated
             impulse response, and the roots of that polynomial are not poles
             of the predictor.
  taps       |g_k(n)| in dB relative to the largest tap in the figure, lag
             against time, under the waveform. Windowed: 10 lags. Stateful:
             the K lags of the run.
  step       Panels on one time axis: the waveform, log2 of the step used for
             each sample, and the step sensitivity d xe / d log2(step) through
             the conditioning of sample n. Stateful GRU: a fourth panel with
             the sum of the step sensitivities over the K steps of the run
             (step_sens_lag summed over its lags): the change in xe(n) per
             doubling of the step at all of the last K samples together, the
             other inputs held. It has its own panel because its size can
             differ from the single-sample one.

Active positions: the rule recorded in the run's _run.json ("active_rule");
the threshold is read from its "active_rms".
Settings that are choices of this script, not from a source: 512-point
frequency grid; spectrogram with a 256-sample Hann window and a hop of 80
samples; colour ranges of ENV_RANGE (envelopes), 70 dB (spectrogram), 60 dB
(taps).

Colours: one blue ramp for magnitude; blue and orange for the two series.

Output: <folder of the .npz>/figures/<npz stem>_<figure>.png for the whole
file; with --start or --dur the name ends in _<start>-<end>s.png, so a zoomed
figure does not overwrite the whole-file one.

Changed 2026-11-25 after review: half weight on the end points in the
distance; frequency rows of the heat maps centred on their frequencies (they
were up to half a row off); time range in the output name; the pole figure no
longer depends on there being a root inside the circle, and --max-frames below
1 is refused; a run whose taps are all zero gets no tap figure; the .npz is
closed after reading; the truncation note for the stateful envelope.
Changed 2026-11-26 after the first figures from real weights: envelopes on
one absolute colour scale; summed step sensitivity panel for the stateful GRU;
runs of a gain-normalized model are named as such in the figure titles (their
taps are the ones with the level held, see gru_jacobian.py). Step figure of a
gain-normalized run: log2 of the level is drawn with log2 of the step (the
model is told their difference), and the sensitivities are divided by the
level, because xe is the level times the network's output and a sensitivity
in signal units would rise and fall with the speech level.

Commands (from the repo root):
  python3 scripts/src/plot_gru_jacobian.py all results/gru_jacobian/pilot_windowed_dirty_h32/84-121123-0000_jayant4_K10.npz
  python3 scripts/src/plot_gru_jacobian.py all results/gru_jacobian/pilot_stateful_dirty_h32/84-121123-0000_jayant4_K120.npz
  python3 scripts/src/plot_gru_jacobian.py envelopes results/gru_jacobian/pilot_stateful_dirty_h32/84-121123-0000_jayant4_K120.npz --start 1.0 --dur 1.5
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from scipy import signal as sps  # noqa: E402

NFFT = 512
ENV_RANGE = (-10.0, 30.0)                        # dB, colour scale of both envelope heat maps (display only)
TAIL = 20                                        # stateful envelope title: share of tap energy in the last TAIL lags
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
RAMP_ON_WHITE = LinearSegmentedColormap.from_list("blue_ramp_marks", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])   # marks on a white surface: no step lighter than the first


# ------------------------------------------------------------------ data
class Run:
    def __init__(self, npz_path, start, dur):
        self.path = Path(npz_path)
        meta_path = self.path.with_name(self.path.stem + "_run.json")
        if not meta_path.exists():
            sys.exit(f"{meta_path} not found: the figure needs the run's record")
        self.meta = json.loads(meta_path.read_text())
        self.fs = self.meta["fs"]
        self.variant = self.meta["config"]["variant"]
        self.name = f"{self.path.parent.name}, {self.meta['quantizer']} {self.meta['bits']} bits, {Path(self.meta['wav']).stem}"
        if self.meta["config"].get("norm"):
            self.name += " (gain-normalized model: taps with the level held)"
        self.hop = self.meta["hop"]
        with np.load(self.path) as f:
            t_all = np.arange(len(f["x"])) / self.fs
            t0 = 0.0 if start is None else start
            t1 = t_all[-1] if dur is None else t0 + dur
            keep_s = (t_all >= t0) & (t_all <= t1)
            keep_p = (f["n"] / self.fs >= t0) & (f["n"] / self.fs <= t1)
            if not keep_p.any():
                sys.exit(f"no positions between {t0} s and {t1} s")
            self.t, self.x, self.step = t_all[keep_s], f["x"][keep_s], f["step"][keep_s]
            self.n = f["n"][keep_p]
            self.taps, self.a_backward = f["taps"][keep_p], f["a_backward"][keep_p]
            self.a_fixed, self.step_sens = f["a_fixed"], f["step_sens"][keep_p]
            self.step_sens_sum = f["step_sens_lag"][keep_p].sum(axis=1) if "step_sens_lag" in f.files else None
            self.level = f["level"][keep_p] if "level" in f.files else None
            self.active = f["ref_rms"][keep_p] >= float(self.meta["active_rms"])
        self.tp = self.n / self.fs
        self.t_lim = (self.t[0], self.t[-1])
        self.suffix = "" if start is None and dur is None else f"_{t0:g}-{t1:g}s"

    def out(self, figure):
        folder = self.path.parent / "figures"
        folder.mkdir(exist_ok=True)
        return folder / f"{self.path.stem}_{figure}{self.suffix}.png"


def envelope_db(a):
    """20 log10 of 1/|A(e^jw)|, A = 1 - sum_k a_k e^-jwk; rows of a are lag 1 first."""
    a = np.atleast_2d(a)
    spec = np.fft.rfft(np.concatenate([np.ones((len(a), 1)), -a], axis=1), n=NFFT, axis=1)
    return -20 * np.log10(np.abs(spec) + 1e-12)


def lsd(env_1, env_2):
    """RMS log spectral distance in dB between envelopes given on the NFFT/2 + 1
    points from 0 to fs/2. Half weight on the two end points (file header)."""
    w = np.full(env_1.shape[-1], 2.0)
    w[[0, -1]] = 1.0
    return np.sqrt(np.average((env_1 - env_2) ** 2, weights=w, axis=-1))


def freq_extent(t_lo, t_hi, n_rows, fs):
    """imshow extent that centres row i on the frequency i * fs / (2 (n_rows - 1))."""
    df = fs / (2 * (n_rows - 1))
    return [t_lo, t_hi, -df / 2, fs / 2 + df / 2]


# ------------------------------------------------------------------ drawing helpers
def style(ax, grid=True):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def heat(fig, ax, img, extent, vmin, vmax, label):
    im = ax.imshow(img, aspect="auto", origin="lower", interpolation="nearest", extent=extent,
                   cmap=RAMP, vmin=vmin, vmax=vmax)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.035)
    cb.set_label(label, fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    cb.outline.set_visible(False)
    ax.grid(False)


def blank_bar(fig, ax):
    """Reserve the width of a colour bar so a line panel lines up with the heat maps."""
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=RAMP), ax=ax, pad=0.01, fraction=0.035)
    cb.ax.set_visible(False)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, color=INK)


def frame_extent(run, lo, hi):
    half = run.hop / (2 * run.fs)
    return [run.tp[0] - half, run.tp[-1] + half, lo, hi]


def finish(fig, run, figure):
    path = run.out(figure)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


# ------------------------------------------------------------------ figures
def fig_envelopes(run, args):
    env_g, env_b, env_f = envelope_db(run.taps), envelope_db(run.a_backward), envelope_db(run.a_fixed)
    lsd_b, lsd_f = lsd(env_g, env_b), lsd(env_g, env_f)
    act = run.active
    fig, axes = plt.subplots(4, 1, figsize=(11, 9.5), sharex=True, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [1.2, 1.2, 1.2, 0.9]})
    for ax in axes:
        style(ax)
    f_s, t_s, z = sps.stft(run.x, run.fs, window="hann", nperseg=256, noverlap=256 - 80)
    spec = 20 * np.log10(np.abs(z) + 1e-9)
    heat(fig, axes[0], spec, freq_extent(run.t[0] + t_s[0], run.t[0] + t_s[-1], spec.shape[0], run.fs), spec.max() - 70, spec.max(), "dB")
    title(axes[0], f"{run.name}\nSpeech spectrogram (reference)")
    k = run.taps.shape[1]
    cut = ""
    if run.variant == "stateful" and k > TAIL and act.any():
        energy = np.sum(run.taps[act] ** 2, axis=1)
        share = np.sum(run.taps[act][:, k - TAIL:] ** 2, axis=1)[energy > 0] / energy[energy > 0]
        if len(share):
            cut = f"; tap energy in lags {k - TAIL + 1} to {k}: median share {np.median(share):.1e}"
    half_hop = run.hop / (2 * run.fs)
    for ax, env, text in ((axes[1], env_b, f"Backward LPC envelope 1/|A|, order {run.a_backward.shape[1]}, on the same reconstruction"),
                          (axes[2], env_g, f"GRU ({run.variant}) envelope from its Jacobian taps, lags 1 to {k}{cut}")):
        heat(fig, ax, env.T, freq_extent(run.tp[0] - half_hop, run.tp[-1] + half_hop, env.shape[1], run.fs),
             ENV_RANGE[0], ENV_RANGE[1], "dB")
        title(ax, text)
    for ax in axes[:3]:
        ax.set_ylabel("Hz", color=INK2, fontsize=9)
        ax.set_ylim(0, run.fs / 2)
    for dist, colour, label in ((lsd_b, BLUE, "GRU vs backward LPC"), (lsd_f, ORANGE, "GRU vs fixed LPC")):
        axes[3].plot(run.tp, np.where(act, dist, np.nan), color=colour, linewidth=1.6, label=label)
    blank_bar(fig, axes[3])
    axes[3].set_ylabel("dB", color=INK2, fontsize=9)
    axes[3].set_ylim(bottom=0)
    axes[3].legend(loc="upper right", bbox_to_anchor=(1.0, -0.22), ncol=2, frameon=False, fontsize=9, labelcolor=INK2)   # below the panel, clear of the lines
    means = (f"mean {lsd_b[act].mean():.1f} dB vs backward, {lsd_f[act].mean():.1f} dB vs fixed, over {int(act.sum())} positions"
             if act.any() else "no active positions")
    title(axes[3], f"Log spectral distance of the GRU envelope, active positions ({means})")
    axes[3].set_xlabel("time (s)", color=INK2, fontsize=9)
    axes[3].set_xlim(*run.t_lim)
    finish(fig, run, "envelopes")


def fig_poles(run, args):
    if run.variant != "windowed":
        print("poles: not drawn for the stateful GRU (see the file header)")
        return
    idx = np.flatnonzero(run.active)
    if len(idx) == 0:
        print("poles: no active positions")
        return
    if len(idx) > args.max_frames:
        idx = idx[np.round(np.linspace(0, len(idx) - 1, args.max_frames)).astype(int)]
    roots_g = np.array([np.roots(np.concatenate([[1.0], -run.taps[i]])) for i in idx])
    roots_b = np.array([np.roots(np.concatenate([[1.0], -run.a_backward[i]])) for i in idx])
    roots_f = np.roots(np.concatenate([[1.0], -run.a_fixed]))
    times = np.repeat(run.tp[idx], roots_g.shape[1])
    rg = roots_g.ravel()
    outside = np.abs(rg) >= 1.0
    frames_out = int(np.any(np.abs(roots_g) >= 1.0, axis=1).sum())

    fig, ax = plt.subplots(figsize=(7.6, 7), facecolor=SURFACE)
    style(ax)
    w = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(w), np.sin(w), color=INK2, linewidth=1)
    ax.scatter(roots_b.real, roots_b.imag, s=4, color="#d5d5d5", linewidths=0, label=f"backward LPC, order {run.a_backward.shape[1]}", zorder=2)
    t_first, t_last = run.tp[idx][0], run.tp[idx][-1]
    norm = Normalize(vmin=t_first, vmax=t_last if t_last > t_first else t_first + run.hop / run.fs)   # one position: a range of one hop
    if (~outside).any():
        ax.scatter(rg.real[~outside], rg.imag[~outside], s=16, c=times[~outside], cmap=RAMP_ON_WHITE, norm=norm,
                   linewidths=0, label="GRU taps", zorder=3)
    if outside.any():
        ax.scatter(rg.real[outside], rg.imag[outside], s=30, c=times[outside], cmap=RAMP_ON_WHITE, norm=norm,
                   edgecolors=INK, linewidths=1.2, label="GRU taps, on or outside the circle", zorder=4)
    ax.scatter(roots_f.real, roots_f.imag, s=70, facecolors="none", edgecolors=ORANGE, linewidths=1.8,
               label=f"fixed LPC, order {len(run.a_fixed)}", zorder=5)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=RAMP_ON_WHITE), ax=ax, pad=0.02, fraction=0.045)   # does not depend on which roots were drawn
    cb.set_label("time of the position (s), GRU roots", fontsize=9, color=INK2)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    cb.outline.set_visible(False)
    lim = max(1.15, 1.05 * np.max(np.abs(rg)))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("real part", color=INK2, fontsize=9)
    ax.set_ylabel("imaginary part", color=INK2, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=9, labelcolor=INK2)
    title(ax, f"{run.name}\nRoots of A(z) = 1 - sum g_k z^-k: {len(idx)} active positions shown, "
              f"{frames_out} with a root on or outside the unit circle")
    finish(fig, run, "poles")


def fig_taps(run, args):
    mag = np.abs(run.taps)
    if mag.max() == 0:
        print("taps: every tap in the range is zero; no figure")
        return
    db = 20 * np.log10(mag / mag.max() + 1e-12)
    k = mag.shape[1]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [0.6, 1.6]})
    for ax in axes:
        style(ax)
    axes[0].plot(run.t, run.x, color=INK2, linewidth=0.6)
    blank_bar(fig, axes[0])
    axes[0].set_ylabel("x(n)", color=INK2, fontsize=9)
    title(axes[0], f"{run.name}\nReference waveform")
    heat(fig, axes[1], db.T, frame_extent(run, 0.5, k + 0.5), -60, 0, "dB re largest tap")
    axes[1].set_ylabel("lag k (samples)", color=INK2, fontsize=9)
    axes[1].set_xlabel("time (s)", color=INK2, fontsize=9)
    note = ("the model sees only these lags" if run.variant == "windowed"
            else f"rerun from the coder's state at n - {k}; older samples act through that state")
    title(axes[1], f"|d xe(n) / d xr(n-k)|, {run.variant} GRU, lags 1 to {k} ({note})")
    axes[1].set_xlim(*run.t_lim)
    finish(fig, run, "taps")


def fig_step(run, args):
    summed = run.step_sens_sum if run.variant == "stateful" else None
    norm = run.level is not None
    scale = run.level if norm else 1.0                           # gain-normalized model: sensitivities per unit of level (file header)
    unit = "d xe / d log2 step, / level" if norm else "d xe / d log2 step"
    rows = 3 if summed is None else 4
    fig, axes = plt.subplots(rows, 1, figsize=(11, 2.35 * rows), sharex=True, facecolor=SURFACE)
    for ax in axes:
        style(ax)
    axes[0].plot(run.t, run.x, color=INK2, linewidth=0.6)
    axes[0].set_ylabel("x(n)", color=INK2, fontsize=9)
    title(axes[0], f"{run.name}\nReference waveform")
    axes[1].plot(run.t, np.log2(run.step), color=BLUE, linewidth=0.8, label="log2 step")
    if norm:
        axes[1].plot(run.tp, np.log2(run.level), color=ORANGE, linewidth=1.4, label="log2 level g(n)")
        axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=9, labelcolor=INK2)   # above the panel, clear of the lines
        axes[1].set_ylabel("log2", color=INK2, fontsize=9)
        title(axes[1], "Step and the model's level (the model is told step / level)")
    else:
        axes[1].set_ylabel("log2 step", color=INK2, fontsize=9)
        title(axes[1], "Step used for each sample (log2; -15 is one 16-bit step)")
    axes[2].axhline(0, color=AXIS, linewidth=1)
    axes[2].plot(run.tp, run.step_sens / scale, color=BLUE, linewidth=1.0)
    axes[2].set_ylabel(unit, color=INK2, fontsize=9)
    which = "the window's conditioning" if run.variant == "windowed" else "the conditioning of sample n only"
    title(axes[2], f"Step sensitivity of the prediction, through {which} (every {run.hop} samples)")
    if summed is not None:
        k = run.taps.shape[1]
        axes[3].axhline(0, color=AXIS, linewidth=1)
        axes[3].plot(run.tp, summed / scale, color=BLUE, linewidth=1.0)
        axes[3].set_ylabel(unit, color=INK2, fontsize=9)
        title(axes[3], f"Step sensitivity summed over the last {k} samples' conditioning (step doubled at all {k} together)")
    axes[-1].set_xlabel("time (s)", color=INK2, fontsize=9)
    axes[-1].set_xlim(*run.t_lim)
    finish(fig, run, "step")


FIGURES = {"envelopes": fig_envelopes, "poles": fig_poles, "taps": fig_taps, "step": fig_step}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figure", choices=list(FIGURES) + ["all"])
    ap.add_argument("run", help=".npz written by gru_jacobian.py (its _run.json must be next to it)")
    ap.add_argument("--start", type=float, default=None, help="start of the time range, s (default: the whole file)")
    ap.add_argument("--dur", type=float, default=None, help="length of the time range, s")
    ap.add_argument("--max-frames", type=int, default=300, help="poles: at most this many active positions, evenly spaced")
    args = ap.parse_args()
    if args.max_frames < 1:
        ap.error(f"--max-frames must be at least 1, got {args.max_frames}")
    if args.dur is not None and args.dur <= 0:
        ap.error(f"--dur must be positive, got {args.dur}")
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})
    run = Run(args.run, args.start, args.dur)
    for name in (FIGURES if args.figure == "all" else [args.figure]):
        FIGURES[name](run, args)


if __name__ == "__main__":
    main()
