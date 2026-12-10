"""Slide 18 figure: spectrograms of the worst clip, original / fixed LPC / GRU.

Input: the three wavs Hope made on Elle on 2026-12-01 with the clip command
(results/audio_slide18/worst_original.wav, worst_fixed_uniform2.wav,
worst_gru_uniform2.wav): test set file 3729-6852-0015, uniform midrise,
2 bits, V = 0.15, decoder output.

Spectrogram settings and colours are those of plot_gru_jacobian.py (the
deck's other figures): 256-sample Hann window, hop 80, 70 dB range, blue
ramp. One colour scale for the three panels, set from the loudest of them.
Sized for the space above the table on slide 18: about 8.0 x 3.3 in after
trimming. Text in Liberation Serif (same letter widths as Times New Roman).

Written 2026-12-01. Run in the chat that wrote it on the three wavs Hope
uploaded; that is a check, not a result.

Command (from ~/speech_final):
  python3 scripts/src/slide18_spectrograms.py results/audio_slide18 results/audio_slide18/slide18_worst_clip_spectrograms.png
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy import signal as sps
from scipy.io import wavfile

SRC, OUT = sys.argv[1], sys.argv[2]
FONT = "Liberation Serif"
SURFACE, INK, INK2, AXIS = "#ffffff", "#191919", "#444444", "#c2c2c2"
RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams["font.family"] = FONT

PANELS = (("worst_original", "Original"),
          ("worst_fixed_uniform2", "Fixed LPC"),
          ("worst_gru_uniform2", "GRU"))

specs = []
for stem, _ in PANELS:
    fs, x = wavfile.read(f"{SRC}/{stem}.wav")
    x = x.astype(np.float64) / 32768.0
    f_s, t_s, z = sps.stft(x, fs, window="hann", nperseg=256, noverlap=256 - 80)
    specs.append(20 * np.log10(np.abs(z) + 1e-9))
top = max(s.max() for s in specs)
vmin, vmax = top - 70, top

fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.9), sharey=True, facecolor=SURFACE,
                         gridspec_kw={"wspace": 0.06})
df = fs / (2 * (specs[0].shape[0] - 1))
for ax, spec, (_, name) in zip(axes, specs, PANELS):
    im = ax.imshow(spec, aspect="auto", origin="lower", interpolation="nearest",
                   extent=[t_s[0], t_s[-1], -df / 2, fs / 2 + df / 2], cmap=RAMP, vmin=vmin, vmax=vmax)
    ax.set_title(name, loc="left", fontsize=13, color=INK, weight="bold")
    ax.set_xlabel("time (s)", fontsize=11, color=INK2)
    ax.set_ylim(0, fs / 2)
    ax.set_yticks([0, 1000, 2000, 3000, 4000])
    ax.tick_params(colors=INK2, labelsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
axes[0].set_ylabel("frequency (Hz)", fontsize=11, color=INK2)
cb = fig.colorbar(im, ax=axes, pad=0.012, fraction=0.025)
cb.set_label("dB", fontsize=10, color=INK2)
cb.ax.tick_params(labelsize=9, colors=INK2)
cb.outline.set_visible(False)
fig.suptitle("Worst clip: test set file 3729-6852-0015, uniform midrise, 2 bits, overload level V = 0.15",
             x=0.065, y=1.03, ha="left", fontsize=11, color=INK)
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor=SURFACE)
print("written", OUT, "| colour scale", round(vmin, 1), "to", round(vmax, 1), "dB")
