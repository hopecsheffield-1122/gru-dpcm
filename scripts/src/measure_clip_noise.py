"""Slide 18 notes: what the error of the worst clip is, in the pauses and during speech.

Reads three wavs from one folder (the clip command of 2026-12-01 wrote them
to results/audio_slide18): worst_original.wav, worst_fixed_uniform2.wav,
worst_gru_uniform2.wav. Test set file 3729-6852-0015, uniform midrise, 2 bits.
No coder is run here. The decoded wavs are 16-bit, so these numbers are
taken after the 16-bit rounding (evaluate_coder.py measures before it).

Read from codec_settings.py, not copied: the segment length (SEGSNR) and V of
the uniform law at 2 bits for the fixed predictor and for the GRU.

Choices of this script, not from a source:
  pause   a segment whose reference RMS is 26 dB or more below the loudest
          segment of the file
  speech  a segment whose reference RMS is within 12 dB of the loudest

Printed for each coder:
  whole file    SNR, 10 log10(sum x^2 / sum (x - y)^2), to compare with the
                snr_db the evaluation recorded (1.33 dB fixed, -6.33 dB GRU)
  pauses        RMS of the output y, and the smallest output level of the
                quantizer, V / 2^bits (half a step of a uniform midrise
                quantizer with step 2V / 2^bits; quantizers.py)
                share of the output energy at half the sampling rate: per
                pause segment, (sum y(n) (-1)^n)^2 / (J sum y^2), then the
                mean. 1 = the output only flips sign from sample to sample.
  speech        SNR over the speech segments, and the correlation
                coefficient between the error y - x and the reference x

Written 2026-12-01. Run in the chat that wrote it on the three wavs Hope
uploaded; that is a check, not a result.

Command (from ~/speech_final):
  python3 scripts/src/measure_clip_noise.py results/audio_slide18
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec_settings as cs  # noqa: E402

QUANTIZER, BITS = "uniform", 2
PAUSE_DB, SPEECH_DB = 26.0, 12.0


def read(path):
    fs, x = wavfile.read(path)
    return fs, x.astype(np.float64) / 32768.0


def main():
    folder = Path(sys.argv[1])
    J = cs.segsnr_settings()["segment"]
    fs, x = read(folder / "worst_original.wav")
    n = len(x) // J
    seg = lambda v: v[:n * J].reshape(n, J)
    rms = np.sqrt((seg(x) ** 2).mean(axis=1))
    pause = rms <= rms.max() * 10 ** (-PAUSE_DB / 20)
    speech = rms >= rms.max() * 10 ** (-SPEECH_DB / 20)
    alt = (-1.0) ** np.arange(J)
    print(f"reference: {len(x)} samples, {len(x) / fs:.2f} s (audio time), RMS {np.sqrt(np.mean(x ** 2)):.4f}; "
          f"{n} segments of {J}: {int(pause.sum())} pause, {int(speech.sum())} speech")
    for label, name, kind in (("fixed LPC", "worst_fixed_uniform2.wav", "fixed"), ("GRU", "worst_gru_uniform2.wav", "gru")):
        _, y = read(folder / name)
        v = cs.quantizer_param(kind, QUANTIZER, BITS)
        e = y - x
        ys, es, xs = seg(y), seg(e), seg(x)
        snr_all = 10 * np.log10(np.sum(x ** 2) / np.sum(e ** 2))
        out_rms = np.sqrt((ys[pause] ** 2).mean())
        energy = (ys[pause] ** 2).sum(axis=1)
        ok = energy > 0
        nyq = np.mean((ys[pause][ok] @ alt) ** 2 / (J * energy[ok]))
        snr_sp = 10 * np.log10((xs[speech] ** 2).sum() / (es[speech] ** 2).sum())
        corr = np.corrcoef(es[speech].ravel(), xs[speech].ravel())[0, 1]
        print(f"{label}: V {v:g}, smallest output level {v / 2 ** BITS:.4f}\n"
              f"  whole file  SNR {snr_all:.2f} dB\n"
              f"  pauses      output RMS {out_rms:.4f}; share of output energy at fs/2: {nyq:.3f}\n"
              f"  speech      SNR {snr_sp:.2f} dB; correlation of the error with the reference {corr:.2f}")


if __name__ == "__main__":
    main()
