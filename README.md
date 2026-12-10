# DPCM speech coding with a conditioned GRU predictor

Final project for ECEN 421 (Speech Processing), Fall 2026.

Closed-loop DPCM normally predicts each sample with a short linear (LPC)
filter. This project replaces that predictor with one small GRU (48 hidden
units, 8,257 parameters, fixed weights) that is conditioned on the quantizer
state, and compares it with fixed LPC (order 10) and backward-adaptive LPC
(order 50) across four quantizers at 2 to 5 bits. It also analyzes the trained
GRU through its Jacobian, read as a time-varying linear predictor.

## Results

Mean segmental SNR in dB on LibriSpeech test-clean (2,620 files, 8 kHz).

| Quantizer | Predictor | 2 bits | 3 bits | 4 bits | 5 bits |
| --- | --- | --- | --- | --- | --- |
| mu-law | Fixed LPC | 0.62 | 9.85 | 15.80 | 22.14 |
| mu-law | Backward LPC | -4.33 | 12.52 | 21.27 | 28.38 |
| mu-law | GRU | 6.79 | 14.28 | 19.49 | 26.10 |
| A-law | Fixed LPC | 1.00 | 9.91 | 14.94 | 20.96 |
| A-law | Backward LPC | -3.28 | 12.27 | 20.49 | 27.25 |
| A-law | GRU | 6.65 | 13.34 | 17.10 | 23.61 |
| Uniform midrise | Fixed LPC | 0.78 | 3.99 | 9.16 | 11.69 |
| Uniform midrise | Backward LPC | -1.78 | -0.01 | 6.15 | 14.12 |
| Uniform midrise | GRU | -3.82 | 0.17 | 6.87 | 9.68 |
| Jayant | Fixed LPC | 12.68 | 18.35 | 22.85 | 27.35 |
| Jayant | Backward LPC | 16.21 | 22.90 | 28.02 | 32.91 |
| Jayant | GRU | 17.38 | 23.26 | 27.96 | 32.54 |

The GRU is the best of the three at 2 and 3 bits with mu-law, A-law and
Jayant. Backward LPC leads at 4 and 5 bits. The overload level of the uniform
quantizer was tuned for the LPC predictors and not for the GRU.

## What is here

- `scripts/src/`: the coders, training, evaluation and analysis code
  - `codec_settings.py`: quantizer and predictor settings
  - `quantizers.py`: the four quantizers
  - `resample_librispeech.py`: makes the 8 kHz files
  - `fit_fixed_lpc.py`, `lpc_predictor.py`: the LPC predictors
  - `gru_predictor.py`, `train_gru.py`: the GRU predictor and its training
  - `make_gru_dataset.py`, `rollout_gru_dataset.py`: training histories
  - `dpcm_structure.py`: encoder and decoder
  - `sweep_quantizers.py`, `sweep_backward_lpc.py`: setting sweeps on dev-clean
  - `evaluate_coder.py`: SNR, prediction gain and segmental SNR
  - `gru_jacobian.py`, `gru_tap_split.py`, `gru_gates.py`: analysis of the
    trained GRU
- `scripts/tests/`: tests, run with pytest from the repository root
- `results/`: logs, summaries, a `_run.json` record for every run, and the
  trained models. The final model is
  `results/gru/stateful_iter1_h48_norm_a099/best.pt`.

## What is not here

- Audio: the data is LibriSpeech (https://www.openslr.org/12, CC BY 4.0):
  train-clean-100, dev-clean and test-clean, resampled to 8 kHz with
  `sox -D in.flac -r 8000 -b 16 out.wav` (SoX_ng v14.7.0.9).
- Large tables: two per-file result tables in `results/eval/` that are over
  GitHub's size limit. Their `_summary.csv` and `_run.json` files are included.

## Limits

One training seed, one round of iterated training, and the Jacobian analysis
covers one utterance. All results are for an error-free channel.

## Main references

- T. Ogunfunmi and M. Narasimha, Principles of Speech Coding, CRC Press, 2010.
- K. Sayood, Introduction to Data Compression, 3rd ed., Morgan Kaufmann, 2006.
- G. K. Sheferaw et al., "Gated recurrent unit predictor model-based adaptive
  differential pulse code modulation speech decoder," EURASIP J. Audio,
  Speech, Music Process., 2024.
- V. Panayotov et al., "Librispeech: an ASR corpus based on public domain
  audio books," ICASSP 2015.
