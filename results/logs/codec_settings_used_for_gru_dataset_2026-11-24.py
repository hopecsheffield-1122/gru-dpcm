"""The chosen codec settings, in one place.

Each value is recorded with its reason in the Google Doc "Predictor Settings"
and in chat_log_2026-11-24.md. Nothing else in the project should carry its
own copy of these numbers: the dataset step, the evaluation scripts and the
tests read them from here.

    spec   = predictor_spec("backward")            # or "fixed"
    qparam = quantizer_param("fixed", "alaw", 3)   # V, or a Jayant multiplier table

What each value was chosen on:
  backward predictor (order, frame, window, wncf)   20 dev-clean files (--n-files 20 --seed 0)
  fixed predictor coefficients                      all of train-clean-100 (fit_fixed_lpc.py)
  fixed predictor order, every V, the Jayant tables 100 dev-clean files (--n-files 100 --seed 0)

Audio: the 8 kHz files were regenerated on 2026-11-24 with SoX, no dither
(resample_librispeech.py). The fit and every sweep were rerun on them the
same day (rerun_after_resample.py; report results/rerun_compare_2026-11-24_full.txt).
Results on the earlier files, made 2026-11-16 with dither, are kept in
results/sweeps_wav8k_dithered_2026-11-16/. Where a comment below quotes a
number from the earlier files it says so.

Sources of the values (all under results/sweeps/, paths from the repo root):
  backward predictor   backward_lpc_jayant4.csv, _b.csv, _c.csv      (baseline A)
  backward, quantizers quantizers_A_100.csv, quantizers_A_100_uniform_low.csv
  fixed, order         quantizers_fixed_100.csv
  fixed, quantizers    quantizers_fixed_100.csv and quantizers_fixed_order10_100.csv
"""
import quantizers as q

BITS = (2, 3, 4, 5)

# Backward LPC, baseline A (chosen 2026-11-23).
BACKWARD = {"kind": "backward", "order": 50, "frame": 20, "window": 120, "wncf": 1.0001}

# Fixed LPC (chosen 2026-11-24): order 10, coefficients from fit_fixed_lpc.py
# (Sayood Example 11.4.1, all of train-clean-100 joined into one sequence).
FIXED = {"kind": "fixed", "coefs": "results/fixed_lpc/fixed_lpc_train_joined.npz", "key": "order_10"}

# Overload level V of the fixed laws, per predictor and bit depth.
V = {
    "backward": {
        # mu-law and A-law: one V at every bit depth. At 3, 4 and 5 bits V = 0.4 is
        # within 0.3 dB of the best V tried and no file falls below 0 dB, on the
        # earlier files and on the regenerated ones. At 2 bits every V tried (0.3 to
        # 0.8 on 100 files) leaves files below 0 dB; the 2-bit rows are kept at the
        # same V and the failures are reported (regenerated files: mu-law 14, A-law 7
        # of 100; earlier files: 16 and 7).
        "mulaw":   {2: 0.4, 3: 0.4, 4: 0.4, 5: 0.4},
        "alaw":    {2: 0.4, 3: 0.4, 4: 0.4, 5: 0.4},
        # uniform: V per bit depth (changed 2026-11-24; it was 0.2 at every bit depth).
        # Why it changed: with this predictor a change of one int16 step in the input
        # moves the result by several dB when V is small. V = 0.2 gave 12.05 and
        # 17.98 dB at 3 and 4 bits on the earlier files and 7.98 and 9.01 dB on the
        # regenerated ones, with a file below 0 dB each. Its old reason ("smallest V
        # with no file below 0 dB at 3, 4 and 5 bits") no longer holds.
        # Rule now: at each bit depth, the best pooled SNR among the V whose pooled
        # SNR and number of files below 0 dB were the same on both versions of the
        # files. Pooled SNR, files below 0 dB of 100 (regenerated files):
        #   2 bits  V = 0.15   8.35 dB, 3    (V = 0.05 to 0.125 tried: at most 1.70 dB,
        #                                     and not the same on both versions)
        #   3 bits  V = 0.25  10.16 dB, 2    (no V tried has zero files below 0 dB)
        #   4 bits  V = 0.25  16.25 dB, 0
        #   5 bits  V = 0.2   23.33 dB, 0
        "uniform": {2: 0.15, 3: 0.25, 4: 0.25, 5: 0.2},
    },
    # V per bit depth: with no adaptation the best V moves from 0.2 at 2 bits to
    # 0.8 at 5 bits, and one V for all bit depths would cost several dB at one
    # end. Each value is the best pooled SNR on the 100 files; none has a file
    # below 0 dB. Confirmed on the regenerated files: every best row is the same,
    # and pooled SNR moved by 0.16 dB at most. A-law at 3 bits: 0.4 and 0.6 tie
    # (12.14 dB each on the regenerated files); on the earlier files 0.4 had the
    # better worst file (6.3 against 4.1 dB).
    "fixed": {
        "mulaw":   {2: 0.2,  3: 0.4, 4: 0.8, 5: 0.8},
        "alaw":    {2: 0.2,  3: 0.4, 4: 0.8, 5: 0.8},
        "uniform": {2: 0.15, 3: 0.2, 4: 0.2, 5: 0.3},
    },
}

# Jayant multiplier tables, the same for both predictors: the 1973 table at
# 2 bits, Ch4 Eq. 4.94 with alpha 0.7 at 3, 4 and 5 bits. With the fixed
# predictor at 3 bits the 1973 table was 0.06 dB ahead on the earlier files;
# the Eq. 4.94 table is kept so both predictors use the same quantizer.
JAYANT_ALPHA = 0.7


def predictor_spec(predictor):
    """A copy of the predictor spec that dpcm_structure.encode and decode take."""
    if predictor == "backward":
        return dict(BACKWARD)
    if predictor == "fixed":
        return dict(FIXED)
    raise ValueError(f"predictor_spec: no chosen settings for predictor {predictor!r}")


def quantizer_param(predictor, quantizer, bits):
    """The chosen qparam: V for mulaw, alaw and uniform, a multiplier table for jayant."""
    if predictor not in V:
        raise ValueError(f"quantizer_param: no chosen settings for predictor {predictor!r}")
    if bits not in BITS:
        raise ValueError(f"quantizer_param: no chosen settings for {bits} bits")
    if quantizer == "jayant":
        if bits == 2:
            return [float(m) for m in q.JAYANT_1973_DPCM[2]]
        return [float(m) for m in q.multipliers_eq494(bits, JAYANT_ALPHA)]
    if quantizer not in V[predictor]:
        raise ValueError(f"quantizer_param: no chosen settings for quantizer {quantizer!r}")
    return V[predictor][quantizer][bits]
