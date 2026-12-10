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

GRU training settings (added 2026-11-24) are in the block GRU_TRAIN below,
each line with where the value comes from. They are read by train_gru.py and
nothing else carries a copy. Three values are NOT
in the block; train_gru.py takes them on the command line with no default:
the number of training files (decided 2026-11-24: all 28,539 of
train-clean-100; it stays an argument because it says which files, as in the
other scripts), the number of validation files (2,703 = all of dev-clean) and
the hidden size (one of GRU_HIDDEN_GRID until the pilot has chosen).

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

# The GRU with the fixed laws: V is NOT swept. It is held at the V of the GRU's
# training data (Hope, 2026-11-25 19:05). Why: the GRU is told the step size
# (gru_predictor.conditioning feeds it log2 of the step), for a fixed law the
# step is 2V / 2^bits and never changes (quantizers.Law), and the training and
# validation sets were made by make_gru_dataset.py with --predictor fixed, so
# at each law and bit depth the GRU has seen exactly one step: the fixed
# predictor's V. At any other V it would be run on a step it was never trained
# on, and a sweep could not tell a worse V from a model off its training
# conditions. This replaces open item 7 of the 2026-11-24 handoff (a V sweep).
# The values are taken from V["fixed"] here and not typed again. If V["fixed"]
# is ever changed, a GRU trained before the change must keep the values its
# dataset records (data/gru_dataset/<set>/_run.json, "settings").
V["gru"] = {law: dict(by_bits) for law, by_bits in V["fixed"].items()}

# Jayant multiplier tables, the same for both predictors: the 1973 table at
# 2 bits, Ch4 Eq. 4.94 with alpha 0.7 at 3, 4 and 5 bits. With the fixed
# predictor at 3 bits the 1973 table was 0.06 dB ahead on the earlier files;
# the Eq. 4.94 table is kept so both predictors use the same quantizer.
JAYANT_ALPHA = 0.7


# ---------------------------------------------------------------- GRU training
# Decided with Hope on 2026-11-24; reasons, sources and how each source was
# read are in chat_log_2026-11-24.md, section 6b. "read by me" = from the PDF
# pages; "summary" = an automated summary or a search snippet, not yet checked
# against the paper.
GRU_HIDDEN_GRID = (16, 32, 48, 64, 80)   # pilot grid; Hope, 2026-11-24. Nearby sources: Lotfidereshgi & Gournay 40-80 (summary), Wright et al. 32-96 (summary)

GRU_TRAIN = {
    "window": 10,              # windowed model only. Sheferaw et al., EURASIP JASMP 2024:6, p. 8 and p. 15 (read by me). Limits: their printed code targets the current sample, 16 kHz, 4-bit IMA-ADPCM; decision 2.1
    "zoneout": 0.05,           # Hope, no sweep. Krueger et al. 2017 (arXiv 1606.01305v4) Sec. 3, 4.1.1, 5: zoneout 0.05 to 0.2 on hidden states, GRU on character text (read by me). Not measured on speech here
    "optimizer": "adam",       # Hope. Sheferaw p. 15 optimizer='adam' (read by me); LPCNet uses AMSGrad, Valin & Skoglund 2019 Sec. 4.2 (project text). Betas and epsilon: PyTorch's defaults, which are Kingma & Ba's
    "loss": "mse",             # mean squared error on x(n) - xe(n), no scaling. Hope. Sheferaw p. 15 loss='mean_squared_error' (read by me)
    "lr": 1e-3,                # Hope. LPCNet Sec. 4.2 alpha0 = 0.001 (project text); Krueger Sec. 4.1.1, 4.2; Kholodniak & Prokhorov 2026 (arXiv 2610.29034v1) Sec. 3.3 (both read by me)
    "lr_factor": 0.5,          # halved on a plateau. Hope agreed 2026-11-24. DPCRN (arXiv 2107.05429): 1e-3, halved after 5, stop after 10 (summary); 8 of 9 references found halve
    "lr_patience": 5,          # validation checks without improvement before the rate is halved. Hope gave 5 to 8; DPCRN uses 5 (summary)
    "stop_patience": 20,       # validation checks without improvement before training stops. Hope. Wright et al. 2020 Sec. 2.7; Wave-U-Net (arXiv 1811.11307) (both summary)
    "check_every": 3750,       # updates between validation checks, the same in every run. Hope, 2026-11-24. One update is 76,800 target samples in both models, so this is 10 h of audio; the variational U-Net paper (arXiv 2012.03594) validates ten times per epoch on a 100 h set (summary)
    "max_checks": 60,          # a run ends here if early stopping has not ended it: 225,000 updates, about 6 passes over train-clean-100. Hope, 2026-11-24; replaces the handoff's 150 epochs. LPCNet Sec. 4.2: "120 epochs (230k updates)" (project text). The best weights are the ones kept
    "clip_norm": 1.0,          # gradient norm. Hope. Krueger Sec. 4.1.1, 4.2, 4.3; Kholodniak & Prokhorov Sec. 3.3 (both read by me)
    "batch_stateful": 64,      # sequences per update. Hope. LPCNet Sec. 4.2: batch size 64 (project text)
    "seq_len": 1200,           # stateful: samples per sequence that count in the loss. Hope. LPCNet's 15 frames of 10 ms = 150 ms, taken to 8 kHz by duration (the conversion is not from a source)
    "warmup": 200,             # stateful: samples run before them from a zero state, no loss and no gradient. Method: Wright et al., DAFx 2019, Sec. 4.3 (summary). Length: Hope's choice, in no source; above the 160 steps of Lotfidereshgi & Gournay Sec. 4.2 (summary). To be checked in Step 4
    "seed": 0,                 # one run per model. Hope, 2026-11-24
}
# Windowed: windows per update. Set so both models take a step on the same
# number of target samples (64 x 1200 = 76,800). Hope agreed 2026-11-24; the
# reasoning is not from a source.
GRU_TRAIN["batch_windowed"] = GRU_TRAIN["batch_stateful"] * GRU_TRAIN["seq_len"]


def gru_training():
    """A copy of the GRU training settings."""
    return dict(GRU_TRAIN)


# ---------------------------------------------------------------- SEGSNR
# Segmental SNR as decided by Hope on 2026-11-24 (19:37 and 22:19). Read by
# evaluate_coder.py; nothing else carries a copy.
# Definition: C. Scagliola, "Evaluation of Adaptive Speech Coders Under Noisy
# Channel Conditions", Bell Syst. Tech. J. 58(6), 1979, Sec. 4.1.2, Eq. 5,
# p. 1374 (project file bstj58-6-1369.pdf): the utterance is cut into adjacent
# segments of J samples, the SNR of each segment is taken in dB, and the
# segmental SNR is the average over the segments. Same formula: Hansen and
# Pellom, ICSLP 1998, Eq. 4.
# Two points where we do NOT do what Scagliola does, and one he does not state:
#   - No filter. Scagliola passes the decoder output and the reference through
#     identical 5th-order elliptic low-pass filters, 3.4 kHz cutoff, before any
#     measure (pp. 1373-1374, Fig. 2). We compare the unfiltered signals (Hope,
#     2026-11-24 22:19): every SNR result of this project is unfiltered, and
#     Hansen and Pellom Eq. 4 has no filter. So noise between 3.4 and 4 kHz
#     counts in our figures. To be stated in the report.
#   - The samples after the last whole segment are left out (Hope, 2026-11-24
#     22:19). Reading of p. 1374, "adjacent segments of J samples each", and
#     Eq. 5, which sums J samples per segment. No source was found for padding
#     a short last segment with zeros (project files and two web searches).
SEGSNR = {
    "segment": 128,            # J, samples per segment: 16 ms at 8 kHz. Scagliola p. 1374 ("J = 128, corresponding to 16 ms segments"); his recordings are 8 kHz, as ours are
    "discard_rms": 7.07e-4,    # a segment is left out when the RMS of the REFERENCE segment is below this (x in [-1, 1]). Hope, 2026-11-24 22:19.
                               # Scagliola p. 1374 discards segments whose signal power is below -54 dBm; p. 1373 puts -21 dBm "27 dB under the
                               # saturation threshold" of 32767, so -54 dBm is 60 dB below saturation. The paper does NOT say whether saturation
                               # is the power of a sine wave peaking at 32767 or of a constant 32767. This value takes the sine: 10^(-60/20) / sqrt(2),
                               # to three digits. That rests on the convention that dBm levels are stated for a sine wave, not on a line in Scagliola.
                               # (Our scale divides by 32768, his full scale is 32767: a difference of 0.0003 dB.)
    "compare_rms": 1.00e-3,    # the other reading (a constant at full scale, 10^(-60/20)). Not used for SEGSNR. evaluate_coder.py counts, per file
                               # and setting, the segments this value would leave out, so the two readings can be compared. Hope, 2026-11-24 22:19
}


def segsnr_settings():
    """A copy of the SEGSNR settings."""
    return dict(SEGSNR)


# ---------------------------------------------------------------- GRU gain normalization
# Decided by Hope on 2026-11-26 (12:03 and 12:13), for the stateful model only.
# Read by train_gru.py --norm, which writes the values into the checkpoint;
# the coder then uses the values the model was trained with.
# Changed 2026-11-28 (Hope's go, 11:27): "ceiling", the upper limit of the
# level. The two normalized models trained before that date have no ceiling in
# their checkpoint. For them the scripts that run a checkpoint (evaluate_coder,
# gru_jacobian, gru_gates, gain_by_level) read the ceiling from here and hand
# it to gru_predictor, which refuses such a checkpoint without one.
# What it is (gru_predictor.NormStatefulGRU has the equations): a running level
# g(n) of the model's input, from decoded samples only, so the decoder computes
# the same g(n). The input sample is divided by g(n), the step in the
# conditioning is taken relative to g(n), and the output is multiplied by g(n).
# Measured reason: results/checks/gain_by_level_pilot_stateful_dirty_h48_final
# (2026-11-26): the GRU's advantage over the fixed predictor is 1.9 to 3.7 dB
# smaller on the 113 quietest dev-clean files and 1.3 to 2.2 dB smaller on the
# 33 loudest than in the middle level bands (Jayant rows).
# Sources for the parts:
#   - level estimate, a one-pole average of the squared quantized signal kept
#     alike in coder and decoder: Ogunfunmi & Narasimha Ch. 4, Fig. 4.15 and
#     Eq. 4.92 (project file 03--Chapter4Quantization-1.pdf). Same idea in a
#     standard: G.728 (1992) Sec. 3.8, backward vector gain adapter.
#   - divide the fed-back input by a scale and multiply the output back, around
#     an autoregressive recurrent network: Salinas, Flunkert & Gasthaus,
#     "DeepAR", arXiv 1704.04110, Sec. 3.3 (project file 1704.04110.pdf, text
#     read): the nonlinearities have a limited operating range, so the inputs
#     are divided by a scale factor per series and the outputs multiplied by
#     it. Their scale is one number per series, not a running level.
#     One-pole gain control in front of a network: Wang et al., PCEN, ICASSP
#     2017, Sec. 2, Eq. 2 (project file 1607.05666.pdf, text read):
#     M(t) = (1 - s) M(t - 1) + s E(t), on filterbank energies per frame.
#     Normalize in, restore out: Kim et al., RevIN, ICLR 2022 (abstract only).
# NOT from a source: putting these together around a neural predictor inside a
# DPCM loop; taking the conditioning step relative to the level; the starting
# level; using a constant that G.728 applies to its output gain scaling on the
# squared decoded signal at the predictor's input.
# No value below was swept in training: that costs one training run per value.
# What was measured for alpha, on the first 20 dev-clean files (Hope on Elle,
# 2026-11-26 12:37): how far the level moves within 80 samples (10 ms, at least
# one pitch period for voices from 100 Hz up), highest over lowest, in dB:
#     alpha      memory        median   90th percentile
#     0.75         4 samples   14.54    19.85
#     0.96875     32 samples    3.60     7.26
#     0.984375    64 samples    2.11     4.95
#     0.99       100 samples    1.54     3.40
# The purpose is the level of a file or speaker (see the measured reason
# above), so the slowest of the sourced values is taken: the level should not
# follow single pitch periods (40 to 94 samples for 200 to 85 Hz at 8 kHz).
# That the ripple harms training was not measured.
GRU_NORM = {
    "alpha": 0.99,                       # weight of the old level in the one-pole average; memory about 1 / (1 - alpha) = 100 samples = 12.5 ms.
                                         # Hope, 2026-11-26 12:40. G.728 (1992) Sec. 4.6, p. 20: the scaling factor of its output gain control is
                                         # smoothed by the first-order low-pass 0.01 / (1 - 0.99 z^-1) before it scales the output sample by sample,
                                         # at 8 kHz. Other sourced values, not taken: 0.96875 (Scagliola 1979 Eq. 3 and Fig. 5; also the fast scale
                                         # factor of G.726, Ogunfunmi & Narasimha Eq. 5.27; two runs with it were started 12:30 and stopped 12:36),
                                         # 0.984375 (the slow scale factor of G.726, Eq. 5.28), 0.75 (Scagliola)
    "floor": SEGSNR["discard_rms"],      # lower limit of the level g, and its starting value. The VALUE is the SEGSNR discard level above, reused
                                         # (Hope, 2026-11-26 12:13): a cited number, not one tested for this purpose. The sources that the level
                                         # needs a limit at BOTH ends are on the "ceiling" line below
    "ceiling": 1.0,                      # upper limit of the level (Hope, 2026-11-28 10:39). Added after the first test-clean evaluation: without it
                                         # the level of the dirty-history normalized model grew without bound once the quantizer saturated.
                                         # It is applied to p inside the recursion, p <= ceiling^2 (Hope, 2026-11-28 10:55), so the level comes off
                                         # the ceiling as soon as the signal drops; the floor stays on g only.
                                         # The VALUE: 1.0 is the largest level a signal on this project's [-1, 1] scale (int16 / 32768) can have.
                                         # That is from the scale definition, NOT from a paper, and it was not swept. It is
                                         # 20 log10(1.0 / 7.07e-4) = 63 dB above the floor. This DEPARTS from G.728, whose 60 dB span would give
                                         # 0.707 (Hope's first choice, 10:36). 1.0 was taken so that the two normalized models trained without a
                                         # ceiling do not have to be retrained: a clean history cannot take the level above 1.0, and for the dirty
                                         # history the highest level found was 0.751 on dev-clean and 0.923 on the 695 most extreme training files
                                         # (the reviewer's figures in handoff_2026-11-28, section 6; not checked by the chat that wrote this line).
                                         # The other 27,844 training files had NOT been counted when this line was written.
                                         # That a limit is needed at both ends (the three quotations as confirmed in handoff_2026-11-28, section 3;
                                         # not read again by the chat that wrote this line):
                                         #   Ogunfunmi & Narasimha Ch. 4, p. 99: "upper and lower limits on the scale factor". The sentence follows
                                         #     Eq. 4.97, the multiplier-based scale factor, not Eq. 4.92, the one-pole estimate used here: it
                                         #     supports the ceiling as a close extension;
                                         #   G.728 (09/92) Sec. 3.8, p. 13: the log-gain limiter clips to 0 dB and 60 dB;
                                         #   Sayood 3rd ed. p. 250: a minimum and a maximum step for the Jayant quantizer (by analogy only).
}


def gru_norm():
    """A copy of the gain normalization settings."""
    return dict(GRU_NORM)


def predictor_spec(predictor):
    """A copy of the predictor spec that dpcm_structure.encode and decode take."""
    if predictor == "backward":
        return dict(BACKWARD)
    if predictor == "fixed":
        return dict(FIXED)
    raise ValueError(f"predictor_spec: no chosen settings for predictor {predictor!r}")


# Predictors quantizer_param answers for. "gru" was added on 2026-11-24 (Hope's
# go, 21:54) with the Jayant tables; its V for the fixed laws was added on
# 2026-11-25 (see V["gru"] above). The Jayant tables were chosen on the backward
# and fixed sweeps and are NOT swept for the GRU; the reason they are used for
# it is that the GRU's training data was made by the fixed coder with these tables.
# No GRU checkpoint path is kept in this file and predictor_spec("gru") has no
# answer (Hope, 2026-11-24): the checkpoint is a parameter of the script that
# runs the coder, which builds {"kind": "gru", "model": <path>} itself.
PREDICTORS = ("backward", "fixed", "gru")


def quantizer_param(predictor, quantizer, bits):
    """The chosen qparam: V for mulaw, alaw and uniform, a multiplier table for jayant."""
    if predictor not in PREDICTORS:
        raise ValueError(f"quantizer_param: no chosen settings for predictor {predictor!r}")
    if bits not in BITS:
        raise ValueError(f"quantizer_param: no chosen settings for {bits} bits")
    if quantizer == "jayant":                # one table per bit depth for every predictor (comment above JAYANT_ALPHA)
        if bits == 2:
            return [float(m) for m in q.JAYANT_1973_DPCM[2]]
        return [float(m) for m in q.multipliers_eq494(bits, JAYANT_ALPHA)]
    if predictor not in V:
        raise ValueError(f"quantizer_param: no V chosen yet for predictor {predictor!r} with the fixed laws")
    if quantizer not in V[predictor]:
        raise ValueError(f"quantizer_param: no chosen settings for quantizer {quantizer!r}")
    return V[predictor][quantizer][bits]
