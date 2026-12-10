"""Jacobian measurement of a trained GRU predictor inside the DPCM coder.

Design: Claude Doc "GRU Jacobian Analysis Redesign", section 1 (2026-11-24).
Written 2026-11-25. Run in the chat that wrote it only as a smoke check on
random weights and a synthetic signal. That is not a test: the tests are
scripts/tests/test_gru_jacobian.py, to be run on Elle.

What it does, for ONE checkpoint, ONE wav file and ONE quantizer setting:
  1. Runs dpcm_structure.encode() with the GRU predictor and keeps the
     encoder's trace: xe(n), d(n), the local reconstruction xr(n) and the
     step used for every sample.
  2. At every position n that is a multiple of --hop, differentiates the
     prediction with respect to the past reconstructed samples, with the
     conditioning (quantizer, bits, step) held at the values the coder had:
         g_k(n) = d xe(n) / d xr(n-k),   k = 1 .. K      ("taps", lag 1 first)
     windowed GRU  K = its window (10): exact, the model sees nothing else.
     stateful GRU  K = --lags (default 120 = the backward predictor's window):
                   the K steps are rerun from the coder's own hidden state at
                   n-K, so samples older than n-K act through that state and
                   are NOT in the taps.
  3. Offset: xe(n) - sum_k g_k(n) xr(n-k). Zero for a linear predictor. For
     the stateful GRU it also holds what the state at n-K contributes.
  4. Step sensitivity: d xe(n) / d log2(step), through the last conditioning
     value only (gru_predictor.conditioning). Windowed: one value per n (the
     window shares one conditioning vector). Stateful: one value per step of
     the K, saved as step_sens_lag (index 0 = the step used for sample n);
     step_sens is index 0.
  5. For the same positions, the coefficients the backward LPC predictor
     (codec_settings.BACKWARD) would hold on THIS xr, and the fixed LPC
     coefficients (codec_settings.FIXED). Both predictors are given the GRU
     coder's reconstruction, so the three filters are compared on one history.
     That is a choice of this script, not from a source.

Gain-normalized checkpoints (config["norm"], gru_predictor.NormStatefulGRU;
added 2026-11-26): the model divides its input by a running level g(n) that
it computes from the same past reconstructed samples, takes the step in the
conditioning relative to g(n), and multiplies its output by g(n). So a past
sample reaches xe(n) by two routes: as the input sample, and through the
level. Two sets of taps are saved:
  taps                the level held at the values the coder had: the filter
                      the model applies to the past samples at its present
                      operating level. This is the main set: offset, the
                      summary and the figures use it. It is the counterpart of
                      LPC coefficients, and it treats the level the way this
                      script treats the quantizer step, as a held operating
                      point.
  taps_through_level  the derivative through both routes: the full sensitivity
                      of xe(n) to xr(n-k). The set to use where the true
                      derivative is what matters (stability of the loop).
Why the level-held set is the main one (changed 2026-11-26 after review; the
first version of this path had it the other way round): above the floor,
xe = g * F(xr / g, step / g) and g is homogeneous of degree 1 in the past
samples, so the level route adds to tap k the term
    (1 - alpha) alpha^(k-1) xr(n-k) / g(n)  *  d xe / d g,
a decaying copy of the past WAVEFORM. Two consequences, both checked on a
random-weight model in the chat that wrote this: (1) with the through-level
taps, xe - taps . past is pulled toward the step term alone (Euler's theorem
for homogeneous functions), so "offset" stops measuring how far the model is
from a linear filter: it read 0.11 where the level-held taps gave 0.48;
(2) the waveform copy carries the signal's own spectrum, pitch harmonics
included, into the envelope 1 / |A|, and its slow decay is a tail the model's
filter does not have: the share of tap energy in lags 101 to 120 was 1.7e-4
through the level and below 1e-29 with the level held.
Which set is the main one remains a choice of this script, not from a source.
The model's own forward computes the level without a gradient, so
norm_stateful_taps() runs the steps itself. For the level it calls
gru_predictor.norm_level_step, the one definition of the level (2026-11-28,
Hope's go 11:27; put back 2026-11-30, Hope's go 08:40, after the --qparam
version of 2026-11-27 replaced the file without it); its predictions must
equal the coder's like every other model's.
The ceiling: the argument above ("g is homogeneous of degree 1") holds while
neither limit acts. Where p is held at ceiling^2 the level at that step does
not move with the past samples, as below the floor, and the level route
through that step carries no derivative. A normalized checkpoint that records
no ceiling is given the one of codec_settings.GRU_NORM, and the coder is run
with it. The K steps
are rerun from the coder's hidden state AND level power p at n-K; samples
older than n-K act through both. The level's one-pole memory is long (alpha
0.99: 0.99^120 = 0.30 of its weight lies beyond 120 samples); that matters
for taps_through_level, whose tail is cut at K, more than for taps. Check the
tail-energy line of the summary and use a
larger --lags if it is not small. "level" (g at each position) is saved too.

Check before anything is saved: the predictions recomputed in step 2 must
equal the coder's own xe(n) at the same positions to 1e-6 of their RMS. If
not, the windows or states are misaligned and the script stops.

Quantizer parameter (changed 2026-11-27, Hope): read from
codec_settings.quantizer_param("gru", quantizer, bits) for all four
quantizers: V for mulaw, alaw and uniform, the multiplier table for jayant.
Since 2026-11-25 the GRU's V is held at the value it was trained with
(codec_settings V["gru"]), so there is no --qparam: a run cannot use another
V. Giving --qparam stops the script (argparse: unrecognized arguments).
measure() and output_stem() still take qparam as an argument; main() is where
it is read.

Output (one pair of files per run), in results/gru_jacobian/<checkpoint folder name>/:
  <wav stem>_<quantizer><bits>_K<lags>.npz             jayant
  <wav stem>_<quantizer><bits>_V<V>_K<lags>.npz        mulaw, alaw, uniform
and the same name ending in _run.json. K is always in the name (10 for the
windowed model), and V whenever there is one, so runs that differ in --lags,
or runs made before and after a change of V in codec_settings.py, do not
overwrite each other. The checkpoint's file name is not in
the name: train_gru.py writes one checkpoint per folder (best.pt).
The .npz holds everything the plots need; the .json holds what was run, with
the checkpoint's SHA-256.

Changed 2026-11-25 after review: --lags below 1 and a wav that is not 8 kHz are
refused; K and V are in the output name; summary() no longer reads a wrong
slice when K is 20 or less and leaves out positions whose taps are all zero
(counted in the printout); the fixed coefficient file is closed after reading;
the active threshold is also written to _run.json as a number ("active_rms").

Summary lines printed at the end use "active" positions only: those where the
RMS of the 128 reference samples before n is at least codec_settings SEGSNR
discard_rms. Reusing that threshold here is a choice of this script. Nothing
is dropped from the .npz.

Commands (from the repo root):
  python3 scripts/src/gru_jacobian.py --model results/gru/pilot_windowed_dirty_h32/best.pt --wav data/wav8k/dev-clean/84/121123/84-121123-0000.wav --quantizer jayant --bits 4 2>&1 | tee results/logs/gru_jacobian_pilot_windowed_dirty_h32_jayant4_K10.log
  python3 scripts/src/gru_jacobian.py --model results/gru/pilot_stateful_dirty_h32/best.pt --wav data/wav8k/dev-clean/84/121123/84-121123-0000.wav --quantizer jayant --bits 4 2>&1 | tee results/logs/gru_jacobian_pilot_stateful_dirty_h32_jayant4_K120.log
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec_settings as cs  # noqa: E402
from dpcm_structure import encode  # noqa: E402
from gru_predictor import (COND_DIM, LOG2_STEP_HI, LOG2_STEP_LO, coder_spec, conditioning,  # noqa: E402
                           load_checkpoint, norm_level_step)
from lpc_predictor import backward_lpc  # noqa: E402

STEP_INDEX = COND_DIM - 1                       # the log2-step entry of the conditioning vector (gru_predictor.conditioning)
STEP_SCALE = LOG2_STEP_HI - LOG2_STEP_LO        # d cond[STEP_INDEX] / d log2(step) = 1 / STEP_SCALE
CHECK_TOL = 1e-6                                # recomputed xe against the coder's xe, relative to RMS
FS = 8000                                       # the rate of data/wav8k (resample_librispeech.py --rate 8000); the LPC settings and the fixed coefficients are for this rate
TAIL = 20                                       # summary(), stateful: the last TAIL lags are the "tail" whose energy share is printed


# ------------------------------------------------------------------ Jacobians
def windowed_taps(model, hist, cond):
    """model(hist, cond) -> xe, as WindowedGRU.forward.
    hist (N, w) past samples, OLDEST first; cond (N, COND_DIM).
    Returns taps (N, w) with LAG 1 FIRST, xe (N,), step_sens (N,)."""
    hist = torch.as_tensor(np.asarray(hist), dtype=torch.float64).clone().requires_grad_(True)
    cond = torch.as_tensor(np.asarray(cond), dtype=torch.float64).clone().requires_grad_(True)
    xe = model(hist, cond)
    g_hist, g_cond = torch.autograd.grad(xe.sum(), (hist, cond), allow_unused=True)   # rows are independent
    g_hist = torch.zeros_like(hist) if g_hist is None else g_hist
    g_cond = torch.zeros_like(cond) if g_cond is None else g_cond
    taps = g_hist.numpy()[:, ::-1].copy()                        # last column of hist is xr(n-1) = lag 1
    return taps, xe.detach().numpy(), g_cond.numpy()[:, STEP_INDEX] / STEP_SCALE


def stateful_taps(model, seg, cond, h0):
    """model.rnn(u, h) -> h and model.out(h) -> xe, as StatefulGRU.
    seg (N, K): the sample input of K consecutive steps, OLDEST first; for a
    target sample n these are xr(n-K) .. xr(n-1).
    cond (N, K, COND_DIM): the conditioning of each of those steps.
    h0 (N, hidden): the state before the first of the K steps.
    Returns taps (N, K) with LAG 1 FIRST, xe (N,), and step_sens_lag (N, K)
    with index 0 = the step used for the target sample."""
    seg = torch.as_tensor(np.asarray(seg), dtype=torch.float64).clone().requires_grad_(True)
    cond = torch.as_tensor(np.asarray(cond), dtype=torch.float64).clone().requires_grad_(True)
    h = torch.as_tensor(np.asarray(h0), dtype=torch.float64)
    for t in range(seg.shape[1]):
        h = model.rnn(torch.cat([seg[:, t:t + 1], cond[:, t]], dim=-1), h)
    xe = model.out(h).squeeze(-1)
    g_seg, g_cond = torch.autograd.grad(xe.sum(), (seg, cond), allow_unused=True)
    g_seg = torch.zeros_like(seg) if g_seg is None else g_seg
    g_cond = torch.zeros_like(cond) if g_cond is None else g_cond
    taps = g_seg.numpy()[:, ::-1].copy()
    sens = (g_cond.numpy()[:, ::-1, STEP_INDEX] / STEP_SCALE).copy()
    return taps, xe.detach().numpy(), sens


@torch.no_grad()
def stateful_states(model, xr, steps, quantizer, bits):
    """The hidden state after every step of the coder's run, (T, hidden).
    Step m is fed xr(m-1) (0 at m = 0) and the conditioning of sample m, and
    its state predicts x(m): the same inputs gru_predictor() builds."""
    prev = np.concatenate([[0.0], xr[:-1]])
    u = torch.from_numpy(np.column_stack([prev, conditioning(quantizer, bits, np.log2(steps))]))
    h = u.new_zeros(1, model.rnn.hidden)
    states = np.empty((len(xr), model.rnn.hidden))
    for m in range(len(xr)):
        h = model.rnn(u[m:m + 1], h)
        states[m] = h[0].numpy()
    return states


@torch.no_grad()
def norm_stateful_states(model, xr, steps, quantizer, bits):
    """As stateful_states, for a gain-normalized model: the hidden state
    (T, hidden) and the level power p (T,) after every step of the coder's
    run, from the model's own forward (the state it returns is [h, p])."""
    prev = torch.from_numpy(np.concatenate([[0.0], xr[:-1]]))
    cond = torch.from_numpy(conditioning(quantizer, bits, np.log2(steps)))
    states, power, state = np.empty((len(xr), model.hidden)), np.empty(len(xr)), None
    for m in range(len(xr)):
        _, state = model(prev[m:m + 1][None], cond[m:m + 1][None], state)
        states[m], power[m] = state[0, :-1].numpy(), float(state[0, -1])
    return states, power


def norm_stateful_taps(model, seg, cond, h0, p0, through_level=True):
    """stateful_taps for gru_predictor.NormStatefulGRU. seg, cond, h0 as in
    stateful_taps (seg in signal units, cond the usual conditioning); p0 (N,)
    the level power before the first of the K steps.
    through_level False: the level is held at its values (the main taps of
    measure()). True: the level is part of the graph, so the taps hold both
    routes from a past sample to xe.
    Returns taps (N, K) lag 1 first, xe (N,), step_sens_lag (N, K) with index
    0 = the step used for the target sample, and the level g (N,) at the
    target sample."""
    seg = torch.as_tensor(np.asarray(seg), dtype=torch.float64).clone().requires_grad_(True)
    cond = torch.as_tensor(np.asarray(cond), dtype=torch.float64).clone().requires_grad_(True)
    h = torch.as_tensor(np.asarray(h0), dtype=torch.float64)
    p = torch.as_tensor(np.asarray(p0), dtype=torch.float64)
    for_level = seg if through_level else seg.detach()
    pick = torch.zeros(cond.shape[-1], dtype=torch.float64)
    pick[STEP_INDEX] = 1.0
    for t in range(seg.shape[1]):
        p, g = norm_level_step(p, for_level[:, t], model.alpha, model.floor, model.ceiling)   # the one definition of the level (gru_predictor.py)
        c = cond[:, t] - pick * (torch.log2(g) / STEP_SCALE)[:, None]             # conditioning() of log2(step / g)
        h = model.core(torch.cat([(seg[:, t] / g)[:, None], c], dim=-1), h)
    xe = model.out(h).squeeze(-1) * g
    g_seg, g_cond = torch.autograd.grad(xe.sum(), (seg, cond))
    return (g_seg.numpy()[:, ::-1].copy(), xe.detach().numpy(),
            (g_cond.numpy()[:, ::-1, STEP_INDEX] / STEP_SCALE).copy(), g.detach().numpy())


# ------------------------------------------------------------------ LPC on the same history
def backward_coefficients(xr, positions, spec):
    """The coefficients the backward predictor holds for sample n, at every n
    in positions, when it runs on xr. The predictor refits when n is a
    multiple of spec["frame"], so it is called at every such n in order (a
    failed refit keeps the previous coefficients, as in the coder).
    positions must be multiples of spec["frame"]."""
    positions = np.asarray(positions)
    if np.any(positions % spec["frame"]):
        raise ValueError(f"positions must be multiples of the backward frame {spec['frame']}")
    pred = backward_lpc(spec["order"], spec["frame"], spec["window"], spec["wncf"])
    wanted, out, state = set(int(n) for n in positions), {}, None
    for n in range(0, int(positions.max()) + 1, spec["frame"]):
        _, state = pred(state, xr, n, None)
        if n in wanted:
            out[n] = state.copy()
    return np.stack([out[int(n)] for n in positions])


def fixed_coefficients():
    """The fixed LPC coefficients of codec_settings.FIXED, lag 1 first."""
    with np.load(cs.FIXED["coefs"]) as z:
        return np.array(z[cs.FIXED["key"]], dtype=np.float64)


# ------------------------------------------------------------------ one run
def past_matrix(xr, positions, k):
    """Rows xr(n-1), xr(n-2), ..., xr(n-k): lag 1 first. Needs n >= k."""
    return np.stack([xr[n - k:n][::-1] for n in positions])


def measure(model, config, x, quantizer, bits, qparam, model_path, hop, lags, chunk=512):
    stateful = config["variant"] == "stateful"
    k = lags if stateful else config["window"]
    trace = {}
    t0 = time.time()
    spec = {"kind": "gru", "model": str(model_path)}
    if config.get("norm"):
        spec["norm_ceiling"] = config["norm"]["ceiling"]         # the ceiling the model was loaded with (gru_predictor.load_checkpoint)
    encode(x, quantizer, bits, qparam, spec, trace)
    t_enc = time.time() - t0
    xr, steps, xe_loop = trace["xr_local"], trace["step"], trace["xe"]

    first = max(k, cs.BACKWARD["window"], cs.SEGSNR["segment"])
    first = -(-first // hop) * hop                                # round up to a multiple of hop
    positions = np.arange(first, len(x), hop)
    if len(positions) == 0:
        sys.exit(f"file too short: {len(x)} samples, first position would be {first}")

    norm = bool(config.get("norm"))
    taps, xe, sens, sens_lag, taps_full, level = [], [], [], [], [], []
    if norm:
        states, power = norm_stateful_states(model, xr, steps, quantizer, bits)
    else:
        states = stateful_states(model, xr, steps, quantizer, bits) if stateful else None
    for s in range(0, len(positions), chunk):
        pos = positions[s:s + chunk]
        if stateful:
            idx = np.stack([np.arange(n - k + 1, n + 1) for n in pos])        # the K steps ending at n
            seg = xr[idx - 1]                                                 # step m is fed xr(m-1)
            cond = conditioning(quantizer, bits, np.log2(steps[idx]))
            if norm:
                g, e, sl, lv = norm_stateful_taps(model, seg, cond, states[pos - k], power[pos - k], through_level=False)
                taps_full.append(norm_stateful_taps(model, seg, cond, states[pos - k], power[pos - k], through_level=True)[0])
                level.append(lv)
            else:
                g, e, sl = stateful_taps(model, seg, cond, states[pos - k])
            sens_lag.append(sl)
            sens.append(sl[:, 0])
        else:
            hist = np.stack([xr[n - k:n] for n in pos])                       # oldest first
            g, e, sv = windowed_taps(model, hist, conditioning(quantizer, bits, np.log2(steps[pos])))
            sens.append(sv)
        taps.append(g)
        xe.append(e)
    taps, xe, sens = np.concatenate(taps), np.concatenate(xe), np.concatenate(sens)

    ref = xe_loop[positions]
    err = float(np.max(np.abs(xe - ref)) / max(np.sqrt(np.mean(ref ** 2)), 1e-300))
    if err > CHECK_TOL:
        sys.exit(f"recomputed prediction differs from the coder's by {err:.2e} of its RMS "
                 f"(limit {CHECK_TOL:.0e}): windows or states are misaligned. Nothing saved.")

    seg_len = cs.SEGSNR["segment"]
    out = {
        "n": positions, "taps": taps, "xe": xe, "xe_coder": ref,
        "offset": xe - np.sum(taps * past_matrix(xr, positions, k), axis=1),
        "step_sens": sens,
        "a_backward": backward_coefficients(xr, positions, cs.BACKWARD),
        "a_fixed": fixed_coefficients(),
        "ref_rms": np.array([np.sqrt(np.mean(x[n - seg_len:n] ** 2)) for n in positions]),
        "x": x, "xr": xr, "d": trace["d"], "step": steps,
    }
    if stateful:
        out["step_sens_lag"] = np.concatenate(sens_lag)
    if norm:
        out["taps_through_level"], out["level"] = np.concatenate(taps_full), np.concatenate(level)
        out["offset_through_level"] = xe - np.sum(out["taps_through_level"] * past_matrix(xr, positions, k), axis=1)
    return out, {"prediction_check": err, "encode_seconds_wall_clock": round(t_enc, 1), "lags": int(k)}


def summary(out, config):
    """Printed figures, active positions only (see the file header). Positions
    whose taps are all exactly zero have no tap shape to describe; they are
    counted and left out of the lines that divide by the tap energy."""
    act = out["ref_rms"] >= cs.SEGSNR["discard_rms"]
    lines = [f"positions: {len(out['n'])}, active: {int(act.sum())}"]
    if not act.any():
        return lines + ["no active positions: no summary"]
    g_all = out["taps"][act]
    nonzero = np.sum(g_all ** 2, axis=1) > 0
    g = g_all[nonzero]
    lines.append(f"active positions with all taps exactly zero: {int((~nonzero).sum())} (left out of the tap lines below)")
    lines.append(f"offset RMS / xe RMS:            {np.sqrt(np.mean(out['offset'][act] ** 2) / np.mean(out['xe'][act] ** 2)):.4f}   (0 for a linear predictor)")
    lines.append(f"step sensitivity d xe / d log2(step), RMS: {np.sqrt(np.mean(out['step_sens'][act] ** 2)):.3e}"
                 f"; RMS / xe RMS: {np.sqrt(np.mean(out['step_sens'][act] ** 2) / np.mean(out['xe'][act] ** 2)):.3e}")
    if len(g) == 0:
        return lines + ["every active position has all-zero taps: no tap lines"]
    gm = g.mean(axis=0)
    lines.append(f"tap spread (RMS distance of the taps from their mean / norm of the mean): "
                 f"{np.sqrt(np.mean(np.sum((g - gm) ** 2, axis=1))) / np.linalg.norm(gm):.4f}   (0 for a fixed predictor)")
    if "taps_through_level" in out:
        full = out["taps_through_level"][act][nonzero]
        lines.append(f"gain-normalized model: the taps above and below are with the level held. Energy of (through-level taps - taps) "
                     f"/ energy of the taps, median over positions: {np.median(np.sum((full - g) ** 2, axis=1) / np.sum(g ** 2, axis=1)):.3e}")
        lines.append(f"offset RMS / xe RMS with the through-level taps: "
                     f"{np.sqrt(np.mean(out['offset_through_level'][act] ** 2) / np.mean(out['xe'][act] ** 2)):.4f}"
                     f"   (pulled toward 0 by the level route; not a measure of linearity, file header)")
    if config["variant"] == "stateful":
        energy = np.sum(g ** 2, axis=1)
        k = g.shape[1]
        lag99 = 1 + np.argmax(np.cumsum(g ** 2, axis=1) / energy[:, None] >= 0.99, axis=1)
        lines.append(f"lag holding 99% of the tap energy WITHIN the {k} lags: median {int(np.median(lag99))}, "
                     f"95th percentile {int(np.percentile(lag99, 95))}")
        if k > TAIL:
            tail = np.sum(g[:, k - TAIL:] ** 2, axis=1) / energy
            lines.append(f"share of tap energy in the last {TAIL} lags ({k - TAIL + 1} to {k}): median {np.median(tail):.2e}, "
                         f"largest {tail.max():.2e}   (small = {k} lags are enough)")
        else:
            lines.append(f"share of tap energy in the last {TAIL} lags: not given, K = {k} is not more than {TAIL}")
    else:
        outside = sum(np.any(np.abs(np.roots(np.concatenate([[1.0], -row]))) >= 1.0) for row in g)
        lines.append(f"positions where A(z) = 1 - sum g_k z^-k has a root on or outside the unit circle: "
                     f"{outside} of {len(g)} ({100 * outside / len(g):.1f}%)")
    return lines


def output_stem(wav, quantizer, bits, qparam, lags):
    """Name of a run's output files (see the file header)."""
    v = "" if quantizer == "jayant" else f"_V{qparam:g}"
    return f"{Path(wav).stem}_{quantizer}{bits}{v}_K{lags}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="GRU checkpoint (.pt)")
    ap.add_argument("--wav", required=True, help="8 kHz 16-bit mono file")
    ap.add_argument("--quantizer", required=True, choices=["mulaw", "alaw", "uniform", "jayant"])
    ap.add_argument("--bits", required=True, type=int, choices=cs.BITS)
    ap.add_argument("--hop", type=int, default=cs.BACKWARD["frame"],
                    help="samples between positions; a multiple of the backward frame (default: the backward frame)")
    ap.add_argument("--lags", type=int, default=cs.BACKWARD["window"],
                    help="stateful only: number of lags K (default: the backward window)")
    ap.add_argument("--out-dir", default="results/gru_jacobian")
    args = ap.parse_args()

    if args.hop < 1 or args.hop % cs.BACKWARD["frame"]:
        ap.error(f"--hop must be a positive multiple of the backward frame {cs.BACKWARD['frame']}")
    if args.lags < 1:
        ap.error(f"--lags must be at least 1, got {args.lags}")
    qparam = cs.quantizer_param("gru", args.quantizer, args.bits)   # the V the GRU was trained with, or the Jayant table; no override

    fs, raw = wavfile.read(args.wav)
    if raw.dtype != np.int16 or raw.ndim != 1:
        ap.error(f"{args.wav}: expected 16-bit mono")
    if fs != FS:
        ap.error(f"{args.wav}: sampling rate is {fs} Hz, expected {FS} Hz")
    x = raw.astype(np.float64) / 32768.0
    try:                                                          # the ceiling: codec_settings.GRU_NORM, for a gain-normalized checkpoint only
        model, config, _ = load_checkpoint(args.model, coder_spec(args.model, cs.gru_norm()["ceiling"]).get("norm_ceiling"))
    except ValueError as e:
        ap.error(str(e))
    model = model.double().eval()                                 # as gru_predictor(): float64, fixed zoneout line
    for p in model.parameters():
        p.requires_grad_(False)                                   # gradients with respect to inputs only

    print(f"{args.model}: {config['variant']}, hidden {config['hidden']}, zoneout {config['zoneout']}"
          + (f", gain normalization {config['norm']}" if config.get("norm") else ""))
    print(f"{args.wav}: {len(x)} samples at {fs} Hz; {args.quantizer} {args.bits} bits, qparam {qparam}")
    out, info = measure(model, config, x, args.quantizer, args.bits, qparam, args.model, args.hop, args.lags)

    folder = Path(args.out_dir) / Path(args.model).resolve().parent.name
    folder.mkdir(parents=True, exist_ok=True)
    stem = output_stem(args.wav, args.quantizer, args.bits, qparam, info["lags"])
    np.savez(folder / f"{stem}.npz", **out)
    lines = summary(out, config)
    run = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "model": str(args.model), "model_sha256": sha256(args.model),
           "config": config, "wav": str(args.wav), "fs": int(fs), "quantizer": args.quantizer, "bits": args.bits,
           "qparam": qparam, "hop": args.hop, "backward": cs.BACKWARD, "fixed": cs.FIXED,
           "active_rms": cs.SEGSNR["discard_rms"],
           "active_rule": f"RMS of the {cs.SEGSNR['segment']} reference samples before n >= {cs.SEGSNR['discard_rms']}",
           "taps": "level held (taps_through_level: through the level)" if config.get("norm") else "no gain normalization",
           "torch": torch.__version__, **info, "summary": lines}
    with open(folder / f"{stem}_run.json", "w") as f:
        json.dump(run, f, indent=1)
    print(f"encode: {info['encode_seconds_wall_clock']} s (wall clock time); prediction check {info['prediction_check']:.2e} of RMS; K = {info['lags']}")
    print("\n".join(lines))
    print(f"wrote {folder / (stem + '.npz')}\nwrote {folder / (stem + '_run.json')}")


if __name__ == "__main__":
    main()
