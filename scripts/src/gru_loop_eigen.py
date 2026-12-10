"""Data-rate figure of the DPCM loop with a GRU predictor: the eigenvalues of
the loop's Jacobian and the bits per sample they call for.

Written 2026-11-26 (Hope's go, 09:32). Run in the chat that wrote it only as a
smoke check on random weights and a synthetic signal. That is not a test.

WHY
At 2 bits with mu-law and A-law the GRU coders fail (pilot results,
2026-11-26). This script asks whether that is a limit on the bit rate, in the
sense of the data-rate results for feedback loops:
  [TM]  S. Tatikonda and S. Mitter, "Control Under Communication Constraints",
        IEEE Trans. Automatic Control 49(7), 2004. Plant X(t+1) = A X(t) + B U(t)
        (Eq. 1, p. 1057) seen through R bits per step. Necessary for the state
        to be tracked or stabilized: R >= sum over the eigenvalues of A of
        max{0, log2 |lambda|} (Prop. 3.1 p. 1058, Prop. 3.2 p. 1059), and the
        same bound to keep the error bounded with a bounded disturbance
        (Corollary 3.1, p. 1059).
  [NE]  G. Nair, R. Evans, I. Mareels and W. Moran, "Topological Feedback
        Entropy and Nonlinear Stabilization", IEEE Trans. Automatic Control
        49(9), 2004. Nonlinear plant x(k+1) = F(x(k), u(k)) (Eq. 1, p. 1586).
        Local stabilization at a fixed point needs R >= sum of log2 |eta| over
        the eigenvalues eta, |eta| >= 1, of the Jacobian of F with respect to
        the state at that point, and some coder achieves it (Theorem 2 p. 1591;
        Theorem 3 and Eq. 34, p. 1592; assumptions A to E, pp. 1590-1592).
Both papers are in the project. The mapping of the coder onto their plant,
below, is ours and is not in either paper.

THE LOOP AS A PLANT
Stateful GRU (gru_predictor.StatefulGRU). Step n of the coder is
    h(n) = rnn([xr(n-1), cond(n)], h(n-1)),   xe(n) = out(h(n)),
    xr(n) = xe(n) + dq(n),
with dq(n) the dequantized difference. Take the hidden state as the plant's
state and dq as the control:  h(n) = F(h(n-1), dq(n-1)) with
    F(h, u) = rnn([out(h) + u, cond], h).
With no information from the channel (u held), the state moves by the Jacobian
    M = A_h + b c^T
    A_h = d rnn / d h          (hidden x hidden; the cell with its input held)
    b   = d rnn / d (sample)   (hidden; the input the reconstruction enters by)
    c   = d out / d h          (hidden; the output layer)
M is the matrix A of [TM] and the state Jacobian of [NE]; b is their B.
Windowed GRU: the state is the last W reconstructed samples and M is the
companion matrix of the taps g_k = d xe(n) / d xr(n-k); its eigenvalues are the
roots of z^W - sum_k g_k z^(W-k). Fixed LPC: the same with its coefficients.

WHAT IS COMPUTED, for ONE checkpoint, ONE wav file and ONE quantizer setting
  1. At the silent fixed point. The model is run on zero input with the
     setting's conditioning until its state stops moving; call it h0. With
     u* = -out(h0) the pair (h0, u*) is a fixed point of F whose input is zero,
     i.e. the decoder holding silence. The eigenvalues of M there, how many
     have |eta| >= 1, and
         bits needed = sum over |eta| >= 1 of log2 |eta|     ([NE] Eq. 34).
     This is the case [NE] Theorem 3 covers. Assumption E of that theorem (the
     pair (A, B) controllable) is not checked in full; for every eigenvalue with
     |eta| >= 1 the script prints |w^T b| / (|w| |b|), w the left eigenvector
     (M^T w = eta w; M and b are real, so this equals |w^H b|):
     0 would mean that mode cannot be reached through the quantizer.
     If the zero-input run does not settle, that is printed and no fixed-point
     figures are given.
  2. Along the file, every --hop samples: the same sum with M taken at that
     sample. [NE] Theorem 3 is about one fixed point; speech has none. These
     figures use a Jacobian frozen at one sample of a system that changes every
     sample, and go beyond what either paper proves. They are printed under
     that label.
     Where M is taken (Hope, 2026-11-26):
       mulaw, alaw, uniform: on the clean signal x, with the setting's constant
           conditioning. No coder is run, so this also works where the coder
           fails. The step is quantizers.Law.first_step.
       jayant: on the coder's own reconstruction and steps (encode() is run),
           because the step sequence only exists inside a coder run.
           The step is an input to M, not part of it: Jayant's step is updated
           from the code just sent, so in the coder it is a state of the loop,
           and that update is left out here. The jayant figures are for the
           loop with the step held at its value at that sample (at the silent
           fixed point: held at the smallest step).
  3. The fixed LPC predictor (codec_settings.FIXED) as the control: the roots of
     its A(z) and the same sum. A sum of 0 means no bit rate can make it run away.

A bound, not a verdict: R below the sum means no coder at that rate can hold
the loop; R above it means some coder can, not that a fixed mu-law quantizer
does. The coders in [TM] and [NE] change their range over time ([TM] p. 1057).

Settings are read from codec_settings.py (V or the Jayant table for "gru", the
fixed coefficients, the SEGSNR threshold used for "active" positions). Choices
of this script, not from a source: --hop default 20; "active" as in
gru_jacobian.py (RMS of the 128 reference samples before n at least
codec_settings SEGSNR discard_rms); the zero-input run stops when no state
value moves by more than SETTLE_TOL, or after SETTLE_MAX steps; for jayant the
silent conditioning uses the smallest step (quantizers.Law.step_min).

Check before anything is saved (stateful): the states recomputed from the
Jacobian's own inputs must equal the states of the run to CHECK_TOL.

Output, in results/gru_loop_eigen/<checkpoint folder name>/:
  <wav stem>_<quantizer><bits>.npz        eigenvalues and sums per position
  <wav stem>_<quantizer><bits>_run.json   what was run, the checkpoint's SHA-256,
                                          and the printed lines

Commands (from the repo root):
  python3 scripts/src/gru_loop_eigen.py --model results/gru/pilot_stateful_dirty_h64/best.pt --wav data/wav8k/dev-clean/84/121123/84-121123-0000.wav --quantizer mulaw --bits 2 2>&1 | tee results/logs/gru_loop_eigen_pilot_stateful_dirty_h64_mulaw2.log
  python3 scripts/src/gru_loop_eigen.py --model results/gru/pilot_windowed_dirty_h80/best.pt --wav data/wav8k/dev-clean/84/121123/84-121123-0000.wav --quantizer jayant --bits 2 2>&1 | tee results/logs/gru_loop_eigen_pilot_windowed_dirty_h80_jayant2.log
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
import quantizers as q  # noqa: E402
from dpcm_structure import encode  # noqa: E402
from gru_jacobian import FS, fixed_coefficients, sha256, stateful_states, windowed_taps  # noqa: E402
from gru_predictor import conditioning, load_checkpoint  # noqa: E402

CHECK_TOL = 1e-9          # recomputed states against the run's states, largest absolute difference
SETTLE_TOL = 1e-12        # zero-input run: settled when no state value moves by more than this in one step
SETTLE_MAX = 200000       # zero-input run: steps tried before it is called not settled (25 s of audio time at 8 kHz)


# ------------------------------------------------------------------ the figure
def bits_needed(eig):
    """Sum of log2 |eta| over the eigenvalues with |eta| >= 1 ([NE] Eq. 34;
    [TM] Prop. 3.1 with max{0, .}). eig (..., k) -> sum (...), count (...)."""
    mag = np.abs(eig)
    out = mag >= 1.0
    return np.sum(np.where(out, np.log2(np.where(out, mag, 1.0)), 0.0), axis=-1), np.sum(out, axis=-1)


def companion_eig(taps):
    """Eigenvalues of the companion matrix of a predictor with taps g_k, lag 1
    first: the roots of z^W - sum_k g_k z^(W-k). taps (N, W) -> (N, W) complex."""
    taps = np.atleast_2d(taps)
    return np.stack([np.roots(np.concatenate([[1.0], -row])) for row in taps])


# ------------------------------------------------------------------ stateful: M = A_h + b c^T
def loop_jacobian(model, sample, cond, h_prev):
    """One step of the stateful model, h = rnn([sample, cond], h_prev), and the
    loop Jacobian M = A_h + b c^T at it (file header).
    sample (N,), cond (N, COND_DIM), h_prev (N, hidden).
    Returns M (N, hidden, hidden), A_h (N, hidden, hidden), b (N, hidden),
    c (N, hidden) and the new state h (N, hidden)."""
    s = torch.as_tensor(np.asarray(sample), dtype=torch.float64).reshape(-1, 1).clone().requires_grad_(True)
    c_in = torch.as_tensor(np.asarray(cond), dtype=torch.float64)
    hp = torch.as_tensor(np.asarray(h_prev), dtype=torch.float64).clone().requires_grad_(True)
    h = model.rnn(torch.cat([s, c_in], dim=-1), hp)
    hidden = h.shape[1]
    a_h = np.zeros((len(s), hidden, hidden))
    b = np.zeros((len(s), hidden))
    for j in range(hidden):                                       # row j of the Jacobians; the rows of the batch are independent
        g_s, g_h = torch.autograd.grad(h[:, j].sum(), (s, hp), retain_graph=True, allow_unused=True)
        if g_h is not None:
            a_h[:, j, :] = g_h.numpy()
        if g_s is not None:
            b[:, j] = g_s.numpy()[:, 0]
    hq = torch.as_tensor(np.asarray(h_prev), dtype=torch.float64).clone().requires_grad_(True)
    (g_c,) = torch.autograd.grad(model.out(hq).sum(), hq, allow_unused=True)   # c = d xe / d h at h_prev: this step's sample input is out(h_prev) + dq
    c = np.zeros((len(s), hidden)) if g_c is None else g_c.numpy().reshape(len(s), hidden)
    return a_h + b[:, :, None] * c[:, None, :], a_h, b, c, h.detach().numpy()


@torch.no_grad()
def settle(model, cond_row):
    """The state the stateful model comes to on zero input with one
    conditioning vector. Returns (h0 (hidden,), steps taken, settled, the
    largest change of any state value in the last step taken)."""
    u = torch.cat([torch.zeros(1, 1, dtype=torch.float64), torch.as_tensor(cond_row, dtype=torch.float64)[None]], dim=-1)
    h = u.new_zeros(1, model.rnn.hidden)
    for step in range(1, SETTLE_MAX + 1):
        new = model.rnn(u, h)
        moved = float(torch.max(torch.abs(new - h)))
        h = new
        if moved <= SETTLE_TOL:
            return h[0].numpy(), step, True, moved
    return h[0].numpy(), SETTLE_MAX, False, moved


def reach(m, b, eig_tol=1.0):
    """For every eigenvalue of m with |eta| >= 1: |w^T b| / (|w| |b|), w the
    left eigenvector (m^T w = eta w; equal to |w^H b| for real m and b). Empty when there is none."""
    vals, left = np.linalg.eig(m.T)                               # columns of left: right eigenvectors of m^T = left eigenvectors of m (not conjugated)
    keep = np.abs(vals) >= eig_tol
    nb = np.linalg.norm(b)
    if not keep.any() or nb == 0:
        return np.zeros(0)
    w = left[:, keep]
    return np.abs(w.T @ b) / (np.linalg.norm(w, axis=0) * nb)


# ------------------------------------------------------------------ one run
def measure(model, config, x, quantizer, bits, qparam, model_path, hop, chunk=512):
    stateful = config["variant"] == "stateful"
    law = q.Law(quantizer, bits, qparam)
    seg_len = cs.SEGSNR["segment"]
    info = {}
    if quantizer == "jayant":                                     # on the coder's own reconstruction and steps (file header)
        trace = {}
        t0 = time.time()
        encode(x, quantizer, bits, qparam, {"kind": "gru", "model": str(model_path)}, trace)
        info["encode_seconds_wall_clock"] = round(time.time() - t0, 1)
        hist_signal, steps, where = trace["xr_local"], trace["step"], "the coder's reconstruction and steps"
        silent_step = law.step_min
    else:                                                         # on the clean signal with the setting's constant step
        hist_signal, steps, where = x, np.full(len(x), law.first_step), "the clean signal, constant step"
        silent_step = law.first_step
    silent_cond = conditioning(quantizer, bits, np.log2(silent_step))

    window = 1 if stateful else config["window"]
    first = -(-max(window, seg_len) // hop) * hop                 # round up to a multiple of hop
    positions = np.arange(first, len(x), hop)
    if len(positions) == 0:
        sys.exit(f"file too short: {len(x)} samples, first position would be {first}")

    out = {"n": positions, "x": x, "step": steps,
           "ref_rms": np.array([np.sqrt(np.mean(x[n - seg_len:n] ** 2)) for n in positions])}
    fp = {"silent_step": float(silent_step)}
    if stateful:
        states = stateful_states(model, hist_signal, steps, quantizer, bits)
        eig, eig_open, worst = [], [], 0.0
        for s in range(0, len(positions), chunk):
            pos = positions[s:s + chunk]
            m, a_h, _, _, h_new = loop_jacobian(model, hist_signal[pos - 1], conditioning(quantizer, bits, np.log2(steps[pos])), states[pos - 1])
            worst = max(worst, float(np.max(np.abs(h_new - states[pos]))))
            eig.append(np.linalg.eigvals(m))
            eig_open.append(np.linalg.eigvals(a_h))
        if worst > CHECK_TOL:
            sys.exit(f"recomputed states differ from the run's by {worst:.2e} (limit {CHECK_TOL:.0e}): "
                     f"the Jacobian's inputs are misaligned. Nothing saved.")
        info["state_check"] = worst
        out["eig_loop"], out["eig_open"] = np.concatenate(eig), np.concatenate(eig_open)
        h0, steps_taken, settled, last_moved = settle(model, silent_cond)
        fp.update(settled=bool(settled), settle_steps=int(steps_taken), settle_last_moved=float(last_moved))
        if settled:
            m0, a0, b0, _, _ = loop_jacobian(model, [0.0], silent_cond[None], h0[None])
            with torch.no_grad():
                fp["prediction_at_silence"] = float(model.out(torch.as_tensor(h0)[None]).reshape(-1)[0])
            out["fp_eig_loop"], out["fp_eig_open"] = np.linalg.eigvals(m0[0]), np.linalg.eigvals(a0[0])
            out["fp_reach"] = reach(m0[0], b0[0])
    else:
        w = config["window"]
        taps = []
        for s in range(0, len(positions), chunk):
            pos = positions[s:s + chunk]
            g, _, _ = windowed_taps(model, np.stack([hist_signal[n - w:n] for n in pos]),
                                    conditioning(quantizer, bits, np.log2(steps[pos])))
            taps.append(g)
        out["taps"] = np.concatenate(taps)
        out["eig_loop"] = companion_eig(out["taps"])
        g0, xe0, _ = windowed_taps(model, np.zeros((1, w)), silent_cond[None])      # the windowed model starts from a zero state every time: silence is a zero window
        fp.update(settled=True, settle_steps=0, settle_last_moved=0.0, prediction_at_silence=float(xe0[0]))
        out["fp_eig_loop"] = companion_eig(g0)[0]
    out["bits_needed"], out["n_outside"] = bits_needed(out["eig_loop"])
    out["a_fixed"] = fixed_coefficients()
    out["eig_fixed"] = companion_eig(out["a_fixed"])[0]
    info.update(linearized_on=where, fixed_point=fp)
    return out, info


def summary(out, info, bits, variant):
    fp, lines = info["fixed_point"], []
    lines.append(f"bit depth R = {bits}. A sum above R: no coder at R bits per sample can hold the loop. "
                 f"A sum below R: some coder can; that is not a statement about this quantizer.")
    lines.append("1. Silent fixed point ([NE] Theorem 3)")
    if not fp["settled"]:
        lines.append(f"   the zero-input run did not settle in {fp['settle_steps']} steps "
                     f"(largest change of a state value in the last step {fp['settle_last_moved']:.3e}, limit {SETTLE_TOL:.0e}): no fixed-point figures")
    else:
        need, count = bits_needed(out["fp_eig_loop"])
        lines.append(f"   settled after {fp['settle_steps']} steps; prediction at silence {fp['prediction_at_silence']:.3e}")
        if "fp_eig_open" in out:
            lines.append(f"   largest |eigenvalue| with the input held (A_h): {np.max(np.abs(out['fp_eig_open'])):.4f}")
        lines.append(f"   largest |eigenvalue| of the loop (M): {np.max(np.abs(out['fp_eig_loop'])):.4f}; "
                     f"eigenvalues with |eta| >= 1: {int(count)}; bits needed: {float(need):.3f}")
        if "fp_reach" in out and len(out["fp_reach"]):
            lines.append(f"   smallest |w^T b| / (|w| |b|) over those eigenvalues: {float(np.min(out['fp_reach'])):.3e}   (0 = not reachable through the quantizer)")
    lines.append(f"2. Along the file, on {info['linearized_on']}: Jacobian frozen at each position. BEYOND what [TM] and [NE] prove.")
    act = out["ref_rms"] >= cs.SEGSNR["discard_rms"]
    lines.append(f"   positions: {len(out['n'])}, active: {int(act.sum())}")
    if act.any():
        need, count = out["bits_needed"][act], out["n_outside"][act]
        lines.append(f"   active positions with an eigenvalue |eta| >= 1: {int(np.sum(count > 0))} ({100 * np.mean(count > 0):.1f}%)")
        lines.append(f"   bits needed: median {np.median(need):.3f}, 95th percentile {np.percentile(need, 95):.3f}, largest {np.max(need):.3f}")
        lines.append(f"   active positions where bits needed exceeds R = {bits}: {int(np.sum(need > bits))} ({100 * np.mean(need > bits):.1f}%)")
        lines.append(f"   largest |eigenvalue| of the loop: median {np.median(np.max(np.abs(out['eig_loop'][act]), axis=1)):.4f}, "
                     f"largest {np.max(np.abs(out['eig_loop'][act])):.4f}")
        if "eig_open" in out:
            lines.append(f"   largest |eigenvalue| with the input held (A_h): median {np.median(np.max(np.abs(out['eig_open'][act]), axis=1)):.4f}, "
                         f"largest {np.max(np.abs(out['eig_open'][act])):.4f}")
    else:
        lines.append("   no active positions: no figures")
    need_f, count_f = bits_needed(out["eig_fixed"])
    lines.append(f"3. Fixed LPC, order {len(out['a_fixed'])} (control): largest |root| {np.max(np.abs(out['eig_fixed'])):.4f}; "
                 f"roots with |z| >= 1: {int(count_f)}; bits needed: {float(need_f):.3f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="GRU checkpoint (best.pt from train_gru.py)")
    ap.add_argument("--wav", required=True, help="8 kHz 16-bit mono file")
    ap.add_argument("--quantizer", required=True, choices=q.QUANTIZERS)
    ap.add_argument("--bits", required=True, type=int, choices=cs.BITS)
    ap.add_argument("--hop", type=int, default=20, help="samples between positions (default 20)")
    ap.add_argument("--out-dir", default="results/gru_loop_eigen")
    args = ap.parse_args()
    if args.hop < 1:
        ap.error(f"--hop must be at least 1, got {args.hop}")
    for pth in (args.model, args.wav, args.out_dir):
        if "test-clean" in str(pth) or "test-clean" in str(Path(pth).resolve()):
            ap.error(f"{pth}: test-clean is for the final evaluation only")
    try:
        qparam = cs.quantizer_param("gru", args.quantizer, args.bits)
    except ValueError as e:
        ap.error(str(e))

    fs, raw = wavfile.read(args.wav)
    if raw.dtype != np.int16 or raw.ndim != 1:
        ap.error(f"{args.wav}: expected 16-bit mono")
    if fs != FS:
        ap.error(f"{args.wav}: sampling rate is {fs} Hz, expected {FS} Hz")
    x = raw.astype(np.float64) / 32768.0
    model, config, _ = load_checkpoint(args.model)
    model = model.double().eval()                                 # as gru_predictor(): float64, fixed zoneout line
    for p in model.parameters():
        p.requires_grad_(False)                                   # gradients with respect to inputs and states only

    print(f"{args.model}: {config['variant']}, hidden {config['hidden']}, zoneout {config['zoneout']}")
    print(f"{args.wav}: {len(x)} samples at {fs} Hz; {args.quantizer} {args.bits} bits, qparam {qparam}")
    out, info = measure(model, config, x, args.quantizer, args.bits, qparam, args.model, args.hop)
    lines = summary(out, info, args.bits, config["variant"])

    folder = Path(args.out_dir) / Path(args.model).resolve().parent.name
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.wav).stem}_{args.quantizer}{args.bits}"
    np.savez(folder / f"{stem}.npz", **out)
    run = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "model": str(args.model), "model_sha256": sha256(args.model),
           "config": config, "wav": str(args.wav), "fs": int(fs), "quantizer": args.quantizer, "bits": args.bits,
           "qparam": qparam, "hop": args.hop, "fixed": cs.FIXED, "active_rms": cs.SEGSNR["discard_rms"],
           "settle_tol": SETTLE_TOL, "settle_max": SETTLE_MAX, "torch": torch.__version__, **info, "summary": lines}
    with open(folder / f"{stem}_run.json", "w") as f:
        json.dump(run, f, indent=1)
    print("\n".join(lines))
    print(f"wrote {folder / (stem + '.npz')}\nwrote {folder / (stem + '_run.json')}")


if __name__ == "__main__":
    main()
