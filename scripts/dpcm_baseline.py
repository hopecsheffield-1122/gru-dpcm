"""Closed-loop DPCM baseline: block LPC predictor + mu-law residual quantizer.

Chapter refs ("Ch5") are to Ogunfunmi & Narasimha, Principles of Speech Coding
(CRC, 2010), Chapter 5 "Differential Coding". Variable names follow the chapter:
x = input, xe = signal estimate, d = difference, dq = quantized difference,
xr = reconstructed, q = d - dq = quantization error.

Predictors (--predictor):
  backward  LPC fit on past RECONSTRUCTED samples xr. Realizable: the decoder
            has xr, so no side info. Linear analog of GRU-noisy. If q is white
            and uncorrelated with x, R_xr = R_x + sigma_q^2 I, so this solves
            the closed-loop normal equations of Ch5 Exercise 5.7(b)
            (diagonal loading 1 + rho/G).
  clean     LPC fit on past CLEAN samples x. ORACLE: a real decoder cannot
            compute it without side info. Linear analog of GRU-clean. Solves
            the open-loop normal equations, Ch5 Eq. 5.11.
  Both use the same window and update schedule; only the history they are fit
  on differs. Both are APPLIED to xr inside the loop (Ch5 p.112, closed-loop
  form of Eq. 5.10: xe(n) = sum_k a_k xr(n-k)).

Usage:
  python3 dpcm_baseline.py FILE.wav [--predictor backward|clean] [--order 10] [--bits 4] [--xmax 0.5]
  python3 dpcm_baseline.py FILE.wav --first-order-check --bits 4

Input: 16-bit mono WAV at 8 kHz. Samples scaled int16/32768 -> [-1, 1].
"""
import argparse
import numpy as np
from scipy.io import wavfile

FRAME = 160      # LPC update interval and SEGSNR frame (20 ms at 8 kHz)
WINDOW = 240     # analysis window on past samples (30 ms)
MU = 255.0       # G.711 mu-law constant (Ch4)


def mulaw_quantize(d, bits, xmax):
    """mu-law compress, uniform midrise quantize with 2^bits levels, expand.
    Applied to the difference signal d(n), not to x(n) (Ch5 Fig. 5.3, 'Coder'
    + 'Decoder' blocks). Returns dq(n)."""
    d = np.clip(d, -xmax, xmax)
    y = xmax * np.sign(d) * np.log1p(MU * abs(d) / xmax) / np.log1p(MU)
    levels = 2 ** bits
    step = 2 * xmax / levels
    idx = np.clip(np.floor(y / step), -levels // 2, levels // 2 - 1)
    yq = (idx + 0.5) * step
    return np.sign(yq) * (xmax / MU) * np.expm1(abs(yq) * np.log1p(MU) / xmax)


def levinson(r, p):
    """Solve the Toeplitz normal equations of Ch5 Eq. 5.11 (HW2 problem 3)
    for a_1..a_p by the Levinson-Durbin recursion. r = autocorrelation lags
    0..p (unnormalized is fine: scaling r does not change a)."""
    a = np.zeros(p + 1)
    a[0] = 1.0
    err = r[0]
    for i in range(1, p + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / err
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        err *= 1 - k * k
    return -a[1:]          # predictor form of Ch5 Eq. 5.10: xe = sum a_k x[n-k]


def lpc_from_history(hist, p):
    """Windowed autocorrelation r_0..r_p of a history segment, then Eq. 5.11.
    Called on xr (backward, Ex. 5.7) or on x (clean oracle, Eq. 5.11)."""
    w = hist * np.hamming(len(hist))
    r = np.array([np.dot(w[:len(w) - k], w[k:]) for k in range(p + 1)])
    if r[0] < 1e-10:                       # silence: no prediction
        return np.zeros(p)
    r[0] *= 1.0001                         # white-noise correction for stability
    return levinson(r, p)


def dpcm(x, p, bits, xmax, predictor="backward", fixed_a=None):
    """Closed-loop DPCM, Ch5 Fig. 5.3. Returns xr, d, dq, list of coef vectors."""
    n_samp = len(x)
    xr = np.zeros(n_samp + p)              # reconstructed signal, p zeros of history
    d = np.zeros(n_samp)
    dq = np.zeros(n_samp)
    a = np.zeros(p) if fixed_a is None else fixed_a
    coefs = []
    for n in range(n_samp):
        if fixed_a is None and n % FRAME == 0 and n >= WINDOW:
            if predictor == "backward":
                a = lpc_from_history(xr[p + n - WINDOW:p + n], p)   # Ex. 5.7
            else:
                a = lpc_from_history(x[n - WINDOW:n], p)            # Eq. 5.11 (oracle)
            coefs.append(a.copy())
        past = xr[p + n - 1::-1][:p] if n > 0 else xr[p - 1::-1]
        xe = np.dot(a, past)               # signal estimate xe(n), closed-loop Eq. 5.10
        d[n] = x[n] - xe                   # difference signal d(n)
        dq[n] = mulaw_quantize(d[n], bits, xmax)
        xr[p + n] = xe + dq[n]             # reconstruction; e(n) = x - xr = q(n), Eq. 5.12
    return xr[p:], d, dq, coefs


def segsnr(x, xr):
    """Segmental SNR over 20 ms frames, each clamped to [-10, 35] dB, silent
    frames skipped. (Not in Ch5; standard speech-coding practice.)"""
    vals = []
    for i in range(0, len(x) - FRAME + 1, FRAME):
        s = np.sum(x[i:i + FRAME] ** 2)
        e = np.sum((x[i:i + FRAME] - xr[i:i + FRAME]) ** 2)
        if s < 1e-8:
            continue
        vals.append(np.clip(10 * np.log10(s / max(e, 1e-12)), -10, 35))
    return float(np.mean(vals))


def db(v):
    return 10 * np.log10(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--predictor", choices=["backward", "clean"], default="backward")
    ap.add_argument("--order", type=int, default=10)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--xmax", type=float, default=0.5)
    ap.add_argument("--first-order-check", action="store_true")
    args = ap.parse_args()

    fs, x = wavfile.read(args.wav)
    assert fs == 8000, f"expected 8 kHz, got {fs}"
    x = x.astype(np.float64) / 32768.0
    x = x - x.mean()                       # Ch5 assumes zero-mean x(n)

    if args.first_order_check:
        # Ch5 Exercise 5.6 (HW2 problem 4): fixed a1 = r1 (Eq. 5.3), Fig. 5.4.
        r1 = np.dot(x[:-1], x[1:]) / np.dot(x, x)
        xr, d, dq, _ = dpcm(x, 1, args.bits, args.xmax, fixed_a=np.array([r1]))
        rho = np.var(d - dq) / np.var(d)   # rho = sigma_q^2 / sigma_d^2, Ch5 p.113
        g_meas = np.var(x) / np.var(d)     # G = sigma_x^2 / sigma_d^2, Eq. 5.9
        g_formula = (1 - rho * r1 ** 2) / (1 - r1 ** 2)            # Ex. 5.6
        print(f"r1 = {r1:.4f}, rho = {rho:.5f}")
        print(f"closed-loop gain measured: {db(g_meas):.2f} dB")
        print(f"Ex. 5.6 formula (1-rho r1^2)/(1-r1^2): {db(g_formula):.2f} dB")
        print(f"open-loop Eq. 5.9, 1/(1-r1^2): {db(1/(1-r1**2)):.2f} dB")
        return

    xr, d, dq, coefs = dpcm(x, args.order, args.bits, args.xmax, args.predictor)
    q = d - dq
    g = np.var(x) / np.var(d)              # prediction gain, Eq. 5.9 / 5.13
    snr_q = np.var(d) / np.var(q)          # quantizer SNR = 1/rho
    snr = np.var(x) / np.var(x - xr)       # overall SNR = G * SNR_q, Eq. 5.20
    print(f"predictor {args.predictor}, order {args.order}, mu-law {args.bits} bits, xmax {args.xmax}")
    print(f"prediction gain G (Eq. 5.9):        {db(g):.2f} dB")
    print(f"quantizer SNR_q = 1/rho:            {db(snr_q):.2f} dB")
    print(f"overall SNR = G + SNR_q (Eq. 5.20): {db(snr):.2f} dB")
    print(f"SEGSNR:                             {segsnr(x, xr):.2f} dB")
    print(f"mean ||a|| over frames:             {np.mean([np.linalg.norm(c) for c in coefs]):.4f}")
    print(f"residual clip rate:                 {np.mean(abs(d) > args.xmax)*100:.2f} %")


if __name__ == "__main__":
    main()
