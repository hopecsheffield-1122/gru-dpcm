"""Linear (FIR) predictors for the DPCM encoder and decoder in dpcm_structure.py.

Each maker returns a predictor function with the interface both the encoder
and the decoder call:
    xe, state = predictor(state, xr, n, deq)
state  the predictor's memory (None at n = 0)
xr     reconstructed samples; only xr[:n] is valid
deq    the caller's Dequantizer (not used by the linear predictors)

  fixed_lpc     time-invariant coefficients
  backward_lpc  coefficients refit from past reconstructed samples (no side information)

References
  Ch5 = Ogunfunmi & Narasimha, Principles of Speech Coding, Chapter 5.
        Eq. 5.10 (predictor), Eq. 5.11 (p. 112, coefficient equation).
  Oppenheim, A. V. & Schafer, R. W. (2009). Discrete-Time Signal Processing,
        3rd ed. Chapter 11, Sec. 11.6, pp. 915-920: Eq. 11.71 (autocorrelation
        normal equations), Fig. 11.17 (Levinson-Durbin algorithm),
        Sec. 11.6.2 (its derivation, Eqs. 11.73a-11.84b).
  The same procedure, with the opposite sign on the coefficients, is printed
        without derivation in Makhoul, J. (1975), Linear prediction: a tutorial
        review, Proc. IEEE 63(4), 561-580, p. 566, Eqs. (38a)-(38e).
        Also Makhoul Eqs. (16)-(17), p. 564 (windowed autocorrelation) and
        p. 569 (Hamming window for speech).
  G.728 = CCITT Recommendation G.728 (09/92), Coding of speech at 16 kbit/s
        using low-delay code excited linear prediction. Sec. 2 and 3.7
        (backward adaptation from quantized speech), Eq. (3-1i) (white noise
        correction), Table 2 (initial values), blocks 49-50 (pseudo-code).
  Kabal, P. (2003). Ill-Conditioning and Bandwidth Expansion in Linear
        Prediction of Speech. McGill University report. Sec. 2.2.1,
        Eqs. (14)-(18) (derivation of the white noise correction).
"""
import numpy as np

def _past(xr, n, p):
    """xr(n-1), xr(n-2), ..., xr(n-p); zeros before the start
    (G.728 Table 2: filter memory starts at 0,0,...,0)."""
    out = np.zeros(p)
    m = min(n, p)
    out[:m] = xr[n - m:n][::-1]
    return out


def levinson(r, p):
    """Levinson-Durbin algorithm, written line for line from Oppenheim &
    Schafer, Fig. 11.17, Eqs. (L-D.1)-(L-D.6), p. 917. Each line is derived in
    their Sec. 11.6.2, pp. 917-920: (L-D.2) is Eq. 11.81, (L-D.3) is Eq. 11.84b,
    (L-D.4) is Eq. 11.84a, (L-D.5) is Eq. 11.82.

    Solves their Eq. 11.71, which is Ch5 Eq. 5.11 (p. 112) with the same sign.
    r = r[0..p] autocorrelation. Returns a_1..a_p of
    xe(n) = sum_k a_k xr(n-k)  (Ch5 Eq. 5.10).

    Returns None when r[0] <= 0 or the prediction error becomes <= 0 at any
    order. That rule is not in Oppenheim & Schafer; it is G.728 block 50
    ("Skip if zero signal", "Abort if ill-conditioned")."""
    if r[0] <= 0:                                                # G.728 block 50: skip if zero signal
        return None
    a = np.zeros(p + 1)                                          # a[j] holds a_j; a[0] is not used
    err = r[0]                                                   # (L-D.1)
    for i in range(1, p + 1):
        k = (r[i] - np.dot(a[1:i], r[i - 1:0:-1])) / err         # (L-D.2)
        a[i] = k                                                 # (L-D.3)
        a[1:i] = a[1:i] - k * a[i - 1:0:-1]                      # (L-D.4), j = 1..i-1
        err = (1 - k * k) * err                                  # (L-D.5)
        if err <= 0:                                             # G.728 block 50: abort if ill-conditioned
            return None
    return a[1:]                                                 # (L-D.6)


def fixed_lpc(a):
    """Time-invariant linear predictor with coefficients a (lag 1 first).
    The coefficients are copied, so changing the caller's array afterwards
    does not change the predictor. Refused: an empty vector, anything that is
    not one-dimensional, and NaN or infinite values."""
    a = np.array(a, dtype=np.float64)                            # np.array copies; np.asarray would share
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"fixed_lpc: need a one-dimensional, non-empty coefficient vector, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"fixed_lpc: coefficients must be finite, got {a}")

    def predictor(state, xr, n, deq):
        return float(np.dot(a, _past(xr, n, len(a)))), state       # Ch5 p. 112: xe(n) = sum_k a_k xr(n-k)
    return predictor


def backward_lpc(order, frame, window, wncf):
    """Backward block-adaptive LPC (G.728 Sec. 2: "The predictor coefficients
    are updated through LPC analysis of previously quantized speech").

    Every `frame` samples the coefficients are refit on the last `window`
    RECONSTRUCTED samples: Hamming window, autocorrelation, white noise
    correction by the factor `wncf`, Levinson-Durbin. If the refit is skipped
    or aborted, the previous coefficients stay in use. The coefficients start
    at zero, so the prediction is zero until the first successful refit.

    Not taken from G.728: its window shape (hybrid; a Hamming window is used
    here), its order and update period (settings here), its 2-vector update
    delay (a real-time measure), its bandwidth expansion (Eq. 3-6, stated
    purpose: robustness to channel errors), and the block 50 line that also
    skips the refit when the highest-lag autocorrelation is exactly zero
    (printed with the comment "Skip if zero" and no further explanation).

    wncf has no default. Values in the references: 257/256 (G.728 Eq. 3-1i),
    1.0001 (Kabal Sec. 2.2.1); 1 means no correction.
    Refused: order < 1, frame < 1, window < order + 1 (lag `order` needs at
    least order + 1 samples), wncf < 1 or not finite."""
    if order < 1:
        raise ValueError(f"backward_lpc: order must be at least 1, got {order}")
    if frame < 1:
        raise ValueError(f"backward_lpc: frame must be at least 1, got {frame}")
    if window < order + 1:
        raise ValueError(f"backward_lpc: window must be at least order + 1 = {order + 1}, got {window}")
    if not (np.isfinite(wncf) and wncf >= 1):
        raise ValueError(f"backward_lpc: wncf must be finite and at least 1, got {wncf}")
    taper = np.hamming(window)                                   # Makhoul p. 569

    def predictor(state, xr, n, deq):
        a = np.zeros(order) if state is None else state          # G.728 Table 2: coefficients start at 1,0,0,... (all a_i = 0)
        if n % frame == 0:                                       # G.728 Sec. 3.7: refit once per adaptation cycle,
            seg = np.zeros(window)                               #   on samples up to the end of the previous cycle
            m = min(n, window)
            seg[window - m:] = xr[n - m:n]                       # G.728 Table 2: signal buffer starts at 0,0,...,0
            w = seg * taper                                      # Makhoul Eq. (16)
            r = np.array([np.dot(w[:window - k], w[k:]) for k in range(order + 1)])   # Makhoul Eq. (17)
            r[0] = r[0] * wncf                                   # G.728 Eq. (3-1i); derivation: Kabal Eqs. (14)-(18)
            new = levinson(r, order)                             # Oppenheim & Schafer Fig. 11.17
            if new is not None:                                  # G.728 block 50, LABEL: on skip or abort,
                a = new                                          #   keep the previous cycle's coefficients
        return float(np.dot(a, _past(xr, n, order))), a          # Ch5 p. 112: xe(n) = sum_k a_k xr(n-k)
    return predictor
