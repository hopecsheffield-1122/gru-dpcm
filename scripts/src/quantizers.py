"""Quantizer laws for the Quantizer (Q) and Dequantizer (Q^-1) in dpcm_structure.py: mu-law, A-law,
uniform, Jayant.

The Q and Q^-1 blocks themselves are in dpcm_structure.py. They are the same
for every law: a uniform midrise quantizer and dequantizer working in the law's
compressed domain (Ch4 Fig. 4.6c, which labels them: compressor -> uniform coder -> uniform
decoder -> expandor), with a step that may adapt from the code (Fig. 4.15).
This file supplies what differs from law to law:

  compress(d)        the compressor F(.)        used by Q
  expand(y)          the expandor F^-1(.)       used by Q^-1
  first_step         the step before any code has been sent
  next_step(step, k) the step after code index k (constant unless jayant)

  mulaw    qparam = overload level V.  F = Ch4 Eq. 4.33, mu = 255.
  alaw     qparam = overload level V.  F = Ch4 Eq. 4.40, A = 87.6.
  uniform  qparam = overload level V.  F = identity, clipped at +-V (Ch4 Sec. 4.6).
           Uniform midrise, Sayood Fig. 9.8. Step = 2V / 2^bits; V is chosen
           by a dev-clean sweep (codec_settings.py), NOT from Sayood Eq. 9.19.
  laplacian_optimal_step()  Sayood Eq. 9.18 and 9.19, Table 9.3. Used only by
           multipliers_eq494() for the Jayant tables, not by the uniform law.
  jayant   qparam = the multiplier table M, one value per level magnitude,
           innermost level first (2^(bits-1) values).  F = identity; the
           step is adapted from the code:
           step(n) = M[|I(n-1)|] step(n-1) (Sayood Eq. 9.21; Ch4 Eq. 4.95),
           kept between a minimum and a maximum step.
           The table is an input, not computed here. Three ways to get one
           are in this file: JAYANT_1973_DPCM (published values),
           multipliers_eq494() (Ch4 Eq. 4.94) and multipliers_from_exponents()
           (Sayood Eq. 9.24), with stability_product() (Sayood Eq. 9.23) to
           check any table against a set of interval probabilities.

References:
  Ch4     Ogunfunmi & Narasimha, Principles of Speech Coding (CRC, 2010),
          Chapter 4, "Waveform Coding and Quantization".
  Sayood  K. Sayood, Introduction to Data Compression, 3rd ed. (Morgan
          Kaufmann), Chapter 9, "Scalar Quantization": Sec. 9.4, pp. 233-244
          (uniform quantizer), and Sec. 9.5.2, pp. 246-253 (Jayant quantizer).
  Jayant  N. S. Jayant, "Adaptive Quantization With a One-Word Memory",
          Bell System Technical Journal 52(7), Sept. 1973, pp. 1119-1144.
"""
from functools import lru_cache

import numpy as np
from scipy import integrate, optimize

MU = 255.0
A_LAW = 87.6
LSB = 2.0 ** -15          # one int16 step on the [-1, 1] scale
QUANTIZERS = ("mulaw", "alaw", "uniform", "jayant")


# ---------------------------------------------------------------------- mu-law
def mulaw_compress(d, v):
    """Ch4 Eq. 4.33, odd-symmetric, input clipped to +-v."""
    a = min(abs(d), v)
    y = v * np.log1p(MU * a / v) / np.log1p(MU)
    return y if d >= 0 else -y


def mulaw_expand(y, v):
    """Inverse of Eq. 4.33."""
    mag = (v / MU) * np.expm1(abs(y) * np.log1p(MU) / v)
    return mag if y >= 0 else -mag


# ---------------------------------------------------------------------- A-law
def alaw_compress(d, v):
    """Ch4 Eq. 4.40 (linear below v/A, logarithmic above), odd-symmetric,
    input clipped to +-v."""
    c = 1 + np.log(A_LAW)
    a = min(abs(d), v)
    y = A_LAW * a / c if a <= v / A_LAW else v * (1 + np.log(A_LAW * a / v)) / c
    return y if d >= 0 else -y


def alaw_expand(y, v):
    """Inverse of Eq. 4.40."""
    c = 1 + np.log(A_LAW)
    b = abs(y)
    mag = b * c / A_LAW if b <= v / c else (v / A_LAW) * np.exp(b * c / v - 1)
    return mag if y >= 0 else -mag


# ---------------------------------------------------------------------- uniform
def uniform_compress(d, v):
    """No companding; input clipped to the overload level +-v."""
    return min(max(d, -v), v)


# ---------------------------------------------------------------------- optimal step, Jayant
@lru_cache(maxsize=None)
def laplacian_optimal_step(bits):
    """Step, in units of sigma, of the uniform MIDRISE quantizer with
    M = 2^bits levels that minimizes granular plus overload MSE for a
    unit-variance Laplacian, f(x) = exp(-sqrt(2)|x|) / sqrt(2).

    Reference: K. Sayood, Introduction to Data Compression, 3rd ed., Sec. 9.4,
    "Uniform Quantization of Nonuniform Sources", pp. 238-240. Notation below
    is Sayood's (M = number of levels, D = step size Delta).

    Layout (Sayood Fig. 9.8): decision boundaries at integer multiples of D;
    the interval [(i-1)D, iD) is represented by (2i-1)D/2; everything beyond
    (M/2 - 1)D goes to the outermost level (M-1)D/2. No zero output level.

    Sayood Eq. 9.18, the msqe as a function of D (first term granular noise,
    second term overload noise):
      msqe = 2 sum_{i=1}^{M/2-1} int_{(i-1)D}^{iD} (x - (2i-1)D/2)^2 f(x) dx
             + 2 int_{(M/2-1)D}^{inf} (x - (M-1)D/2)^2 f(x) dx
    Sayood Eq. 9.19, its derivative set to zero:
      - sum_{i=1}^{M/2-1} (2i-1) int_{(i-1)D}^{iD} (x - (2i-1)D/2) f(x) dx
        - (M-1) int_{(M/2-1)D}^{inf} (x - (M-1)D/2) f(x) dx = 0
    This function minimizes Eq. 9.18 numerically instead of solving Eq. 9.19;
    the result satisfies Eq. 9.19 to about 1e-7.

    Against Sayood Table 9.3 (Laplacian column, from Paez & Glisson 1972):
      M        2       4       8       16      32
      table    1.414   1.0873  0.7309  0.4609  0.2799
      here     1.4142  1.0874  0.7309  0.4610  0.2800
    The table's Laplacian SNR column (3.00, 7.05, 11.39, 15.84, 20.46 dB) is
    lower than Eq. 9.18 evaluated at those steps (3.01, 7.07, 11.44, 15.96,
    20.60 dB); the Gaussian column agrees to 0.02 dB. Unexplained.

    This is NOT Ch4 Problem 4.16 of Ogunfunmi & Narasimha: that exercise is
    the midtread, odd-number-of-levels version and is not solved in the book.
    For M = 2, Eq. 9.19 reduces to D/2 = E|x|, which is Ch5 Eq. 5.43."""
    levels = 2 ** bits
    p = lambda x: np.exp(-np.sqrt(2) * x) / np.sqrt(2)

    def mse(step):
        total = 0.0
        for k in range(levels // 2):
            lo, y = k * step, (k + 0.5) * step
            hi = (k + 1) * step if k < levels // 2 - 1 else np.inf
            total += integrate.quad(lambda x: (x - y) ** 2 * p(x), lo, hi)[0]
        return 2 * total
    return optimize.minimize_scalar(mse, bounds=(0.01, 3.0), method="bounded").x


# Jayant (1973), Table VIII, DPCM column for speech: multipliers by level
# magnitude, innermost first, for 2-5 bits. COPIED FROM AN AUTOMATED TEXT
# EXTRACTION of the paper, not from the printed page: check before use.
JAYANT_1973_DPCM = {
    2: (0.8, 1.6),
    3: (0.9, 0.9, 1.25, 1.75),
    4: (0.9, 0.9, 0.9, 0.9, 1.2, 1.6, 2.0, 2.4),
    5: (0.9, 0.9, 0.9, 0.9, 0.95, 0.95, 0.95, 0.95, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3),
}


def multipliers_eq494(bits, alpha):
    """Multiplier table from Ch4 Eq. 4.94: M = sqrt(alpha + (1 - alpha) Q^2),
    Q = output level in units of sigma = (|I| + 1/2) s, with
    s = laplacian_optimal_step(bits). alpha must be in [0, 1]."""
    if not 0.0 <= alpha <= 1.0:                                   # also refuses NaN
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    q = (np.arange(2 ** bits // 2) + 0.5) * laplacian_optimal_step(bits)
    return tuple(float(v) for v in np.sqrt(alpha + (1 - alpha) * q ** 2))


def multipliers_from_exponents(gamma, exponents):
    """Multiplier table of Sayood's form, Eq. 9.24: M_k = gamma^(l_k), with
    gamma > 1 and one integer exponent l_k per level magnitude, innermost
    first."""
    if not gamma > 1.0:
        raise ValueError(f"gamma must be greater than 1, got {gamma}")
    if any(int(l) != l for l in exponents):
        raise ValueError(f"exponents must be integers, got {exponents}")
    return tuple(float(gamma) ** int(l) for l in exponents)


def stability_product(multipliers, probabilities):
    """Sayood Eq. 9.23: the product over levels of M_k^(P_k), where P_k is the
    probability that the input falls in level magnitude k. Equal to 1 when the
    expansions and contractions balance for those probabilities; below 1 the
    step shrinks on average, above 1 it grows."""
    m, p = np.asarray(multipliers, dtype=float), np.asarray(probabilities, dtype=float)
    if m.shape != p.shape:
        raise ValueError(f"{len(m)} multipliers but {len(p)} probabilities")
    if abs(p.sum() - 1.0) > 1e-9:
        raise ValueError(f"probabilities sum to {p.sum()}, not 1")
    return float(np.exp(np.sum(p * np.log(m))))


# ---------------------------------------------------------------------- one law, ready for Q and Q^-1
class Law:
    """What Q and Q^-1 need from one quantizer law. Holds no state: the
    current step belongs to the Quantizer or Dequantizer that uses the law."""
    def __init__(self, name, bits, qparam):
        if name not in QUANTIZERS:
            raise ValueError(f"unknown quantizer {name}")
        self.name, self.bits, self.qparam = name, bits, qparam
        self.levels, self.half = 2 ** bits, 2 ** bits // 2
        if name == "jayant":
            mult = np.atleast_1d(np.asarray(qparam, dtype=float))
            if mult.shape != (self.half,):
                raise ValueError(f"jayant, {bits} bits: need {self.half} multipliers (one per level "
                                 f"magnitude, innermost first), got {mult.size}")
            if not np.all((mult > 0) & np.isfinite(mult)):
                raise ValueError(f"jayant: multipliers must be positive and finite, got {qparam}")
            if not mult[0] < 1.0 < mult[-1]:                      # Sayood p. 247: inner below one, outer above one
                raise ValueError("jayant: the innermost multiplier must be below 1 and the outermost above 1, "
                                 f"or the step cannot both shrink and grow; got {qparam}")
            self.mult = mult
            self.step_min, self.step_max = LSB, 1.0 / self.half   # 1 LSB .. overload level at full scale
            self.first_step = self.step_min
        else:
            if not 0.0 < qparam < np.inf:                         # also refuses NaN
                raise ValueError(f"{name}: overload level V must be positive and finite, got {qparam}")
            self.first_step = 2 * qparam / self.levels            # 2V / 2^bits, in the compressed domain

    def compress(self, d):
        if self.name == "mulaw":
            return mulaw_compress(d, self.qparam)
        if self.name == "alaw":
            return alaw_compress(d, self.qparam)
        if self.name == "uniform":
            return uniform_compress(d, self.qparam)
        return d                                                  # jayant

    def expand(self, y):
        if self.name == "mulaw":
            return mulaw_expand(y, self.qparam)
        if self.name == "alaw":
            return alaw_expand(y, self.qparam)
        return y                                                  # uniform, jayant

    def next_step(self, step, k):
        """Step for the next sample, given this sample's signed level index
        k (-half .. half-1). Uses the code only. Jayant: Sayood Eq. 9.21,
        with the minimum and maximum step Sayood calls for (p. 250)."""
        if self.name != "jayant":
            return step
        mag = k if k >= 0 else -k - 1
        return min(max(step * self.mult[mag], self.step_min), self.step_max)
