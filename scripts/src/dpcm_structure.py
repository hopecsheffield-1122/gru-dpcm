"""DPCM structure: encoder and decoder (rebuild, Nov 23 2026).

Structure: Ch5 Fig. 5.3 of Ogunfunmi & Narasimha, Principles of Speech Coding.

  ENCODER  encode():  d(n) = x(n) - xe(n);  I(n) = Q[d(n)]            -> channel
                      local Q^-1: dq(n);  xr(n) = xe(n) + dq(n);  predictor
  DECODER  decode():  dq(n) = Q^-1[I(n)];  xr(n) = xe(n) + dq(n);     predictor

The only thing that crosses from encoder to decoder is the code I(n).
  - Quantizer (Q) never produces dq. Dequantizer (Q^-1) never sees d.
  - encode() and decode() share no objects. Each builds its own Dequantizer
    and its own predictor instance from the same specification.
  - The predictor is a function that both call:
        xe, state = predictor(state, xr, n, deq)
    state  the predictor's memory (None at n = 0); owned by the caller
    xr     reconstructed samples; only xr[:n] is valid
    deq    the caller's Dequantizer: quantizer name, bits and the step that
           will be used for sample n. All of it is derived from past codes.
    A predictor may use nothing else, so the decoder can always run it.
    Predictors are in their own files: lpc_predictor.py, gru_predictor.py.

Q (Quantizer) and Q^-1 (Dequantizer) are in this file and are the same for every
quantizer. The laws they apply (mu-law, A-law, uniform, Jayant) are in
quantizers.py. Each Quantizer and each Dequantizer keeps its own step, updated
from the code only (Ch4 Fig. 4.15).
Note: Ch4 Eq. 4.93 writes Q[.] for the DECODER transfer function; here Q is
the coder and Q^-1 the decoder, as in the system diagram.

Code file (.npz): 'codes' = uint8, one code per sample, value 0 .. 2^bits - 1;
'header' = JSON with the quantizer and predictor specification and fs. The
decoder reads this file and nothing else.

Changed 2026-11-28 (Hope's go, 11:27): the GRU predictor specification may
hold "norm_ceiling", the upper limit of the level of a gain-normalized model
(gru_predictor.py; value and sources in codec_settings.GRU_NORM).
make_predictor passes it on, so it is in the code-file header and decode()
applies the encoder's ceiling from the code file alone. gru_predictor refuses
a normalized model without it, and refuses it for any other model. On the
command line it is --norm-ceiling. Nothing else in this file is changed.

Commands (from the repo root):
  python3 scripts/src/dpcm_structure.py encode data/wav8k/dev-clean/84/121123/84-121123-0000.wav results/codec/84-121123-0000_jayant4_backward.npz --quantizer jayant --bits 4 --multipliers 0.9 0.9 0.9 0.9 1.2 1.6 2.0 2.4 --predictor backward --order 10 --frame 160 --window 240 --wncf 1.00390625
  python3 scripts/src/dpcm_structure.py decode results/codec/84-121123-0000_jayant4_backward.npz results/codec/84-121123-0000_jayant4_backward.wav
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent))   # quantizers.py and the predictor files sit next to this one
from quantizers import Law, QUANTIZERS  # noqa: E402


# ====================================================================== Q and Q^-1
class Quantizer:
    """Q: difference sample d(n) -> code I(n) in 0 .. 2^bits - 1.
    Compress with the law, then pick the uniform midrise level index. Never produces dq."""
    def __init__(self, quantizer, bits, qparam):
        self.law = Law(quantizer, bits, qparam)
        self.step = self.law.first_step

    def quantize(self, d):
        half = self.law.half
        k = int(min(max(np.floor(self.law.compress(d) / self.step), -half), half - 1))
        self.step = self.law.next_step(self.step, k)
        return k + half


class Dequantizer:
    """Q^-1: code I(n) -> quantized difference dq(n). Uniform midrise output level,
    then expand with the law. Never sees d. Read .step before dequantize() to get
    the step used for the coming sample."""
    def __init__(self, quantizer, bits, qparam):
        self.law = Law(quantizer, bits, qparam)
        self.name, self.bits = quantizer, bits
        self.step = self.law.first_step

    def dequantize(self, code):
        half = self.law.half
        k = int(code) - half
        if not -half <= k < half:
            raise ValueError(f"code {code} out of range for {self.bits} bits")
        dq = self.law.expand((k + 0.5) * self.step)
        self.step = self.law.next_step(self.step, k)
        return dq


# ====================================================================== predictor lookup
def make_predictor(spec):
    """One predictor instance from its specification. encode() and decode()
    each call this, so they hold separate instances of the same predictor.
    The predictors themselves live in lpc_predictor.py and gru_predictor.py."""
    kind = spec["kind"]
    if kind == "backward":
        from lpc_predictor import backward_lpc
        return backward_lpc(spec["order"], spec["frame"], spec["window"], spec["wncf"])
    if kind == "fixed":
        from lpc_predictor import fixed_lpc
        return fixed_lpc(np.load(spec["coefs"])[spec["key"]])
    if kind == "gru":
        from gru_predictor import gru_predictor
        return gru_predictor(spec["model"], spec.get("norm_ceiling"))   # norm_ceiling: gain-normalized models only (file header)
    raise ValueError(f"unknown predictor {kind}")


# ====================================================================== encoder
def encode(x, quantizer, bits, qparam, predictor_spec, trace=None):
    """x: float samples in [-1, 1]. Returns the codes I(n), uint8.
    qparam: overload level V (mulaw, alaw, uniform) or the multiplier table
    (jayant); see quantizers.py.
    trace: pass a dict to also get the encoder's internal xe, d and local xr
    for measurement (prediction gain etc.). It is not transmitted."""
    quant = Quantizer(quantizer, bits, qparam)                       # Q
    deq = Dequantizer(quantizer, bits, qparam)                   # the encoder's local Q^-1
    predictor = make_predictor(predictor_spec)
    n_samp = len(x)
    codes = np.empty(n_samp, dtype=np.uint8)
    xr, xe_all, d_all, steps = (np.zeros(n_samp) for _ in range(4))
    state = None
    for n in range(n_samp):
        xe, state = predictor(state, xr, n, deq)                 # signal estimate
        d = x[n] - xe                                            # difference signal
        steps[n] = deq.step
        codes[n] = quant.quantize(d)                               # I(n) -> channel
        xr[n] = xe + deq.dequantize(codes[n])                        # local reconstruction
        xe_all[n], d_all[n] = xe, d
    if trace is not None:
        trace.update(xe=xe_all, d=d_all, xr_local=xr, step=steps)
    return codes


# ====================================================================== decoder
def decode(codes, quantizer, bits, qparam, predictor_spec):
    """codes: I(n) from encode(). Returns the reconstructed signal xr(n)."""
    deq = Dequantizer(quantizer, bits, qparam)                   # Q^-1
    predictor = make_predictor(predictor_spec)
    xr = np.zeros(len(codes))
    state = None
    for n in range(len(codes)):
        xe, state = predictor(state, xr, n, deq)
        xr[n] = xe + deq.dequantize(codes[n])
    return xr


# ====================================================================== files
def write_codes(path, codes, header):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, codes=codes, header=np.array(json.dumps(header)))


def read_codes(path):
    f = np.load(path)
    return f["codes"], json.loads(str(f["header"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("wav")
    e.add_argument("out", help="code file (.npz)")
    e.add_argument("--quantizer", choices=QUANTIZERS, required=True)
    e.add_argument("--bits", type=int, required=True)
    e.add_argument("--qparam", type=float, help="mulaw, alaw, uniform: overload level V")
    e.add_argument("--multipliers", type=float, nargs="+",
                   help="jayant: multiplier table, one value per level magnitude, innermost first")
    e.add_argument("--predictor", choices=["backward", "fixed", "gru"], required=True)
    e.add_argument("--order", type=int, help="backward")
    e.add_argument("--frame", type=int, help="backward: samples between refits")
    e.add_argument("--window", type=int, help="backward: analysis window, samples")
    e.add_argument("--wncf", type=float, help="backward: white noise correction factor on r[0] (1 = none)")
    e.add_argument("--coefs", help="fixed: npz of coefficient vectors")
    e.add_argument("--key", help="fixed: key in --coefs")
    e.add_argument("--model", help="gru: checkpoint (.pt)")
    e.add_argument("--norm-ceiling", type=float,
                   help="gru, gain-normalized checkpoint only: upper limit of the level (codec_settings.GRU_NORM)")
    d = sub.add_parser("decode")
    d.add_argument("codes", help="code file (.npz) from encode")
    d.add_argument("wav", help="decoded output")
    args = ap.parse_args()

    if args.cmd == "encode":
        need = {"backward": ("order", "frame", "window", "wncf"), "fixed": ("coefs", "key"), "gru": ("model",)}[args.predictor]
        missing = [k for k in need if getattr(args, k) is None]
        if missing:
            ap.error(f"--predictor {args.predictor} needs " + ", ".join("--" + k for k in missing))
        spec = {"kind": args.predictor, **{k: getattr(args, k) for k in need}}
        if args.norm_ceiling is not None:
            if args.predictor != "gru":
                ap.error("--norm-ceiling is for --predictor gru only")
            spec["norm_ceiling"] = args.norm_ceiling               # written to the header with the rest of the specification
        fs, x = wavfile.read(args.wav)
        if x.dtype != np.int16 or x.ndim != 1:
            ap.error(f"{args.wav}: expected 16-bit mono")
        if args.quantizer == "jayant":
            if args.multipliers is None or args.qparam is not None:
                ap.error("--quantizer jayant takes --multipliers, not --qparam")
            qparam = args.multipliers
        else:
            if args.qparam is None or args.multipliers is not None:
                ap.error(f"--quantizer {args.quantizer} takes --qparam, not --multipliers")
            qparam = args.qparam
        codes = encode(x.astype(np.float64) / 32768.0, args.quantizer, args.bits, qparam, spec)
        write_codes(args.out, codes, {"fs": int(fs), "quantizer": args.quantizer, "bits": args.bits,
                                      "qparam": qparam, "predictor": spec})
        print(f"{len(codes)} codes, {args.bits} bits each = {args.bits * fs / 1000:g} kbit/s -> {args.out}")
    else:
        codes, h = read_codes(args.codes)
        xr = decode(codes, h["quantizer"], h["bits"], h["qparam"], h["predictor"])
        Path(args.wav).parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(args.wav, h["fs"], np.clip(np.round(xr * 32768), -32768, 32767).astype(np.int16))
        print(f"decoded {len(xr)} samples -> {args.wav}")


if __name__ == "__main__":
    main()
