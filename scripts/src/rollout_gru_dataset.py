"""GRU training data from a GRU coder: the "rollout" of an iterative round.

Written 2026-11-28 (Hope's go, 12:42; design: handoff_2026-11-28, section 5b).
make_gru_dataset.py makes the dirty history with a coder whose predictor is
linear (fixed LPC). This script makes it with a coder whose predictor is a
trained GRU, the "seed" model (--model), so that a second GRU can be trained
on the reconstruction a GRU coder produces. It writes the layout
make_gru_dataset.py writes, so train_gru.py reads it the same way.

Why a second coder: dpcm_structure.encode with gru_predictor.gru_predictor
codes one sample of one file at a time on a CPU core; for train-clean-100
that is about 73 h on 20 cores (handoff 5a; wall clock time; an estimate, not
measured). Here many files are coded side by side on the GPU, one sample
step per call. dpcm_structure.py stays the coder for EVERY evaluation; this
file is used to make training history and for nothing else.

What one step does, for a batch of files with ONE (quantizer, bits) setting
(the same lines as dpcm_structure.encode with gru_predictor.gru_predictor,
for all files of the batch at once; float64 throughout, as there):
    cond   = conditioning of this setting and of the step used for sample n
    xe, state = model(xr(n-1), cond, state)       the seed model's own forward,
                                                  one sample; eval mode
    d      = x(n) - xe
    k      = clip( floor( compress(d) / step ), -half, half - 1 )         Q
    dq     = expand( (k + 0.5) * step )                                   Q^-1
    xr(n)  = xe + dq
    step   = next_step(step, k)                   jayant only
compress, expand and next_step are the laws of quantizers.py written for
tensors (functions compress(), expand() and the jayant lines in make_step()).
Every constant comes from quantizers.py and a quantizers.Law object (mu, A,
the number of levels, the first step, the Jayant table and step limits);
none is typed here. Two places where a tensor version can silently differ
from the scalar code are written to match it:
  - alaw: torch.where computes both branches for every element, so the
    logarithm also sees a = 0. Its argument is held at or above v / A; on the
    elements that use the logarithm branch this changes nothing.
  - the sign at d = 0: the scalar code takes d >= 0 as positive. So does
    torch.where(d >= 0, y, -y) here.
The level of a gain-normalized seed model is inside its forward; for the
record (g_max) it is recomputed with gru_predictor.norm_level_step.
Files are sorted by length and grouped (--batch-files), longest first, so
little of a batch is padding. A file shorter than the longest of its group
keeps being "coded" on zeros after its end; those samples are thrown away.
With --compile yes the step is compiled by torch.compile, once per law.

NOT the same numbers as dpcm_structure.py, by design. The arithmetic is the
same, but a GPU and a batch do not round every operation like a CPU core
does one file, and one sample within rounding distance of a decision
boundary gets another code, after which two runs of a feedback loop go
separate ways. What can be expected (the pass criterion Hope set,
2026-11-28 11:00): agreement per step and on short stretches; statistical
agreement (SNR, energies) on whole files; and, on files where the coder is
stable, the CPU decode() of this coder's codes equal to this coder's own
reconstruction to a tight tolerance. batched_encode(keep_codes=True) returns
the codes for that. None of this was tested by the chat that wrote the file.

Output, under --out-dir (must not exist or must be empty; a run is not
continued, start again in a new folder):
  <same relative path as the wav>.npz, one per wav:
    x                        the clean signal, int16 / 32768, float32 (exact)
    xr_<quantizer>_<bits>    the dirty history, float32
    step_<quantizer>_<bits>  float64. jayant: the step used for each sample.
                             mulaw, alaw, uniform: one value
    meta                     JSON: source wav, fs, the predictor
                             specification, and per setting qparam, SNR,
                             smallest and largest step, largest level
    Why two types (Hope, 2026-11-28 10:55): train_gru.load_file converts x
    and xr to float32 when it reads them, so training gets the same numbers
    as from float64 files; log2 of the step is taken before that conversion,
    so the step stays float64.
    Alignment: as in make_gru_dataset.py (target x[n], history xr[:n],
    conditioning from step[n]).
  _files.csv   one row per (file, quantizer, bits), written when the file's
               .npz is on disk; the columns of make_gru_dataset.py plus g_max
  _run.json    command; under "settings" the keys train_gru.py checks:
                 files          the wav paths, in draw order
                 predictor      {"kind": "gru", "model": <seed checkpoint>,
                                "norm_ceiling": <ceiling>}: the specification
                                dpcm_structure.make_predictor takes
                 coefs_sha256   SHA-256 of the seed checkpoint (for the fixed
                                predictor this entry is the hash of the
                                coefficient file: the predictor's weights)
                 settings       [quantizer, bits, qparam] per setting
                 dtype          "float32 (x, xr), float64 (step)"
                 source_sha256  of this file, gru_predictor.py, quantizers.py
                                and codec_settings.py
               and the seed checkpoint's record, the ceiling, the batch size,
               device, whether the step was compiled, versions, start and end
               time, why the run ended, fs, and per setting the pooled SNR,
               files below 0 dB and the largest level.
The run ends with an error if any reconstruction holds a value that is not a
finite number.

Settings: V or the Jayant table of every (quantizer, bits) is
codec_settings.quantizer_param("gru", ...), and the ceiling of a
gain-normalized seed model is codec_settings.GRU_NORM. The seed checkpoint
must have been trained on every setting asked for. Which files: as
make_gru_dataset.py (--all-files, or --n-files with --seed: the first N of
the seeded permutation). Any path containing "test-clean" is refused.

Memory: the arrays of a group are held in RAM until they are written, and
the GPU codes the next group meanwhile, so two groups can be in RAM at once.
The script estimates that from the longest group and refuses to start if it
is more than RAM_FRACTION of the available memory; use a smaller
--batch-files then. The batch sizes the reviewer timed were 2,048 and 4,096
files; its later note suggests 1,024 to 2,048 (handoff 5b).

Run in the chat that wrote it only on a few made-up files on a CPU, without
torch.compile on a GPU. That is not a test, and no speed was measured.

Commands (from ~/speech_final; the folder names are suggestions). A trial on
100 files first, then both sets the training needs:
  python3 scripts/src/rollout_gru_dataset.py --data-dir data/wav8k/dev-clean --n-files 100 --seed 0 --out-dir data/gru_dataset/check_rollout_dev_100 --model results/gru/stateful_clean_h48_norm_a099/best.pt --quantizer mulaw alaw uniform jayant --bits 2 3 4 5 --batch-files 100 --device cuda --compile yes --jobs 8
  python3 scripts/src/rollout_gru_dataset.py --data-dir data/wav8k/dev-clean --all-files --out-dir data/gru_dataset/dev-clean_rollout_clean_norm --model results/gru/stateful_clean_h48_norm_a099/best.pt --quantizer mulaw alaw uniform jayant --bits 2 3 4 5 --batch-files 1024 --device cuda --compile yes --jobs 8
  python3 scripts/src/rollout_gru_dataset.py --data-dir data/wav8k/train-clean-100 --all-files --out-dir data/gru_dataset/train-clean-100_rollout_clean_norm --model results/gru/stateful_clean_h48_norm_a099/best.pt --quantizer mulaw alaw uniform jayant --bits 2 3 4 5 --batch-files 1024 --device cuda --compile yes --jobs 8
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import wave
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

import codec_settings as cs
import gru_predictor as gp
import quantizers as q

SOURCES = ("rollout_gru_dataset.py", "gru_predictor.py", "quantizers.py", "codec_settings.py")
ROW_FIELDS = ("file", "out", "n_samples", "fs", "quantizer", "bits", "qparam",
              "signal_energy", "error_energy", "snr_db", "step_min", "step_max", "g_max")   # make_gru_dataset.py's columns, then g_max
REFUSED = "test-clean"                                           # handoff rule: test-clean is for the final evaluation only
DTYPE_TEXT = "float32 (x, xr), float64 (step)"
STORE_EVERY = 512                                                # steps collected before they are copied into the result arrays; speed only
RAM_FRACTION = 0.8                                               # the run is refused if two groups need more than this share of the available memory. A choice of this script


def db(num, den):
    """10 log10(num/den); inf when den is 0 and num is not, nan when both are 0."""
    if den == 0:
        return float("nan") if num == 0 else float("inf")
    return float(10.0 * np.log10(num / den))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def memory_available():
    """Bytes the system reports as available (MemAvailable in /proc/meminfo), or None if that cannot be read."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


# ====================================================================== the laws, for tensors
def compress(name, d, v):
    """quantizers.Law.compress for a tensor d; v: the overload level V as a
    tensor (not used by jayant). Each line is the scalar line of quantizers.py."""
    if name == "mulaw":                                          # quantizers.mulaw_compress, Ch4 Eq. 4.33
        a = torch.minimum(d.abs(), v)
        y = v * torch.log1p(q.MU * a / v) / np.log1p(q.MU)
        return torch.where(d >= 0, y, -y)                        # d = 0 counts as positive, as in the scalar code
    if name == "alaw":                                           # quantizers.alaw_compress, Ch4 Eq. 4.40
        c = 1 + np.log(q.A_LAW)
        a = torch.minimum(d.abs(), v)
        in_log = torch.maximum(a, v / q.A_LAW)                   # torch.where computes both branches: keep the logarithm's argument at or above 1.
                                                                 # Elements that use the logarithm branch have a > v / A, so they are unchanged
        y = torch.where(a <= v / q.A_LAW, q.A_LAW * a / c, v * (1 + torch.log(q.A_LAW * in_log / v)) / c)
        return torch.where(d >= 0, y, -y)
    if name == "uniform":                                        # quantizers.uniform_compress
        return torch.minimum(torch.maximum(d, -v), v)
    return d                                                     # jayant


def expand(name, y, v):
    """quantizers.Law.expand for a tensor y."""
    if name == "mulaw":                                          # quantizers.mulaw_expand
        mag = (v / q.MU) * torch.expm1(y.abs() * np.log1p(q.MU) / v)
        return torch.where(y >= 0, mag, -mag)
    if name == "alaw":                                           # quantizers.alaw_expand
        c = 1 + np.log(q.A_LAW)
        b = y.abs()
        mag = torch.where(b <= v / c, b * c / q.A_LAW, (v / q.A_LAW) * torch.exp(b * c / v - 1))
        return torch.where(y >= 0, mag, -mag)
    return y                                                     # uniform, jayant


def make_step(model, name, norm):
    """The function that codes one sample of every file of a batch with the
    law `name` (file header). norm: the model's {"alpha", "floor", "ceiling"}
    or None. The numbers that differ between bit depths (V, the level limits,
    the Jayant table) are tensor arguments, so one function, and one
    compilation, serves all bit depths of a law.
    step_fn(x_n, prev, state, step, cond, v, k_lo, k_hi, mult, step_min, step_max)
      x_n (B,) the sample to code; prev (B,) the previous reconstructed
      sample; state the model's state; step (B,) the step for this sample;
      cond (B, COND_DIM) the setting's conditioning (its step entry is used
      as it is for the fixed laws and replaced for jayant).
      Returns xr (B,), the new state, the step for the next sample, the
      signed level index k (B,) and the level g (B,)."""
    adaptive = name == "jayant"
    span = gp.LOG2_STEP_HI - gp.LOG2_STEP_LO

    def step_fn(x_n, prev, state, step, cond, v, k_lo, k_hi, mult, step_min, step_max):
        if adaptive:                                             # gru_predictor.conditioning of log2 of the step used for this sample
            cond = torch.cat([cond[:, :-1], ((torch.log2(step) - gp.LOG2_STEP_LO) / span).unsqueeze(-1)], dim=1)
        if norm is None:
            g = torch.ones_like(prev)
        else:                                                    # for the record only; the model computes the same level inside its forward
            _, g = gp.norm_level_step(state[:, -1], prev, norm["alpha"], norm["floor"], norm["ceiling"])
        pred, state = model(prev.unsqueeze(1), cond.unsqueeze(1), state)   # the model's own forward, one sample, as gru_predictor.gru_predictor calls it
        xe = pred[:, 0]
        d = x_n - xe                                             # difference signal
        k = torch.minimum(torch.maximum(torch.floor(compress(name, d, v) / step), k_lo), k_hi)   # Q: dpcm_structure.Quantizer.quantize
        xr = xe + expand(name, (k + 0.5) * step, v)              # Q^-1 and the local reconstruction: dpcm_structure.Dequantizer.dequantize
        if adaptive:                                             # quantizers.Law.next_step: Sayood Eq. 9.21 with the step limits
            mag = torch.where(k >= 0, k, -k - 1).long()
            step = torch.minimum(torch.maximum(step * mult[mag], step_min), step_max)
        return xr, state, step, k, g
    return step_fn


@torch.no_grad()
def batched_encode(model, config, x, quantizer, bits, qparam, step_fn, keep_codes=False):
    """Code every row of x with one setting.
    model: a stateful GRU from gru_predictor.load_checkpoint, in float64 and
    eval mode, on the device of x. x (B, T) float64, zeros after the end of
    the shorter files. step_fn: make_step(model, quantizer, norm), compiled
    or not.
    Returns a dict of tensors on the device of x:
      xr (B, T) float64; g (B, T) float32, the level (ones without gain
      normalization); step (B, T) float64 for jayant, else the one value as a
      float; codes (B, T) uint8 if keep_codes (the codes dpcm_structure
      would transmit: k + half)."""
    if x.dtype != torch.float64:
        raise ValueError("batched_encode works in float64, as dpcm_structure.py does")
    law = q.Law(quantizer, bits, qparam)                         # every constant of the law comes from here
    B, T = x.shape
    f64 = lambda val: torch.tensor(val, dtype=torch.float64, device=x.device)
    adaptive = quantizer == "jayant"
    v = f64(1.0 if adaptive else law.qparam)                     # jayant has no V; the value is not used
    k_lo, k_hi = f64(-law.half), f64(law.half - 1)
    mult = f64(law.mult) if adaptive else f64([1.0])
    step_min, step_max = (f64(law.step_min), f64(law.step_max)) if adaptive else (f64(0.0), f64(0.0))
    step = x.new_full((B,), law.first_step)
    cond = torch.from_numpy(gp.conditioning(quantizer, bits, np.log2(law.first_step))).to(x.device).expand(B, -1)   # numpy, as the CPU coder computes it
    hidden = config["hidden"]
    state = x.new_zeros(B, hidden + (1 if config.get("norm") else 0))
    if config.get("norm"):
        state[:, -1] = config["norm"]["floor"] ** 2              # the start of a signal, as NormStatefulGRU.forward with no state
    prev = x.new_zeros(B)                                        # zero before the first sample, as gru_predictor.gru_predictor
    out = {"xr": x.new_empty(B, T), "g": torch.empty(B, T, dtype=torch.float32, device=x.device)}
    if adaptive:
        out["step"] = x.new_empty(B, T)
    if keep_codes:
        out["codes"] = torch.empty(B, T, dtype=torch.uint8, device=x.device)
    buf = {name: [] for name in out}
    n0 = 0

    def store(n1):
        for name, items in buf.items():
            if items:
                out[name][:, n0:n1] = torch.stack(items, dim=1)
                items.clear()

    for n, x_n in enumerate(x.t().contiguous().unbind(0)):
        used = step
        xr, state, step, k, g = step_fn(x_n, prev, state, step, cond, v, k_lo, k_hi, mult, step_min, step_max)
        buf["xr"].append(xr)
        buf["g"].append(g)
        if adaptive:
            buf["step"].append(used)                             # the step used for sample n, read before the sample is coded
        if keep_codes:
            buf["codes"].append(k + law.half)
        prev = xr
        if (n + 1) % STORE_EVERY == 0:
            store(n + 1)
            n0 = n + 1
    store(T)
    if not adaptive:
        out["step"] = float(law.first_step)
    return out


# ====================================================================== files
def wav_length(path):
    with wave.open(path, "rb") as wf:
        return wf.getnframes()


def read_wav(path):
    fs, x16 = wavfile.read(path)
    if x16.dtype != np.int16 or x16.ndim != 1:
        raise ValueError(f"{path}: expected 16-bit mono")
    return int(fs), x16


def write_one(job):
    """One .npz, written under another name and then renamed, as make_gru_dataset.py does."""
    out_path, arrays = job
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.stem + ".part.npz")
    np.savez(part, **arrays)
    os.replace(part, out_path)


def summarize(rows, settings, n_files, ceiling):
    out = []
    for quantizer, bits, qparam in settings:
        rs = sorted((r for r in rows if r["quantizer"] == quantizer and int(r["bits"]) == bits), key=lambda r: r["file"])
        if not rs:
            continue
        sig = sum(float(r["signal_energy"]) for r in rs)
        err = sum(float(r["error_energy"]) for r in rs)
        snrs = [float(r["snr_db"]) for r in rs]
        gmax = [float(r["g_max"]) for r in rs]
        out.append({"quantizer": quantizer, "bits": bits, "qparam": qparam, "n_files": len(rs), "complete": len(rs) == n_files,
                    "pooled_snr_db": db(sig, err), "min_snr_db": min(snrs), "files_below_0_db": sum(s < 0 for s in snrs),
                    "step_min": min(float(r["step_min"]) for r in rs), "step_max": max(float(r["step_max"]) for r in rs),
                    "g_max": max(gmax), "files_at_ceiling": None if ceiling is None else sum(g >= ceiling for g in gmax)})
    return out


def main():
    ap = argparse.ArgumentParser(description="GRU training histories from a batched GRU coder on the GPU (the rollout).")
    ap.add_argument("--data-dir", required=True, help="directory searched recursively for .wav files")
    ap.add_argument("--all-files", action="store_true", help="use every wav found")
    ap.add_argument("--n-files", type=int, help="number of files: the first N of the seeded permutation")
    ap.add_argument("--seed", type=int, help="seed of the permutation; needed with --n-files")
    ap.add_argument("--out-dir", required=True, help="output directory; must not exist or must be empty")
    ap.add_argument("--model", required=True, help="the seed model: a stateful GRU checkpoint (best.pt from train_gru.py)")
    ap.add_argument("--quantizer", required=True, nargs="+", choices=q.QUANTIZERS)
    ap.add_argument("--bits", required=True, type=int, nargs="+", choices=cs.BITS)
    ap.add_argument("--batch-files", required=True, type=int, help="files coded side by side")
    ap.add_argument("--device", required=True, choices=("cpu", "cuda"))
    ap.add_argument("--compile", required=True, choices=("yes", "no"), help="compile the step with torch.compile")
    ap.add_argument("--jobs", required=True, type=int, help="threads for reading and writing files, and PyTorch threads on the cpu")
    args = ap.parse_args()

    if args.jobs < 1 or args.batch_files < 1:
        ap.error("--jobs and --batch-files must be at least 1")
    if len(set(args.quantizer)) != len(args.quantizer) or len(set(args.bits)) != len(args.bits):
        ap.error("--quantizer and --bits: each value once")
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    for pth in (args.data_dir, args.out_dir, args.model):
        if REFUSED in str(pth) or REFUSED in str(Path(pth).resolve()):
            ap.error(f"{pth}: {REFUSED} is for the final evaluation only")
    if not data_dir.is_dir():
        ap.error(f"--data-dir {args.data_dir}: not a directory")
    if out_dir.exists() and any(out_dir.iterdir()):
        ap.error(f"{out_dir} is not empty; a run is not continued or overwritten, use another --out-dir")
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda: PyTorch finds no CUDA device")
    if not Path(args.model).is_file():
        ap.error(f"--model {args.model}: file not found")

    found = sorted(str(p) for p in data_dir.rglob("*.wav"))
    if not found:
        ap.error(f"{args.data_dir}: no wav files found")
    if any(REFUSED in f or REFUSED in str(Path(f).resolve()) for f in found):
        ap.error(f"{args.data_dir} contains a path with {REFUSED}; that set is for the final evaluation only")
    if args.all_files:
        if args.n_files is not None or args.seed is not None:
            ap.error("--all-files takes every file; do not pass --n-files or --seed with it")
        files, draw = found, "every wav found, sorted by path"
    else:
        if args.n_files is None or args.seed is None:
            ap.error("give --all-files, or both --n-files and --seed")
        if not 1 <= args.n_files <= len(found):
            ap.error(f"{args.data_dir}: found {len(found)} wav files; --n-files must be between 1 and that")
        order = np.random.default_rng(args.seed).permutation(len(found))   # as make_gru_dataset.py: a prefix of one permutation
        files = [found[i] for i in order[:args.n_files]]
        draw = f"first {args.n_files} of numpy default_rng({args.seed}).permutation({len(found)}) over the sorted paths"

    # the seed model, its ceiling and the settings: codec_settings.py and the checkpoint, nowhere else
    try:
        spec = gp.coder_spec(args.model, cs.gru_norm()["ceiling"])
        model, config, info = gp.load_checkpoint(args.model, spec.get("norm_ceiling"))
    except ValueError as e:
        ap.error(str(e))
    if config["variant"] != "stateful":
        ap.error("the seed model must be a stateful GRU; this coder does not run the windowed model")
    norm = config.get("norm") or None
    trained = [tuple(s) for s in info["settings"]]
    settings = []
    for name in args.quantizer:
        for bits in args.bits:
            if (name, bits) not in trained:
                ap.error(f"--model {args.model} was not trained on {name} at {bits} bits")
            settings.append((name, bits, cs.quantizer_param("gru", name, bits)))
    n_jayant = sum(name == "jayant" for name, _, _ in settings)

    with ThreadPool(args.jobs) as tp:
        try:
            lengths = tp.map(wav_length, files)
        except (wave.Error, EOFError, OSError) as e:
            ap.error(f"a file cannot be read as a wav file ({e})")
    if min(lengths) == 0:
        ap.error(f"{files[int(np.argmin(lengths))]}: the file has no samples")
    by_length = sorted(range(len(files)), key=lambda i: -lengths[i])           # longest first
    groups = [by_length[i:i + args.batch_files] for i in range(0, len(by_length), args.batch_files)]
    first = groups[0]
    per_sample_ram = 4 + 4 * len(settings) + 8 * n_jayant                      # x, one xr per setting (float32), one step array per jayant setting (float64)
    ram_group = len(first) * lengths[first[0]] * per_sample_ram                # the longest group, held padded until it is written
    free = memory_available()
    gpu_bytes = len(first) * lengths[first[0]] * (8 + 8 + 8 + 4 + 8)           # x twice (the second laid out by sample), xr, g and the jayant step of one setting
    print(f"{len(files)} files in {len(groups)} group(s) of up to {args.batch_files}; longest file {lengths[first[0]]} samples\n"
          f"memory, longest group: about {ram_group / 2 ** 30:.1f} GiB of RAM (two groups can be held at once), "
          f"{'unknown' if free is None else format(free / 2 ** 30, '.1f')} GiB available; about {gpu_bytes / 2 ** 30:.1f} GiB on the device", flush=True)
    if free is not None and 2 * ram_group > RAM_FRACTION * free:
        ap.error(f"two groups need about {2 * ram_group / 2 ** 30:.1f} GiB, more than {RAM_FRACTION:g} of the available memory; use a smaller --batch-files")

    if args.device == "cpu":
        torch.set_num_threads(args.jobs)
    device = torch.device(args.device)
    model = model.double().eval().to(device)                     # float64 and the fixed zoneout line, as gru_predictor.gru_predictor
    steps = {}
    for name in dict.fromkeys(s[0] for s in settings):
        fn = make_step(model, name, norm)
        steps[name] = torch.compile(fn) if args.compile == "yes" else fn

    out_dir.mkdir(parents=True, exist_ok=True)
    run_json, files_csv = out_dir / "_run.json", out_dir / "_files.csv"
    src_dir = Path(__file__).resolve().parent
    run = {"command": " ".join(sys.argv),
           "settings": {"predictor": spec, "coefs_sha256": sha256(args.model), "quantizers": args.quantizer, "bits": args.bits,
                        "settings": [[name, bits, qp] for name, bits, qp in settings],
                        "dtype": DTYPE_TEXT, "files": files,
                        "source_sha256": {s: sha256(src_dir / s) for s in SOURCES}},
           "made_by": "rollout_gru_dataset.py: batched GRU coder, training history only",
           "seed_checkpoint": {"path": args.model, "sha256": sha256(args.model), "config": config, "history": info["history"],
                               "best": info["best"]},
           "norm_ceiling": spec.get("norm_ceiling"), "batch_files": args.batch_files, "device": args.device,
           "compiled": args.compile == "yes",
           "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__), "numpy": np.__version__,
                        "cuda_device": torch.cuda.get_device_name(0) if args.device == "cuda" else None},
           "data_dir": args.data_dir, "all_files": args.all_files, "n_files": len(files), "seed": args.seed, "draw": draw,
           "n_wav_found": len(found), "started_utc": utc(), "ended_utc": None, "reason_ended": None}
    run_json.write_text(json.dumps(run, indent=1))
    with open(files_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=ROW_FIELDS).writeheader()

    rows, rates, reason, t0 = [], set(), "completed", time.time()
    pending = None                                               # (the write of the previous group, its rows)

    def finish(p):
        """Wait for a group's files, then record its rows: a row in _files.csv means the .npz is on disk."""
        result, group_rows = p
        result.get()                                             # raises here if a write failed
        with open(files_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=ROW_FIELDS).writerows(group_rows)
        rows.extend(group_rows)

    writer = ThreadPool(args.jobs)
    try:
        for gi, group in enumerate(groups):
            tg = time.time()
            names = [files[i] for i in group]
            lens = np.array([lengths[i] for i in group])
            data = writer.map(read_wav, names)
            rates.update(fs for fs, _ in data)
            if len(rates) > 1:
                raise ValueError(f"the files have more than one sample rate: {sorted(rates)}")
            B, T = len(group), int(lens[0])
            x16 = np.zeros((B, T), dtype=np.int16)
            for i, (_, a) in enumerate(data):
                if len(a) != lens[i]:
                    raise ValueError(f"{names[i]}: {len(a)} samples, but its header says {lens[i]}")
                x16[i, :len(a)] = a
            x = torch.from_numpy(x16).to(device).double() / 32768.0            # same scaling as dpcm_structure.py and make_gru_dataset.py
            live = torch.arange(T, device=device)[None] < torch.from_numpy(lens).to(device)[:, None]
            sig = (x ** 2).sum(dim=1).cpu().numpy()              # x is zero after the end of a file
            arrays = [{"x": (x16[i, :n].astype(np.float32) / np.float32(32768.0))} for i, n in enumerate(lens)]   # exact in float32
            per_file = [[] for _ in group]
            group_rows = []
            for name, bits, qparam in settings:
                res = batched_encode(model, config, x, name, bits, qparam, steps[name])
                xr = res["xr"]
                if not bool(torch.isfinite(xr[live]).all()):
                    bad = names[int(torch.nonzero(~torch.isfinite(torch.where(live, xr, torch.zeros_like(xr))).all(dim=1))[0])]   # samples of the file itself only
                    raise ValueError(f"{name} at {bits} bits: the reconstruction of {bad} is not finite")
                err = (((x - xr) ** 2) * live).sum(dim=1).cpu().numpy()
                g_max = (res["g"] * live).max(dim=1).values.cpu().numpy()
                xr32 = xr.float().cpu().numpy()
                key = f"{name}_{bits}"
                if name == "jayant":
                    inf = torch.full_like(res["step"], float("inf"))
                    smin = torch.where(live, res["step"], inf).min(dim=1).values.cpu().numpy()
                    smax = torch.where(live, res["step"], -inf).max(dim=1).values.cpu().numpy()
                    step_all = res["step"].cpu().numpy()
                else:
                    smin = smax = np.full(B, res["step"])
                for i, n in enumerate(lens):
                    arrays[i]["xr_" + key] = xr32[i, :n]
                    arrays[i]["step_" + key] = step_all[i, :n] if name == "jayant" else np.float64(res["step"])
                    snr = db(float(sig[i]), float(err[i]))
                    per_file[i].append({"quantizer": name, "bits": bits, "qparam": qparam, "snr_db": snr,
                                        "step_min": float(smin[i]), "step_max": float(smax[i]), "g_max": float(g_max[i])})
                    group_rows.append({"file": names[i], "out": str(Path(names[i]).relative_to(data_dir).with_suffix(".npz")),
                                       "n_samples": int(n), "fs": data[i][0], "quantizer": name, "bits": bits, "qparam": json.dumps(qparam),
                                       "signal_energy": repr(float(sig[i])), "error_energy": repr(float(err[i])), "snr_db": repr(snr),
                                       "step_min": repr(float(smin[i])), "step_max": repr(float(smax[i])), "g_max": repr(float(g_max[i]))})
                del res, xr
            jobs = []
            for i, n in enumerate(lens):
                arrays[i]["meta"] = np.array(json.dumps({"wav": names[i], "fs": data[i][0], "n_samples": int(n),
                                                         "predictor": spec, "settings": per_file[i]}))
                jobs.append((out_dir / Path(names[i]).relative_to(data_dir).with_suffix(".npz"), arrays[i]))
            if pending is not None:
                finish(pending)                                  # at most two groups in memory
            pending = (writer.map_async(write_one, jobs), group_rows)
            del x, live, arrays, jobs
            el = time.time() - t0
            print(f"  group {gi + 1}/{len(groups)}: {B} files, longest {T} samples, {time.time() - tg:.0f} s; "
                  f"{el / 60:.1f} min elapsed (wall clock time)", flush=True)
        if pending is not None:
            finish(pending)
            pending = None
    except KeyboardInterrupt:
        reason = "interrupted by the user"
    except Exception as e:                                       # recorded, then re-raised
        run["reason_ended"], run["ended_utc"] = f"error: {type(e).__name__}: {e}", utc()
        run_json.write_text(json.dumps(run, indent=1))
        raise
    finally:
        writer.close()
        writer.join()

    summary = summarize(rows, settings, len(files), spec.get("norm_ceiling"))
    run["reason_ended"], run["ended_utc"] = reason, utc()
    run["files_written"] = len({r["file"] for r in rows})
    run["n_samples"] = sum(int(r["n_samples"]) for r in rows) // len(settings)
    run["fs"] = sorted(rates)
    run["seconds"] = round(time.time() - t0, 1)
    run["summary"] = summary
    run_json.write_text(json.dumps(run, indent=1))

    print(f"\n{reason}. {run['files_written']}/{len(files)} files in {out_dir}, {run['seconds'] / 60:.1f} min (wall clock time)\n"
          f"per-file rows: {files_csv}\nrun record: {run_json}\n")
    if summary:
        print("per setting" + ("" if reason == "completed" else " (INCOMPLETE run)") + ":")
        print(f"{'quantizer':>9} {'bits':>4} {'files':>6} {'pooled SNR':>10} {'min SNR':>8} {'below 0 dB':>10} {'g max':>8} {'at ceiling':>10}")
        for s in summary:
            print(f"{s['quantizer']:>9} {s['bits']:>4} {s['n_files']:>6} {s['pooled_snr_db']:>10.2f} {s['min_snr_db']:>8.2f} "
                  f"{s['files_below_0_db']:>10} {s['g_max']:>8.4f} {'' if s['files_at_ceiling'] is None else s['files_at_ceiling']:>10}")
    if reason != "completed":
        sys.exit(1)


if __name__ == "__main__":
    main()
