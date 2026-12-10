"""Train one GRU predictor on the dataset written by make_gru_dataset.py.

One run trains one model: --variant windowed or stateful, --history clean or
dirty. The models, the conditioning vector and the checkpoint format are the
ones in gru_predictor.py; nothing about them is defined here.

No training value is written in this file. They are read from
codec_settings.GRU_TRAIN, where each line names its source (decisions and how
each source was read: chat_log_2026-11-24.md, sections 6b and 6c). What the
command line gives, with no default: which files (--n-train-files,
--n-val-files) and the hidden size (--hidden, one of the pilot grid).

What an example is (alignment as in make_gru_dataset.py and in
dpcm_structure.encode: target x[n], history up to n - 1, conditioning from
step[n], the step used to code sample n):
  windowed  one sample position n of one file. Input: the `window` history
            samples before n, oldest first, zeros before the start of the file
            (what gru_predictor.gru_predictor feeds). Target x[n].
  stateful  one sequence of warmup + seq_len consecutive positions of one
            file. Input at each step: the history sample before it. The state
            starts at zero; the first `warmup` steps run with no loss and no
            gradient (method: Wright et al., DAFx 2019, Sec. 4.3); the loss is
            the mean squared error over the last seq_len steps. Sequences do
            not overlap in the samples that count. Each epoch a file's
            sequences are shifted by a random offset, so over the epochs every
            sample from position `warmup` on is a target. The first `warmup`
            samples of a file are never targets, and files shorter than
            warmup + seq_len give no sequence (the count is printed).
  history   clean: x. dirty: xr of the setting drawn for the example.
  setting   every example draws one of the dataset's (quantizer, bits)
            settings uniformly at random, fresh each epoch. For the clean
            history only the conditioning depends on it.
Training arithmetic is float32 (the dataset is float64 and is converted when
a file is read). The coder later runs the trained weights in float64.

One epoch is one pass over the positions (windowed) or sequences (stateful)
of the first --n-train-files files of the training set's draw order
(_run.json of the dataset; nested subsets). The files of an epoch are read in
a new random order, --files-in-memory at a time, and the examples are
shuffled within what is in memory. --files-in-memory changes how well an
epoch is shuffled and how much memory is used, nothing else; with a value of
at least --n-train-files the shuffle is over everything.

Validation (decision 2.6: dev-clean; --n-val-files 2703 is all of it): every
sample of every validation file, under every setting, with the model in eval
mode, so zoneout is the fixed mixture the coder uses.
  windowed  exactly the coder's input at every position.
  stateful  each file from a zero state at its first sample to its last
            sample, as the coder runs it; all samples count, the cold start
            included. (Training does not count the cold start; validation
            does, because the coder meets it.)
The history is read from the dataset in both cases; the GRU is not in the
loop. The validation loss is the mean squared error over all samples and
settings. Per setting, the mean squared error and the prediction gain
10 log10(sum x^2 / sum (x - xe)^2) are written as well.

--norm (2026-11-26; stateful only): gain normalization. The model is
gru_predictor.NormStatefulGRU with alpha, floor and ceiling from
codec_settings.GRU_NORM (sources there); all three are written into the
checkpoint (the ceiling since 2026-11-28, Hope's go 11:27; the two normalized
models trained before that have none in their checkpoint). Two things change
in this file:
  training loss   per sequence, the sum of squared error over the seq_len
                  counted samples divided by the sum of x^2 over the same
                  samples; the mean of that over the batch. Error energy over
                  signal energy as in Wright & Valimaki, ICASSP 2020 (arXiv
                  1911.08922), Sec. 4, Eq. 2 (read as the fetch tool's
                  summary), WITHOUT their pre-emphasis filter and DC term.
                  The denominator is not allowed below seq_len * floor^2, so a
                  silent sequence cannot divide by zero (not from a source).
  best check      chosen by the relative validation loss (below), so that
                  training and the choice of best.pt use the same kind of
                  measure (not from a source).
The level starts at the floor at the start of every training sequence and
every validation file. With alpha 0.99, the weight of what came before a
training sequence is 0.99^200 = 0.13 at the first counted sample: on a signal
of constant power the level there is sqrt(0.87) of its settled value, 0.6 dB
low, and within 0.1 dB after 200 more samples. In the coder the level has the
whole file behind it, so the first part of each training sequence sees a
slightly lower level than the coder would have at that sample.
The gradient clip of codec_settings.GRU_TRAIN was set for the plain loss,
whose values are about 300 times smaller; clipped_fraction in _checks.csv
shows how often it acts with this loss.

Changed 2026-11-28 (Hope's go, 12:42): --norm runs use a faster training and
validation loop, "variant B" of handoff_2026-11-28, section 5d. Runs without
--norm (windowed, and stateful without normalization) use the code as it was.
What is different for a --norm run:
  model        gru_predictor.NormStatefulGRU.forward_fast(): the recurrence
               in chunks of 40 steps, compiled by torch.compile when --device
               is cuda (on the cpu the same function runs uncompiled). Same
               quantities as forward(), to rounding. The zoneout mask of an
               update is drawn in one piece, so the ORDER OF THE RANDOM
               NUMBERS is not that of the earlier runs: the same seed does
               not reproduce their weights.
  batches      the same sequences in the same order with the same draws as
               before (stateful_batches_fast repeats stateful_batches line
               for line), cut as contiguous slices instead of through an
               index array.
  conditioning assembled on the device, in float32, from the setting index
               and log2 of the step (gru_predictor.conditioning_from_table).
               Before, it was computed on the CPU in float64 and converted;
               the step entry can differ in the last bit.
  loss         the --norm formula, unchanged (Hope, 2026-11-28 11:00). It is
               one function now, norm_loss(), used by both loops.
  optimizer    Adam with fused=True on cuda (PyTorch's single-kernel Adam;
               same update rule).
  no read per update   the loss and the clipped count are summed on the
               device and read at every validation check. So the check for a
               training loss that is not a finite number runs at every
               validation check, not at every update (Hope, 2026-11-28): one
               bad update makes the sum not finite, and the run then ends
               before that validation. best.pt is not affected: it is only
               written at a finite new best.
  validation   the same files, pieces and measures. The validation set is
               read once and kept in memory, with the constant step of the
               fixed laws as one value per file, if it fits: the estimate of
               its size must be at most VAL_CACHE_FRACTION of the memory the
               system reports as available (/proc/meminfo, MemAvailable) at
               the first validation; otherwise it is read from disk at every
               check, as before. _run.json says which ("validation_in_memory").
  timing run   --time-updates also gives the time per update without the
               first TIMING_SKIP updates (they include compiling), and runs
               the validation pass twice (the first includes compiling and
               reading the files).
Dataset contract (Hope, 2026-11-28 11:00): a dataset written by
rollout_gru_dataset.py (its predictor is {"kind": "gru", ...}) was not made
by dpcm_structure.py and lpc_predictor.py, so for such a pair the training
and validation sets are compared on the rollout's own source files
(ROLLOUT_SOURCES). The seed checkpoint's SHA-256 is the datasets'
"coefs_sha256" and the specification with the ceiling is their "predictor";
both were already compared.
The variant B code was run in the chat that wrote it only on a few made-up
files on a CPU, without torch.compile on a GPU. Not a test; no speed was
measured.
Changed 2026-11-28 after the reviewer ran it on Elle (its report, 13:19):
  - torch.compile compiles a function again for every new batch size and
    stops compiling after a limited number of versions. So (1) a batch with
    fewer than batch_stateful sequences (the last batch of a group of files)
    is run uncompiled; (2) in validation every file of a group stays in the
    batch until the longest file of the group ends, instead of being dropped
    when it ends. The samples after a file's end were already left out of
    every sum; no number changes. The reviewer measured 5.8% more steps on
    dev-clean for this; (3) gru_predictor keeps a separate compiled function
    for training, warm-up and validation.
  - the dataset check no longer assumes that a dataset's "predictor" is a
    dictionary.
  - the timing run's time per update after the first updates is taken from
    the time spent in updates, so reading a second group of files does not
    count in it.

Relative validation loss (every run, with or without --norm; column
val_loss_relative): per validation file and setting, the sum of squared error
over the file divided by the sum of x^2 over the file (not below
n * floor^2, floor from codec_settings.GRU_NORM); the mean over files and
settings. Unlike val_loss, quiet and loud files count alike. val_loss and the
per-setting columns are computed as before for every run, so runs with and
without --norm can be compared on them.

Schedule (all from codec_settings.GRU_TRAIN): Adam; gradient norm clipped;
a validation check every check_every updates; the weights of the best check
are kept (best.pt); after lr_patience checks in a row without a new best the
rate is multiplied by lr_factor and that count starts again; after
stop_patience checks without a new best the run stops; otherwise it stops at
max_checks checks. A check is a new best only if its loss is strictly lower.
The files are passed over as many times as that takes.

Output, under --out-dir (must not exist or must be empty):
  _run.json     command, every setting used, the dataset records it was
                checked against, SHA-256 of the source files, versions,
                start and end time, why the run ended, the best check
  _checks.csv   one row per validation check
  best.pt       gru_predictor.save_checkpoint of the best check
A run cannot be continued after an interruption; start it again in a new
--out-dir.

--time-updates N: a timing run. N updates, then one validation pass, then it
prints and writes _timing.json and stops. No checkpoint.

Any path containing "test-clean" is refused.

Not a test of anything: in the chat that wrote this file it was run only on a
few made-up files on a CPU, to see that it runs to the end.

Commands (from ~/speech_final; results/gru/... are suggested names):
  timing, stateful, dirty history, hidden 32, 256 training files, 100 dev files:
    python3 scripts/src/train_gru.py --train-dir data/gru_dataset/train-clean-100_fixed --val-dir data/gru_dataset/dev-clean_fixed --n-train-files 256 --n-val-files 100 --variant stateful --history dirty --hidden 32 --files-in-memory 256 --device cuda --jobs 8 --out-dir results/gru/timing_stateful_dirty_h32 --time-updates 50
"""
import os
# PyTorch's own out-of-memory message recommends this allocator mode against
# memory held in reserve but unusable; several runs share one GPU here. It has
# to be set before torch is imported. A value already set by the user is kept.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import csv
import hashlib
import json
import sys
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import torch

import codec_settings as cs
import gru_predictor as gp

SOURCES = ("train_gru.py", "gru_predictor.py", "codec_settings.py")
REFUSED = "test-clean"                                           # handoff rule: test-clean is not touched until the final evaluation
# The three constants below set how validation is cut into pieces. They change
# memory use and speed, not the result (padding is masked out).
VAL_FILES_PER_BATCH = 64                                         # validation files read at a time; stateful: also the files run side by side
VAL_STEPS_PER_PIECE = 1024                                       # stateful: time steps handed to the model at once (was 4096 until 2026-11-24: at hidden 80 the states of one piece were 1.25 GiB and a run died of GPU memory with ten at once)
VAL_ROWS_PER_PIECE = 1 << 17                                     # windowed: windows handed to the model at once (was 1 << 20 until 2026-11-24: five runs at once ran the GPU out of memory)
VAL_CACHE_FRACTION = 0.5                                         # --norm: the validation set is kept in memory if its estimated size is at most this share of the available memory.
                                                                 # A choice of this script, not from a source; it changes speed, not the result
TIMING_SKIP = 3                                                  # --norm timing run: updates left out of the second time per update (they include compiling). A choice of this script
LPC_SOURCES = ("dpcm_structure.py", "quantizers.py", "lpc_predictor.py")              # what made a make_gru_dataset.py dataset
ROLLOUT_SOURCES = ("rollout_gru_dataset.py", "gru_predictor.py", "quantizers.py")     # what made a rollout_gru_dataset.py dataset


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ====================================================================== the dataset
def read_dataset(folder, n_files, ap):
    """The record of one make_gru_dataset.py output folder and its first
    n_files files: (run record, [(npz path, number of samples)])."""
    folder = Path(folder)
    if REFUSED in str(folder) or REFUSED in str(folder.resolve()):
        ap.error(f"{folder}: {REFUSED} is for the final evaluation only")
    run_json, files_csv = folder / "_run.json", folder / "_files.csv"
    if not run_json.is_file() or not files_csv.is_file():
        ap.error(f"{folder}: _run.json or _files.csv not found; is this a make_gru_dataset.py output folder?")
    run = json.loads(run_json.read_text())
    if run.get("reason_ended") != "completed":
        ap.error(f"{folder}: the dataset run did not complete (reason_ended = {run.get('reason_ended')!r})")
    if REFUSED in run["data_dir"] or any(REFUSED in f for f in run["settings"]["files"]):
        ap.error(f"{folder} was made from {REFUSED}; that set is for the final evaluation only")
    files = run["settings"]["files"]                             # wav paths in draw order
    if not 1 <= n_files <= len(files):
        ap.error(f"{folder} holds {len(files)} files; the number asked for must be between 1 and that")
    lengths = {}
    with open(files_csv, newline="") as f:
        for r in csv.DictReader(f):
            lengths[r["file"]] = int(r["n_samples"])
    out = []
    for wav in files[:n_files]:
        npz = folder / Path(wav).relative_to(run["data_dir"]).with_suffix(".npz")   # the layout make_gru_dataset.py writes
        if wav not in lengths:
            ap.error(f"{files_csv}: no row for {wav}")
        out.append((str(npz), lengths[wav]))
    return run, out


def load_file(job):
    """One dataset file as float32: x (n,), the history per setting (S, n) or
    None for the clean history, and log2 of the step per setting (S, n)."""
    path, n, settings, dirty = job
    with np.load(path) as z:
        x = z["x"].astype(np.float32)
        if len(x) != n:
            raise ValueError(f"{path}: {len(x)} samples, but _files.csv says {n}")
        hist = np.stack([z[f"xr_{q}_{b}"] for q, b in settings]).astype(np.float32) if dirty else None
        ls = np.empty((len(settings), n), dtype=np.float32)
        for i, (q, b) in enumerate(settings):
            ls[i] = np.log2(z[f"step_{q}_{b}"])                  # one value per sample (jayant) or one value for the file
    return x, hist, ls


class Pool:
    """The files in memory, end to end, with `pad` zeros in front of each one,
    so that an index before the first sample of a file reads a zero (the
    history before the start of the signal, as in gru_predictor.gru_predictor)."""
    def __init__(self, data, pad, n_settings, dirty):
        self.lens = [len(x) for x, _, _ in data]
        total = sum(n + pad for n in self.lens)
        self.x = np.zeros(total, dtype=np.float32)
        self.hist = np.zeros((n_settings, total), dtype=np.float32) if dirty else None
        self.ls = np.zeros((n_settings, total), dtype=np.float32)
        self.starts, off = [], 0
        for x, hist, ls in data:
            off += pad
            n = len(x)
            self.x[off:off + n] = x
            if dirty:
                self.hist[:, off:off + n] = hist
            self.ls[:, off:off + n] = ls
            self.starts.append(off)                              # index of sample 0 of this file
            off += n

    def history(self, s, idx):
        """History samples at pool indices idx (B, K) for the settings s (B,)."""
        return self.x[idx] if self.hist is None else self.hist[s[:, None], idx]


def make_cond(settings, s, log2_step):
    """Conditioning for a batch: s (B,) setting index of each example,
    log2_step (B,) or (B, T). Returns float32, log2_step.shape + (COND_DIM,).
    The values come from gru_predictor.conditioning, the one definition."""
    out = np.empty(log2_step.shape + (gp.COND_DIM,), dtype=np.float32)
    for i, (q, b) in enumerate(settings):
        m = s == i
        if m.any():
            out[m] = gp.conditioning(q, b, log2_step[m])
    return out


def windowed_batches(pool, rng, settings, T):
    """Every sample position in the pool once, shuffled; batches of
    (history (B, window), conditioning (B, C), target (B,))."""
    w, B = T["window"], T["batch_windowed"]
    pos = np.concatenate([np.arange(st, st + n) for st, n in zip(pool.starts, pool.lens)])
    rng.shuffle(pos)
    back = np.arange(-w, 0)                                      # the w samples before the target, oldest first
    for i in range(0, len(pos), B):
        idx = pos[i:i + B]
        s = rng.integers(0, len(settings), size=len(idx))        # the setting of each example, uniform
        yield (pool.history(s, idx[:, None] + back),
               make_cond(settings, s, pool.ls[s, idx]),
               pool.x[idx])


def sequence_starts(n, L, wm, rng):
    """Positions in a file of n samples where the counted part of a sequence
    begins: offset, offset + L, ..., with the offset drawn so that every
    sequence has its full warm-up and its full length inside the file."""
    if n < wm + L:
        return np.empty(0, dtype=np.int64)
    off = wm + int(rng.integers(0, (n - wm) % L + 1))
    return off + L * np.arange((n - off) // L, dtype=np.int64)


def stateful_batches(pool, rng, settings, T):
    """Every sequence in the pool once, shuffled; batches of
    (previous sample (B, warmup + seq_len), conditioning (B, warmup + seq_len, C),
     target (B, seq_len))."""
    L, wm, B = T["seq_len"], T["warmup"], T["batch_stateful"]
    g = np.concatenate([st + sequence_starts(n, L, wm, rng) for st, n in zip(pool.starts, pool.lens)])
    rng.shuffle(g)
    steps = np.arange(-wm, L)                                    # positions predicted, relative to the first counted one
    for i in range(0, len(g), B):
        gb = g[i:i + B]
        s = rng.integers(0, len(settings), size=len(gb))
        at = gb[:, None] + steps                                 # position n of every step
        yield (pool.history(s, at - 1),                          # input at step n: the history sample n - 1 (zero before the file starts)
               make_cond(settings, s, pool.ls[s[:, None], at]),  # step[n], the step that codes sample n
               pool.x[gb[:, None] + np.arange(L)])


def n_sequences(n, L, wm):
    return 0 if n < wm + L else (n - wm) // L                    # the same count for every offset sequence_starts can draw


# ====================================================================== one update
def norm_loss(pred, target, norm_floor):
    """The --norm training loss: error energy over signal energy per sequence,
    the mean over the batch (file header). pred, target (B, seq_len)."""
    num = torch.sum((pred - target) ** 2, dim=1)
    den = torch.sum(target ** 2, dim=1).clamp_min(target.shape[1] * norm_floor ** 2)
    return torch.mean(num / den)


def stateful_batches_fast(pool, rng, settings, T):
    """stateful_batches for the --norm loop: the same sequences, the same
    shuffle and the same setting draws, in the same order of calls to rng.
    Each sequence is cut as one contiguous slice. Batches of
    (previous sample (B, warmup + seq_len), setting index (B,),
     log2 of the step (B, warmup + seq_len), target (B, seq_len))."""
    L, wm, B = T["seq_len"], T["warmup"], T["batch_stateful"]
    g = np.concatenate([st + sequence_starts(n, L, wm, rng) for st, n in zip(pool.starts, pool.lens)])
    rng.shuffle(g)
    for i in range(0, len(g), B):
        gb = g[i:i + B]
        s = rng.integers(0, len(settings), size=len(gb))
        # positions predicted: a - wm .. a + L - 1. Input at position n is the history sample n - 1 (the pool has a zero in front of every file).
        prev = np.stack([(pool.x if pool.hist is None else pool.hist[k])[a - wm - 1:a + L - 1] for a, k in zip(gb, s)])
        ls = np.stack([pool.ls[k, a - wm:a + L] for a, k in zip(gb, s)])          # step[n], the step that codes sample n
        yield prev, s, ls, np.stack([pool.x[a:a + L] for a in gb])


def train_step_fast(model, opt, batch, table, T, device, norm_floor, compiled):
    """One update of a --norm run (file header, "Changed 2026-11-28").
    Returns the loss and the gradient norm before clipping as tensors on the
    device; they are NOT read here."""
    prev, s, ls, target = (torch.from_numpy(v).to(device) for v in batch)
    cond = gp.conditioning_from_table(table, s, ls)
    model.train()
    wm, state = T["warmup"], None
    if wm:
        with torch.no_grad():                                    # warm-up: the state develops, nothing is learned from it
            _, state = model.forward_fast(prev[:, :wm], cond[:, :wm], None, compiled)
    pred, _ = model.forward_fast(prev[:, wm:], cond[:, wm:], state, compiled)
    loss = norm_loss(pred, target, norm_floor)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip_norm"])
    opt.step()
    return loss.detach(), norm


def train_step(model, opt, batch, variant, T, device, norm_floor=None):
    """One update. Returns the loss and the gradient norm before clipping.
    norm_floor: None for the plain loss, the level floor for the --norm loss."""
    a, cond, target = (torch.from_numpy(v).to(device) for v in batch)
    model.train()
    if variant == "windowed":
        pred = model(a, cond)
    else:
        wm = T["warmup"]
        h = None
        if wm:
            with torch.no_grad():                                # warm-up: the state develops, nothing is learned from it
                _, h = model(a[:, :wm], cond[:, :wm])
        pred, _ = model(a[:, wm:], cond[:, wm:], h)
    if norm_floor is None:
        loss = torch.mean((pred - target) ** 2)                  # plain mean squared error on x(n) - xe(n)
    else:                                                        # --norm: error energy over signal energy, per sequence (file header)
        loss = norm_loss(pred, target, norm_floor)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip_norm"])
    opt.step()
    return loss.item(), float(norm)


# ====================================================================== validation
def read_in_groups(tp, files, settings, dirty):
    """load_file for every file in order, VAL_FILES_PER_BATCH files at a time.
    (One imap over all the files would let the reader threads run ahead of the
    model without limit and hold the whole set in memory.)"""
    for b0 in range(0, len(files), VAL_FILES_PER_BATCH):
        yield from tp.map(load_file, [(p, n, settings, dirty) for p, n in files[b0:b0 + VAL_FILES_PER_BATCH]])


def validate(model, val_files, settings, variant, dirty, T, device, threads, rel_floor):
    """Sum of squared prediction error per setting over every sample of every
    validation file. Returns (err per setting, signal energy, samples,
    rel per setting, files): rel is the sum over files of that file's squared
    error divided by its signal energy (not below n * rel_floor^2)."""
    try:
        return _validate(model, val_files, settings, variant, dirty, T, device, threads, rel_floor)
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()                             # give the GPU memory kept in reserve back, for the other runs on the same GPU


@torch.no_grad()
def _validate(model, val_files, settings, variant, dirty, T, device, threads, rel_floor):
    model.eval()
    S = len(settings)
    err = np.zeros(S)
    rel = np.zeros(S)
    sig, count = 0.0, 0
    if variant == "windowed":
        w = T["window"]
        with ThreadPool(threads) as tp:
            for x, hist, ls in read_in_groups(tp, val_files, settings, dirty):
                n = len(x)
                xt = torch.from_numpy(x).to(device)
                src = torch.from_numpy(hist).to(device) if dirty else xt[None]          # (S or 1, n)
                padded = torch.cat([src.new_zeros(src.shape[0], w), src], dim=1)       # zeros before the file starts
                win = padded.unfold(1, w, 1)[:, :n]                                    # win[:, i] = history samples i - w .. i - 1
                if not dirty:
                    win = win.expand(S, n, w)
                cond = torch.from_numpy(np.stack([gp.conditioning(q, b, ls[i]) for i, (q, b) in enumerate(settings)])
                                        .astype(np.float32)).to(device)                # (S, n, C)
                win, cond = win.reshape(S * n, w), cond.reshape(S * n, -1)
                pred = torch.cat([model(win[i:i + VAL_ROWS_PER_PIECE], cond[i:i + VAL_ROWS_PER_PIECE])
                                  for i in range(0, S * n, VAL_ROWS_PER_PIECE)]).view(S, n)
                e_file = ((pred - xt) ** 2).double().sum(dim=1).cpu().numpy()
                s_file = float((xt.double() ** 2).sum())
                err += e_file
                rel += e_file / max(s_file, n * rel_floor ** 2)
                sig += s_file
                count += n
        return err, sig, count, rel, len(val_files)

    order = sorted(val_files, key=lambda f: -f[1])               # longest first, so files of similar length run together
    with ThreadPool(threads) as tp:
        for b0 in range(0, len(order), VAL_FILES_PER_BATCH):
            group = order[b0:b0 + VAL_FILES_PER_BATCH]
            data = tp.map(load_file, [(p, n, settings, dirty) for p, n in group])
            F, Tmax = len(group), group[0][1]
            lens = np.array([n for _, n in group])
            x_all = np.zeros((F, Tmax), dtype=np.float32)
            prev = np.zeros((F, S if dirty else 1, Tmax), dtype=np.float32)
            ls_all = np.zeros((F, S, Tmax), dtype=np.float32)
            file_err, file_sig = np.zeros((F, S)), np.zeros(F)
            for f, (x, hist, ls) in enumerate(data):
                n = len(x)
                x_all[f, :n] = x
                prev[f, :, 1:n] = (hist if dirty else x[None])[:, :n - 1]              # input at step n is the history sample n - 1; zero at n = 0
                ls_all[f, :, :n] = ls
                file_sig[f] = float(np.sum(x.astype(np.float64) ** 2))
                sig += file_sig[f]
                count += n
            h = None
            for t0 in range(0, Tmax, VAL_STEPS_PER_PIECE):
                t1 = min(Tmax, t0 + VAL_STEPS_PER_PIECE)
                k = int(np.sum(lens > t0))                       # files still running (they are sorted by length)
                C = t1 - t0
                p = torch.from_numpy(prev[:k, :, t0:t1]).to(device).expand(k, S, C).reshape(k * S, C)
                cond = np.empty((k, S, C, gp.COND_DIM), dtype=np.float32)
                for i, (q, b) in enumerate(settings):
                    cond[:, i] = gp.conditioning(q, b, ls_all[:k, i, t0:t1])
                cond = torch.from_numpy(cond).to(device).reshape(k * S, C, gp.COND_DIM)
                if h is not None:
                    h = h.view(-1, S, h.shape[-1])[:k].reshape(k * S, -1)             # drop the state of files that have ended
                pred, h = model(p, cond, h)
                xt = torch.from_numpy(x_all[:k, t0:t1]).to(device)
                live = torch.from_numpy(np.arange(t0, t1)[None] < lens[:k, None]).to(device)   # False past the end of a file
                e = ((pred.view(k, S, C) - xt[:, None]) ** 2) * live[:, None]
                e_piece = e.double().sum(dim=2).cpu().numpy()                          # (k, S): this piece, per file and setting
                file_err[:k] += e_piece
                err += e_piece.sum(axis=0)
            rel += (file_err / np.maximum(file_sig, lens * rel_floor ** 2)[:, None]).sum(axis=0)
    return err, sig, count, rel, len(val_files)


# ---------------------------------------------------------------------- validation of a --norm run
def memory_available():
    """Bytes the system reports as available (MemAvailable in /proc/meminfo), or None if that cannot be read."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def val_memory_bytes(val_files, settings, dirty):
    """Estimate of the validation set held as val_groups() holds it: float32,
    per sample x, the history of every setting (dirty) or one copy of x
    (clean), and log2 of the step of the jayant settings."""
    per_sample = 1 + (len(settings) if dirty else 1) + sum(q == "jayant" for q, _ in settings)
    return 4 * per_sample * sum(n for _, n in val_files)


def val_groups(val_files, settings, dirty, threads):
    """The validation files as _validate holds them, one group of
    VAL_FILES_PER_BATCH files at a time, longest first, padded with zeros to
    the longest file of the group. The step is kept as it is stored: one value
    per file for the fixed laws ("ls_const", all settings; used for those),
    one value per sample for jayant ("ls_var")."""
    S = len(settings)
    jay = [i for i, (q, _) in enumerate(settings) if q == "jayant"]
    order = sorted(val_files, key=lambda f: -f[1])
    with ThreadPool(threads) as tp:
        for b0 in range(0, len(order), VAL_FILES_PER_BATCH):
            group = order[b0:b0 + VAL_FILES_PER_BATCH]
            data = tp.map(load_file, [(p, n, settings, dirty) for p, n in group])
            F, Tmax = len(group), group[0][1]
            out = {"lens": np.array([n for _, n in group]), "x": np.zeros((F, Tmax), dtype=np.float32),
                   "prev": np.zeros((F, S if dirty else 1, Tmax), dtype=np.float32),
                   "ls_const": np.zeros((F, S), dtype=np.float32), "ls_var": np.zeros((F, len(jay), Tmax), dtype=np.float32),
                   "sig": np.zeros(F)}
            for f, (x, hist, ls) in enumerate(data):
                n = len(x)
                out["x"][f, :n] = x
                out["prev"][f, :, 1:n] = (hist if dirty else x[None])[:, :n - 1]       # input at step n is the history sample n - 1; zero at n = 0
                out["ls_const"][f] = ls[:, 0]
                out["ls_var"][f, :, :n] = ls[jay]
                out["sig"][f] = float(np.sum(x.astype(np.float64) ** 2))
            yield out


def validate_fast(model, groups, settings, device, table, compiled, rel_floor):
    """validate() for a --norm run: same pieces and same measures, with the
    model's forward_fast and the conditioning built on the device.
    groups: val_groups(), as a list kept in memory or as the generator."""
    try:
        return _validate_fast(model, groups, settings, device, table, compiled, rel_floor)
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.no_grad()
def _validate_fast(model, groups, settings, device, table, compiled, rel_floor):
    model.eval()
    S = len(settings)
    jay = [i for i, (q, _) in enumerate(settings) if q == "jayant"]
    which = torch.arange(S, device=device)
    err, rel = np.zeros(S), np.zeros(S)
    sig, count, n_files = 0.0, 0, 0
    for gr in groups:
        lens, Tmax = gr["lens"], gr["x"].shape[1]
        lens_t = torch.from_numpy(lens).to(device)
        ls_const = torch.from_numpy(gr["ls_const"]).to(device)
        file_err = torch.zeros(len(lens), S, dtype=torch.float64, device=device)
        h = None
        for t0 in range(0, Tmax, VAL_STEPS_PER_PIECE):
            t1 = min(Tmax, t0 + VAL_STEPS_PER_PIECE)
            k = len(lens)                                        # every file of the group, to the end of the longest: one batch size per group
            C = t1 - t0                                          #   (file header, "Changed 2026-11-28 after the reviewer ran it"). A file that has
                                                                 #   ended runs on zeros and is masked out below
            p = torch.from_numpy(gr["prev"][:, :, t0:t1]).to(device).expand(k, S, C).reshape(k * S, C)
            ls = ls_const[:, :, None].expand(k, S, C).clone()
            if jay:
                ls[:, jay] = torch.from_numpy(gr["ls_var"][:, :, t0:t1]).to(device)
            cond = gp.conditioning_from_table(table, which.repeat(k), ls.reshape(k * S, C))
            pred, h = model.forward_fast(p, cond, h, compiled)
            xt = torch.from_numpy(gr["x"][:, t0:t1]).to(device)
            live = torch.arange(t0, t1, device=device)[None] < lens_t[:, None]    # False past the end of a file
            e = ((pred.view(k, S, C) - xt[:, None]) ** 2) * live[:, None]
            file_err += e.double().sum(dim=2)                    # (k, S): this piece, per file and setting; read once per group
        fe = file_err.cpu().numpy()
        err += fe.sum(axis=0)
        rel += (fe / np.maximum(gr["sig"], lens * rel_floor ** 2)[:, None]).sum(axis=0)
        for v in gr["sig"]:
            sig += float(v)
        count += int(lens.sum())
        n_files += len(lens)
    return err, sig, count, rel, n_files


def val_summary(err, sig, count, rel, n_files, settings):
    """Returns (val_loss, per-setting record, relative val loss)."""
    S = len(settings)
    per = {f"{q}_{b}": {"mse": err[i] / count, "gain_db": float(10 * np.log10(sig / err[i])) if err[i] > 0
                        else (float("nan") if sig == 0 else float("inf"))}   # nan when signal and error are both 0, as db() in evaluate_coder.py and gain_by_level.py
           for i, (q, b) in enumerate(settings)}
    return float(err.sum() / (S * count)), per, float(rel.sum() / (S * n_files))


# ====================================================================== main
def main():
    T = cs.gru_training()                                        # every training value; sources are on the lines of codec_settings.GRU_TRAIN
    ap = argparse.ArgumentParser(description="Train one GRU predictor (settings from codec_settings.GRU_TRAIN).")
    ap.add_argument("--train-dir", required=True, help="make_gru_dataset.py output folder for training")
    ap.add_argument("--val-dir", required=True, help="make_gru_dataset.py output folder for validation")
    ap.add_argument("--n-train-files", required=True, type=int, help="the first N files of the training set's draw order")
    ap.add_argument("--n-val-files", required=True, type=int, help="the first N files of the validation set (2703 = all of dev-clean)")
    ap.add_argument("--variant", required=True, choices=("windowed", "stateful"))
    ap.add_argument("--history", required=True, choices=("clean", "dirty"))
    ap.add_argument("--hidden", required=True, type=int, choices=cs.GRU_HIDDEN_GRID)
    ap.add_argument("--norm", action="store_true", help="gain normalization (stateful only; codec_settings.GRU_NORM)")
    ap.add_argument("--files-in-memory", required=True, type=int, help="training files held in memory at once")
    ap.add_argument("--device", required=True, choices=("cpu", "cuda"))
    ap.add_argument("--jobs", required=True, type=int, help="threads for reading files, and PyTorch threads on the cpu")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--time-updates", type=int, help="timing run: this many updates, one validation pass, then stop")
    args = ap.parse_args()

    timing = args.time_updates is not None
    if timing and args.time_updates < 1:
        ap.error("--time-updates must be at least 1")
    if args.jobs < 1 or args.files_in_memory < 1:
        ap.error("--jobs and --files-in-memory must be at least 1")
    if args.norm and args.variant != "stateful":
        ap.error("--norm is defined for the stateful model only")
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda: PyTorch finds no CUDA device")
    out_dir = Path(args.out_dir)
    if REFUSED in str(out_dir):
        ap.error(f"--out-dir: {REFUSED} is for the final evaluation only")
    if out_dir.exists() and any(out_dir.iterdir()):
        ap.error(f"{out_dir} is not empty; a run is not continued or overwritten, use another --out-dir")

    train_run, train_files = read_dataset(args.train_dir, args.n_train_files, ap)
    val_run, val_files = read_dataset(args.val_dir, args.n_val_files, ap)
    ts, vs = train_run["settings"], val_run["settings"]
    for key in ("predictor", "coefs_sha256", "settings", "dtype"):
        if ts[key] != vs[key]:
            ap.error(f"the training and validation sets were made with a different '{key}'")
    rollout = isinstance(ts["predictor"], dict) and ts["predictor"].get("kind") == "gru"   # the predictor is the same in both sets (checked above)
    made_by = ROLLOUT_SOURCES if rollout else LPC_SOURCES
    for src in made_by:
        if src not in ts["source_sha256"] or src not in vs["source_sha256"]:
            ap.error(f"a dataset record has no SHA-256 of {src}; was it made by the script its predictor says?")
        if ts["source_sha256"][src] != vs["source_sha256"][src]:
            ap.error(f"the training and validation sets were made with different versions of {src}")
    if train_run["fs"] != val_run["fs"] or len(train_run["fs"]) != 1:
        ap.error(f"sample rates: training {train_run['fs']}, validation {val_run['fs']}")
    settings = [(q, int(b)) for q, b, _ in ts["settings"]]
    for q, _ in settings:
        if q not in gp.QUANT_ORDER:
            ap.error(f"the dataset has quantizer {q!r}, which gru_predictor.conditioning does not know")
    S, dirty = len(settings), args.history == "dirty"

    torch.manual_seed(T["seed"])                                 # starting weights and zoneout masks
    rng = np.random.default_rng(T["seed"])                       # file order, shuffles, the setting of each example
    if args.device == "cpu":
        torch.set_num_threads(args.jobs)
    device = torch.device(args.device)
    config = {"variant": args.variant, "hidden": args.hidden, "zoneout": T["zoneout"]}
    if args.variant == "windowed":
        config["window"] = T["window"]
    N = cs.gru_norm()
    rel_floor = float(N["floor"])                                # floor of the relative validation loss, for every run
    if args.norm:
        config["norm"] = {"alpha": float(N["alpha"]), "floor": float(N["floor"]), "ceiling": float(N["ceiling"])}
    norm_floor = rel_floor if args.norm else None
    model = gp.build_model(config).to(device)                    # starting weights: PyTorch's defaults for GRUCell and Linear
    if T["optimizer"] != "adam" or T["loss"] != "mse":
        ap.error("codec_settings.GRU_TRAIN names an optimizer or loss this script does not have")
    fast = args.norm                                             # --norm runs use the variant B loop (file header, "Changed 2026-11-28")
    compiled = fast and device.type == "cuda"                    # torch.compile on the GPU; on the cpu the same function runs uncompiled
    if fast and device.type == "cuda":
        opt = torch.optim.Adam(model.parameters(), lr=T["lr"], fused=True)   # betas and epsilon: PyTorch's defaults; fused: one kernel, same update rule
    else:
        opt = torch.optim.Adam(model.parameters(), lr=T["lr"])   # betas and epsilon: PyTorch's defaults
    table = torch.from_numpy(gp.conditioning_table(settings).astype(np.float32)).to(device) if fast else None
    val_state = {"groups": None, "decided": False, "in_memory": False}

    def run_validation():
        """One validation pass, by the loop this run uses. Returns what validate() returns."""
        if not fast:
            return validate(model, val_files, settings, args.variant, dirty, T, device, args.jobs, rel_floor)
        if not val_state["decided"]:                             # at the first validation: does the set fit in memory?
            need, free = val_memory_bytes(val_files, settings, dirty), memory_available()
            val_state["decided"] = True
            val_state["in_memory"] = free is not None and need <= VAL_CACHE_FRACTION * free
            free_text = "unknown" if free is None else f"{free / 2 ** 30:.1f} GiB"
            print(f"validation set: about {need / 2 ** 30:.1f} GiB in memory, {free_text} available: "
                  + ("read once and kept in memory" if val_state["in_memory"] else "read from disk at every check"), flush=True)
            run["validation_in_memory"] = val_state["in_memory"]
            run["validation_memory_bytes_estimated"], run["memory_available_bytes"] = need, free
            if val_state["in_memory"]:
                val_state["groups"] = list(val_groups(val_files, settings, dirty, args.jobs))
        groups = val_state["groups"] if val_state["in_memory"] else val_groups(val_files, settings, dirty, args.jobs)
        return validate_fast(model, groups, settings, device, table, compiled, rel_floor)

    lens = [n for _, n in train_files]
    if args.variant == "windowed":
        n_examples = sum(lens)
        per_update = T["batch_windowed"]
        pad, batches = T["window"], windowed_batches
    else:
        n_examples = sum(n_sequences(n, T["seq_len"], T["warmup"]) for n in lens)
        per_update = T["batch_stateful"]
        pad, batches = 1, (stateful_batches_fast if fast else stateful_batches)
        short = sum(n < T["warmup"] + T["seq_len"] for n in lens)
        print(f"{short} of {len(lens)} training files are shorter than warmup + seq_len and give no sequence")
    if n_examples == 0:
        ap.error("no training example in these files")
    groups = -(-len(train_files) // args.files_in_memory)
    updates_per_epoch_about = -(-n_examples // per_update) + groups - 1   # each group can end with one short batch
    print(f"{args.variant}, {args.history} history, hidden {args.hidden}"
          f"{', gain normalization (alpha %g, floor %g, ceiling %g)' % (N['alpha'], N['floor'], N['ceiling']) if args.norm else ''}: "
          f"{sum(p.numel() for p in model.parameters())} weights; "
          f"{len(train_files)} training files, {sum(lens)} samples, {n_examples} examples per epoch, "
          f"about {updates_per_epoch_about} updates per epoch; "
          f"{len(val_files)} validation files, {sum(n for _, n in val_files)} samples x {S} settings", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path(__file__).resolve().parent
    run = {"command": " ".join(sys.argv), "timing_run": timing,
           "variant": args.variant, "history": args.history, "config": config,
           "training_settings": T, "norm_settings": N,
           "training_loss": "error energy / signal energy per sequence" if args.norm else "mean squared error",
           "training_loop": ("variant B (handoff_2026-11-28, 5d): forward_fast in chunks of %d steps, zoneout mask drawn per call, "
                             "conditioning built on the device, loss read at validation checks" % gp.FAST_CHUNK) if fast
                            else "as before 2026-11-28",
           "compiled": compiled, "optimizer_fused": bool(fast and device.type == "cuda"),
           "best_check_chosen_by": "val_loss_relative" if args.norm else "val_loss",
           "files_in_memory": args.files_in_memory, "device": args.device, "jobs": args.jobs,
           "train_dir": args.train_dir, "val_dir": args.val_dir,
           "n_train_files": len(train_files), "n_val_files": len(val_files),
           "train_samples": sum(lens), "val_samples": sum(n for _, n in val_files),
           "examples_per_epoch": n_examples, "settings": settings,
           "dataset": {"predictor": ts["predictor"], "coefs_sha256": ts["coefs_sha256"],
                       "train_run_json_sha256": sha256(Path(args.train_dir) / "_run.json"),
                       "val_run_json_sha256": sha256(Path(args.val_dir) / "_run.json"),
                       "train_source_sha256": ts["source_sha256"], "val_source_sha256": vs["source_sha256"]},
           "source_sha256": {s: sha256(src_dir / s) for s in SOURCES},
           "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__), "numpy": np.__version__,
                        "cuda_device": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
           "started_utc": utc(), "ended_utc": None, "reason_ended": None, "best": None}
    run_json, checks_csv = out_dir / "_run.json", out_dir / "_checks.csv"
    run_json.write_text(json.dumps(run, indent=1))
    names = [f"{q}_{b}" for q, b in settings]
    fields = (["check", "updates", "epoch", "lr", "train_loss", "val_loss", "val_loss_relative", "new_best", "clipped_fraction",
               "train_seconds", "read_seconds", "val_seconds"]
              + [f"val_mse_{n}" for n in names] + [f"val_gain_db_{n}" for n in names])
    if not timing:
        with open(checks_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    updates = check = 0
    best, since_best, since_cut, lr = float("inf"), 0, 0, T["lr"]
    acc = {"loss": 0.0, "n": 0, "clipped": 0, "train_s": 0.0, "read_s": 0.0, "files": 0}
    reason = None

    def do_check(epoch):
        """Validate, write the row, keep the weights if best, apply the schedule.
        Returns the reason to stop, or None."""
        nonlocal check, best, since_best, since_cut, lr
        check += 1
        t = time.time()
        val_loss, per, val_rel = val_summary(*run_validation(), settings)
        val_s = time.time() - t
        chosen = val_rel if args.norm else val_loss              # the loss the schedule and best.pt go by (file header)
        new_best = chosen < best                                 # strictly lower
        row = {"check": check, "updates": updates, "epoch": epoch, "lr": lr,
               "train_loss": float(acc["loss"]) / max(1, acc["n"]), "val_loss": val_loss, "val_loss_relative": val_rel,   # float(): a --norm run sums on the device
               "new_best": int(new_best),
               "clipped_fraction": float(acc["clipped"]) / max(1, acc["n"]),
               "train_seconds": acc["train_s"], "read_seconds": acc["read_s"], "val_seconds": val_s}
        row.update({f"val_mse_{n}": per[n]["mse"] for n in names})
        row.update({f"val_gain_db_{n}": per[n]["gain_db"] for n in names})
        with open(checks_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        print(f"check {check}: {updates} updates, epoch {epoch}, lr {lr:g}, train loss {row['train_loss']:.6g}, "
              f"val loss {val_loss:.6g}, relative {val_rel:.6g}{' (best)' if new_best else ''}, clipped {row['clipped_fraction']:.2f}, "
              f"val {val_s:.0f} s", flush=True)
        acc.update(loss=0.0, n=0, clipped=0, train_s=0.0, read_s=0.0, files=0)
        if not (np.isfinite(val_loss) and np.isfinite(val_rel)):
            return "error: the validation loss is not a finite number"
        if new_best:
            best, since_best, since_cut = chosen, 0, 0
            run["best"] = {k: row[k] for k in ("check", "updates", "epoch", "lr", "train_loss", "val_loss", "val_loss_relative")}
            run["best"]["per_setting"] = per
            info = {k: run[k] for k in run if k not in ("ended_utc", "reason_ended")}
            part = out_dir / "best.pt.part"                      # written beside best.pt and moved over it in one step, so a run that is
            gp.save_checkpoint(part, model, config,              #   killed during the save leaves the earlier best.pt whole (the
                               json.loads(json.dumps(info)))    #   .part + os.replace pattern of make_gru_dataset.py). plain types only, so torch.load's safe mode reads it back
            os.replace(part, out_dir / "best.pt")
            run_json.write_text(json.dumps(run, indent=1))
            return None
        since_best += 1
        since_cut += 1
        if since_best >= T["stop_patience"]:
            return f"stopped early: {T['stop_patience']} checks without a new best"
        if since_cut >= T["lr_patience"]:
            lr *= T["lr_factor"]
            for g in opt.param_groups:
                g["lr"] = lr
            since_cut = 0
        return None

    try:
        epoch = 0
        while reason is None:
            epoch += 1
            order = rng.permutation(len(train_files))            # a new file order every epoch
            for g0 in range(0, len(order), args.files_in_memory):
                t = time.time()
                jobs = [train_files[i] + (settings, dirty) for i in order[g0:g0 + args.files_in_memory]]
                with ThreadPool(args.jobs) as tp:
                    pool = Pool(tp.map(load_file, jobs), pad, S, dirty)
                acc["read_s"] += time.time() - t
                acc["files"] += len(jobs)                        # the files read_s covers, over every group read so far
                t = time.time()
                for batch in batches(pool, rng, settings, T):
                    if fast:                                     # nothing is read from the device here (file header, "no read per update")
                        full = len(batch[0]) == T["batch_stateful"]            # a short last batch runs uncompiled: a new batch size would be compiled anew
                        loss, norm = train_step_fast(model, opt, batch, table, T, device, norm_floor, compiled and full)
                        acc["loss"] = acc["loss"] + loss
                        acc["clipped"] = acc["clipped"] + (norm > T["clip_norm"])
                    else:
                        loss, norm = train_step(model, opt, batch, args.variant, T, device, norm_floor)
                        acc["loss"] += loss
                        acc["clipped"] += norm > T["clip_norm"]
                    updates += 1
                    acc["n"] += 1
                    if not fast and not np.isfinite(loss):
                        reason = "error: the training loss is not a finite number"
                        break
                    if timing and fast and updates == TIMING_SKIP:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        skip_train_s = acc["train_s"] + (time.time() - t)        # time in updates so far (it includes compiling); file reading is not in it
                    if timing and updates >= args.time_updates:
                        if device.type == "cuda":
                            torch.cuda.synchronize()             # the GPU has finished its work before the time is taken below
                        reason = "timing run"
                        break
                    if not timing and updates % T["check_every"] == 0:
                        if fast and not np.isfinite(float(acc["loss"])):          # read here, once per check; this also waits for the GPU, so the time below is right
                            reason = "error: the training loss is not a finite number (sum over the updates since the last check)"
                            break
                        acc["train_s"] += time.time() - t
                        reason = do_check(epoch)
                        if reason is None and check >= T["max_checks"]:
                            reason = f"reached the cap of {T['max_checks']} checks"
                        t = time.time()
                        if reason:
                            break
                acc["train_s"] += time.time() - t
                del pool
                if reason:
                    break
    except KeyboardInterrupt:
        reason = "interrupted by the user"
    except Exception as e:                                       # recorded, then re-raised
        run["reason_ended"], run["ended_utc"] = f"error: {type(e).__name__}: {e}", utc()
        run_json.write_text(json.dumps(run, indent=1))
        raise

    if reason == "timing run":
        n, s_up = acc["n"], acc["train_s"] / acc["n"]
        t = time.time()
        val_loss, _, val_rel = val_summary(*run_validation(), settings)
        val_s = time.time() - t
        extra = {}
        if fast:
            t = time.time()
            val_summary(*run_validation(), settings)             # a second pass: nothing left to compile or to read
            extra = {"validation_seconds_second_pass": time.time() - t,
                     "seconds_per_update_after_first_%d" % TIMING_SKIP: ((acc["train_s"] - skip_train_s) / (n - TIMING_SKIP) if n > TIMING_SKIP else None),
                     "train_loss_finite": bool(np.isfinite(float(acc["loss"])))}
        timing_out = {**extra, "updates_timed": n, "seconds_per_update": s_up,
                      "seconds_reading_files": acc["read_s"], "files_read": acc["files"],
                      "updates_per_epoch_about": updates_per_epoch_about,
                      "hours_per_epoch_training_about": updates_per_epoch_about * s_up / 3600,
                      "validation_seconds": val_s, "validation_files": len(val_files),
                      "validation_loss_after_timing": val_loss, "validation_loss_relative_after_timing": val_rel,
                      "train_loss_mean": float(acc["loss"]) / n, "clipped_fraction": float(acc["clipped"]) / n}
        (out_dir / "_timing.json").write_text(json.dumps(timing_out, indent=1))
        run["timing"] = timing_out
        print(f"\ntiming: {n} updates, {s_up:.3f} s per update (the first updates include start-up), "
              f"{acc['read_s']:.1f} s to read {timing_out['files_read']} files\n"
              f"one epoch over {len(train_files)} files: about {updates_per_epoch_about} updates, "
              f"about {timing_out['hours_per_epoch_training_about']:.2f} h of updates, file reading not included\n"
              f"one validation pass over {len(val_files)} files: {val_s:.1f} s (loss {val_loss:.6g})")
        if fast:
            after = extra["seconds_per_update_after_first_%d" % TIMING_SKIP]
            print(f"variant B: {'no figure' if after is None else format(after, '.4f') + ' s'} per update after the first {TIMING_SKIP} updates; "
                  f"second validation pass {extra['validation_seconds_second_pass']:.1f} s (all times wall clock time)")
    run["reason_ended"], run["ended_utc"], run["updates"], run["checks"] = reason, utc(), updates, check
    run_json.write_text(json.dumps(run, indent=1))
    print(f"\n{reason}. {updates} updates, {check} checks. Record: {run_json}"
          + (f"\nbest check: {run['best']['check']} (val loss {run['best']['val_loss']:.6g}), weights in {out_dir / 'best.pt'}"
             if run["best"] else ""))
    if reason.startswith("error"):
        sys.exit(1)


if __name__ == "__main__":
    main()
