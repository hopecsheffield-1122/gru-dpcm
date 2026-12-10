"""Prediction gain per file against the file's level: GRU and fixed LPC.

Question it answers (chat_log_2026-11-24.md, section 6c, 17:14; the Step 7
quiet check of the handoff, done per file): does the GRU predict quiet speech
worse than loud speech, in a way the fixed linear predictor does not? A linear
predictor does the same thing at every signal level by construction; a GRU
trained with plain mean squared error need not. The fixed predictor's gain is
the reference for what the level does to the task itself: on a clean history
it does not depend on level, and on a dirty history it falls for quiet files
at coarse fixed steps only because their history is noisier. If the GRU's
gain falls on quiet files by MORE than the fixed predictor's, so that the
difference of the two gains drops with level, gain normalization is called
for by a measurement.

What is computed, for every validation file and every (quantizer, bits)
setting of the dataset:
  level        20 log10 of the RMS of x over the whole file (x in [-1, 1])
  GRU gain     10 log10( sum x^2 / sum (x - xe_gru)^2 ), with xe_gru from the
               checkpoint, in eval mode, fed the history from the dataset
               sample by sample (the same input train_gru.py's validation
               feeds: the GRU is NOT in the coder loop). The history is the
               kind the checkpoint was trained on, read from its record:
               clean (x) or dirty (xr of the setting).
  fixed gain   the same ratio with xe_fixed(n) = sum_k a_k h(n - k), the fixed
               LPC predictor of codec_settings.FIXED on the SAME history h
               (Ch5 p. 112 of Ogunfunmi & Narasimha; zeros before the start
               of the file). For the dirty history this is the fixed coder's
               own closed-loop difference signal, because that coder made xr.
Both predictors see identical inputs, so the difference of the two gains is
the predictors' difference and nothing else. It is a prediction gain, not a
coder SNR.

Files are grouped by level relative to the median level of the files used, in
bands 5 dB wide (the band width is a display choice, not a codec setting).
Per band and setting the script gives the pooled gains (energies summed over
the band's files before the ratio).

Output, under --out-dir (must not exist or must be empty):
  per_file.csv   one row per (file, setting): level, both gains, difference
  by_level.csv   one row per (setting, level band): files, pooled gains
  gain_by_level.png   GRU gain minus fixed gain against level, one panel per
                      quantizer, colour by bits (needs matplotlib; if it is
                      not installed the two csv files are still written and
                      the script says so)
  _run.json      command, checkpoint record, source hashes

Changed 2026-11-28 (Hope's go, 11:27): the checkpoint is loaded with the
ceiling of codec_settings.GRU_NORM when it is gain-normalized, because
gru_predictor.load_checkpoint refuses a normalized checkpoint that records no
ceiling (the two trained before that date). Nothing else is changed.

Any path containing "test-clean" is refused.
Run in the chat that wrote it only on made-up files (a smoke check, not a
test); there its totals were compared with train_gru.validate.

Command (from ~/speech_final; results/checks/... is a suggested name):
  python3 scripts/src/gain_by_level.py --val-dir data/gru_dataset/dev-clean_fixed --n-files 2703 --model results/gru/pilot_stateful_dirty_h48/best.pt --device cuda --jobs 4 --out-dir results/checks/gain_by_level_pilot_stateful_dirty_h48
"""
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
from scipy.signal import lfilter

import codec_settings as cs
import gru_predictor as gp
import train_gru as tg

SOURCES = ("gain_by_level.py", "train_gru.py", "gru_predictor.py", "codec_settings.py")
BAND_DB = 5.0                                                    # width of a level band in the summary; display only


def db(num, den):
    if den <= 0:
        return float("nan") if num <= 0 else float("inf")
    return float(10.0 * np.log10(num / den))


def fixed_error(x, hist, ls, a):
    """Sum of squared error of the fixed LPC predictor per setting.
    xe(n) = sum_k a[k-1] h(n - k), zeros before the file starts."""
    b = np.concatenate([[0.0], a])                               # FIR with no tap at lag 0
    S = ls.shape[0]
    if hist is None:                                             # clean history: the same for every setting
        e = float(np.sum((x.astype(np.float64) - lfilter(b, [1.0], x.astype(np.float64))) ** 2))
        return np.full(S, e)
    xe = lfilter(b, [1.0], hist.astype(np.float64), axis=1)
    return np.sum((x.astype(np.float64)[None] - xe) ** 2, axis=1)


@torch.no_grad()
def gru_errors(model, files, settings, variant, dirty, T, device, threads, a):
    """Per file and setting: GRU error energy and fixed-LPC error energy.
    Returns (err_gru (F, S), err_fixed (F, S), signal energy (F,)), rows in
    the order of `files`. Same inputs and same piecing as train_gru._validate."""
    model.eval()
    S, F = len(settings), len(files)
    err, errf, sig = np.zeros((F, S)), np.zeros((F, S)), np.zeros(F)
    index = {p: i for i, (p, _) in enumerate(files)}
    with ThreadPool(threads) as tp:
        if variant == "windowed":
            w = T["window"]
            for i, (x, hist, ls) in enumerate(tg.read_in_groups(tp, files, settings, dirty)):
                n = len(x)
                xt = torch.from_numpy(x).to(device)
                src = torch.from_numpy(hist).to(device) if dirty else xt[None]
                padded = torch.cat([src.new_zeros(src.shape[0], w), src], dim=1)
                win = padded.unfold(1, w, 1)[:, :n]
                if not dirty:
                    win = win.expand(S, n, w)
                cond = torch.from_numpy(np.stack([gp.conditioning(q, b, ls[k]) for k, (q, b) in enumerate(settings)])
                                        .astype(np.float32)).to(device)
                win, cond = win.reshape(S * n, w), cond.reshape(S * n, -1)
                pred = torch.cat([model(win[j:j + tg.VAL_ROWS_PER_PIECE], cond[j:j + tg.VAL_ROWS_PER_PIECE])
                                  for j in range(0, S * n, tg.VAL_ROWS_PER_PIECE)]).view(S, n)
                err[i] = ((pred - xt) ** 2).double().sum(dim=1).cpu().numpy()
                errf[i] = fixed_error(x, hist, ls, a)
                sig[i] = float(np.sum(x.astype(np.float64) ** 2))
            return err, errf, sig

        order = sorted(files, key=lambda f: -f[1])
        for b0 in range(0, len(order), tg.VAL_FILES_PER_BATCH):
            group = order[b0:b0 + tg.VAL_FILES_PER_BATCH]
            data = tp.map(tg.load_file, [(p, n, settings, dirty) for p, n in group])
            G, Tmax = len(group), group[0][1]
            rows = np.array([index[p] for p, _ in group])
            lens = np.array([n for _, n in group])
            x_all = np.zeros((G, Tmax), dtype=np.float32)
            prev = np.zeros((G, S if dirty else 1, Tmax), dtype=np.float32)
            ls_all = np.zeros((G, S, Tmax), dtype=np.float32)
            for f, (x, hist, ls) in enumerate(data):
                n = len(x)
                x_all[f, :n] = x
                prev[f, :, 1:n] = (hist if dirty else x[None])[:, :n - 1]
                ls_all[f, :, :n] = ls
                errf[rows[f]] = fixed_error(x, hist, ls, a)
                sig[rows[f]] = float(np.sum(x.astype(np.float64) ** 2))
            h = None
            for t0 in range(0, Tmax, tg.VAL_STEPS_PER_PIECE):
                t1 = min(Tmax, t0 + tg.VAL_STEPS_PER_PIECE)
                k = int(np.sum(lens > t0))
                C = t1 - t0
                p = torch.from_numpy(prev[:k, :, t0:t1]).to(device).expand(k, S, C).reshape(k * S, C)
                cond = np.empty((k, S, C, gp.COND_DIM), dtype=np.float32)
                for i, (q, b) in enumerate(settings):
                    cond[:, i] = gp.conditioning(q, b, ls_all[:k, i, t0:t1])
                cond = torch.from_numpy(cond).to(device).reshape(k * S, C, gp.COND_DIM)
                if h is not None:
                    h = h.view(-1, S, h.shape[-1])[:k].reshape(k * S, -1)
                pred, h = model(p, cond, h)
                xt = torch.from_numpy(x_all[:k, t0:t1]).to(device)
                live = torch.from_numpy(np.arange(t0, t1)[None] < lens[:k, None]).to(device)
                e = ((pred.view(k, S, C) - xt[:, None]) ** 2) * live[:, None]
                err[rows[:k]] += e.double().sum(dim=2).cpu().numpy()
    return err, errf, sig


def main():
    ap = argparse.ArgumentParser(description="Prediction gain per file against level: a GRU checkpoint and the fixed LPC predictor.")
    ap.add_argument("--val-dir", required=True, help="make_gru_dataset.py output folder (dev-clean)")
    ap.add_argument("--n-files", required=True, type=int, help="the first N files of that folder (2703 = all of dev-clean)")
    ap.add_argument("--model", required=True, help="checkpoint written by train_gru.py (best.pt)")
    ap.add_argument("--device", required=True, choices=("cpu", "cuda"))
    ap.add_argument("--jobs", required=True, type=int, help="threads for reading files, and PyTorch threads on the cpu")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    for pth in (args.model, args.out_dir):
        if tg.REFUSED in str(pth):
            ap.error(f"{pth}: {tg.REFUSED} is for the final evaluation only")
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    if out_dir.exists() and any(out_dir.iterdir()):
        ap.error(f"{out_dir} is not empty; use another --out-dir")
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda: PyTorch finds no CUDA device")
    if not Path(args.model).is_file():
        ap.error(f"{args.model} not found")

    run, files = tg.read_dataset(args.val_dir, args.n_files, ap)
    settings = [(q, int(b)) for q, b, _ in run["settings"]["settings"]]
    try:                                                         # the ceiling: codec_settings.GRU_NORM, for a gain-normalized checkpoint only
        model, config, info = gp.load_checkpoint(args.model, gp.coder_spec(args.model, cs.gru_norm()["ceiling"]).get("norm_ceiling"))
    except ValueError as e:
        ap.error(str(e))
    if [tuple(s) for s in info["settings"]] != settings:
        ap.error("the checkpoint was trained on other settings than this dataset holds")
    variant, dirty, T = config["variant"], info["history"] == "dirty", info["training_settings"]
    spec = cs.predictor_spec("fixed")                            # the fixed predictor, from codec_settings.py
    if not Path(spec["coefs"]).is_file():
        ap.error(f"{spec['coefs']} not found; run from the repo root")
    with np.load(spec["coefs"]) as z:
        a = np.array(z[spec["key"]], dtype=np.float64)
    if args.device == "cpu":
        torch.set_num_threads(args.jobs)
    device = torch.device(args.device)
    model = model.to(device)

    print(f"{variant}, {info['history']} history, hidden {config['hidden']}, weights of check {info['best']['check']} "
          f"({info['best']['updates']} updates, val loss {info['best']['val_loss']:.6g}); {len(files)} files", flush=True)
    t0 = time.time()
    try:
        err, errf, sig = gru_errors(model, files, settings, variant, dirty, T, device, args.jobs, a)
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    n = np.array([m for _, m in files])
    level = 10.0 * np.log10(np.maximum(sig / n, 1e-30))          # 20 log10 of the RMS
    median = float(np.median(level))
    band = np.floor((level - median) / BAND_DB).astype(int)      # band k covers [k, k + 1) x BAND_DB dB above the median

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_file.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "speaker", "n_samples", "level_db", "level_re_median_db", "quantizer", "bits",
                    "gain_gru_db", "gain_fixed_db", "gru_minus_fixed_db", "signal_energy", "error_gru", "error_fixed"])
        for i, (p, m) in enumerate(files):
            for k, (q, b) in enumerate(settings):
                g, gf = db(sig[i], err[i, k]), db(sig[i], errf[i, k])
                w.writerow([p, Path(p).stem.split("-")[0], m, f"{level[i]:.3f}", f"{level[i] - median:.3f}", q, b,
                            f"{g:.4f}", f"{gf:.4f}", f"{g - gf:.4f}", repr(float(sig[i])), repr(float(err[i, k])), repr(float(errf[i, k]))])
    bands = sorted(set(band.tolist()))
    summary = []
    with open(out_dir / "by_level.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantizer", "bits", "band_from_db_re_median", "band_to_db_re_median", "files",
                    "pooled_gain_gru_db", "pooled_gain_fixed_db", "gru_minus_fixed_db"])
        for k, (q, b) in enumerate(settings):
            for bd in bands:
                m = band == bd
                g, gf = db(sig[m].sum(), err[m, k].sum()), db(sig[m].sum(), errf[m, k].sum())
                w.writerow([q, b, bd * BAND_DB, (bd + 1) * BAND_DB, int(m.sum()), f"{g:.3f}", f"{gf:.3f}", f"{g - gf:.3f}"])
                summary.append((q, b, bd, int(m.sum()), g, gf))

    src_dir = Path(__file__).resolve().parent
    (out_dir / "_run.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "model": args.model,
        "model_sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
        "checkpoint_config": config, "checkpoint_best": info["best"], "history": info["history"],
        "val_dir": args.val_dir, "n_files": len(files), "median_level_db": median, "band_db": BAND_DB,
        "fixed_predictor": spec, "seconds": time.time() - t0,
        "source_sha256": {s: hashlib.sha256((src_dir / s).read_bytes()).hexdigest() for s in SOURCES}}, indent=1))

    print(f"\nmedian file level {median:.1f} dB (RMS {10 ** (median / 20):.4f}); {time.time() - t0:.0f} s")
    print("GRU gain minus fixed-LPC gain, dB, pooled over the files of each level band (level relative to the median):")
    head = "".join(f"{f'{bd * BAND_DB:+.0f}..{(bd + 1) * BAND_DB:+.0f}':>10}" for bd in bands)
    print(f"{'setting':>10}{head}")
    print(f"{'files':>10}" + "".join(f"{int((band == bd).sum()):>10}" for bd in bands))
    for q, b in settings:
        cells = {bd: g - gf for qq, bb, bd, _, g, gf in summary if (qq, bb) == (q, b)}
        print(f"{q + ' ' + str(b):>10}" + "".join(f"{cells[bd]:>10.2f}" for bd in bands))
    print("\nfixed-LPC gain, dB, the same bands (the reference: what the level does to the task itself, on the same history):")
    print(f"{'setting':>10}{head}")
    for q, b in settings:
        cells = {bd: gf for qq, bb, bd, _, g, gf in summary if (qq, bb) == (q, b)}
        print(f"{q + ' ' + str(b):>10}" + "".join(f"{cells[bd]:>10.2f}" for bd in bands))
    print(f"\nwritten: {out_dir / 'per_file.csv'}, {out_dir / 'by_level.csv'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, so no figure was drawn. The csv files are complete.")
        return
    quants = [q for q in gp.QUANT_ORDER if any(qq == q for qq, _ in settings)]
    fig, axes = plt.subplots(1, len(quants), figsize=(4.6 * len(quants), 4.2), sharey=True, squeeze=False)
    for ax, q in zip(axes[0], quants):
        for k, (qq, b) in enumerate(settings):
            if qq != q:
                continue
            d = 10.0 * np.log10(np.maximum(errf[:, k], 1e-300) / np.maximum(err[:, k], 1e-300))   # GRU gain minus fixed gain
            ax.scatter(level - median, d, s=4, alpha=0.5, label=f"{b} bits")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(q)
        ax.set_xlabel("file level relative to the median (dB)")
        ax.grid(True, linewidth=0.3)
    axes[0][0].set_ylabel("GRU gain minus fixed-LPC gain (dB)")
    axes[0][-1].legend(markerscale=3, fontsize=8)
    fig.suptitle(f"{variant}, {info['history']} history, hidden {config['hidden']}, check {info['best']['check']}: "
                 f"prediction gain per dev-clean file, same history for both predictors", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "gain_by_level.png", dpi=150)
    print(f"figure: {out_dir / 'gain_by_level.png'}")


if __name__ == "__main__":
    main()
