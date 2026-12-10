"""Shared by test_fit_fixed_lpc.py and test_sweeps.py: small synthetic wav files
with a known answer, and a way to run a project script as its own process.
Not a test file itself (pytest only collects test_*.py)."""
import subprocess
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

from _common_real_speech import SRC

# AR(2) with poles at 0.9 exp(+-j pi/4): x(n) = A1 x(n-1) + A2 x(n-2) + e(n)
A1, A2 = 2 * 0.9 * np.cos(np.pi / 4), -0.81


def ar2_int16(n, seed, level=0.1):
    """n samples of the AR(2) above, rms `level` of full scale, as int16."""
    e = np.random.default_rng(seed).standard_normal(n + 500)
    x = lfilter([1.0], [1.0, -A1, -A2], e)[500:]
    return np.round(level * x / np.std(x) * 32768).astype(np.int16)


def write_wavs(folder, lengths, fs=8000, first_seed=0):
    """One wav per length, named so that sorted order is the order given.
    Returns the paths as strings."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, n in enumerate(lengths):
        p = folder / f"syn_{i:02d}.wav"
        wavfile.write(p, fs, ar2_int16(n, first_seed + i))
        paths.append(str(p))
    return paths


def read_float(path):
    return wavfile.read(path)[1].astype(np.float64) / 32768.0


def run_script(name, args, cwd):
    """Runs scripts/src/<name> as a separate process. Returns the CompletedProcess."""
    return subprocess.run([sys.executable, str(SRC / name), *[str(a) for a in args]],
                          cwd=cwd, capture_output=True, text=True)
