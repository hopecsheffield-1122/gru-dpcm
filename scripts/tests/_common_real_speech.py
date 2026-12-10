"""Shared by test_lpc_predictor.py and test_gru_predictor.py: where the code
and the speech file are, and the one round-trip check both files use.
Not a test file itself (pytest only collects test_*.py)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

_HERE = Path(__file__).resolve().parent
_CANDIDATES = [_HERE.parent / "src", _HERE.parent / "scripts" / "src"]
SRC = next((c for c in _CANDIDATES if (c / "dpcm_structure.py").exists()), None)
if SRC is None:
    raise FileNotFoundError("dpcm_structure.py not found in: " + ", ".join(str(c) for c in _CANDIDATES))
sys.path.insert(0, str(SRC))
REPO = SRC.parent.parent

# The file named in the example commands at the top of dpcm_structure.py.
WAV = REPO / "data" / "wav8k" / "dev-clean" / "84" / "121123" / "84-121123-0000.wav"
BITS = (2, 3, 4, 5)


def read_speech():
    """(fs, int16 samples) of the LibriSpeech file, or a failure naming the path."""
    import pytest
    if not WAV.exists():
        pytest.fail(f"speech file not found: {WAV}")
    fs, raw = wavfile.read(WAV)
    assert fs == 8000 and raw.dtype == np.int16 and raw.ndim == 1, f"{WAV}: expected 8 kHz 16-bit mono"
    assert len(raw) >= 16000 and np.any(raw != 0), f"{WAV}: expected at least 2 s of non-silent audio"
    return fs, raw


def command_line_round_trip(tmp_path, wav_in, quantizer, bits, qflags, qparam, pflags, pspec):
    """Runs the encode command and then the decode command as two separate
    processes (wav -> code file -> wav) and checks every hand-off:
      wav in      int16 / 32768: the command line's codes equal encode()'s
      code file   uint8 codes, one per sample; the header is the full specification
      wav out     same rate and length, int16, equal to round(32768 xr) clipped
    The decode process is given the code file and nothing else.
    Returns (input int16, decoded int16)."""
    import dpcm_structure as ds
    fs, raw = wavfile.read(wav_in)
    x = raw.astype(np.float64) / 32768.0
    code_file, out_wav = tmp_path / "codes.npz", tmp_path / "decoded.wav"
    script = str(SRC / "dpcm_structure.py")
    enc = subprocess.run([sys.executable, script, "encode", str(wav_in), str(code_file), "--quantizer", quantizer,
                          "--bits", str(bits), *qflags, *pflags], cwd=REPO, capture_output=True, text=True)
    assert enc.returncode == 0, enc.stderr
    assert f"{len(raw)} codes" in enc.stdout

    codes, header = ds.read_codes(code_file)
    assert codes.dtype == np.uint8 and len(codes) == len(raw) and int(codes.max()) < 2 ** bits
    assert header == {"fs": int(fs), "quantizer": quantizer, "bits": bits, "qparam": qparam, "predictor": pspec}
    assert np.array_equal(codes, ds.encode(x, quantizer, bits, qparam, pspec))

    dec = subprocess.run([sys.executable, script, "decode", str(code_file), str(out_wav)],
                         cwd=REPO, capture_output=True, text=True)
    assert dec.returncode == 0, dec.stderr
    fs_out, decoded = wavfile.read(out_wav)
    assert fs_out == fs and decoded.dtype == np.int16 and decoded.ndim == 1 and len(decoded) == len(raw)
    xr = ds.decode(codes, quantizer, bits, qparam, pspec)
    assert np.array_equal(decoded, np.clip(np.round(xr * 32768), -32768, 32767).astype(np.int16))
    return raw, decoded
