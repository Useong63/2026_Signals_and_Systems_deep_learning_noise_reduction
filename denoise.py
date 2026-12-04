#!/usr/bin/env python3
"""Course Round 2 inference: preserve filenames and exact 3 s waveform layout."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import correlate, correlation_lags
from weights import check_weights

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor_mpsenet"
sys.path.insert(0, str(VENDOR))
from env import AttrDict
from models.model import MPNet
from transforms import mag_pha_stft, mag_pha_istft

RATE, LENGTH = 16000, 48000

def align(m,d):
    # Small clock offset, fitted only to model outputs (no clean reference).
    co=correlate(m,d,mode='full',method='fft'); lags=correlation_lags(len(m),len(d),'full')
    ix=np.flatnonzero(abs(lags)<=160)
    lag=int(lags[ix[np.argmax(abs(co[ix]))]])
    aligned=np.zeros_like(m)
    if lag>=0:
        aligned[:len(m)-lag]=m[lag:]
    else:
        aligned[-lag:]=m[:len(m)+lag]
    gain=np.dot(aligned,d)/max(np.dot(aligned,aligned),1e-9)
    if abs(gain)<.25 or abs(gain)>4.:
        return d,lag
    return aligned*np.float32(gain),lag

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=ROOT / "input")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "output")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    out = args.output_dir.resolve()
    inp = args.input_dir.resolve()
    if inp == out:
        parser.error("input and output directories must differ")
    files = sorted(f for f in inp.iterdir() if f.is_file() and f.suffix.lower() == ".wav")
    if not files:
        parser.error(f"No WAV files in {inp}")
    if out.exists() and any(f.suffix.lower() == ".wav" for f in out.iterdir()):
        parser.error(f"Output already contains WAV files; use an empty folder: {out}")
    formats = [sf.info(f) for f in files]
    for f, info in zip(files, formats):
        if info.samplerate != RATE or info.channels != 1 or info.frames != LENGTH or info.format != "WAV":
            parser.error(f"{f.name}: expected mono WAV, {RATE} Hz, {LENGTH} samples")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    check_weights()
    from clearvoice import ClearVoice
    from unittest.mock import patch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(args.threads)
    ckpt = VENDOR / "best_ckpt" / "g_best_dns"
    expected = (VENDOR / "best_ckpt" / "SHA256.txt").read_text().strip()
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Checkpoint SHA256 mismatch")
    cfg = AttrDict(json.loads((VENDOR / "best_ckpt" / "config.json").read_text()))
    spec = cfg.n_fft, cfg.hop_size, cfg.win_size, cfg.compress_factor
    model = MPNet(cfg).to(device).eval()
    model.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu")["generator"])
    os.chdir(ROOT)  # ClearVoice 0.1.2 resolves checkpoint_dir from cwd.
    if device == "cpu":
        with patch.object(torch.backends.mps, "is_available", return_value=False):
            moss = ClearVoice(task="speech_enhancement", model_names=["MossFormerGAN_SE_16K"])
    else:
        moss = ClearVoice(task="speech_enhancement", model_names=["MossFormerGAN_SE_16K"])
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for f, info in zip(files, formats):
            wave, _ = sf.read(f, dtype="float32")
            if not bool(np.isfinite(wave).all()):
                raise ValueError(f"Input contains invalid samples: {f.name}")
            x = torch.from_numpy(wave).to(device)
            rms = x.square().mean().sqrt()
            y = wave
            if float(rms) > 1e-8:
                mag, pha, _ = mag_pha_stft((x / rms)[None, :], *spec)
                amp, phase, _ = model(mag, pha)
                y = (mag_pha_istft(amp, phase, *spec)[0] * rms).cpu().numpy()
                m = np.asarray(moss(wave[None, :]), dtype="float32").reshape(-1)
                if m.shape != (LENGTH,) or not np.isfinite(m).all():
                    raise ValueError(f"Invalid MossFormer output for {f.name}")
                y = .75 * np.clip(y, -1, 32767/32768) + .25 * align(m, np.clip(y, -1, 32767/32768))[0]
            if y.shape != (LENGTH,) or not bool(np.isfinite(y).all()):
                raise ValueError(f"Invalid output for {f.name}")
            end = 32767 / 32768 if info.subtype == "PCM_16" else 1.0
            output = out / f.name
            sf.write(output, np.clip(y, -1, end), RATE, subtype=info.subtype, format="WAV")
            saved = sf.info(output)
            assert (saved.samplerate, saved.channels, saved.frames, saved.subtype) == (RATE, 1, LENGTH, info.subtype)
    assert {x.name for x in out.iterdir() if x.suffix.lower() == ".wav"} == {x.name for x in files}
    print(f"Completed: {len(files)} WAV files on {device}")

if __name__ == "__main__":
    main()
