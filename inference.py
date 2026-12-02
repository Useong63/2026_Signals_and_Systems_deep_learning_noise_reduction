"""input/의 모든 WAV를 잡음 제거해 output/에 같은 파일명으로 저장합니다.

학습 없이 weights/의 사전학습 가중치만 불러와 추론합니다. 추론 중 인터넷 다운로드는 하지 않습니다.
사용법 (저장소 최상위 폴더에서):
    python inference.py
옵션:
    python inference.py --input 입력폴더 --output 출력폴더 --device cpu
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")      # Hugging Face에 접속하지 않고 로컬 weights/만 사용

import argparse
import inspect
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SAMPLE_RATE = 16_000
# 모든 기본 경로는 이 스크립트가 있는 폴더 기준입니다. 절대 경로를 고칠 필요가 없습니다.
ROOT = Path(__file__).resolve().parent


def fit_length(wave, length):
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    return wave[:length] if len(wave) >= length else np.pad(wave, (0, length - len(wave)))


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class MPSENetMember:
    """사전학습 MP-SENet (DNS Challenge 체크포인트, MIT 라이선스). CPU에서 실행합니다."""
    def __init__(self, weight_dir):
        from MPSENet import MPSENet
        if not (weight_dir / "config.json").is_file():
            raise FileNotFoundError(f"MP-SENet 가중치 폴더가 없습니다: {weight_dir}")
        self.model = MPSENet.from_pretrained(str(weight_dir)).to("cpu").eval()
        parameters = inspect.signature(self.model.forward).parameters
        self.kwargs = {"segment_size": 48000} if "segment_size" in parameters else {}

    @torch.inference_mode()
    def enhance_all(self, waves):
        results = []
        for wave in waves:
            y, sr, _ = self.model(wave.astype(np.float32), **self.kwargs)
            y = y.detach().cpu().numpy() if torch.is_tensor(y) else y
            if sr != SAMPLE_RATE:
                raise ValueError(f"MP-SENet 출력 샘플링 주파수가 {sr} Hz입니다.")
            results.append(fit_length(y, len(wave)))
        return results


class ClearVoiceMember:
    """ClearerVoice-Studio 사전학습 모델 (예: MossFormerGAN_SE_16K, Apache-2.0).

    ClearVoice는 '현재 폴더/checkpoints/<모델 이름>'에서 가중치를 찾고, 없을 때만 내려받습니다.
    그래서 weights/clearvoice/checkpoints/<모델 이름>에 가중치를 넣어 두고, 그 폴더에서 실행합니다.
    """
    def __init__(self, model_name, home_dir):
        if not (home_dir / "checkpoints" / model_name).is_dir():
            raise FileNotFoundError(f"ClearVoice 가중치 폴더가 없습니다: {home_dir / 'checkpoints' / model_name}")
        from clearvoice import ClearVoice
        self.model_name, self.home_dir = model_name, home_dir
        with working_directory(home_dir):
            self.cv = ClearVoice(task="speech_enhancement", model_names=[model_name])

    def enhance_all(self, waves):
        with tempfile.TemporaryDirectory() as tmp:
            in_dir, out_dir = Path(tmp) / "in", Path(tmp) / "out"
            in_dir.mkdir()
            for i, wave in enumerate(waves):
                sf.write(in_dir / f"{i:05d}.wav", wave, SAMPLE_RATE)
            with working_directory(self.home_dir):
                self.cv(input_path=str(in_dir), online_write=True, output_path=str(out_dir))
            found = {p.stem: p for p in out_dir.rglob("*.wav")}
            results = []
            for i, wave in enumerate(waves):
                if f"{i:05d}" not in found:
                    raise RuntimeError(f"{self.model_name} 출력이 없습니다: {i:05d}.wav")
                y, sr = sf.read(found[f"{i:05d}"], dtype="float32")
                if sr != SAMPLE_RATE:
                    raise ValueError(f"{self.model_name} 출력 샘플링 주파수가 {sr} Hz입니다.")
                results.append(fit_length(y, len(wave)))
        return results


def load_ensemble(config_path):
    if not config_path.is_file():
        raise FileNotFoundError(f"앙상블 구성 파일이 없습니다: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    members = []
    for item in config["members"]:
        if item["model"] == "MPSENet":
            model = MPSENetMember(config_path.parent / item["dir"])
        elif item["model"] == "ClearVoice":
            model = ClearVoiceMember(item["model_name"], config_path.parent / item["home"])
        else:
            raise ValueError(f"알 수 없는 모델 종류: {item['model']}")
        members.append((item["name"], model, float(item["weight"])))
    total = sum(weight for _, _, weight in members)
    return [(name, model, weight / total) for name, model, weight in members]


def run(input_dir, output_dir, config_path):
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"입력 폴더가 없습니다: {input_dir}")
    wav_paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
    if not wav_paths:
        raise FileNotFoundError(f"입력 폴더에 WAV 파일이 없습니다: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    infos, waves = [], []
    for path in wav_paths:
        info = sf.info(path)
        if info.samplerate != SAMPLE_RATE or info.channels != 1:
            raise ValueError(f"16 kHz 모노 WAV가 필요합니다: {path.name} ({info.samplerate} Hz, {info.channels}채널)")
        wave, _ = sf.read(path, dtype="float32")
        infos.append(info)
        waves.append(wave)

    members = load_ensemble(Path(config_path).resolve())
    print(f"입력 {len(wav_paths)}개 | 앙상블: " + ", ".join(f"{n} {w:.2f}" for n, _, w in members))

    mixed = [np.zeros(len(wave), dtype=np.float32) for wave in waves]
    for name, model, weight in members:
        print(f"{name} 처리 중...")
        for i, estimate in enumerate(model.enhance_all(waves)):
            mixed[i] += weight * estimate

    for path, info, wave, enhanced in zip(wav_paths, infos, waves, mixed):
        # 입력과 같은 표본 수, 같은 저장 형식(예: PCM_16)으로 저장합니다.
        assert enhanced.shape == wave.shape
        if info.subtype.startswith("PCM"):
            enhanced = np.clip(enhanced, -1.0, 1.0)
        sf.write(output_dir / path.name, enhanced, SAMPLE_RATE, subtype=info.subtype)

    extra = ({p.name for p in output_dir.iterdir() if p.suffix.lower() == ".wav"}
             - {p.name for p in wav_paths})
    if extra:
        print(f"주의: output/에 입력에 없는 WAV {len(extra)}개가 있습니다. 제출 전에 지우세요: {sorted(extra)[:5]}")
    print(f"완료: {len(wav_paths)}개 파일을 {output_dir}에 저장했습니다.")


def main():
    parser = argparse.ArgumentParser(description="사전학습 모델 앙상블 음성 잡음 제거")
    parser.add_argument("--input", type=Path, default=ROOT / "input", help="noisy WAV 폴더")
    parser.add_argument("--output", type=Path, default=ROOT / "output", help="복원 WAV 저장 폴더")
    parser.add_argument("--config", type=Path, default=ROOT / "weights" / "ensemble.json", help="앙상블 구성 파일")
    args = parser.parse_args()
    run(args.input, args.output, args.config)


if __name__ == "__main__":
    main()
