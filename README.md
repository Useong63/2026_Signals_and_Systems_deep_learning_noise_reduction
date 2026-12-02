# 딥러닝 음성 잡음 제거 (2026 신호 및 시스템 2차 챌린지)

대규모 데이터로 학습된 공개 사전학습 모델 **MP-SENet**과 **MossFormerGAN**의 복원 파형을 0.5 : 0.5로 평균하는 앙상블입니다.
**학습 없이** `weights/`의 가중치만 불러와 `input/`의 noisy 음성을 처리합니다. 추론 중 인터넷 다운로드는 하지 않습니다.

| 구성 | 검증 평균 PESQ-WB (164개) |
| :--- | ---: |
| **제출: MP-SENet 0.5 + MossFormerGAN 0.5** | **3.2368** |
| MossFormerGAN_SE_16K 단독 | 3.1351 |
| MP-SENet (DNS) 단독 | 3.0468 |
| 참고: 이전 제출 (배포 데이터로 직접 학습한 모델 5개 앙상블) | 2.8194 |
| 참고: noisy 입력 | 1.3947 |

## 실행 환경

- Python 3.10 이상 (3.13에서 확인)
- 패키지 설치: `pip install -r requirements.txt`
- **실행 시간:** MossFormerGAN은 CPU에서 파일당 약 13초 걸립니다 (483개 기준 약 1시간 45분). GPU가 있으면 사용을 권장합니다.

## 추론 실행 (input/ → output/)

1. 테스트 WAV(16 kHz 모노)를 `input/` 폴더에 넣습니다.
2. 저장소 최상위 폴더에서 실행합니다.

```
python inference.py
```

3. `output/` 바로 아래에 입력과 **같은 파일명, 16 kHz 모노, 같은 표본 수**로 저장됩니다.

**노트북으로 실행할 때:** `deep_learning_noise_reduction.ipynb`를 저장소 최상위 폴더에서 열고 위에서부터 모든 셀을 실행합니다. `inference.py`와 같은 함수를 사용합니다.

모든 경로는 `inference.py`의 위치를 기준으로 정해지므로 **절대 경로를 수정할 필요가 없습니다.**
다른 폴더를 쓰려면 `python inference.py --input 경로 --output 경로`로 지정합니다.

## 가중치 위치

| 모델 | 경로 |
| :--- | :--- |
| MP-SENet (DNS) | `weights/mpsenet_dns/` (`config.json`, `model.safetensors`) |
| MossFormerGAN_SE_16K | `weights/clearvoice/checkpoints/MossFormerGAN_SE_16K/` |
| 앙상블 구성과 비중 | `weights/ensemble.json` |

ClearVoice는 실행 폴더의 `checkpoints/<모델 이름>`에서 가중치를 찾고, 없을 때만 내려받습니다.
`inference.py`는 `weights/clearvoice/`를 실행 폴더로 지정해 저장소 안의 가중치를 사용합니다.

## 모델 구성과 선택 근거

| 모델 | 구조 | 학습 데이터 (원저자) | 앙상블 비중 |
| :--- | :--- | :--- | ---: |
| MP-SENet | Conformer 기반 인코더·디코더, 크기와 위상 스펙트럼을 병렬로 복원 | DNS Challenge | 0.5 |
| MossFormerGAN_SE_16K | MossFormer 기반 음성 향상 모델 (GAN 학습) | ClearerVoice-Studio 공개 학습 데이터 | 0.5 |

- **선택 근거:** 첫 제출(배포 데이터 1,296쌍으로 직접 학습한 모델 앙상블)은 검증 2.8194였지만 히든 테스트에서 약 1.7이었습니다. 처음 보는 음성과 잡음에 약했던 것으로 판단해, 대규모·다양한 데이터로 학습된 사전학습 모델로 바꿨습니다.
- **비중:** MP-SENet 비중 0.3~0.7을 검증셋에서 비교했습니다 (3.2196, 3.2316, **3.2368**, 3.2331, 3.2203). 최고점이면서 두 모델을 균형 있게 쓰는 0.5를 골랐습니다.
- 두 모델 모두 **미세조정 없이** 원저자 가중치를 그대로 사용했습니다.

## 외부 자료 출처

| 자료 | 출처 | 버전 | 적용 방식 |
| :--- | :--- | :--- | :--- |
| MP-SENet 모델 | Lu et al., "Explicit Estimation of Magnitude and Phase Spectra in Parallel for High-Quality Speech Enhancement" (arXiv:2308.08926), https://github.com/yxlu-0102/MP-SENet | — | 모델 구조 |
| MP-SENet 추론 패키지 | `MPSENet` (PyPI), MIT 라이선스 | 1.0.3 | 추론 코드 |
| MP-SENet 가중치 | Hugging Face `JacobLinCool/MP-SENet-DNS` (원저자의 DNS Challenge 체크포인트), MIT 라이선스 | 내려받은 날짜를 적으세요 | 그대로 사용 |
| MossFormerGAN 모델·추론 패키지 | ClearerVoice-Studio (Alibaba), `clearvoice` (PyPI) | 0.1.2 | 추론 코드 |
| MossFormerGAN 가중치 | ClearVoice가 Hugging Face에서 자동으로 내려받은 `MossFormerGAN_SE_16K` 체크포인트 | 내려받은 날짜를 적으세요 | 그대로 사용 |

<!-- 각 가중치의 라이선스는 모델 페이지에서 확인해 적으세요. -->

## 이전 실험 (직접 학습한 모델)

배포 데이터로 직접 학습한 모델(CRM-BiLSTM, DPCRN)과 학습 노트북은 `training/`에 보관했습니다. 최종 제출에는 사용하지 않습니다.
