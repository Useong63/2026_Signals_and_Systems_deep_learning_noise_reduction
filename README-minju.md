# 조민주 모델 · 신호 및 시스템 2차 챌린지: 음성 잡음 제거

**제출 버전:** 원본 MP-SENet DNS 75% + MossFormerGAN SE 16K 25%. 별도 학습 없이 공개 사전학습 가중치로 추론하며, 수업 Validation 음성을 학습한 실험의 가중치는 사용하지 않습니다.

## 재현 방법
저장소의 main 브랜치를 **Code → Download ZIP**으로 받은 뒤 압축을 풀고, Python 3.11 또는 3.12 가상환경에서 실행합니다. CPU 실행을 검증했습니다. `input` 폴더를 만들고 채점용 WAV를 넣으세요.
```sh
python -m pip install -r requirements-minju.txt
python weights.py
python denoise.py --input_dir input --output_dir output --device cpu
```
입력: 16 kHz, 모노, 48,000샘플 WAV. 출력: 동일 파일명·샘플레이트·채널·샘플 수·WAV subtype. 비어 있는 출력 폴더를 사용합니다. `weights.py`가 동봉된 원본 코드 압축을 풀고 두 공식 가중치의 고정 버전을 내려받아 SHA-256을 검사합니다. 가중치를 준비한 뒤 추론에 인터넷은 필요하지 않습니다.

## 모델 선택
전체 3초를 분할하지 않고 처리합니다. DNS는 크기·위상을 복원합니다. MossFormer 출력은 DNS 출력에 대해 최대 ±160샘플 지연 및 이득을 맞춘 뒤 두 파형을 고정 비율로 섞습니다. 정답 파형은 추론 과정에서 참조하지 않습니다.

| PESQ-WB | 수업 Valid 164쌍 | ESC-50 90쌍 | 별도 URGENT 24쌍 |
|---|---:|---:|---:|
| 원본 MP-SENet DNS | 3.176 | 2.952 | 3.363 |
| **75:25 제출 조합** | **3.256** | **3.020** | **3.386** |
| 50:50 비교 | 3.263 | 3.032 | 3.358 |

50:50은 수업 Valid 점수가 약간 높지만 별도의 URGENT에서 원본 DNS보다 낮아, 여러 평가셋에서 개선된 75:25를 선택했습니다. ESC-50은 수업 Valid 음성에 별도 잡음을 합성한 것이고, URGENT는 별도 외부 음성 쌍입니다. 사전학습 데이터와 URGENT의 중복은 확인하지 않았습니다. 위 결과는 수업 비공개 테스트 점수가 아닙니다. 수업 Valid에서 원본 MP-SENet DNS의 평균 SNR은 18.23 dB이며, 75:25의 전체 평균 SNR과 청취 결과는 최종 보고서에 별도 측정이 필요합니다.

## 학습·검증 분리

- 추가 학습 비교 실험에서 수업 Train 1,296쌍을 학습용으로 썼고, 일부 실험에서는 외부 잡음을 섞은 합성 페어와 외부 클린 음성으로 만든 페어도 넣었습니다. 학습에 쓴 외부 잡음 파일과 외부 검증 잡음 파일은 분리했습니다. 수업 Valid 164쌍은 아래 검증의 점수를 내는 데만 사용했습니다.
- 외부 검증 90쌍은 수업 Valid의 클린 음성에 **학습용과 다른 잡음 녹음**을 섞어서 만들었습니다. 따라서 잡음 일반화를 보지만, 음성 자체는 수업 Valid와 일부 겹칩니다. 외부 24쌍은 음성과 잡음이 별도로 제공되는 클린/노이즈드 쌍입니다.
- 별도 파일럿에서 Valid를 학습에 넣어본 가중치는 최종 조합에 사용하지 않았습니다. 최종 조합은 공개 사전학습 가중치를 그대로 사용하며 학습 결과와 비교해 선택했습니다.

## 저장소 구성
- `denoise.py`: 폴더 단위 WAV 추론
- `weights.py`: 공식 가중치 다운로드와 무결성 확인, 동봉 모델 코드 압축 해제
- `requirements-minju.txt`: 실행 의존성
- `vendor_mpsenet.zip`: 구성 파일 및 MIT 고지가 포함된 MP-SENet 추론 소스

## 출처
- [MP-SENet](https://github.com/yxlu-0102/MP-SENet/tree/89932cfe90d1dacb8e170e4a331d762462c21792), Ye-Xin Lu, Yang Ai, Zhen-Hua Ling. 공식 DNS 체크포인트 사용. MIT 고지는 `vendor_mpsenet.zip`에 보존. 동봉 코드에서 추론에 필요 없는 학습 함수는 제외했습니다.
- [MossFormerGAN SE 16K 공식 가중치](https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K/tree/dcb1b20e1e44d435090072ab9b223c792ea1f624), Apache-2.0. ClearVoice 0.1.2 의존성으로 사용. 가중치 원본은 `python weights.py`로 받습니다.
- [ESC-50](https://github.com/karolpiczak/ESC-50), [URGENT 2024](https://urgent-challenge.github.io/). 이 저장소에는 수업 WAV, 외부 데이터, 출력 음성, 계정 정보가 포함되지 않습니다.
