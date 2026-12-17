# π0.5 Efficient VLA — 모델 경량화와 추론 최적화

기존 경량화 기법을 OpenPI의 π0.5에 적용해 추론 시간과 LIBERO 작업 성공률을 비교한 팀 스터디입니다. 저는 **Quantization, Structured Pruning, Vision Token Compression**을, 팀원들은 Knowledge Distillation, SmolVLA 기반 Architecture, CUDA Optimization을 맡았습니다.

## 주요 실험 결과

**아래 지표의 실험 환경** · PyTorch · OpenPI π0.5 · NVIDIA T400 · LIBERO

| **27.9%**<br>정책 추론 지연 감소 | **5.01%**<br>모델 파라미터 감소 | **17.33%**<br>Holdout 행동 RMSE 감소 |
| --- | --- | --- |
| 비활성 카메라 생략<br>CPU–T400 고정 관측 중앙값 **10.363 → 7.471초** | Gemma 언어 FFN p10<br>전체 모델 파라미터 기준 | Action Expert 비균일 마스킹<br>동일 예산, 새 초기 상태 90개 조건 |

세 지표는 비교 기준이 서로 다른 독립 실험에서 얻었습니다. [상세 실험 기록](docs/research_evidence.md)

## 모델 아키텍처와 추론 환경

![CPU의 카메라 필터링, SigLIP, 비전 토큰 처리와 언어 임베딩이 Gemma Prefill에 연결됩니다. 요청마다 KV Cache를 GPU로 한 번 전달하고 Action Expert의 Denoising 10회에 재사용합니다. 각 단계의 최적화 위치를 표시했습니다.](docs/figures/pi05-split-inference.svg)

**CPU Prefill + GPU Denoising**은 기존 CPU–T400 측정 구성이고 Lightweight 서버의 기본 실행 구성입니다. **CPU Prefill**에서는 SigLIP가 만든 이미지 토큰과 언어 토큰을 Gemma가 처리해 KV Cache를 만듭니다. GPU의 Action Expert는 캐시를 한 번 받아 Denoising 10회에 재사용합니다. CPU 프로파일에서 가장 오래 걸린 구간은 캐시 생성이었습니다. [CPU 프로파일](docs/research_evidence.md#통합-이전-cput400-측정)

LIBERO 폐루프 평가는 행동을 일부 실행한 뒤 새 관측으로 다시 추론하는 방식입니다.

## 담당 분야 및 구현 내용

| 영역 | 적용한 방법 |
| --- | --- |
| **Quantization** | 가중치·활성값을 INT8로 바꾼 공개 W8A8 체크포인트를 BitBLAS로 실행했습니다. CPU에서는 Gemma FFN 한 층의 동적 INT8을 실험했습니다. [W8A8](quantization/w8a8/README.md) · [CPU FFN INT8](experiments/cpu_ffn_int8/) |
| **Structured Pruning** | Gemma 언어, SigLIP Vision, Action Expert의 FFN(피드포워드 신경망)에서 중간 채널을 제거했습니다. 마스킹으로 레이어별 민감도를 비교하고 압축 체크포인트 저장·복원 경로를 구현했습니다. [프루닝](pruning/README.md) · [민감도 실험](experiments/ffn_layer_sensitivity/) |
| **Input Token Optimization** | **Vision Input Optimization**은 비활성 카메라를, **Language Token Optimization**은 언어 패딩을 제거합니다. **Vision Token Compression**은 유효 이미지 토큰을 Average·Max Pooling으로 집계하거나 VisionZip으로 선택·병합합니다. [카메라 생략](docs/pytorch_inactive_images.md) · [Pooling](docs/pi05_libero_vision_pooling.md) |

## 경량화 기법별 결과

### Quantization

RTX A6000에서 180개 INT8 Linear의 BitBLAS 실행을 확인했습니다. 초기 비교에서는 FP보다 느렸고 병목은 확인하지 못했습니다. GPU 메모리 절감과 LIBERO 성공률도 미확인입니다. [측정값·초기 오류와 비교 조건](docs/research_evidence.md#w8a8-실행-기록과-기술적-한계)

### Structured Pruning

![Action Expert 마스킹의 균일·비균일 배분 RMSE와 후속 구조적 프루닝 성공률. 새 초기 상태의 RMSE는 0.022276 → 0.018416, 후속 성공은 균일 20/24, 비균일 22/24, Dense 24/24입니다.](docs/figures/action-expert-allocation.svg)

- **Gemma 언어 FFN.** 중간 채널을 약 10% 줄인 p10과 Dense 모두 LIBERO-Spatial에서 **7/7** 성공했습니다. [측정 조건](docs/research_evidence.md#통합-이전-cput400-측정)
- **SigLIP Vision FFN.** 이미지 인코딩은 빨라졌습니다. Gemma 프루닝과 Max Pooling을 더한 구성의 추가 가속은 확인하지 못했습니다. [SigLIP 실험](docs/pi05_libero_vision_ffn.md)
- **Action Expert FFN.** 민감한 층에 채널을 더 남긴 비균일 배분은 마스킹에서 행동 오차를 줄였습니다. 구조적 프루닝에서는 두 배분 모두 GPU 피크 메모리가 **7.8%** 줄었고, 정책 추론은 Dense보다 길었습니다. [동일 예산 비교](docs/research_evidence.md#레이어-민감도와-action-expert-프루닝)

### Input Token Optimization

![CPU–T400 정책 추론 중앙값 비교. 비활성 카메라 생략 10.363 → 7.471초, Gemma 언어 FFN p10 11.799 → 10.855초. 두 비교는 독립 실험입니다.](docs/figures/libero-t400-latency.svg)

오른쪽 손목의 빈 카메라 슬롯을 생략해 Prefix를 **968 → 712토큰**으로 줄였습니다. [CPU–T400 측정](docs/research_evidence.md#통합-이전-cput400-측정)

**Language Padding Trimming**은 후행 패딩을 제거해 Prefix와 KV Cache를 줄이고 유효 토큰은 유지합니다.

| 측정 지표 | 적용 전 | 적용 후 |
| --- | ---: | ---: |
| 정책 추론 중앙값 | 6.221초 | 5.757초 (7.5% 감소) |
| KV Cache 생성 중앙값 | 4.317초 | 3.763초 (12.8% 감소) |
| LIBERO 성공 | 19/20 | 19/20 |

CPU–T400의 p10 + Max Pooling에서 패딩 제거만 바꾼 독립 비교입니다. 다른 실험의 개선율과 합산하지 않습니다. [입력·노이즈 및 평가 조건](docs/research_evidence.md#통합-이전-cput400-측정)

**Average·Max Pooling**은 베이스 시점의 가로 인접 토큰을 합칩니다. p10에서는 Max가 더 빨랐고 둘 다 **29/30** 성공했습니다. 후속 p15 + 패딩 제거 + Max는 **72/80**, 두 시점 Dense는 **78/80**이었습니다. [Pooling 비교](docs/research_evidence.md#lightweight-후보-선택)

![LIBERO-10 Dense와 VisionZip merge128 비교. 평균 요청 지연 9.865 → 8.026초, 성공 39/40 → 32/40, 평균 에피소드 시간 542.9 → 591.5초, 전체 요청 2,029 → 2,681건.](docs/figures/visionzip-closed-loop.svg)

**VisionZip `merge128`**은 베이스 시점만 압축해 전체 이미지 토큰을 **512 → 384개**로 줄였습니다. 요청은 빨라졌지만 재계획이 늘고 성공률은 떨어졌습니다. [실패 사례와 토큰 시각화](docs/research_evidence.md#visionzip-폐루프-평가)

## 최종 경량화 구성

| 기술 | 공유용 `final` 설정 | 선택 이유 |
| --- | --- | --- |
| Gemma Language FFN Pruning | 15% | CPU Prefill의 FFN 폭을 줄이는 후속 p15 후보를 유지했습니다. |
| Inactive Camera Skipping | 켬 · 베이스와 왼쪽 손목 사용 | 비어 있는 카메라의 인코딩과 캐시 슬롯을 생략합니다. |
| Language Padding Trimming | 켬 | 별도 p10 비교에서 캐시 생성이 빨라졌습니다. |
| Vision Token Pooling | 끔 · 이미지 512토큰 | 선별 재평가에서 Max의 LIBERO-10 실패 5건 중 4건을 회복했습니다. |
| CPU–GPU Split Inference | CPU Prefill · GPU Denoising | CPU에서 만든 KV Cache를 GPU의 반복 추론에 재사용합니다. |

VisionZip은 성공률 저하, W8A8은 가속 미확인으로 제외했습니다. `final`의 동일 80조건 평가와 지연은 미확인입니다. [후보별 평가 범위](docs/research_evidence.md#lightweight-후보-선택)

## 실험을 통해 확인한 점

비활성 입력 제거는 유효한 정보를 보존하면서 Prefill 비용을 줄였습니다. 유효 토큰을 압축할 때는 요청 지연과 함께 성공률·재계획 횟수를 봐야 작업에 미치는 영향을 알 수 있었습니다.

## 상세 문서 및 실행 가이드

- [`original`·`final` 실행 및 LIBERO 평가](docs/pi05_libero_lightweight.md) · [OpenPI PyTorch 설정과 체크포인트](README_UPSTREAM.md#pytorch-support)
- [실험별 수치·비교 조건·재현 범위](docs/research_evidence.md)
- [공개 W8A8 다운로드 및 실행](quantization/w8a8/PUBLIC_CHECKPOINT.md) · [GPU 벤치마크 인계](GPU_HANDOFF.md) · [로컬 FP의 CPU 변환](quantization/w8a8/CPU_HANDOFF.md)

Lightweight 서버의 Denoising 장치는 `--device cpu`, `--device cuda`, `--device cuda:N`으로 지정할 수 있습니다. 기본값은 `cuda:0`입니다.

## 참고 자료 및 라이선스

[공식 OpenPI README](README_UPSTREAM.md) · [공식 체크포인트 목록](README_UPSTREAM.md#model-checkpoints) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [VisionZip 논문](https://arxiv.org/abs/2412.04467) · [VisionZip 코드](https://github.com/JIA-Lab-research/VisionZip) · [OpenPI-DuQuant 및 BitBLAS 출처](quantization/w8a8/NOTICE.md)

OpenPI에는 [Apache License 2.0](LICENSE)이 적용됩니다. 모델에는 [Gemma 약관](LICENSE_GEMMA.txt), W8A8 적용 코드에는 [OpenPI-DuQuant 라이선스](quantization/w8a8/LICENSE.openpi_duquant)와 [W8A8 NOTICE](quantization/w8a8/NOTICE.md)를 참조하세요. 서브모듈의 출처와 조건은 [LIBERO 라이선스](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c/LICENSE) 및 [ALOHA 라이선스](https://github.com/Physical-Intelligence/aloha/blob/d1dc83afd89ded4379851257fe5d85632d31d5ec/LICENSE)에 있습니다.

> 수정 고지. 루트 README를 팀 스터디에서 담당한 기술과 실험 중심으로 개편했습니다. [공식 OpenPI README 원문](README_UPSTREAM.md)
