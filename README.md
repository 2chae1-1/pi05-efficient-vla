# π0.5 Efficient VLA — Model Compression & Inference Optimization

VLA 모델 경량화를 주제로 진행한 팀 스터디 프로젝트입니다. Quantization, Structured Pruning, Vision Token Compression을 담당해 Physical Intelligence의 공식 OpenPI π0.5 모델 구조와 추론 과정을 분석하고 `pi05_libero` 체크포인트에 경량화 기법을 적용했습니다.

LIBERO 시뮬레이션을 비롯한 실험에서 모델 파라미터 수, 추론 시간, GPU 메모리, 행동 오차, 작업 성공률을 비교해 각 기법의 효과와 한계를 살펴보았습니다. 이 저장소는 제가 담당한 분야의 기술 분석, 구현 과정, 실험 결과를 정리한 개인 프로젝트 기록입니다.

**아래 지표의 실험 환경** · PyTorch · OpenPI π0.5 · NVIDIA T400 · LIBERO

| **27.9%**<br>Policy Latency Reduction | **5.01%**<br>Model Parameter Reduction | **17.33%**<br>Holdout Action RMSE Reduction |
| --- | --- | --- |
| 비활성 카메라 생략<br>CPU–T400 고정 관측 중앙값 **10.363 → 7.471초** | Gemma 언어 FFN p10<br>전체 모델 파라미터 기준 | Action Expert 비균일 마스킹<br>동일 예산, 새 초기 상태 90개 조건 |

세 지표는 각각 독립적인 실험에서 측정했으며 비교 기준이 서로 다릅니다. [상세 실험 기록과 검증 범위](docs/research_evidence.md) · [Lightweight 실행 가이드](docs/pi05_libero_lightweight.md)

## 모델 아키텍처와 분할 추론

![CPU의 카메라 필터링, SigLIP, 비전 토큰 처리와 언어 임베딩이 Gemma Prefill에 연결됩니다. 요청마다 KV Cache를 GPU로 한 번 전달하고 Action Expert의 Denoising 10회에 재사용합니다. 각 단계의 최적화 위치를 표시했습니다.](docs/figures/pi05-split-inference.svg)

실험에 사용한 CPU–GPU 분할 추론에서는 CPU가 관측당 한 번 SigLIP 인코딩과 Gemma Prefill을 실행하고, GPU의 Action Expert가 요청당 한 번 전달받은 KV Cache를 재사용합니다. 비활성 카메라 생략과 후행 패딩 제거는 Prefix를 줄이는 관련 추론 최적화입니다. 초기 CPU 프로파일에서 KV Cache 생성 구간의 중앙값이 **7.277초**로 측정돼 Prefix 길이와 Gemma FFN을 우선 살펴봤습니다. 도식에는 공유용 설정과 별도로 평가한 압축 후보의 적용 위치도 표시했습니다. [CPU 프로파일](docs/research_evidence.md#통합-이전-cput400-측정) · [카메라 처리](docs/pytorch_inactive_images.md) · [분할 추론 계측](experiments/visionzip/split_t400_timed.py)

## 담당 분야 및 구현 내용

| 담당 분야 | 기술 분석 및 실험 |
| --- | --- |
| **Quantization** | W8A8의 출력 채널별 INT8 가중치와 동적 INT8 활성값 양자화를 분석했습니다. 공개 π0.5 W8A8 체크포인트의 180개 Linear 계층을 Strict Load하고, OpenPI-DuQuant를 참고해 BitBLAS 실행 경로를 통합했습니다. 초기 커널 준비에서 `torch_func` 오류가 발생했고, 후속 RTX A6000 실행에서는 180개 INT8 계층의 실제 커널 호출이 기록됐습니다. CPU에서는 별도로 Gemma FFN 한 층의 동적 INT8 실험을 진행했습니다. [W8A8 실행 경로](quantization/w8a8/README.md) · [공개 체크포인트](quantization/w8a8/PUBLIC_CHECKPOINT.md) · [CPU FFN INT8](experiments/cpu_ffn_int8/) |
| **Structured Pruning** | Gemma 언어 FFN, SigLIP Vision FFN, Action Expert FFN에 구조적 프루닝을 적용했습니다. 1,080개 조건의 Layer-wise Sensitivity Analysis를 바탕으로 Action Expert의 동일 제거 예산에서 균일·비균일 배분을 비교했습니다. Gemma와 Action Expert용 압축 체크포인트 저장·복원 경로는 소형 CPU 모델로 검증했습니다. [FFN 프루닝 및 복원](pruning/README.md) · [SigLIP FFN](docs/pi05_libero_vision_ffn.md) · [레이어 민감도](experiments/ffn_layer_sensitivity/) |
| **Vision Token Compression** | Average·Max Pooling을 비교하고 VisionZip 기반 토큰 선택·병합을 적용했습니다. SigLIP Attention을 바탕으로 선택 토큰과 병합 기준점을 시각화하고, 압축에 따른 행동 변화와 LIBERO 작업 성공률을 분석했습니다. [Pooling 비교](docs/pi05_libero_vision_pooling.md) · [VisionZip 실험](experiments/visionzip/) · [행동 비교와 토큰 시각화](docs/research_evidence.md#visionzip-폐루프-평가) |

팀의 다른 구성원은 Knowledge Distillation, SmolVLA 기반 Architecture Optimization, CUDA Optimization을 담당했습니다.

폐루프 평가에는 LIBERO를 사용했고, 토큰 압축과 W8A8 경로에는 각각 VisionZip과 OpenPI-DuQuant 및 BitBLAS를 참고했습니다. [OpenPI 원문](README_UPSTREAM.md) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [VisionZip 논문](https://arxiv.org/abs/2412.04467) · [VisionZip 코드](https://github.com/JIA-Lab-research/VisionZip) · [W8A8 출처](quantization/w8a8/NOTICE.md)

## 주요 실험 결과 및 최적화 방향

### 고정 관측에서 추론 비용 절감

![CPU–T400 정책 추론 중앙값 비교. 비활성 카메라 생략 10.363 → 7.471초, Gemma 언어 FFN p10 11.799 → 10.855초. 두 비교는 독립 실험입니다.](docs/figures/libero-t400-latency.svg)

비활성 카메라를 SigLIP 앞에서 생략한 비교에서는 Prefix가 **968 → 712토큰**으로 줄었습니다. Gemma 언어 FFN p10은 입출력 폭을 유지하며 중간 채널을 제거했고, 별도 LIBERO-Spatial 비교에서 Dense와 p10 모두 **7/7** 성공했습니다. 후행 패딩 제거와 SigLIP FFN의 결과도 상세 기록에서 확인할 수 있습니다. [CPU–T400 비교 조건과 결과](docs/research_evidence.md#통합-이전-cput400-측정)

### VisionZip의 요청 지연과 폐루프 비용

![LIBERO-10 Dense와 VisionZip merge128 비교. 평균 요청 지연 9.865 → 8.026초, 성공 39/40 → 32/40, 평균 에피소드 시간 542.9 → 591.5초, 전체 요청 2,029 → 2,681건.](docs/figures/visionzip-closed-loop.svg)

`merge128`은 베이스 시점의 토큰만 선택·병합해 전체 이미지 토큰을 **512 → 384개**로 줄였습니다. 모드당 40회 평가에서 요청 지연은 **18.6% 감소**했지만 재계획 요청과 평균 에피소드 시간이 늘고 성공률이 떨어졌습니다. 폐루프 사용 여부는 요청 지연과 함께 작업 성공률 및 에피소드 비용으로 판단했습니다. [평가 조건·실패 사례·토큰 시각화](docs/research_evidence.md#visionzip-폐루프-평가)

### Action Expert의 동일 예산 채널 배분

![Action Expert 마스킹의 균일·비균일 배분 RMSE와 후속 구조적 프루닝 성공률. 새 초기 상태의 RMSE는 0.022276 → 0.018416, 후속 성공은 균일 20/24, 비균일 22/24, Dense 24/24입니다.](docs/figures/action-expert-allocation.svg)

마스킹에서 민감도가 높았던 층에 더 많은 채널을 남겨 Holdout 행동 RMSE를 **17.33%** 줄였습니다. 후속 구조적 프루닝에서 두 배분 모두 Dense보다 GPU 피크 메모리가 **7.8% 감소**했으며, 전체 정책 추론 시간은 Dense보다 길었습니다. 이후 지연 최적화는 CPU Prefill과 언어 FFN에 우선순위를 뒀습니다. [동일 예산 배분과 후속 평가](docs/research_evidence.md#레이어-민감도와-action-expert-프루닝)

### 토큰 Pooling을 제외한 Lightweight 설정

- **초기 후보 선정.** 두 시점의 Dense 파일럿에서는 Avg Pooling의 지연이 더 짧았고, Max Pooling은 기존 성공 6건을 모두 유지했습니다. p10에서는 Max가 Avg보다 정책 지연 중앙값이 **11.5%** 짧았고 두 모드 모두 **29/30** 성공해 Max를 후속 후보에 사용했습니다. [Avg·Max 비교](docs/research_evidence.md#lightweight-후보-선택)
- **후속 평가.** 80조건에서 두 시점 Dense는 **78/80**, p15 + 패딩 제거 + Max는 **72/80**이었습니다. Pooling을 끈 p15 후보는 선별 재평가에서 Max의 LIBERO-10 실패 **5건 중 4건**을 회복했습니다. 공유용 `final` 설정은 **Gemma 언어 FFN p15 · 후행 패딩 제거 · 유효 카메라 2개 · Pooling OFF**입니다. 동일 80조건 평가와 해당 설정의 지연은 미확인입니다. [후보별 실험 기록](docs/research_evidence.md#lightweight-후보-선택) · [실행 가이드](docs/pi05_libero_lightweight.md)

## 재현과 검증 범위

공식 PyTorch 설정과 체크포인트를 준비한 뒤 Lightweight 가이드에서 `original`과 `final`의 실행·평가 절차를 확인할 수 있습니다. 통합 설정과 과거 VisionZip·민감도 실험은 이산 상태 입력 설정이 다르므로 재현 시 프롬프트 구성을 확인해야 합니다. [PyTorch 설정](README_UPSTREAM.md#pytorch-support) · [체크포인트](README_UPSTREAM.md#model-checkpoints) · [실행 가이드](docs/pi05_libero_lightweight.md)

VisionZip·Action Expert·Pooling 후보의 수치는 통합 이전 실험 보고서의 집계입니다. 상세 기록에는 통합 코드의 CPU 검사도 정리했습니다. 실제 로봇·Jetson 성능은 미확인입니다. [검증 범위와 재현 조건](docs/research_evidence.md#검증-범위와-재현-조건)

별도 RTX A6000 W8A8 실행 기록의 합성 입력 지연은 **평균 589.96 ms · P50 640.82 ms · P95 662.52 ms**였습니다. PyTorch Peak Allocated는 **5.195 GiB**, Reserved는 **5.334 GiB**였습니다. 이 수치의 검증 범위는 합성 입력 추론이며, W8A8의 LIBERO 폐루프 성능은 미확인입니다. NVML 측정 실패로 전체 GPU VRAM 사용량은 확인하지 못했습니다.

2026년 11월 4일 기록에는 W8A8 추론 시간이 FP 기준의 2배 이상이었다는 잠정 관찰이 있습니다. FP 원시 결과와 실행 조건을 독립적으로 재확인하지 못해 확정적인 비교 수치로 사용하지 않았습니다. 활성값 양자화, 스케일 적용, BitBLAS 커널 실행 비용을 가능한 지연 요인으로 검토했습니다. 지연 원인은 미확정이며, 추론 가속이나 GPU 메모리 절감 효과는 입증되지 않았습니다. [W8A8 실행 기록과 기술적 한계](docs/research_evidence.md#w8a8-실행-기록과-기술적-한계)

## 라이선스

OpenPI에는 [Apache License 2.0](LICENSE)이 적용됩니다. 모델에는 [Gemma 약관](LICENSE_GEMMA.txt), W8A8 적용 코드에는 [OpenPI-DuQuant 라이선스](quantization/w8a8/LICENSE.openpi_duquant)와 [W8A8 NOTICE](quantization/w8a8/NOTICE.md)를 참조하세요. 서브모듈의 출처와 조건은 [LIBERO 라이선스](third_party/libero/LICENSE) 및 [ALOHA 라이선스](third_party/aloha/LICENSE)에 있습니다.

> 수정 고지. 루트 README를 팀 스터디에서 담당한 기술과 실험 중심으로 개편했습니다. [공식 OpenPI README 원문](README_UPSTREAM.md)
