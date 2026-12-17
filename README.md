# π0.5 Efficient VLA

Physical Intelligence의 OpenPI π0.5를 기반으로, 로봇 정책의 추론 비용을 줄이고 LIBERO 폐루프에서 작업 성공률과 에피소드 비용을 검증한 Efficient AI 프로젝트입니다. CPU–GPU 분할 프로파일링에서 확인한 Prefill 병목을 중심으로 입력 길이와 FFN 연산을 줄이고, 압축이 행동과 롤아웃에 미치는 영향을 평가했습니다.

**핵심 기술** · PyTorch · OpenPI π0.5 · SigLIP / Gemma · Structured Pruning · NVIDIA T400 / CUDA · LIBERO

| **27.9%**<br>Policy Latency Reduction | **5.01%**<br>Model Parameter Reduction | **17.33%**<br>Holdout Action RMSE Reduction |
| --- | --- | --- |
| 비활성 카메라 생략<br>CPU–T400 고정 관측 중앙값 **10.363 → 7.471초** | Gemma 언어 FFN p10<br>전체 모델 파라미터 기준 | Action Expert 비균일 마스킹<br>동일 예산, 새 초기 상태 90개 조건 |

세 성과는 각각 독립적인 실험에서 측정했으며 비교 기준이 서로 다릅니다. [실험 근거와 검증 범위](docs/research_evidence.md) · [Lightweight 실행 가이드](docs/pi05_libero_lightweight.md)

## 모델 아키텍처와 분할 추론

![CPU의 카메라 필터링, SigLIP, 비전 토큰 처리와 언어 임베딩이 Gemma Prefill에 연결됩니다. 요청마다 KV Cache를 GPU로 한 번 전달하고 Action Expert의 Denoising 10회에 재사용합니다. 각 단계의 최적화 위치를 표시했습니다.](docs/figures/pi05-split-inference.svg)

CPU에서 관측당 한 번 SigLIP 인코딩과 Gemma Prefill을 실행하고, 생성된 KV Cache는 Denoising 장치로 요청당 한 번 전송합니다. GPU의 Action Expert는 캐시를 재사용해 행동 묶음을 생성합니다. 초기 CPU 프로파일에서 KV Cache 생성 구간의 중앙값이 **7.277초**여서 Prefix 길이와 Gemma FFN을 먼저 최적화했습니다. 도식에는 공유용 설정과 별도로 평가한 압축 후보의 적용 위치도 표시했습니다. [CPU 프로파일](docs/research_evidence.md#통합-이전-cput400-측정) · [분할 추론 계측](experiments/visionzip/split_t400_timed.py)

## 연구 기여

| 범위 | 내용 |
| --- | --- |
| 공식 모델과 외부 기술 | Physical Intelligence의 OpenPI π0.5와 `pi05_libero` 체크포인트를 사용했습니다. 폐루프 평가는 LIBERO, 토큰 선택·병합은 VisionZip, W8A8 통합은 OpenPI-DuQuant 및 BitBLAS를 기반으로 했습니다. [OpenPI 원문](README_UPSTREAM.md) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [VisionZip 논문](https://arxiv.org/abs/2412.04467) · [W8A8 출처](quantization/w8a8/NOTICE.md) |
| 저장소 구현 | 비활성 시점 생략과 후행 패딩 제거, Gemma·SigLIP FFN 구조적 프루닝, CPU–GPU 분할 추론 및 구간별 계측을 통합했습니다. [카메라 처리](docs/pytorch_inactive_images.md) · [FFN 프루닝](pruning/README.md) · [분할 추론 서버](scripts/serve_libero_lightweight.py) |
| 저장소 실험 | Pooling과 VisionZip 기반 압축을 평가하고, 레이어 민감도 1,080개 조건에서 Action Expert의 동일 예산 채널 배분을 검증했습니다. W8A8은 CPU 내보내기·로더 검증과 커널 진단 경로를 연결했습니다. [토큰 압축](experiments/visionzip/) · [레이어 민감도](experiments/ffn_layer_sensitivity/) · [W8A8](quantization/w8a8/README.md) |

기여는 저장소에 기록된 구현과 실험 단위로 기술했습니다. 개인별 수행 범위는 추가 확인이 필요합니다. [출처 기록](docs/research_evidence.md#출처와-라이선스-점검)

## 실험 결과와 설계 결정

### 고정 관측에서 추론 비용 절감

![CPU–T400 정책 추론 중앙값 비교. 비활성 카메라 생략 10.363 → 7.471초, Gemma 언어 FFN p10 11.799 → 10.855초. 두 비교는 독립 실험입니다.](docs/figures/libero-t400-latency.svg)

비활성 카메라를 SigLIP 앞에서 생략해 Prefix를 **968 → 712토큰**으로 줄였습니다. Gemma 언어 FFN p10은 입출력 폭을 유지하며 중간 채널을 제거했고, 별도 LIBERO-Spatial 비교에서 Dense와 p10 모두 **7/7** 성공했습니다. 후행 패딩 제거와 SigLIP FFN의 상세 비교는 근거 문서에 정리했습니다. [CPU–T400 비교 조건과 결과](docs/research_evidence.md#통합-이전-cput400-측정)

### VisionZip의 요청 지연과 폐루프 비용

![LIBERO-10 Dense와 VisionZip merge128 비교. 평균 요청 지연 9.865 → 8.026초, 성공 39/40 → 32/40, 평균 에피소드 시간 542.9 → 591.5초, 전체 요청 2,029 → 2,681건.](docs/figures/visionzip-closed-loop.svg)

`merge128`은 베이스 시점의 토큰만 선택·병합해 전체 이미지 토큰을 **512 → 384개**로 줄였습니다. 모드당 40회 평가에서 요청 지연은 **18.6% 감소**했지만 재계획 요청과 평균 에피소드 시간이 늘고 성공률이 떨어졌습니다. 폐루프 사용 여부는 요청 지연과 함께 작업 성공률 및 에피소드 비용으로 판단했습니다. [평가 조건·실패 사례·토큰 시각화](docs/research_evidence.md#visionzip-폐루프-평가)

### Action Expert의 동일 예산 채널 배분

![Action Expert 마스킹의 균일·비균일 배분 RMSE와 후속 구조적 프루닝 성공률. 새 초기 상태의 RMSE는 0.022276 → 0.018416, 후속 성공은 균일 20/24, 비균일 22/24, Dense 24/24입니다.](docs/figures/action-expert-allocation.svg)

마스킹에서 민감도가 높았던 층에 더 많은 채널을 남겨 Holdout 행동 RMSE를 **17.33%** 줄였습니다. 후속 구조적 프루닝에서 두 배분 모두 Dense보다 GPU 피크 메모리가 **7.8% 감소**했으며, 전체 정책 추론 시간은 Dense보다 길었습니다. 이후 지연 최적화는 CPU Prefill과 언어 FFN에 우선순위를 뒀습니다. [동일 예산 배분과 후속 평가](docs/research_evidence.md#레이어-민감도와-action-expert-프루닝)

### 토큰 Pooling을 제외한 Lightweight 설정

- **초기 후보 선정.** 두 시점의 Dense 파일럿에서는 Avg Pooling의 지연이 더 짧았고, Max Pooling은 기존 성공 6건을 모두 유지했습니다. p10에서는 Max가 Avg보다 정책 지연 중앙값이 **11.5%** 짧았고 두 모드 모두 **29/30** 성공해 Max를 후속 후보에 사용했습니다. [Avg·Max 비교](docs/research_evidence.md#lightweight-후보-선택)
- **후속 평가.** 80조건에서 두 시점 Dense는 **78/80**, p15 + 패딩 제거 + Max는 **72/80**이었습니다. Pooling을 끈 p15 후보는 선별 재평가에서 Max의 LIBERO-10 실패 **5건 중 4건**을 회복했습니다. 공유용 `final`은 **Gemma 언어 FFN p15 · 후행 패딩 제거 · 유효 카메라 2개 · Pooling OFF**로 구성했습니다. 동일 80조건 평가와 해당 설정의 지연은 미확인입니다. [후보 선택 근거](docs/research_evidence.md#lightweight-후보-선택) · [실행 가이드](docs/pi05_libero_lightweight.md)

## 재현과 검증 범위

공식 PyTorch 설정과 체크포인트를 준비한 뒤 Lightweight 가이드에서 `original`과 `final`의 실행·평가 절차를 확인할 수 있습니다. 통합 설정과 과거 VisionZip·민감도 실험은 이산 상태 입력 설정이 다르므로 재현 시 프롬프트 구성을 확인해야 합니다. [PyTorch 설정](README_UPSTREAM.md#pytorch-support) · [체크포인트](README_UPSTREAM.md#model-checkpoints) · [실행 가이드](docs/pi05_libero_lightweight.md)

VisionZip·Action Expert·Pooling 후보의 수치는 통합 이전 연구 보고서의 집계입니다. 근거 문서에 통합 코드의 CPU 검사 범위와 미검증 항목을 기록했습니다. W8A8 GPU 가속과 실제 로봇·Jetson 성능은 미확인입니다. [검증 범위와 재현 조건](docs/research_evidence.md#검증-범위와-재현-조건)

## 라이선스

OpenPI에는 [Apache License 2.0](LICENSE)이 적용됩니다. 모델에는 [Gemma 약관](LICENSE_GEMMA.txt), W8A8 적용 코드에는 [OpenPI-DuQuant 라이선스](quantization/w8a8/LICENSE.openpi_duquant)와 [W8A8 NOTICE](quantization/w8a8/NOTICE.md)를 참조하세요. 서브모듈의 출처와 조건은 [LIBERO 라이선스](third_party/libero/LICENSE) 및 [ALOHA 라이선스](third_party/aloha/LICENSE)에 있습니다.

> 수정 고지. 루트 README를 연구 포트폴리오로 개편했으며, 공식 OpenPI README 원문은 [README_UPSTREAM.md](README_UPSTREAM.md)에 보존했습니다.
