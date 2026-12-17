# π0.5 Efficient VLA — Model Compression & Inference Optimization

Physical Intelligence의 사전학습 OpenPI π0.5를 바탕으로, 로봇 정책의 **어느 구간에서 시간이 가장 많이 걸리는지**, **어떤 연산을 줄여도 작업을 끝낼 수 있는지**를 검증한 Efficient AI 연구입니다. SigLIP 인코딩, Gemma Prefill, Action Expert Denoising을 나눠 병목을 살피고, 입력 최적화·Structured Pruning·Vision Token Compression을 구현했습니다. 동일 관측에서 추론 비용을 비교하고, LIBERO 폐루프에서는 작업 성공률과 에피소드 비용까지 확인했습니다.

[실험 근거와 검증 범위](docs/research_evidence.md) · [Lightweight 실행 가이드](docs/pi05_libero_lightweight.md) · [OpenPI 설치](README_UPSTREAM.md#installation) · [사전학습 모델 사용법](README_UPSTREAM.md#running-inference-for-a-pre-trained-model)

## 주요 연구 결과

| 연구 결과 | 비교 기준과 의미 |
| --- | --- |
| **비활성 카메라 생략으로 정책 추론 중앙값 27.9% 감소** | CPU–NVIDIA T400 고정 관측에서 **10.363 → 7.471초**. 비활성 시점의 SigLIP 인코딩을 건너뛰고 Prefix를 **968 → 712토큰**으로 줄였습니다. [저장소 측정 요약](docs/libero_t400_results.md) |
| **Gemma 언어 FFN p10으로 전체 파라미터 5.01% 감소** | 별도 고정 관측 비교에서 **11.799 → 10.855초**. LIBERO-Spatial 태스크 0의 초기 상태 7개에서 Dense와 p10 모두 **7/7** 성공했습니다. [저장소 측정 요약](docs/libero_t400_results.md) |
| **1,080개 마스킹 조건으로 레이어 민감도 분석** | 같은 제거 예산에서 비균일 배분의 행동 RMSE가 새 초기 상태 검증 **90개 조건에서 17.33% 감소**했습니다. 후속 구조적 프루닝 평가에서는 균일 **20/24**, 비균일 **22/24**를 기록했습니다. [Action Expert 실험 근거](docs/research_evidence.md#레이어-민감도와-action-expert-프루닝) |
| **VisionZip의 요청 가속과 폐루프 성능 간 Trade-off 확인** | 요청당 평균 추론 시간은 **9.865 → 8.026초**였지만, 성공은 **39/40 → 32/40**으로 줄었고 평균 에피소드 시간은 **542.9 → 591.5초**로 늘었습니다. [VisionZip 실험 근거](docs/research_evidence.md#visionzip-폐루프-평가) |

## 모델 구조와 최적화 지점

SigLIP 이미지 토큰과 Gemma 텍스트 임베딩을 결합해 멀티모달 Prefix를 구성합니다. Gemma는 관측마다 한 번 Prefill을 수행해 KV Cache를 만들고, Action Expert는 여러 차례의 flow-matching Denoising에서 이 캐시를 재사용해 행동 묶음(Action Chunk)을 예측합니다. 초기 CPU 프로파일에서 정책 추론 중앙값은 9.614초, KV Cache 생성 구간의 중앙값은 7.277초였습니다. 이 관찰을 바탕으로 Prefix 길이와 Gemma FFN 비용부터 줄였습니다. 구간별 중앙값은 각각 집계했습니다. [프로파일 기록과 비교 조건](docs/research_evidence.md#통합-이전-cput400-측정)

```mermaid
flowchart TD
    Images["카메라 이미지와 유효 마스크"] --> Skip["비활성 카메라 생략"]
    Skip --> Vision["SigLIP · Vision FFN Structured Pruning"]
    Vision --> Tokens["이미지 Projection과 Vision Token Compression"]
    Prompt["작업 지시와 선택적 이산 상태"] --> Language["토큰화와 후행 패딩 제거"]
    Tokens --> Prefill["PaliGemma / Gemma Prefill · 언어 FFN Structured Pruning"]
    Language --> Prefill
    Prefill --> Cache["Prefix KV Cache"]
    Cache --> Expert["Gemma Action Expert · 레이어 민감도 및 배분"]
    Noise["행동 노이즈와 Denoising timestep"] --> Expert
    Expert --> Actions["LIBERO에 전달할 Action Chunk"]
    W8A8["W8A8 · 선택한 Linear Projection"] -.-> Prefill
    W8A8 -.-> Expert
```

## 연구 가설과 구현

| 접근 | 병목과 실험 가설 |
| --- | --- |
| 비활성 카메라 생략 · 후행 패딩 제거 | 배치 전체에서 유효하지 않은 시점은 SigLIP 이전에 생략합니다. 배치 크기 1에서는 마지막 유효 프롬프트 토큰 뒤만 잘라냅니다. 같은 노이즈에서 행동 출력 차이를 비교해 입력 축소의 영향을 확인했습니다. [카메라 구현](docs/pytorch_inactive_images.md) · [패딩 행동 비교](experiments/visionzip/test_real_action_equivalence.py) |
| Gemma · SigLIP Structured Pruning | 입출력 폭을 유지하면서 FFN의 중간 채널을 실제로 줄였습니다. Prefill과 이미지 인코딩에서 줄인 연산이 정책 전체 지연에 얼마나 반영되는지 각각 비교했습니다. [Gemma 프루닝](pruning/README.md) · [SigLIP 프루닝](docs/pi05_libero_vision_ffn.md) |
| CPU–GPU 분할 추론 | GPU에는 반복 실행하는 Action Expert를 배치하고, 관측당 한 번 실행하는 Prefix는 CPU에 둡니다. CPU Prefill과 KV Cache 전송 비용을 포함해 병목을 추적했습니다. [분할 추론 서버](scripts/serve_libero_lightweight.py) |
| VisionZip 기반 Vision Token Compression | 베이스 카메라 토큰을 선택·병합해 Prefill 입력을 줄였습니다. 시점별 정보 손실이 행동과 작업 결과에 미치는 영향은 폐루프로 평가했습니다. [토큰 압축 구현](experiments/visionzip/visionzip_runtime.py) |
| 레이어 민감도 · 비균일 배분 | 같은 입력과 노이즈에서 한 층씩 마스킹해 행동 변화를 측정했습니다. 민감도가 높은 층에 더 많은 채널을 남겼을 때 같은 제거 예산에서 오차가 줄어드는지 비교했습니다. [민감도 캠페인](experiments/ffn_layer_sensitivity/campaign_layer_sensitivity.py) · [배분 비교](experiments/ffn_layer_sensitivity/compare_expert_allocation.py) |
| W8A8 통합 | CPU 양자화·내보내기, manifest 기반 Linear 교체, BitBLAS 커널 진단을 연결했습니다. 공개 체크포인트의 검증 범위는 메타데이터와 CPU 검사까지입니다. [W8A8 통합](quantization/w8a8/README.md) |

## 하드웨어를 고려한 추론 파이프라인

```mermaid
flowchart TD
    Obs["LIBERO 관측"] --> CPU["CPU · 입력 변환, SigLIP, Gemma Prefill"]
    CPU --> Transfer["레이어별 K/V, Prefix 마스크, 상태, 초기 행동 노이즈 전달"]
    Transfer --> Denoise["선택한 장치 · KV Cache를 재사용해 Denoising 10회"]
    Denoise --> Act["CPU · 행동 후처리와 반환"]
    Act --> Sim["LIBERO · 행동 실행 후 다시 관측"]
    Sim --> Obs
```

Lightweight 서버는 BF16 체크포인트를 읽고 분할 추론을 FP32로 실행합니다. CPU에서 생성한 KV Cache는 요청마다 한 번 Denoising 장치로 전달합니다. VisionZip 계측 경로는 이미지 인코딩, Prefill, 전송, Denoising 시간을 따로 기록해 GPU에 상주시키는 연산을 줄였을 때 CPU 쪽에 남는 비용을 살필 수 있게 했습니다. [분할 추론 계측](experiments/visionzip/split_t400_timed.py) · [Lightweight 설정](docs/pi05_libero_lightweight.md)

## 최적화 기법

### FFN Structured Pruning

```mermaid
flowchart LR
    Gate["Gate Projection · 선택한 출력 행 유지"] --> Product["Activation × Up Projection"]
    Up["Up Projection · 같은 출력 행 유지"] --> Product
    Product --> Down["Down Projection · 대응하는 입력 열 유지"]
    Down --> Output["기존 출력 폭 유지"]
```

Gemma는 gate·up·down 가중치의 채널별 L2 norm 곱으로 순위를 매기고, 세 Projection에서 같은 중간 채널을 제거합니다. SigLIP은 `fc1`의 행과 편향, `fc2`의 대응 열을 함께 제거해 64채널 정렬 기준으로 중간 폭을 **4,304 → 3,904**로 줄였습니다. 이 **9.29%**는 SigLIP FFN 채널 기준입니다. Action Expert 민감도 분석에서는 가중치 차원을 유지한 채 활성값만 0으로 만들고, 이후 별도 구조적 프루닝 평가에서 실제 모델의 성공률과 메모리를 측정했습니다. [Gemma 구조 프루닝](pruning/README.md) · [SigLIP 실험](docs/pi05_libero_vision_ffn.md)

### VisionZip 기반 토큰 선택과 병합

SigLIP의 최종 레이어 Attention을 이용해 베이스 카메라의 토큰 **256개** 중 중요한 토큰 **96개**를 고릅니다. `merge128`은 남은 토큰에 대표 위치 32개를 두고, Key 유사도가 높은 토큰들을 같은 그룹으로 묶어 평균합니다. 왼쪽 손목 카메라의 256토큰은 유지하므로 전체 이미지 토큰은 **512 → 384**가 됩니다. 압축은 전체 해상도의 SigLIP 인코딩 이후에 적용합니다. [VisionZip 런타임](experiments/visionzip/visionzip_runtime.py) · [Spatial Pooling 비교 경로](docs/pi05_libero_vision_pooling.md)

![LIBERO 장면의 원본 256토큰과 선택된 주요 토큰 96개 및 병합 기준점 32개 비교](experiments/visionzip/comparison_96_128.png)

*노란색은 주요 토큰, 청록색은 병합 기준점입니다. 시뮬레이션 이미지를 리사이즈하고 토큰 위치를 표시했습니다. [Physical Intelligence LIBERO 데이터셋](https://huggingface.co/datasets/physical-intelligence/libero) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [에피소드 0](experiments/visionzip/episode_000000.png) · [에피소드 1](experiments/visionzip/episode_000001.png) · [에피소드 2](experiments/visionzip/episode_000002.png)*

## 실험 평가

### 고정 관측에서 입력과 모델 비용 비교

![CPU–T400 정책 추론 중앙값. 비활성 카메라 생략 10.363초에서 7.471초, Gemma 언어 FFN p10 11.799초에서 10.855초. 두 실험의 기준은 각각 독립적입니다.](docs/figures/libero-t400-latency.svg)

| CPU–T400 독립 A/B | 기준 중앙값 | 적용 후 중앙값 | 변화 |
| --- | ---: | ---: | --- |
| 비활성 카메라 생략 | 10.363초 | 7.471초 | **27.9% 감소**, 동일 노이즈에서 행동의 최대 절대 차이 약 2.0 × 10⁻⁷ |
| Gemma 언어 FFN p10 | 11.799초 | 10.855초 | **8.0% 감소**, 전체 모델 파라미터 **5.01% 감소** |
| 후행 패딩 제거 · p10 + Max Pooling | 6.221초 | 5.757초 | **7.5% 감소**, KV Cache 생성 중앙값 **4.317 → 3.763초** |

각 A/B는 통합 이전에 수행했으며, 비교마다 고정 관측과 기준 모델 설정이 다릅니다. 패딩 수치는 저장소 외부 연구 보고서의 집계입니다. [저장소 측정 요약](docs/libero_t400_results.md) · [실험별 조건](docs/research_evidence.md#통합-이전-cput400-측정)

### VisionZip · 요청 단위와 폐루프 결과

LIBERO-10의 태스크 10개에 초기 상태 4개를 적용해 Dense와 `merge128`을 각각 **40회** 평가했습니다. 시드 123과 Denoising 10회를 고정하고, 예측 행동을 5개 실행할 때마다 새 관측으로 재계획했습니다.

![VisionZip Dense와 merge128 비교. 요청당 평균 추론 9.865초에서 8.026초, 작업 성공 39/40에서 32/40](docs/figures/visionzip-latency-success.svg)

![VisionZip Dense와 merge128 비교. 평균 에피소드 시간 542.9초에서 591.5초, 전체 정책 요청 2,029건에서 2,681건](docs/figures/visionzip-episode-cost.svg)

**요청당 평균 추론 시간은 18.6% 줄었지만, 폐루프 효율은 개선되지 않았습니다.** 성공률은 **97.5% → 80.0%**로 떨어졌고, 전체 요청은 **32.1%** 늘었습니다. 실패를 포함한 평균 에피소드 시간도 **9.0%** 길어졌습니다. 토큰 압축이 Prefill 비용을 낮춰도, 새 관측이 계속 들어오는 정책에서는 행동 오차가 다음 관측과 재계획 횟수에 영향을 줄 수 있습니다. [보고서 집계와 실패 사례](docs/research_evidence.md#visionzip-폐루프-평가)

### Action Expert · 마스킹으로 배분을 검증한 뒤 구조적 프루닝 평가

먼저 언어와 Action Expert의 **36개 층 × 초기 관측 10개 × 노이즈 시드 3개 = 1,080개 조건**에서 한 층씩 마스킹했습니다. 민감도가 높았던 Expert 0·17층에는 더 많은 채널을 남기고, 동일한 제거 예산을 다른 층에 재배분했습니다. 균일 배분과 비균일 배분의 행동 RMSE는 같은 관측과 노이즈에서 Dense 행동을 기준으로 계산했습니다.

![Action Expert 균일 대비 비균일 배분의 행동 RMSE 17.35%, 17.33%, 19.41% 감소. 후속 구조적 프루닝의 폐루프 성공은 20/24에서 22/24](docs/figures/action-expert-allocation.svg)

마스킹 실험에서 비균일 배분은 균일 배분 대비 **배분 선정 30개 조건에서 17.35%**, **새 초기 상태 90개 조건에서 17.33%**, **작업 중간 관측 30개 조건에서 19.41%** 낮은 행동 RMSE를 기록했습니다.

후속 구조적 프루닝 평가에서 Dense는 **24/24**, 균일은 **20/24**, 비균일은 **22/24**를 기록했습니다. 두 프루닝 모델의 GPU 피크 메모리는 Dense 대비 **1,670.4 → 1,540.9 MiB**, **7.8% 감소**했습니다. 전체 평균 정책 추론은 Dense **9.330초**, 균일 **9.531초**, 비균일 **9.561초**로, 전체 정책 가속 효과는 확인되지 않았습니다. [마스킹 조건과 후속 평가 근거](docs/research_evidence.md#레이어-민감도와-action-expert-프루닝)

VisionZip과 Action Expert의 정량 결과는 **통합 이전 연구 보고서의 집계**입니다. 서버 원시 로그를 독립적으로 재검증하지 않았습니다. [출처와 검증 범위](docs/research_evidence.md)

## Trade-off와 기술적 의사결정

- **VisionZip:** 토큰 수와 요청 지연만 줄이는 것을 목표로 삼으면 작업 성공률과 에피소드 비용을 놓칠 수 있습니다. `merge128`은 실험 후보로 유지하고, 공유용 Lightweight 설정은 Pooling을 끈 두 시점을 사용합니다.
- **Action Expert:** 비균일 배분은 같은 예산에서 행동 오차를 줄였고 후속 롤아웃에서도 균일 배분보다 2건 더 성공했습니다. Dense가 여전히 가장 많은 작업을 끝냈으며, Expert Denoising 구간의 개선폭도 작았습니다. 메모리 여유가 필요한 경우의 후보로 평가하고, 전체 지연 최적화는 CPU Prefill과 언어 FFN에 우선순위를 뒀습니다.
- **SigLIP:** 독립 비교에서는 이미지 인코딩이 **1.218 → 1.077초**로 짧아졌습니다. Gemma 프루닝과 Max Pooling을 결합한 경로에서는 추가 정책 가속이 입증되지 않아 공유용 설정에 포함하지 않았습니다. [독립 A/B 근거](docs/research_evidence.md#통합-이전-cput400-측정)

## 공유용 Lightweight 모델

초기 **p10 + Max Pooling**과 후속 **p15 + 후행 패딩 제거 + Max Pooling**을 거쳐, 공유용 `final`은 **Gemma 언어 FFN p15 + 후행 패딩 제거 + 유효 카메라 2개 + Pooling 없음**으로 구성했습니다. 이미지 토큰은 **512개**이며, CPU Prefill 후 선택한 CPU 또는 CUDA 장치에서 Denoising을 10회 실행합니다. `original`은 같은 두 시점을 사용하는 Dense 비교 모델입니다.

Pool-off 후보에서 Max Pooling 상태의 LIBERO-10 실패 5건 중 4건을 회복한 기록이 있습니다. 실패 사례를 골라 재평가한 중간 결과이므로 전체 성공률은 같은 케이스로 완료한 평가가 필요합니다. [후보 선택 근거](docs/research_evidence.md#lightweight-후보-선택) · [빌드·실행·평가 가이드](docs/pi05_libero_lightweight.md)

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| [`src/openpi/`](src/openpi/) | OpenPI 모델·정책·추론 경로 통합 |
| [`pruning/`](pruning/) | FFN 구조 프루닝, 체크포인트 복원, CPU 검사 |
| [`experiments/ffn_layer_sensitivity/`](experiments/ffn_layer_sensitivity/) | 레이어 마스킹, 동일 예산 배분, Holdout 실험 |
| [`experiments/visionzip/`](experiments/visionzip/) | 토큰 압축, 롤아웃 진단, 시각화 |
| [`quantization/w8a8/`](quantization/w8a8/) | 내보내기, 로더 검증, 공개 체크포인트 메타데이터 |
| [`scripts/`](scripts/) · [`examples/libero/`](examples/libero/) | 정책 서버, 벤치마크, 시뮬레이션 클라이언트 |
| [`docs/`](docs/) | 기술 가이드, 보고 수치의 근거, 재현 조건 |

## 재현과 검증 범위

[OpenPI 설치](README_UPSTREAM.md#installation), [PyTorch 설정 및 변환](README_UPSTREAM.md#pytorch-support), [체크포인트 안내](README_UPSTREAM.md#model-checkpoints)를 먼저 확인합니다. 체크포인트와 동일한 정규화 파일과 토크나이저를 사용해 [Lightweight 서버](docs/pi05_libero_lightweight.md)를 실행할 수 있습니다.

통합 전 CPU–T400 및 폐루프 결과의 범위와 통합 코드의 카메라·Pooling·KV Cache·W8A8 CPU 회귀 검사 범위는 각각 문서에 기록했습니다. 통합 `pi05_libero`의 `discrete_state_input=False`와 과거 VisionZip·FFN 민감도 실험의 `True`는 프롬프트 입력을 바꾸므로 재현 시 함께 확인해야 합니다. [검증 범위와 재현 조건](docs/research_evidence.md#검증-범위와-재현-조건)

## 한계

LIBERO 성공률은 보고된 태스크와 초기 상태에 한정됩니다. 레이어별 원시값 전체가 없어 민감도 히트맵은 생략했습니다. W8A8의 GPU 가속, 실제 로봇이나 Jetson에서의 성능, 공유용 p15 설정의 완결된 성능 평가는 확인이 필요합니다. 개인별 설계·구현·실험 기여 범위도 별도 확인이 필요합니다. [상세 검증 기록](docs/research_evidence.md)

## 참고 자료와 출처

- Physical Intelligence가 원본 π0.5 모델과 Dense 비교에 사용한 `pi05_libero` 체크포인트를 공개했습니다. [π0.5 연구](https://www.pi.website/blog/pi05) · [OpenPI 기준 버전](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) · [체크포인트 목록](README_UPSTREAM.md#fine-tuned-models)
- LIBERO는 폐루프 시뮬레이션 벤치마크이며, 토큰 예시 이미지에도 공개 LIBERO 데이터를 사용했습니다. [LIBERO 프로젝트](https://github.com/Lifelong-Robot-Learning/LIBERO) · [Physical Intelligence LIBERO 데이터셋](https://huggingface.co/datasets/physical-intelligence/libero)
- Yang 등의 VisionZip(CVPR 2025)을 참고해 SigLIP에 토큰 선택과 병합을 적용했습니다. [논문](https://arxiv.org/abs/2412.04467) · [VisionZip 저장소](https://github.com/JIA-Lab-research/VisionZip)
- W8A8 경로는 OpenPI-DuQuant를 기반으로 하며 BitBLAS를 외부 런타임으로 사용합니다. 공개 W8A8 체크포인트는 `fatdove`가 배포했습니다. [OpenPI-DuQuant](https://github.com/JingxuanZhang77/openpi_duquant) · [BitBLAS](https://github.com/microsoft/BitBLAS) · [공개 모델 카드](https://huggingface.co/fatdove/pi05-libero-w8a8) · [출처 및 버전 기록](quantization/w8a8/NOTICE.md)
- VisionZip과 Action Expert의 집계 및 후보별 실험 맥락은 저장소 외부 연구 브리프 `pi05_portfolio_brief.md`의 §5에서 확인했습니다. [문서에 옮긴 실험 조건과 결과](docs/research_evidence.md)

## 라이선스

OpenPI에는 [Apache License 2.0](LICENSE)이 적용됩니다. 모델에는 해당 [Gemma 약관](LICENSE_GEMMA.txt)을 참조하세요. W8A8 적용 코드의 출처와 조건은 [OpenPI-DuQuant 라이선스](quantization/w8a8/LICENSE.openpi_duquant) 및 [W8A8 NOTICE](quantization/w8a8/NOTICE.md)에 기록했습니다. 서브모듈에는 [LIBERO](third_party/libero/LICENSE) 및 [ALOHA](third_party/aloha/LICENSE)의 라이선스가 적용됩니다.

> 수정 고지. 루트 README를 연구 포트폴리오로 개편했으며, 공식 OpenPI README 원문은 [README_UPSTREAM.md](README_UPSTREAM.md)에 보존했습니다.
