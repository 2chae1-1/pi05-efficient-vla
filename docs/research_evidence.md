# 상세 실험 기록과 검증 범위

VLA 경량화 팀 스터디에서 개인이 담당한 Quantization, Structured Pruning, Vision Token Compression의 구현과 실험을 기록했습니다. 저장소의 측정 요약과 실행·검증 코드, 저장소 외부 실험 브리프 `pi05_portfolio_brief.md`의 §5를 대조했습니다. 아래 VisionZip·Action Expert·후보 비교 수치는 **통합 이전 실험 보고서의 집계**입니다. 서버 원시 로그와 당시 체크포인트는 별도 재검증 전 상태입니다. [프로젝트 소개](../README.md) · [통합 코드의 CPU 검사와 재현 조건](#검증-범위와-재현-조건)

## 통합 이전 CPU–T400 측정

| 독립 비교 | 기록과 해석 |
| --- | --- |
| 비활성 카메라 생략 | Dense 정책의 고정 관측에서 CPU–T400 추론 중앙값 **10.363 → 7.471초**(27.9% 감소). `98f124f` 기반 서버 코드를 사용했습니다. 오른쪽 손목 시점을 제외해 Prefix가 **968 → 712토큰**으로 줄었고, 같은 노이즈에서 행동의 최대 절대 차이는 약 **2.0 × 10⁻⁷**이었습니다. [저장소 측정 요약](libero_t400_results.md) |
| Gemma 언어 FFN p10 | 독립적인 고정 관측 비교에서 **11.799 → 10.855초**(8.0% 감소). 18개 언어 FFN의 중간 폭 **16,384 → 14,746**은 채널 기준 약 10% 감소이며, 보고 체크포인트의 **전체 모델 파라미터 감소율은 5.01%**입니다. 별도 폐루프 비교에서 LIBERO-Spatial 태스크 0의 초기 상태 0–6을 Dense와 p10이 각각 **7/7** 성공했습니다. [저장소 측정 요약](libero_t400_results.md) · [프루닝 설계](../pruning/README.md) |
| 후행 패딩 제거 | p10 + Max Pooling에서 패딩 제거 적용 전후 정책 추론 중앙값 **6.221 → 5.757초**(7.5% 감소), KV Cache 생성 중앙값 **4.317 → 3.763초**. 행동의 최대 절대 차이는 **2.23 × 10⁻⁷**입니다. 별도 폐루프 20쌍에서 각각 **19/20** 성공했고, 쌍별 성공 여부는 같았습니다. 실험 브리프 §5.1. [동일 노이즈 재현 검사 코드](../experiments/visionzip/test_real_action_equivalence.py) |
| SigLIP FFN | 두 Projection의 대응 채널을 함께 제거해 중간 폭을 **4,304 → 3,904**로 줄였습니다. **9.29%**는 FFN 채널 감소율입니다. 독립 실험에서 이미지 인코딩 **1.218 → 1.077초**, 정책 추론 **7.816 → 7.626초**가 기록됐습니다. Gemma + Max Pooling에 결합했을 때 추가 정책 가속은 입증되지 않았습니다. 실험 브리프 §5.1. [SigLIP 프루닝 설계](pi05_libero_vision_ffn.md) |

별도 CPU 프로파일의 중앙값은 정책 추론 **9.614초**, 임베딩 **1.549초**, KV Cache 생성 **7.277초**였습니다. KV Cache 생성을 첫 병목으로 살피는 근거로 활용했습니다. 구간 중앙값은 각각 집계한 값입니다. 고정 관측 A/B는 동일 입력과 동일 노이즈로 비교했으며, 브리프에는 해당 실험의 워밍업 2회와 본측정 10회가 기록되어 있습니다. 비교별 기준 설정이 서로 달라 개선율을 합산하지 않았고, 저장소 요약만으로 CPU 세부 사양과 요청별 분포는 확인할 수 없습니다. 실험 브리프 §5.1. [저장소 측정 요약](libero_t400_results.md)

## VisionZip 폐루프 평가

### 비교 설정

CPU에서 Prefix를 만들고 NVIDIA T400에서 Denoising을 실행하는 두 시점 정책입니다. LIBERO-10 태스크 10개 × 초기 상태 ID 0–3 × 각 2개 모드로 **모드당 40회**를 비교했습니다. 시드는 123, Denoising은 10회, 예측 행동 10개 중 처음 5개를 실행한 뒤 재계획했습니다. 두 모드의 패딩 처리와 `discrete_state_input=True` 조건은 같습니다. 왼쪽 손목의 256토큰을 유지하고 베이스 시점만 `merge128`에서 **256 → 128**로 줄였습니다. `select96`은 별도 선택 전용 모드입니다. 실험 브리프 §5.3. [캠페인 설정](../experiments/visionzip/run_visionzip_campaign.py) · [Prefix 런타임](../experiments/visionzip/visionzip_runtime.py)

| 지표 | Dense | VisionZip `merge128` | 변화 |
| --- | ---: | ---: | --- |
| 전체 이미지 토큰 | 512 | 384 | 25.0% 감소 |
| 요청당 평균 추론 시간 | 9.865초 | 8.026초 | 18.6% 감소 |
| LIBERO-10 성공 | 39/40 (97.5%) | 32/40 (80.0%) | 17.5%p 감소 |
| 전체 정책 요청 수 | 2,029 | 2,681 | 32.1% 증가 |
| 평균 에피소드 시간 · 실패 포함 | 542.9초 | 591.5초 | 9.0% 증가 |

### 실패를 확인한 방법

보고서에서는 태스크 6·8·9에 실패가 집중됐습니다. 태스크 6의 초기 상태 0에서 Dense는 **215스텝·43요청** 후 성공했고, `merge128`은 **520스텝·104요청**까지 진행한 뒤 실패했습니다. 같은 Dense 궤적에서 관측 26개를 추출해 동일 노이즈로 재생했을 때에도 일부 위치 성분의 행동 명령이 달랐습니다. 토큰 병합으로 경계나 상대 위치 정보가 약해졌을 가능성은 후속 가설입니다. 폐루프 결과는 압축 시 요청 단위 비용이 줄더라도 재계획이 늘고 성공률과 에피소드 시간이 악화될 수 있음을 보여줍니다. 실험 브리프 §5.3, 자료 E 1–2쪽 및 F 1–4·13쪽 요약. [롤아웃 진단](../experiments/visionzip/rollout_visionzip_diagnostic.py) · [분할 추론 계측](../experiments/visionzip/split_t400_timed.py)

![LIBERO 장면의 원본 256토큰, 주요 토큰 96개, 병합 기준점 32개 비교](../experiments/visionzip/comparison_96_128.png)

토큰 오버레이는 공개 LIBERO 데이터의 시뮬레이션 프레임 위에 SigLIP Attention으로 고른 주요 토큰(노란색)과 Key 유사도 기반 병합의 기준점(청록색)을 표시한 이미지입니다. [Physical Intelligence LIBERO 데이터셋](https://huggingface.co/datasets/physical-intelligence/libero) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [단일 프레임 추출](../experiments/visionzip/extract_libero_image.py) · [토큰 시각화](../experiments/visionzip/visualize_compression.py) · [에피소드 시각화](../experiments/visionzip/visualize_libero_samples.py)

## 레이어 민감도와 Action Expert 프루닝

### 1. 마스킹 기반 배분 검증

언어 18층과 Action Expert 18층에 대해 LIBERO-10 태스크 10개의 초기 상태 0, 노이즈 시드 123·456·789를 사용했습니다. **36 × 10 × 3 = 1,080개 조건**에서 단일 FFN의 중간 활성값 약 15%를 마스킹하고 같은 입력·노이즈에서 Dense 대비 행동 오차를 비교했습니다. Prefill은 CPU, Denoising은 T400에서 10회 실행했습니다. 보고서에서 Expert 0·17층이 선정 관측 30개 조건에서 모두 민감도 상위 두 층이었습니다. 전 레이어의 원시 결과가 없어 히트맵은 작성하지 않았습니다. 실험 브리프 §5.4. [관측 수집](../experiments/ffn_layer_sensitivity/capture_ffn_observations.py) · [민감도 캠페인](../experiments/ffn_layer_sensitivity/campaign_layer_sensitivity.py)

균일 배분은 Expert 18개 층에서 각 614채널을 마스킹했습니다. 비균일 배분은 0·17층에서 각 410채널, 1–6·8·10층에서 각 665채널, 나머지 층에서 각 614채널을 마스킹했습니다. 두 조건에서 제거 대상으로 잡은 중간 채널은 **11,052개**, 대응 가중치는 **33,951,744개**로 같습니다. 마스킹 단계의 가중치 형태는 동일하며, 언어 백본은 Dense로 유지하고 Vision Token Compression과 양자화는 적용하지 않았습니다. RMSE는 **같은 입력·노이즈의 Dense 행동 대비 첫 5개 예측 행동의 평균 RMSE**입니다. 실험 브리프 §5.4. [동일 예산 배분](../experiments/ffn_layer_sensitivity/compare_expert_allocation.py) · [Holdout 비교](../experiments/ffn_layer_sensitivity/compare_expert_holdout.py)

| 검증 범위 | 균일 RMSE | 비균일 RMSE | 상대 감소 |
| --- | ---: | ---: | ---: |
| 배분 선정 관측 30개 조건 · 초기 상태 0, 태스크 10개 × 노이즈 3개 | 0.022977 | 0.018990 | **17.35%** |
| 새 초기 상태 90개 조건 · 같은 태스크에서 상태 ID 1–3 × 태스크 10개 × 노이즈 3개 | 0.022276 | 0.018416 | **17.33%**, 90/90 개선 |
| 작업 중간 관측 30개 조건 · 태스크 6의 성공 궤적 1개에서 10시점 × 노이즈 3개 | 0.023931 | 0.019286 | **19.41%**, 30/30 개선 |

새 초기 상태는 같은 태스크를 대상으로 합니다. 중간 관측은 단일 에피소드의 상관된 표본입니다. 두 결과의 일반화 범위는 해당 태스크와 궤적에 한정됩니다. [Holdout 관측 수집](../experiments/ffn_layer_sensitivity/capture_ffn_holdout_observations.py)

### 2. 후속 구조적 프루닝과 폐루프 평가

초기 마스킹 보고 이후에 같은 제거 예산의 Expert FFN 구조적 프루닝 후보를 Dense와 비교한 **조건별 24회**의 폐루프 결과가 추가로 보고됐습니다. 아래 성공률·추론 시간·GPU 피크 메모리는 그 후속 평가의 집계입니다. 세부 체크포인트, 구조 슬라이싱·복원 경로와 24회 전체의 태스크·초기 상태 구성은 원시 산출물로 재검증하지 않았습니다. 실험 브리프 §5.4, 자료 E 2쪽 및 F 15쪽 요약.

| 지표 | Dense | 균일 프루닝 | 비균일 프루닝 |
| --- | ---: | ---: | ---: |
| 폐루프 성공 | 24/24 (100%) | 20/24 (83.3%) | 22/24 (91.7%) |
| 전체 평균 정책 추론 | 9.330초 | 9.531초 | 9.561초 |
| Expert Denoising 평균 | 752.1 ms | 740.6 ms | 741.3 ms |
| GPU 피크 메모리 | 1,670.4 MiB | 1,540.9 MiB | 1,540.9 MiB |

비균일 후보는 같은 예산의 균일 후보보다 2개 에피소드를 더 성공했습니다. 두 후보 모두 Dense보다 GPU 피크 메모리가 **7.8% 감소**했습니다. 기준 모델에서 Expert Denoising은 전체 정책 추론 시간의 약 **8.1%**였고, 해당 구간 자체의 개선폭은 약 **1.4–1.5%**였습니다. 전체 정책 추론 시간은 두 후보 모두 Dense보다 길었습니다. 이 결과를 바탕으로 추가 지연 최적화에서는 Expert보다 언어 FFN에 우선순위를 뒀습니다.

## Lightweight 후보 선택

Avg와 Max는 SigLIP·Projector 이후 베이스 카메라의 가로 인접 쌍을 집계해 모두 **256 → 128토큰**으로 줄였습니다. 손목 시점의 256토큰은 유지했습니다. 다음 기록은 통합 이전 실험 브리프 §5.1의 고정 관측 지연 중앙값과 별도 폐루프 성공 집계입니다. [Pooling 구현과 비교 설정](pi05_libero_vision_pooling.md)

| 비교 | 기준 | Avg Pooling | Max Pooling |
| --- | --- | --- | --- |
| 두 시점 Dense 파일럿 | Pooling OFF · 8.603초, 6/6 | 6.675초, 5/6 | 7.062초, 6/6 |
| Gemma p10 직접 비교 | 두 Pooling 모드 비교 | 7.698초, 29/30 | 6.813초, 29/30 |

p10에서 Max의 지연 중앙값은 Avg보다 **11.5%** 짧았고, 폐루프 30쌍의 성공 여부는 모두 일치했습니다.

초기 p10 + Max Pooling과 후속 p15 + 후행 패딩 제거 + Max Pooling을 거쳐, 공유용 `final`을 두 시점과 Pooling 없음으로 구성했습니다. 후속 80조건 기록에서 두 시점 Dense(패딩·Pooling OFF)는 **78/80**, p15 + 패딩 제거 + Max Pooling은 **72/80**이었습니다. Pool-off 후보는 Max Pooling의 LIBERO-10 실패 5건 중 4건을 회복했고 별도 50건 중 47건을 성공해, 선별 사례를 포함한 중간 합계 **51/55**가 보고됐습니다. 이 표본에는 실패를 기준으로 골라 재평가한 사례가 포함되고 25조건이 미완료 상태여서, 앞선 80조건 성공률과 직접 비교하기 어렵습니다. 공유용 설정의 동일 80조건 평가와 지연은 미확인입니다. 이 실험의 80조건은 VisionZip의 80회와 별개입니다. 실험 브리프 §5.2. [Lightweight 실행 가이드](pi05_libero_lightweight.md) · [서버 설정](../scripts/serve_libero_lightweight.py)

## 검증 범위와 재현 조건

| 경로 | 확인한 내용과 남은 검증 |
| --- | --- |
| 통합 추론 | [카메라 선택](../src/openpi/models_pytorch/pi0_pytorch_test.py), [전체 시점 Pooling](../src/openpi/models_pytorch/pi0_all_camera_pooling_test.py), [Prefix·KV Cache](../src/openpi/models_pytorch/pi0_vision_pooling_cache_test.py) 회귀 검사가 있습니다. [카메라 가이드](pytorch_inactive_images.md#cpu-검증)에는 해당 시점의 CPU fixture에서 신규 18개 및 기존 4개 사례가 통과한 기록이 있습니다. 이번 문서 작업에서는 통합 리비전에서 회귀 검사나 과거 서버 실험을 다시 실행하지 않았습니다. |
| FFN 프루닝 | [CPU fixture 보고](../pruning/verification/cpu_tests.json)에 소형 모델 저장·복원 등을 포함한 31개 검사 통과 기록이 있습니다. [사전 점검 보고](../pruning/verification/report.json)의 공식 체크포인트 검사는 미검증 상태입니다. 과거 모델 측정과 현재 CPU fixture 검증은 비교 대상과 환경이 다릅니다. |
| CPU FFN INT8 | Gemma FFN 한 층의 Linear를 동적 INT8로 바꿔 FP32 기준 출력과 비교하는 실험입니다. 소형 FFN에서 시작해 공식 가중치를 읽은 FFN, LIBERO 관측에서 수집한 첫 FFN 입력으로 비교하도록 구성했습니다. 전체 정책의 행동·성공률·추론 속도는 이 실험의 검증 범위 밖입니다. [CPU FFN INT8 실험](../experiments/cpu_ffn_int8/) |
| W8A8 | 공개 π0.5 W8A8 체크포인트는 **180개 Linear**, 로컬 내보내기 후보는 **252개 Linear**를 대상으로 합니다. 공개 모델 카드·manifest·정규화 통계·텐서 헤더의 출처를 기록하고 CPU 로더와 BitBLAS 실행·진단 경로를 통합했습니다. [W8A8 실행 기록과 기술적 한계](#w8a8-실행-기록과-기술적-한계) · [W8A8 가이드](../quantization/w8a8/README.md) · [공개 체크포인트 메타데이터](../quantization/w8a8/PUBLIC_CHECKPOINT.md) |

통합 [`pi05_libero` 설정](../src/openpi/training/config.py)은 `discrete_state_input=False`이며, 과거 VisionZip·FFN 민감도 스크립트는 `True`를 사용합니다. 프롬프트 구성이 달라질 수 있으므로 재현 시 코드·체크포인트 버전, 정규화 파일·토크나이저, 장치 배치·정밀도, 입력 설정, 노이즈 시드와 Denoising 횟수를 고정합니다. 폐루프에서는 suite, 태스크, 초기 상태, 재계획 간격, 최대 스텝을 맞추고 성공 수·요청 수·에피소드 시간을 남깁니다. 원시 타임스탬프를 보존하면 워밍업을 제외한 중앙값과 P95도 다시 계산할 수 있습니다. [VisionZip 의존성 기록](../experiments/visionzip/reproducibility/)

### W8A8 실행 기록과 기술적 한계

초기 GPU 서버 기록에서는 공개 π0.5 W8A8 체크포인트의 **180개 Linear 계층을 Strict Load**하는 데 성공했고, BitBLAS 커널 준비 중 `Matmul` 객체에 `torch_func` 속성이 없다는 오류가 발생했습니다. [초기 GPU 실행 및 오류 진단](../GPU_HANDOFF.md#41-bitblas-010post1-커널-준비-오류-진단)

후속 RTX A6000 W8A8 실행 요약에는 합성 입력 추론 중 **180개 INT8 계층 전부의 실제 BitBLAS 커널 호출**과 아래 측정값이 기록됐습니다.

| 지표 | 측정값 |
| --- | ---: |
| 평균 지연 | 589.96 ms |
| P50 지연 | 640.82 ms |
| P95 지연 | 662.52 ms |
| PyTorch 피크 할당 메모리 | 5.195 GiB |
| PyTorch 예약 메모리 | 5.334 GiB |

메모리 수치는 PyTorch 할당기 기준입니다. NVML 측정 실패로 BitBLAS·TVM의 외부 할당을 포함한 전체 GPU VRAM 사용량은 확인하지 못했습니다. 합성 입력 실행의 검증 범위는 GPU 추론과 INT8 호출이며, W8A8의 LIBERO 폐루프 성공률은 미확인입니다. [벤치마크 및 메모리 계측](../scripts/benchmark_pi05_fp_w8a8.py)

2026년 11월 4일 실험 기록에는 W8A8 추론 시간이 FP 기준의 **2배 이상**이었다는 잠정 관찰이 있습니다. 해당 FP 비교의 원시 결과와 실행 조건을 독립적으로 재확인하지 못해 확정적인 정량 비교로 사용하지 않았습니다. 활성값 양자화(Activation Quantization), 스케일 적용, BitBLAS 커널 실행 비용을 가능한 지연 요인으로 검토했으며 원인은 미확정입니다. W8A8 구현과 GPU 실행 경로 구축은 완료했으며, 추론 가속 및 GPU 메모리 절감 효과는 입증되지 않았습니다. 실험 브리프 §5.5.

## 출처와 라이선스 점검

- OpenPI 기준은 [`215abfb`](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)이며, 공식 README 원문을 [README_UPSTREAM.md](../README_UPSTREAM.md)에 보존했습니다. [Apache 라이선스](../LICENSE) · [Gemma 약관](../LICENSE_GEMMA.txt) · [OpenPI-DuQuant 라이선스](../quantization/w8a8/LICENSE.openpi_duquant) · [W8A8 NOTICE](../quantization/w8a8/NOTICE.md)
- Apache 2.0 §4(b)에 따라 배포 시 수정 파일에 변경 고지를 표시해야 합니다. 기준 버전과 대조한 결과, 기존 변경이 반영된 [`pi0_config.py`](../src/openpi/models/pi0_config.py), [`pi0_pytorch.py`](../src/openpi/models_pytorch/pi0_pytorch.py), [`serve_policy.py`](../scripts/serve_policy.py), [`examples/libero/main.py`](../examples/libero/main.py)는 파일 안에서 해당 변경 고지를 확인하지 못했습니다. 문서 단계의 소스 검토 항목으로 남겼습니다. [LIBERO 가이드](../examples/libero/README.md)에는 프로젝트의 문서 변경 고지가 있습니다. [Apache License 2.0 §4](https://www.apache.org/licenses/LICENSE-2.0.html)
- W8A8 적용 파일 두 곳의 출처 주석과 NOTICE에 OpenPI-DuQuant 기준 커밋, 변경 내역, BitBLAS 및 공개 체크포인트의 출처가 기록되어 있습니다. [W8A8 NOTICE](../quantization/w8a8/NOTICE.md)
- VisionZip의 논문과 공개 구현을 참고해 SigLIP 토큰 선택·병합을 적용했습니다. 시각화에는 공개 LIBERO 프레임을 사용했습니다. [VisionZip 논문](https://arxiv.org/abs/2412.04467) · [VisionZip 코드](https://github.com/JIA-Lab-research/VisionZip) · [LIBERO 데이터셋](https://huggingface.co/datasets/physical-intelligence/libero)
