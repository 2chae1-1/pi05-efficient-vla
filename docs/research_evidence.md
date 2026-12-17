# 상세 실험 기록과 검증 범위

저장소의 CPU–T400 측정 요약과 보관된 실험 브리프 §5를 바탕으로 정리했습니다. VisionZip, Action Expert, Lightweight 후보의 수치는 통합 전 실험 집계입니다. 당시 체크포인트와 서버 원시 로그는 이 문서에서 확인할 수 없습니다. [프로젝트 개요](../README.md)


## 통합 이전 CPU–T400 측정

| 독립 비교 | 전후 결과 | 조건과 해석 |
| --- | --- | --- |
| 비활성 카메라 생략 | 정책 추론 중앙값 **10.363 → 7.471초**(27.9% 감소), Prefix **968 → 712토큰** | `98f124f` 기반 Dense 서버, 오른쪽 손목 생략. 행동 최대 절대 차이 약 **2.0 × 10⁻⁷**. [구현](pytorch_inactive_images.md) |
| Gemma 언어 FFN p10 | 정책 추론 중앙값 **11.799 → 10.855초**(8.0% 감소), 전체 모델 파라미터 **5.01% 감소** | 언어 FFN 18층의 중간 폭 **16,384 → 14,746**(채널 약 10% 감소). 별도 LIBERO-Spatial 태스크 0의 초기 상태 0–6에서 Dense와 p10 모두 **7/7**. [프루닝](../pruning/README.md) |
| 후행 패딩 제거 | 정책 추론 중앙값 **6.221 → 5.757초**(7.5% 감소), KV Cache 생성 중앙값 **4.317 → 3.763초**(12.8% 감소) | p10 + Max Pooling에서 패딩 제거만 변경. 행동 최대 절대 차이 **2.23 × 10⁻⁷**. 별도 폐루프 20쌍에서 둘 다 **19/20**이며 쌍별 성공 여부도 일치. [동일 노이즈 행동 비교 코드](../experiments/visionzip/test_real_action_equivalence.py) |
| SigLIP FFN | 이미지 인코딩 **1.218 → 1.077초**, 정책 추론 **7.816 → 7.626초** | 중간 폭 **4,304 → 3,904**(채널 9.29% 감소). Gemma 프루닝과 Max Pooling을 적용한 구성에서 추가 정책 가속은 확인하지 못함. [SigLIP 구현](pi05_libero_vision_ffn.md) |

고정 관측 비교는 동일한 입력과 노이즈로 워밍업 2회, 본측정 10회를 진행했습니다. 비교마다 기준 구성이 달라 개선율을 합산하지 않습니다. CPU 세부 사양과 요청별 분포는 요약에 남아 있지 않습니다. [CPU–T400 실험 코드 기준](libero_t400_results.md)

별도 CPU 프로파일에서 정책 추론 중앙값은 **9.614초**였습니다. 임베딩 **1.549초**와 KV Cache 생성 **7.277초**는 구간별로 집계한 중앙값입니다. 출처는 실험 브리프 §5.1입니다.

## VisionZip 폐루프 평가

### 비교 설정

- **장치 및 입력.** CPU Prefill, NVIDIA T400 Denoising. 두 모드의 패딩 처리와 `discrete_state_input=True` 조건은 같습니다.
- **평가.** LIBERO-10 태스크 10개 × 초기 상태 ID 0–3으로 모드당 **40회** 비교했습니다. 시드는 123이고, Denoising 10회 후 예측한 행동 10개 중 5개를 실행하고 재계획했습니다.
- **압축 범위.** 왼쪽 손목의 256토큰을 유지했습니다. `merge128`은 베이스 시점만 **256 → 128토큰**으로 줄입니다. `select96`은 토큰 선택만 하는 별도 모드입니다. 출처는 실험 브리프 §5.3입니다. [캠페인 설정](../experiments/visionzip/run_visionzip_campaign.py) · [Prefix 런타임](../experiments/visionzip/visionzip_runtime.py)

| 지표 | Dense | VisionZip `merge128` | 변화 |
| --- | ---: | ---: | --- |
| 전체 이미지 토큰 | 512 | 384 | 25.0% 감소 |
| 요청당 평균 추론 시간 | 9.865초 | 8.026초 | 18.6% 감소 |
| LIBERO-10 성공 | 39/40 (97.5%) | 32/40 (80.0%) | 17.5%p 감소 |
| 전체 정책 요청 수 | 2,029 | 2,681 | 32.1% 증가 |
| 평균 에피소드 시간 · 실패 포함 | 542.9초 | 591.5초 | 9.0% 증가 |

### 실패 사례

실패는 태스크 6·8·9에 집중됐습니다. 태스크 6의 초기 상태 0에서는 Dense가 **215스텝·43요청** 후 성공했고, `merge128`은 **520스텝·104요청** 후 실패했습니다. Dense 궤적의 관측 26개를 같은 노이즈로 재생하자 일부 위치 성분의 행동 명령도 달랐습니다. 토큰 병합으로 경계나 상대 위치 정보가 약해졌을 가능성이 있습니다. 출처는 실험 브리프 §5.3과 자료 E 1–2쪽, F 1–4·13쪽입니다. [롤아웃 진단](../experiments/visionzip/rollout_visionzip_diagnostic.py) · [분할 추론 계측](../experiments/visionzip/split_t400_timed.py)

![LIBERO 장면의 원본 256토큰, 주요 토큰 96개, 병합 기준점 32개 비교](../experiments/visionzip/comparison_96_128.png)

토큰 오버레이는 공개 LIBERO 데이터의 시뮬레이션 프레임 위에 SigLIP Attention으로 고른 주요 토큰(노란색)과 Key 유사도 기반 병합의 기준점(청록색)을 표시한 이미지입니다. [Physical Intelligence LIBERO 데이터셋](https://huggingface.co/datasets/physical-intelligence/libero) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [단일 프레임 추출](../experiments/visionzip/extract_libero_image.py) · [토큰 시각화](../experiments/visionzip/visualize_compression.py) · [에피소드 시각화](../experiments/visionzip/visualize_libero_samples.py)

## 레이어 민감도와 Action Expert 프루닝

### 1. 마스킹 기반 배분 검증

LIBERO-10의 초기 상태 0과 노이즈 시드 123·456·789로 언어 18층과 Expert 18층을 한 층씩 비교했습니다. **36 × 10 × 3 = 1,080개 조건**에서 해당 FFN의 중간 활성값을 약 15% 마스킹했습니다. CPU에서 Prefill, T400에서 Denoising 10회를 실행했습니다. 배분에 사용한 30개 조건 모두에서 Expert 0·17층이 가장 민감했습니다. 전 레이어의 원시 결과는 브리프에 포함되지 않았습니다. [관측 수집](../experiments/ffn_layer_sensitivity/capture_ffn_observations.py) · [민감도 실험](../experiments/ffn_layer_sensitivity/campaign_layer_sensitivity.py)

| 배분 | 레이어별 마스킹 채널 |
| --- | --- |
| 균일 | Expert 18층에서 각각 614개 |
| 비균일 | 0·17층은 각각 410개, 1–6·8·10층은 각각 665개, 나머지는 각각 614개 |

두 배분의 대상은 모두 **11,052채널**, 대응 가중치는 **33,951,744개**입니다. 마스킹 동안 가중치 형태는 유지했고, Dense 언어 백본을 사용했습니다. 비전 토큰 압축과 양자화는 껐습니다. 아래 RMSE는 같은 입력·노이즈에서 Dense 대비 **첫 5개 예측 행동의 평균 RMSE**입니다. 출처는 실험 브리프 §5.4입니다. [동일 예산 배분](../experiments/ffn_layer_sensitivity/compare_expert_allocation.py) · [Holdout 비교](../experiments/ffn_layer_sensitivity/compare_expert_holdout.py)

| 검증 범위 | 균일 RMSE | 비균일 RMSE | 상대 감소 |
| --- | ---: | ---: | ---: |
| 배분 선정 관측 30개 조건 · 초기 상태 0, 태스크 10개 × 노이즈 3개 | 0.022977 | 0.018990 | **17.35%** |
| 새 초기 상태 90개 조건 · 같은 태스크에서 상태 ID 1–3 × 태스크 10개 × 노이즈 3개 | 0.022276 | 0.018416 | **17.33%**, 90/90 개선 |
| 작업 중간 관측 30개 조건 · 태스크 6의 성공 궤적 1개에서 10시점 × 노이즈 3개 | 0.023931 | 0.019286 | **19.41%**, 30/30 개선 |

새 초기 상태는 같은 태스크를 대상으로 합니다. 중간 관측은 단일 에피소드의 상관된 표본입니다. 두 결과의 일반화 범위는 해당 태스크와 궤적에 한정됩니다. [Holdout 관측 수집](../experiments/ffn_layer_sensitivity/capture_ffn_holdout_observations.py)

### 2. 후속 구조적 프루닝과 폐루프 평가

다음에는 같은 예산으로 채널을 물리적으로 제거하고 Dense와 **조건별 24회**의 폐루프 평가를 비교했습니다. 아래 집계의 체크포인트, 구조 슬라이싱·복원 경로와 전체 태스크·초기 상태 구성은 원시 산출물로 확인되지 않았습니다. 출처는 실험 브리프 §5.4와 자료 E 2쪽, F 15쪽입니다.

| 지표 | Dense | 균일 프루닝 | 비균일 프루닝 |
| --- | ---: | ---: | ---: |
| 폐루프 성공 | 24/24 (100%) | 20/24 (83.3%) | 22/24 (91.7%) |
| 전체 평균 정책 추론 | 9.330초 | 9.531초 | 9.561초 |
| Expert Denoising 평균 | 752.1 ms | 740.6 ms | 741.3 ms |
| GPU 피크 메모리 | 1,670.4 MiB | 1,540.9 MiB | 1,540.9 MiB |

두 후보 모두 Dense보다 GPU 피크 메모리가 **7.8%** 줄었습니다. Expert Denoising은 Dense 정책 지연의 **약 8.1%**였고, 이 구간의 개선폭은 **약 1.4–1.5%**였습니다. 전체 지연은 늘어 이후 언어 FFN에 우선순위를 뒀습니다.

## Lightweight 후보 선택

아래는 베이스 카메라 Pooling의 고정 관측 지연 중앙값과 별도 폐루프 성공 수입니다. 출처는 실험 브리프 §5.1입니다. [토큰 수와 적용 방법](pi05_libero_vision_pooling.md)

| 비교 | 기준 | Avg Pooling | Max Pooling |
| --- | --- | --- | --- |
| 두 시점 Dense 파일럿 | Pooling OFF · 8.603초, 6/6 | 6.675초, 5/6 | 7.062초, 6/6 |
| Gemma p10 직접 비교 | 두 Pooling 모드 비교 | 7.698초, 29/30 | 6.813초, 29/30 |

p10에서 Max의 지연 중앙값은 Avg보다 **11.5%** 짧았고, 폐루프 30쌍의 성공 여부는 모두 일치했습니다.

| 후속 비교 | LIBERO 결과 |
| --- | --- |
| 두 시점 Dense · 패딩 제거와 Pooling 끔 | **78/80** |
| p15 + 패딩 제거 + Max Pooling | **72/80** |
| p15 + 패딩 제거 · Pooling 끔 | Max가 실패한 LIBERO-10 사례 **5건 중 4건** 회복, 별도 시도 **47/50**, 중간 집계 **51/55** |

Pooling을 끈 후보에는 실패를 기준으로 선별한 재평가 사례가 포함돼 있고 25조건이 남았습니다. 공유용 `final`의 동일 80조건 성공률과 지연은 미확인입니다. VisionZip의 80회는 별도 평가입니다. 출처는 실험 브리프 §5.2입니다. [Lightweight 실행 가이드](pi05_libero_lightweight.md) · [서버 설정](../scripts/serve_libero_lightweight.py)

## W8A8 실행 기록과 기술적 한계

초기 서버에서 공개 체크포인트의 **180개 Linear를 Strict Load**했습니다. BitBLAS 커널 준비는 `Matmul.torch_func` 속성 오류로 중단됐습니다. 후속 RTX A6000 실행에서는 합성 입력 추론 중 **180개 INT8 계층 모두**에서 BitBLAS 커널 호출을 확인했습니다. [초기 GPU 환경과 오류 진단](../GPU_HANDOFF.md#41-bitblas-010post1-커널-준비-오류-진단)

| 지표 | 측정값 |
| --- | ---: |
| 평균 지연 | 589.96 ms |
| P50 지연 | 640.82 ms |
| P95 지연 | 662.52 ms |
| PyTorch Peak Allocated | 5.195 GiB |
| PyTorch Peak Reserved | 5.334 GiB |

메모리 수치는 PyTorch 할당기 범위만 집계하므로 BitBLAS·TVM 등이 할당기 외부에서 확보한 CUDA 메모리는 집계에서 빠집니다. NVML 측정 오류로 전체 프로세스와 장치 VRAM을 확인하지 못했습니다. LIBERO 폐루프 성공률도 미확인입니다. [벤치마크 및 메모리 계측](../scripts/benchmark_pi05_fp_w8a8.py)

2026년 11월 4일 기록에는 W8A8 추론 시간이 FP의 **2배 이상** 걸린 초기 관찰이 있습니다. FP 원시 결과와 실행 조건이 확인되지 않아 이 배율은 직접 비교에 쓰지 않았습니다. 활성값 양자화, 스케일 적용, 커널 실행 비용이 후보였으나 지연 원인은 확인하지 못했습니다. 가속과 GPU 메모리 절감은 비교 결과로 확인되지 않았습니다. 출처는 실험 브리프 §5.5입니다.

## 검증 범위와 재현 조건

실제 로봇과 Jetson 성능은 미확인입니다.

| 경로 | 확인한 내용과 남은 검증 |
| --- | --- |
| 통합 추론 | [카메라 선택](../src/openpi/models_pytorch/pi0_pytorch_test.py), [전체 시점 Pooling](../src/openpi/models_pytorch/pi0_all_camera_pooling_test.py), [Prefix·KV Cache](../src/openpi/models_pytorch/pi0_vision_pooling_cache_test.py) 회귀 검사가 있습니다. [카메라 가이드](pytorch_inactive_images.md#cpu-검증)에는 해당 시점의 CPU fixture에서 신규 18개 및 기존 4개 사례가 통과한 기록이 있습니다. CPU 테스트는 카메라 선택과 캐시 동작을 확인했습니다. |
| FFN 프루닝 | [CPU fixture 보고](../pruning/verification/cpu_tests.json)에 소형 모델 저장·복원 등을 포함한 31개 검사 통과 기록이 있습니다. [사전 점검 보고](../pruning/verification/report.json)의 공식 체크포인트 검사는 미검증 상태입니다. |
| CPU FFN INT8 | Gemma FFN 한 층의 Linear를 동적 INT8로 바꿔 FP32 기준 출력과 비교하는 실험입니다. 소형 FFN에서 시작해 공식 가중치를 읽은 FFN, LIBERO 관측에서 수집한 첫 FFN 입력으로 비교하도록 구성했습니다. 전체 정책의 행동·성공률·추론 속도는 이 실험의 검증 범위 밖입니다. [CPU FFN INT8 실험](../experiments/cpu_ffn_int8/) |
| W8A8 | 공개 π0.5 W8A8 체크포인트는 **180개 Linear**, 로컬 내보내기 후보는 **252개 Linear**를 대상으로 합니다. 공개 모델 카드·manifest·정규화 통계·텐서 헤더의 출처를 기록하고 CPU 로더와 BitBLAS 실행·진단 경로를 통합했습니다. [W8A8 실행 기록과 기술적 한계](#w8a8-실행-기록과-기술적-한계) · [W8A8 가이드](../quantization/w8a8/README.md) · [공개 체크포인트 메타데이터](../quantization/w8a8/PUBLIC_CHECKPOINT.md) |

통합 [`pi05_libero` 설정](../src/openpi/training/config.py)은 `discrete_state_input=False`이며, 과거 VisionZip·FFN 민감도 스크립트는 `True`를 사용합니다. 프롬프트 구성이 달라질 수 있으므로 재현 시 코드·체크포인트 버전, 정규화 파일·토크나이저, 장치 배치·정밀도, 입력 설정, 노이즈 시드와 Denoising 횟수를 고정합니다. 폐루프에서는 suite, 태스크, 초기 상태, 재계획 간격, 최대 스텝을 맞추고 성공 수·요청 수·에피소드 시간을 남깁니다. 원시 타임스탬프를 보존하면 워밍업을 제외한 중앙값과 P95도 다시 계산할 수 있습니다. [VisionZip 의존성 기록](../experiments/visionzip/reproducibility/)

### 연구 스크립트 경로와 장치 지정

- `OPENPI_CHECKPOINT_DIR`에 로컬 `pi05_libero` 체크포인트 디렉터리를 지정합니다. 가중치는 `model.safetensors`, 정규화 통계는 `assets/physical-intelligence/libero/norm_stats.json`에서 읽습니다. 토크나이저는 기존 `OPENPI_DATA_HOME` 캐시의 `big_vision/paligemma_tokenizer.model`을 사용합니다.
- 필요한 스크립트에 `LIBERO_OBSERVATION`(관측 NPZ), `SIGLIP_WEIGHTS`(SigLIP NPZ), `LIBERO_DATASET_DIR`(LIBERO Parquet 데이터셋 루트)을 지정합니다. FFN 파일 입력은 기존 `--observation`, `--manifest`, `--campaign-dir`와 홀드아웃의 `--observations-dir`, `--allocation-dir`로 지정할 수 있습니다. 기본 출력 위치는 체크아웃 아래의 기존 `outputs/` 및 `runs/` 하위 구조를 따릅니다.
- VisionZip·FFN 캠페인에서 별도 시뮬레이터 Python은 `--libero-python` 또는 `LIBERO_PYTHON`으로 지정합니다. `LIBERO_CONFIG_PATH`와 `LIBERO_OSMESA_LIB_DIR`을 실제 디렉터리로 설정하고 LIBERO 서브모듈을 준비합니다. FFN 캠페인의 `--check-only`는 모델 환경의 사전 검사만 실행합니다. [VisionZip 캠페인](../experiments/visionzip/run_visionzip_campaign.py) · [FFN 캠페인](../experiments/ffn_layer_sensitivity/run_ffn_campaign.py)
- T400 검사가 있는 VisionZip 분할 추론과 FFN 실험은 호출 환경의 `CUDA_VISIBLE_DEVICES`에 T400의 전체 UUID 하나를 지정합니다. FFN CPU 관측 수집은 해당 GPU의 점유를 확인한 뒤 CUDA를 숨깁니다. 일반 SigLIP 시각화는 GPU 한 대가 보이면 실행할 수 있습니다. `test_real_action_equivalence.py`와 `test_visionzip_actions.py`는 원래 실험 환경의 `split_t400` 모듈을 별도로 필요로 합니다.

## 출처와 라이선스

- OpenPI 기준은 [`215abfb`](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)이며, 공식 README 원문을 [README_UPSTREAM.md](../README_UPSTREAM.md)에 보존했습니다. [Apache 라이선스](../LICENSE) · [Gemma 약관](../LICENSE_GEMMA.txt) · [OpenPI-DuQuant 라이선스](../quantization/w8a8/LICENSE.openpi_duquant) · [W8A8 NOTICE](../quantization/w8a8/NOTICE.md)
- W8A8 적용 파일 두 곳의 출처 주석과 NOTICE에 OpenPI-DuQuant 기준 커밋, 변경 내역, BitBLAS 및 공개 체크포인트의 출처가 기록되어 있습니다. [W8A8 NOTICE](../quantization/w8a8/NOTICE.md)
- VisionZip 논문과 공식 구현을 참고했습니다. 공식 코드의 CLIP 비전 인코더 경로와 달리, 이 저장소에서는 π0.5의 SigLIP Attention으로 주요 토큰을 선택하고 Key 유사도로 나머지 토큰을 병합합니다. 개발 당시 참조 이력과 직접 이식 여부는 확인되지 않았습니다. [VisionZip 논문](https://arxiv.org/abs/2412.04467) · [공식 구현](https://github.com/JIA-Lab-research/VisionZip/tree/main/visionzip)
- LIBERO 이미지 4개는 Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, Peter Stone의 LIBERO를 Physical Intelligence가 배포한 데이터셋에서 가져왔습니다. `comparison_96_128.png`는 첫 에피소드의 베이스 카메라 첫 프레임을 사용했습니다. `episode_000000.png`, `episode_000001.png`, `episode_000002.png`는 각 에피소드의 시작·중간·마지막 프레임을 사용했습니다. 프레임을 224×224로 리사이즈하고 주요 토큰과 병합 기준점을 각각 노란색과 청록색으로 표시했습니다. [LIBERO 논문](https://arxiv.org/abs/2306.03310) · [Physical Intelligence LIBERO 데이터셋](https://huggingface.co/datasets/physical-intelligence/libero) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

<details>
<summary>수정 파일의 라이선스 고지 기록</summary>

Apache 2.0 §4(b)에 따라 [`pi0_config.py`](../src/openpi/models/pi0_config.py), [`pi0_pytorch.py`](../src/openpi/models_pytorch/pi0_pytorch.py), [`serve_policy.py`](../scripts/serve_policy.py), [`examples/libero/main.py`](../examples/libero/main.py)의 상단에 OpenPI 기준 변경 사항을 설명하는 고지를 추가했습니다. [LIBERO 가이드](../examples/libero/README.md)에도 문서 변경 고지가 있습니다. [Apache License 2.0 §4](https://www.apache.org/licenses/LICENSE-2.0.html)

</details>
