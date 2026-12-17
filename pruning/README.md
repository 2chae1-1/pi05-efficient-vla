# `pi05_libero`의 Action Expert·언어 백본 FFN 구조적 프루닝

FFN의 중간 채널을 줄이면 모델의 입출력 폭을 유지하면서 가중치 수를 줄일 수 있습니다. 이 실행기는 원본 `pi05_libero`의 가중치를 Magnitude Pruning으로 점수화하고 선택한 채널을 물리적으로 제거합니다. 학습이나 캘리브레이션 데이터가 필요 없습니다.

| 대상 | 변경 범위 | 주요 결과 |
| --- | --- | --- |
| `language` | Gemma 언어 FFN | p10에서 전체 파라미터가 5.01% 감소했습니다. [CPU–T400 비교](../docs/research_evidence.md#통합-이전-cput400-측정) |
| `expert` | Action Expert FFN | 마스킹으로 레이어별 민감도를 먼저 살폈습니다. 후속 구조적 프루닝에서 같은 예산의 비균일 배분이 균일 배분보다 더 많이 성공했습니다. [민감도·폐루프 비교](../docs/research_evidence.md#레이어-민감도와-action-expert-프루닝) |
| `both` | 언어와 Action Expert FFN | 두 영역의 가중치를 한 번에 줄입니다. 아래 CLI를 사용합니다. |
| `vision` | SigLIP FFN | 별도 두 Projection 슬라이싱을 사용합니다. [SigLIP 프루닝 및 실행](../docs/pi05_libero_vision_ffn.md) |

민감도 실험의 **마스킹**은 채널을 0으로 두고 행동 오차를 비교합니다. **구조적 프루닝**은 채널에 해당하는 가중치 행과 열을 잘라 실제 텐서 폭을 줄입니다.

## CPU 소형 모델 테스트

저장소 루트에서 실행합니다. 아래 테스트는 PyTorch만 필요하며 실제 체크포인트를 사용하지 않습니다.

```powershell
python -m unittest pruning.test_structured_ffn -v
python -m unittest pruning.test_run_structured_ffn -v
python -m unittest pruning.test_lm_head_audit -v
```

소형 모델로 물리적 폭 축소, 선택하지 않은 가중치, manifest와 state_dict 복원, BF16 행동 일치 및 `lm_head` 계측을 확인합니다. 실패하거나 출력이 달라지면 복원 성공으로 기록하지 않는지도 검사합니다. [기존 CPU 검사 결과](../docs/research_evidence.md#검증-범위와-재현-조건)

## 원본 PyTorch 체크포인트 준비

Python 3.11 이상, `transformers==4.53.2`와 `transformers_replace` 패치를 준비합니다. [OpenPI PyTorch 설치 절차](../README_UPSTREAM.md#pytorch-support)

입력은 `model.safetensors`를 포함한 원본 dense `pi05_libero` 디렉터리입니다. 공개 `gs://openpi-assets/checkpoints/pi05_libero`에 JAX `params`만 있다면, 먼저 저장소의 공식 변환기를 사용합니다. 아래 명령의 `--checkpoint-dir`는 **JAX 체크포인트의 params 디렉터리**입니다.

```powershell
uv run examples/convert_jax_model_to_pytorch.py --checkpoint-dir /path/to/pi05_libero/params --config-name pi05_libero --output-path checkpoints/pi05_libero_pytorch --precision bfloat16
```

이미 변환한 로컬 디렉터리를 사용합니다. OpenPI `download.maybe_download`가 지원하는 URI도 지정할 수 있으며, 이 경우 실행 중 다운로드합니다. 실행기에는 PyTorch 가중치가 필요합니다.

## 10% 제거 실행

아래 명령은 대상마다 새로운 출력 디렉터리를 사용합니다. 첫 번째 명령의 `--target expert`는 생략해도 같습니다.

```powershell
uv run python -m pruning.run_structured_ffn --checkpoint-dir checkpoints/pi05_libero_pytorch --output-dir checkpoints/pi05_libero_expert_ffn10 --device cuda --target expert
uv run python -m pruning.run_structured_ffn --checkpoint-dir checkpoints/pi05_libero_pytorch --output-dir checkpoints/pi05_libero_language_ffn10 --device cuda --target language
uv run python -m pruning.run_structured_ffn --checkpoint-dir checkpoints/pi05_libero_pytorch --output-dir checkpoints/pi05_libero_both_ffn10 --device cuda --target both
```

- **채널 제거.** 각 MLP에서 `gate_proj`·`up_proj`의 같은 출력 행과 `down_proj`의 대응 입력 열을 함께 자릅니다. `expert`·`language`·`both`는 선택한 FFN 외에 Attention, Embedding, `lm_head`, Vision 및 Action 입출력 Projection을 유지합니다. W8A8 교체 모듈에는 적용하지 않습니다.
- **정렬.** 기본값 `--prune-fraction 0.10 --multiple-of 1`에서 `gemma_300m`의 4,096채널은 3,686채널로 줄어듭니다(410개, 약 **10.009765625%** 제거). `--multiple-of 64`는 3,712채널을 남깁니다(**9.375%** 제거). 전체 모델 감소율의 분모는 원본 전체 파라미터입니다.
- **실행 순서.** 공식 `pi05_libero`를 읽고 BF16 선택 변환 → 원본 출력 확인 → 채널 제거·저장 → 압축 출력 확인 → 복원 후 출력 비교 순서로 진행합니다. 모듈 교체 중 `pytorch_compile_mode`를 끄며, 공식 설정의 선택적 FP32 가중치를 유지합니다.

## 실행 옵션

| 옵션 | 기본값 | 의미 |
| --- | --- | --- |
| `--checkpoint-dir` | 필수 | 원본 dense `model.safetensors`가 있는 로컬 디렉터리 또는 지원 URI |
| `--output-dir` | 필수 | 새 보고서·manifest·state_dict 디렉터리 |
| `--target` | `expert` | `expert`, `language`, `both`, `vision` 중 FFN 제거 대상 |
| `--device` | `cuda` | `cuda`, `cuda:N`, `cpu`; CPU에서도 BF16 가중치를 유지 |
| `--prune-fraction` | `0.10` | 선택한 대상마다 제거를 요청할 중간 채널 비율, `0 < 값 < 1` |
| `--multiple-of` | `1` | 유지할 FFN 차원의 정렬 단위, 양의 정수 |
| `--batch-size` | `1` | synthetic observation 배치 크기, 양의 정수 |
| `--num-steps` | `10` | Action 추론의 denoising step 수, 양의 정수 |
| `--seed` | `123` | 재사용할 고정 noise 생성 seed |
| `--preflight-only` | 꺼짐 | 다운로드·모델 로딩 없이 환경만 검사하고 미검증으로 기록 |
| `--skip-forward` | 꺼짐 | 압축·저장만 실행하며 출력·복원 Action 비교는 미검증 |
| `--no-save-state-dict` | 꺼짐 | JSON만 저장하며 복원 roundtrip은 미검증 |
| `-h`, `--help` | 해당 없음 | CLI 사용법 표시 |

## 대상별 예상 측정 항목

`before`와 `after`는 전체 모델과 각 FFN의 파라미터 수, dtype별 가중치 바이트·MiB를 담습니다. `expert_intermediate_sizes`와 `language_intermediate_sizes`는 레이어별 중간 폭입니다. `per_target.expert`와 `per_target.language`에는 선택한 대상의 지표가 기록됩니다.

| 항목 | 의미 |
| --- | --- |
| `ffn_parameters_before`, `ffn_parameters_after` | 해당 대상 FFN의 전후 파라미터 수 |
| `parameters_removed` | 해당 대상에서 실제 제거한 파라미터 수 |
| `ffn_parameter_reduction_pct` | 해당 대상의 원본 FFN 파라미터 수를 분모로 한 감소율 |
| `model_parameter_reduction_pct` | **원본 전체 모델 파라미터 수**를 분모로 한 해당 대상의 기여율 |
| `weight_bytes_removed`, `weight_mib_removed` | 해당 대상 FFN의 dtype을 반영한 가중치 감소량 |

보고서 최상위의 감소량과 감소율은 선택한 모든 대상의 실제 합계입니다. `ten_percent_projection`은 로드한 FFN의 차원과 `--multiple-of`로 계산한 10% 제거 예상치입니다. 로딩에 실패하거나 사전 점검만 하면 이 필드는 비워 둡니다.

아래 표는 로컬 공식 설정(`src/openpi/models/gemma.py`, `pi0_config.py`, `training/config.py`)에서 계산한 **설정 기반 예상치**입니다. 18개 레이어, bias 없는 세 FFN projection, `--prune-fraction 0.10 --multiple-of 1`을 기준으로 합니다. `P`는 `lm_head`를 포함한 원본 전체 모델의 중복 제거 파라미터 수이며, 실제 체크포인트를 로드해야 확인할 수 있습니다.

| 대상 | hidden / 원본 FFN 차원 | 레이어당 유지 / 제거 채널 | 예상 제거 파라미터 수 | 전체 모델 예상 감소율(%) |
| --- | --- | --- | --- | --- |
| `expert` (`gemma_300m`) | 1024 / 4096 | 3686 / 410 | 22,671,360 | `100 × 22,671,360 / P` |
| `language` (`gemma_2b`) | 2048 / 16384 | 14746 / 1638 | 181,149,696 | `100 × 181,149,696 / P` |
| `both` | 위 두 대상 | 위 두 대상 각각 적용 | 203,821,056 | `100 × 203,821,056 / P` |

bias 없는 한 FFN에서 제거할 파라미터 수는 `3 × hidden_size × removed_channels`입니다. 실제 체크포인트의 파라미터 수와 dtype은 보고서에서 측정하며, 위 계산을 실측값으로 사용하지 않습니다. `--multiple-of 64`를 사용하거나 제거 비율을 바꾸면 이 표와 달라집니다.

## 출력 및 복원 비교

고정 노이즈, 합성 이미지, BOS 토큰으로 `sample_actions`를 실행합니다. 기본 배치 1의 원시 모델 출력은 `[1, 10, 32]`입니다. 실제 LIBERO 정책 출력 `[10, 7]`과 성공률은 별도 평가 대상입니다.

원본과 압축 모델의 출력은 형태를 비교합니다. 복원 검사는 압축 직후와 복원 후를 같은 관측·노이즈·Denoising 횟수·장치에서 실행해 형태, dtype, 유한값과 `torch.testing.assert_close(rtol=1e-5, atol=1e-6)`를 확인합니다. 결과와 최대 절대 차이는 `verification.restore_roundtrip`, 복원 출력 정보는 `outputs.restored`에 저장합니다.

<details>
<summary>Action Expert lm_head 사용 여부와 메모리 추정</summary>

행동 생성은 `denoise_step()`에서 Expert의 hidden state를 구해 `action_out_proj`로 넘깁니다. `lm_head`는 저장·복원 대상에 포함됩니다. [Denoising 경로](../src/openpi/models_pytorch/pi0_pytorch.py) · [Expert 순전파](../src/openpi/models_pytorch/gemma_pytorch.py)

실행기는 원본·압축·복원 `sample_actions` 호출마다 임시 forward-pre-hook으로 head 호출 수를 관측하고, 각 `outputs.*.lm_head_usage`에 `called_on_observed_sample_actions` 또는 `not_called_on_observed_sample_actions`와 `forward_calls`를 기록합니다. 생략하거나 실패한 호출은 미검증으로 남깁니다. 이 관측은 실행한 synthetic 추론 경로에 한정됩니다. **`lm_head`는 제거하지 않고 저장·복원합니다.**

실제 로드한 모델의 `before.action_expert_lm_head`와 `after.action_expert_lm_head`에 파라미터 수, dtype별 바이트와 MiB를 보고합니다. `shared_with_rest`와 `exclusive`는 모델의 다른 부분과 공유하는 파라미터를 구분합니다. head 메모리는 전체 모델 메모리에 이미 포함되므로 두 값을 더하지 않습니다. 공유 파라미터가 있으면 head의 전체 바이트가 제거 시 회수 가능한 메모리와 같지 않을 수 있습니다.

아래 표는 `gemma_300m`의 hidden width 1024, vocabulary 257152, bias 없는 head에서 계산한 **추정값**입니다.

| 항목 | 설정 기반 추정값 |
| --- | --- |
| `lm_head` 파라미터 수 | 263,323,648 |
| BF16 가중치 메모리 | 526,647,296 bytes / 502.25 MiB |
| FP32 가중치 메모리 | 1,053,294,592 bytes / 1004.5 MiB |

</details>

## 산출물과 상태

매 실행마다 새로운 `--output-dir`를 사용합니다. 기존 산출물이 있으면 실패 기록이 이전 성공 결과와 섞이지 않도록 덮어쓰지 않습니다.

| 파일 | 내용 |
| --- | --- |
| `report.json` | 선택 대상, 전후 전체/Expert FFN/Language FFN/`lm_head` 파라미터 수와 가중치 바이트·MiB, 대상별 실제 감소율, 대상별 10% 제거 예상치, FFN 차원, 원본·압축·복원 출력, head 호출 관측, 복원 비교 및 오류 |
| `pruning_manifest.json` | 선택 대상, 원본 모델 설정, 대상별 파라미터 감소량, 레이어별 새 차원과 유지 인덱스, 실제 제거율, state_dict 복원 정보 |
| `pruned_state_dict.pt` | 물리적으로 크기가 줄어든 전체 모델 state_dict. 기본으로 저장 |

가중치 메모리는 동일한 파라미터 객체의 중복을 제거한 `numel() * element_size()` 합계입니다. 서로 다른 Parameter 객체가 같은 storage를 공유하는 경우까지 중복 제거하지는 않습니다. BF16/FP32 혼합 dtype을 반영하며 activation, KV cache, CUDA allocator 메모리 및 최대 VRAM 사용량은 포함하지 않습니다. 직렬화 파일 크기는 별도로 기록합니다.

| 상태 | 종료 코드 | 의미 |
| --- | ---: | --- |
| `completed` | 0 | 압축과 출력 형태 검사, 복원 모델의 행동 일치까지 통과 |
| `partial` / `unverified` | 2 | `--skip-forward`, `--no-save-state-dict` 또는 원본 추론 실패 등으로 일부 검사를 수행할 수 없음 |
| `failed` | 1 | 파일·의존성 오류, state_dict 로딩 실패, 복원 추론 실패 또는 출력 불일치. 복원 실패는 `restore_roundtrip.status="failed"`로 기록 |

체크포인트나 의존성이 없으면 전후 수치와 출력 형태는 `null`, 가중치 산출물은 `not_saved`입니다. 잘못된 CLI 인자나 기존 출력 경로는 실행 전에 거부합니다.

모델을 실행하지 않고 환경만 검사하려면 다음과 같이 실행합니다. 이 경우 다운로드하지 않으며 결과는 `unverified`입니다.

```powershell
python -m pruning.run_structured_ffn --checkpoint-dir checkpoints/pi05_libero_pytorch --output-dir checkpoints/pi05_libero_preflight --preflight-only
```

GPU 없이 충분한 RAM으로 압축·저장만 시도하려면 `--device cpu --skip-forward`를 사용합니다. BF16 가중치를 유지하고 출력 검증과 복원 roundtrip은 미검증으로 남깁니다. `--no-save-state-dict`를 사용하면 JSON만 저장하며 해당 manifest만으로는 모델을 복원할 수 없습니다. 전체 체크포인트 로딩·저장·복원에는 상당한 RAM과 디스크 공간이 필요합니다.

## 압축 모델 복원

동일한 OpenPI/Transformers 환경에서 다음 함수를 사용합니다. 원본 체크포인트를 다시 다운로드하지 않습니다.

```python
from pruning.run_structured_ffn import load_pruned_model

model = load_pruned_model("checkpoints/pi05_libero_language_ffn10", device="cuda")
# 준비된 observation/noise로 model.sample_actions(...) 호출
```

`load_pruned_model()`은 manifest의 레이어별 `part`와 폭으로 `PI0Pytorch`를 재구성한 뒤 `torch.load(weights_only=True)`와 `load_state_dict(strict=True)`로 가중치를 읽습니다. BF16 변환과 기존 tied weight 관계를 유지합니다. manifest는 압축된 구조를 만드는 데 사용합니다. 정책으로 서빙하려면 원본 토크나이저, 정규화 자산, 전후처리를 연결합니다. `create_trained_policy`는 원본 `model.safetensors` 대신 이 state_dict를 읽을 수 없습니다.

실제 체크포인트로 실행할 때는 로딩·저장·복원에 필요한 RAM과 디스크, CUDA와 BF16을 지원하는 GPU 및 여유 VRAM을 준비합니다. `completed`와 `restore_roundtrip.status="passed"`를 확인하고, 지연·피크 VRAM·LIBERO 성공률은 같은 조건의 Dense와 비교합니다.

<details>
<summary>기존 사전 점검과 CPU 기록</summary>

[`verification/report.json`](verification/report.json)은 Python 3.10 CPU 환경의 `--preflight-only` 기록입니다. 해당 환경에는 OpenPI 의존성과 로컬 체크포인트가 없었습니다. [`verification/cpu_tests.json`](verification/cpu_tests.json)은 소형 모델의 검사 환경과 결과를 기록합니다. `cpu_proof_result.json`은 25% 제거의 toy·분석 예제입니다.

</details>
