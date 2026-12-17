# PyTorch π0.5 LIBERO의 베이스 카메라 토큰 Pooling

`Pi0Config.vision_token_pooling`은 `none`(기본값), `avg`, `max`를 지원합니다.
설정값을 덮어쓰려면 모델을 만들기 전에 `OPENPI_VISION_TOKEN_POOLING`을 지정합니다.
Dense PyTorch 로더와 [FFN 프루닝 체크포인트 로더](../pruning/README.md)는 모두
`PI0Pytorch`를 구성하고 공통 `embed_prefix` 메서드를 사용합니다. Pooling에 필요한
추가 체크포인트 파라미터는 없으므로 기존 로더와 체크포인트의 부속 파일을 그대로 사용합니다.

## 기존 분할 추론 평가기에서 실행

평가기에서 갱신된 모델 코드를 import할 수 있게 준비한 뒤, 기존 `serve_compare.py` 명령에
다음 두 환경 변수를 추가합니다. 평가기의 기존 `PYTHONPATH`와 장치 설정을 사용합니다.

```sh
OPENPI_SKIP_MASKED_VIEWS=1 OPENPI_VISION_TOKEN_POOLING=avg \
  "$model_python" -u "$eval_dir/serve_compare.py" dense --t400 --port "$port"
```

`OPENPI_VISION_TOKEN_POOLING`을 `none`, `avg`, `max` 중 하나로 지정합니다. 원본 체크포인트는
`dense`, 언어 FFN을 10% 프루닝한 체크포인트는 `pruned`로 실행합니다. 모드마다 새 프로세스를
시작합니다. `OPENPI_SKIP_MASKED_VIEWS=1`은 배치 전체에서 마스킹된 시점을 제외하는 기존 평가기 옵션입니다.
환경 변수로 값을 덮어쓰지 않은 경우, Python 호출부에서
`dataclasses.replace(model_config, vision_token_pooling="avg")`로 모드를 지정할 수도 있습니다.

## 카메라 구분과 Prefix 길이

LIBERO에서 베이스 카메라의 키는 `base_0_rgb`입니다. 분할 추론 평가기는 전처리한 이미지 텐서를
필터링해 새 리스트에 담은 뒤 `embed_prefix`에 전달합니다. 각 텐서는 필터링 과정에서 카메라 키를
유지하므로 손목 시점이 리스트의 첫 번째나 유일한 시점이어도 손목 카메라로 처리됩니다.
Pooling을 켠 상태에서 새로 만들거나 복사한 텐서로 `embed_prefix`를 호출할 때는 대응하는
`image_keys` 시퀀스를 함께 전달합니다.

SigLIP와 PaliGemma 프로젝터를 거친 뒤 `avg`와 `max`는 행 우선으로 배열된 베이스 카메라의
16×16 격자에서 가로로 인접한 토큰 두 개씩을 하나로 줄입니다. 두 모드 모두 16×8 격자를 만듭니다.
손목 시점의 토큰과 π0.5의 이산 상태를 포함한 패딩된 언어 토큰 200개는 값과 길이를 유지합니다.
완전히 마스킹된 오른쪽 손목 시점을 제외했을 때 실제 텐서 길이는 아래와 같습니다.

| 모드 | 시점 수 | 베이스 토큰 | 손목 토큰 | Prefix 및 KV Cache 길이 |
| --- | ---: | ---: | ---: | ---: |
| `none` | 2 | 256 | 256 | 712 |
| `avg` | 2 | 128 | 256 | 584 |
| `max` | 2 | 128 | 256 | 584 |

Prefill은 Prefix 텐서의 실제 길이로 KV Cache를 만듭니다. Denoising의 Attention Mask에도
같은 길이를 사용하며, Denoising의 Position ID는 언어 패딩을 제외한 **유효한** Prefix 토큰 수부터
시작합니다. 표준 모델 경로는 카메라 슬롯 세 개를 유지하므로 실제 길이는 968토큰과 840토큰입니다.

## CPU 검증

프로젝트 의존성과 패치된 Transformers를 설치한 환경에서 다음 테스트를 실행합니다.

```sh
JAX_PLATFORMS=cpu uv run pytest -q \
  src/openpi/models_pytorch/pi0_vision_pooling_test.py \
  src/openpi/models_pytorch/pi0_vision_pooling_cache_test.py
```

테스트는 고정된 프로젝터 출력 토큰과 소형 CPU Gemma를 사용해 실제 KV Cache 및 Denoising 경로를
검사합니다. CPU–T400 지연과 LIBERO 성공률은 실제 체크포인트로 별도 평가합니다.
통합 이전의 Avg·Max 비교는 [상세 실험 기록](research_evidence.md#lightweight-후보-선택)에 정리했습니다.
