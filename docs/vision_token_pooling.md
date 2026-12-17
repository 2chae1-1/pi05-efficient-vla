# PyTorch의 전체 카메라 토큰 Pooling 기준 구현

전체 카메라의 토큰 수를 절반으로 줄여 Gemma Prefill과 KV Cache 비용을 비교하는 기준 구현입니다. `Pi0Config.vision_token_pooling`의 기본값은 `"none"`이며 불리언 `True`가 전체 카메라 평균 Pooling을 켭니다. 문자열 `"avg"`·`"max"`는 [베이스 카메라 전용 모드](pi05_libero_vision_pooling.md)입니다.

## 서버 실행

[OpenPI PyTorch 환경](../README_UPSTREAM.md#pytorch-support)에서 Transformers 교체 파일을 적용합니다. `model.safetensors`와 정규화 파일이 포함된 체크포인트를 사용합니다. 아래 Python 설정으로 서버를 띄우고, 기준 모델을 실행할 때는 `vision_token_pooling=False`로 바꿉니다.

```python
import dataclasses
import pathlib

from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config

checkpoint = pathlib.Path("/path/to/pi05_libero_pytorch")
assert (checkpoint / "model.safetensors").is_file()

train_config = config.get_config("pi05_libero")
train_config = dataclasses.replace(
    train_config,
    model=dataclasses.replace(train_config.model, vision_token_pooling=True),
)
policy = policy_config.create_trained_policy(
    train_config,
    checkpoint,
    pytorch_device="cuda:0",
    sample_kwargs={"num_steps": 10},
)
websocket_policy_server.WebsocketPolicyServer(
    policy=policy,
    host="0.0.0.0",
    port=8000,
    metadata=policy.metadata,
).serve_forever()
```

이 설정은 PyTorch 경로에서 사용합니다. `serve_policy.py`는 Pooling 설정을 덮어쓰는 CLI 옵션을 제공하지 않습니다.

## Pooling 연산과 시퀀스 길이

`PI0Pytorch.embed_prefix`는 SigLIP와 PaliGemma 프로젝터가 만든 16×16 격자의 토큰을 가로로 두 개씩 평균 내 16×8로 줄입니다.

`pooled[b, row, col] = mean(original[b, row, 2*col:2*col+2])`

카메라별·샘플별로 적용하며 추가 가중치는 없습니다. SigLIP와 프로젝터는 원래 해상도로 연산합니다. 마스킹된 슬롯까지 임베딩할 경우 카메라 슬롯 `N`개와 패딩 포함 언어 토큰 `L`개의 Prefix는 **`256*N + L` → `128*N + L`**입니다. LIBERO의 베이스·왼쪽 손목·비활성 오른쪽 손목 슬롯과 언어 토큰 200개를 쓰면 아래와 같습니다.

| 항목 | Pooling 끔 | Pooling 켬 |
| --- | ---: | ---: |
| 카메라 슬롯당 토큰 수 | 256 | 128 |
| 카메라 슬롯 3개의 전체 이미지 토큰 수 | 768 | 384 |
| 실제 Prefix 길이 / 레이어별 KV Cache 길이 | 968 | 584 |
| Prefix와 행동 토큰 10개의 합계 | 978 | 594 |

마스크와 KV Cache는 실제 Prefix 길이를 사용합니다. Position ID는 유효 토큰을 기준으로 세며 Suffix는 유효 Prefix 토큰 수부터 시작합니다. Denoising의 모델 출력 형태는 `[batch, 10, 32]`입니다. CPU에서는 `torch.compile(..., backend="eager", fullgraph=True)`로 고정 형태 Prefix를 검사합니다. 전체 카메라 Pooling의 GPU 가속·VRAM·LIBERO 성공률은 아래 절차로 별도 평가하는 항목입니다.

## GPU 지연·메모리·캐시 검증

같은 GPU에서 Pooling 켬·끔을 새 프로세스로 비교합니다. 체크포인트, 정밀도, 배치, 관측·프롬프트·패딩, 행동 노이즈, Denoising 횟수, 컴파일 모드와 전력 설정을 고정합니다. GPU, 드라이버·CUDA·PyTorch·Transformers 버전과 소스 커밋을 기록합니다.

지연이 안정될 때까지 최소 20회 워밍업한 뒤 100회 이상 측정합니다. 로딩·컴파일·워밍업은 정상 상태 지연에서 제외합니다.

<details>
<summary>CUDA 시간·메모리 측정 예제</summary>

```python
import time

import numpy as np
import torch


@torch.inference_mode()
def measure_cuda(call, *, device="cuda:0", warmup=20, repeats=100):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize(device)
    base_allocated = torch.cuda.memory_allocated(device)
    base_reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)

    elapsed_ms = []
    for _ in range(repeats):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        call()
        torch.cuda.synchronize(device)
        elapsed_ms.append((time.perf_counter() - start) * 1000)

    return {
        "median_ms": float(np.median(elapsed_ms)),
        "p95_ms": float(np.percentile(elapsed_ms, 95)),
        "base_allocated_bytes": base_allocated,
        "base_reserved_bytes": base_reserved,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
```

</details>

호출 사이에 출력 참조를 해제하고 다음 구간을 각각 측정합니다.

1. **Prefix Prefill**은 이미지·언어 임베딩과 Prefix 캐시를 만드는 PaliGemma 순전파를 포함합니다.
   `sample_actions`의 마스크와 위치 정보를 사용합니다.
2. **Denoising 한 스텝**은 미리 계산한 Prefix 캐시와 고정된 `x_t`, 고정된 타임스텝으로
   `denoise_step`을 실행합니다. 메모리 기준값에 상주하는 캐시를 포함합니다.
3. **전체 행동 샘플링**은 전처리와 배치 구성을 마쳐 GPU에 올린 관측을 사용해
   `model.sample_actions(device, observation, noise=noise, num_steps=10)`을 실행합니다.
4. **End-to-End 정책 추론**은 `policy.infer(raw_observation, noise=noise)`로 전처리, 데이터 전송,
   출력 변환을 포함해 측정합니다. WebSocket 통신과 시뮬레이션을 포함한 경우 각각의 소요 시간을 별도로 보고합니다.

기존 `policy_timing.infer_ms`는 CPU 출력 전송과 명시적 CUDA 동기화 전에 끝납니다. GPU 비교는 위 예제처럼 호출 전후를 동기화합니다. 가중치·임시 텐서·컴파일·할당기를 포함하므로 GPU의 총 피크에서 KV Cache만의 효과를 읽을 수 없습니다.

<details>
<summary>캐시·Attention 형태 검사</summary>

계측과 별도로 `cache.get_seq_length()`와 레이어별 Key·Value 시퀀스 차원이 실제 Prefix 길이 `P`인지 확인합니다. Prefix Attention은 `[B, 1, P, P]`, Suffix는 `[B, 1, 10, P+10]`입니다. Position ID는 유효 토큰 마스크와 일치해야 합니다. Suffix는 `use_cache=False`로 실행되므로 여러 Denoising 스텝 뒤에도 캐시는 `P`를 유지합니다. 지연 측정 중에는 훅과 진단 로그를 끕니다.

</details>

## LIBERO 성공률 검증

[LIBERO 예제](../examples/libero/README.md)에 따라 환경을 준비하고, 위 Python 코드로 띄운 서버에
클라이언트를 연결합니다. `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`을 각각
평가합니다. 다음은 LIBERO 클라이언트 환경에서 실행하는 예입니다.

```bash
python examples/libero/main.py \
  --args.host 127.0.0.1 \
  --args.port 8000 \
  --args.task-suite-name libero_spatial \
  --args.num-trials-per-task 50 \
  --args.seed 7 \
  --args.video-out-path data/libero/pooling_on/seed7/libero_spatial
```

각 suite의 태스크·초기 상태, 시드, 224픽셀 리사이즈, 재계획 5스텝, 초기 안정화와 에피소드 제한을 맞춥니다. 체크포인트, 정규화, 정밀도와 Denoising 설정도 고정합니다. 여러 시드로 반복할 때 조건별 로그·영상을 따로 저장하고, 성공 수·전체 에피소드 수와 시드 간 편차 또는 불확실성 구간을 기록합니다.

행동 노이즈를 맞추려면 서버 Torch·CUDA 시드도 지정합니다. 두 궤적이 달라져도 정확히 같은 시점별 노이즈를 쓰려면 태스크·에피소드·재계획 단위로 기록한 노이즈를 `Policy.infer`에 전달합니다. 기본 WebSocket 클라이언트에서는 이 입력을 따로 연결해야 합니다.
