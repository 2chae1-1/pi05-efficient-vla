# PyTorch의 전체 카메라 토큰 Pooling 기준 구현

`Pi0Config.vision_token_pooling`의 기본값은 `"none"`입니다. 불리언 값 `True`는 이 문서에서
설명하는 전체 카메라 평균 Pooling을 켭니다. PyTorch pi05에서 `"avg"`와 `"max"`는 베이스
카메라에만 Pooling을 적용합니다. 체크포인트 가중치 변경이나 미세 조정 없이 PyTorch `pi05_libero`에
전체 카메라 Pooling을 적용하는 예는 다음과 같습니다.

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

PyTorch 체크포인트와 그에 대응하는 정규화 파일을 사용합니다. `create_trained_policy`는
`model.safetensors`가 있으면 PyTorch를 선택합니다. 이 기능은 JAX 체크포인트에서 사용할 수 없습니다.
기존 `serve_policy.py` CLI는 모델 설정을 덮어쓰는 옵션을 제공하지 않으므로 위 Python 설정을 사용합니다.
비교 실행에서는 `vision_token_pooling`만 `False`로 바꿉니다. PyTorch 모델을 불러오기 전에 저장소에서
요구하는 Transformers 교체 파일을 설치합니다. [OpenPI PyTorch 설정](../README_UPSTREAM.md#pytorch-support)

## Pooling 연산과 시퀀스 길이

`PI0Pytorch.embed_prefix`는 각 카메라의 `embed_image` 출력에 곧바로 Pooling을 적용합니다.
이 출력은 SigLIP와 PaliGemma 프로젝터를 거친 결과입니다. 행 우선 순서의 16×16 패치 격자에서
`pooled[b, row, col] = mean(original[b, row, 2*col:2*col+2])`를 계산합니다.
토큰 수는 256개에서 16×8 = 128개로 줄어듭니다. 카메라별·배치 샘플별로 독립적으로 적용하며
추가 파라미터는 없습니다. SigLIP와 프로젝터는 원래 해상도에서 연산합니다.

카메라 슬롯이 `N`개이고 패딩을 포함한 언어 토큰이 `L`개일 때 실제 Prefix 길이는 Pooling을 끄면
`256*N + L`, 켜면 `128*N + L`입니다. 이 기준 구현은 마스킹된 슬롯을 포함해 카메라 슬롯 전체를
임베딩하고 유지합니다. 기본 LIBERO 변환은 베이스, 왼쪽 손목, 마스킹된 오른쪽 손목 슬롯을 제공합니다.
`pi05_libero`의 언어 토큰 길이 200을 적용한 결과는 다음과 같습니다.

| 항목 | Pooling 끔 | Pooling 켬 |
| --- | ---: | ---: |
| 카메라 슬롯당 토큰 수 | 256 | 128 |
| 카메라 슬롯 3개의 전체 이미지 토큰 수 | 768 | 384 |
| 실제 Prefix 길이 / 레이어별 KV Cache 길이 | 968 | 584 |
| Prefix와 행동 토큰 10개의 합계 | 978 | 594 |

Prefix 패딩 마스크와 Attention Mask는 Pooling 결과 텐서의 실제 길이로 구성합니다.
Prefix의 Position ID는 마스크를 기준으로 유효 토큰을 누적해 계산하고, Suffix의 Position ID는
유효한 Prefix 토큰 수부터 시작합니다. 마스킹된 카메라 및 언어 토큰도 캐시 슬롯을 차지하지만 유효
위치 계산에는 포함하지 않습니다. Denoising은 짧아진 Prefix 캐시와 기존 행동 Suffix에 Attention을 적용하며,
`pi05_libero` 출력의 형태는 `[batch, 10, 32]`입니다.

Pooling은 고정된 형태의 연산과 평균 집계를 사용합니다. 텐서 값에 따라 카메라를 선택하는 단계는 없습니다.
CPU 컴파일 테스트는 `torch.compile(..., backend="eager", fullgraph=True)`로 Prefix를 검사합니다.
실제 배포용 컴파일 모드는 대상 GPU에서 별도로 검사합니다.

## GPU 지연·메모리·캐시 검증

같은 GPU에서 Pooling을 끈 설정과 켠 설정을 각각 새 프로세스로 실행합니다. 체크포인트, 정밀도,
배치 크기, 관측 텐서, 프롬프트와 패딩, 행동 노이즈, Denoising 횟수, 컴파일 모드, 소프트웨어 버전,
전력 설정을 동일하게 유지합니다. 기록된 관측 중 대표 표본과 고정 노이즈를 사용합니다. GPU 모델,
드라이버·CUDA·PyTorch·Transformers 버전과 소스 커밋을 기록합니다. Eager와 컴파일 모드가 모두
평가 대상이면 각각 측정합니다.

각 설정은 컴파일과 지연이 안정될 때까지 워밍업합니다. 최초 워밍업은 20회 이상 실행하고, 정상 상태의
지연 지표에는 로딩, 컴파일, 워밍업 시간을 포함하지 않습니다. 아래 예제는 결과를 내부에 보관하지 않는
함수를 100회 이상 호출해 지연을 측정합니다.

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

호출 사이에 출력 참조를 해제하고 다음 구간을 각각 측정합니다.

1. **Prefix Prefill**은 이미지·언어 임베딩과 Prefix 캐시를 만드는 PaliGemma 순전파를 포함합니다.
   `sample_actions`의 마스크와 위치 정보를 사용합니다.
2. **Denoising 한 스텝**은 미리 계산한 Prefix 캐시와 고정된 `x_t`, 고정된 타임스텝으로
   `denoise_step`을 실행합니다. 메모리 기준값에 상주하는 캐시를 포함합니다.
3. **전체 행동 샘플링**은 전처리와 배치 구성을 마쳐 GPU에 올린 관측을 사용해
   `model.sample_actions(device, observation, noise=noise, num_steps=10)`을 실행합니다.
4. **End-to-End 정책 추론**은 `policy.infer(raw_observation, noise=noise)`로 전처리, 데이터 전송,
   출력 변환을 포함해 측정합니다. WebSocket 통신과 시뮬레이션을 포함한 경우 각각의 소요 시간을 별도로 보고합니다.

기존 `policy_timing.infer_ms`는 출력을 CPU로 전송하기 전에 계측을 끝내며, 명시적으로 CUDA를
동기화하지 않습니다. GPU 비교에는 동기화를 포함한 시간을 사용합니다. 구간별로 할당된 VRAM과 예약된 VRAM의
절대 피크값 및 기준값을 바이트나 MiB로 단위를 통일해 보고합니다. 전체 프로세스의 피크 메모리에는
KV Cache 외에도 가중치, 임시 텐서, 컴파일, 메모리 할당기의 영향이 포함됩니다.

별도의 진단 실행에서 실제 Prefill 캐시를 검사합니다. `cache.get_seq_length()`와 각 레이어의
Key·Value 텐서의 시퀀스 차원은 위 표의 실제 Prefix 길이와 같아야 합니다. Prefix Attention 형태
`[B, 1, P, P]`, Suffix Attention 형태 `[B, 1, 10, P+10]`, Position ID가 각각 마스크와
일치하는지 확인합니다. 여러 Denoising 스텝을 실행한 뒤에도 Suffix 추론은 `use_cache=False`를
사용하므로 캐시 길이는 `P`를 유지해야 합니다. 시간 측정 중에는 훅과 진단 로그를 사용하지 않습니다.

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

평가 스위트마다 Pooling을 끈 조건과 켠 조건을 실행합니다. 태스크 순서, 초기 상태, 시드, 224픽셀
리사이즈, 5스텝마다 재계획, 초기 안정화 스텝, 에피소드 제한, 체크포인트, 정규화, 정밀도, Denoising 설정을
같게 유지합니다. 로그와 영상은 조건별로 별도 디렉터리에 저장하고, 미리 정한 여러 시드로 반복합니다.
클라이언트는 NumPy와 시뮬레이션 환경의 시드를 설정합니다. 행동 노이즈를 제어하려면 실행할 때마다 서버의
Torch 및 CUDA 난수 생성기에도 같은 시드를 지정합니다. 롤아웃의 궤적이 달라져도 노이즈를 정확히 짝지으려면
태스크·에피소드·재계획 단위로 기록한 노이즈를 `Policy.infer`에 전달하는 평가 코드를 사용합니다.
기본 WebSocket 클라이언트는 이 기능을 자동으로 제공하지 않습니다.

태스크와 스위트별 성공 수 및 전체 에피소드 수, 집계 성공률, 불확실성 구간 또는 시드 간 편차를 보고합니다.
실패 사례와 영상을 검토해 공간 정보 처리 성능이 저하됐는지 살펴봅니다. 출력 형태와 CPU 테스트만으로는 성공률
유지를 판단할 수 없습니다. 전체 카메라 Pooling의 GPU 가속, 피크 VRAM 절감, 성공률 유지는 이 실험으로
검증해야 합니다.
