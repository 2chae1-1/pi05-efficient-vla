# PyTorch pi05의 비활성 카메라 생략

`Pi0Config.pytorch_skip_inactive_images`의 기본값은 `False`입니다. 이 기능을 사용하려면
PyTorch pi05 체크포인트를 **불러오기 전에** 모델 설정에서 명시적으로 켭니다.

```python
import dataclasses

from openpi.policies import policy_config
from openpi.training import config

train_config = config.get_config("pi05_libero")
train_config = dataclasses.replace(
    train_config,
    model=dataclasses.replace(train_config.model, pytorch_skip_inactive_images=True),
)
policy = policy_config.create_trained_policy(train_config, "/path/to/pytorch/checkpoint")
```

PyTorch 경로를 사용하려면 체크포인트에 `model.safetensors`가 있어야 합니다. 이 옵션은
JAX 실행에 영향을 주지 않으며, PyTorch pi0에서 켜면 오류가 발생합니다. 기존 모델 가중치와
체크포인트 키를 그대로 사용합니다.

## 카메라 선택과 시퀀스 길이

`embed_prefix`가 SigLIP를 호출하기 전에 카메라별 이미지 마스크를 **배치 전체**에서 확인합니다.
유효한 이미지가 하나도 없는 카메라만 생략합니다. 유효한 이미지와 마스킹된 이미지가 섞인 배치에서는
해당 카메라의 전체 토큰 블록과 샘플별 원래 마스크를 유지합니다. 호출할 때마다 마스크로 유효성을
판정합니다. 카메라 이름과 픽셀값은 판정에 사용하지 않으므로 픽셀이 모두 0인 이미지도 마스크가 유효하면 유지합니다.

LIBERO pi05의 `LiberoInputs`는 `right_wrist_0_rgb`의 마스크를 `False`로 전달합니다. 옵션을 켜면
오른쪽 손목 시점의 SigLIP 호출과 Prefix 토큰 블록을 생략하고 베이스와 왼쪽 손목 시점은 유지합니다.
모든 카메라가 비활성이어도 언어 토큰으로 Prefix를 구성합니다.

기존 Attention 및 캐시 경로는 이 Prefix 텐서를 사용합니다.

- 패딩 마스크와 Attention Mask에는 유지된 토큰 블록만 포함됩니다.
- Position ID는 누적 유효 토큰 수로 계산합니다. 마스크가 모두 `False`인 블록을 제거해도
  유지한 토큰의 위치와 Suffix의 시작 위치는 그대로입니다.
- Prefill은 짧아진 Prefix만 KV Cache에 저장합니다. Denoising은 실제 Prefix 길이로 마스크를
  만들고 각 스텝에서 캐시를 재사용합니다.

이 경로는 유효한 카메라 토큰을 Pooling이나 병합 없이 그대로 사용합니다. W8A8과 FFN 프루닝 경로에는 영향이 없습니다.

## 컴파일 동작

컴파일된 진입점에서도 마스크 선택은 `@torch.compiler.disable`로 지정해 Eager 모드에서 실행합니다.
카메라 생략을 켠 경로는 `torch.compile`의 기본값 `fullgraph=False`를 지원하며, `fullgraph=True`는
지원하지 않습니다. [PyTorch 컴파일러 API](https://docs.pytorch.org/docs/2.7/torch.compiler_api.html)

카메라별 마스크 집계 결과는 `.tolist()` 한 번으로 가져옵니다. GPU에서는 Denoising 루프 밖에서
Prefix마다 호스트와 한 번 동기화합니다. SigLIP와 이후 텐서 연산은 컴파일할 수 있습니다.
활성 카메라 구성이 바뀌면 Prefix 길이도 달라져 그래프 특수화나 재컴파일이 일어날 수 있습니다.
카메라 선택에는 호출할 때마다 현재 마스크를 사용합니다. 배포 대상 GPU에서 Eager 경계와 재컴파일의
비용을 측정합니다.

## CPU 검증

프로젝트 의존성을 설치한 환경에서 다음 테스트를 실행합니다.

```sh
JAX_PLATFORMS=cpu uv run pytest src/openpi/models_pytorch/pi0_pytorch_test.py -q
```

테스트는 모델 가중치를 다운로드하지 않고 결과를 재현할 수 있는 소형 백본으로 실제 PI0 임베딩, 마스크,
샘플링 및 Denoising 메서드를 실행합니다. 기준 경로와의 일치, 혼합 마스크, 언어 토큰만 있는 Prefix,
Eager와 동등한 백엔드의 Dynamo 캡처 중 마스크 변경, Position ID, 캐시 텐서 길이,
학습 손실과 그래디언트의 일치를 확인합니다. 실제 체크포인트에서의 수치 일치와 GPU 성능은 이 테스트의 범위 밖입니다.

2026-11-02 로컬 검증(Windows CPU, Python 3.12.2, PyTorch 2.7.1+cpu)에서 새 CPU 사례 18개와
기존 `pi0_test.py` 사례 4개가 통과했습니다. 변경된 Python 파일 3개 모두 Ruff 0.8.6의 린트와
포맷 검사를 통과했습니다. 로컬 테스트 명령은 다음과 같습니다.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) "src")
$env:JAX_PLATFORMS = "cpu"
.\.venv\Scripts\python.exe -m pytest src/openpi/models_pytorch/pi0_pytorch_test.py src/openpi/models/pi0_test.py -q
```

## GPU 및 LIBERO 검증 절차

옵션을 끈 경우와 켠 경우를 비교할 때 체크포인트, 관측, 프롬프트, 노이즈, Denoising 횟수,
정밀도, 장치를 동일하게 유지합니다.

1. LIBERO 입력에서 SigLIP 호출이 3회에서 2회로 줄고 Prefill과 캐시 길이가 카메라 한 대의
   실제 이미지 토큰 수만큼 줄어드는지 확인합니다. 유효 토큰의 마스크와 Suffix의 Position ID는
   일치해야 합니다. 오른쪽 손목 시점에 유효한 이미지가 하나라도 있는 배치에서는 해당 시점을 유지해야 합니다.
2. Eager 모드와 배포용 컴파일 모드에서 행동과 유효 토큰의 출력이 실측에 근거한 허용오차 안에서
   일치하는지 확인합니다. 마스크 구성이 바뀐 뒤에도 확인합니다.
3. 워밍업·컴파일 시간, 그래프 중단·재컴파일, GPU 동기화를 포함한 SigLIP 및 Prefill 지연,
   전체 정책 지연(중앙값과 꼬리 지연), 처리량, GPU 피크 메모리를 각각 측정합니다.
   카메라 선택 과정의 동기화 비용도 포함합니다.
4. LIBERO 평가 스위트의 성공률은 동일한 시드, 에피소드 수, 평가 설정으로 비교합니다.
   성공 수와 전체 에피소드 수, 불확실성을 함께 보고합니다.

통합 이전 CPU–T400의 고정 관측 비교는 [상세 실험 기록](research_evidence.md#통합-이전-cput400-측정)에
있습니다. 통합 코드의 GPU 가속이나 LIBERO 성공률 개선은 위 절차를 거쳐 별도로 검증해야 합니다.
