# π0.5 LIBERO W8A8

W8A8은 Linear의 가중치와 입력 활성값을 INT8로 표현합니다. 가중치는 출력 채널별 Scale을 저장하고, 활성값은 입력 텐서마다 Scale을 계산합니다. BitBLAS는 INT8 행렬을 곱해 INT32로 누적하고, 결과에 Scale을 적용해 실수 출력을 복원합니다. [OpenPI-DuQuant와 BitBLAS 출처](NOTICE.md)

RTX A6000의 합성 입력 추론에서 공개 체크포인트의 180개 INT8 Linear가 실제 BitBLAS 커널을 호출했습니다. 초기 비교에서는 FP보다 느렸고 GPU 메모리 절감과 LIBERO 성공률은 확인하지 못했습니다. [측정값과 비교 범위](../../docs/research_evidence.md#w8a8-실행-기록과-기술적-한계)

## 체크포인트와 실행 환경

| 목적 | 사용할 문서 |
| --- | --- |
| 공개 180계층으로 추론 | [체크포인트 다운로드 및 진단 순서](PUBLIC_CHECKPOINT.md) |
| 고정 입력으로 지연·메모리 측정 | [GPU 벤치마크 인계](../../GPU_HANDOFF.md) |
| LIBERO 폐루프 평가 | [LIBERO W8A8 서버·클라이언트 가이드](../../examples/libero/README.md#공개-w8a8-모델로-libero-평가) |
| 로컬 FP에서 W8A8 내보내기 | [CPU 변환 인계](CPU_HANDOFF.md)의 별도 252계층 후보 |

Python ≥3.11, PyTorch 2.7.1, Transformers 4.53.2와 `transformers_replace`, `safetensors`, CUDA와 호환되는 BitBLAS/TVM이 필요합니다. BitBLAS는 `Matmul`·`MatmulConfig`, `transform_weight`, `backend="tir"` 및 INT8×INT8→INT32를 지원해야 합니다. 호환 빌드는 GPU 환경에서 확인합니다. 원본 체크포인트와 전체 state dict를 준비할 CPU RAM, raw/packed 가중치를 보관할 GPU 메모리, PaliGemma 토크나이저 캐시도 확보합니다. Jetson Orin에서 평가할 때는 파일·환경·모델·캐시를 `~/ssd` 아래에 준비합니다. Orin 호환성은 미확인입니다. [OpenPI PyTorch 설정](../../README_UPSTREAM.md#pytorch-support)

로더는 로컬 체크포인트를 읽습니다. 프로젝트의 서버에서는 `policy:w8a8 --policy.dir /path/to/checkpoint`로 선택합니다. [서버 엔트리 포인트](../../scripts/serve_policy.py) · [전용 로더](../../src/openpi/policies/w8a8_policy.py) · [BitBLAS 계층](../../src/openpi/models_pytorch/bitblas_w8a8_layers.py)

```text
CHECKPOINT_DIR/
  w8a8_config.json
  model.safetensors
  assets/physical-intelligence/libero/norm_stats.json
```

## 헤더 검사와 GPU 실행

```bash
# CPU에서 safetensors 헤더와 manifest의 대상 목록만 확인. 모델/GPU 초기화 없음.
python scripts/inspect_w8a8.py /path/to/checkpoint

# GPU 커널 생성·packing·INT8 시험 연산. 초기 검증에만 compile을 비활성화.
python scripts/inspect_w8a8.py /path/to/checkpoint \
  --initialize --device cuda:0 --disable-compile-for-validation
```

헤더 검사는 파일 구조를 확인합니다. `--initialize`는 실제 모델 로딩과 GPU 커널 생성·packing·정수 probe를 수행합니다. `--enable-tuning`은 기본값에서 꺼져 있고, `--opt-m`의 기본값은 `1 16 32 64`입니다. 실제 입력의 행 수를 지원하는지도 추론 단계에서 확인합니다.

```python
from openpi.policies.w8a8_policy import load_w8a8_policy
from openpi.models_pytorch.bitblas_w8a8_layers import w8a8_diagnostics

policy, model = load_w8a8_policy(
    "/path/to/checkpoint", device="cuda:0", disable_compile_for_validation=True,
)
print(w8a8_diagnostics(model))
# result = policy.infer(observation)  # 공식 LIBERO 형식의 관측 입력을 별도 준비
# print(w8a8_diagnostics(model))      # 실행 후 계층별 forward_calls 확인
```

`disable_compile_for_validation` 기본값은 `False`입니다. `True`는 로컬 설정 복사본의 `pytorch_compile_mode`를 `None`으로 바꿉니다. 기본 컴파일 모드는 `max-autotune`이며 BitBLAS와 함께 활성화한 조합은 미확인입니다. 진단은 계층별 커널 생성과 probe, 추론 호출 횟수를 구분합니다. 하드웨어 명령 profiler 검사는 별도입니다.

## 입력 형식과 오류 처리

- **Manifest.** `quantization="w8a8_bitblas"`, `complete_model=true` 및 중복 없는 `w8a8_layers` 목록이 필요합니다. 로더가 목록을 실제 `nn.Linear`와 대조합니다. 공개 180계층은 Expert Attention 72개를 BF16으로 유지합니다. [계층 구성과 메타데이터](PUBLIC_CHECKPOINT.md)
- **가중치.** 양자화 계층마다 raw INT8 `qweight` `[out_features, in_features]`, 양수·유한 `weight_scale` `[out_features]`, 원본에 존재하는 `bias`가 필요합니다. 양자화 대상 외의 persistent weight와 buffer도 포함해야 합니다.
- **정규화.** 공식 asset ID에서 `state`와 `actions`의 mean/std/q01/q99를 읽습니다. 각 통계는 길이가 맞는 유한 벡터이고, std ≥ 0, q99 ≥ q01이어야 합니다. LIBERO 입력 8차원·출력 7차원을 포함하고 모델의 32차원 이내여야 합니다.
- **중단 조건.** 키·형상·dtype·수치나 정규화가 잘못되면 GPU 초기화 전에 중단합니다. 커널 생성, packing, probe에서 오류가 나면 원인과 함께 중단합니다. 오류 시 FP fallback은 없습니다.

<details>
<summary>가중치 로딩과 커널 probe 세부 동작</summary>

PaliGemma의 `lm_head.weight`와 embedding이 실제로 tied인 경우에만 생략된 한쪽 키를 복원합니다. 둘 다 존재하면서 값이 다르거나 다른 공유 가중치 키가 누락되면 거부합니다. 헤더의 Scale dtype은 F16, BF16, F32, F64를 허용하며, 로딩 대상 dtype으로 바꾼 뒤 overflow·underflow를 포함해 양수·유한 조건을 다시 확인합니다.

공식 BF16 선택 변환 후 Linear를 교체해 실수 Scale의 정밀도를 유지합니다. raw와 packed 가중치는 분리하며, `.weight`는 Gemma가 dtype과 device를 참조하는 빈 텐서입니다. 계층별 초기화는 signed INT8 입력으로 커널을 호출하고, 모든 출력 채널을 CPU INT64 기준 연산과 동기화해 비교합니다. 이 probe의 범위는 초기화 입력입니다.

</details>

## CPU 회귀 테스트

저장소 루트에서 실행합니다. 헤더 검사는 테스트용 reader를 사용합니다. 실제 파일 재로딩 테스트와 초기 기록은 [공개 체크포인트 가이드](PUBLIC_CHECKPOINT.md#로컬-검증과-남은-검증)에 있습니다.

```bash
python -B -m unittest discover -s quantization/w8a8 -p test_validation.py -v
```
