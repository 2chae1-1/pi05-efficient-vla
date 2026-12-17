# 공개 π0.5 LIBERO W8A8 체크포인트

공개 체크포인트는 원본 manifest의 180개 Linear를 그대로 읽습니다. 자체 FP 변환이 필요한 경우 [252계층 CPU 내보내기](CPU_HANDOFF.md)를 사용합니다. RTX A6000에서 확인한 합성 입력 추론 결과와 FP 비교의 한계는 [상세 실험 기록](../../docs/research_evidence.md#w8a8-실행-기록과-기술적-한계)에 있습니다.

<details>
<summary>고정 revision의 출처·헤더·SHA256</summary>

- [모델 문서](https://huggingface.co/fatdove/pi05-libero-w8a8/blob/2c9896f69be4a7dc7d7604688de3cd9e6a8ebeee/README.md),
  [manifest](https://huggingface.co/fatdove/pi05-libero-w8a8/blob/2c9896f69be4a7dc7d7604688de3cd9e6a8ebeee/w8a8_config.json),
  [정규화 통계](https://huggingface.co/fatdove/pi05-libero-w8a8/blob/2c9896f69be4a7dc7d7604688de3cd9e6a8ebeee/assets/physical-intelligence/libero/norm_stats.json).
- Hub API에서 확인한 revision: `2c9896f69be4a7dc7d7604688de3cd9e6a8ebeee`.
- [openpi_duquant 원본](https://github.com/JingxuanZhang77/openpi_duquant/blob/7d4d1582297ced3131a7b3f9403f7ce403fd59f9/src/openpi/models_pytorch/bitblas_w8a8_layers.py)
  의 `save_w8a8_to_hf()`와 `load_w8a8_policy()`를 확인했다.
  원본 파일 SHA256: `81d02a7ac477a2fbbb7a8ef933b8acb992a1c8f5c23ad940da2614c538593788`.
  원본 exporter는 packing 이전 INT8를 저장하고 scale을 FP16으로 저장한다.
  원본 loader는 비양자화 state 로딩 → 명시한 Linear 교체 → GPU packing → policy 생성 순서다.
- 2026-11-01 Windows 점검에서는 작은 JSON·모델 문서와 safetensors 헤더를 읽었습니다.
  HTTP 206 및 Content-Range를 검사하고 `0-7`, `8-163895` 범위만 읽었다.
  전체 파일 크기는 5,266,572,696 bytes입니다.
- `reference/`는 해당 revision의 작은 원문과 헤더 snapshot이다. 헤더는 가중치 파일이
  아니므로 `model.safetensors`로 이름을 바꾸거나 로더에 전달하지 않는다.
  헤더의 shape/dtype은 실제 값의 유한성·양수성·정확도 증거가 아니다.

| 원문 | SHA256 |
| --- | --- |
| w8a8_config.json | `edc030d56afbb066b88d108c681bf1d46b62816e515e2084b100390773bcce78` |
| norm_stats.json | `b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84` |
| MODEL_CARD.md | `5ebf7a39d68d191ab60e6fe75628f515160b65330c948f84b416e858a18498de` |
| model.safetensors.header.json | `3806609773244cb99ec8bda07d84c056ce96d1381f3cad82e84eb0bdedbb1417` |

</details>

## 180개와 252개의 차이 및 호환성 판단

| 대상 | 공개 체크포인트 | 기존 내보내기 후보 |
| --- | ---: | ---: |
| PaliGemma 언어 모델의 Attention 18 × 4 | 72 | 72 |
| PaliGemma 언어 모델의 MLP 18 × 3 | 54 | 54 |
| Gemma Expert MLP 18 × 3 | 54 | 54 |
| Gemma Expert의 Attention 18 × 4 | BF16 유지 | 72 |
| 양자화 합계 | 180 | 252 |

공개 모델은 Expert의 `self_attn.{q,k,v,o}_proj` 72개를 BF16으로 유지합니다. 두 구성의 차이는 양자화 대상이며, 252개 구성과 정확도를 비교한 결과는 없습니다.

| 계약 | 공개 파일에서 확인한 내용 | 현재 로더 처리 |
| --- | --- | --- |
| manifest | `quantization=w8a8_bitblas`, `complete_model=true`, 명시한 180개, `model_type=PI0Pytorch` | 이미 지원. model_type을 로컬 exporter의 `pi05_libero`와 비교하지 않음 |
| tensor key | 995개. `.qweight`와 `.weight_scale` 각각 180개, manifest와 정확히 일치 | 명시한 180개만 교체, 나머지 가중치는 strict load |
| weight | I8, 2차원 `[out,in]`; 다른 INT8 key 없음 | raw weight를 유지하고 GPU에서 별도 packing |
| scale | F16 `[out]` 180개 | 기존 FP32 buffer로 로딩; destination dtype에서 유한·양수 검사 |
| 비양자화 dtype | BF16 512개, F32 122개, I64 1개 | 공식 선택적 BF16 변환과 기존 dtype/shape 검사 재사용 |
| 공유 가중치 | PaliGemma embedding 존재, PaliGemma lm_head 없음. Expert lm_head 존재 | 실제 모델이 tied인 경우에만 기존 helper가 PaliGemma head 복원; Expert head 보존 |
| buffer | rotary inv_freq 2개, vision position_ids 1개 존재 | 공식 모델 state에 없는 경우에만 기존 helper가 이 세 key 제거 |
| norm_stats | `assets/physical-intelligence/libero/norm_stats.json`, 최상위 `norm_stats`; state 8, actions 7, mean/std/q01/q99 | 공식 normalize.load 형식과 일치. JSON 값의 길이·유한성·std≥0·q99≥q01 확인 |

## GPU 서버 실행 순서

Linux GPU 서버에서 [W8A8 공통 환경](README.md#체크포인트와-실행-환경)을 준비합니다. 충분한 CPU RAM·VRAM과 PaliGemma 토크나이저 캐시가 필요합니다. 아래 예제는 최초 인계의 `quantization/w8a8-setup` 환경을 기준으로 합니다. 지금 사용하는 체크아웃에 동일한 전용 로더와 스크립트가 있는지 확인합니다.

Bash에서 저장소 루트를 기준으로 실행합니다. 각 단계가 통과한 뒤 다음 단계로 넘어갑니다.

```bash
set -euo pipefail
test "$(git branch --show-current)" = quantization/w8a8-setup
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
export CKPT=/srv/checkpoints/pi05-libero-w8a8-public
export LOG=/srv/checkpoints/w8a8-public-run-$(date +%Y%m%d-%H%M%S)
mkdir -p "$LOG"
git rev-parse HEAD > "$LOG/repository.txt"
git diff > "$LOG/working-tree.patch"
git status --short > "$LOG/status.txt"
python -m pip freeze > "$LOG/packages.txt"
nvidia-smi > "$LOG/nvidia-smi.txt"
```

### 1. 다운로드와 헤더 확인

GPU 서버에서 고정 revision의 전체 체크포인트를 받습니다.

```bash
python - <<'PY' > "$LOG/download.log" 2>&1
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="fatdove/pi05-libero-w8a8",
    revision="2c9896f69be4a7dc7d7604688de3cd9e6a8ebeee",
    local_dir=os.environ["CKPT"],
    allow_patterns=["model.safetensors", "w8a8_config.json", "README.md", "assets/**"],
)
PY
python scripts/inspect_w8a8.py "$CKPT" > "$LOG/headers.json" 2> "$LOG/headers.log"
```

헤더에서 `layer_count=180`, qweight I8, Scale F16과 각 형상을 확인합니다. 실패하면 `download.log`의 Hub·디스크 오류와 `headers.log`의 manifest·키·형상을 확인합니다.

### 2. 전체 CPU Strict Load

실제 모델을 구성해 체크포인트의 전체 가중치와 정규화 통계를 검사합니다. 전체 가중치를 위한 CPU RAM이 필요합니다.

```bash
python - <<'PY' > "$LOG/load.log" 2>&1
import dataclasses
import os
from pathlib import Path
from safetensors.torch import load_file
from openpi.training import config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.bitblas_w8a8_layers import replace_w8a8_layers
from openpi.policies.w8a8_policy import read_manifest, load_norm_stats, prepare_checkpoint_state, validate_state_dict
p = Path(os.environ["CKPT"])
names = read_manifest(p)
assert len(names) == 180
c = config.get_config("pi05_libero")
data = c.data.create(c.assets_dirs, c.model)
load_norm_stats(p, data)
model = PI0Pytorch(dataclasses.replace(c.model, pytorch_compile_mode=None))
model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
replace_w8a8_layers(model, names)
state = load_file(str(p / "model.safetensors"), device="cpu")
prepare_checkpoint_state(model, state)
validate_state_dict(model, state, names)
model.load_state_dict(state, strict=True)
print("PASS: full strict CPU load, normalization, 180 targets and positive finite scales; no kernels run")
PY
```

`load.log`에서 마지막 PASS를 확인합니다. 실패하면 missing/unexpected key, shape, Scale, `norm_stats`와 Transformers 패치를 확인합니다. 토크나이저 다운로드 오류는 체크포인트 오류와 구분합니다.

### 3. GPU packing과 INT8 커널 검사

전용 로더가 Strict Load 후 180개 계층의 packing과 probe를 수행합니다.

```bash
python scripts/inspect_w8a8.py "$CKPT" --initialize --device cuda:0 \
  --disable-compile-for-validation \
  > "$LOG/kernels.json" 2> "$LOG/kernels.log"
```

`layer_count=180`, `all_int8_probes_passed=true`, 각 계층의 `operator_created`·`weight_packed`·`int8_probe_passed=true`, `pytorch_compile_mode=null`을 확인합니다. 실패 시 `kernels.log`에서 strict load 메시지, 마지막으로 통과한 계층과 다음 계층의 traceback을 확인합니다. 기본 probe는 M=1이며, 실제 입력 길이의 커널은 다음 단계에서 확인합니다. [커널 설정과 오류](README.md#헤더-검사와-gpu-실행)

### 4. 정책 추론 확인

공식 전처리·정규화·토큰화·샘플링·출력 변환을 실행합니다.

```bash
python scripts/validate_w8a8_forward.py "$CKPT" --device cuda:0 \
  --report "$LOG/synthetic-smoke.json" > "$LOG/synthetic-smoke.log" 2>&1

# 실제 LIBERO 관측 NPZ를 준비한 경우에만 실행
python scripts/validate_w8a8_forward.py "$CKPT" --device cuda:0 \
  --observation /srv/observations/libero_obs.npz --prompt "pick up the book" \
  --report "$LOG/recorded-smoke.json" > "$LOG/recorded-smoke.log" 2>&1
```

기록 관측 NPZ에는 `observation/state`의 유한한 `(8,)` 벡터와 `observation/image`·`observation/wrist_image`의 HWC RGB uint8 이미지가 필요합니다. `allow_pickle=False`로 읽습니다. 보고서에는 새 파일을 지정하고 `input_kind`로 합성·기록 관측을 구분합니다.

`strict_model_load_and_kernel_probes`, `policy_infer`, `all_target_layers_called`가 모두 `passed`인지 확인합니다. 180개 계층의 probe 통과와 `forward_calls` 증가, 유한한 `[10,7]` Action이 필요합니다. 실패하면 `error`와 traceback을 확인합니다. 이후 단계는 `not_run`으로 남습니다. 실제 입력의 flattened M 오류는 probe 결과와 구분합니다.

## 로컬 검증과 남은 검증

회귀 테스트는 저장소 루트에서 실행합니다.

```bash
python -B -m unittest discover -s quantization/w8a8 -p test_validation.py -v
python -B -m unittest discover -s quantization/w8a8 -p test_public_checkpoint.py -v
# safetensors 설치된 서버에서 기존 파일 저장/재로딩 검사까지
python -B -m unittest discover -s quantization/w8a8 -p 'test*.py' -v
```

<details>
<summary>2026-11-01 초기 Windows 검증 기록</summary>

Python 3.10.11, PyTorch 2.12.0+cpu, NumPy 2.0.2에서 `test_validation` 9개와 공개 메타데이터·소형 CPU 로딩 4개, 총 **13개**가 통과했습니다. 소형 모델은 180/252 대상과 모듈 경로를 유지하며 차원은 2×2였습니다. 헤더 reader는 저장한 헤더를 사용했습니다. 관련 Python 9개 파일의 AST와 메모리 내 컴파일, JSON 파싱과 `git diff --check`도 통과했습니다. 당시 `safetensors` 미설치로 `test_export_cpu`의 import가 실패했고 Ruff는 실행하지 않았습니다.

초기 점검 범위는 CPU 소형 모델과 메타데이터였습니다. [후속 전체 로딩과 GPU 추론 범위](../../docs/research_evidence.md#w8a8-실행-기록과-기술적-한계)

</details>

## FP와 공개 W8A8 추론 비교 절차

헤더, Strict Load, INT8 커널, `policy.infer()` 검사를 마친 뒤 Linux GPU 서버에서 두 로컬 PyTorch 모델을 같은 조건으로 측정합니다. 아래 절차로 고정 입력의 지연·메모리·가중치 크기를 비교합니다. LIBERO 폐루프는 [평가 가이드](../../examples/libero/README.md#공개-w8a8-모델로-libero-평가)를 따릅니다.

### 공식 FP 로딩 경로와 형식 조건

공식 `pi05_libero` FP 설정은 모델 Action 10×32, LIBERO 정책 출력 10×7을 사용합니다. 공식 체크포인트 URI는 `gs://openpi-assets/checkpoints/pi05_libero`입니다. PyTorch 여부는 다운로드 후 루트의 `model.safetensors`로 확인합니다. `params/`만 있으면 공식 변환기로 변환합니다. 변환기는 경로의 `pi05` 문자열을 확인하고 assets를 부모 경로에서 찾으므로 원본 정규화 파일도 출력 위치에 확인하거나 복사합니다. [공식 LIBERO 체크포인트](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md) · [OpenPI PyTorch 안내](../../README_UPSTREAM.md#pytorch-support) · [변환기](../../examples/convert_jax_model_to_pytorch.py)

### 서버 환경과 FP 준비

앞 절의 `CKPT`, `PYTHONPATH`, `JAX_PLATFORMS=cpu`를 사용합니다. GPU의 BF16과 BitBLAS INT8 지원 및 CUDA·드라이버·빌드를 확인합니다. 모델 카드의 A40 환경과 Jetson Orin ARM64/SM87은 별도 환경입니다. 이미 공식 FP 디렉터리를 준비했다면 다운로드·변환을 건너뛰고 `FP`를 설정합니다.

```bash
# 저장소 루트, 활성화된 GPU 서버 Python 환경에서 실행
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
export FP=/srv/checkpoints/pi05_libero_pytorch
export CKPT=/srv/checkpoints/pi05-libero-w8a8-public

# 서버에서만 공식 checkpoint 다운로드. 전체 가중치와 assets가 포함된다.
export FP_JAX="$(python - <<'PY'
from openpi.shared import download
print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))
PY
)"

if test -f "$FP_JAX/model.safetensors"; then
  # 이미 공식 PyTorch 파일이 있다면 해당 디렉터리를 그대로 사용
  export FP="$FP_JAX"
elif test -d "$FP_JAX/params"; then
  # 공식 변환기만 사용. 입력 경로에 pi05 이름을 유지한다.
  test ! -e "$FP"
  python examples/convert_jax_model_to_pytorch.py \
    --checkpoint-dir "$FP_JAX" --config-name pi05_libero \
    --output-path "$FP" --precision bfloat16

  # 현재 변환기의 assets 탐색은 checkpoint의 부모를 보므로 직접 확인/복사한다.
  # 가중치 변환이 아니라 원본 공식 정규화 자산의 보존이다.
  test -f "$FP_JAX/assets/physical-intelligence/libero/norm_stats.json"
  mkdir -p "$FP/assets"
  cp -a "$FP_JAX/assets/." "$FP/assets/"
else
  echo "공식 FP checkpoint의 지원 형식을 확인할 수 없습니다" >&2
  exit 1
fi
test -s "$FP/model.safetensors"
test -f "$FP/assets/physical-intelligence/libero/norm_stats.json"
```

변환 로그와 원본 객체 버전, Git SHA, precision을 보존합니다. `--fp-revision`과 `--w8a8-revision`은 사용자가 확인한 출처를 기록하는 인자입니다.

### 벤치마크 실행

다른 GPU 작업을 종료하고 위 로딩·추론 검사가 통과한 환경에서 실행합니다. 출력은 새 디렉터리나 빈 디렉터리를 사용합니다.

```bash
# 저장소 루트. FP/CKPT는 앞 절에서 준비한 로컬 디렉터리다.
export BENCH_OUT="$PWD/results/pi05-fp-w8a8-$(date +%Y%m%d-%H%M%S)"
python scripts/benchmark_pi05_fp_w8a8.py \
  --fp-checkpoint "$FP" --w8a8-checkpoint "$CKPT" \
  --output-dir "$BENCH_OUT" --device cuda:0 \
  --w8a8-revision 2c9896f69be4a7dc7d7604688de3cd9e6a8ebeee \
  --prompt "pick up the book" --num-steps 10 --seed 42 \
  --warmup 10 --iterations 50 --opt-m 1 16 32 64
```

기본값은 합성 관측 하나를 반복합니다. 기록 관측으로 비교하려면 앞 절의 NPZ 형식으로 `--observation /srv/observations/libero_obs.npz`를 지정합니다. 두 모델은 동일한 Prompt를 사용합니다.

`--fp-checkpoint`를 생략하면 W8A8만 측정하며, 성공 시 종료 코드 0과 비교 상태 `not_measured`가 남습니다. FP 경로를 지정했지만 `model.safetensors`가 없으면 W8A8은 계속 측정하되 전체 비교는 미완료이며 speedup은 `null`, 종료 코드는 0이 아닙니다.

```bash
python scripts/benchmark_pi05_fp_w8a8.py \
  --w8a8-checkpoint "$CKPT" \
  --output-dir "$PWD/results/pi05-w8a8-only-$(date +%Y%m%d-%H%M%S)" \
  --w8a8-revision 2c9896f69be4a7dc7d7604688de3cd9e6a8ebeee
```

| CLI 인자 | 기본값 / 의미 |
| --- | --- |
| `--fp-checkpoint` | 생략 가능. 공식 PyTorch FP 로컬 디렉터리. 없으면 FP `not_measured` |
| `--w8a8-checkpoint` | 필수. 공개 180계층 manifest와 `model.safetensors`, assets가 있는 로컬 디렉터리 |
| `--output-dir` | 필수. 새 경로 또는 비어 있는 결과 디렉터리 |
| `--fp-id` | `gs://openpi-assets/checkpoints/pi05_libero`; 출처 식별자 |
| `--w8a8-id` | `fatdove/pi05-libero-w8a8`; 기본 ID는 공개 manifest 검증을 적용하므로 자체 export에는 별도 ID를 지정 |
| `--fp-revision`, `--w8a8-revision` | 기본 `null`; 실제 준비한 가중치의 알려진 revision을 선언 |
| `--device` | `cuda:0`; 두 모델에 같은 장치 사용 |
| `--observation` | 생략 시 synthetic smoke; 지정 시 기존 검증 형식의 LIBERO NPZ |
| `--prompt` | `pick up the book` |
| `--num-steps` | `10`; denoising 반복 수 |
| `--seed` | `42`; observation/noise 생성 및 PyTorch seed |
| `--warmup` | `10`; 별도 첫 추론 이후 추가 warmup 횟수 |
| `--iterations` | `50`; 통계에 포함하는 측정 추론 횟수 |
| `--opt-m` | `1 16 32 64`; 기존 BitBLAS 커널 준비 설정 |
| `--enable-tuning` | 기본 off; 지정하면 기존 BitBLAS tuning 활성화 및 설정 기록 |

배치 1, 공식 선택적 BF16·FP32, W8A8 FP32 Scale과 `torch.inference_mode()`를 사용합니다. 두 모델의 컴파일을 끄고, 고정 노이즈와 입력·정규화 해시, 설정·dtype·환경의 일치를 확인합니다.

### 시간·메모리·크기와 결과 판독

FP와 W8A8은 별도 자식 프로세스로 순차 실행합니다. GPU의 다른 프로세스, 온도·전력·클록과 디스크의 BitBLAS/TVM 캐시 상태는 별도 기록합니다. JAX는 CPU로 고정합니다.

| 항목 | 보고서가 측정하는 범위 |
| --- | --- |
| 시작 비용 | 로딩 전체, 동기화한 `initialize_kernel()` 누계(컴파일·packing·probe 포함), 커널 준비 제외 로딩, 첫 추론, 추가 워밍업 |
| 정상 상태 지연 | 워밍업 뒤 매 호출 전후 CUDA를 동기화한 `policy.infer()`. 전후처리·전송·샘플링 포함. mean/P50/P95/min/max를 측정하고 비교 통과 시 동일 통계량에서 `FP / W8A8` 계산 |
| 메모리 | 로딩 직후와 로딩·추론 구간의 PyTorch allocated/reserved. CUDA context와 BitBLAS/TVM 외부 할당은 PyTorch 통계 범위 밖 |
| 체크포인트 크기 | 실제 `model.safetensors`의 bytes와 GiB. 두 값을 확보하면 감소율·압축 배율 계산. assets·manifest·tokenizer·캐시 사본은 제외 |

최종 결과 파일은 `--output-dir` 아래에 저장된다.

| 파일 | 내용 |
| --- | --- |
| `summary.json` | 측정 시각/Git SHA, Python/PyTorch/CUDA/BitBLAS/GPU 환경, checkpoint 출처/revision, 입력·noise·dtype·compile·추론 설정, 모델별 검사/실패 단계, 시간·VRAM·크기와 비교 |
| `latency.csv` | `model,phase,iteration,latency_ms`; 첫 추론, warmup, 측정 호출을 모두 기록. 통계는 측정 phase만 사용 |
| `summary.csv` | 모델별 검증 상태, 추론시간·VRAM·크기와 비교 요약 |
| `benchmark.log` | 실행 과정, 경고, 오류 및 traceback |

exit 0, 양쪽의 유한한 `(10, 7)` 출력, 비교 조건 일치와 W8A8 180계층의 probe·실제 첫 추론 호출을 함께 확인합니다. Action 값 자체의 일치와 하드웨어 Tensor Core 명령은 이 검사의 통과 조건에 포함되지 않습니다. 부분 결과와 실패 단계는 남기고 미측정 값은 `null` 또는 `not_run`으로 기록합니다.

### 실패 시 확인 사항과 로컬 검증 범위

- **FP 로딩 실패:** 로컬 `model.safetensors` 유무, 공식 converter/config, tied weights,
  assets의 `physical-intelligence/libero/norm_stats.json`을 확인한다. `params/`만 있으면
  공식 변환을 별도 준비하거나 FP `not_measured`를 유지한다. JAX 결과로 speedup을 채우지 않는다.
- **W8A8 로딩 실패:** 고정 revision, 원본 180계층 manifest, 전체 가중치 다운로드 완료 여부,
  strict key/shape/scale 검사와 정규화 자산을 확인한다. Expert attention을 추가로 양자화하거나
  252계층 후보로 대체하지 않는다. 서로 다른 정규화 통계는 공정 비교 검사를 통과하지 못한다.
- **OOM:** `benchmark.log`의 실패 단계로 CPU RAM 부족과 CUDA OOM을 구분한다.
  다른 GPU 프로세스, GPU 선택, 실제 여유 VRAM을 확인한다. 반복 수를 줄여도 모델 로딩
  peak 자체는 줄지 않는다. 한 모델만 CPU/offload로 바꾼 결과는 같은 비교로 취급하지 않는다.
- **BitBLAS build/packing/probe 오류:** 앞 절의 커널 검사부터 다시 확인한다. PyTorch/CUDA/driver,
  BitBLAS/TVM 버전, GPU target, toolkit/compiler와 마지막 계층 traceback을 보존한다.
  probe가 통과해도 실제 입력 token M에서 추가 compile/오류가 발생할 수 있다.
- **부분 결과/종료 코드:** 모델 실패 또는 요청한 FP 비교 조건 불일치에서는 0이 아닌 종료 코드가 반환된다.
  `summary.json`과 로그를 확인하고 원인을 해결한 뒤 새 출력 디렉터리로 다시 실행한다.

<details>
<summary>벤치마크 구현 당시 Windows CPU 검사</summary>

Python 3.10.11에서 `test_validation.py` 21개(기존 9개 + 신규 12개)와 `test_public_checkpoint.py` 4개, 총 **25개**를 통과했습니다. 통계와 동일 통계량 speedup, 비교 차단, JSON/CSV, 부분 결과와 덮어쓰기 방지, `--help`, INT8 진단, 합성·NPZ 입력, dtype·shape signature를 검사했습니다. AST·메모리 내 컴파일과 `git diff --check`도 통과했습니다. `test_export_cpu.py`는 safetensors 미설치로 import가 실패했고 Ruff 검사는 실행하지 않았습니다. 이 기록의 범위는 CPU 경로입니다.

</details>
