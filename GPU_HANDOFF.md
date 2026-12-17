# π0.5 W8A8 GPU 벤치마크 인계

Linux GPU 서버에서 고정 관측의 W8A8 추론 지연, VRAM과 체크포인트 크기를 측정합니다. [측정 결과와 FP 비교 범위](docs/research_evidence.md#w8a8-실행-기록과-기술적-한계) · [LIBERO 폐루프 평가](examples/libero/README.md#공개-w8a8-모델로-libero-평가)

## 1. 서버 환경 준비

통합 코드가 포함된 체크아웃의 저장소 루트에서 진행합니다. 아래는 초기 인계 브랜치를 사용하는 경우의 명령입니다.

<details>
<summary>초기 인계 브랜치 가져오기</summary>

```bash
git fetch origin
git switch handoff/libero-w8a8
git pull --ff-only
```

</details>

- Linux, Bash, `tee`, `mktemp`, NVIDIA GPU와 CUDA 드라이버가 필요합니다. 고정 관측 측정은 LIBERO/ALOHA 서브모듈, EGL, ffmpeg, 평가 데이터셋 없이 실행합니다.
- 기존 OpenPI 환경을 재사용합니다. 새 환경은 Python 3.11, PyTorch 2.7.1, Transformers 4.53.2 및 기존 Transformers 패치를 사용합니다. [OpenPI 설치](README_UPSTREAM.md#installation) · [PyTorch 설정](README_UPSTREAM.md#pytorch-support)

  ```bash
  GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=copy uv sync --python 3.11
  GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=copy uv pip install --python .venv/bin/python -e .
  cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
  ```

  의존성을 다시 설치했다면 `transformers_replace`를 다시 적용합니다. `UV_LINK_MODE=copy`는 교체 파일이 uv hardlink 캐시에 전파되는 것을 막습니다. 다른 가상환경을 쓰면 패치 경로와 `PYTHON_BIN`을 맞춥니다.
- CUDA에 맞는 BitBLAS/TVM 빌드와 `safetensors`, NumPy, OpenPI, `openpi-client`를 준비합니다. BitBLAS 빌드는 저장소 lock에 고정되어 있지 않습니다. [필수 API와 커널 검사](quantization/w8a8/README.md#체크포인트와-실행-환경)
- 프로세스 VRAM 계측에 `pynvml`을 사용합니다. 없으면 아래처럼 설치합니다.

  ```bash
  uv pip install --python .venv/bin/python nvidia-ml-py
  ```

  NVML 접근에 실패하면 보고서에 `null`과 이유가 남습니다. 추론 성공과 메모리 계측 결과를 각각 확인합니다.
- PaliGemma 토크나이저 기본 경로는 `~/.cache/openpi/big_vision/paligemma_tokenizer.model`입니다. `OPENPI_DATA_HOME`로 캐시 루트를 지정할 수 있습니다. 네트워크 연결이 가능할 때 미리 내려받습니다.

  ```bash
  JAX_PLATFORMS=cpu .venv/bin/python -c 'from openpi.shared.download import maybe_download; print(maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"}))'
  ```

기본 의존성과 CUDA 장치를 확인합니다.

```bash
nvidia-smi
JAX_PLATFORMS=cpu .venv/bin/python -c 'import torch, transformers, safetensors, pynvml; from bitblas.ops import Matmul, MatmulConfig; from bitblas.utils import auto_detect_nvidia_target; print(torch.__version__, torch.version.cuda, transformers.__version__); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
```

## 2. 로컬 체크포인트 준비

Git 브랜치에는 모델 가중치가 포함되지 않는다. 기본 위치는 다음과 같다.

```text
checkpoints/pi05-libero-w8a8-public/
  model.safetensors
  w8a8_config.json
  assets/physical-intelligence/libero/norm_stats.json
  README.md  # Hugging Face 모델 카드와 출처·라이선스 정보
```

공개 [fatdove/pi05-libero-w8a8](https://huggingface.co/fatdove/pi05-libero-w8a8)의 고정 revision을 받습니다. 가중치는 **5,266,572,696 bytes(약 5.27 GB)**입니다. 파일명은 아래처럼 저장소 ID 뒤에 개별 인자로 지정합니다.

```bash
uvx --from huggingface_hub hf download fatdove/pi05-libero-w8a8 \
  model.safetensors w8a8_config.json \
  assets/physical-intelligence/libero/norm_stats.json README.md \
  --revision 2c9896f69be4a7dc7d7604688de3cd9e6a8ebeee \
  --local-dir checkpoints/pi05-libero-w8a8-public
```

가중치·manifest·정규화 통계는 필수입니다. `assets/physical-intelligence/libero/norm_stats.json`에는 같은 revision의 원본 통계를 넣고, `README.md`에는 모델 카드와 라이선스 선언을 보존합니다. 토크나이저는 위 캐시 경로에서 따로 읽습니다.

이미 받은 모델은 `W8A8_CHECKPOINT`로 지정합니다. 출처를 확인한 경우에만 `W8A8_REVISION`을 채웁니다. [전체 체크포인트 계약](quantization/w8a8/PUBLIC_CHECKPOINT.md#180개와-252개의-차이-및-호환성-판단) · [외부 출처와 라이선스](quantization/w8a8/NOTICE.md)

## 3. 실행 명령

환경과 체크포인트를 위 기본 위치에 준비했다면 저장소 루트에서 **한 명령**으로 실행한다.
실행 권한을 추가할 필요 없이 Bash가 읽는다.

```bash
bash scripts/run_w8a8_gpu.sh
```

체크포인트 위치만 다르면 다음 한 줄을 사용한다.

```bash
W8A8_CHECKPOINT=/path/to/pi05-libero-w8a8 bash scripts/run_w8a8_gpu.sh
```

다른 Python 환경이나 GPU를 쓰는 예:

```bash
PYTHON_BIN=/path/to/venv/bin/python W8A8_CHECKPOINT=/path/to/pi05-libero-w8a8 DEVICE=cuda:1 bash scripts/run_w8a8_gpu.sh
```

필요한 설정은 환경변수로 지정하거나 스크립트 상단의 기본값을 편집한다. 경로에 공백이 있으면 따옴표로 감싼다.
**상대 경로는 모두 저장소 루트 기준**이며 `PYTHON_BIN`은 인자 없는 실행 파일 하나다.

| 설정 | 기본값 / 의미 |
| --- | --- |
| `W8A8_CHECKPOINT` | `checkpoints/pi05-libero-w8a8-public` |
| `PYTHON_BIN` | `.venv/bin/python` |
| `RUNS` | `3`; 새 프로세스로 수행하는 독립 실험 횟수 |
| `OUTPUT_ROOT` | `data/w8a8-gpu`; 호출마다 고유 batch 폴더 생성 |
| `DEVICE` | `cuda:0`; CPU 실행은 허용하지 않음 |
| `WARMUP`, `ITERATIONS` | `10`, `50`; 실험당 추가 warmup / 측정 추론 호출 수 |
| `NUM_STEPS`, `SEED` | `10`, `42`; denoising steps / 고정 입력·noise seed |
| `PROMPT` | `pick up the book` |
| `OBSERVATION` | 비어 있음; 생략하면 고정 합성 입력, 지정하면 기록 NPZ 재사용 |
| `FP_CHECKPOINT` | 비어 있음; 지정한 경우에만 FP 비교 요청 |
| `W8A8_REVISION`, `FP_REVISION` | 비어 있음; 확인한 출처 revision만 선택적으로 기록 |
| `ENABLE_TUNING` | `0`; `1`이면 기존 `--enable-tuning` 활성화 |

기본 실험 한 번은 최초 추론 1회, 추가 워밍업 10회, 본측정 50회입니다. 기본 3회에서 측정 호출은 총 150회이며 같은 시드를 사용합니다. 배치 1과 `--opt-m 1 16 32 64`를 사용합니다. `torch.compile`은 끄고 BitBLAS 커널은 준비합니다. 진행은 `reports/benchmark.log`에서 확인합니다. 모델 추론은 CUDA에서 실행하고 JAX는 CPU로 고정합니다.

`OBSERVATION`은 `allow_pickle=False`로 읽는 NPZ입니다. `observation/state`는 유한한 `(8,)` 벡터, `observation/image`·`observation/wrist_image`는 비어 있지 않은 HWC RGB `uint8`입니다.

### 선택: 로컬 FP와 비교

이미 준비된 **PyTorch FP 전체 체크포인트**에 `model.safetensors`와 같은 정규화 assets가 있을 때만 지정한다.
JAX 전용 체크포인트 경로는 사용할 수 없다. 이 작업을 위해 새로 학습하거나 변환할 필요는 없다.

```bash
W8A8_CHECKPOINT=/path/to/pi05-libero-w8a8 FP_CHECKPOINT=/path/to/pi05-libero-fp bash scripts/run_w8a8_gpu.sh
```

FP를 지정하면 각 실험에서 FP와 W8A8을 별도 프로세스로 순차 실행합니다. 이 셸은 FP 경로를 받았을 때 비어 있지 않은 `model.safetensors`를 요구합니다. `FP_CHECKPOINT`를 생략하면 W8A8만 실행합니다. [FP 준비와 직접 CLI 실행](quantization/w8a8/PUBLIC_CHECKPOINT.md#공식-fp-로딩-경로와-형식-조건)

## 4. 결과와 오류 확인

기본 출력 구조는 다음과 같다. UTC timestamp와 `mktemp` 임의 접미사로 재실행/동시 실행 간 충돌을 피한다.

```text
data/w8a8-gpu/batch-<UTC timestamp>-<unique suffix>/
  run_01/
    command.txt       # 실제 Python 명령; 저장소 루트에서 해석
    console.log       # coordinator의 stdout/stderr 및 셸 실패 메시지
    exit_code.txt     # Python 종료 코드
    reports/
      summary.json   # 환경, 모델/INT8 검증, 지연시간, 메모리, 크기, 실패 단계
      summary.csv    # FP/W8A8 모델별 요약 행
      latency.csv    # first/warmup/measurement의 완료된 개별 호출
      benchmark.log  # 실제 worker의 로딩·커널·추론 진행과 오류 traceback
  run_02/            # 같은 구조
  run_03/            # 같은 구조
```

실행 결과는 새 batch에 저장됩니다. batch 폴더 전체를 전달하면 됩니다. `data/` 폴더는 Git에서 무시하는 경로입니다.

| 확인 위치 | 확인할 내용 |
| --- | --- |
| `status`, `models.w8a8.status` | `passed`. `checks.policy_infer`, `int8_weights`, `int8_kernels`, `all_target_layers_called`도 확인 |
| `models.w8a8.latency_statistics` | CUDA를 동기화한 전체 `policy.infer()`의 mean/P50/P95(ms). 기본 `measurement` 50회 집계 |
| `memory.loaded`, `memory.loading`, `memory.inference` | 로딩 후와 각 구간의 PyTorch 메모리. BitBLAS/TVM 외부 할당은 `memory.nvml`에서 확인 |
| `memory.nvml` | 프로세스 최대값은 50ms 간격 표본이며 순간 피크를 놓칠 수 있음. 장치 전체 값에는 다른 프로세스도 포함. 누락 시 `status`와 `errors` 확인 |
| `checkpoint_weights.bytes` | `model.safetensors` 파일 크기 |
| `comparison.status` | FP 생략 시 `not_measured`, 개선율은 JSON `null` / CSV 빈칸. FP 비교에는 같은 입력·노이즈·정규화·환경이 필요 |

종료 코드는 실행 직후 `echo $?`로 확인합니다. 셸은 첫 실패에서 중단하며 이미 기록한 결과를 남깁니다. 설정 오류는 stderr, 실행 중 오류는 `console.log`와 `reports/benchmark.log`에서 확인합니다. 체크포인트와 커널 검사 실패는 가능한 부분 결과와 traceback을 남깁니다. 디스크 오류나 강제 종료 등 보고서 생성 전 실패에서는 파일이 없을 수 있습니다. 수정 후 같은 명령으로 새 batch를 실행합니다.

### 4.1 BitBLAS 0.1.0.post1 커널 준비 오류 진단

2026-11-02 GPU 서버에서 보고된 환경은 RTX A6000, NVIDIA Driver 570.172.08,
CUDA Toolkit 12.1, BitBLAS 0.1.0.post1이다. 180개 레이어의 strict checkpoint load는
성공했지만 커널 준비에서 `AttributeError: 'Matmul' object has no attribute 'torch_func'`가 발생했다.
이 환경의 실제 최초 빌드 오류는 아래 진단 실행 로그로 확인해야 한다.

[BitBLAS 0.1.0.post1 배포 파일](https://pypi.org/project/bitblas/0.1.0.post1/#files)의 `operator.py`에서 스케줄링 예외는 WARNING, `tvm.build` 오류는 축약된 DEBUG로 기록됩니다. 실패 후 `rt_mod=None`에 머물면 `torch_func`가 생성되지 않을 수 있습니다. 실제 최초 빌드 원인은 당시 로그가 필요합니다. 확인에 사용한 Linux wheel의 SHA256은 `5beaf38899671dc35da63ff31b8d7bea4d98a2c929a102fe40d2f3004cec391b`입니다.

기존 서버 환경과 체크포인트에서 실패 당시의 `ENABLE_TUNING` 설정(기본 `0`)을 유지해 진단합니다.

```bash
OPENPI_BITBLAS_DIAGNOSTICS=1 \
PYTHON_BIN=/path/to/existing/venv/bin/python \
W8A8_CHECKPOINT=/path/to/existing/pi05-libero-w8a8 \
FP_CHECKPOINT='' \
RUNS=1 ENABLE_TUNING=0 \
OUTPUT_ROOT=data/w8a8-kernel-diagnostics \
bash scripts/run_w8a8_gpu.sh
```

진단 모드는 기존 캐시와 의존성을 재사용합니다. 초기화 동안 BitBLAS 스케줄링·빌드 로그를 DEBUG로 열고, 내부 예외의 전체 traceback을 OpenPI ERROR로 남깁니다. 생성 소스 등 상세 로그가 포함될 수 있습니다. 초기화가 끝나거나 실패하면 logger 설정을 복원합니다.

새 batch의 `run_01/reports/benchmark.log`를 확인합니다.

```bash
# 실행 출력에 표시된 실제 batch 경로로 바꾼다.
LOG=data/w8a8-kernel-diagnostics/batch-<timestamp>-<suffix>/run_01/reports/benchmark.log
grep -nE 'diagnostic environment|W8A8 kernel start|BitBLAS internal exception|W8A8 runtime state|W8A8 kernel failed' "$LOG"
less "$LOG"
```

1. 첫 `BitBLAS internal exception #1`의 traceback과 마지막 `W8A8 kernel failed`를 함께 봅니다. 내부에서 복구된 스케줄 후보 오류도 로그에 남습니다.
2. `W8A8 kernel start`의 레이어, M/N/K, target, backend, tuning, MatmulConfig와 실패 단계(빌드, 런타임, packing, probe, 동기화, 정수 기준 비교)를 확인합니다.
3. 실제 import된 BitBLAS/TVM 경로·버전, GPU compute capability, PyTorch의 CUDA 버전과 서버 CUDA Toolkit 버전을 기록합니다.
4. 불완전한 `rt_mod`·`torch_func`는 packing 전에 중단됩니다. `summary.json`의 `kernel_preparation`과 `kernel_failure`를 확인합니다. 실패 직후 동기화에서 추가 오류가 나도 최초 예외는 유지됩니다.

빌드 프로세스에서 이미 잘린 오류나 로그가 없는 후보 예외는 복원할 수 없습니다. `benchmark.log`, `summary.json`, `command.txt`, `exit_code.txt`를 전달합니다. 진단을 마치면 `OPENPI_BITBLAS_DIAGNOSTICS`를 빼고 실행합니다.

<details>
<summary>실행 소스와 인계 파일</summary>

| 파일 | 구분 | 역할 / 유지 판단 |
| --- | --- | --- |
| `scripts/run_w8a8_gpu.sh` | 실행 필수 | 기존 벤치마크를 독립 프로세스로 기본 3회 호출 |
| `scripts/benchmark_pi05_fp_w8a8.py` | 실행 필수 | CLI, 새 CUDA worker, 측정 및 JSON/CSV/로그 생성 |
| `src/openpi/policies/w8a8_policy.py` | 실행 필수 | manifest·정규화·체크포인트 strict 검증과 policy 로딩 |
| `src/openpi/models_pytorch/bitblas_w8a8_layers.py` | 실행 필수 | INT8 가중치/활성화, BitBLAS INT32 연산, 정수 probe 및 진단 |
| `quantization/w8a8/test_kernel_diagnostics.py` | 개발 검증 | 내부 예외 traceback, logger 복원, 불완전 런타임과 체크포인트 보존의 CPU 모의 검사 |
| `quantization/w8a8/NOTICE.md` | 출처 문서 | 외부 출처·변경·체크포인트·미검증 사항 기록; 유지 |
| `quantization/w8a8/LICENSE.openpi_duquant` | 외부 라이선스 | Apache-2.0 원문; 유지 필수 |

전체 OpenPI 소스, `packages/openpi-client/`, `pyproject.toml`, `uv.lock`, `.python-version`, Transformers 교체 파일과 라이선스를 함께 사용합니다. `.gitattributes`는 셸 스크립트의 LF 줄바꿈을 유지합니다. `scripts/serve_policy.py`는 기존 서버·Docker 진입점입니다. [직접 Python CLI 실행](quantization/w8a8/PUBLIC_CHECKPOINT.md) · [통합 벤치마크 CPU 테스트](quantization/w8a8/test_benchmark.py)

</details>

<details>
<summary>초기 Windows CPU·셸 점검 기록</summary>

커널 진단 코드의 초기 검사에서는 Windows Python 3.12.2 / PyTorch 2.7.1+cpu 환경에서
`quantization/w8a8/test_kernel_diagnostics.py`의 CPU 모의 검사 9개를 통과했다.
잘린 DEBUG/WARNING의 원본 예외·전체 traceback, 최초 예외 순서, logger 복원,
잘못된 upstream 로그 포맷 처리, 불완전 런타임의 packing 중단과 checkpoint 텐서 보존을 검사했다.
변경한 Python 파일의 Ruff lint/format 검사와 benchmark `--help`도 통과했다.
이는 GPU 커널 생성 성공이나 실제 서버의 최초 실패 원인을 검증한 결과가 아니다.

```bash
PYTHONPATH=src .venv/bin/python -m pytest quantization/w8a8/test_kernel_diagnostics.py -q
```

기존 commit `b9965ddea250f1191b9411a2a5d12c6896e911de`에 기록된 Windows CPU 회귀 검사에서는
21개가 통과했다. [당시 테스트 원본](https://github.com/2chae1-1/openpi0.5/blob/b9965ddea250f1191b9411a2a5d12c6896e911de/quantization/w8a8/test_benchmark.py)은
보고서·FP 생략·실패 보존·INT8 호출 계측·NVML 대체 객체 등을 검사한다.
기존 기록에는 Git Bash 문법 검사와 대체 실행기의 기본 3회 반복, 설정 전달,
결과 격리/재실행 보존, 첫 실패 중단 및 종료 코드 보존 확인도 포함된다.
실제 벤치마크의 체크포인트 누락 경로에서 부분 JSON/CSV/로그와 종료 코드 1을 확인했다.
당시 로컬 CPU 환경은 Python 3.10.11 / PyTorch 2.12.0+cpu로 위 운영 기준 환경과 다르다.
이 기록은 CPU와 대체 실행기 검사 범위입니다.

</details>
