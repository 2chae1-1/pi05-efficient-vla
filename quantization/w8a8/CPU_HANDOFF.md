# 로컬 FP 체크포인트의 W8A8 CPU 변환

로컬 `pi05_libero` FP 모델을 252계층 후보로 양자화하는 경로입니다. 공개 모델을 바로 실행하려면 [공개 180계층 체크포인트 가이드](PUBLIC_CHECKPOINT.md)를 사용합니다.

`quantize_linear_weights(state, layer_names)`는 명시한 CPU Linear의 `.weight`를 raw INT8 `.qweight`와 FP32 `.weight_scale`로 바꾼 새 state_dict를 반환합니다. 원본과 대상 외 텐서, bias는 유지합니다. `export_cpu.py`는 이 변환에 모델 구조 검사, 정규화 자산 복사와 파일 저장·재로딩을 연결합니다.

## 전체 체크포인트 변환

### 입력과 환경

- [W8A8 환경](README.md#체크포인트와-실행-환경)을 준비합니다. 사용한 BitBLAS/TVM 빌드, GPU·드라이버와 저장소 커밋(`git rev-parse HEAD`)을 기록합니다.
- 입력에는 FP PyTorch `model.safetensors`와 `assets/physical-intelligence/libero/norm_stats.json`이 필요합니다. JAX `params/`만 있으면 [공식 변환기](../../examples/convert_jax_model_to_pytorch.py)로 먼저 변환합니다.
- CPU 변환도 전체 가중치와 재로딩 데이터를 다룹니다. RAM과 디스크를 준비합니다. GPU 확인 단계에는 CUDA, BitBLAS, VRAM과 토크나이저 캐시가 필요합니다. 전체 모델 변환의 피크 메모리는 미측정입니다.

### 서버 실행 명령

다음 경로를 서버의 실제 경로로 바꿉니다. `OUT`과 report 파일은 존재하지 않아야 하며
부모 디렉터리는 미리 준비합니다. shell pipeline 없이 실행하여 실패 exit code를 확인합니다.

```bash
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
FP=/srv/checkpoints/pi05_libero_fp
OUT=/srv/checkpoints/pi05_libero_w8a8_validation

# ① FP 전체 tensor 로딩/키·shape·유한값 검사 및 norm 통계 검사
# ② 공식 모델의 meta 구조와 후보 252개 nn.Linear 대조
# ③ 기존 CPU quantizer 재사용 → 저장 → 모든 tensor exact round-trip → 재로딩 검증
python quantization/w8a8/export_cpu.py \
  --source "$FP" \
  --targets quantization/w8a8/targets_pi05_libero_candidate.json \
  --output "$OUT"

# 선택적인 파일 헤더 진단. 이것만 통과한 것은 전체 모델 로딩 성공이 아님.
python scripts/inspect_w8a8.py "$OUT"

# ④ 저장한 checkpoint를 전용 로더로 strict load, 모든 GPU 커널 probe 후 실제 추론
# 초기 진단은 torch.compile 비활성화 고정. 기본 denoising 10 steps.
python scripts/validate_w8a8_forward.py "$OUT" \
  --device cuda:0 --report /srv/checkpoints/pi05_libero_w8a8_smoke.json
```

각 단계는 이전 명령이 성공한 뒤 실행합니다. Exporter는 252개 후보의 이름을 공식 meta 모델의 `nn.Linear`와 대조하고 실제 차원을 `validated_target_shapes`로 기록합니다. `candidate_not_model_validated`는 실행 전 후보의 상태입니다.

<details>
<summary>체크포인트 검사와 저장 형식</summary>

Exporter가 FP 전체 텐서를 읽어 키·형상·유한값을 확인합니다. 정해진 non-persistent buffer만 제외하고, PaliGemma head/embedding이 실제로 tied인 경우에만 누락된 한쪽을 복원합니다. 두 값이 다르거나 다른 키가 누락·추가되면 중단합니다. `full_model_load_executed=false`, `gpu_kernel_executed=false`는 exporter 단계의 범위를 나타냅니다. 전체 모델 실행은 별도 GPU smoke report에서 확인합니다.

저장 형식은 raw INT8과 FP32 Scale입니다. GPU 로더가 packing하며, 기존 입력·출력은 덮어쓰지 않습니다. 저장 도중 실패한 `.partial-*` 디렉터리는 진단용으로 남습니다.

</details>

### 실제 관측 입력과 통과 기준

기본 입력은 고정 seed의 합성 이미지와 0 state입니다. **실제 checkpoint의 forward 경로**를
실행하는 smoke test이며 실제 LIBERO episode나 정확도 검증이 아닙니다.
실제 관측을 쓰려면 pickle 없는 NPZ에 아래 세 키를 저장하여 전달합니다.

- `observation/state`: 유한한 `(8,)` 벡터
- `observation/image`, `observation/wrist_image`: HWC RGB `uint8` 이미지

```bash
python scripts/validate_w8a8_forward.py "$OUT" \
  --device cuda:0 --observation /srv/observations/libero_obs.npz \
  --prompt "pick up the book" \
  --report /srv/checkpoints/pi05_libero_w8a8_observation.json
```

성공 기준은 exit code 0과 report의 아래 세 항목이 모두 `passed`인 것입니다.

- `strict_model_load_and_kernel_probes`: 저장 checkpoint의 전체 키/shape/value 검증,
  실제 모델 strict load 및 모든 계층의 BitBLAS packing/INT8 probe 완료
- `policy_infer`: 공식 입력/정규화/토큰화/샘플링/출력 변환을 통한 추론 완료,
  actions가 `(action_horizon, 7)`이고 모두 유한함(현재 config는 `(10, 7)`)
- `all_target_layers_called`: 모든 대상의 `forward_calls`가 추론 전보다 증가함

실패 시 report의 `error`, 단계 상태와 원래 traceback을 보존합니다. 실패 이후 단계는
`not_run`으로 남습니다. 초기 환경/입력 검사 실패라면 모델 로딩도 `not_run`입니다.
CUDA 커널 오류나 실제 token 길이의 shape 오류는 FP fallback으로 우회하지 않습니다.
`opt_m` 기본은 `1 16 32 64`이며 실제 펼친 행 수 지원은 서버에서 확인해야 합니다.
필요하면 `--opt-m`에 검증할 값을 명시하고 동일 값을 사용해 재실행합니다.

이 변환 경로에서 실제 전체 체크포인트 실행과 LIBERO 성공률, FP 대비 정확도·지연·메모리, profiler, `torch.compile`과 Jetson은 별도 검증 항목입니다. [공개 모델의 후속 GPU 결과](../../docs/research_evidence.md#w8a8-실행-기록과-기술적-한계)

<details>
<summary>기존 CPU·정적 점검 기록</summary>

기준 커밋은 `3c85dfde7f03cd15172745c4c8c71c70f503f3f1`입니다. Python 3.13.18, PyTorch 2.11.0+cpu, NumPy 2.1.3, safetensors 0.8.0에서 소형 모델의 FP32·FP16·BF16 변환, safetensors 저장·재로딩, 원본 bias와 대상 외 가중치 보존을 확인했습니다. Colab 소형 검사에서는 0 가중치·bias 없는 계층과 빈 목록·중복·없는 계층·잘못된 크기·정수·NaN·무한대·중복 양자화를 검사했습니다. 관련 테스트는 `test_validation.py`와 `test_export_cpu.py`입니다.

```powershell
python -B -m unittest discover -s quantization/w8a8 -p "test*.py" -v
```

이후 Windows에서는 수정 소스의 AST·메모리 내 컴파일, `git diff --check`, 후보 JSON과 252개 레시피의 일치만 확인했습니다. 새 tied alias 회귀 테스트는 그 점검에서 실행하지 않았습니다.

</details>
