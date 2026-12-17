# π0.5 LIBERO 경량 정책 실행 가이드

공유용 `final`은 Gemma 언어 FFN p15, 비활성 카메라 생략, 후행 언어 패딩 제거를 사용합니다. Pooling 기본값은 `none`이며, CPU가 두 시점의 이미지 토큰 512개와 언어 토큰을 처리합니다. 지정한 장치가 Denoising을 10회 실행합니다. [최종 구성의 선택 이유와 평가 범위](research_evidence.md#lightweight-후보-선택)

## 환경과 체크포인트 준비

1. [OpenPI PyTorch 환경](../README_UPSTREAM.md#pytorch-support)과 [LIBERO 환경](../examples/libero/README.md)을 준비합니다.
2. 정규화 파일이 포함된 로컬 BF16 PyTorch `pi05_libero` 체크포인트를 준비합니다.
3. OpenPI 캐시의 `big_vision/paligemma_tokenizer.model`에 토크나이저를 배치합니다. 캐시 디렉터리는 `OPENPI_DATA_HOME`으로 지정합니다.

모델 실행 환경에서 저장소 루트로 이동해 압축 체크포인트를 만듭니다. `DENSE_DIR`에는 원본 체크포인트 경로를, `PRUNED_DIR`에는 새 출력 디렉터리 경로를 지정합니다.

```bash
python -m pruning.run_structured_ffn --checkpoint-dir "$DENSE_DIR" \
  --output-dir "$PRUNED_DIR" --target language --prune-fraction 0.15 \
  --multiple-of 1 --device cpu --skip-forward
```

서버는 압축 체크포인트의 프루닝 대상·비율·레이어 폭을 확인하고, 정규화 통계는 원본 Dense 체크포인트에서 읽습니다. 다른 장비로 옮길 때도 두 디렉터리를 준비합니다.

## 서버 실행과 평가

모델 실행 환경에서 저장소 루트로 이동해 다음 명령을 실행합니다.

```bash
PYTHONPATH="$PWD/src:$PWD:$PWD/packages/openpi-client/src" \
  python scripts/serve_libero_lightweight.py final \
    --dense-dir "$DENSE_DIR" --pruned-dir "$PRUNED_DIR" \
    --device cuda:0 --vision-pooling none --port 18765
```

| 실행 목적 | 변경할 인자 |
| --- | --- |
| Dense 기준 | `original`로 바꾸고 `--pruned-dir` 생략 |
| Max Pooling 비교 | `final --vision-pooling max`와 같은 압축 체크포인트 사용 |
| CPU에서 Denoising | `--device cpu` 사용. CUDA는 프로세스에서 접근 가능한 장치 지정 |

MuJoCo 렌더링 설정을 마친 LIBERO 환경에서 저장소 루트로 이동해 클라이언트를 실행합니다. 클라이언트의 비교 모델은 서버의 모델 위치 인자와 일치해야 합니다.

```bash
python examples/libero/main.py --args.host 127.0.0.1 --args.port 18765 \
  --args.comparison-model final --args.task-suite-name libero_10 \
  --args.task-id 8 --args.initial-state-id 0 --args.seed 123
```

서버는 실제 적용한 모델 설정을 `COMPARE_SETTINGS`로 출력합니다. 클라이언트는 평가 스위트, 태스크, 초기 상태, 시드, 성공 여부, 행동 스텝 수를 하나의 `ROLLOUT_RESULT` JSON 레코드로 출력합니다. `final`의 Pooling 켬·끔은 `COMPARE_SETTINGS`의 Pooling 값으로 구분합니다.
