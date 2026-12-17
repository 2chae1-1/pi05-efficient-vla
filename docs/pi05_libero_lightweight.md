# π0.5 LIBERO 경량 정책 실행 가이드

팀 스터디의 통합 경량 정책은 Gemma 언어 FFN을 15% 프루닝하고 후행 언어 패딩을 제거하며, 베이스와 왼쪽 손목의 두 시점을 사용합니다. Vision Token Pooling의 기본값은 `none`이며, 이미지 토큰 512개를 인코딩합니다. CPU가 Prefix를 인코딩하고 지정한 장치가 Denoising을 10회 실행합니다. 후보별 통합 이전 측정과 공유용 설정의 검증 범위는 [상세 실험 기록](research_evidence.md#lightweight-후보-선택)에 정리했습니다.

## 환경과 체크포인트 준비

[OpenPI PyTorch 설정](../README_UPSTREAM.md#pytorch-support)과 [LIBERO 실행 가이드](../examples/libero/README.md)의 시뮬레이션 환경을 준비합니다. 정규화 파일이 포함된 로컬 BF16 PyTorch π0.5 LIBERO 체크포인트를 사용합니다. OpenPI 캐시 안의 `big_vision/paligemma_tokenizer.model`에 OpenPI PaliGemma 토크나이저를 배치합니다. 캐시 디렉터리는 `OPENPI_DATA_HOME`으로 지정합니다.

모델 실행 환경에서 저장소 루트로 이동해 압축 체크포인트를 만듭니다. `DENSE_DIR`에는 원본 체크포인트 경로를, `PRUNED_DIR`에는 새 출력 디렉터리 경로를 지정합니다.

```bash
python -m pruning.run_structured_ffn --checkpoint-dir "$DENSE_DIR" \
  --output-dir "$PRUNED_DIR" --target language --prune-fraction 0.15 \
  --multiple-of 1 --device cpu --skip-forward
```

압축 체크포인트를 만든 원본 Dense 체크포인트에서 정규화 파일도 가져옵니다. 서버는 프루닝 대상, 제거 비율, 레이어 폭을 검사합니다. 체크포인트 디렉터리는 다른 장비로 옮겨 사용할 수 있습니다.

## 서버 실행과 평가

모델 실행 환경에서 저장소 루트로 이동해 다음 명령을 실행합니다.

```bash
PYTHONPATH="$PWD/src:$PWD:$PWD/packages/openpi-client/src" \
  python scripts/serve_libero_lightweight.py final \
    --dense-dir "$DENSE_DIR" --pruned-dir "$PRUNED_DIR" \
    --device cuda:0 --vision-pooling none --port 18765
```

Denoising을 CPU에서 수행하려면 `--device cpu`를 사용합니다. CUDA를 사용할 경우 프로세스에서 접근 가능한 장치를 지정합니다. Pooling을 평가하려면 같은 체크포인트로 `final --vision-pooling max`를 실행합니다. Dense 기준 모델은 `original`로 실행하며 `--pruned-dir`를 생략합니다.

MuJoCo 렌더링 설정을 마친 LIBERO 환경에서 저장소 루트로 이동해 클라이언트를 실행합니다. 클라이언트의 비교 모델은 서버의 모델 위치 인자와 일치해야 합니다.

```bash
python examples/libero/main.py --args.host 127.0.0.1 --args.port 18765 \
  --args.comparison-model final --args.task-suite-name libero_10 \
  --args.task-id 8 --args.initial-state-id 0 --args.seed 123
```

서버는 실제 적용한 모델 설정을 `COMPARE_SETTINGS`로 출력합니다. 클라이언트는 평가 스위트, 태스크, 초기 상태, 시드, 성공 여부, 행동 스텝 수를 하나의 `ROLLOUT_RESULT` JSON 레코드로 출력합니다. 두 프루닝 설정 모두 비교 모델을 `final`로 기록하므로, 결과와 함께 Pooling 설정을 남깁니다.
