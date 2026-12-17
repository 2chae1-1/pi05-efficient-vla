# π0.5 LIBERO CPU–T400 측정 결과

비활성 카메라 생략과 Gemma 언어 FFN p10은 별도의 고정 관측 비교에서 측정했습니다. 추론 중앙값, 행동 차이, LIBERO-Spatial 성공 수와 비교 조건은 [CPU–T400 상세 실험 기록](research_evidence.md#통합-이전-cput400-측정)에서 확인할 수 있습니다.

| 실험 | 당시 구현 기준 |
| --- | --- |
| 비활성 카메라 생략 | `98f124f` 기반 서버 · `token-compression/vision-baseline` |
| 언어 FFN p10 | `pruning/language-ffn-baseline` |
