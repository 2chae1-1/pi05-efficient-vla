# W8A8 source and license record

- Official OpenPI baseline: `Physical-Intelligence/openpi`, commit
  `215abfb217dbac7d5f1273282331b9b1866c0479`.
- Adapted source: [JingxuanZhang77/openpi_duquant](https://github.com/JingxuanZhang77/openpi_duquant),
  commit `7d4d1582297ced3131a7b3f9403f7ce403fd59f9`.
- Source file: [src/openpi/models_pytorch/bitblas_w8a8_layers.py](https://github.com/JingxuanZhang77/openpi_duquant/blob/7d4d1582297ced3131a7b3f9403f7ce403fd59f9/src/openpi/models_pytorch/bitblas_w8a8_layers.py).
- Upstream root license: Apache License 2.0. An unmodified copy is retained in
  `LICENSE.openpi_duquant`. No separate W8A8 author/copyright notice was present
  in that source file. Repository ownership is not asserted to be authorship.
- Local adaptations: `src/openpi/models_pytorch/bitblas_w8a8_layers.py` and
  `src/openpi/policies/w8a8_policy.py`. Modified on 2026-10-31.
  Retained W8A8 math, BitBLAS configuration, explicit Linear replacement and
  complete checkpoint loading concepts. Removed W8FP16, fallback, download/upload,
  capture and persistent tuning cache. Added strict validation, separate raw/packed
  weights, integer kernel probes and diagnostics; retained official model and policy behavior.
  Updated on 2026-11-01: shared exporter/loader checkpoint preparation now verifies
  the actual tied lm_head/embedding pair before restoring either omitted alias,
  rejects conflicting tied values, and retains expected persistent buffers.
- `scripts/inspect_w8a8.py` is a new diagnostic entry point, not the external LIBERO evaluator.
- The GPU handoff adds per-layer operator call and dtype counters, TIR runtime
  checks, and BitBLAS/TVM initialization diagnostics. The benchmark retains the
  public manifest check and supports local custom exports with a distinct ID.
- Existing OpenPI `LICENSE` and `LICENSE_GEMMA.txt` remain applicable and unchanged.
- BitBLAS is an external runtime dependency, not vendored here. Its upstream project
  is [microsoft/BitBLAS](https://github.com/microsoft/BitBLAS) (MIT).
  A reproducible BitBLAS/TVM build revision for the successful run remains unverified.
- Candidate checkpoint: [fatdove/pi05-libero-w8a8](https://huggingface.co/fatdove/pi05-libero-w8a8).
  Revision `2c9896f69be4a7dc7d7604688de3cd9e6a8ebeee` verified via Hub API on 2026-11-01.
  Public model card declares Apache-2.0; original OpenPI/Gemma terms remain relevant.
  `reference/` preserves the public model card, manifest, normalization statistics and
  HTTP Range-only safetensors header (no tensor payload). Sources, SHA256 hashes and
  inspection limits are recorded in `PUBLIC_CHECKPOINT.md`. These are external metadata,
  not locally authored model weights or evidence of verified training provenance.
  The public 180-layer format matches the existing loader contract; added loading/probe
  progress logs and CPU compatibility regressions without changing quantization math.
  Initial validation strictly loaded all 180 Linear layers from the public checkpoint.
  BitBLAS kernel preparation stopped at the `Matmul.torch_func` attribute error.
  A later synthetic-input run on an RTX A6000 reported BitBLAS calls from all
  180 INT8 layers. Speedup over FP and total GPU VRAM savings remain unproven.
  Jetson execution and LIBERO closed-loop evaluation remain unverified.
  [Initial GPU diagnostics](../../GPU_HANDOFF.md#41-bitblas-010post1-커널-준비-오류-진단) ·
  [Detailed W8A8 results and limits](../../docs/research_evidence.md#w8a8-실행-기록과-기술적-한계).
