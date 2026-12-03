# AI inference and ML — Agent 4

## Responsibility, boundaries and structure

Own neural architectures, preprocessing, numerical metrics, dataset preparation, training, held-out evaluation, export and FastAPI inference. No Java persistence or public browser API. No training routes. Baseline requires real trained DnCNN/U-Net; do not substitute filters or untrained weights.

```text
ai/
  pyproject.toml, requirements-cpu.lock, requirements-cuda.lock
  medrestore_ml/{models/{dncnn,unet}.py,preprocessing.py,metrics.py,artifacts.py}
  training/{prepare.py,train.py,configs,dataset_manifest.py}
  evaluation/{evaluate.py,benchmark.py,report.py}
  inference/{main.py,api.py,schemas.py,registry.py,executor.py,settings.py}
  tests/{unit,contract,integration,fixtures}
  checkpoints/README.md
```

ML_EXPERIMENT_PROTOCOL.md is normative for tensor shapes, layers, channels, losses, seeds, clipping, SSIM, dataset version and checkpoints. Both training and inference import medrestore_ml. No application-wide shared Java/Python library is introduced.

## Serving components and contracts

FastAPI request adapters validate strict Pydantic schemas from internal.openapi.json. Registry verifies allowlisted immutable model/version/hash/preprocessing manifests at startup; model loader uses trusted state_dict and weights_only=true, map_location=cpu by default, strict load_state_dict and eval. `/internal/v1/models` reports actual approved registry entries; empty registry is allowed for liveness but not readiness. Readiness requires both configured default models successfully loaded and warmed. A valid loaded model may still be described as available in the catalog when another is missing; Compose ready still requires both.

POST /internal/v1/infer accepts one sanitized source PNG base64 plus exact model version/hash; validate payload length, PNG type/mode/dimensions, supported gray64-v1 and source pixel limits again. Return canonical input and restored PNG base64, pinned metadata and measured inferenceMs/processingMs. No image URLs/paths. POST /internal/v1/metrics accepts source clean reference and canonical noisy/restored PNGs, validates shapes and runs metrics-v1. Return canonical reference and fixed-scale maps. Reject wrong output count/duplicate restoration IDs, nonfinite tensors and malformed base64. Metrics endpoint does not need trained weights but shares process capacity limit.

## Execution and failure semantics

One Uvicorn process and one compute worker process, one bounded slot shared between infer and metrics. Keep event loop responsive: decode/model/metrics work executes in the managed worker, not async event-loop thread. Worker preloads checkpoints. If busy return 429 AI_BUSY with Retry-After 2; do not allocate more processes automatically. Controller enforces hard 60s inference/15s metrics deadline; on timeout terminate/restart compute worker so a cancelled HTTP future does not leave CPU/GPU work running. Readiness is DOWN until reload/warmup completes. A restarted worker loses no business state because queues live in Java/PostgreSQL.

502 is reserved for caller-facing dependency errors from Java; AI itself uses 422 invalid image/model/config, 409 checkpoint identity mismatch, 503 model missing/unready, 429 busy, 504 compute deadline and 500 unexpected fault. All errors use canonical Problem, including FastAPI validation exceptions (adapt default detail list). Log correlation, jobId, exact model/version and duration, never input/base64. Metrics endpoint execution is deterministic; infer may have tiny device numeric differences, so retries should use CPU baseline and identical artifact. Differing derived bytes for same producer slot are a hard conflict requiring investigation, not overwrite.

## Security/configuration/container

Private port8000, no host publish. Route-specific service tokens: restoration may infer/catalog, comparison may metrics; identity headers validated by private middleware. Health endpoints private unauthenticated. MODEL_ROOT=/models read-only; DEVICE=cpu; TORCH_NUM_THREADS=1; MAX_SOURCE_BYTES=16777216; MAX_JSON_BYTES=26214400; MAX_PIXELS=4194304; PREPROCESSING_VERSION=gray64-v1; METRIC_CONFIG_VERSION=metrics-v1; INFER_TIMEOUT_SECONDS=60; METRICS_TIMEOUT_SECONDS=15; token files supplied as secrets. No online downloads. CPU Docker image Python3.12, nonroot, read-only root plus tmpfs, suggested 2 CPUs/2 GiB. CUDA profile is optional and must pin matching wheel/runtime/driver requirements separately.

## Training/evaluation command interface to implement

`python -m training.prepare --config training/configs/pneumonia64.yaml` freezes source/split/noise hashes. `python -m training.train --model dncnn --seed 17 --config ...` and corresponding unet run; repeat seed29/43. `python -m evaluation.evaluate --manifest ... --test-pairs ...` produces per-image and summary artifacts. `python -m evaluation.benchmark --manifest ... --device cpu` measures actual latency. Export command must require evaluation/manifest paths and validate before creating an approved serving bundle; no approval flag defaults true.

These are specified interfaces for future implementation, not commands currently present. Training dataset/checkpoint downloads remain outside Git; commit configs and manifests with hashes. Promotion preserves old model versions, uses a staged directory with hash checks and atomic directory rename, then restarts AI. No in-place edits of loaded artifacts.

## Tests, independence and Done

Unit shape tests for every encoder/decoder block and DnCNN residual subtraction; exact parameter count; no NaNs; deterministic preprocessing golden bytes; clipping/quantization ties; dataset split membership and same-seed noise fixtures; residual target includes clipping; metrics exact identity/constant-error and SSIM golden cases; latency nonnegative. Checkpoint tests cover absent/corrupt/hash mismatch/wrong architecture/wrong normalization and trusted load. FastAPI contract tests validate all success/error responses, mode/body limits, route authorization and worker busy/timeout recovery. CPU inference test with actual trained bundle required at final integration; GPU optional CI with explicit hardware label. A deterministic toy checkpoint is permitted only in a clearly labelled test fixture, never the model registry/demo.

Independent development uses generated synthetic L PNG fixtures, not patient images, and protocol mocks for callers. No dependencies on Java services to execute unit tests. DoD requires approved DnCNN and U-Net bundles, reproducible training/evaluation manifests, measured reports, serving tests, CPU integration and model cards. If training cannot run, report it as remaining work and leave metrics pending; never invent results.
