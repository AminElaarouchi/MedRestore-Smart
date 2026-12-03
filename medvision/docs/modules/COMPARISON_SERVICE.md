# comparison-service — standalone implementation specification

## 1. Identity
Service ID: comparison-service. Owner: Agent 3. Contract baseline 1.0.0.

## 2. Scope and exclusions
Own observation creation, compatibility/alignment rules, metric configuration, metric orchestration and comparison history. Excludes training and Java reimplementation of numerical image metrics.

## 3. Internal architecture
ComparisonController / ObservationController → CreateComparison, GetObservation, ListObservations → ObservationRepository, RestorationClient, ImageClient, MetricsClient. ComparisonWorker shares the specified lease algorithm (independently implemented, no shared domain JAR). Metric policy constant metrics-v1 is pinned by contract.

## 4. Java package/folder structure
```text
backend/comparison-service/
  pom.xml, mvnw, mvnw.cmd, .mvn/wrapper/
  src/main/java/org/medrestore/comparison/
    api/{controllers,dto}
    application/{usecase,port}
    domain/
    infrastructure/{persistence,client}
    config/
  src/main/resources/{application.yaml,db/migration}
  src/test/java/org/medrestore/comparison/
  Dockerfile, README.md
```
DTOs never expose JPA entities. Domain does not import HTTP clients. File-storage adapter belongs only to image-service.

## 5. Entities and DTOs
Observation, ObservationItem, MetricsStatus, MetricSet, MetricConfiguration, ComparisonStatus, JobLease; ComparisonRequest/Observation DTOs. Snapshot each restoration model/version/hash/latency; no live cross-database joins. Reference absent is a legitimate visual comparison, not an inference failure.

## 6. REST contract
POST /api/comparisons; GET /api/observations/{id}; GET /api/observations; GET /internal/v1/comparison/image-references/{id}. Required user operations include GET /api/observations/{id}. Creation returns 202. Status and metricsStatus must obey API_CONTRACTS invariants.
See ../../contracts/openapi from repository root; do not infer schemas from Java names. API_CONTRACTS.md supplies full authentication, timeout, failure and request examples. Owned operation IDs in OpenAPI must remain stable.

## 7. Database and migrations
comparison_db observations, observation_items and idempotency; local FK only observation_items→observations. V1__initial.sql includes owner/time, queue, local uniqueness and metric nullability checks. comparison_app DML only, comparison_migrator DDL. Atomically persist result metrics/items after all derived reference/error maps are stored. Failed jobs do not expose partial metrics.
Detailed column types/constraints and retention in ../DATA_ARCHITECTURE.md are normative.

## 8. Dependencies
Reads succeeded predictions from restoration-service; reads images and stores canonical reference/maps in image-service; calls AI /internal/v1/metrics for pure numeric work. With no reference, no metric call is made. Validate at acceptance and recheck required files in worker to handle expiry/races.

## 9. Authentication/authorization
Spring Security stateless filter validates workspace bearer token using constant-time comparison of digest; maps to configured owner UUID. Internal filter validates service credential separately and accepts X-Owner-ID only on its allowlisted routes. Invalid credentials 401; denied service scope 403; foreign resource 404. Do not trust forwarded public owner headers. Disable cookie session and CSRF for bearer-only APIs, configure CORS solely at gateway. Private Actuator health endpoints expose no secrets.

## 10. Validation/error handling
One or two unique restorationIds; all owned and SUCCEEDED, same source imageId, preprocessing version, canonical input pixel/hash equivalence. Two IDs must represent different architectures. Reference optional; when present requires owned available SOURCE, same original source dimensions and alignmentAsserted=true. Reject self-reference where referenceImageId equals noisy source or derived output. Alignment is user assertion, not automatic registration. Require metrics-v1 response exactly, finite valid ranges, coherent psnrInfinite flag, all requested restoration IDs exactly once and maps exactly 64×64.
ControllerAdvice maps stable Problem codes. 400 malformed JSON/UUID; 422 semantic constraint; 409 idempotency/state conflict; 404 absent/foreign; 503 dependency unavailable; 504 synchronous deadline. Persist background failures in the resource rather than converting a status GET into a failing HTTP request.

## 11. Observability
JSON stdout: time, level, service, correlationId, operation, resourceId, durationMs, status, failureCode. Propagate correlation through worker and clients. Never log tokens, images/base64, SQL parameter dumps or local filesystem paths. Counters for accepted/rejected/failed calls, duration histograms, dependency timeouts; queue services expose depth/oldest age/retries/lease recovery. Private Actuator health/liveness/readiness and metrics; structured stdout is aggregated via Compose logs in MVP.

## 12. Configuration
COMPARISON_DB_URL; COMPARISON_DB_USER; COMPARISON_DB_PASSWORD_FILE; IMAGE_BASE_URL; RESTORATION_BASE_URL; AI_BASE_URL; WORKER_CONCURRENCY=1; METRIC_CONFIG_VERSION=metrics-v1; METRICS_READ_TIMEOUT_SECONDS=20; JOB_DEADLINE_SECONDS=180; LEASE_SECONDS=90; HEARTBEAT_SECONDS=15; MAX_ATTEMPTS=2.
Common: SERVER_PORT; WORKSPACE_OWNER_ID; WORKSPACE_TOKEN_SHA256_FILE; caller-specific SERVICE_TOKEN_FILES; LOG_LEVEL=INFO; SPRING_JPA_OPEN_IN_VIEW=false. Secrets are files mounted read-only, not committed environment values. Fail startup for missing credentials and invalid directories/URLs. Exact pins in DEPENDENCIES.md.

## 13. Unit/integration tests
Unit: missing reference, incompatible dimensions/configs/input hashes, duplicate models, alignment flag, identity metric semantics, policy version checks. Controller: validation/status/history. Integration: atomic result publication, lost lease, idempotency race, references missing during processing, metric timeout, corrupted response. Contract tests ensure no metrics fields/maps on visual-only success. Numeric golden fixtures run through real Python metric endpoint (identical pixels, known constant error and independent SSIM expected values).
Test real PostgreSQL semantics using Testcontainers, not H2. Use deterministic Clock and temporary storage. Migrations run against both empty and upgrade fixtures.

## 14. Contract tests
Validate all owned request/response/error examples against canonical OpenAPI. Verify provider behavior including malformed inputs and binary media types. HTTP consumers run against strict stubs validating request schemas. Run full cross-service tests after independent provider tests. Contract drift blocks merge.

## 15. Docker
Java 21 multi-stage build, nonroot, port 8083 private, no shared file volume. Suggested 512 MiB/1 CPU. Readiness checks owned DB/migrations; liveness excludes dependencies. Queue concurrency=1 and max pending count follows restoration admission policy.
Stop accepting new jobs on SIGTERM, finish or abandon safely within 30s grace; fencing and restart recovery remain necessary. Do not add host port mappings for private services.

## 16. Acceptance criteria
DnCNN/U-Net outputs on one input can be compared against one canonical reference; MSE/PSNR/SSIM and fixed-scale error maps agree with offline computation. Missing reference yields visual-only success with explicit unavailable metrics. Historical metadata persists across restart.

## 17. Definition of Done
All owned operations, migration constraints, authorization tests, contract tests and recovery tests pass; no secrets in repo/logs; local README lists exact commands/config; container runs nonroot and reports health; actual test output attached to completion report; shared changes reviewed by coordinator. Mocks cannot satisfy final real-integration acceptance.

## 18. Independent development
Strict prediction/image/metrics HTTP fixtures allow implementation without models. Metrics fixtures include absent reference, identity and failure; do not use arbitrary scores as scientific evidence. Test actual Python metrics with deterministic synthetic arrays before end-to-end model results.
Read AGENTS.md and global documents first. Intended commands once implemented: `./mvnw verify`, `./mvnw spring-boot:run` with service-local dev configuration. On Windows use mvnw.cmd. Complete report lists files, API operations, tests actually run, blockers and deviations.
