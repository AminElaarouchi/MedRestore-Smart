# restoration-service — standalone implementation specification

## 1. Identity
Service ID: restoration-service. Owner: Agent 2. Contract baseline 1.0.0.

## 2. Scope and exclusions
Own prediction submission, durable jobs, exact model selection, inference orchestration and restoration history. Excludes image storage, neural network implementation, training and metrics.

## 3. Internal architecture
PredictionController / ModelController → SubmitPrediction, GetPrediction, ListPredictions → PredictionRepository, ImageClient and InferenceClient ports. PredictionWorker claims/renews leases; JobReaper handles expired jobs. No remote call inside a JDBC transaction.

## 4. Java package/folder structure
```text
backend/restoration-service/
  pom.xml, mvnw, mvnw.cmd, .mvn/wrapper/
  src/main/java/org/medrestore/restoration/
    api/{controllers,dto}
    application/{usecase,port}
    domain/
    infrastructure/{persistence,client}
    config/
  src/main/resources/{application.yaml,db/migration}
  src/test/java/org/medrestore/restoration/
  Dockerfile, README.md
```
DTOs never expose JPA entities. Domain does not import HTTP clients. File-storage adapter belongs only to image-service.

## 5. Entities and DTOs
Prediction, PredictionStatus, ModelSelection, JobLease, ExecutionMetadata, Failure; PredictionRequest/Prediction DTOs. Capture modelId/version/checkpointSha256/preprocessingVersion at acceptance; every worker response must match these exactly. Model catalog is proxied from AI and not guessed from filenames.

## 6. REST contract
POST /api/predictions; GET /api/predictions/{id}; GET /api/predictions; GET /api/models; GET /internal/v1/predictions/{id}; GET /internal/v1/restoration/image-references/{id}. POST validates owned SOURCE image and live exact model catalog before inserting. Returns 202 with Location and Retry-After 2. Status GET returns 200 for FAILED jobs.
See ../../contracts/openapi from repository root; do not infer schemas from Java names. API_CONTRACTS.md supplies full authentication, timeout, failure and request examples. Owned operation IDs in OpenAPI must remain stable.

## 7. Database and migrations
restoration_db predictions and idempotency. V1__initial.sql includes queue and owner history indexes and success/failure checks. Runtime restoration_app, migration restoration_migrator. Claim oldest eligible job by SELECT FOR UPDATE SKIP LOCKED; increment attempt and assign fresh lease token in same transaction. Commit output IDs only with matching token/status. No foreign keys to image_db.
Detailed column types/constraints and retention in ../DATA_ARCHITECTURE.md are normative.

## 8. Dependencies
Reads/stores images through image-service; calls AI catalog and infer through internal OpenAPI. Comparison reads owned completed prediction snapshots. Public request only validates metadata/catalog within 5s; worker owns longer inference.

## 9. Authentication/authorization
Spring Security stateless filter validates workspace bearer token using constant-time comparison of digest; maps to configured owner UUID. Internal filter validates service credential separately and accepts X-Owner-ID only on its allowlisted routes. Invalid credentials 401; denied service scope 403; foreign resource 404. Do not trust forwarded public owner headers. Disable cookie session and CSRF for bearer-only APIs, configure CORS solely at gateway. Private Actuator health endpoints expose no secrets.

## 10. Validation/error handling
imageId UUID must be owned SOURCE and available. ModelId dncnn/unet plus exact advertised modelVersion; checkpoint hash and preprocessing must match registry. Reject unavailable models with 503 before accepting a job. Max 20 nonterminal jobs/workspace and 100 globally, enforced transactionally using a database advisory transaction lock for admission. AI missing/mismatched response fields, dimensions, nonfinite timing or hash changes fail INVALID_INFERENCE_RESPONSE; do not publish partial results.
ControllerAdvice maps stable Problem codes. 400 malformed JSON/UUID; 422 semantic constraint; 409 idempotency/state conflict; 404 absent/foreign; 503 dependency unavailable; 504 synchronous deadline. Persist background failures in the resource rather than converting a status GET into a failing HTTP request.

## 11. Observability
JSON stdout: time, level, service, correlationId, operation, resourceId, durationMs, status, failureCode. Propagate correlation through worker and clients. Never log tokens, images/base64, SQL parameter dumps or local filesystem paths. Counters for accepted/rejected/failed calls, duration histograms, dependency timeouts; queue services expose depth/oldest age/retries/lease recovery. Private Actuator health/liveness/readiness and metrics; structured stdout is aggregated via Compose logs in MVP.

## 12. Configuration
RESTORATION_DB_URL; RESTORATION_DB_USER; RESTORATION_DB_PASSWORD_FILE; IMAGE_BASE_URL=http://image-service:8081; AI_BASE_URL=http://ai-inference:8000; WORKER_CONCURRENCY=1; JOB_DEADLINE_SECONDS=180; LEASE_SECONDS=90; HEARTBEAT_SECONDS=15; MAX_ATTEMPTS=2; AI_READ_TIMEOUT_SECONDS=65.
Common: SERVER_PORT; WORKSPACE_OWNER_ID; WORKSPACE_TOKEN_SHA256_FILE; caller-specific SERVICE_TOKEN_FILES; LOG_LEVEL=INFO; SPRING_JPA_OPEN_IN_VIEW=false. Secrets are files mounted read-only, not committed environment values. Fail startup for missing credentials and invalid directories/URLs. Exact pins in DEPENDENCIES.md.

## 13. Unit/integration tests
Unit: every state transition, deadline, clock/lease checks, retry classification, catalog selection. Controller: 202/404/422/503, status failures and pagination. PostgreSQL integration: concurrent idempotency, admission caps, SKIP LOCKED claims, worker death after AI/output write/before final commit, stale lease cannot finalize. HTTP integration: AI timeout, 429, 503, corrupted output, changed model hash and image outage. Contract tests validate infer request/response and Image DTO.
Test real PostgreSQL semantics using Testcontainers, not H2. Use deterministic Clock and temporary storage. Migrations run against both empty and upgrade fixtures.

## 14. Contract tests
Validate all owned request/response/error examples against canonical OpenAPI. Verify provider behavior including malformed inputs and binary media types. HTTP consumers run against strict stubs validating request schemas. Run full cross-service tests after independent provider tests. Contract drift blocks merge.

## 15. Docker
Java 21 multi-stage build, nonroot, port 8082 private, no image/checkpoint volume. Suggested 512 MiB/1 CPU. Readiness requires DB and migration validity; dependency failures affect submissions/jobs but should not prevent reading existing history. Liveness excludes downstream services.
Stop accepting new jobs on SIGTERM, finish or abandon safely within 30s grace; fencing and restart recovery remain necessary. Do not add host port mappings for private services.

## 16. Acceptance criteria
A job survives service restart, executes only the selected trained model, publishes both canonical input and restored output IDs, and reports measured metadata. Duplicate submission creates one job. Timeouts become persisted bounded failures; no permanently RUNNING jobs. Lost-lease duplicate computation cannot create conflicting successful metadata.

## 17. Definition of Done
All owned operations, migration constraints, authorization tests, contract tests and recovery tests pass; no secrets in repo/logs; local README lists exact commands/config; container runs nonroot and reports health; actual test output attached to completion report; shared changes reviewed by coordinator. Mocks cannot satisfy final real-integration acceptance.

## 18. Independent development
Use a strict HTTP fake serving Image/Model/Infer fixtures, including success, unavailable and timeout scripts. Mock outputs must be marked test-only; local mock profile cannot be used to claim real denoising. Testcontainers supplies durable queue behavior. Final integration replaces fake AI with approved checkpoints.
Read AGENTS.md and global documents first. Intended commands once implemented: `./mvnw verify`, `./mvnw spring-boot:run` with service-local dev configuration. On Windows use mvnw.cmd. Complete report lists files, API operations, tests actually run, blockers and deviations.
