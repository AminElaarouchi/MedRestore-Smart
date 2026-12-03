# image-service — standalone implementation specification

## 1. Identity
Service ID: image-service. Owner: Agent 1. Contract baseline 1.0.0.

## 2. Scope and exclusions
Own upload validation, sanitized/derived image persistence, metadata, authorized byte retrieval and retention. Excludes denoising, metric calculation and restoration lifecycle.

## 3. Internal architecture
ImageController → ImportImage / GetImage application use cases → ImageRepository and BlobStore ports. Infrastructure supplies JpaImageRepository, LocalPngBlobStore and Java ImageIO validation adapter. DerivedImageController is internal-only. StorageReconciler handles STAGING/DELETING; RetentionReaper queries both job services before deletion.

## 4. Java package/folder structure
```text
backend/image-service/
  pom.xml, mvnw, mvnw.cmd, .mvn/wrapper/
  src/main/java/org/medrestore/image/
    api/{controllers,dto}
    application/{usecase,port}
    domain/
    infrastructure/{persistence,client}
    config/
  src/main/resources/{application.yaml,db/migration}
  src/test/java/org/medrestore/image/
  Dockerfile, README.md
```
DTOs never expose JPA entities. Domain does not import HTTP clients. File-storage adapter belongs only to image-service.

## 5. Entities and DTOs
ImageAsset, ImageKind, ImageStatus, StorageKey, ImageDimensions; DTOs Image and DerivedRequest. Persistence fields are specified in DATA_ARCHITECTURE.md. Public image metadata exposes contentPath; never expose StorageKey. Source bytes are sanitized to PNG, preserving accepted L/RGB sample values.

## 6. REST contract
POST /api/data/import; GET /api/images/{id}; GET /api/images/{id}/content; internal metadata/content and POST /internal/v1/images/derived. Required headers, exact schemas, codes and examples are in the two canonical OpenAPI documents and API_CONTRACTS.md. Import returns 201 only after content is AVAILABLE. Internal generated image writes use owner/producer/slot as natural idempotency key.
See ../../contracts/openapi from repository root; do not infer schemas from Java names. API_CONTRACTS.md supplies full authentication, timeout, failure and request examples. Owned operation IDs in OpenAPI must remain stable.

## 7. Database and migrations
image_db images and idempotency tables. V1__initial.sql creates checks, unique producer slot and owner/time indexes. Flyway runs with image_migrator; runtime image_app has no DDL or access to other databases. A STAGING reservation and idempotency row commit together, then write temporary file, fsync where supported, rename atomically on the same volume, and mark AVAILABLE. Failed writes stay invisible and are reconciled.
Detailed column types/constraints and retention in ../DATA_ARCHITECTURE.md are normative.

## 8. Dependencies
No synchronous dependency on AI or restoration during normal upload/retrieval. Retention alone calls internal restoration/comparison reference checks. On reference-check timeout, retain the image.

## 9. Authentication/authorization
Spring Security stateless filter validates workspace bearer token using constant-time comparison of digest; maps to configured owner UUID. Internal filter validates service credential separately and accepts X-Owner-ID only on its allowlisted routes. Invalid credentials 401; denied service scope 403; foreign resource 404. Do not trust forwarded public owner headers. Disable cookie session and CSRF for bearer-only APIs, configure CORS solely at gateway. Private Actuator health endpoints expose no secrets.

## 10. Validation/error handling
Exactly one upload part; <=5 MiB transmitted bytes, dimensions each 64..2048, <=4,194,304 decoded pixels, 8-bit L/RGB only, PNG/JPEG signatures and supplied MIME must agree. Inspect header before allocation, enforce decode time <=5s in bounded worker pool, then fully decode and reject truncation/corruption. Reject PNG animation, alpha/palette, multiframe JPEG/MPO, CMYK, 16-bit, EXIF orientation other than 1 and nonstandard embedded color profiles; stripping metadata is not sufficient to fix rotated images. Re-encode to PNG <=16 MiB, strip metadata. Sanitize before serving; source upload hash and stored hash are separate. Reject dimensions before creating raster and bound concurrent decoders to 2. Derived images must decode to exactly 64×64 L PNG, <=24 KiB; reject wrong kind/caller and differing bytes for an existing slot.
ControllerAdvice maps stable Problem codes. 400 malformed JSON/UUID; 422 semantic constraint; 409 idempotency/state conflict; 404 absent/foreign; 503 dependency unavailable; 504 synchronous deadline. Persist background failures in the resource rather than converting a status GET into a failing HTTP request.

## 11. Observability
JSON stdout: time, level, service, correlationId, operation, resourceId, durationMs, status, failureCode. Propagate correlation through worker and clients. Never log tokens, images/base64, SQL parameter dumps or local filesystem paths. Counters for accepted/rejected/failed calls, duration histograms, dependency timeouts; queue services expose depth/oldest age/retries/lease recovery. Private Actuator health/liveness/readiness and metrics; structured stdout is aggregated via Compose logs in MVP.

## 12. Configuration
IMAGE_DB_URL; IMAGE_DB_USER; IMAGE_DB_PASSWORD_FILE; IMAGE_STORAGE_ROOT=/var/lib/medrestore/images; UPLOAD_MAX_BYTES=5242880; STORED_MAX_BYTES=16777216; MAX_PIXELS=4194304; DECODE_THREADS=2; RETENTION_DAYS=30; RESTORATION_BASE_URL; COMPARISON_BASE_URL.
Common: SERVER_PORT; WORKSPACE_OWNER_ID; WORKSPACE_TOKEN_SHA256_FILE; caller-specific SERVICE_TOKEN_FILES; LOG_LEVEL=INFO; SPRING_JPA_OPEN_IN_VIEW=false. Secrets are files mounted read-only, not committed environment values. Fail startup for missing credentials and invalid directories/URLs. Exact pins in DEPENDENCIES.md.

## 13. Unit/integration tests
Unit: dimension/mode/signature checks, path containment, hashing, idempotency. MVC: multipart errors, 401, foreign owner 404, 410 tombstones, PNG headers. PostgreSQL/volume integration: interrupted rename/commit, restart reconciliation, duplicate import race, derived slot retry/conflict. Adversarial fixtures: compressed oversized header, corrupt/truncated PNG/JPEG, spoofed MIME, alpha, animated PNG, EXIF rotation, traversal filename and extra multipart parts. Reference reaper must retain on downstream failure.
Test real PostgreSQL semantics using Testcontainers, not H2. Use deterministic Clock and temporary storage. Migrations run against both empty and upgrade fixtures.

## 14. Contract tests
Validate all owned request/response/error examples against canonical OpenAPI. Verify provider behavior including malformed inputs and binary media types. HTTP consumers run against strict stubs validating request schemas. Run full cross-service tests after independent provider tests. Contract drift blocks merge.

## 15. Docker
Java 21 multi-stage JAR build, nonroot uid 10001, port 8081 private, writable image volume and bounded /tmp, read-only root filesystem. Suggested limit 512 MiB and 1 CPU. Readiness checks DB and storage write/read probe; liveness checks process only.
Stop accepting new jobs on SIGTERM, finish or abandon safely within 30s grace; fencing and restart recovery remain necessary. Do not add host port mappings for private services.

## 16. Acceptance criteria
Valid benchmark PNG returns a retrievable sanitized image and stable metadata; source 64×64 L pixels are unchanged. Invalid images never become AVAILABLE. Identical upload retry yields same ID, foreign-owner reads never reveal existence, and interrupted writes are recoverable.

## 17. Definition of Done
All owned operations, migration constraints, authorization tests, contract tests and recovery tests pass; no secrets in repo/logs; local README lists exact commands/config; container runs nonroot and reports health; actual test output attached to completion report; shared changes reviewed by coordinator. Mocks cannot satisfy final real-integration acceptance.

## 18. Independent development
Use checked-in valid/invalid PNG fixtures and temporary directories, PostgreSQL Testcontainers. Stub only reference-check HTTP dependencies with referenced true/false/timeout; image persistence itself must be real in integration tests.
Read AGENTS.md and global documents first. Intended commands once implemented: `./mvnw verify`, `./mvnw spring-boot:run` with service-local dev configuration. On Windows use mvnw.cmd. Complete report lists files, API operations, tests actually run, blockers and deviations.
