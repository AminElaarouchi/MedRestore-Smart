# Security and reliability

## Authentication scope

Baseline is a local single-user educational workspace with authenticated access, not an account-management product. Operator generates >=32 random bytes encoded as a bearer token out of band, provisions its SHA-256 and WORKSPACE_OWNER_ID to each Java service, and enters the token in Flutter at runtime. Constant-time digest comparison; no tokens in URLs, source, logs, committed .env or screenshots. Store only digest in server configuration; token is held in client memory. Authentication failures return 401 and WWW-Authenticate Bearer. Ownership filters apply to all IDs and lists even with one current owner, permitting isolated owner fixtures and a future identity migration.

Internal service credentials are distinct random tokens per caller, mounted as secret files, mapped to explicit route/action scopes. Receivers validate token, then honor X-Owner-ID only for authenticated scoped callers. A compromised trusted orchestrator remains a threat in this local design; private networking alone is not authorization. Gateway strips identity headers and blocks all private paths. Before shared or production deployment: OIDC authorization-code+PKCE, issuer/audience validation, per-user ownership, TLS, service identity rotation and audit review require an ADR. Do not claim these are implemented by the local token scheme.

## Upload/storage threats

Validate MIME/signature/full decode, dimensions before allocation, 5 MiB upload, 4M pixels, 8-bit L/RGB modes, bounded decoder threads/time and 16 MiB sanitized PNG. Reject animated/multiframe, unsupported color/orientation, decompression bombs and malformed files. Re-encode strips metadata and embedded non-image payloads. Image-service is sole filesystem owner. Random UUID keys and normalized containment defeat traversal; external names are discarded. Atomic writes and SHA-256 metadata support integrity. No direct static volume hosting or presigned public links. All image bytes require the same authentication as metadata.

Model checkpoint files come only from locally approved exports; allowlist filenames and verify manifest SHA-256 before weights_only loading. Reject uploaded checkpoint/path/URL parameters. Model directory read-only online. No runtime model download and no arbitrary deserialization of externally supplied Python objects.

## Timeout and retry table

| Boundary | Budget | Retry rule |
|---|---|---|
| Public metadata request | 5s | GET up to 3 transient client retries |
| Public upload/content | 30s | Upload only with same idempotency key after ambiguity |
| Internal metadata | connect1s/read2s | At most 1 retry within request/job deadline |
| Internal image transfer/write | connect2s/read10s | Reads once; derived writes repeat by producer slot |
| AI forward/process | 60s / caller read65s | At most 2 total job attempts for transient faults |
| AI metrics | 15s / caller read20s | Same bounded job policy |
| Durable job | 180s from acceptance | Deadline terminal failure, never perpetual retry |
| Worker lease | 90s, heartbeat15s | Fenced takeover once; max attempts2 |

Worker backoff for transient failures is 2s then terminal after second failed attempt; jitter<=1s. On AI_BUSY, release/requeue after Retry-After and keep the original deadline; busy deferrals do not increment compute attempt but are bounded by 180s. A claim provisionally increments attempt_count before dispatch. A definitive AI_BUSY response means computation did not start: a fenced transaction requeues and decrements that provisional count. Network ambiguity counts as an attempt; do not decrement on timeout. Outages and queue capacity produce clear states, not synchronous 60-second Flutter requests. No application-level cancellation in baseline; stopping polling is not cancellation.

## Health and observability

Java private `/actuator/health/liveness` checks process; `/actuator/health/readiness` checks owned DB/migrations and image storage where relevant. Dependency failure should not make history APIs unavailable. AI liveness checks process, readiness checks warmed default approved models and compute worker state. Health is unauthenticated only on private network and returns no secret/config dump. Docker healthcheck intervals10s, timeout3s, retries5, startup grace60s (AI120s). Docker unhealthy does not automatically restart a hung process; watchdog/reaper and operator runbook are separate obligations.

JSON stdout with correlationId, service, jobId/resourceId, operation, durationMs and stable error code; no filenames, image content, bearer headers, patient metadata or raw stack traces to clients. Compose log driver local, max-size10m/max-file3 per container; `docker compose logs` aggregates across services for local troubleshooting. This is local centralized access, not durable centralized log storage. If durable logs become a requirement, add a collector under a new ADR; do not silently deploy Loki/ELK. Private Actuator counters and timings provide local metrics; traces may propagate W3C traceparent in a future opt-in change.

## Secrets, dependencies and recovery

Untracked local secret files mounted read-only; .env.example contains names and placeholders. Rotate workspace token by restarting services and reentering client token; invalidate old digest. Internal token rotation requires receiver overlap window then caller restart and removal of old token. Never publish .env with credentials. Scan dependencies and container images, create SBOM, prohibit critical exploitable findings at release; pin patched versions as a reviewed unit, not a floating latest tag. Dependency pins are reproducibility baselines, not guarantees of current security.

Flyway migration locks/checksum validation; separate migration credentials from runtime. Backup/restore and retention follow DATA_ARCHITECTURE.md. Default30-day retention plus safe reference checks; logs expire by size/rotation. No real patient uploads without authorization and privacy safeguards; initial experiments use benchmark and synthetic fixtures. Limitations must appear in UI/model cards/report: improved metrics do not prove clinical detail preservation or diagnostic effectiveness.
