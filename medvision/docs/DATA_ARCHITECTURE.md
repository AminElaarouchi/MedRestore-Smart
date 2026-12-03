# Data architecture

## Physical and logical storage

One PostgreSQL 17 instance, databases `image_db`, `restoration_db`, `comparison_db`. For each database create an owner/migration role and a separate runtime role limited to DML/sequences in its own schema. Revoke PUBLIC CONNECT and CREATE; explicitly grant required access. No cross-database extensions or shared credentials. Runtime URLs must name the owned database. UUID references across services are application-level references only.

Only image-service mounts `/var/lib/medrestore/images`. Keys are server-generated `ownerUUID/imageUUID.png`; resolve and verify containment before access, never concatenate a submitted filename. All public content is a sanitized PNG; original uploaded bytes are discarded after successful sanitation. Metadata preserves original format, dimensions, channel count, byte size and upload hash. Do not store EXIF, filenames, embedded comments, or patient identifiers.

## Schema definitions

All PKs UUID; time columns timestamptz; sizes bigint; strings constrained as specified. UUIDs and timestamps are generated server-side. Include optimistic version bigint for mutable job/image rows. All owner/time history indexes order `(owner_id, created_at DESC, id DESC)`.

### image_db

`images`: id PK, owner_id UUID NOT NULL, kind varchar(32) [SOURCE, MODEL_INPUT, RESTORED, REFERENCE, ERROR_MAP], status varchar(16) [STAGING, AVAILABLE, DELETING, DELETED], source_image_id UUID nullable (local FK), producer_type varchar(16) nullable, producer_id UUID nullable, producer_slot varchar(80) nullable, content_sha256 char(64), upload_sha256 char(64) nullable, storage_key varchar(256) UNIQUE, source_mime varchar(32), source_bytes bigint, stored_bytes bigint, width int, height int, channels smallint, preprocessing_version varchar(64) nullable, created_at, expires_at, deleted_at nullable, version. Positive dimension/byte checks, canonical image kinds enforce width=height=64/channels=1. UNIQUE(owner_id,producer_type,producer_id,producer_slot) for derived writes. Different bytes for the same slot return 409, not overwrite.

`idempotency`: owner_id UUID, operation varchar(64), key UUID, request_hash char(64), resource_id UUID, created_at, expires_at; composite PK(owner_id,operation,key). Upload hash includes bytes and normalized fields. Reservation and STAGING record in one transaction.

### restoration_db

`predictions`: id PK, owner_id, image_id UUID, model_id varchar(16) [dncnn,unet], model_version varchar(64), checkpoint_sha256 char(64), preprocessing_version varchar(64), status varchar(16), canonical_input_image_id UUID nullable, restored_image_id UUID nullable, inference_ms double precision nullable, processing_ms double precision nullable, queued_at, started_at nullable, completed_at nullable, deadline_at, attempt_count smallint DEFAULT 0, lease_token UUID nullable, lease_until nullable, next_attempt_at, failure_code varchar(64) nullable, failure_message varchar(256) nullable, version. CHECK timing>=0; success requires both image IDs, version/hash and times; failure requires code. Index(status,next_attempt_at,queued_at). Max attempts 2.

`idempotency`: same key shape, operation predictions:create. Request hash uses canonical JSON; exact modelVersion is included.

### comparison_db

`observations`: id PK, owner_id, input_image_id UUID, canonical_input_image_id UUID, reference_image_id UUID nullable, canonical_reference_image_id UUID nullable, alignment_asserted boolean, status varchar(16), metrics_status varchar(40) [PENDING,AVAILABLE,UNAVAILABLE_NO_REFERENCE,FAILED], metric_config_version varchar(64), noisy_mse double nullable, noisy_psnr_db double nullable, noisy_psnr_infinite boolean nullable, noisy_ssim double nullable, noisy_error_map_image_id UUID nullable, created_at, started_at nullable, completed_at nullable, deadline_at, attempt_count, lease_token nullable, lease_until nullable, next_attempt_at, failure_code nullable, failure_message nullable, version. Missing reference requires null metric columns and no maps. No NaN/Infinity in numeric columns.

`observation_items`: id UUID PK, observation_id UUID local FK ON DELETE CASCADE, restoration_id UUID, model_id, model_version, checkpoint_sha256, restored_image_id UUID, mse double nullable, psnr_db double nullable, psnr_infinite boolean nullable, ssim double nullable, error_map_image_id UUID nullable, inference_ms double. UNIQUE(observation_id,restoration_id). Snapshot model/latency values for durable history; never query another DB for display.

`idempotency`: same shape, operation comparisons:create. Sort restoration IDs before hashing because request order is not semantically significant; display ordering dncnn then unet.

## Migrations and transactions

Each service V1__initial.sql creates owned tables/checks/indexes and V2__worker_indexes.sql (queue services) adds measured operational indexes if needed. Do not invent an empty V2 to satisfy naming. `flyway_schema_history` is owned locally. Run migrations with migration credentials before starting runtime; validate checksums at startup. No automatic destructive migration. Test empty database and upgrade from prior released schema with PostgreSQL Testcontainers.

Use short transactions for idempotency reservation, claiming, lease extension, finalization. Atomic uniqueness handles two identical requests. An existing key with different hash gives 409; same key returns the same resource (201 import or 202 job), even if complete. Keep keys 24h; clients retry ambiguous responses within that interval. Content hashes identify stored bytes, not proof of alignment.

## Consistency, retention and recovery

Jobs time out after 180s. Worker lease=90s, heartbeat every 15s; database clock decides expiry. Renew only if lease token still matches. Old workers cannot finalize. At most two attempts; expired second attempt becomes FAILED. AI is stateless and may compute twice; output storage uses unique producer slots: input/restored for a restoration, reference/noisy-error/<restorationUUID>-error for a comparison. Producer IDs bind immutable preprocessing and checkpoint metadata. The final commit is conditional on current lease token.

Default experiment retention=30 days after creation. Retention removes observations first, predictions second, images last with a 24h grace after metadata expiry and no active jobs for that owner. A daily image-service reaper consults owning services through their internal reference-check endpoints before deleting an AVAILABLE image; any timeout means keep it. STAGING temp/orphan files older than 24h are reconciled against image rows before removal. DELETED rows are tombstones for 7 days; reads return 410 for owned tombstones, 404 for foreign resources. Historical result retrieval can return `RESULT_EXPIRED` rather than a broken image silently.

Manual per-resource deletion is deferred in baseline 1.0 to avoid an underspecified distributed cascade. Operator workspace erasure procedure: stop ingress and queue workers, back up only if explicitly required, delete owner's observations then predictions then image records/files, purge keys/logs as policy requires, verify, restart. Ordinary retention is enabled and documented; images cannot be deleted while referenced by live retained records.

Backup PostgreSQL and image volume at a quiescent point; checkpoint bundles are immutable separately backed artifacts. Restore to an isolated environment, verify image hashes and reference existence, rerun migrations, then enable ingress. Never claim a database-only backup recovers image content.
