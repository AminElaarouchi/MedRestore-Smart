# ADR-001 — Local educational architecture baseline

Date: 2026-10-27. Status: proposed implementation baseline, complete for review; not a claim of user sign-off or deployed software.

## Decisions and rationale

1. Nginx single entry point: routing/body limits/CORS suffice at this scale. Spring Cloud Gateway adds a runtime/dependency family without a concrete need. Java services still own auth/business validation.
2. Three PostgreSQL databases in one container: preserves service data ownership with modest local overhead. Sharing tables would couple modules; three server instances provide little MVP benefit.
3. Private local file volume owned by image-service: avoids object-storage operations for bounded local educational use. Only IDs/bytes cross service boundaries; an object adapter can replace storage later without public API changes.
4. Durable database queues and polling: survive restart without Kafka/Redis. Lease fencing, admission limits and idempotent output writes are required complexity; in-memory background futures cannot provide the required durability.
5. Comparison owns policy/history, Python executes metrics: avoids Java/Python numerical divergence. AI metric route is internal and pure, training remains offline. It creates an availability dependency documented by failure semantics.
6. Grayscale64 native benchmark and explicit upload transformation: bounded inference cost and identical metric resolution. Original dimensions retained; resize/conversion is transparent to users. Higher resolution/clinical modality support requires new model/preprocessing versions.
7. Lightweight custom U-Net: easier exact reproducibility and no unnecessary segmentation/pretrained dependency. DnCNN residual model follows the original pattern at reduced size.
8. Riverpod/Dio/go_router with feature layers: single state/HTTP/navigation strategy and independently mockable repositories. Android required, Web optional demo, desktop deferred.
9. Local bearer workspace identity: a bounded educational deployment without an extra identity-provider service. It is not multi-user production security. Network sharing requires a new identity/TLS decision.
10. Immutable version/hash artifacts and quantized exported-image metrics: users and offline evaluation compare the same bytes. More precise float-output metrics may be added under a separate clearly labelled metric variant.

## Consequences

No Kafka, Kubernetes, Redis, service mesh or distributed transactions. No direct database/storage access from Flutter or AI. CPU is the reproducibility baseline. Explicit server job recovery and storage reconciliation are mandatory. Benchmarks remain educational and require genuine experiments; no architecture decision can establish clinical validity.

Revisit triggers: multiple concurrent users or replicas, queue overload on measured workloads, larger/16-bit/DICOM images, object storage requirement, real patient information, deployment outside loopback, or durable centralized telemetry. Each requires a scoped ADR and contract/security impact review.
