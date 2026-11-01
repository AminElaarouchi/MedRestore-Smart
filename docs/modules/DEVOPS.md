# Docker Compose, CI and integration — Agent 6

## Intended Compose topology

This is a deployment specification, not a runnable compose.yaml. Create executable infrastructure only in the implementation phase. Use Docker Engine24+ and Compose v2.24+; pin the actual tested versions in build evidence. Linux containers on Docker Desktop/WSL2 for Windows. Expected baseline machine: 4 CPU cores, 8 GiB RAM available to Docker and 5 GiB free disk excluding training data/artifacts. These are planning budgets to measure, not tested minimums.

| Container | Private port / published port | Mounts | Health / dependency | Resource budget |
|---|---|---|---|---|
| gateway | 80 / 127.0.0.1:8080 | config/error templates, optional Web assets RO; bounded temp | nginx config/process; start after Java started | 0.5CPU/128MiB |
| image-service | 8081 / none | images RW, secret files RO, tmpfs | DB/migrations/storage | 1CPU/512MiB |
| restoration-service | 8082 / none | secrets RO, tmpfs | DB/migrations | 1CPU/512MiB |
| comparison-service | 8083 / none | secrets RO, tmpfs | DB/migrations | 1CPU/512MiB |
| ai-inference | 8000 / none | approved checkpoints RO, secrets RO, tmpfs | both model manifests loaded/warmed | 2CPU/2GiB |
| postgres | 5432 / none | pgdata RW, init role/database SQL RO, secrets RO | pg_isready plus DB grants smoke | 1CPU/1GiB |
| migrate-image/restoration/comparison | no port; one-shot | secrets RO | postgres healthy; Flyway then exit0 | transient |
| flutter-web-build (profile web-build) | none; one-shot | source RO, build output volume RW, package cache | pinned Flutter SDK build | transient |

Networks: `edge` for gateway; `service_net` for gateway/Java/AI; `data_net` internal=true for Java/Postgres. AI is not on data_net; Postgres not on service_net/edge. Only gateway publishes. Runtime service_net may be internal=true where outbound access is unnecessary; build/download actions happen separately. Tokens still enforce internal authorization. Gateway must recover DNS/upstream connection changes after service recreation; test or reload config on deployment.

Named volumes: pgdata, images, optional web-assets. Checkpoints use an operator-controlled read-only bind at a documented absolute host directory. Never give AI the image volume. File permissions: image uid owns images; AI reads models; runtime database roles cannot create schema. Secrets supplied as Compose secret files. Nonroot, read_only root, no-new-privileges, cap_drop ALL where image permits, tmpfs /tmp with explicit size, resource limits and log rotation. Postgres uses its supported uid/volume permissions, not forced generic application uid.

## Startup, shutdown and profiles

1. Provision local random credentials and three databases/roles (init script only on empty pgdata; migrations remain repeatable).
2. Build/pull pinned images and verify approved checkpoint directory/manifests separately. A mock profile may run contract development but must say MOCK in UI/catalog and cannot pass real ML acceptance.
3. Start Postgres, wait healthy, run three migration jobs. Java depends on successful migration completion; DB runtime credentials differ from migrator credentials.
4. Start AI and Java services; image/restoration/comparison readiness does not require all downstream dependencies, allowing history during AI failure.
5. Start gateway; run smoke through localhost:8080, including model catalog and both readiness checks. Startup ordering is not a substitute for runtime retries.
6. For Android, launch emulator and Flutter on host with API_BASE_URL=http://10.0.2.2:8080. For Web, build static assets then mount them into gateway and use same origin. No Flutter daemon is required in runtime Compose.

Graceful stop: block new writes, stop queue claims, finish safe short work or release lease, SIGTERM grace30s; long inference may be interrupted and recovered. `docker compose down` retains volumes; `down -v` destroys data and is never an ordinary upgrade instruction. Operator must explicitly choose reset. Missing checkpoint should leave AI unready and return model unavailable, not load a filter/random weights.

## Configuration inventory

Service documents enumerate module variables. Infrastructure adds API_BIND_ADDRESS=127.0.0.1, API_PORT=8080, WEB_ALLOWED_ORIGIN=http://localhost:8080, CHECKPOINT_HOST_DIR, POSTGRES_SUPERUSER_PASSWORD_FILE for bootstrap only, separate DB password files, and caller token files. Use .env.example with no real values. Nonsecret base URLs refer to Compose service names. Health ports private; no database debug exposure by default. TLS certificate/key paths and external origin only in an explicitly enabled shared deployment profile.

## CI/CD design

PR jobs in GitHub Actions (implementation phase):

1. Contract/document gate: OpenAPI validation, unresolved refs/duplicate operation IDs, breaking-change diff against main, fixtures and Mermaid/link consistency. Agent0 approves semantic changes.
2. Java matrix for three services: Maven wrapper verify, Testcontainers PostgreSQL migration/repository tests, packaged JAR and nonroot Docker build. No shared service classpath.
3. Python: dependency lock install, Ruff, pytest shape/preprocess/metrics/contracts/worker recovery. CPU test artifact fixture allowed here; full trained-bundle smoke in separate integration job.
4. Flutter: pinned SDK, pub get locked, analyze, unit/widget tests, Android debug build; emulator integration job. Web build/smoke secondary.
5. Integration: Compose build/up with fixture secrets and approved real artifacts from controlled artifact storage, exercise full API flow and restart faults, collect sanitized logs and reports, always tear down temporary environment.
6. Security: secret scan, Java/Python/Dart dependency audit where tooling supports it, container scan, SBOM. Pin action commit SHAs during implementation, record release tags for readability.

On version tag: rerun gates, build immutable images tagged git SHA, attach digest/SBOM/test evidence and model artifact hashes. Publish artifacts only to configured authorized registry. Local deploy uses exact image digests. Production deployment is outside scope. Promotion never retrains silently; training runs are explicit separate GPU/CPU jobs with dataset provenance and resource budget.

## Integration runbook and rollback

Intended commands after implementation: `docker compose -f infrastructure/compose.yaml config`, `build`, `up -d`, `ps`, `logs --since 10m`, then `pytest tests/integration` and `pytest tests/e2e`. Check API POST import, both model jobs and comparison; no fake scores. For AI failure inspect manifest/hash and readiness, restore previous immutable model bundle and restart. For schema failure stop rollout, preserve database, repair forward or restore tested backup; never auto-run a destructive Flyway repair. For storage loss mark reads unavailable, restore matching DB/files from backup and verify hashes.

DoD: clean-volume startup, persistent-volume restart, unavailable model/database/image storage, route isolation, secrets exclusion, nonroot operation, graceful shutdown and restore drill all have actual recorded outcomes. Add executable Compose/Dockerfiles/workflows and module run commands only during implementation.
