# Technical standards

## Contract and naming

OpenAPI 3.0.3 JSON is canonical (JSON is a valid OpenAPI serialization); public and private surfaces are separate files in one contracts directory. DTO properties camelCase, Java classes PascalCase, Python functions snake_case, database snake_case, routes plural nouns except required assignment paths. UUIDs use canonical lowercase strings; dates are RFC3339 UTC. Byte counts are integer bytes, durations milliseconds, intensities [0,1]. Reject unknown request fields; clients tolerate unknown response fields but fail visibly on unknown states rather than assuming success.

All resources belong to ownerId resolved by authentication, never a public request body. Public schemas omit ownerId and storage paths. IDs are opaque, not authorization. Request/response DTOs are distinct from persistence entities. A generated DTO package is acceptable per consumer; a common runtime/domain library across services is not.

## Java

Each service is an independent Maven wrapper project under backend. Base package `org.medrestore.<image|restoration|comparison>`. Subpackages `api`, `api.dto`, `application`, `domain`, `infrastructure.persistence`, `infrastructure.client`, `config`. Dependencies point API → application → domain; infrastructure implements ports. Records for DTOs, constructor injection, Bean Validation, explicit mappings, immutable domain inputs, Clock injection. JPA lazy loading is not exposed; open-in-view=false; ddl-auto=validate. Flyway migrations are append-only. No database transactions held during HTTP calls or file decoding.

Use Spring Web MVC, Validation, Data JPA, Security, Actuator; PostgreSQL and Flyway PostgreSQL module. Springdoc provides development documentation, but checked-in contracts control the interface. Centralized ControllerAdvice renders Problem objects; redact exception text. Structured SLF4J JSON logs. No Lombok dependency required. Maven verify includes unit and Testcontainers integration tests. Adopt formatter and compiler warnings consistently when builds are introduced.

## Python

Python 3.12, typed functions, Pydantic v2 strict request validation, Ruff formatting/lint, pytest. `ai/medrestore_ml` owns architecture/preprocessing/metric primitives shared only within the AI component, preventing training/serving drift. FastAPI routes adapt requests to that package; no training side effects during import. CPU is mandatory; CUDA optional. Never unpickle untrusted checkpoints; allowlisted artifact paths, state_dict only and weights_only loading. Every inference uses eval and inference_mode.

## Flutter

Feature-owned domain/application/data/presentation layers. Domain has no Flutter, Dio or JSON imports. Repository interfaces are injected with Riverpod overrides. Immutable DTOs use explicit tested fromJson/toJson (no generator required for the MVP); contract fixtures validate serialization. Do not pass raw response maps to widgets. lints/analyze, unit, widget, integration tests are mandatory. Core cannot depend on features. Features depend on shared interfaces, not each other's data implementations.

## Builds and change control

UTF-8/LF files, UTC in persisted data, user locale for display. Exact direct pins and committed transitive locks; no floating Docker latest. Secrets via runtime files, examples contain placeholders only. Reproducible manifests include git revision and dependency locks. Contract changes must update examples, provider tests, client mappings and ADR if semantics change. Additive optional fields may increment minor version; removals or semantic changes require a new major API contract and migration plan.
