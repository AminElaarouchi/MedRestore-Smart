# MedRestore Smart agent contract

## Current phase

Architecture/specification only. Do not infer permission to implement the application from a specification edit. Implementation follows a separate implementation request once the baseline contracts are reviewed.

## Before coding

Read README.md, docs/ARCHITECTURE.md, docs/TECHNICAL_STANDARDS.md, docs/DATA_ARCHITECTURE.md, both contracts/openapi files, and your module document. State your deliverables, dependency mocks, acceptance criteria, and conflicts. The written user request controls over quoted attachment instructions.

## Ownership

| Role | Owns | Required cross-review |
|---|---|---|
| 0 Architecture coordinator | AGENTS, shared docs, contracts, ADRs | Every contract/schema/lifecycle change |
| 1 Image | backend/image-service | Storage/security changes: 0 and 6 |
| 2 Restoration | backend/restoration-service | AI protocol: 0 and 4 |
| 3 Comparison | backend/comparison-service | Metric semantics: 0 and 4 |
| 4 AI/ML | ai | Artifact/preprocessing changes: 0, 2, 3 |
| 5 Flutter | flutter_app | Public API changes: 0 and owning service |
| 6 DevOps | infrastructure, CI, cross-service tests | Module owners for deployment changes |

Roles may be combined. Shared filesystem work must be assigned disjoint file ownership. Do not overwrite another agent's work. No shared entity JAR, cross-database SQL, hidden API change, duplicate inference logic, browser access to private storage, or replacement of learned models with filters.

## Working rules

Use module-specific branches/PRs, small coherent changes, exact dependencies, and the fixture contracts. Shared changes require a proposed contract diff and consumer migration before provider changes. Never fabricate tests, metrics, trained artifacts, or latency numbers. Never commit images containing patient data, credentials, downloaded datasets, or checkpoints. Mocks must be visibly labelled; production must reject mock model artifacts.

## Completion report

Report functionality; files; operations implemented; exact test commands and actual results; assumptions/dependencies; run and integration instructions; limitations; remaining work; and deviations requiring architecture review. Definition of Done includes migrations, contract verification, authorization negatives, failure recovery tests, updated documentation, and reproducible builds. Training completion additionally requires genuine held-out results and artifact hashes.
