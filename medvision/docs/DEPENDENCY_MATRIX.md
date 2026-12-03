# Dependency and delivery matrix

| Owner | Inputs needed | Can start with | Publishes | Integration partners |
|---|---|---|---|---|
| Agent0 Architecture | User scope/assignment | Current baseline | Contracts, ADRs, fixture policy | All |
| Agent1 Image | Image/derived contracts | Local files + Testcontainers | Image metadata/bytes/storage | 2,3,6 |
| Agent2 Restoration | Image and AI contracts | Strict HTTP mocks | Durable predictions/model catalog | 1,3,4,5,6 |
| Agent3 Comparison | Prediction/image/metrics contracts | Strict HTTP mocks + metric fixtures | Observations/history | 1,2,4,5,6 |
| Agent4 AI/ML | Dataset/protocol/internal contract | Synthetic tensors and official benchmark | Real manifests/checkpoints/infer/metrics | 0,2,3,6 |
| Agent5 Flutter | Public OpenAPI/design system | Provider overrides/mock HTTP | Android/Web interface/tests | 0,1,2,3,6 |
| Agent6 DevOps | Ports/health/build/run interfaces | Minimal contract mock containers | Compose/CI/E2E | All |

Parallel implementation is possible after contract baseline review: Image, AI/ML, Flutter and DevOps can start independently; Restoration and Comparison use contract fakes. Critical path for final scientific demonstration is dataset freeze → both training runs → artifact approval → real inference → same-input comparison → Android E2E. Mocks do not remove the training dependency.

No service may import another service's entities/repositories or use its DB credentials. Runtime call graph is documented in ARCHITECTURE; training and inference share only the internal AI package. Contract DTO generation is per-consumer and cannot become a common business library.
