# Requirements and traceability

MUST is release blocking. SHOULD may be deferred only with a documented reason.

| ID | Requirement | Specification | Acceptance evidence |
|---|---|---|---|
| F01 | MUST validate/upload/store bounded images | IMAGE_SERVICE | MIME/content/dimension/decode adversarial tests |
| F02 | MUST select exact available model version | RESTORATION_SERVICE, AI_ML | Two catalog entries backed by approved checkpoints |
| F03 | MUST execute trained DnCNN and U-Net | ML_EXPERIMENT_PROTOCOL | Checkpoint loading and real inference integration |
| F04 | MUST show uploaded, canonical noisy, restored and optional clean views | FLUTTER | Widget and device E2E |
| F05 | MUST compute reference metrics only with aligned reference | COMPARISON_SERVICE | Null/missing-reference and exact-pixel tests |
| F06 | MUST show absolute-error maps with common scale | ML_EXPERIMENT_PROTOCOL | Golden map/legend tests |
| F07 | MUST persist restoration/comparison histories | DATA_ARCHITECTURE | Restart and pagination tests |
| F08 | MUST compare two models on the identical input | API_CONTRACTS | Reject mixed input/preprocessing requests |
| F09 | MUST train/evaluate separately from serving | AI_ML | No training routes or dataset mount online |
| F10 | MUST reproduce partitions/noise/config/checkpoints | ML_EXPERIMENT_PROTOCOL | Manifest hash rerun |
| F11 | MUST provide all four assignment API paths | Public OpenAPI | Provider/Flutter contract tests |
| N01 | MUST isolate database/storage ownership | ARCHITECTURE | Role permission negative tests |
| N02 | MUST use one public API endpoint | GATEWAY | Internal path rejection/network scan |
| N03 | MUST authenticate and scope resources | SECURITY_RELIABILITY | Invalid token/other-owner 404 tests |
| N04 | MUST recover jobs without duplicate records | RESTORATION_SERVICE | Lease crash and idempotency races |
| N05 | MUST deploy locally with Docker Compose | DEVOPS | Clean-volume and restart smoke tests |
| N06 | MUST support Android; SHOULD demonstrate Web | FLUTTER | Android integration test/Web smoke |
| N07 | MUST avoid clinical and reconstruction claims | PROJECT_OVERVIEW | UI/model-card/report wording review |
| N08 | MUST expose meaningful health/logging | DEVOPS | Missing checkpoint/database fault tests |
| N09 | MUST pin dependencies and validate contracts | DEPENDENCIES | Locks, scan and CI evidence |
| N10 | MUST supply ten coherent Mermaid diagrams | ARCHITECTURE | Diagram count and protocol review |

No quantitative denoising improvement is a precondition stated as fact. Targets for local responsiveness are engineering budgets, not measured performance: metadata acceptance within 5 seconds, upload within 30 seconds, CPU forward pass timeout 60 seconds, total job deadline 180 seconds. Record actual timings on named hardware before declaring performance acceptance.
