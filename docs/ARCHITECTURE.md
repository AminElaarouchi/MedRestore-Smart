# Architecture baseline 1.0

## Boundaries and execution model

Nginx exposes `/api` and optional Flutter Web assets. It passes the bearer token unchanged and strips internal identity headers. The three Java applications validate authentication independently. Internal APIs require a different service credential plus a scoped owner header; they are never routed publicly. Files pass over private HTTP, never by arbitrary URLs. Only image-service reads/writes image storage. AI owns read-only approved checkpoints; it has no database.

Restoration and comparison each persist a job before returning 202. Their worker loops claim rows in their own database with `FOR UPDATE SKIP LOCKED`, then release the transaction before network operations. State is `QUEUED → RUNNING → SUCCEEDED | FAILED`; a lost lease may requeue once. Results become visible only after every required image has been stored and the winning lease commits. No distributed transaction is assumed. Idempotent derived image writes and lease fencing handle duplicate work.

Comparison accepts one or two succeeded restoration IDs, all for the same input and preprocessing version, and an optional aligned reference. Missing reference produces a successful visual-only observation with `metricsStatus=UNAVAILABLE_NO_REFERENCE`. Metrics computation is delegated to FastAPI's pure metric endpoint so training and online evaluation use one numerical implementation. Comparison remains the owner of validation, orchestration and history.

## 1. System context

```mermaid
flowchart LR
    Student[Student / researcher] --> Flutter[Flutter Android or Web]
    Flutter --> Platform[MedRestore Smart public API]
    Platform --> Images[Educational image storage]
    MedMNIST[MedMNIST official data] --> Training[Offline training and evaluation]
    Training --> Artifacts[Approved neural-network artifacts]
    Artifacts --> Platform
```

The student interacts through Flutter. MedMNIST is an offline benchmark source, not a runtime clinical service. Approved artifacts connect experimentation to serving.

## 2. Global microservices

```mermaid
flowchart TB
    F[Flutter] --> G[Nginx :8080]
    G --> I[image-service :8081]
    G --> R[restoration-service :8082]
    G --> C[comparison-service :8083]
    R --> I
    C --> I
    C --> R
    R --> A[ai-inference :8000]
    C --> A
    I --> IDB[(image_db)]
    R --> RDB[(restoration_db)]
    C --> CDB[(comparison_db)]
    I --> V[(Private image volume)]
    A --> M[(Read-only checkpoints)]
```

Arrows denote allowed calls/mounts. AI does not fetch images itself. Restoration sends source bytes to AI, then stores returned bytes through image-service. Comparison fetches necessary images and sends them to the metric endpoint.

## 3. Flutter-to-backend communication

```mermaid
flowchart LR
    W[Material 3 widgets] --> N[Riverpod controllers]
    N --> P[Domain repositories]
    P --> D[Dio and DTO adapters]
    D --> G[Public Nginx endpoint]
    G --> S[Java API owners]
    S --> G
    G --> D
    D --> N
```

Repositories turn wire DTOs/Problems into domain models and failures. Widgets cannot call internal URLs. Binary retrieval also goes through the public authenticated endpoint.

## 4. Image upload sequence

```mermaid
sequenceDiagram
    participant F as Flutter
    participant G as Nginx
    participant I as image-service
    participant V as Image volume
    participant D as image_db
    F->>G: POST /api/data/import (multipart, token, idempotency key)
    G->>I: Bounded upload
    I->>I: Authenticate; inspect header; decode; sanitize
    I->>D: Reserve owner/key and STAGING image
    I->>V: Write temporary PNG; atomic rename
    I->>D: Mark AVAILABLE with hash and metadata
    I-->>G: 201 Image + Location
    G-->>F: imageId and controlled content path
```

Validation failure creates no available image. A reconciler repairs stale STAGING records and removes abandoned temporary files; file and SQL operations are not represented as atomic together.

## 5. Restoration sequence

```mermaid
sequenceDiagram
    participant F as Flutter
    participant G as Nginx
    participant R as restoration-service
    participant D as restoration_db
    participant I as image-service
    participant A as ai-inference
    F->>G: POST /api/predictions (imageId, modelId, modelVersion)
    G->>R: Authenticated request
    R->>I: Validate owned image metadata
    R->>A: Read exact model catalog
    R->>D: Insert QUEUED with idempotency binding
    R-->>F: 202 restorationId + polling Location (via gateway)
    R->>D: Worker claims lease
    R->>I: Fetch sanitized source bytes
    R->>A: POST /internal/v1/infer (bytes + exact version)
    A-->>R: Canonical noisy and restored PNGs + timings
    R->>I: Idempotent derived writes for both images
    R->>D: Fenced commit SUCCEEDED
    F->>G: GET /api/predictions/{id}
    G->>R: Read status
    R-->>F: SUCCEEDED and image IDs (via gateway)
```

The public request never waits for a forward pass. A timeout produces a persisted failure after bounded retry; it never silently selects another model.

## 6. Model comparison sequence

```mermaid
sequenceDiagram
    participant F as Flutter
    participant C as comparison-service through gateway
    participant R as restoration-service
    participant I as image-service
    participant A as ai-inference
    participant D as comparison_db
    F->>C: POST /api/comparisons (restorationIds, optional reference)
    C->>R: Resolve owned succeeded restorations
    C->>D: Insert QUEUED observation
    C-->>F: 202 observationId
    C->>D: Worker claims lease
    alt Reference provided and alignment asserted
        C->>I: Fetch reference, canonical input, restored outputs
        C->>A: POST /internal/v1/metrics
        A-->>C: Metrics, canonical reference, absolute-error PNGs
        C->>I: Store derived reference/error maps idempotently
        C->>D: Commit SUCCEEDED / AVAILABLE
    else No reference
        C->>D: Commit SUCCEEDED / UNAVAILABLE_NO_REFERENCE
    end
    F->>C: GET /api/observations/{id}
    C-->>F: Observation with image IDs and optional metrics
```

Only aligned references allow metric generation. The one-or-two restoration request is a single observation; model inference must already have succeeded.

## 7. Data ownership

```mermaid
flowchart LR
    I[image-service] --> ID[(image_db: images, idempotency)]
    I --> V[(sanitized and derived PNG files)]
    R[restoration-service] --> RD[(restoration_db: predictions, leases, idempotency)]
    C[comparison-service] --> CD[(comparison_db: observations, items, leases, idempotency)]
    T[Offline training] --> M[(versioned manifests and state_dict)]
    A[ai-inference] -. read only .-> M
```

Cross-service references are UUID values, not foreign keys. Each service checks existence and ownership using APIs. One PostgreSQL container is a local resource compromise, not shared table ownership.

## 8. Training/deployment pipeline

```mermaid
flowchart LR
    D[Official PneumoniaMNIST 64 data] --> S[Freeze official splits and hashes]
    S --> N[Deterministic noisy input pairs]
    N --> T1[Train DnCNN]
    N --> T2[Train U-Net]
    T1 --> V[Select by validation loss]
    T2 --> V
    V --> E[Same held-out inputs / sigmas / metrics]
    E --> Q[Artifact validation and model cards]
    Q --> A[Versioned approved checkpoint bundle]
    A --> I[Read-only inference mount and readiness smoke test]
```

Test data never chooses hyperparameters or checkpoints. An artifact is promoted only after architecture, hash, preprocessing, finite-output, and real-model checks succeed.

## 9. Docker Compose deployment

```mermaid
flowchart TB
    Android[Host Android emulator] --> Port[127.0.0.1:8080 mapped to Nginx]
    Browser[Host browser - optional Flutter Web] --> Port
    subgraph Compose
        Port --> G[Nginx + optional static Web build]
        G --> I[image-service]
        G --> R[restoration-service]
        G --> C[comparison-service]
        R --> A[ai-inference CPU]
        C --> A
        R --> I
        C --> I
        C --> R
        I --> P[(PostgreSQL / three databases)]
        R --> P
        C --> P
        I --> V[(images volume)]
        A --> M[(checkpoints read-only)]
    end
```

Android runs on the host/emulator, not inside a server container. Flutter Web compilation can run in a build container and its static output is served by the same Nginx container. Only Nginx publishes a host port.

## 10. Module dependency graph

```mermaid
flowchart TD
    Contract[Versioned public/internal OpenAPI] --> Image[Image implementation and mocks]
    Contract --> Restore[Restoration implementation and mocks]
    Contract --> Compare[Comparison implementation and mocks]
    Contract --> Flutter[Flutter DTO/repository tests]
    Contract --> AI[FastAPI adapters]
    ML[AI model/preprocessing/metrics package] --> Train[Offline training/evaluation]
    ML --> AI
    Image --> Integration[Compose and integration suite]
    Restore --> Integration
    Compare --> Integration
    AI --> Integration
    Flutter --> E2E[Android/Web E2E]
    Integration --> E2E
    Train --> Artifacts[Approved checkpoint bundle]
    Artifacts --> Integration
```

These are build/integration dependencies, not imports between Java services. Contract mocks unblock parallel implementation; real trained artifacts are required for final E2E acceptance.
