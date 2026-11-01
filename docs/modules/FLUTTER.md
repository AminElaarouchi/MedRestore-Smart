# Flutter frontend specification — Agent 5

## Platforms and architecture

Android is release-blocking, minSdk 24, compile/target SDK 35 for the pinned SDK baseline; validate the generated Android toolchain during implementation. Use Flutter 3.35.7 and its bundled Dart 3.9 SDK (record the exact patch from the pinned SDK). Secondary target: Flutter Web on current Chromium for the local demo. Desktop is structurally supported by platform adapters but not a tested release target. Android runs on the host device/emulator, not in Compose. No inference/training code, internal service URLs or checkpoint access exists in the client.

Riverpod 2.6.1 supplies state and dependency injection; use Provider for repositories and autoDispose AsyncNotifier/family controllers for resources. go_router owns declarative routes and nested navigation; Dio owns HTTP, cancellation, headers and byte downloads. Domain/application layers are plain Dart. Explicit DTO fromJson/toJson functions are validated against OpenAPI fixtures; no generator dependency is necessary. Never rely on implicit numeric casts: JSON metric numbers map through num.toDouble().

```text
flutter_app/lib/
  main.dart
  app/{app.dart,router.dart,theme/{colors,spacing,typography}.dart}
  core/{config,network,errors,storage,widgets,utils}
  features/
    session/{domain,application,data,presentation}
    image_import/{domain,application,data,presentation}
    restoration/{domain,application,data,presentation}
    comparison/{domain,application,data,presentation}
    history/{domain,application,data,presentation}
    model_info/{domain,application,data,presentation}
    settings/{domain,application,data,presentation}
  shared/{domain,widgets}
```

## Domain and data boundaries

Domain models: ImageAsset, ModelDescriptor, RestorationJob, RestorationStatus, Observation, ComparisonItem, MetricSet, MetricConfiguration, PageCursor, AppFailure. DTOs match Image, Model, Prediction, Observation, Problem and Page schemas exactly. Repositories: ImageRepository(import,get,getContent), RestorationRepository(listModels,submit,get,list), ComparisonRepository(create,get,list). Adapters own DTO mapping; controller use cases own orchestration and polling. Controllers never issue raw Dio requests. Cross-feature references are IDs and shared domain value objects, not imports of another feature's concrete repository.

Session token is entered or provisioned out of band at runtime and retained only in memory in baseline 1.0; app restart requires entry again. No hardcoded token or persistent plaintext preference. A future secure-storage/OIDC change requires a separate ADR. Unit tests inject a session provider. Environment contains only API base origin, environment label and diagnostics flag; credentials are never compile-time dart defines.

Dio: connectTimeout=5s, receive=10s for JSON, upload/send and content receive=30s; disable request-body/auth logging. Interceptors attach bearer/correlation; use the original idempotency key for uncertain retries. Map 400/422 to field validation, 401 to session-required, 404 to unavailable resource, 409 to conflict with refresh action, 410 to expired, 413/415 to import explanation, 429 to retry countdown, 502/503/504 to dependency/connection state, and unknown errors to generic message plus correlation ID. Unknown server enum yields an explicit unsupported-response state, never SUCCEEDED.

## Design system and responsive behavior

One Material 3 ColorScheme.fromSeed with seed teal #006B64, neutral surfaces, accessible contrast, light/dark variants. Theme tokens: spacing 4/8/12/16/24/32; radius 12; controls min48dp, body16sp, titles24sp. Status uses text and icon as well as color. A persistent “Educational use — not for diagnosis” footer appears on result/model screens. No clinical accuracy badges.

Below 600 logical px use bottom NavigationBar (Home, History, Models, Settings), one column and stacked comparisons. 600–1023 use NavigationRail and two equal image columns when room permits. >=1024 use rail, max content width1200 and side metadata panel. At 200% text scale controls wrap without clipping; image viewport remains bounded. Screen reader labels identify source/model/version/view type. Keyboard focus order follows visual order and all actions have tooltips. Respect reduced animations. Charts have accessible numeric tables; no color-only legends.

Reusable widgets: AppScaffold, EducationalNotice, AsyncStatePanel, ImageViewport, ImageMetadataCard, ModelCard, StatusChip, JobStatusPanel, MetricCard, FixedScaleLegend, ComparisonViewport, RetryPanel, EmptyHistory, CorrelationDetails. Local preview is explicitly “selected file”; uploaded preview is sanitized content; canonical preview is “64×64 grayscale model input”. “Original” must never imply clean reference where none exists.

## Screens and acceptance matrix

Every screen supports loading skeleton, empty, data and failure states through AsyncStatePanel; retain previously loaded content during refresh with a visible refresh failure. Error panels carry one meaningful retry action and correlation ID, never stack traces.

| Screen / route | Purpose and layout | Interaction / transitions | API and validation | Acceptance |
|---|---|---|---|---|
| Home `/` | Welcome, educational notice, import CTA, recent jobs list | Import → picker; job tile → detail; session absent → credential panel | GET predictions?limit=5; no call before session configured | Empty account useful; refresh failure preserves cached list |
| Import `/import` | File picker, local preview, size/type hints, optional reference picker | idle→selected→uploading→uploaded/error; cancel only stops client transfer; retry uses same key if outcome unknown | POST data/import separately for source and reference; client checks file <=5 MiB and extension, server authoritative | Invalid file produces actionable message; double tap does not duplicate import |
| Preview `/images/:imageId` | Sanitized image, dimensions/format/expiry, model transform warning | View source; continue to model selection; reference alignment assertion | GET images/id and content; UUID route validation; reference dimensions must match | No inference starts without explicit submission; source and reference labels distinct |
| Model selection `/images/:imageId/restore` | Two model cards, version, training dataset/sigmas, availability, selected source | choose available model → submit → progress; unavailable disabled with reason | GET models; POST predictions with exact modelVersion and new action key | No automatic fallback/version substitution; repeat click uses same action key |
| Progress `/predictions/:id` | State text, indeterminate spinner, elapsed time, history link | QUEUED→RUNNING→SUCCEEDED navigates result; FAILED→retry button opens new submission; exit stops polling | GET predictions/id with bounded polling rules | No fictional percentage; app background/dispose stops timers; resume recovers |
| Result `/predictions/:id/result` | Source/canonical/restored switch, model metadata and measured timings | zoom, inspect model, restore with other model, select for comparison | GET prediction and image content paths; only SUCCEEDED displays restored output | Missing image/expired output gives clear state; no zero metrics placeholders |
| Side-by-side `/compare?first=id&second=id` | Equal-sized synchronized canonical input/DnCNN/U-Net viewports; optional reference selector | choose one/two compatible jobs; assert alignment; create observation | GET predictions; POST comparisons; reject mixed source locally and server-side | Two outputs must share same canonical input; narrow screen stacks while preserving zoom |
| Metrics/maps `/observations/:id` | Metric cards/table, noisy baseline, fixed-scale maps, reference preview | poll then show; toggle model/map; show config details | GET observations/id and image content; no reference → unavailable message with images only | Infinity displays ∞ with explanation; null never renders as 0; common map legend [0,1] |
| History `/history` | Restorations/Comparisons tabs, paginated cards, status and date | load more; refresh resets cursor; open resource | GET predictions or observations, limit/cursor | Stable order, no duplicate IDs; empty and offline states distinct |
| Model/experiment info `/models` and `/models/:modelId/:version` | Architecture, manifest version/hash, input shape, parameter count, dataset, sigmas, model card | select exact version; expand methodology | GET models; route resolves exact version; unknown version shows unavailable | Report only catalog facts; no invented score chart; clearly label out-of-distribution uploads |
| Settings `/settings` | Environment, API origin read-only build value, session token entry, theme, about | enter/change token, clear session, clear memory cache | No token verification endpoint; protected GET models verifies session | No secret appears in logs/screen after save; clear purges bytes and controllers |
| Error/retry (shared, router error screen) | Human message and action; route errors use scaffold | retry operation; return home; reenter token | Stable Problem mapping and invalid UUID handling | Retry cannot accidentally duplicate POST or restart successful jobs |

## Images, comparison and memory

Pick files through a platform adapter using file_picker; use byte streams where supported, reject size before loading full bytes. Local decode preview uses cacheWidth<=1024 and bounded memory; server content is fetched via authenticated Dio as bytes and displayed with Image.memory, so Web does not need bearer tokens in image URLs. Do not put tokens in query strings or use unauthenticated Image.network. CORS allows Authorization and the explicit headers.

Memory LRU limit 32 MiB for byte content, Flutter decoded cache max64 MiB/50 entries; evict on session clear and resource disposal. Do not persist image disk cache by default. Source and three canonical images should not accumulate full-resolution copies. Use cancellation tokens on disposed routes. Content retrieval uses Cache-Control: private, no-store; only the in-memory session cache is allowed, keyed owner/image/hash.

ComparisonViewport uses one normalized transform model shared across panes; Flutter InteractiveViewer adapters synchronize pan/scale without feedback loops. Pan normalized coordinates, zoom1..8, reset button; nearest-neighbor display option for pixel inspection, default smooth view clearly indicated. Side-by-side/slider compare only canonical 64×64 images; source native resolution is a separately labelled view. A fixed grayscale error map legend maps zero black to one white; optional palette must preserve same scale. Reference-free maps are absent.

## Environment and tests

Development Android emulator API_BASE_URL=http://10.0.2.2:8080; host browser=http://localhost:8080; physical devices require an explicit LAN bind/TLS development configuration, not a hardcoded alternate production URL. Web build reads nonsecret base URL at build time or a same-origin config file. Android cleartext allowance exists only in debug manifest; release requires HTTPS. Repository URLs never name image-service or ai-inference.

Unit tests: DTO fixtures, Problem mapping, enum handling, repository cancellation, page cursor append/de-duplication, idempotency retention, polling with fake clock, infinity/no-reference formatting. Widget tests: all rows of screen matrix in loading/empty/success/error, 200% text and compact/wide widths, semantic labels, zoom synchronization, disabled unavailable models. Integration: import both pair images, DnCNN job, U-Net job on same input, compare, maps, history, restart/resume, expired images, offline and 401. Inject HTTP adapters and provider overrides; mock data is visibly test-only.

Definition of Done: analyze, tests and Android integration pass; secondary Web smoke checks CORS/binary auth; no controller timer after disposal; no direct AI call; all screens follow same theme and states; actual test/device evidence recorded. Intended commands once implemented: flutter pub get, flutter analyze, flutter test, flutter test integration_test, flutter build apk, flutter build web. Commit pubspec.lock; package versions in DEPENDENCIES.md.
