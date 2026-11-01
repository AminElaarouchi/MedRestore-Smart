# Development workflow

## Stage gates

M0 current: architecture, boundaries and contracts sufficiently specified for review. A new implementation instruction starts coding; current work deliberately creates no app scaffolding. At kickoff agents state module scope, required fixtures and any contract ambiguity.

M1: implement owned interfaces behind strict mocks, migrations and component tests. Integrate image service first, then restoration/AI contracts, comparison metric contract, Flutter flow. Establish Compose and CI early, not after coding everything.

M2: freeze dataset and train real DnCNN/U-Net, retain checkpoints/manifests and report actual validation/test results. Connect approved CPU inference artifacts. M3: integrate all services, fault/restart/idempotency tests, metrics equivalence. M4: Android E2E, secondary Web smoke, genuine report/curves, architecture demo and limitations review.

## Branch/contract workflow

Use feature/image-..., feature/restoration-..., feature/comparison-..., feature/ml-..., feature/flutter-..., chore/infrastructure-... branches. Assign disjoint files for concurrent agents. Coordinator owns shared docs/contracts. Contract change proposal states problem, old/new payload, consumers, migration and compatibility impact; merge contract/fixtures before provider and client changes. No agent silently renames imageId/restorationId/observationId or changes units/statuses. Use ADR for storage/auth/protocol/preprocessing changes.

PR includes concrete behavior, files/API operations, tests actually executed and results, config/migration notes, dependencies, integration instructions, limitations and required review. A service is independently complete only when its mocks and contract tests are documented; system complete additionally requires real dependencies and real models. Agents report blockers without fabricating successful tests or changing the shared contract to bypass them.

## Integration handoff checklist

- Canonical OpenAPI and all involved DTO fixtures agree.
- Ownership and token scope negatives pass.
- Environment names/ports/timeouts match DevOps document.
- Restart and duplicate request semantics verified where durable work exists.
- Model manifest/config and online/offline pixel/metric versions match.
- No patient data, secrets, datasets or checkpoints committed.
- Actual commands/results captured and unresolved deviations called out.

Future implementation commands are specified per module; README must not advertise them as currently runnable until corresponding artifacts exist. Release notes distinguish pending work from verified capabilities.
