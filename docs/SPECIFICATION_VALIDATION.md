# Specification validation record

Scope: architecture documents and OpenAPI contracts only. Final command results are recorded below after validation. No application, model training, Docker startup or device integration is claimed by these checks.

Validator: OpenAPI-spec-validator0.7.2 and OpenAPI-schema-validator0.6.3 installed in a temporary authoring directory, not in application dependencies. Run `python tools/validate_specifications.py` after installing these tools. Publisher metadata can be refreshed with `python tools/check_dependencies.py`; it requires HTTPS network access.

## Verification status

Final command: `python tools/validate_specifications.py` — exit0, 2026-10-27.

| Check | Actual result |
|---|---|
| Internal OpenAPI schema, operation IDs, local references | PASS, 11 operations |
| Public OpenAPI schema, operation IDs, local references | PASS, 10 operations |
| JSON media examples | PASS, 339 examples |
| Schema-level examples and standalone state fixtures | PASS, including 4 standalone fixtures |
| No-reference/failed fixture invariants | PASS |
| Markdown local links and balanced code fences | PASS, 25 local links |
| Required diagram inventory | PASS, 10 Mermaid blocks |
| Python package interpreter constraints | PASS, 14 packages allow Python3.12.10 |
| Direct selected-package version constraints | PASS, 15 cross-package constraints |
| Package metadata | 14 PyPI and 4 pub.dev version records retrieved; no selected Python version yanked |

The validator emits a non-failing jsonschema RefResolver deprecation warning. It does not affect these results; migrate the authoring helper when upgrading the validator stack. Dependency checks only cover selected direct packages and their constraints on each other. Missing transitive packages are deliberately not represented as a successful full environment solve.

## Manual contract review

Reviewed public route ownership, private byte flow, polling terminal states, source versus model-resolution semantics, reference-free metrics, exact checkpoint binding, database isolation, bounded retries, derived image idempotency and agent ownership against the ten diagrams. Corrected the unverified Dart patch claim, added 403/405 error envelopes and correlation/auth/retry headers, and made derived output slot names fit their documented bounds. All numeric fixture timings are explicitly synthetic.

## Limits

Mermaid blocks are counted and their flows reviewed against the contracts; diagrams have not been browser-rendered. Package publisher constraints are checked, not full transitive resolution, vulnerability scans or runtime ABI compatibility. Flutter archive JSON retrieval returned404; exact bundled Dart patch must be recorded from the pinned SDK during implementation. Container image pulls/digests and Android generated build-tool versions remain explicit implementation gates. None of these pending runtime checks is reported as a passed test.
