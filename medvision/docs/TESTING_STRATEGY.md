# Testing and release acceptance

## Test layers and ownership

| Layer | Owner | Required checks |
|---|---|---|
| Java unit/controller | Agents1–3 | Validation, use cases, ownership, Problem codes, state machine, cursor and idempotency |
| Java persistence | Agents1–3 | PostgreSQL Testcontainers, migrations, constraints, concurrent claims, transaction boundaries |
| Provider/consumer contracts | Agent0 + owners | Every OpenAPI operation/media type/status; request and response fixtures; unknown field behavior |
| AI/ML unit | Agent4 | Tensor shapes, residual targets, preprocessing bytes, parameter counts, deterministic noise, metric math |
| AI service | Agent4 | Trusted checkpoint loading, CPU outputs, body bounds, worker deadlines/restart, unavailable models |
| Flutter | Agent5 | DTO/repository/controller unit, widget states/semantics/responsiveness, client retry/cancellation |
| Cross-service | Agent6 | Real HTTP, DB and filesystem, queue recovery, dependency failures, no-reference behavior |
| Device E2E | Agent5 +6 | Android user flow and secondary Web authenticated byte retrieval |
| Scientific evaluation | Agent4 | Frozen test images/noise across models, seen/unseen sigma, actual reports and seeds |

## Canonical fixture set

Commit synthetic grayscale PNG64, RGB PNG128, JPEG128 and aligned reference/noisy pairs; invalid MIME, truncated data, alpha, palette, animated PNG, EXIF rotated JPEG, 16-bit PNG, oversized header and boundary sizes. Never commit a decompression bomb that tooling automatically opens; generate bounded hostile headers inside tests. JSON fixtures for queued/running/succeeded/failed jobs, reference-free observations, full metrics, infinite PSNR, all Problem codes and list pagination. Fixture scores must be labelled synthetic, never experiment outcomes.

Analytical metric fixtures: identical arrays yield MSE0/SSIM1/PSNR infinity flag; reference all0 and prediction all1 yields MSE1/PSNR0 with independently checked SSIM using pinned settings. Include a patterned image where SSIM is verified against a committed expected result from the pinned library and a separately reviewed formula or implementation. Encode/decode and quantization round-trip fixtures cover exact ties, clipping and source sanitation. Tests must compare the same exported images used by the UI.

## Mandatory E2E scenario

1. Provision test workspace token and use public gateway only.
2. Import one frozen noisy test PNG and its clean counterpart; inspect returned metadata and authenticated PNG retrieval.
3. Fetch actual model catalog and submit DnCNN exact version with Idempotency-Key.
4. Poll to SUCCEEDED, retrieve canonical input/restored image and verify shape/hash.
5. Submit U-Net on the **same imageId**, poll and retrieve.
6. Create comparison with both restorationIds, referenceImageId and alignmentAsserted=true.
7. Poll observation, verify MSE/PSNR/SSIM/config and three maps (noisy plus two restored) against offline computation on exactly those bytes.
8. Verify both history tabs and re-open resources after service restart.

Repeat without reference: successful visual comparison, metricsStatus UNAVAILABLE_NO_REFERENCE, no metrics/maps. Reject two different inputs, missing alignment, incompatible reference dimensions, two same-model results, unavailable version, invalid files and foreign owner. Simulate AI timeout, process kill after output write, database outage and image storage outage. Assert durable bounded failure or recovery, no duplicate logical job and no stale worker publication.

## Exit criteria and evidence

No failing required tests, unexplained flaky tests, contract drift, fabricated results or unapproved shared changes. CPU real-model integration mandatory; GPU optional. Android scenario mandatory. Test report contains git revision, lockfile hashes, model hashes, hardware/platform, exact commands, pass/fail/skipped counts and logs without secrets. “Not run” is an acceptable honest status during development but does not satisfy final acceptance. Coverage is diagnostic, not a substitute for invariant/race testing. Do not write trivial tests solely to inflate coverage.

Architecture-phase verification is limited to document links, OpenAPI validation, reference/schema consistency and dependency metadata; it does not establish that a future application works. Results of those checks belong in SPECIFICATION_VALIDATION.md.
