# Synthetic contract fixtures

These JSON files document wire behavior, not experimental results. Zero timing values are schema fixtures, not measured latency. The identity-image observation uses the mathematical case of identical pixels (MSE0, SSIM1, infinite PSNR); it is not evidence of model quality. IDs and hashes are illustrative and do not resolve to a running service.

- prediction-succeeded.json: complete prediction retrieval.
- prediction-failed.json: a persisted inference timeout returned by a successful status GET.
- observation-no-reference.json: successful visual-only comparison, with no metric/map fields.
- observation-identical-synthetic-images.json: full metric response for an analytical identity fixture.

Every JSON public/internal operation also includes examples inside OpenAPI. Internal image examples use a valid synthetic black64×64 PNG; do not treat it as a trained network output. Multipart requests and binary responses are specified through schemas and the import/content examples in docs/API_CONTRACTS.md.
