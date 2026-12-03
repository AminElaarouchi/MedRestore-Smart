# Project overview

## Product

An Android-first Flutter application imports an educational image, chooses a trained denoising network, starts a durable asynchronous restoration, displays source/model-input/restored views, and compares two restorations. A clean reference is optional. Without one, the platform shows images and latency but no PSNR, SSIM, MSE, or reference error maps.

The benchmark is PneumoniaMNIST from MedMNIST+ at 64×64. The app accepts bounded 2D grayscale/RGB PNG/JPEG files and explicitly displays that inference converts them to 64×64 grayscale. Imported reference and noisy source must have matching original dimensions and asserted alignment. Arbitrary uploads are outside the training distribution; no medical benefit is inferred.

## Decisions fixed for baseline 1.0

- Java 21, Spring Boot 3.5 family with one exact BOM across all services.
- Nginx reverse proxy as the single public API entry point; no Spring Cloud dependency.
- Three databases in one PostgreSQL instance for local use, three runtime roles and migration roles; ownership is strict.
- Image-service alone mounts the image volume. AI receives bounded image bytes and returns bounded image bytes; no user-supplied URLs or shared file paths.
- PostgreSQL-backed work queues in restoration and comparison; polling, no message broker.
- Comparison owns metric policy and history; a pure internal FastAPI metric endpoint executes the same Python metric implementation as offline evaluation.
- Flutter uses Riverpod, Dio, go_router, Material 3. Android required; Web is a secondary local demo profile, desktop deferred.
- Local authenticated single-workspace demo, a runtime provisioned bearer token, no user signup. Multi-user OIDC is a future ADR, not a claimed feature.
- Train both networks from scratch; no segmentation dependency or pretrained encoder is necessary for the small grayscale U-Net.

## Release boundaries

M0: contracts and architecture. M1: mocked services and Flutter flow. M2: trained artifacts and real inference. M3: full comparison, restart recovery and Compose integration. M4: verified Android demo, secondary Web smoke test, report and presentation. M1 may not be presented as a trained denoising system.

## Deliverables at application completion

Three Java services, Python training/evaluation/inference modules, Android build, optional Web build, Compose deployment, API documents, migrations, test evidence, DnCNN and U-Net checkpoints and model cards, learning curves, same-input comparison notebook/report, reproducibility manifest, and short architecture/demo presentation. The current deliverable is only M0.
