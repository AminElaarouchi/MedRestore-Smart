# Dependency baseline and compatibility evidence

Checked 2026-10-27. These are exact reproducibility choices, not assertions that they are the newest releases or free of vulnerabilities. Major ecosystem combinations were checked against publisher documentation and direct PyPI/pub.dev metadata; raw evidence is in [dependency-evidence.json](dependency-evidence.json). No application dependencies were installed or complete application builds run in this architecture phase. Full resolver lockfiles, container digests and security scans are implementation gates.

## Java and infrastructure

| Component | Pin/ownership | Compatibility evidence |
|---|---|---|
| Java | 21; local verified installation 21.0.11+10 | Boot3.5 supports Java21; use same Java21 build/runtime |
| Spring Boot BOM/parent | 3.5.16 for all three services | [Boot3.5 requirements](https://docs.spring.io/spring-boot/3.5/system-requirements.html) |
| Springdoc WebMVC | 2.10.0 | [Springdoc2 compatibility](https://springdoc.org/v2/): Boot3.5 ↔ Springdoc2.8–2.10 |
| Spring Web/Validation/JPA/Security/Actuator, PostgreSQL driver, Flyway core/PostgreSQL module, JUnit/Mockito | Exact transitive versions managed by Boot3.5.16 BOM; do not override independently | Commit effective POM/dependency tree at implementation gate |
| Maven wrapper | 3.9.11 | Above Boot's minimum Maven3.6.3; pin wrapper distribution checksum |
| PostgreSQL container | postgres:17.6-bookworm baseline tag | Same server version in Compose and migration tests; verify registry digest before implementation |
| Nginx container | nginx:1.28.0-alpine baseline tag | Plain HTTP reverse proxy, no Spring Cloud compatibility coupling; verify digest |
| Python base | Python3.12, initial image python:3.12.10-slim-bookworm | All selected direct Python requirements permit3.12; freeze tested digest and patched runtime before release |
| Testcontainers | Use Boot-managed version, PostgreSQL module | Pin resolved BOM dependency tree in implementation |

Container tags above are proposed exact starting tags; they were not pulled in this phase. Agent6 must verify availability, pin immutable digests and update vulnerable patch releases before release. A digest must not be invented. Database/storage compatibility must be smoke-tested with the actual JAR/image builds.

## Python direct pins

| Purpose | Exact versions |
|---|---|
| Neural runtime | torch2.9.1; torchvision0.24.1 |
| Serving | fastapi0.118.0; uvicorn0.37.0; pydantic2.11.9 |
| Numerical/image | numpy2.2.6; Pillow11.3.0; scikit-image0.25.2; scipy1.15.3 |
| Training dataset/plots | medmnist3.0.2; matplotlib3.10.6 |
| Tests/lint | pytest8.4.2; httpx0.28.1; ruff0.13.2 |

Checked direct constraints: torchvision0.24.1 requires torch2.9.1; scikit-image0.25.2 requires NumPy>=1.24, SciPy>=1.11.4 and Pillow>=10.1; SciPy1.15.3 accepts NumPy>=1.23.5,<2.5. FastAPI0.118.0 accepts the selected Pydantic2.11.9 and requires Starlette>=0.40,<0.49. All listed packages allow Python3.12 and selected versions were not yanked. [Official torch/vision pairing and CPU wheel instructions](https://pytorch.org/get-started/previous-versions/).

Install CPU torch/vision from the explicit PyTorch CPU index and lock its wheel hashes; PyPI's Linux torch package can pull CUDA libraries, so it is not interchangeable with the CPU lock. Optional CUDA lock must use the official matched pair/index and document driver requirements. Do not combine CPU and CUDA lockfiles. Training-only MedMNIST/matplotlib and their dependencies should not inflate the online serving image.

During implementation resolve all transitives (including Starlette, pydantic-core, pandas, scikit-learn, tqdm and fire pulled by MedMNIST), pin and hash them in requirements-cpu.lock/requirements-cuda.lock. Run pip check and CPU import/inference smoke. This phase verifies published direct compatibility, not ABI/runtime compatibility or a complete transitive solver result. No segmentation_models.pytorch dependency is needed because U-Net is deliberately custom and small.

## Flutter direct pins

| Component | Pin | Verified publisher constraint |
|---|---|---|
| Flutter | 3.35.7 stable | [Official release changelog](https://github.com/flutter/flutter/blob/master/CHANGELOG.md), Dart3.9 family in [release archive](https://docs.flutter.dev/release/archive-whats-new) |
| Dart | Use the SDK bundled with Flutter3.35.7; do not install separately | Record exact patch from flutter --version at implementation |
| flutter_riverpod | 2.6.1 | Dart>=2.17,<4; Flutter>=3.0 |
| dio | 5.9.0 | Dart>=2.18,<4 |
| go_router | 16.2.4 | Dart^3.7; Flutter>=3.29 |
| file_picker | 10.3.3 | Dart>=3.4,<4; Flutter>=3.22 |
| flutter_test/integration_test | Bundled SDK packages | Use same pinned Flutter SDK |

Constraints are compatible with Flutter3.35/Dart3.9. Exact package pages/metadata URLs are preserved in dependency-evidence.json. The automated Flutter archive JSON request returned404 in this environment, so an exact Dart patch is not claimed as independently verified. Commit pubspec.lock after pub get on the pinned SDK, then test Android/Web plugins and generated AGP/Gradle/Kotlin configuration; do not independently guess their versions. If Play Store distribution becomes required, reassess target SDK policy and update the pinned toolchain before that release.

## Verification tool

`tools/check_dependencies.py` fetches publisher metadata only and records constraints; it does not alter or install application dependencies. `tools/validate_specifications.py` validates the document/contracts pack. OpenAPI-spec-validator0.7.2 is a temporary authoring validation dependency, not an application runtime dependency.
