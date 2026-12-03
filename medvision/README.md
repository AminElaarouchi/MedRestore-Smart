# MedRestore Smart — architecture baseline 1.0

**Scope correction:** The user's project is subject3.6 **MedRestore Smart: image restoration/denoising**, using **MedMNIST, DnCNN-lite and U-Net-lite**, evaluated with **PSNR, SSIM and MSE**. The user's latest explicit correction controls the project scope.

The Kvasir-SEG segmentation experiments in [research/medvision](../research/medvision/README.md) were developed for the wrong subject and do **not** fulfil this project's experimental requirements. Their Dice/IoU scores, segmentation checkpoints, notebook and article must not be presented as MedRestore results. Preserve them only as a record of the scope error; renaming them cannot turn them into denoising experiments.

This directory contains **MedRestore specifications and contracts**; application and deployment remain unimplemented. In the inspected workspace, the existing executed ML notebook and trained artifacts concern segmentation. A compliant MedRestore training/evaluation notebook, genuine DnCNN/U-Net denoising checkpoints and PSNR/SSIM/MSE report still need to be produced. The correct denoising protocol is defined in [docs/ML_EXPERIMENT_PROTOCOL.md](docs/ML_EXPERIMENT_PROTOCOL.md).

MedRestore Smart is an educational 2D image denoising platform using supervised DnCNN and U-Net, Spring Boot microservices, FastAPI/PyTorch, and Flutter. It does not provide diagnosis, clinical validation, or physical MRI reconstruction.

## Read in this order

1. [Project scope](docs/PROJECT_OVERVIEW.md) and [requirements](docs/REQUIREMENTS.md).
2. [Architecture and ten diagrams](docs/ARCHITECTURE.md).
3. [API integration rules](docs/API_CONTRACTS.md), [public OpenAPI](contracts/openapi/public.openapi.json), and [internal OpenAPI](contracts/openapi/internal.openapi.json).
4. [Data ownership](docs/DATA_ARCHITECTURE.md), [security and reliability](docs/SECURITY_RELIABILITY.md), and [technical standards](docs/TECHNICAL_STANDARDS.md).
5. [ML protocol](docs/ML_EXPERIMENT_PROTOCOL.md) and [Flutter specification](docs/modules/FLUTTER.md).
6. [Agent instructions](AGENTS.md), [dependency matrix](docs/DEPENDENCY_MATRIX.md), and [development workflow](docs/DEVELOPMENT_WORKFLOW.md).

## Independent implementation specifications

- [Image service](docs/modules/IMAGE_SERVICE.md)
- [Restoration service](docs/modules/RESTORATION_SERVICE.md)
- [Comparison service](docs/modules/COMPARISON_SERVICE.md)
- [AI inference and training](docs/modules/AI_ML.md)
- [Gateway](docs/modules/GATEWAY.md)
- [DevOps and deployment](docs/modules/DEVOPS.md)
- [Testing and acceptance](docs/TESTING_STRATEGY.md)
- [Dependency versions and evidence](docs/DEPENDENCIES.md)
- [Architecture decisions](docs/decisions/ADR-001-BASELINE.md)
- [Specification validation](docs/SPECIFICATION_VALIDATION.md)

## Intended implementation tree

```text
AGENTS.md, README.md
docs/{modules,decisions}
contracts/{openapi,examples,fixtures}
backend/{image-service,restoration-service,comparison-service}
ai/{medrestore_ml,training,evaluation,inference,tests,checkpoints}
flutter_app/{lib/{app,core,features,shared},test,integration_test}
infrastructure/{gateway,docker,postgres,compose.yaml}
tests/{contract,integration,e2e}
.github/workflows
```

The gateway is Nginx configuration, not a fourth Java application. Application directories and executable deployment files are to be created in the implementation phase. Commands in specifications describe the intended implementation interface, not commands that work in this specification-only repository.
