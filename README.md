# MedRestore Smart — architecture baseline 1.0

This repository currently contains **specifications and contracts only**. No application, trained checkpoint, benchmark result, or running deployment is claimed. Prepared 27 October 2026 from the project request and the two supplied assignment images; the request takes precedence over attachment text.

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
