"""Validate the architecture pack; never executes or tests application code."""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(tempfile.gettempdir()) / "medrestore-spec-validation"))
from openapi_spec_validator import validate_spec
from openapi_schema_validator import OAS30Validator
from jsonschema import RefResolver
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.utils import canonicalize_name

def walk(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)

def main():
    total_ops = total_examples = 0
    for file in sorted((ROOT / "contracts/openapi").glob("*.json")):
        doc = json.loads(file.read_text(encoding="utf-8"))
        validate_spec(doc)
        resolver = RefResolver.from_schema(doc)
        names = []
        for path, methods in doc["paths"].items():
            for method, operation in methods.items():
                names.append(operation["operationId"])
                if "{id}" in path:
                    assert any(p["name"] == "id" and p["in"] == "path" and p["required"] for p in operation["parameters"])
        assert len(names) == len(set(names))
        for node in walk(doc):
            if "$ref" in node:
                assert node["$ref"].startswith("#/"), "Unexpected external schema reference"
                resolver.resolve(node["$ref"])
            if "schema" in node and "example" in node:
                OAS30Validator(node["schema"], resolver=resolver).validate(node["example"])
                total_examples += 1
        for schema in doc["components"]["schemas"].values():
            if "example" in schema:
                OAS30Validator(schema, resolver=resolver).validate(schema["example"])
        if file.name == "public.openapi.json":
            for fixture in (ROOT / "contracts/examples").glob("*.json"):
                schema_name = "Prediction" if fixture.name.startswith("prediction") else "Observation"
                value = json.loads(fixture.read_text(encoding="utf-8"))
                OAS30Validator(doc["components"]["schemas"][schema_name], resolver=resolver).validate(value)
                if value.get("metricsStatus") == "UNAVAILABLE_NO_REFERENCE":
                    assert "noisyMetrics" not in value and "noisyErrorMapImageId" not in value
                    assert all("metrics" not in item and "errorMapImageId" not in item for item in value["items"])
                if value.get("status") == "FAILED":
                    assert "failure" in value
        total_ops += len(names)
        print(f"PASS {file.name}: {len(names)} operations, schema and local references")
    links = 0
    for file in [ROOT / "README.md", ROOT / "AGENTS.md", *ROOT.glob("docs/**/*.md")]:
        text = file.read_text(encoding="utf-8")
        assert text.count("```") % 2 == 0, f"Unbalanced code fences: {file}"
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if "://" in target or target.startswith("#"):
                continue
            resolved = (file.parent / target.split("#")[0]).resolve()
            assert resolved.exists(), f"Broken local link: {file}: {target}"
            links += 1
    diagrams = (ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8").count("```mermaid")
    assert diagrams == 10
    evidence = json.loads((ROOT / "docs/dependency-evidence.json").read_text())
    packages = {canonicalize_name(k):v for k,v in evidence["python"].items()}
    constraints = 0
    for name, package in packages.items():
        assert not package["yanked"]
        assert SpecifierSet(package["requiresPython"]).contains("3.12.10")
        for dep in package.get("requiresDist") or []:
            requirement = Requirement(dep)
            if requirement.marker and not requirement.marker.evaluate({"extra":""}):
                continue
            target = packages.get(canonicalize_name(requirement.name))
            if target:
                assert requirement.specifier.contains(target["version"]), (name, dep)
                constraints += 1
    print(f"PASS {total_examples} media examples, schema examples and 4 standalone fixtures; {links} local links; {diagrams} Mermaid blocks")
    print(f"PASS {len(packages)} Python version requirements and {constraints} direct cross-package constraints")
    print(f"TOTAL {total_ops} API operations. No application/runtime tests were run.")

if __name__ == "__main__":
    main()
