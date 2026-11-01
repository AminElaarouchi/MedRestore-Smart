"""Read public package metadata for the specification; does not install app dependencies."""
import concurrent.futures
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = {
    "torch": "2.9.1", "torchvision": "0.24.1", "fastapi": "0.118.0",
    "uvicorn": "0.37.0", "pydantic": "2.11.9", "numpy": "2.2.6",
    "Pillow": "11.3.0", "scikit-image": "0.25.2", "scipy": "1.15.3",
    "medmnist": "3.0.2", "pytest": "8.4.2", "httpx": "0.28.1",
    "ruff": "0.13.2", "matplotlib": "3.10.6",
}
DART = {"flutter_riverpod": "2.6.1", "dio": "5.9.0", "go_router": "16.2.4", "file_picker": "10.3.3"}

def fetch(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)

def python_package(item):
    name, version = item
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    data = fetch(url)
    return name, {"version": version, "source": url,
                  "requiresPython": data["info"]["requires_python"],
                  "requiresDist": data["info"]["requires_dist"],
                  "yanked": all(f["yanked"] for f in data["urls"])}

def dart_package(item):
    name, version = item
    url = f"https://pub.dev/api/packages/{name}/versions/{version}"
    data = fetch(url)
    return name, {"version": version, "source": url,
                  "environment": data["pubspec"]["environment"],
                  "dependencies": data["pubspec"].get("dependencies", {})}

if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        python = dict(pool.map(python_package, PYTHON.items()))
        dart = dict(pool.map(dart_package, DART.items()))
    try:
        releases = fetch("https://storage.googleapis.com/flutter_infra_release/flutter/releases/releases_windows.json")
        flutter = next(r for r in releases["releases"] if r["version"] == "3.35.7" and r["channel"] == "stable")
    except Exception as exc:
        flutter = {"version": "3.35.7", "metadataError": str(exc), "source": "https://docs.flutter.dev/install/archive"}
    result = {"checkedOn": "2026-10-27", "scope": "Publisher metadata, not full dependency resolution or runtime testing", "python": python, "dart": dart, "flutter": flutter}
    out = ROOT / "docs" / "dependency-evidence.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pythonPackages": len(python), "dartPackages": len(dart), "flutter": flutter["version"], "dart": flutter.get("dart_sdk_version"), "yanked": [n for n,p in python.items() if p["yanked"]]}))
