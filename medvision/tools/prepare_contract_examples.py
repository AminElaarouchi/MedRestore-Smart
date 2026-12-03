"""Populate explicitly synthetic OpenAPI fixtures and consistent common headers."""
import copy
import base64
import json
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = [f"{i}" * 8 + "-" + f"{i}" * 4 + "-4" + f"{i}" * 3 + "-8" + f"{i}" * 3 + "-" + f"{i}" * 12 for i in range(1, 7)]

def populate(doc):
    schemas = doc["components"]["schemas"]
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress((b"\0" + b"\0" * 64) * 64)) + chunk(b"IEND", b"")
    png64 = base64.b64encode(png).decode("ascii")
    def sample(schema):
        if "$ref" in schema:
            return sample(schemas[schema["$ref"].split("/")[-1]])
        if "example" in schema:
            return copy.deepcopy(schema["example"])
        if schema.get("nullable"):
            return None
        if "enum" in schema:
            return schema["enum"][0]
        kind = schema.get("type")
        if kind == "object":
            return {k: sample(v) for k,v in schema.get("properties", {}).items() if k in schema.get("required", [])}
        if kind == "array":
            return [sample(schema["items"]) for _ in range(schema.get("minItems", 1))]
        if kind == "boolean":
            return False
        if kind in ("integer", "number"):
            return max(1, schema.get("minimum", 1))
        if schema.get("format") == "uuid":
            return IDS[0]
        if schema.get("format") == "date-time":
            return "2026-10-27T10:00:00Z"
        if schema.get("format") == "uri":
            return "urn:medrestore:synthetic-fixture"
        if schema.get("format") in ("byte", "binary"):
            return png64
        if schema.get("pattern") == "^[a-f0-9]{64}$":
            return "a" * 64
        if schema.get("pattern") == "^/api/images/":
            return f"/api/images/{IDS[0]}/content"
        return "synthetic-fixture"

    schemas["Problem"]["example"] = {"type":"urn:medrestore:problem:validation", "title":"Validation failed", "status":422, "detail":"Synthetic contract example.", "code":"VALIDATION_FAILED", "correlationId":IDS[5]}
    schemas["Metric"]["example"] = {"mse":0, "psnrDb":None, "psnrInfinite":True, "ssim":1}
    image = sample(schemas["Image"])
    image.update(width=64,height=64,storedBytes=4228,expiresAt="2026-11-26T10:00:00Z")
    schemas["Image"]["example"] = image
    model = sample(schemas["Model"])
    model.update(modelVersion="dncnn-gray64-v1",checkpointSha256="b"*64,inputShape=[1,1,64,64],parameterCount=65569,trainingDataset="pneumoniamnist-64",trainingSigmas=[15,25],experimentId="synthetic-contract-fixture",modelCard="Contract fixture only; no measured performance asserted.")
    schemas["Model"]["example"] = model
    prediction = sample(schemas["Prediction"])
    prediction.update(restorationId=IDS[1],modelVersion="dncnn-gray64-v1",checkpointSha256="b"*64,preprocessingVersion="gray64-v1")
    schemas["Prediction"]["example"] = prediction
    schemas["PredictionRequest"]["example"] = {"imageId":IDS[0],"modelId":"dncnn","modelVersion":"dncnn-gray64-v1"}
    schemas["ComparisonRequest"]["example"] = {"restorationIds":[IDS[1],IDS[2]],"referenceImageId":IDS[3],"alignmentAsserted":True}
    observation = sample(schemas["Observation"])
    observation.update(observationId=IDS[4],canonicalInputImageId=IDS[5],items=[{"restorationId":IDS[1],"modelId":"dncnn","modelVersion":"dncnn-gray64-v1","restoredImageId":IDS[2],"inferenceMs":0}])
    schemas["Observation"]["example"] = observation
    for name in ("DerivedRequest", "InferRequest", "InferResult", "MetricsRequest", "MetricsResult"):
        if name in schemas:
            value = sample(schemas[name])
            if "modelVersion" in value:
                value["modelVersion"] = "dncnn-gray64-v1"
            if "checkpointSha256" in value:
                value["checkpointSha256"] = "b" * 64
            if "slot" in value:
                value["slot"] = "input"
            if "inferenceMs" in value:
                value.update(inferenceMs=0, processingMs=0)
            schemas[name]["example"] = value
    for path, methods in doc["paths"].items():
        for method, operation in methods.items():
            for code, title in [(403,"Forbidden service scope"),(405,"Method not allowed")]:
                operation["responses"][str(code)] = {"description":title,"content":{"application/problem+json":{"schema":{"$ref":"#/components/schemas/Problem"}}}}
            for code, response in operation["responses"].items():
                response.setdefault("headers", {})["X-Correlation-ID"] = {"schema":{"type":"string","format":"uuid"},"description":"Request correlation identifier."}
                if code in ("429", "503"):
                    response["headers"]["Retry-After"] = {"schema":{"type":"integer","minimum":1},"description":"Suggested delay in seconds."}
                if code == "401":
                    response["headers"]["WWW-Authenticate"] = {"schema":{"type":"string"},"description":"Bearer"}
                for media, content in response.get("content", {}).items():
                    if media == "application/problem+json":
                        ex = copy.deepcopy(schemas["Problem"]["example"])
                        ex.update(status=int(code),title=response["description"],code="SYNTHETIC_ERROR_EXAMPLE")
                        content["example"] = ex
                    elif media == "application/json":
                        content["example"] = sample(content["schema"])
            for media, content in operation.get("requestBody", {}).get("content", {}).items():
                if media == "application/json":
                    content["example"] = sample(content["schema"])
    succeeded = copy.deepcopy(prediction)
    succeeded.update(status="SUCCEEDED",canonicalInputImageId=IDS[5],restoredImageId=IDS[2],inferenceMs=0,processingMs=0,startedAt="2026-10-27T10:00:01Z",completedAt="2026-10-27T10:00:02Z")
    for path in ("/api/predictions/{id}", "/internal/v1/predictions/{id}"):
        if path in doc["paths"]:
            doc["paths"][path]["get"]["responses"]["200"]["content"]["application/json"]["example"] = succeeded
    if "/api/observations/{id}" in doc["paths"]:
        visual = copy.deepcopy(observation)
        visual.update(status="SUCCEEDED",metricsStatus="UNAVAILABLE_NO_REFERENCE",completedAt="2026-10-27T10:00:02Z")
        doc["paths"]["/api/observations/{id}"]["get"]["responses"]["200"]["content"]["application/json"]["example"] = visual
        directory = ROOT / "contracts/examples"
        directory.mkdir(exist_ok=True)
        failed = copy.deepcopy(prediction)
        failed.update(status="FAILED", completedAt="2026-10-27T10:01:00Z", failure={"code":"INFERENCE_TIMEOUT","message":"Model deadline exceeded.","retryable":True})
        metric_observation = copy.deepcopy(visual)
        metric_observation.update(metricsStatus="AVAILABLE",referenceImageId=IDS[3],canonicalReferenceImageId=IDS[3],noisyMetrics=schemas["Metric"]["example"],noisyErrorMapImageId=IDS[5])
        metric_observation["items"][0].update(metrics=schemas["Metric"]["example"],errorMapImageId=IDS[5])
        for filename, value in [("prediction-succeeded",succeeded),("prediction-failed",failed),("observation-no-reference",visual),("observation-identical-synthetic-images",metric_observation)]:
            (directory / f"{filename}.json").write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    for path in ("/health/live", "/health/ready"):
        if path in doc["paths"]:
            doc["paths"][path]["get"]["responses"]["503"] = {"description":"Not ready/healthy", "content":{"application/json":{"schema":{"$ref":"#/components/schemas/Health"},"example":{"status":"DOWN"}}}}
    return doc

if __name__ == "__main__":
    for file in (ROOT / "contracts/openapi").glob("*.json"):
        doc = populate(json.loads(file.read_text(encoding="utf-8")))
        file.write_text(json.dumps(doc, indent=2)+"\n", encoding="utf-8")
    print("Updated synthetic examples and common response headers.")
