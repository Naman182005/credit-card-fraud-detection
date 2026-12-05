import argparse
import json
import sys
import urllib.request

from src.config import load_config, sample_directory


def call(base: str, path: str, payload: dict | None = None, key: str | None = None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    request = urllib.request.Request(base + path, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.status, json.loads(response.read())


def main() -> int:
    parser = argparse.ArgumentParser(description="Call every endpoint of a running API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--key")
    arguments = parser.parse_args()
    config = load_config()
    _, info = call(arguments.url, "/model-info", key=arguments.key)
    path = sample_directory(config, info["data_source"]) / "example_transactions.json"
    examples = list(json.loads(path.read_text(encoding="utf-8"))["examples"].values())
    checks = [
        ("/", None),
        ("/health", None),
        ("/model-info", None),
        ("/metrics", None),
        ("/predict", {"transaction": examples[-1]}),
        ("/predict-batch", {"transactions": examples}),
        ("/prediction-history?limit=3", None),
        ("/monitoring", None),
    ]
    failures = 0
    for route, payload in checks:
        try:
            status, body = call(arguments.url, route, payload, arguments.key)
            preview = json.dumps(body)[:150]
            print(f"{'POST' if payload else 'GET':4s} {route:30s} {status} {preview}")
        except OSError as error:
            failures += 1
            print(f"FAILED {route}: {error}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
