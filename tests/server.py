import json
import socket
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager

import uvicorn


class Response:
    def __init__(self, status, headers, body):
        self.status_code = status
        self.headers = {key.lower(): value for key, value in headers.items()}
        self.text = body.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.text)


class Client:
    def __init__(self, base):
        self.base = base

    def request(self, method, path, json_body=None, content=None, headers=None):
        headers = dict(headers or {})
        if json_body is not None:
            content = json.dumps(json_body).encode()
            headers["content-type"] = "application/json"
        request = urllib.request.Request(self.base + path, data=content, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return Response(response.status, response.headers, response.read())
        except urllib.error.HTTPError as error:
            return Response(error.code, error.headers, error.read())

    def get(self, path, headers=None):
        return self.request("GET", path, headers=headers)

    def post(self, path, json=None, content=None, headers=None):
        return self.request("POST", path, json_body=json, content=content, headers=headers)


@contextmanager
def running_server(application):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(application, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("Server did not start.")
        time.sleep(0.05)
    try:
        yield Client(f"http://127.0.0.1:{port}")
    finally:
        server.should_exit = True
        thread.join(timeout=10)
