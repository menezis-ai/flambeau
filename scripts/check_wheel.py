# SPDX-License-Identifier: Apache-2.0
"""Check an installed wheel. --live needs the disposable Memgraph from CI."""

import argparse
import json
import os
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import metadata
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import flambeau
from fastapi.testclient import TestClient

from flambeau import FlambeauClient, FlambeauConfig
from flambeau.server import create_app

ROOT = Path(__file__).resolve().parents[1]


class Provider(BaseHTTPRequestHandler):
    """Serve the wire format expected by the unmodified OpenAI SDK."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            data = [
                {"object": "embedding", "index": i, "embedding": [1.0] + [0.0] * 1535}
                for i in range(len(body["input"]))
            ]
            result = {
                "object": "list",
                "model": body["model"],
                "data": data,
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        elif self.path == "/v1/chat/completions":
            text = "entity<|#|>ATLAS<|#|>system<|#|>Atlas uses a battery.\n<|COMPLETE|>"
            result = {
                "id": "local",
                "created": 0,
                "model": body["model"],
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
            }
        else:
            self.send_error(404)
            return
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def live_check():
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as provider:
        thread = threading.Thread(target=provider.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{provider.server_port}/v1"
        try:
            cfg = FlambeauConfig(
                workspace="wheel_" + uuid4().hex[:12],
                embedding_base_url=url,
                llm_base_url=url,
            )
            with TestClient(create_app(config=cfg)) as tc, FlambeauClient(tc) as sdk:
                assert sdk.ready()["version"] == flambeau.__version__
                result = sdk.ingest_text(
                    "Atlas uses a battery.", document_id="atlas", allocation="now"
                )
                assert result["facts"] == 1, result
                hits = sdk.retrieve("Atlas", strategy="deep", include_trace=True)
                assert hits["sources"][0]["generation"] == result["generation"]
                assert hits["trace"][0]["rrf_rank"] == 1
                assert sdk.delete_document("atlas")["physically_deleted"]
        finally:
            provider.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    package = metadata("flambeau")
    assert not Path(flambeau.__file__).resolve().is_relative_to(ROOT / "src")
    assert package["Version"] == version == flambeau.__version__
    assert package["License-Expression"] == "Apache-2.0"
    assert "Documentation, https://flambeau.dev/docs" in package.get_all("Project-URL")
    assert package.get_payload().strip() == (ROOT / "README.md").read_text().strip()
    app = create_app(config=FlambeauConfig())
    assert app.openapi()["info"]["version"] == version
    assert TestClient(app).get("/health").json()["version"] == version
    if args.live:
        if not os.getenv("MEMGRAPH_URI"):
            raise SystemExit("Set MEMGRAPH_URI to a disposable database for --live")
        with patch.dict(
            os.environ, FLAMBEAU_VECTOR_INDEX_CAPACITY="256", NO_PROXY="127.0.0.1"
        ):
            os.environ.pop("FLAMBEAU_API_KEY", None)
            live_check()
    print("Verified installed wheel", version)


if __name__ == "__main__":
    main()
