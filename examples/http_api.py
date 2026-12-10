"""Offline HTTP walkthrough: start a local server, post synthetic text, print its verdict.

Install the server extra, then run: python examples/http_api.py
The public test key and toy word-to-ID encoder are for this demo only.
"""

import json
import socket
import threading
import time
import urllib.request

import uvicorn

from wmverify import KeyEntry, Keyring, KeySource, Verifier
from wmverify.server import create_app
from wmverify.simulate import generate_vllm_gumbel, random_logits


def main() -> None:
    ring = Keyring(tokenizers={"toy": {"file": "unused.json"}})
    ring.add(KeyEntry("demo", "vllm/gumbel/philox4x32-10-v1", KeySource(key="42"), "toy"))
    verifier = Verifier(ring)
    verifier.tokenizers.register("toy", lambda text: [int(word[1:]) for word in text.split()])
    ids = generate_vllm_gumbel("42", random_logits(256, 3.0, seed=1), 250, seed=101)
    text = " ".join(f"w{token}" for token in ids)

    # Bind once to an OS-assigned loopback port; no external service or model download.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(verifier), log_level="error", lifespan="off"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("HTTP demo server did not start")
                time.sleep(0.01)
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/detect",
                data=json.dumps({"text": text}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                print("verdict:", json.load(response)["verdict"])
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError("HTTP demo server did not stop")


if __name__ == "__main__":
    main()
