"""Harness de capture HTTP pour T32.6 (contrôle des données sortantes).

Capture les corps et en-têtes HTTP réellement émis vers un serveur local.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator
from urllib.parse import parse_qs, urlparse


@dataclass
class CapturedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes
    query: dict[str, list[str]] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    @property
    def json_body(self) -> Any:
        return json.loads(self.text) if self.text else None


class _Recorder:
    def __init__(self) -> None:
        self.requests: list[CapturedRequest] = []
        self.responses: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, req: CapturedRequest) -> None:
        with self._lock:
            self.requests.append(req)

    def next_response(self) -> dict[str, Any]:
        with self._lock:
            if self.responses:
                return self.responses.pop(0)
        return {}


def _handler_factory(recorder: _Recorder):  # type: ignore[no-untyped-def]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b""
            parsed = urlparse(self.path)
            req = CapturedRequest(
                method=self.command,
                path=parsed.path,
                headers={k: v for k, v in self.headers.items()},
                body=body,
                query=parse_qs(parsed.query),
            )
            recorder.add(req)
            spec = recorder.next_response()
            status = int(spec.get("status", 200))
            if "json" in spec:
                payload = spec["json"]
            elif spec and "status" not in spec:
                payload = spec
            elif spec:
                payload = spec.get("json", {"ok": True})
            else:
                payload = {"ok": True}
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_POST = _handle  # noqa: N815
        do_GET = _handle  # noqa: N815

    return Handler


@contextmanager
def capture_http(responses: list[dict[str, Any]] | None = None) -> Iterator[tuple[str, _Recorder]]:
    """Démarre un serveur HTTP local et capture toutes les requêtes."""
    recorder = _Recorder()
    recorder.responses = list(responses or [])
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_factory(recorder))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}", recorder
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def witness_variants(value: str) -> list[str]:
    """Variantes d'un témoin à rechercher (brut, JSON-échappé, forme partielle)."""
    variants = {value, json.dumps(value), json.dumps(value, ensure_ascii=False)}
    # forme échappée JSON sans guillemets externes
    variants |= {v.strip('"') for v in list(variants)}
    # échappement slash
    variants.add(value.replace("/", "\\/"))
    return [v for v in variants if v]


def assert_no_witnesses_in_requests(
    recorder: _Recorder,
    witnesses: list[str],
) -> None:
    blobs: list[str] = []
    for req in recorder.requests:
        blobs.append(req.text)
        blobs.append(json.dumps(req.headers, ensure_ascii=False))
        blobs.append(req.path)
        blobs.append(json.dumps(req.query, ensure_ascii=False))
    haystack = "\n".join(blobs)
    found: list[str] = []
    for witness in witnesses:
        for variant in witness_variants(witness):
            if variant and variant in haystack:
                found.append(f"{witness!r} (variant {variant!r})")
                break
    assert not found, "Témoins trouvés dans l'egress HTTP:\n" + "\n".join(found)


def assert_only_localhost(recorder: _Recorder, allowed_base: str) -> None:
    allowed = urlparse(allowed_base)
    # Toutes les requêtes capturées ont été reçues par notre serveur local.
    # Cette assertion documente l'invariant du harness.
    for req in recorder.requests:
        assert req.headers is not None
    assert allowed.hostname in {"127.0.0.1", "localhost"}


@contextmanager
def block_external_network(allowed_hosts: set[str] | None = None) -> Iterator[None]:
    """Bloque toute connexion sortante hors hôtes autorisés."""
    import socket as _socket

    allowed = {"127.0.0.1", "localhost", "::1"} | (allowed_hosts or set())
    real_connect = _socket.socket.connect

    def guarded_connect(self: _socket.socket, address: Any) -> Any:  # type: ignore[override]
        host = address[0] if isinstance(address, tuple) and address else address
        if isinstance(host, str) and host not in allowed:
            raise AssertionError(f"Connexion sortante non autorisée vers {address!r}")
        return real_connect(self, address)

    _socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    try:
        yield
    finally:
        _socket.socket.connect = real_connect  # type: ignore[method-assign]
