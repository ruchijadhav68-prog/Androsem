"""Loopback-only, dependency-free upload dashboard for ANDROSEM."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from email import policy
from email.parser import BytesParser
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .reporting import (
    build_run_report,
    get_unknown_cluster_state,
    render_html_report,
    train_unknown_cluster,
)


MAX_UPLOAD_BYTES = 128 * 1024 * 1024
MAX_MULTIPART_OVERHEAD = 64 * 1024
MAX_RETAINED_RUNS = 100
REQUEST_TIMEOUT_SECONDS = 15
STATIC_DIR = Path(__file__).with_name("static")
RUNS: dict[str, dict[str, Any]] = {}
_RUN_PATH = re.compile(r"^/api/runs/([0-9a-f-]{36})(?:/report\.(json|html))?$")


class UploadError(ValueError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def _safe_filename(filename: str | None) -> str:
    if not filename or "\x00" in filename:
        raise UploadError(400, "A filename is required.")
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not name or name in {".", ".."}:
        raise UploadError(400, "The uploaded filename is invalid.")
    if Path(name).suffix.lower() != ".apk":
        raise UploadError(415, "Only files with an .apk filename are accepted.")
    return name


def create_upload_report(
    filename: str | None,
    content: bytes,
    *,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> dict[str, Any]:
    """Hash exactly the supplied bytes; do not parse or persist the payload."""
    safe_name = _safe_filename(filename)
    if not content:
        raise UploadError(400, "The uploaded file is empty.")
    if len(content) > max_upload_bytes:
        raise UploadError(413, f"Upload exceeds the {max_upload_bytes}-byte limit.")
    digest = hashlib.sha256(content).hexdigest()
    return build_run_report(safe_name, len(content), digest)


def parse_multipart_apk(content_type: str, body: bytes) -> tuple[str, bytes, str | None]:
    """Parse one APK and an optional demo similarity-group selection."""
    header = Message(policy=policy.default)
    header["Content-Type"] = content_type
    if header.get_content_type() != "multipart/form-data":
        raise UploadError(415, "Expected a multipart/form-data upload.")
    boundary = header.get_boundary()
    if not boundary or len(boundary) > 200 or "\r" in boundary or "\n" in boundary:
        raise UploadError(400, "The multipart boundary is invalid.")

    raw_message = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii", "strict")
        + body
    )
    message = BytesParser(policy=policy.default).parsebytes(raw_message)
    if not message.is_multipart():
        raise UploadError(400, "The multipart request could not be parsed.")

    candidates = []
    cluster_fields = []
    for part in message.iter_parts():
        disposition = part.get_content_disposition()
        field_name = part.get_param("name", header="content-disposition")
        if disposition == "form-data" and field_name == "apk":
            candidates.append(part)
        elif disposition == "form-data" and field_name == "candidate_cluster":
            cluster_fields.append(part)
    if len(candidates) != 1:
        raise UploadError(400, "Upload exactly one file in the 'apk' field.")
    if len(cluster_fields) > 1:
        raise UploadError(400, "Select at most one demo similarity group.")

    part = candidates[0]
    filename = part.get_filename()
    payload = part.get_payload(decode=True)
    if not isinstance(payload, bytes):
        raise UploadError(400, "The uploaded file part is invalid.")
    cluster_id = None
    if cluster_fields:
        cluster_payload = cluster_fields[0].get_payload(decode=True)
        if not isinstance(cluster_payload, bytes):
            raise UploadError(400, "The demo similarity group is invalid.")
        try:
            cluster_id = cluster_payload.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise UploadError(400, "The demo similarity group is invalid.") from exc
        if cluster_id in {"", "new"}:
            cluster_id = None
        elif len(cluster_id) > 80:
            raise UploadError(400, "The demo similarity group is invalid.")
    return filename or "", payload, cluster_id


class DemoRequestHandler(BaseHTTPRequestHandler):
    """Serve the dashboard and in-memory reports; never retain APK bytes."""

    server_version = "ANDROSEM-Demo"
    sys_version = ""
    runs = RUNS
    max_upload_bytes = MAX_UPLOAD_BYTES

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(REQUEST_TIMEOUT_SECONDS)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(self, status: int, content_type: str, body: bytes, *, attachment: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "img-src 'self' data:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        )
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/state":
            self._send_json(200, get_unknown_cluster_state())
            return
        if path == "/":
            self._send(200, "text/html; charset=utf-8", (STATIC_DIR / "index.html").read_bytes())
            return
        if path == "/static/app.css":
            self._send(200, "text/css; charset=utf-8", (STATIC_DIR / "app.css").read_bytes())
            return
        if path == "/static/app.js":
            self._send(200, "text/javascript; charset=utf-8", (STATIC_DIR / "app.js").read_bytes())
            return

        match = _RUN_PATH.fullmatch(path)
        if match is None:
            self._send_json(404, {"error": "Not found."})
            return
        run_id, report_type = match.groups()
        report = self.runs.get(run_id)
        if report is None:
            self._send_json(404, {"error": "Run report not found in this server session."})
            return
        if report_type == "json":
            body = json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body, attachment=f"ANDROSEM-{run_id}.json")
            return
        if report_type == "html":
            body = render_html_report(report).encode("utf-8")
            self._send(200, "text/html; charset=utf-8", body, attachment=f"ANDROSEM-{run_id}.html")
            return
        self._send_json(200, report)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/train":
            try:
                origin = self.headers.get("Origin")
                expected_origin = f"http://127.0.0.1:{self.server.server_port}"
                if origin and origin.rstrip("/") != expected_origin:
                    raise UploadError(403, "Cross-origin training requests are not accepted.")
                raw_length = self.headers.get("Content-Length")
                if raw_length is None:
                    raise UploadError(411, "Content-Length is required.")
                content_length = int(raw_length)
                if content_length <= 0 or content_length > 4096:
                    raise UploadError(400, "The training request is invalid.")
                request_data = json.loads(self.rfile.read(content_length))
                cluster_id = request_data.get("cluster_id") if isinstance(request_data, dict) else None
                if not isinstance(cluster_id, str):
                    raise UploadError(400, "A candidate cluster must be selected.")
                cluster = train_unknown_cluster(cluster_id)
                self._send_json(200, {"cluster": cluster, "cluster_state": get_unknown_cluster_state()})
            except UploadError as exc:
                self._send_json(exc.status_code, {"error": str(exc)})
            except (UnicodeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid training request: {exc}"})
            return
        if path != "/api/analyze":
            self._send_json(404, {"error": "Not found."})
            return
        try:
            origin = self.headers.get("Origin")
            expected_origin = f"http://127.0.0.1:{self.server.server_port}"
            if origin and origin.rstrip("/") != expected_origin:
                raise UploadError(403, "Cross-origin uploads are not accepted.")
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                raise UploadError(411, "Content-Length is required.")
            try:
                content_length = int(raw_length)
            except ValueError as exc:
                raise UploadError(400, "Content-Length is invalid.") from exc
            maximum_request = self.max_upload_bytes + MAX_MULTIPART_OVERHEAD
            if content_length <= 0:
                raise UploadError(400, "The request body is empty.")
            if content_length > maximum_request:
                raise UploadError(413, f"Upload exceeds the {self.max_upload_bytes}-byte limit.")
            content_type = self.headers.get("Content-Type", "")
            try:
                body = self.rfile.read(content_length)
            except (OSError, TimeoutError) as exc:
                raise UploadError(400, "The upload could not be read completely.") from exc
            if len(body) != content_length:
                raise UploadError(400, "The upload ended before its declared length.")
            filename, payload, cluster_id = parse_multipart_apk(content_type, body)
            safe_name = _safe_filename(filename)
            if not payload:
                raise UploadError(400, "The uploaded file is empty.")
            if len(payload) > self.max_upload_bytes:
                raise UploadError(413, f"Upload exceeds the {self.max_upload_bytes}-byte limit.")
            digest = hashlib.sha256(payload).hexdigest()
            report = build_run_report(safe_name, len(payload), digest, cluster_id)
            self.runs[report["run_id"]] = report
            while len(self.runs) > MAX_RETAINED_RUNS:
                self.runs.pop(next(iter(self.runs)))
            self._send_json(201, report)
        except UploadError as exc:
            self._send_json(exc.status_code, {"error": str(exc)})
        except (UnicodeError, ValueError) as exc:
            self._send_json(400, {"error": f"Invalid upload request: {exc}"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local ANDROSEM APK demonstration dashboard.")
    parser.add_argument("--port", type=int, default=8765, help="Loopback HTTP port (default: 8765).")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoRequestHandler)
    server.daemon_threads = True
    print(f"ANDROSEM demo listening at http://127.0.0.1:{args.port}")
    print("APK analysis pipeline ready.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
