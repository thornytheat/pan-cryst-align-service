from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sqlite3
from typing import Any
from urllib.parse import parse_qs, urlparse

from .fiber_vault.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    RetractionNotFoundError,
)
from .pipeline import PanCrystPipeline
from .steam_norm.contracts import NormRuleSpec
from .tow_intake.contracts import FEATURE_ORDER

ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service and SQLite WAL liveness probe"},
    {"method": "GET", "path": "/routes", "summary": "List available PAN tow alignment endpoints"},
    {"method": "POST", "path": "/api/v1/tow/align", "summary": "Ingest, normalize, gate, reduce, and commit tow batch"},
    {"method": "GET", "path": "/api/v1/tow/checkpoints", "summary": "List persisted tow calibration checkpoints"},
    {"method": "POST", "path": "/api/v1/tow/retract", "summary": "Retract a late shard and roll back checkpoint atomically"},
    {"method": "POST", "path": "/api/v1/tow/rules", "summary": "Register or activate a versioned steam normalization rule"},
)


class TowApiApplication:
    """Framework-free JSON router for PAN crystallinity alignment HTTP endpoints."""

    def __init__(self, pipeline: PanCrystPipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> PanCrystPipeline:
        return self._pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                active_rule = self._pipeline.vault.get_active_rule()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "pan_cryst_align",
                    "journal_mode": self._pipeline.vault.journal_mode(),
                    "active_rule_version": active_rule.rule_version if active_rule else None,
                }

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTES_CATALOG)}

            if verb == "GET" and path == "/api/v1/tow/checkpoints":
                line_id = query.get("line_id", [None])[0]
                limit_str = query.get("limit", ["20"])[0]
                limit = max(1, min(200, int(limit_str)))
                ckpts = self._pipeline.list_checkpoints(line_id=line_id, limit=limit)
                return HTTPStatus.OK, {
                    "count": len(ckpts),
                    "checkpoints": [c.to_dict() for c in ckpts],
                }

            if verb == "POST":
                payload = self._decode_json_body(body_bytes)
                if path == "/api/v1/tow/align":
                    return HTTPStatus.OK, self._pipeline.align_payload(payload)

                if path == "/api/v1/tow/retract":
                    retract_key = str(payload.get("retract_key", "")).strip()
                    shard_id = str(payload.get("shard_id", "")).strip()
                    if not retract_key or not shard_id:
                        return HTTPStatus.BAD_REQUEST, {
                            "error": "retract_key and shard_id are required"
                        }
                    exp_lock = payload.get("expected_lock_version")
                    receipt = self._pipeline.retract_late_shard(
                        retract_key=retract_key,
                        shard_id=shard_id,
                        expected_lock_version=None if exp_lock is None else int(exp_lock),
                    )
                    return HTTPStatus.OK, receipt.to_dict()

                if path == "/api/v1/tow/rules":
                    rule_version = str(payload.get("rule_version", "")).strip()
                    if not rule_version:
                        return HTTPStatus.BAD_REQUEST, {"error": "rule_version is required"}
                    feat_raw = payload.get("feature_names")
                    feat_names = (
                        tuple(str(f) for f in feat_raw)
                        if isinstance(feat_raw, list) and feat_raw
                        else FEATURE_ORDER
                    )
                    sent_raw = payload.get("sentinel_values", [-999.0, -9999.0, 99999.0])
                    sentinels = tuple(float(v) for v in sent_raw)
                    spec = NormRuleSpec(
                        rule_version=rule_version,
                        feature_names=feat_names,
                        sentinel_values=sentinels,
                        variance_floor=float(payload.get("variance_floor", 1e-18)),
                        extreme_exp_threshold=int(payload.get("extreme_exp_threshold", 80)),
                        clip_z_abs=payload.get("clip_z_abs"),
                    )
                    activate = bool(payload.get("activate", True))
                    rec = self._pipeline.register_rule(spec, activate=activate)
                    return HTTPStatus.CREATED, rec.to_dict()

            return HTTPStatus.NOT_FOUND, {"error": f"No route for {verb} {path}"}
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "optimistic_lock_conflict"}
        except IdempotencyConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "idempotency_conflict"}
        except RetractionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "code": "shard_not_found"}
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "bad_request"}
        except sqlite3.Error as exc:
            # Storage-layer failures must surface as a JSON 500, never as a
            # crashed handler thread.
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc), "code": "storage_error"}
        except Exception as exc:  # noqa: BLE001 - last-resort guard for zero-crash serving
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc), "code": "internal_error"}

    def _decode_json_body(self, body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        data = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data


def build_http_server(
    host: str,
    port: int,
    pipeline: PanCrystPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given host/port."""
    app = TowApiApplication(pipeline)

    class _TowRequestHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = app.dispatch(method, self.path, body)
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _TowRequestHandler)
    server.daemon_threads = True
    return server
