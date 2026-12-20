"""Single-process static frontend hosting for packaged/desktop local deployment.

Active ONLY when ``IDM_SERVE_FRONTEND=1`` so pure API tests and Vite dev servers
retain strict API-only behavior. Never serves files outside ``frontend/dist``.
"""
from __future__ import annotations

import mimetypes
import os
from pathlib import Path
import re
from typing import Optional

from fastapi.responses import Response

_ASSET_PATH_RE = re.compile(r"^/assets/[A-Za-z0-9_.-]{1,128}\Z")
_ROOT_FILES = frozenset({"/", "/index.html", "/vite.svg", "/favicon.svg", "/favicon.ico"})
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


def ui_serving_enabled() -> bool:
    return os.environ.get("IDM_SERVE_FRONTEND", "").strip().lower() in {"1", "true", "yes"}


def desktop_mode_enabled() -> bool:
    return os.environ.get("IDM_DESKTOP_MODE", "").strip().lower() in {"1", "true", "yes"}


def demo_mode_enabled() -> bool:
    return os.environ.get("IDM_DEMO_MODE", "").strip().lower() in {"1", "true", "yes"}


def frontend_dist_dir() -> Path:
    configured = (os.environ.get("IDM_FRONTEND_DIST") or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "frontend" / "dist").resolve()


def is_public_ui_asset_request(path: str, method: str) -> bool:
    if method not in {"GET", "HEAD"} or not ui_serving_enabled():
        return False
    return path in _ROOT_FILES or bool(_ASSET_PATH_RE.fullmatch(path))


def serve_ui_asset(path: str) -> Optional[Response]:
    if not ui_serving_enabled():
        return None
    dist = frontend_dist_dir()
    if not dist.is_dir():
        return None
    rel = "index.html" if path in {"/", "/index.html"} else path.lstrip("/")
    target = (dist / rel).resolve()
    if not target.is_relative_to(dist) or not target.is_file():
        return None

    suffix = target.suffix.lower()
    media_type = _CONTENT_TYPES.get(suffix) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    raw = target.read_bytes()
    if rel == "index.html":
        html = raw.decode("utf-8", errors="replace")
        marker = '<meta name="idm-same-origin-api" content="1">'
        if demo_mode_enabled():
            marker += '<meta name="idm-demo-sandbox" content="1">'
        if marker not in html and "<head>" in html:
            html = html.replace("<head>", f"<head>{marker}", 1)
        return Response(content=html.encode("utf-8"), media_type="text/html; charset=utf-8")
    return Response(content=raw, media_type=media_type)
