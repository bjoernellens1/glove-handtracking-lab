from __future__ import annotations

import json
import threading
from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np


class FrameBroadcaster:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._jpeg: bytes | None = None

    def publish(self, frame: np.ndarray) -> None:
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return
        with self._condition:
            self._jpeg = encoded.tobytes()
            self._condition.notify_all()

    def wait_for_frame(self) -> bytes:
        with self._condition:
            while self._jpeg is None:
                self._condition.wait()
            return self._jpeg

    def latest(self) -> bytes | None:
        with self._condition:
            return self._jpeg


class WebControlState:
    def __init__(self, session_dir: Path | None) -> None:
        self.broadcaster = FrameBroadcaster()
        self.session_dir = session_dir
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {}
        self._config: dict[str, Any] = {}
        self._config_patch: dict[str, Any] | None = None
        self._commands: list[dict[str, Any]] = []

    def publish(self, frame: np.ndarray, status: dict[str, Any], config: dict[str, Any]) -> None:
        self.broadcaster.publish(frame)
        with self._lock:
            self._status = deepcopy(status)
            self._config = deepcopy(config)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"status": deepcopy(self._status), "config": deepcopy(self._config)}

    def queue_command(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        command = {"action": action, "payload": payload or {}}
        with self._lock:
            self._commands.append(command)
        return command

    def consume_commands(self) -> list[dict[str, Any]]:
        with self._lock:
            commands = self._commands
            self._commands = []
        return commands

    def patch_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._config_patch = _deep_merge(self._config_patch or {}, patch)
            preview = _deep_merge(self._config, patch)
            self._config = preview
            return deepcopy(preview)

    def consume_config_patch(self) -> dict[str, Any] | None:
        with self._lock:
            patch = self._config_patch
            self._config_patch = None
        return patch

    def save_latest_snapshot(self, requested_path: str | None = None) -> Path:
        jpeg = self.broadcaster.latest()
        if jpeg is None:
            raise RuntimeError("No frame has been published yet.")
        if requested_path:
            path = Path(requested_path)
        else:
            root = self.session_dir or Path("data/sessions/web")
            path = root / "snapshots" / f"snapshot_{_utc_stamp()}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(jpeg)
        return path


def start_web_stream(host: str, port: int, session_dir: Path | None) -> tuple[ThreadingHTTPServer, WebControlState]:
    control = WebControlState(session_dir=session_dir)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._write_index()
            elif path == "/stream.mjpg":
                self._write_stream()
            elif path == "/snapshot.jpg":
                self._write_snapshot()
            elif path == "/api/status":
                self._write_json(control.snapshot()["status"])
            elif path == "/api/config":
                self._write_json(control.snapshot()["config"])
            elif path == "/api/state":
                self._write_json(control.snapshot())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            self._handle_write_request()

        def do_PATCH(self) -> None:
            self._handle_write_request()

        def log_message(self, format: str, *args: object) -> None:
            return

        def _write_index(self) -> None:
            body = (
                "<!doctype html><html><head><title>glove-handtracking-lab</title>"
                "<style>"
                ":root{color-scheme:dark;}"
                "body{margin:0;background:#111;color:#eee;font-family:sans-serif;display:flex;flex-direction:column;min-height:100vh;}"
                "header{padding:10px 14px;background:#1a1a1a;border-bottom:1px solid #333;display:flex;gap:10px;align-items:center;flex-wrap:wrap;}"
                "button{background:#2c2c2c;color:#fff;border:1px solid #555;padding:8px 12px;border-radius:6px;cursor:pointer;}"
                "button:hover{background:#3a3a3a;}"
                "#status{white-space:pre-wrap;font-family:monospace;font-size:12px;color:#bbb;}"
                "#streamWrap{flex:1;display:flex;align-items:center;justify-content:center;padding:8px;}"
                "img{max-width:100vw;max-height:100vh;display:block;outline:none;}"
                "</style>"
                "<script>"
                "const api=(path,method='POST',body={})=>fetch(path,{method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});"
                "const refresh=async()=>{try{const r=await fetch('/api/state');const j=await r.json();"
                "document.getElementById('status').textContent=JSON.stringify(j.status,null,2);"
                "document.getElementById('pauseBtn').textContent=j.status.paused?'Resume (space)':'Pause (space)';"
                "}catch(e){document.getElementById('status').textContent='status unavailable';}};"
                "window.addEventListener('load',()=>{document.body.tabIndex=0;document.body.focus();refresh();setInterval(refresh,500);});"
                "document.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();api('/api/control','POST',{action:'toggle_pause'});}});"
                "</script>"
                "</head><body>"
                "<header>"
                "<button id='pauseBtn' onclick=\"api('/api/control','POST',{action:'toggle_pause'})\">Pause (space)</button>"
                "<button onclick=\"api('/api/save-snapshot','POST',{})\">Save Snapshot</button>"
                "<button onclick=\"api('/api/save-profile','POST',{})\">Save Profile</button>"
                "<button onclick=\"api('/api/save-failure','POST',{})\">Save Failure</button>"
                "<button onclick=\"api('/api/stop','POST',{})\">Stop</button>"
                "<div id='status'>loading...</div>"
                "</header>"
                "<div id='streamWrap'><img tabindex='0' src='/stream.mjpg' alt='live stream'></div>"
                "</body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not self._safe_write(body):
                return

        def _write_stream(self) -> None:
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while True:
                jpeg = control.broadcaster.wait_for_frame()
                try:
                    if not self._safe_write(b"--frame\r\n"):
                        return
                    if not self._safe_write(b"Content-Type: image/jpeg\r\n"):
                        return
                    if not self._safe_write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")):
                        return
                    if not self._safe_write(jpeg):
                        return
                    if not self._safe_write(b"\r\n"):
                        return
                except (BrokenPipeError, ConnectionResetError):
                    return

        def _write_snapshot(self) -> None:
            jpeg = control.broadcaster.latest()
            if jpeg is None:
                self.send_error(404, "No frame available yet.")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.end_headers()
            if not self._safe_write(jpeg):
                return

        def _handle_write_request(self) -> None:
            path = urlparse(self.path).path
            payload = self._read_json()
            try:
                if path == "/api/config":
                    self._write_json({"config": control.patch_config(payload)})
                elif path == "/api/pause":
                    self._write_json({"queued": control.queue_command("pause", payload)})
                elif path in ("/api/start", "/api/resume"):
                    self._write_json({"queued": control.queue_command("resume", payload)})
                elif path == "/api/toggle-pause":
                    self._write_json({"queued": control.queue_command("toggle_pause", payload)})
                elif path == "/api/stop":
                    self._write_json({"queued": control.queue_command("stop", payload)})
                elif path == "/api/save-profile":
                    self._write_json({"queued": control.queue_command("save_profile", payload)})
                elif path == "/api/save-failure":
                    self._write_json({"queued": control.queue_command("save_failure", payload)})
                elif path == "/api/save-snapshot":
                    saved = control.save_latest_snapshot(payload.get("path"))
                    self._write_json({"path": str(saved)})
                elif path == "/api/control":
                    action = str(payload.get("action", ""))
                    if not action:
                        self.send_error(400, "Missing action.")
                        return
                    self._write_json({"queued": control.queue_command(action, payload)})
                else:
                    self.send_error(404)
            except Exception as exc:
                self.send_error(500, str(exc))

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def _write_json(self, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, indent=2, default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not self._safe_write(body):
                return

        def _safe_write(self, data: bytes) -> bool:
            try:
                self.wfile.write(data)
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

    server = ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, control


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
