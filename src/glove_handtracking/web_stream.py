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
            config_json = json.dumps(control.snapshot().get("config", {}))
            body = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>glove-handtracking-lab</title>
<style>
:root{color-scheme:dark;}
*{box-sizing:border-box;}
body{margin:0;background:#111;color:#eee;font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh;overflow:hidden;}
.layout{display:flex;height:100vh;}
.video-pane{flex:1;display:flex;flex-direction:column;min-width:0;}
header{padding:8px 12px;background:#1a1a1a;border-bottom:1px solid #333;display:flex;gap:8px;align-items:center;flex-wrap:wrap;flex-shrink:0;}
button{background:#2c2c2c;color:#fff;border:1px solid #555;padding:6px 12px;border-radius:6px;cursor:pointer;font-size:13px;white-space:nowrap;}
button:hover{background:#3a3a3a;}
button:active{background:#444;}
#status{white-space:pre-wrap;font-family:'Cascadia Code','Fira Code',monospace;font-size:11px;color:#999;margin-left:auto;max-height:34px;overflow:hidden;}
#streamWrap{flex:1;display:flex;align-items:center;justify-content:center;padding:4px;min-height:0;}
#streamWrap img{max-width:100%;max-height:100%;display:block;outline:none;object-fit:contain;}
/* ── Controls Panel ── */
.controls-panel{width:380px;overflow-y:auto;overflow-x:hidden;background:#141414;border-left:1px solid #333;display:flex;flex-direction:column;gap:4px;padding:10px;flex-shrink:0;}
.controls-panel::-webkit-scrollbar{width:6px;}
.controls-panel::-webkit-scrollbar-track{background:#1a1a1a;}
.controls-panel::-webkit-scrollbar-thumb{background:#444;border-radius:3px;}
/* ── Collapsible Sections ── */
details.section{background:#1a1a1a;border:1px solid #2a2a2a;border-radius:8px;overflow:hidden;margin-bottom:1px;}
details.section>summary{padding:9px 12px;cursor:pointer;font-weight:600;font-size:13px;background:#1e1e1e;user-select:none;list-style:none;display:flex;align-items:center;gap:6px;}
details.section>summary::-webkit-details-marker{display:none;}
details.section>summary::before{content:'▸';display:inline-block;font-size:10px;transition:transform .18s;color:#888;}
details.section[open]>summary::before{transform:rotate(90deg);}
details.section>summary:hover{background:#252525;}
details.section .section-body{padding:6px 10px 8px 10px;display:flex;flex-direction:column;gap:4px;}
/* ── Slider Rows ── */
.slider-row{display:flex;flex-wrap:wrap;align-items:center;gap:4px 0;padding:2px 0;}
.slider-row label{font-size:12px;color:#bbb;flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.slider-row .val{font-size:12px;color:#07f;font-weight:600;min-width:52px;text-align:right;font-variant-numeric:tabular-nums;}
.slider-row input[type=range]{width:100%;margin:0;flex-basis:100%;}
/* ── Checkbox rows ── */
.checkbox-row{justify-content:space-between;}
.checkbox-row label{font-size:12px;color:#ccc;}
.checkbox-row .val{color:#888;font-size:11px;text-transform:uppercase;letter-spacing:.5px;}
/* ── Range input styling ── */
input[type=range]{-webkit-appearance:none;appearance:none;height:6px;background:#2a2a2a;border-radius:3px;outline:none;cursor:pointer;}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:15px;height:15px;background:#07f;border-radius:50%;cursor:pointer;border:2px solid #333;}
input[type=range]::-moz-range-thumb{width:15px;height:15px;background:#07f;border-radius:50%;cursor:pointer;border:2px solid #333;}
input[type=checkbox]{accent-color:#07f;width:16px;height:16px;cursor:pointer;margin:0;}
/* ── Metrics Panel ── */
.metrics-panel{display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:8px 10px;background:#1a1a1a;border:1px solid #2a2a2a;border-radius:8px;margin-top:4px;}
.metric{display:flex;flex-direction:column;gap:2px;align-items:center;}
.metric-label{font-size:10px;color:#777;text-transform:uppercase;letter-spacing:.8px;}
.metric-value{font-size:16px;font-weight:700;color:#eee;font-variant-numeric:tabular-nums;}
.metric-value.paused{color:#f66;}
.metric-value.running{color:#4c4;}
/* ── Step Buttons ── */
.step-buttons{display:flex;gap:6px;margin-top:4px;}
.step-buttons button{flex:1;padding:8px 6px;font-size:12px;}
/* ── Responsive ── */
@media (max-width:880px){
.layout{flex-direction:column;}
.video-pane{flex:1;min-height:0;}
.controls-panel{width:100%;max-height:42vh;border-left:none;border-top:1px solid #333;}
}
</style>
<script>
var INITIAL_CONFIG = __CONFIG__;
/* ── helpers ── */
var api = function(path, method, body) {
    method = method || 'POST';
    body = body || {};
    return fetch(path, {method: method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
};
function debounce(fn, ms) {
    var timer;
    return function() {
        var ctx = this, args = arguments;
        clearTimeout(timer);
        timer = setTimeout(function() { fn.apply(ctx, args); }, ms);
    };
}
function buildNested(path, value) {
    var parts = path.split('.');
    var obj = {};
    var cur = obj;
    for (var i = 0; i < parts.length - 1; i++) {
        cur[parts[i]] = {};
        cur = cur[parts[i]];
    }
    cur[parts[parts.length - 1]] = value;
    return obj;
}
function formatVal(el) {
    var v = parseFloat(el.value);
    var step = parseFloat(el.step);
    var suffix = el.dataset.suffix || '';
    var decimals = 0;
    if (step < 1 && step > 0) {
        var s = step.toString();
        var dot = s.indexOf('.');
        if (dot >= 0) decimals = s.length - dot - 1;
    }
    return v.toFixed(decimals) + suffix;
}
/* ── PATCH config ── */
function patchConfigNow(path, value) {
    fetch('/api/config', {
        method: 'PATCH',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(buildNested(path, value))
    }).catch(function(){});
}
var patchConfigDebounced = debounce(patchConfigNow, 200);
/* ── event handlers ── */
function onSliderInput(el) {
    var disp = el.parentElement.querySelector('.val');
    if (disp) disp.textContent = formatVal(el);
    var path = el.dataset.configPath;
    if (path) patchConfigDebounced(path, parseFloat(el.value));
}
function onCheckboxToggle(el) {
    var disp = el.parentElement.querySelector('.val');
    if (disp) disp.textContent = el.checked ? 'on' : 'off';
    var path = el.dataset.configPath;
    if (path) patchConfigNow(path, el.checked ? 1 : 0);
}
/* ── apply initial config to sliders ── */
function applyConfig(cfg) {
    var els = document.querySelectorAll('[data-config-path]');
    for (var i = 0; i < els.length; i++) {
        var el = els[i];
        var parts = el.dataset.configPath.split('.');
        var val = cfg;
        for (var j = 0; j < parts.length; j++) {
            if (val && typeof val === 'object') val = val[parts[j]];
            else { val = undefined; break; }
        }
        if (val === undefined) continue;
        if (el.type === 'checkbox') {
            el.checked = val !== 0;
            var cd = el.parentElement.querySelector('.val');
            if (cd) cd.textContent = val !== 0 ? 'on' : 'off';
        } else {
            el.value = val;
            var sd = el.parentElement.querySelector('.val');
            if (sd) sd.textContent = formatVal(el);
        }
    }
}
/* ── step buttons ── */
function stepForward() { api('/api/control', 'POST', {action: 'step_forward'}); }
function stepBackward() { api('/api/control', 'POST', {action: 'step_backward'}); }
/* ── status refresh ── */
var refresh = async function() {
    try {
        var r = await fetch('/api/state');
        var j = await r.json();
        var s = j.status || {};
        document.getElementById('status').textContent = JSON.stringify(s, null, 2);
        document.getElementById('pauseBtn').textContent = s.paused ? 'Resume (space)' : 'Pause (space)';
        document.getElementById('metricFrame').textContent = s.frame_id != null ? s.frame_id : '--';
        document.getElementById('metricFps').textContent = typeof s.fps === 'number' ? s.fps.toFixed(1) : '--';
        document.getElementById('metricSegments').textContent = s.segments != null ? s.segments : '--';
        var ps = document.getElementById('metricPaused');
        ps.textContent = s.paused ? 'PAUSED' : 'running';
        ps.className = 'metric-value ' + (s.paused ? 'paused' : 'running');
        document.getElementById('metricBeltSpeed').textContent = typeof s.belt_speed_m_s === 'number' ? s.belt_speed_m_s.toFixed(2) : '--';
        document.getElementById('metricBeltConf').textContent = typeof s.belt_confidence === 'number' ? s.belt_confidence.toFixed(2) : '--';
    } catch(e) {
        document.getElementById('status').textContent = 'status unavailable';
    }
};
/* ── init ── */
window.addEventListener('load', function() {
    applyConfig(INITIAL_CONFIG);
    document.body.tabIndex = 0;
    document.body.focus();
    refresh();
    setInterval(refresh, 500);
});
document.addEventListener('keydown', function(e) {
    if (e.code === 'Space') {
        e.preventDefault();
        api('/api/control', 'POST', {action: 'toggle_pause'});
    }
});
</script>
</head>
<body>
<div class="layout">
<div class="video-pane">
<header>
<button id="pauseBtn" onclick="api('/api/control','POST',{action:'toggle_pause'})">Pause (space)</button>
<button onclick="api('/api/save-snapshot','POST',{})">Save Snapshot</button>
<button onclick="api('/api/save-profile','POST',{})">Save Profile</button>
<button onclick="api('/api/save-failure','POST',{})">Save Failure</button>
<button onclick="api('/api/stop','POST',{})">Stop</button>
<div id="status">loading...</div>
</header>
<div id="streamWrap"><img src="/stream.mjpg" alt="live stream"></div>
</div>
<div class="controls-panel">

<details class="section" open>
<summary>HSV</summary>
<div class="section-body">
<div class="slider-row"><label>Hue shift</label><span class="val">0°</span><input type="range" min="-90" max="90" step="1" value="0" data-config-path="preprocessing.hsv.hue_shift" data-suffix="°" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Saturation</label><span class="val">0%</span><input type="range" min="0" max="300" step="1" value="0" data-config-path="preprocessing.hsv.saturation_percent" data-suffix="%" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Brightness / value</label><span class="val">0%</span><input type="range" min="0" max="300" step="1" value="0" data-config-path="preprocessing.hsv.value_percent" data-suffix="%" oninput="onSliderInput(this)"></div>
</div>
</details>

<details class="section">
<summary>Contrast / Gamma</summary>
<div class="section-body">
<div class="slider-row"><label>Contrast</label><span class="val">0%</span><input type="range" min="0" max="300" step="1" value="0" data-config-path="preprocessing.contrast_percent" data-suffix="%" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Gamma</label><span class="val">0.0</span><input type="range" min="0.2" max="3.0" step="0.1" value="1.0" data-config-path="preprocessing.gamma" data-suffix="" oninput="onSliderInput(this)"></div>
</div>
</details>

<details class="section">
<summary>Blur / Sharpen</summary>
<div class="section-body">
<div class="slider-row"><label>Blur radius</label><span class="val">0</span><input type="range" min="0" max="20" step="1" value="0" data-config-path="preprocessing.blur" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Sharpen</label><span class="val">0%</span><input type="range" min="0" max="300" step="1" value="0" data-config-path="preprocessing.sharpen_percent" data-suffix="%" oninput="onSliderInput(this)"></div>
</div>
</details>

<details class="section">
<summary>Negate</summary>
<div class="section-body">
<div class="slider-row checkbox-row"><label>Negate</label><span class="val">off</span><input type="checkbox" data-config-path="preprocessing.negate" onchange="onCheckboxToggle(this)"></div>
</div>
</details>

<details class="section">
<summary>Crop</summary>
<div class="section-body">
<div class="slider-row checkbox-row"><label>Crop enabled</label><span class="val">off</span><input type="checkbox" data-config-path="preprocessing.crop.enabled" onchange="onCheckboxToggle(this)"></div>
<div class="slider-row"><label>Crop X</label><span class="val">0px</span><input type="range" min="0" max="4000" step="1" value="0" data-config-path="preprocessing.crop.x" data-suffix="px" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Crop Y</label><span class="val">0px</span><input type="range" min="0" max="4000" step="1" value="0" data-config-path="preprocessing.crop.y" data-suffix="px" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Crop width</label><span class="val">0px</span><input type="range" min="0" max="4000" step="1" value="0" data-config-path="preprocessing.crop.w" data-suffix="px" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Crop height</label><span class="val">0px</span><input type="range" min="0" max="4000" step="1" value="0" data-config-path="preprocessing.crop.h" data-suffix="px" oninput="onSliderInput(this)"></div>
</div>
</details>

<details class="section">
<summary>HSV Mask</summary>
<div class="section-body">
<div class="slider-row checkbox-row"><label>Mask enabled</label><span class="val">off</span><input type="checkbox" data-config-path="preprocessing.mask.enabled" onchange="onCheckboxToggle(this)"></div>
<div class="slider-row"><label>Mask hue min</label><span class="val">0</span><input type="range" min="0" max="179" step="1" value="0" data-config-path="preprocessing.mask.h_min" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Mask hue max</label><span class="val">0</span><input type="range" min="0" max="179" step="1" value="0" data-config-path="preprocessing.mask.h_max" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Mask sat min</label><span class="val">0</span><input type="range" min="0" max="255" step="1" value="0" data-config-path="preprocessing.mask.s_min" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Mask sat max</label><span class="val">0</span><input type="range" min="0" max="255" step="1" value="0" data-config-path="preprocessing.mask.s_max" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Mask val min</label><span class="val">0</span><input type="range" min="0" max="255" step="1" value="0" data-config-path="preprocessing.mask.v_min" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Mask val max</label><span class="val">0</span><input type="range" min="0" max="255" step="1" value="0" data-config-path="preprocessing.mask.v_max" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Morph open</label><span class="val">0</span><input type="range" min="0" max="20" step="1" value="0" data-config-path="preprocessing.mask.morph_open" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Morph close</label><span class="val">0</span><input type="range" min="0" max="20" step="1" value="0" data-config-path="preprocessing.mask.morph_close" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row checkbox-row"><label>Overlay enabled</label><span class="val">off</span><input type="checkbox" data-config-path="preprocessing.mask.overlay_enabled" onchange="onCheckboxToggle(this)"></div>
<div class="slider-row"><label>Overlay alpha</label><span class="val">0%</span><input type="range" min="0" max="100" step="1" value="0" data-config-path="preprocessing.mask.overlay_alpha_percent" data-suffix="%" oninput="onSliderInput(this)"></div>
</div>
</details>

<details class="section">
<summary>Segmentation Colorize</summary>
<div class="section-body">
<div class="slider-row checkbox-row"><label>Colorize enabled</label><span class="val">off</span><input type="checkbox" data-config-path="preprocessing.segment_colorize.enabled" onchange="onCheckboxToggle(this)"></div>
<div class="slider-row"><label>Skin hue target</label><span class="val">0</span><input type="range" min="0" max="40" step="1" value="0" data-config-path="preprocessing.segment_colorize.target_hue" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Skin saturation</label><span class="val">0</span><input type="range" min="0" max="180" step="1" value="0" data-config-path="preprocessing.segment_colorize.target_saturation" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Skin brightness</label><span class="val">50%</span><input type="range" min="50" max="180" step="1" value="50" data-config-path="preprocessing.segment_colorize.value_percent" data-suffix="%" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Skin min value</label><span class="val">0</span><input type="range" min="0" max="255" step="1" value="0" data-config-path="preprocessing.segment_colorize.min_value" data-suffix="" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Skin blend alpha</label><span class="val">0%</span><input type="range" min="0" max="100" step="1" value="0" data-config-path="preprocessing.segment_colorize.alpha_percent" data-suffix="%" oninput="onSliderInput(this)"></div>
<div class="slider-row"><label>Skin edge feather</label><span class="val">0</span><input type="range" min="0" max="20" step="1" value="0" data-config-path="preprocessing.segment_colorize.feather" data-suffix="" oninput="onSliderInput(this)"></div>
</div>
</details>

<div class="step-buttons">
<button onclick="stepBackward()">◀ Step Back</button>
<button onclick="stepForward()">Step Forward ▶</button>
</div>

<div class="metrics-panel">
<div class="metric"><span class="metric-label">Frame</span><span class="metric-value" id="metricFrame">--</span></div>
<div class="metric"><span class="metric-label">FPS</span><span class="metric-value" id="metricFps">--</span></div>
<div class="metric"><span class="metric-label">Segments</span><span class="metric-value" id="metricSegments">--</span></div>
<div class="metric"><span class="metric-label">State</span><span class="metric-value running" id="metricPaused">running</span></div>
<div class="metric"><span class="metric-label">Belt m/s</span><span class="metric-value" id="metricBeltSpeed">--</span></div>
<div class="metric"><span class="metric-label">Belt Conf</span><span class="metric-value" id="metricBeltConf">--</span></div>
</div>

</div>
</div>
</body>
</html>""".replace("__CONFIG__", config_json).encode("utf-8")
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
