"""Optional full-resolution viewer in the browser: every slice, adjustable window.

The notebook uses the lighter `notebook_viewer`. Start this one from Python with::

    start_overlay_server("data/ct", "data/predictions", "data/radiologist_masks")
"""

from __future__ import annotations

import io
import json
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import nibabel as nib

from spleen_segmenter.images import (
    PLANE_AXIS,
    display_slice,
    display_spacing,
    draw_overlay,
    largest_slice,
    list_nifti_cases,
    ras_spacing,
    read_hu,
    read_mask,
    to_picture,
    to_ras,
)

_SERVER: ThreadingHTTPServer | None = None
_CONFIG: dict[str, Path] | None = None


def _case_list() -> list[dict[str, object]]:
    assert _CONFIG is not None
    monai, radiologist = list_nifti_cases(_CONFIG["pred"]), list_nifti_cases(_CONFIG["ref"])
    return [
        {"id": case_id, "has_reference": case_id in radiologist}
        for case_id in list_nifti_cases(_CONFIG["ct"])
        if case_id in monai
    ]


@lru_cache(maxsize=3)
def _load_case(case_id: str) -> dict[str, object]:
    assert _CONFIG is not None
    ct_path = list_nifti_cases(_CONFIG["ct"])[case_id]
    radiologist_path = list_nifti_cases(_CONFIG["ref"]).get(case_id)
    affine = nib.load(ct_path).affine
    return {
        "ct": to_ras(read_hu(ct_path), affine),
        "pred": to_ras(read_mask(list_nifti_cases(_CONFIG["pred"])[case_id]), affine),
        "ref": to_ras(read_mask(radiologist_path), affine) if radiologist_path else None,
        "spacing": ras_spacing(affine),
    }


def _case_info(case_id: str) -> dict[str, object]:
    case = _load_case(case_id)
    monai, radiologist = case["pred"], case["ref"]
    marked = monai if radiologist is None else monai | radiologist
    return {
        "shape": monai.shape,
        "spacing": case["spacing"],
        "pred_voxels": int(monai.sum()),
        "has_reference": radiologist is not None,
        "best": {plane: largest_slice(marked, plane) for plane in PLANE_AXIS},
    }


def _slice_jpeg(query: dict[str, str]) -> bytes:
    case, plane = _load_case(query["case"]), query.get("plane", "axial")
    last = case["ct"].shape[PLANE_AXIS[plane]] - 1
    index = min(max(int(query.get("index", 0)), 0), last)
    show = {"pred": query.get("pred") != "0", "ref": query.get("ref") != "0"}
    masks = [
        display_slice(case[name], plane, index) if show[name] and case[name] is not None else None
        for name in ("ref", "pred")
    ]
    rgb = draw_overlay(
        display_slice(case["ct"], plane, index),
        *masks,
        window=(float(query.get("center", 40)), float(query.get("width", 400))),
        opacity=float(query.get("opacity", 0.45)),
    )
    buffer = io.BytesIO()
    to_picture(rgb, display_spacing(case["spacing"], plane), 900).save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


VIEWER_HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Canine spleen overlay viewer</title>
  <style>
    body { font-family: sans-serif; background:#111; color:#eee; margin:0; padding:16px; }
    .row { display:flex; gap:16px; align-items:flex-start; }
    .controls { width:320px; display:flex; flex-direction:column; gap:8px; }
    label { font-size:13px; color:#ccc; }
    select, input[type=range], input[type=number] { width:100%; }
    img { max-width:100%; background:#000; border:1px solid #333; }
    .stage { flex:1; }
    .meta { font-size:12px; color:#9ad; white-space:pre-wrap; }
    .legend span { display:inline-block; margin-right:12px; }
    .dot { display:inline-block; width:10px; height:10px; margin-right:4px; }
  </style>
</head>
<body>
  <h2>CT + MONAI spleen overlay</h2>
  <p class="legend">
    <span><i class="dot" style="background:red"></i>MONAI</span>
    <span><i class="dot" style="background:lime"></i>Radiologist</span>
    <span><i class="dot" style="background:yellow"></i>Overlap</span>
  </p>
  <div class="row">
    <div class="controls">
      <label>Case</label>
      <select id="case"></select>
      <label>Plane</label>
      <select id="plane">
        <option value="axial" selected>axial</option>
        <option value="coronal">coronal</option>
        <option value="sagittal">sagittal</option>
      </select>
      <label>Slice <span id="sliceLabel">0</span></label>
      <input id="slice" type="range" min="0" max="1" value="0" />
      <label>Window center <span id="centerLabel">40</span></label>
      <input id="center" type="range" min="-200" max="400" value="40" />
      <label>Window width <span id="widthLabel">400</span></label>
      <input id="width" type="range" min="50" max="2000" value="400" />
      <label>Mask opacity <span id="opacityLabel">0.45</span></label>
      <input id="opacity" type="range" min="0" max="100" value="45" />
      <label><input id="showPred" type="checkbox" checked /> Show MONAI</label>
      <label><input id="showRef" type="checkbox" checked /> Show radiologist</label>
      <div class="meta" id="meta"></div>
    </div>
    <div class="stage">
      <img id="view" alt="CT overlay" />
    </div>
  </div>
  <script>
    const caseSel = document.getElementById("case");
    const planeSel = document.getElementById("plane");
    const sliceEl = document.getElementById("slice");
    const centerEl = document.getElementById("center");
    const widthEl = document.getElementById("width");
    const opacityEl = document.getElementById("opacity");
    const showPred = document.getElementById("showPred");
    const showRef = document.getElementById("showRef");
    const img = document.getElementById("view");
    const meta = document.getElementById("meta");
    let info = null;
    let timer = null;

    function qs() {
      const p = new URLSearchParams({
        case: caseSel.value,
        plane: planeSel.value,
        index: sliceEl.value,
        center: centerEl.value,
        width: widthEl.value,
        opacity: (opacityEl.value / 100).toFixed(2),
        pred: showPred.checked ? "1" : "0",
        ref: showRef.checked ? "1" : "0",
      });
      return p.toString();
    }
    function refresh() {
      document.getElementById("sliceLabel").textContent = sliceEl.value;
      document.getElementById("centerLabel").textContent = centerEl.value;
      document.getElementById("widthLabel").textContent = widthEl.value;
      document.getElementById("opacityLabel").textContent = (opacityEl.value / 100).toFixed(2);
      img.src = "/slice?" + qs() + "&t=" + Date.now();
    }
    function debounced() {
      clearTimeout(timer);
      timer = setTimeout(refresh, 40);
    }
    async function loadCase() {
      const res = await fetch("/info?case=" + encodeURIComponent(caseSel.value));
      info = await res.json();
      const axis = {axial:2, coronal:1, sagittal:0}[planeSel.value];
      sliceEl.max = Math.max(0, info.shape[axis] - 1);
      sliceEl.value = info.best[planeSel.value];
      meta.textContent = [
        "shape " + info.shape.join(" x "),
        "spacing mm " + info.spacing.map(v => v.toFixed(2)).join(", "),
        "MONAI voxels " + info.pred_voxels,
        "radiologist " + (info.has_reference ? "yes" : "no"),
      ].join("\\n");
      refresh();
    }
    planeSel.addEventListener("change", loadCase);
    caseSel.addEventListener("change", loadCase);
    ["slice","center","width","opacity"].forEach(id => {
      document.getElementById(id).addEventListener("input", debounced);
    });
    showPred.addEventListener("change", refresh);
    showRef.addEventListener("change", refresh);
    document.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") {
        sliceEl.value = String(Math.max(0, Number(sliceEl.value) - 1));
        refresh();
      }
      if (event.key === "ArrowRight") {
        sliceEl.value = String(Math.min(Number(sliceEl.max), Number(sliceEl.value) + 1));
        refresh();
      }
    });
    img.addEventListener("wheel", (event) => {
      event.preventDefault();
      const delta = event.deltaY > 0 ? 1 : -1;
      const next = Math.max(0, Math.min(Number(sliceEl.max), Number(sliceEl.value) + delta));
      sliceEl.value = String(next);
      refresh();
    }, { passive: false });
    fetch("/cases").then(r => r.json()).then(rows => {
      rows.forEach(row => {
        const opt = document.createElement("option");
        opt.value = row.id;
        opt.textContent = row.id + (row.has_reference ? " [GT]" : "");
        caseSel.appendChild(opt);
      });
      if (rows.length) loadCase();
      else meta.textContent = "No CT/prediction pairs found.";
    });
  </script>
</body>
</html>
"""


class OverlayHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        query = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
        try:
            if path in {"/", "/index.html"}:
                self._send(200, VIEWER_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/cases":
                self._send(
                    200,
                    json.dumps(_case_list()).encode("utf-8"),
                    "application/json",
                )
                return
            if path == "/info":
                body = json.dumps(_case_info(query["case"])).encode("utf-8")
                self._send(200, body, "application/json")
                return
            if path == "/slice":
                self._send(200, _slice_jpeg(query), "image/jpeg")
                return
            self._send(404, b"not found", "text/plain")
        except Exception as exc:
            self._send(500, str(exc).encode("utf-8"), "text/plain")


def start_overlay_server(
    ct_dir: str | Path,
    pred_dir: str | Path,
    ref_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> str:
    """Start or reuse a localhost overlay viewer. Returns the viewer URL."""
    global _SERVER, _CONFIG
    _CONFIG = {
        "ct": Path(ct_dir),
        "pred": Path(pred_dir),
        "ref": Path(ref_dir),
    }
    _load_case.cache_clear()
    if _SERVER is not None:
        return f"http://{host}:{port}/"
    server = ThreadingHTTPServer((host, port), OverlayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _SERVER = server
    return f"http://{host}:{port}/"
