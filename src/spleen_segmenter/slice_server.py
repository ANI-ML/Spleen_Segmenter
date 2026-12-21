"""Local localhost viewer for CT + mask overlay (no Jupyter widgets)."""

from __future__ import annotations

import io
import json
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import nibabel as nib
import numpy as np
from PIL import Image

_SERVER: ThreadingHTTPServer | None = None
_CONFIG: dict[str, Path] | None = None


def _stem(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    return path.stem


def _index_dir(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        return {}
    indexed: dict[str, Path] = {}
    for path in (*directory.glob("*.nii"), *directory.glob("*.nii.gz")):
        indexed[_stem(path)] = path
    return indexed


def _case_list() -> list[dict[str, object]]:
    assert _CONFIG is not None
    cts = _index_dir(_CONFIG["ct"])
    preds = _index_dir(_CONFIG["pred"])
    refs = _index_dir(_CONFIG["ref"])
    rows = []
    for case_id in sorted(cts):
        if case_id not in preds:
            continue
        rows.append(
            {
                "id": case_id,
                "has_reference": case_id in refs,
            }
        )
    return rows


@lru_cache(maxsize=3)
def _load_case(case_id: str) -> dict[str, object]:
    assert _CONFIG is not None
    cts = _index_dir(_CONFIG["ct"])
    preds = _index_dir(_CONFIG["pred"])
    refs = _index_dir(_CONFIG["ref"])
    if case_id not in cts or case_id not in preds:
        raise KeyError(case_id)
    ct_img = nib.load(str(cts[case_id]))
    pred_img = nib.load(str(preds[case_id]))
    ct = np.asanyarray(ct_img.dataobj)
    pred = np.asanyarray(pred_img.dataobj) > 0
    if pred.shape != ct.shape:
        raise ValueError(f"{case_id} prediction shape {pred.shape} != CT {ct.shape}")
    ref = None
    if case_id in refs:
        ref_img = nib.load(str(refs[case_id]))
        ref = np.asanyarray(ref_img.dataobj) > 0
        if ref.shape != ct.shape:
            print(f"warning: {case_id} radiologist mask shape {ref.shape} != CT {ct.shape}")
            ref = None
    spacing = tuple(float(v) for v in ct_img.header.get_zooms()[:3])
    return {
        "ct": ct,
        "pred": pred,
        "ref": ref,
        "spacing": spacing,
        "shape": tuple(int(v) for v in ct.shape),
        "pred_voxels": int(pred.sum()),
    }


def _slice_2d(volume: np.ndarray, plane: str, index: int) -> np.ndarray:
    axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
    index = int(np.clip(index, 0, volume.shape[axis] - 1))
    if plane == "axial":
        sl = volume[:, :, index]
    elif plane == "coronal":
        sl = volume[:, index, :]
    else:
        sl = volume[index, :, :]
    return np.rot90(sl)


def _window_uint8(ct_slice: np.ndarray, center: float, width: float) -> np.ndarray:
    lower = center - width / 2
    upper = center + width / 2
    if upper <= lower:
        upper = lower + 1
    scaled = (np.clip(ct_slice, lower, upper) - lower) / (upper - lower)
    return (scaled * 255).astype(np.uint8)


def _compose_png(
    ct_slice: np.ndarray,
    pred_slice: np.ndarray | None,
    ref_slice: np.ndarray | None,
    *,
    center: float,
    width: float,
    opacity: float,
    show_pred: bool,
    show_ref: bool,
) -> bytes:
    gray = _window_uint8(ct_slice, center, width)
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    opacity = float(np.clip(opacity, 0, 1))
    ref = ref_slice if show_ref and ref_slice is not None else np.zeros(gray.shape, bool)
    pred = pred_slice if show_pred and pred_slice is not None else np.zeros(gray.shape, bool)
    for region, colour in (
        (ref & ~pred, (0, 255, 0)),
        (pred & ~ref, (255, 0, 0)),
        (ref & pred, (255, 255, 0)),
    ):
        rgb[region] = (1.0 - opacity) * rgb[region] + opacity * np.array(colour)
    image = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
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
                payload = _load_case(query["case"])
                shape = payload["shape"]
                pred = payload["pred"]
                if payload["ref"] is not None:
                    pred = pred | payload["ref"]
                if pred.any():
                    best = {
                        "sagittal": int(np.argmax(pred.sum(axis=(1, 2)))),
                        "coronal": int(np.argmax(pred.sum(axis=(0, 2)))),
                        "axial": int(np.argmax(pred.sum(axis=(0, 1)))),
                    }
                else:
                    best = {
                        "sagittal": shape[0] // 2,
                        "coronal": shape[1] // 2,
                        "axial": shape[2] // 2,
                    }
                self._send(
                    200,
                    json.dumps(
                        {
                            "shape": list(shape),
                            "spacing": list(payload["spacing"]),
                            "pred_voxels": payload["pred_voxels"],
                            "has_reference": payload["ref"] is not None,
                            "best": best,
                        }
                    ).encode("utf-8"),
                    "application/json",
                )
                return
            if path == "/slice":
                payload = _load_case(query["case"])
                plane = query.get("plane", "axial")
                index = int(query.get("index", "0"))
                ct_slice = _slice_2d(payload["ct"], plane, index)
                pred_slice = _slice_2d(payload["pred"], plane, index)
                ref_slice = (
                    _slice_2d(payload["ref"], plane, index)
                    if payload["ref"] is not None
                    else None
                )
                png = _compose_png(
                    ct_slice,
                    pred_slice,
                    ref_slice,
                    center=float(query.get("center", "40")),
                    width=float(query.get("width", "400")),
                    opacity=float(query.get("opacity", "0.45")),
                    show_pred=query.get("pred", "1") == "1",
                    show_ref=query.get("ref", "1") == "1",
                )
                self._send(200, png, "image/jpeg")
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
