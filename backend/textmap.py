"""Where the text is, so tile edges and seams can stay off it.

A tile edge that runs through a line of text hands the model half a glyph,
and image models tend to "finish" it: the cut glyph comes back stretched or
squeezed, and the seam then carries that distortion into the output. The
text lines are found once on the source with a small DB text detector
(PP-OCRv3 detection, ONNX, run through OpenCV's DNN module, no extra
dependency). Without the model, or if detection fails, the map is empty and
tile planning falls back to plain edge energy.

Polygons are kept in source pixels; ``mask`` rasterises any output-pixel
region on demand, so a large output never needs a full-size text mask.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.logger import setup_logger


logger = setup_logger(__name__)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "text_det_ppocrv3.onnx"
# Long side the detector sees; PP-OCR det wants multiples of 32.
DETECT_LONG_SIDE = 1280
_MEAN = (122.67891434, 116.66876762, 104.00698793)

_lock = threading.Lock()
_model = None
_model_failed = False


Box = Tuple[int, int, int, int]


@dataclass
class TextMap:
    src_w: int
    src_h: int
    polygons: List[np.ndarray] = field(default_factory=list, repr=False)
    """Text line outlines (float32, k x 2) in source pixels, padded a little."""
    line_height: float = 0.0
    """Median height of the detected lines, in source pixels (0 when there is no text)."""

    def __bool__(self) -> bool:
        return bool(self.polygons)

    def mask(self, box: Box, scale_x: float, scale_y: float) -> np.ndarray:
        """Text coverage (0/1 float32) of the output-pixel region ``box``."""
        x0, y0, x1, y1 = box
        out = np.zeros((max(0, y1 - y0), max(0, x1 - x0)), np.uint8)
        if not self.polygons or out.size == 0:
            return out.astype(np.float32)
        shift = np.float32([x0, y0])
        scale = np.float32([scale_x, scale_y])
        polys = []
        for poly in self.polygons:
            pts = poly * scale - shift
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            if hi[0] < 0 or hi[1] < 0 or lo[0] >= out.shape[1] or lo[1] >= out.shape[0]:
                continue
            polys.append(np.round(pts).astype(np.int32))
        if polys:
            cv2.fillPoly(out, polys, 1)
        return out.astype(np.float32)

    def source_mask(self) -> np.ndarray:
        return self.mask((0, 0, self.src_w, self.src_h), 1.0, 1.0)


def _load_model():
    global _model, _model_failed
    if _model is not None or _model_failed:
        return _model
    try:
        model = cv2.dnn_TextDetectionModel_DB(str(MODEL_PATH))
        model.setBinaryThreshold(0.3).setPolygonThreshold(0.5).setMaxCandidates(1000).setUnclipRatio(1.6)
        _model = model
    except Exception as e:  # missing file, OpenCV without DNN, ...
        _model_failed = True
        logger.warning(f"[图片放大] 文字检测模型加载失败，切块不再避开文字: {e}")
    return _model


def detect_text(image: Image.Image) -> TextMap:
    """Find the text lines of ``image``; an empty map when the detector is unavailable."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    empty = TextMap(src_w=w, src_h=h)
    with _lock:
        model = _load_model()
        if model is None:
            return empty
        factor = min(1.0, DETECT_LONG_SIDE / max(w, h))
        dw = max(32, int(round(w * factor / 32)) * 32)
        dh = max(32, int(round(h * factor / 32)) * 32)
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        try:
            model.setInputParams(1.0 / 255.0, (dw, dh), _MEAN)
            quads, _ = model.detect(bgr)
        except Exception as e:
            logger.warning(f"[图片放大] 文字检测失败，切块不再避开文字: {e}")
            return empty
    polygons: List[np.ndarray] = []
    heights: List[float] = []
    for quad in quads:
        pts = np.asarray(quad, np.float32).reshape(-1, 2)
        if len(pts) < 3:
            continue
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
        short = float(min(rw, rh))
        if short < 2:
            continue
        heights.append(short)
        # A little air around the line: descenders, accents, the detector's tight fit.
        pad = 0.15 * short
        rect = ((cx, cy), (rw + 2 * pad, rh + 2 * pad), angle)
        polygons.append(cv2.boxPoints(rect).astype(np.float32))
    line_height = float(np.median(heights)) if heights else 0.0
    return TextMap(src_w=w, src_h=h, polygons=polygons, line_height=line_height)


def cut_cost(image: Image.Image, text: Optional[TextMap], text_weight: float = 1.0) -> np.ndarray:
    """Per source pixel, how bad it is for a tile edge to run through it.

    Text counts fully; other detail (photos, icons) a little, so that among
    text-free lines the flattest one wins.
    """
    gray = np.asarray(image.convert("L"), np.float32)
    energy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    energy = cv2.GaussianBlur(energy, (0, 0), 1.5)
    norm = float(np.percentile(energy, 99)) or 1.0
    cost = 0.25 * np.clip(energy / norm, 0.0, 1.0)
    if text:
        cost += text_weight * text.source_mask()
    return cost.astype(np.float32)
