"""Tile planning and stitching for model-based upscaling.

Everything here is pure (numpy / OpenCV / Pillow) so it can be tested without
the host. Coordinates in a :class:`TilePlan` are in *output* pixels; the model
receives the matching source region pre-resized to the tile's request size, so
each tile is "redraw this canvas sharper" rather than "invent a bigger image".

Pipeline per tile: model output -> resize to the tile box -> register to the
interpolated reference (SIFT/ECC affine, then smoothed optical flow) ->
per-tile colour fit -> regions whose layout still deviates fall
back to the reference. Neighbouring tiles are joined along a
minimum-difference seam inside their overlap, so text that two tiles redrew
slightly differently is cut around instead of cross-faded into a ghost; the
stitched image is finally anchored to the source's colours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


SIZE_MULTIPLE = 16
# GPT Image 2 rejects requests below this many pixels; smaller tiles are
# requested at the minimum and resized back.
MIN_REQUEST_PIXELS = 655_360
MAX_REQUEST_EDGE = 3840


def parse_size(text: str) -> Tuple[int, int]:
    clean = str(text).lower().replace("×", "x").strip()
    w, h = clean.split("x", 1)
    width, height = int(w), int(h)
    if width <= 0 or height <= 0:
        raise ValueError(f"无效尺寸: {text}")
    return width, height


@dataclass(frozen=True)
class Tile:
    row: int
    col: int
    x: int
    y: int
    w: int
    h: int
    request_w: int
    request_h: int

    @property
    def request_size(self) -> str:
        return f"{self.request_w}x{self.request_h}"


@dataclass
class TilePlan:
    src_w: int
    src_h: int
    out_w: int
    out_h: int
    tile_w: int
    tile_h: int
    overlap: int
    rows: int
    cols: int
    tiles: List[Tile] = field(default_factory=list)

    @property
    def scale_x(self) -> float:
        return self.out_w / self.src_w

    @property
    def scale_y(self) -> float:
        return self.out_h / self.src_h

    def source_box(self, tile: Tile) -> Tuple[float, float, float, float]:
        """The tile's region in source pixels (fractional)."""
        return (
            tile.x / self.scale_x,
            tile.y / self.scale_y,
            (tile.x + tile.w) / self.scale_x,
            (tile.y + tile.h) / self.scale_y,
        )


def _axis_positions(length: int, tile: int, overlap: int) -> Tuple[int, List[int]]:
    """Evenly spread tiles of ``tile`` px over ``length`` with at least ``overlap``."""
    if length <= tile:
        return length, [0]
    step = tile - overlap
    count = max(2, math.ceil((length - overlap) / step))
    span = length - tile
    return tile, [round(i * span / (count - 1)) for i in range(count)]


def _request_dims(w: int, h: int) -> Tuple[int, int]:
    """Size to ask the model for: ``w x h`` snapped to 16px and API limits."""
    rw = max(SIZE_MULTIPLE, round(w / SIZE_MULTIPLE) * SIZE_MULTIPLE)
    rh = max(SIZE_MULTIPLE, round(h / SIZE_MULTIPLE) * SIZE_MULTIPLE)
    if rw * rh < MIN_REQUEST_PIXELS:
        factor = math.sqrt(MIN_REQUEST_PIXELS / (rw * rh))
        rw = math.ceil(rw * factor / SIZE_MULTIPLE) * SIZE_MULTIPLE
        rh = math.ceil(rh * factor / SIZE_MULTIPLE) * SIZE_MULTIPLE
    if max(rw, rh) > MAX_REQUEST_EDGE:
        factor = MAX_REQUEST_EDGE / max(rw, rh)
        rw = max(SIZE_MULTIPLE, math.floor(rw * factor / SIZE_MULTIPLE) * SIZE_MULTIPLE)
        rh = max(SIZE_MULTIPLE, math.floor(rh * factor / SIZE_MULTIPLE) * SIZE_MULTIPLE)
    return rw, rh


def _window_mean(profile: np.ndarray, radius: int) -> np.ndarray:
    """``out[p]`` is the mean of ``profile`` over ``[p - radius, p + radius]`` (clipped), for p in 0..len."""
    n = len(profile)
    sums = np.concatenate(([0.0], np.cumsum(profile, dtype=np.float64)))
    p = np.arange(n + 1)
    lo, hi = np.clip(p - radius, 0, n), np.clip(p + radius, 0, n)
    return (sums[hi] - sums[lo]) / np.maximum(hi - lo, 1)


def plan_axis(
    length: int,
    tile: int,
    min_overlap: int,
    count: int,
    profile: np.ndarray,
    *,
    edge_guard: int,
    step: int = SIZE_MULTIPLE,
    min_ratio: float = 0.7,
    min_length: int = 0,
) -> Optional[List[Tuple[int, int]]]:
    """Place ``count`` spans of at most ``tile`` px over ``length`` so their ends avoid costly lines.

    ``profile[p]`` (``length`` values) is how bad a cut through line ``p`` is
    (the share of it covered by text, plus a little detail). Every interior
    span end is scored by the profile around it, and every overlap by its
    quietest line at least ``edge_guard`` px from both of its ends: that is
    where the seam can go without taking either tile's content from right
    next to its cut. Spans may shrink to ``min_ratio`` of ``tile``; a slight
    preference for full spans keeps them from shrinking for nothing, and
    none gets shorter than ``min_length``. Span
    lengths stay multiples of ``step`` (the model's size grid), so a tile
    never has to be resampled to fit its request.
    Returns ``(start, end)`` pairs, or None when no placement fits.
    """
    if count <= 1:
        return [(0, length)] if length <= tile else None
    tile = min(tile, length)
    t_min = max(min_overlap * 2 + step, int(tile * min_ratio), -(-min_length // step) * step)
    # Up to the shortest span: then the previous span always ends before this one does.
    ov_max = t_min - step
    if t_min > tile or ov_max < min_overlap:
        return None
    # Starts and ends on a grid from either side: the first spans from 0, the
    # last from ``length``, keeping every span a whole number of steps.
    pos = np.unique(np.concatenate((np.arange(0, length + 1, step), length - np.arange(0, length + 1, step))))
    edge = _window_mean(profile, 3)
    seam_line = _window_mean(profile, 2)
    inf = float("inf")
    size_weight = 0.05
    last_j = len(pos) - 1

    # f[j]: best cost of spans 0..layer with span ``layer`` ending at pos[j].
    f = np.full(len(pos), inf)
    for j, e in enumerate(pos):
        if t_min <= e <= tile and e < length and e % step == 0:
            f[j] = edge[e] + size_weight * (tile - e) / tile
    back: List[Dict[int, Tuple[int, int]]] = [{}]
    for layer in range(1, count):
        last = layer == count - 1
        # g[k]: best cost with span ``layer`` starting at pos[k], the previous one
        # ending min_overlap..ov_max past it.
        g = np.full(len(pos), inf)
        g_prev = np.full(len(pos), -1, np.int64)
        for k in range(1, last_j):
            s = int(pos[k])
            lo = int(np.searchsorted(pos, s + min_overlap))
            hi = int(np.searchsorted(pos, s + ov_max, side="right"))
            for j in range(lo, min(hi, last_j)):
                if f[j] == inf:
                    continue
                a, b = s + edge_guard, int(pos[j]) - edge_guard
                seam = float(seam_line[a:b + 1].min()) if b >= a else 1.0
                cost = f[j] + seam
                if cost < g[k]:
                    g[k], g_prev[k] = cost, j
        f_new = np.full(len(pos), inf)
        layer_back: Dict[int, Tuple[int, int]] = {}
        for j in ([last_j] if last else range(1, last_j)):
            e = int(pos[j])
            lo = int(np.searchsorted(pos, e - tile))
            hi = int(np.searchsorted(pos, e - t_min, side="right"))
            best, arg = inf, -1
            for k in range(max(1, lo), hi):
                if g[k] == inf or (e - int(pos[k])) % step:
                    continue
                cost = g[k] + edge[int(pos[k])] + size_weight * (tile - (e - int(pos[k]))) / tile
                if cost < best:
                    best, arg = cost, k
            if arg < 0:
                continue
            f_new[j] = best + (0.0 if last else edge[e])
            layer_back[j] = (arg, int(g_prev[arg]))
        f = f_new
        back.append(layer_back)
    if f[last_j] == inf:
        return None
    spans: List[Tuple[int, int]] = []
    j = last_j
    for layer in range(count - 1, 0, -1):
        k, prev = back[layer][j]
        spans.append((int(pos[k]), int(pos[j])))
        j = prev
    spans.append((0, int(pos[j])))
    return spans[::-1]


def _profile(values: np.ndarray, length: int) -> np.ndarray:
    """Resample a source-pixel profile to ``length`` output pixels."""
    src = np.arange(len(values)) + 0.5
    out = (np.arange(length) + 0.5) * len(values) / length
    return np.interp(out, src, values).astype(np.float32)


def plan_tiles(
    src_w: int,
    src_h: int,
    scale: float,
    tile_sizes: Sequence[str],
    overlap_ratio: float,
    cost: Optional[np.ndarray] = None,
    edge_guard: int = 0,
) -> TilePlan:
    """Pick the sweet-spot tile size that covers the output with the fewest tiles.

    Without ``cost`` tiles are spread evenly; ties prefer the plan whose
    tightest overlap is widest (easier seams), then the one asking the model
    for fewer pixels. With ``cost`` (per source pixel, how bad a tile edge
    through it is; see :func:`textmap.cut_cost`) rows are placed so their
    edges miss text lines, each row places its own columns the same way
    (columns of different rows need not line up), and among plans with the
    fewest tiles the one cutting the least text wins.
    """
    if src_w <= 0 or src_h <= 0:
        raise ValueError("图片尺寸无效")
    out_w = max(1, round(src_w * scale))
    out_h = max(1, round(src_h * scale))
    overlap_ratio = min(max(overlap_ratio, 0.02), 0.45)

    best: Optional[Tuple[tuple, TilePlan]] = None
    for size in tile_sizes:
        tw, th = parse_size(size)
        overlap = max(SIZE_MULTIPLE, round(min(tw, th) * overlap_ratio))
        real_w, xs = _axis_positions(out_w, tw, overlap)
        real_h, ys = _axis_positions(out_h, th, overlap)
        rw, rh = _request_dims(real_w, real_h)
        tiles = [
            Tile(row=r, col=c, x=x, y=y, w=real_w, h=real_h, request_w=rw, request_h=rh)
            for r, y in enumerate(ys)
            for c, x in enumerate(xs)
        ]
        overlaps = [real_w - (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
        overlaps += [real_h - (ys[i + 1] - ys[i]) for i in range(len(ys) - 1)]
        min_overlap = min(overlaps) if overlaps else 0
        plan = TilePlan(
            src_w=src_w, src_h=src_h, out_w=out_w, out_h=out_h,
            tile_w=real_w, tile_h=real_h, overlap=overlap,
            rows=len(ys), cols=len(xs), tiles=tiles,
        )
        cut = 0.0
        if cost is not None and len(tiles) > 1:
            placed = _place_by_cost(plan, cost, edge_guard)
            if placed is not None:
                plan, cut = placed
        key = (len(tiles), round(cut, 2), -min_overlap, rw * rh * len(tiles))
        if best is None or key < best[0]:
            best = (key, plan)
    if best is None:
        raise ValueError("没有配置可用的切块尺寸")
    return best[1]


def _place_by_cost(plan: TilePlan, cost: np.ndarray, edge_guard: int) -> Optional[Tuple[TilePlan, float]]:
    """Move the even grid's rows, then each row's own columns, onto cheap lines (same tile count).

    Returns the plan and how much text its edges still cut, or None when
    the tiles cannot be moved (the even grid then stays).
    """
    sh, sw = cost.shape
    guard = min(edge_guard, plan.overlap // 3)
    row_profile = _profile(cost.mean(axis=1), plan.out_h)
    # A tile below the model's minimum request gets drawn larger and resampled back: shrink no further than that.
    rows = plan_axis(
        plan.out_h, plan.tile_h, plan.overlap, plan.rows, row_profile, edge_guard=guard,
        min_length=-(-MIN_REQUEST_PIXELS // plan.tile_w),
    )
    if rows is None:
        return None
    total = _cut_cost(rows, row_profile, plan.out_h)
    tiles: List[Tile] = []
    for r, (y0, y1) in enumerate(rows):
        s0 = min(sh - 1, int(y0 * sh / plan.out_h))
        s1 = max(s0 + 1, int(math.ceil(y1 * sh / plan.out_h)))
        col_profile = _profile(cost[s0:s1].mean(axis=0), plan.out_w)
        cols = plan_axis(
            plan.out_w, plan.tile_w, plan.overlap, plan.cols, col_profile, edge_guard=guard,
            min_length=-(-MIN_REQUEST_PIXELS // (y1 - y0)),
        )
        if cols is None:
            return None
        total += _cut_cost(cols, col_profile, plan.out_w) * (y1 - y0) / plan.out_h
        for c, (x0, x1) in enumerate(cols):
            rw, rh = _request_dims(x1 - x0, y1 - y0)
            tiles.append(Tile(row=r, col=c, x=x0, y=y0, w=x1 - x0, h=y1 - y0, request_w=rw, request_h=rh))
    placed = TilePlan(
        src_w=plan.src_w, src_h=plan.src_h, out_w=plan.out_w, out_h=plan.out_h,
        tile_w=plan.tile_w, tile_h=plan.tile_h, overlap=plan.overlap,
        rows=plan.rows, cols=plan.cols, tiles=tiles,
    )
    return placed, total


def _cut_cost(spans: Sequence[Tuple[int, int]], profile: np.ndarray, length: int) -> float:
    """How much text the interior ends of ``spans`` cut through."""
    edge = _window_mean(profile, 3)
    cuts = [s for s, _ in spans if s > 0] + [e for _, e in spans if e < length]
    return float(sum(edge[p] for p in cuts))


# ---------------------------------------------------------------- per tile


def to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32)


def to_image(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.rint(array), 0, 255).astype(np.uint8), "RGB")


def _small_size(h: int, w: int, limit: int) -> Tuple[float, Tuple[int, int]]:
    factor = min(1.0, limit / max(h, w))
    return factor, (max(8, round(w * factor)), max(8, round(h * factor)))


def _gray_u8(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    gray = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _plausible(warp: np.ndarray, w: int, h: int, max_shift_ratio: float, max_zoom_dev: float) -> bool:
    linear = warp[:, :2].astype(np.float64)
    singular = np.linalg.svd(linear, compute_uv=False)
    if singular.min() < 1 - max_zoom_dev or singular.max() > 1 + max_zoom_dev:
        return False
    # Where the tile centre lands tells the shift independent of zoom.
    centre = np.array([w / 2, h / 2])
    moved = linear @ centre + warp[:, 2] - centre
    return abs(moved[0]) <= w * max_shift_ratio and abs(moved[1]) <= h * max_shift_ratio


def _inner_mask(shape: Tuple[int, int], ratio: float = 0.06) -> np.ndarray:
    """Everything but a band along the four edges, where the model handles cut content worst."""
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    by, bx = int(round(h * ratio)), int(round(w * ratio))
    mask[by:h - by, bx:w - bx] = 255
    return mask


def _feature_warp(ref_g: np.ndarray, tile_g: np.ndarray) -> Optional[np.ndarray]:
    """Affine ref->tile from SIFT matches; robust to large shifts and zoom."""
    try:
        sift = cv2.SIFT_create(nfeatures=4000)
    except (AttributeError, cv2.error):
        return None
    # Matches are taken from the reference's interior: next to a cut the
    # model stretches or finishes half-seen content, which reads as zoom.
    kp_r, des_r = sift.detectAndCompute(ref_g, _inner_mask(ref_g.shape))
    kp_t, des_t = sift.detectAndCompute(tile_g, None)
    if des_r is None or des_t is None or len(kp_r) < 8 or len(kp_t) < 8:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_r, des_t, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
    if len(good) < 12:
        return None
    src = np.float32([kp_r[m.queryIdx].pt for m in good])
    dst = np.float32([kp_t[m.trainIdx].pt for m in good])
    warp, inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=4000)
    if warp is None or inliers is None or int(inliers.sum()) < 10:
        return None
    return warp.astype(np.float32)


def _ecc_warp(ref_g: np.ndarray, tile_g: np.ndarray, init: np.ndarray) -> Optional[np.ndarray]:
    blur = lambda g: cv2.GaussianBlur(g.astype(np.float32) / 255.0, (0, 0), 1.5)
    warp = init.astype(np.float32).copy()
    try:
        _, warp = cv2.findTransformECC(
            blur(ref_g), blur(tile_g), warp, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), _inner_mask(ref_g.shape), 5,
        )
    except cv2.error:
        return None
    return warp


def _local_flow(aligned: np.ndarray, reference: np.ndarray, max_ratio: float, min_median_px: float = 3.0) -> np.ndarray:
    """Correct smooth local drift (elements nudged by a few pixels) with optical flow.

    Applied only when the tile as a whole has drifted (median displacement
    of at least ``min_median_px``). On a tile that is in place, the flow is
    near zero almost everywhere and spikes only where the model rewrote
    glyphs or on flat areas; warping by that would bend the corrected text.
    The flow is blurred heavily so it moves whole elements, not strokes.
    """
    h, w = reference.shape[:2]
    factor, small = _small_size(h, w, 768)
    ref_g = _gray_u8(reference, small)
    tile_g = _gray_u8(aligned, small)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(ref_g, tile_g, None)
    sigma = max(small) / 40
    flow = cv2.GaussianBlur(flow, (0, 0), sigma)
    limit = max_ratio * max(small)
    magnitude = np.linalg.norm(flow, axis=2, keepdims=True)
    flow = flow * np.minimum(1.0, limit / (magnitude + 1e-6))
    flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) / factor
    if float(np.median(np.linalg.norm(flow, axis=2))) < min_median_px:
        return aligned
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(aligned, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def align_to_reference(
    tile: np.ndarray,
    reference: np.ndarray,
    *,
    max_shift_ratio: float = 0.2,
    max_zoom_dev: float = 0.2,
    local: bool = True,
) -> Tuple[np.ndarray, bool]:
    """Undo the shift, zoom and local drift image models add when redrawing a tile.

    A global affine comes from SIFT matches (refined by ECC), falling back to
    ECC alone on tiles without features; optical flow then corrects smooth
    local drift. Returns ``(tile, ok)``; ``ok`` is False when a textured tile
    could not be registered, and the tile comes back unwarped.
    """
    h, w = reference.shape[:2]
    factor, small = _small_size(h, w, 1024)
    ref_g = _gray_u8(reference, small)
    # Nearly blank tiles have nothing to lock onto, and nothing to misplace.
    if float(ref_g.std()) < 5.0:
        return tile, True
    tile_g = _gray_u8(tile, small)

    sw, sh = small
    warp = _feature_warp(ref_g, tile_g)
    if warp is not None and _plausible(warp, sw, sh, max_shift_ratio, max_zoom_dev):
        refined = _ecc_warp(ref_g, tile_g, warp)
        if refined is not None and _plausible(refined, sw, sh, max_shift_ratio, max_zoom_dev):
            warp = refined
    else:
        warp = _ecc_warp(ref_g, tile_g, np.eye(2, 3, dtype=np.float32))
    if warp is None or not _plausible(warp, sw, sh, max_shift_ratio, max_zoom_dev):
        return tile, False

    full = warp.copy()
    full[:, 2] /= factor
    if _negligible(full, w, h):
        # GPT Image usually keeps the canvas; resampling a tile that is
        # already in place only softens it.
        return tile, True
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    aligned = cv2.warpAffine(tile, full, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    # Where the model's canvas does not reach (it zoomed in or shifted), take
    # the original rather than a mirrored copy of the tile's edge: mirrored
    # strokes read as stretched glyphs right where neighbouring tiles meet.
    covered = cv2.warpAffine(np.ones((h, w), np.float32), full, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    outside = 1.0 - np.clip(covered, 0.0, 1.0)
    if outside.any():
        aligned = aligned * (1 - outside[..., None]) + reference * outside[..., None]
    if local:
        aligned = _local_flow(aligned, reference, max_ratio=0.03)
    return aligned, True


def _negligible(warp: np.ndarray, w: int, h: int, tolerance_px: float = 1.0) -> bool:
    """Whether the warp moves every corner of the tile by less than ``tolerance_px``."""
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float64)
    moved = corners @ warp[:, :2].T.astype(np.float64) + warp[:, 2].astype(np.float64)
    return float(np.abs(moved - corners).max()) < tolerance_px


def deviation_mask(
    tile: np.ndarray, reference: np.ndarray, scale: float, threshold: float, min_area: float = 0.01,
) -> Tuple[np.ndarray, float]:
    """Where the redrawn tile no longer matches the layout of the original.

    Compares structure, not intensity: local zero-mean normalised correlation
    on coarse greyscale copies (below glyph detail). A brighter sky or richer
    colours keep a high correlation; content that moved, vanished or appeared
    does not. ``threshold`` (0~100) is how low the correlation may drop, in
    percent, before a region counts. Only regions covering at least
    ``min_area`` of the tile are returned, as a weight for the reference
    (1 = use the reference), with the share of the tile that deviates.
    """
    h, w = reference.shape[:2]
    factor = 1.0 / max(2.0, 2.0 * scale)
    size = (max(16, round(w * factor)), max(16, round(h * factor)))
    a = cv2.resize(cv2.cvtColor(np.clip(tile, 0, 255).astype(np.float32), cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.cvtColor(np.clip(reference, 0, 255).astype(np.float32), cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA)
    sigma = 6.0
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)
    ma, mb = blur(a), blur(b)
    va = np.maximum(blur(a * a) - ma * ma, 0)
    vb = np.maximum(blur(b * b) - mb * mb, 0)
    cov = blur(a * b) - ma * mb
    textured_a, textured_b = va > 25.0, vb > 25.0  # local std above 5 grey levels
    ncc = cov / np.sqrt(np.maximum(va * vb, 1e-6))
    min_corr = 1.0 - float(threshold) / 100.0
    bad = np.where(
        textured_a & textured_b,
        ncc < min_corr,
        # Texture on one side only: something appeared or vanished. Flat on
        # both sides is fine whatever the shade.
        textured_a != textured_b,
    ).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bad, connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area * bad.size
    bad = keep[labels].astype(np.uint8)
    ratio = float(bad.mean())
    if not ratio:
        return np.zeros((h, w), np.float32), 0.0
    mask = cv2.resize(bad.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    grow = max(3, int(round(4 * scale)) | 1)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    # A narrow edge: a wide blend would overlay two versions of the content.
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, scale))
    return np.clip(mask * 2.0, 0, 1), ratio


def anchor_to_source(output: np.ndarray, source: np.ndarray, strength: float, iterations: int = 2) -> np.ndarray:
    """Make the result agree with the original once scaled back down.

    Back-projects the heavily smoothed difference between the source and the
    downscaled result. Only broad colour and brightness move, which removes
    tile-to-tile colour steps, including on flat backgrounds where seams have
    nothing else to hide behind.
    """
    if strength <= 0:
        return output
    sh, sw = source.shape[:2]
    oh, ow = output.shape[:2]
    result = output.astype(np.float32)
    for _ in range(max(1, iterations)):
        down = cv2.resize(result, (sw, sh), interpolation=cv2.INTER_AREA)
        # Smoothed well past glyph size: only colour and brightness move, so
        # the source's garbled strokes are not painted back over fixed text.
        residual = cv2.GaussianBlur(source - down, (0, 0), 16.0)
        result = result + cv2.resize(residual, (ow, oh), interpolation=cv2.INTER_CUBIC) * float(min(strength, 1.0))
    return result


def match_colour(tile: np.ndarray, reference: np.ndarray, strength: float) -> np.ndarray:
    """Undo a colour cast the model put on the whole tile.

    Fits one gain and offset per channel (reference ~ gain * tile + offset)
    on blurred copies, ignoring pixels where the content differs (redrawn
    text, fixed details), and applies it to the tile. A global fit cannot
    paint the original's content back the way a per-pixel low-frequency
    correction does.
    """
    if strength <= 0:
        return tile
    t = cv2.GaussianBlur(tile, (0, 0), 3.0).reshape(-1, 3)
    r = cv2.GaussianBlur(reference, (0, 0), 3.0).reshape(-1, 3)
    step = max(1, len(t) // 200_000)
    t, r = t[::step].astype(np.float64), r[::step].astype(np.float64)
    keep = np.ones(len(t), bool)
    gains, offsets = np.ones(3), np.zeros(3)
    for _ in range(3):
        for c in range(3):
            x, y = t[keep, c], r[keep, c]
            if x.size < 100 or x.std() < 1.0:
                gains[c], offsets[c] = 1.0, float(np.median(y - x)) if x.size else 0.0
                continue
            gains[c], offsets[c] = np.polyfit(x, y, 1)
        residual = np.abs(r - (t * gains + offsets)).mean(axis=1)
        keep = residual <= max(4.0, np.percentile(residual, 70))
    gains = np.clip(gains, 0.8, 1.25)
    offsets = np.clip(offsets, -40, 40)
    corrected = tile * gains + offsets
    k = float(min(strength, 1.0))
    return tile * (1 - k) + corrected * k


# ---------------------------------------------------------------- stitching

# Seam costs are in summed RGB differences (0..765 per pixel).
TEXT_NEAR_EDGE_COST = 200.0
"""Per text pixel a seam would take from within ``edge_guard`` of its tile's cut."""
TEXT_CROSS_COST = 40.0
"""Per text pixel the seam itself runs through (prefer gaps between characters and lines)."""


def _seam_mask(
    a: np.ndarray,
    b: np.ndarray,
    feather: float,
    ref: Optional[np.ndarray] = None,
    text: Optional[np.ndarray] = None,
    edge_guard: int = 0,
) -> np.ndarray:
    """Weights for ``b`` over a left/right overlap (``a`` left, ``b`` right).

    Finds the top-to-bottom path where the two tiles agree most (dynamic
    programming, as in image quilting), keeps the seam off the overlap edges,
    then softens it by ``feather`` px.

    With ``text`` (the overlap's text mask) the seam also keeps text that sits
    close to a tile's cut out of that tile: ``a`` ends at the overlap's right
    edge and ``b`` starts at its left edge, and a model handed half a glyph
    at its cut tends to stretch or finish it. Text within ``edge_guard`` px
    of ``a``'s edge left of the seam, or of ``b``'s edge right of it, costs
    for every such pixel in the row, so the path goes around those glyphs
    through a gap and takes them from the tile that saw them whole.
    """
    h, ov = a.shape[:2]
    if ov <= 2:
        return np.ones((h, ov), np.float32) * (np.arange(ov) >= ov / 2)
    diff = np.abs(a - b).sum(axis=2)
    if ref is not None:
        # Prefer cutting where both tiles also agree with the original layout.
        diff += 0.5 * (np.abs(a - ref).sum(axis=2) + np.abs(b - ref).sum(axis=2))
    diff = cv2.blur(diff, (5, 5))
    if text is not None and edge_guard > 0 and text.any():
        col = np.arange(ov, dtype=np.float32)
        risk_a = text * np.clip(1.0 - (ov - 1 - col) / edge_guard, 0.0, 1.0)[None, :]
        risk_b = text * np.clip(1.0 - col / edge_guard, 0.0, 1.0)[None, :]
        # Seam at column j: a supplies columns 0..j, b supplies j+1..ov-1.
        take_a = np.cumsum(risk_a, axis=1)
        take_b = risk_b.sum(axis=1, keepdims=True) - np.cumsum(risk_b, axis=1)
        diff = diff + TEXT_NEAR_EDGE_COST * (take_a + take_b) + TEXT_CROSS_COST * text
    margin = min(ov // 2 - 1, max(2, int(math.ceil(feather * 2))))
    if margin > 0:
        diff[:, :margin] += 1e6
        diff[:, ov - margin:] += 1e6

    cost = diff.copy()
    back = np.zeros((h, ov), np.int8)
    for i in range(1, h):
        prev = cost[i - 1]
        left = np.concatenate(([np.inf], prev[:-1]))
        right = np.concatenate((prev[1:], [np.inf]))
        stacked = np.stack([left, prev, right])
        choice = np.argmin(stacked, axis=0)
        cost[i] += stacked[choice, np.arange(ov)]
        back[i] = choice - 1

    seam = np.empty(h, np.int64)
    seam[-1] = int(np.argmin(cost[-1]))
    for i in range(h - 1, 0, -1):
        seam[i - 1] = seam[i] + back[i, seam[i]]

    mask = (np.arange(ov)[None, :] > seam[:, None]).astype(np.float32)
    if feather > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather)
        mask[:, :1] = 0.0
        mask[:, -1:] = 1.0
    return mask


TextLookup = Callable[[int, int], np.ndarray]
"""``(start, end)`` along the strip -> its text mask over those columns (strip height x width)."""


def _stitch_horizontal(
    parts: Sequence[np.ndarray],
    xs: Sequence[int],
    width: int,
    feather: float,
    ref: Optional[np.ndarray] = None,
    text: Optional[TextLookup] = None,
    edge_guard: int = 0,
) -> np.ndarray:
    h = parts[0].shape[0]
    canvas = np.zeros((h, width, parts[0].shape[2]), np.float32)
    end = 0
    for part, x in zip(parts, xs):
        pw = part.shape[1]
        ov = max(0, end - x)
        if ov:
            ref_ov = ref[:, x:end] if ref is not None else None
            text_ov = text(x, end) if text is not None else None
            mask = _seam_mask(canvas[:, x:end], part[:, :ov], feather, ref_ov, text_ov, edge_guard)[..., None]
            canvas[:, x:end] = canvas[:, x:end] * (1 - mask) + part[:, :ov] * mask
        canvas[:, x + ov:x + pw] = part[:, ov:]
        end = x + pw
    return canvas


TextMask = Callable[[Tuple[int, int, int, int]], np.ndarray]
"""Output-pixel box ``(x0, y0, x1, y1)`` -> text mask of that region (0/1, rows x columns)."""


def tone_offset(tile: np.ndarray, reference: np.ndarray, sigma: float) -> np.ndarray:
    """How much brighter or darker, on a scale far above glyphs, a tile is than the original."""
    h, w = reference.shape[:2]
    small = (max(1, round(w / 8)), max(1, round(h / 8)))
    offset = cv2.resize(tile - reference, small, interpolation=cv2.INTER_AREA)
    offset = cv2.GaussianBlur(offset, (0, 0), max(1.0, sigma / 8), borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(offset, (w, h), interpolation=cv2.INTER_LINEAR)


def blend_tones(plan: TilePlan, offsets: Iterable[np.ndarray]) -> np.ndarray:
    """One smooth tone for the whole canvas: tiles fade into each other over their full overlap.

    Every tile is drawn on a slightly different white. Glyphs need a hard
    seam (a wide one shows them twice), but on a flat background that hard
    seam is a visible step; the tone alone can be blended as wide as the
    tiles overlap.
    """
    total = np.zeros((plan.out_h, plan.out_w, 3), np.float32)
    weights = np.zeros((plan.out_h, plan.out_w, 1), np.float32)

    def ramp(n: int, fade_in: bool, fade_out: bool) -> np.ndarray:
        reach = max(1, min(plan.overlap, n // 2))
        pos = np.arange(n, dtype=np.float32) + 0.5
        r = np.ones(n, np.float32)
        if fade_in:
            r = np.minimum(r, pos / reach)
        if fade_out:
            r = np.minimum(r, (n - pos) / reach)
        return r

    for tile, offset in zip(plan.tiles, offsets):
        weight = (
            ramp(tile.h, tile.y > 0, tile.y + tile.h < plan.out_h)[:, None]
            * ramp(tile.w, tile.x > 0, tile.x + tile.w < plan.out_w)[None, :]
        )[..., None]
        area = (slice(tile.y, tile.y + tile.h), slice(tile.x, tile.x + tile.w))
        total[area] += offset * weight
        weights[area] += weight
    total /= np.maximum(weights, 1e-6)
    return total


def stitch(
    plan: TilePlan,
    tiles: Sequence[np.ndarray],
    feather: float = 6.0,
    reference: Optional[np.ndarray] = None,
    text: Optional[TextMask] = None,
    edge_guard: int = 0,
) -> np.ndarray:
    """Join tiles (in ``plan.tiles`` order) into the full output image.

    Each row is joined left to right (rows may place their columns
    differently), then the rows top to bottom. With ``reference`` (the
    interpolated original) seams avoid places where a tile departs from the
    original layout; with ``text`` they keep glyphs near a tile's cut out of
    that tile (see :func:`_seam_mask`).
    """
    rows: Dict[int, List[Tuple[Tile, np.ndarray]]] = {}
    for tile, arr in zip(plan.tiles, tiles):
        rows.setdefault(tile.row, []).append((tile, arr))
    strips, ys = [], []
    for r in sorted(rows):
        row = sorted(rows[r], key=lambda item: item[0].x)
        y0, h = row[0][0].y, row[0][0].h
        lookup = None
        if text is not None:
            lookup = lambda x0, x1, y0=y0, h=h: text((x0, y0, x1, y0 + h))
        strips.append(_stitch_horizontal(
            [arr for _, arr in row], [t.x for t, _ in row], plan.out_w, feather,
            reference[y0:y0 + h] if reference is not None else None, lookup, edge_guard,
        ))
        ys.append(y0)
    # Rows are joined the same way on transposed strips.
    lookup_t = None
    if text is not None:
        lookup_t = lambda y0, y1: text((0, y0, plan.out_w, y1)).T
    joined = _stitch_horizontal(
        [s.transpose(1, 0, 2) for s in strips], ys, plan.out_h, feather,
        reference.transpose(1, 0, 2) if reference is not None else None, lookup_t, edge_guard,
    )
    return joined.transpose(1, 0, 2)
