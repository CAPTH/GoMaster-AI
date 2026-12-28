"""Screen Go board detection: deskew, grid fitting, and stone classification."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from engine.board import BLACK, EMPTY, WHITE, Board


@dataclass
class DetectionResult:
    board: Board
    intersections: np.ndarray  # (size, size, 2) absolute screen coordinates [y][x]
    confidence: float
    spacing: float
    debug: np.ndarray | None  # optional RGB annotated crop
    line_score: float = 0.0
    last_move: tuple[int, int] | None = None  # grid (x, y) of the red last-move marker


def _smooth_1d(v: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    k = max(3, int(round(sigma * 6)) | 1)
    x = np.arange(k) - k // 2
    kk = np.exp(-0.5 * (x / sigma) ** 2)
    kk /= kk.sum()
    return np.convolve(v, kk, mode="same")


def _estimate_period(proj: np.ndarray, lo: float, hi: float) -> float | None:
    """Estimate dominant grid period via autocorrelation within [lo, hi]."""
    p = proj - proj.mean()
    if len(p) < 8 or hi <= lo:
        return None
    ac = np.correlate(p, p, mode="full")[len(p) - 1:]
    ac = ac / (ac[0] + 1e-6)
    lags = np.arange(len(ac), dtype=np.float32)
    mask = (lags >= lo) & (lags <= hi)
    if not mask.any():
        return None
    sub = lags[mask]
    peak = float(sub[int(np.argmax(ac[mask]))])
    return peak if ac[int(peak)] > 0.12 else None


def _fit_grid_projection(proj: np.ndarray, n: int, s_range: tuple[float, float],
                         step_s: float = 0.5, step_o: float = 0.5) -> tuple[float, float, float]:
    """Fit n equally spaced lines to a 1D darkness projection. Returns (offset, spacing, score)."""
    s_min, s_max = s_range
    margin = 3.0
    best = (-1e9, 0.0, 0.0)
    # Pre-interpolate onto a fine grid once, then sample with integer indexing
    # (orders of magnitude faster than calling np.interp per candidate spacing).
    fine_step = 0.25
    fine = np.interp(np.arange(0.0, len(proj) - 1.0, fine_step), np.arange(len(proj), dtype=np.float32), proj)
    fmax = len(fine) - 1
    steps = np.arange(n, dtype=np.float32)
    for s in np.arange(max(4.0, s_min), max(4.5, s_max), step_s):
        span = s * (n - 1)
        if span > len(proj) - 2 * margin:
            continue
        lo = max(0.0, margin - 4.0)
        hi = len(proj) - 1 - margin - span + 1.0
        if hi <= lo:
            continue
        offsets = np.arange(lo, hi, step_o)
        base = np.round((offsets[:, None] + steps[None, :] * s) / fine_step).astype(np.int64)
        np.clip(base, 0, fmax, out=base)
        on = fine[base].mean(axis=1)
        mid = np.round((offsets[:, None] + (steps[:-1][None, :] * s + s * 0.5)) / fine_step).astype(np.int64)
        np.clip(mid, 0, fmax, out=mid)
        mid_v = fine[mid].mean(axis=1)
        scores = on - 0.45 * mid_v
        j = int(np.argmax(scores))
        if scores[j] > best[0]:
            best = (float(scores[j]), float(offsets[j]), float(s))
    if best[0] < -1e8:
        return (0.0, 0.0, -1e9)
    return best[1], best[2], best[0]


def _deskew_angle(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Downscale 2x for speed; angle precision of ~0.5 deg is plenty here.
    if max(gray.shape) > 900:
        gray = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    )
    dark = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0, None).astype(np.uint8)
    edges = cv2.Canny(dark, 40, 100)
    h, w = edges.shape
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 360,
        threshold=30,
        minLineLength=int(min(h, w) * 0.22),
        maxLineGap=int(min(h, w) * 0.08),
    )
    if lines is None:
        return 0.0
    angles, weights = [], []
    for l in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in l)
        length = float(np.hypot(x2 - x1, y2 - y1))
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        a = ((a + 45) % 90) - 45  # fold near-horizontal and near-vertical to [-45, 45)
        angles.append(a)
        weights.append(length)
    if not angles:
        return 0.0
    order = np.argsort(angles)
    angles = np.asarray(angles)[order]
    weights = np.asarray(weights)[order]
    median = float(angles[np.searchsorted(np.cumsum(weights), weights.sum() / 2)])
    return median if abs(median) < 15 else 0.0


def _red_marker_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of vermilion last-move markers (works on RGB input)."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    mask = (r > 140) & (r - g > 55) & (r - b > 55)
    if not mask.any():
        return mask
    m = mask.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return m > 0


def _rotate_image(rgb: np.ndarray, angle: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    border = tuple(int(v) for v in np.median(rgb.reshape(-1, 3), axis=0))
    return cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _warp_quad(rgb: np.ndarray, corners: np.ndarray, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Warp 4 corner intersections (tl, tr, br, bl) in rgb coords to a square. Return (warped, H)."""
    src = np.asarray(corners, dtype=np.float32)
    dst = np.array(
        [
            [0, 0],
            [out_size - 1, 0],
            [out_size - 1, out_size - 1],
            [0, out_size - 1],
        ],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(rgb, H, (out_size, out_size), borderMode=cv2.BORDER_REPLICATE)
    return warped, H


@lru_cache(maxsize=16)
def _kernel(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _thin_lines(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Local-background + top-hat to isolate thin grid lines from wide stones."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = max(19, min(45, int(round(min(gray.shape) / 18)) | 1))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, _kernel(k))
    dark = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0, None).astype(np.uint8)
    thin = cv2.morphologyEx(dark, cv2.MORPH_TOPHAT, _kernel(15))
    s = 1.6
    h_proj = _smooth_1d(thin.mean(axis=1).astype(np.float32), s)
    v_proj = _smooth_1d(thin.mean(axis=0).astype(np.float32), s)
    scale = float(np.percentile(h_proj, 98) + np.percentile(v_proj, 98)) * 0.5 + 1e-3
    h_proj /= scale
    v_proj /= scale
    return thin, h_proj, v_proj, scale


class BoardDetector:
    def __init__(self, board_size: int = 19, use_deskew: bool = True):
        self.board_size = board_size
        self.use_deskew = use_deskew

    def _dark_projections(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return (thin, h_proj, v_proj, scale) from local-background + top-hat."""
        return _thin_lines(rgb)

    def _fit_lines(self, rgb: np.ndarray, prepared=None) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Return (xs, ys, spacing, score) of grid lines in rgb coordinates."""
        n = self.board_size
        thin, h_proj, v_proj, scale = prepared if prepared is not None else _thin_lines(rgb)
        h, w = thin.shape
        s = 1.6
        # Spacing may be far smaller than w/(n-1) when the board occupies only part
        # of the frame (e.g. game windows with decorative surroundings).
        max_span = w / (n - 1.3)
        min_span = w / (n * 3.5)
        r0 = (min_span, max_span)
        c0 = (h / (n * 3.5), h / (n - 1.3))
        py_h = _estimate_period(h_proj, h / (n * 3.5), h / (n - 1.3))
        py_v = _estimate_period(v_proj, w / (n * 3.5), w / (n - 1.3))
        if py_h:
            r0 = (max(4.0, py_h * 0.82), py_h * 1.18)
        if py_v:
            c0 = (max(4.0, py_v * 0.82), py_v * 1.18)
        oy, sy, score_y = _fit_grid_projection(h_proj, n, r0)
        ox, sx, score_x = _fit_grid_projection(v_proj, n, c0)

        # Refine on the detected board band with a tighter spacing window and
        # finer steps (coarse 0.5px steps accumulate ~4px drift across 19 lines)
        if sy > 0 and sx > 0:
            y0, y1 = int(max(0, oy - 0.8 * sy)), int(min(h, oy + (n - 1) * sy + 0.8 * sy))
            x0, x1 = int(max(0, ox - 0.8 * sx)), int(min(w, ox + (n - 1) * sx + 0.8 * sx))
            if y1 - y0 > 20 and x1 - x0 > 20:
                hp = _smooth_1d(thin[:, x0:x1].mean(axis=1).astype(np.float32), s) / scale
                vp = _smooth_1d(thin[y0:y1, :].mean(axis=0).astype(np.float32), s) / scale
                oy2, sy2, scy2 = _fit_grid_projection(hp, n, (sy * 0.88, sy * 1.12), step_s=0.1, step_o=0.1)
                ox2, sx2, scx2 = _fit_grid_projection(vp, n, (sx * 0.88, sx * 1.12), step_s=0.1, step_o=0.1)
                if scy2 > score_y:
                    # hp crops columns only, so row indices (and oy2) stay absolute
                    oy, sy, score_y = oy2, sy2, scy2
                if scx2 > score_x:
                    ox, sx, score_x = ox2, sx2, scx2

        ys = oy + np.arange(n) * sy
        xs = ox + np.arange(n) * sx

        # Subset-fit penalty: if a smaller grid was fitted on a larger board, the
        # lines just beyond both ends land on real grid lines (high energy). A
        # correct maximal fit lands on plain board (low energy).
        if sy > 0 and sx > 0:
            margin = 2.0

            def extra_energy(proj: np.ndarray, positions: list[float]) -> float:
                vals = []
                length = len(proj)
                for p in positions:
                    p = min(max(p, margin), length - 1 - margin)
                    vals.append(proj[int(round(p))])
                return float(np.mean(vals)) / scale if vals else 0.0

            pen_y = extra_energy(h_proj, [oy - sy, oy + (n - 1) * sy + sy])
            pen_x = extra_energy(v_proj, [ox - sx, ox + (n - 1) * sx + sx])
            score_y -= 0.8 * pen_y
            score_x -= 0.8 * pen_x

        return xs, ys, (sx + sy) * 0.5, min(score_x, score_y)

    def _classify_stones(self, rgb: np.ndarray, xs: np.ndarray, ys: np.ndarray, spacing: float,
                         red_mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        n = self.board_size
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        r_outer = max(6, int(round(spacing * 0.40)))
        yy, xx = np.mgrid[-r_outer : r_outer + 1, -r_outer : r_outer + 1]
        dist2 = xx * xx + yy * yy
        outer = dist2 <= (0.40 * spacing) ** 2
        inner = dist2 <= (0.26 * spacing) ** 2
        annulus = (dist2 >= (0.30 * spacing) ** 2) & (dist2 <= (0.46 * spacing) ** 2)
        rim = (dist2 >= (0.52 * spacing) ** 2) & (dist2 <= (0.66 * spacing) ** 2)
        oy, ox = np.nonzero(outer)
        iy, ix = np.nonzero(inner)
        ay, ax = np.nonzero(annulus)
        ry, rx = np.nonzero(rim)
        oy, ox, iy, ix, ay, ax, ry, rx = (v - r_outer for v in (oy, ox, iy, ix, ay, ax, ry, rx))

        gy, gx = np.mgrid[0 : n - 1, 0 : n - 1]
        mx = ((xs[:-1] + xs[1:]) * 0.5)[gx].ravel()
        my = ((ys[:-1] + ys[1:]) * 0.5)[gy].ravel()
        bg_samples = []
        for px, py in zip(mx, my):
            xi, yi = int(round(px)), int(round(py))
            patch = gray[max(0, yi - 3) : yi + 4, max(0, xi - 3) : xi + 4]
            if patch.size:
                bg_samples.append(float(np.median(patch)))
        bg = float(np.median(bg_samples)) if bg_samples else float(np.median(gray))

        # Two-pass adaptive thresholds derived from the board's own wood color
        cx = np.rint(xs).astype(int)
        cy = np.rint(ys).astype(int)
        H, W = gray.shape
        samples = []
        for j in range(n):
            for i in range(n):
                x, y = cx[i], cy[j]
                if not (r_outer <= x < W - r_outer and r_outer <= y < H - r_outer):
                    samples.append(None)
                    continue
                outer_vals = gray[y + oy, x + ox]
                if red_mask is not None:
                    red_vals = red_mask[y + oy, x + ox]
                    keep = ~red_vals
                    if keep.sum() >= len(keep) * 0.5:  # marker on top of a stone: drop red pixels
                        outer_vals = outer_vals[keep]
                inner_vals = gray[y + iy, x + ix]
                if red_mask is not None:
                    red_inner = red_mask[y + iy, x + ix]
                    if (~red_inner).sum() >= len(red_inner) * 0.5:
                        inner_vals = inner_vals[~red_inner]
                # Stone vs marker separation: the latest-move number (bright text on a
                # black stone or dark text on a white stone) is a small outlier set.
                # Test each color against pixels of the opposite brightness only.
                dark_vals = inner_vals[inner_vals < bg + 30]
                bright_vals = inner_vals[inner_vals > bg - 30]
                inner_dark = float(dark_vals.mean()) if dark_vals.size else float(np.median(inner_vals))
                inner_bright = float(bright_vals.mean()) if bright_vals.size else float(np.median(inner_vals))
                annulus_mean = float(gray[y + ay, x + ax].mean())
                rgb_patch = rgb[y + oy, x + ox].astype(np.float32)
                neutral = float(np.mean(np.abs(rgb_patch[:, 0] - rgb_patch[:, 2]) < 26))
                # Rim may extend past the image edge near board corners; degrade to annulus.
                ryv, rxv = y + ry, x + rx
                if ryv.min() >= 0 and rxv.min() >= 0 and ryv.max() < H and rxv.max() < W:
                    rim_vals = gray[ryv, rxv]
                    rim_diff = float(rim_vals.mean()) - bg
                    rim_frac = float(np.mean(rim_vals > bg + 14))
                else:
                    rim_diff = annulus_mean - bg
                    rim_frac = 1.0
                samples.append(
                    (inner_dark - bg, inner_bright - bg, annulus_mean - bg,
                     float(np.mean(outer_vals < bg - 28)),
                     float(np.mean(outer_vals > bg + 14)), neutral, rim_diff, rim_frac)
                )
        valid = [s for s in samples if s is not None]
        dark_diffs = np.array([s[0] for s in valid], dtype=np.float32)
        bright_diffs = np.array([s[1] for s in valid], dtype=np.float32)
        dark_strength = float(np.percentile(dark_diffs, 8)) if dark_diffs.size else -60.0
        bright_strength = float(np.percentile(bright_diffs, 92)) if bright_diffs.size else 35.0
        dark_thr = float(np.clip(dark_strength * 0.50, -52.0, -30.0))
        bright_thr = float(np.clip(bright_strength * 0.35, 7.0, 14.0))

        grid = np.zeros((n, n), dtype=np.int8)
        margins = []
        for idx, s in enumerate(samples):
            j, i = divmod(idx, n)
            if s is None:
                margins.append(0.5)
                continue
            d_diff, b_diff, ann_diff, dark_frac, bright_frac, neutral, rim_diff, rim_frac = s
            if d_diff < dark_thr and dark_frac > 0.48:
                grid[j, i] = BLACK
                margins.append(min(1.0, abs(d_diff) / 70.0))
            elif (b_diff > bright_thr or (b_diff > bright_thr * 0.6 and neutral > 0.55)) and bright_frac > 0.42 \
                    and ann_diff > -10 and rim_diff < b_diff * 0.7 and rim_frac < 0.5:
                # Bright falloff required: a real stone fades back to wood color by the
                # rim, while bright UI strips stay bright throughout and are rejected.
                grid[j, i] = WHITE
                margins.append(min(1.0, (b_diff + 15) / 55.0))
            else:
                grid[j, i] = EMPTY
                margins.append(max(0.0, 1.0 - min(abs(d_diff), abs(b_diff)) / 30.0))
        return grid, float(np.mean(margins)) if margins else 0.0

    def detect(
        self,
        rgb: np.ndarray,
        screen_origin: tuple[int, int] = (0, 0),
        quad: np.ndarray | None = None,
    ) -> DetectionResult | None:
        """Detect board from an RGB crop.

        `screen_origin` is the absolute screen (left, top) of this crop.
        `quad` optionally gives 4 corner intersections in crop coordinates for perspective correction.
        """
        if rgb is None or rgb.size == 0 or min(rgb.shape[:2]) < 80:
            return None
        work, H_inv = self._prepare(rgb, quad)
        return self._detect_prepared(work, rgb, _thin_lines(work), screen_origin, H_inv)

    def _prepare(self, rgb: np.ndarray, quad: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        work = rgb
        H_inv = None
        if quad is not None:
            side = int(np.ceil(np.max(np.linalg.norm(np.asarray(quad) - np.asarray(quad)[0], axis=1))) * 1.1)
            side = max(120, min(1200, side))
            rectified, H = _warp_quad(work, quad, side)
            work = rectified
            H_inv = np.linalg.inv(H)
        elif self.use_deskew:
            angle = _deskew_angle(work)
            if abs(angle) > 1.2:
                work = _rotate_image(work, angle)
        return work, H_inv

    def _detect_prepared(self, work: np.ndarray, rgb: np.ndarray, prepared,
                         screen_origin: tuple[int, int], H_inv) -> DetectionResult | None:
        xs, ys, spacing, line_score = self._fit_lines(work, prepared)
        return self._finalize(work, rgb, xs, ys, spacing, line_score, screen_origin, H_inv)

    def detect_auto(self, rgb: np.ndarray, screen_origin: tuple[int, int] = (0, 0),
                    quad: np.ndarray | None = None) -> DetectionResult | None:
        """Try 19, 13 and 9 lines and pick the best-fitting board.

        Smaller sizes must beat larger ones by a clear margin to win, otherwise
        a 19/13 board can loosely fit a coarse grid and cause size flip-flops.
        """
        if rgb is None or rgb.size == 0 or min(rgb.shape[:2]) < 80:
            return None
        work, H_inv = self._prepare(rgb, quad)
        prepared = _thin_lines(work)  # shared by all candidate sizes
        fits: list[tuple[int, np.ndarray, np.ndarray, float, float]] = []
        for size in (19, 13, 9):
            xs, ys, spacing, score = BoardDetector(size, self.use_deskew)._fit_lines(work, prepared)
            if score >= 0.05 and spacing > 0:
                fits.append((size, xs, ys, spacing, score))
        if not fits:
            return None
        best = fits[0]
        for fit in fits[1:]:
            if fit[4] > best[4] * 1.25 + 0.05:
                best = fit
        size, xs, ys, spacing, score = best
        return BoardDetector(size, self.use_deskew)._finalize(
            work, rgb, xs, ys, spacing, score, screen_origin, H_inv)

    def track(self, rgb: np.ndarray, xs: np.ndarray, ys: np.ndarray, spacing: float,
              max_shift: float | None = None):
        """Fast refinement of a previously detected grid (xs/ys in rgb coords).

        Moves each line to the nearest strong projection peak within max_shift,
        then validates near-uniform spacing. Returns (xs, ys, spacing, score) or
        None if the frame no longer matches (caller falls back to full detection).
        """
        n = self.board_size
        _, h_proj, v_proj, _ = self._dark_projections(rgb)
        ms = float(max_shift if max_shift is not None else max(3.0, spacing * 0.12))
        out = []
        scores = []
        for lines, proj in ((ys, h_proj), (xs, v_proj)):
            moved = []
            for p in lines:
                lo = max(0, int(p - ms))
                hi = min(len(proj), int(p + ms) + 1)
                if hi - lo < 3:
                    return None
                window = proj[lo:hi]
                peak = float(np.argmax(window)) + lo
                peak_val = float(window.max())
                if peak_val < 0.22:  # no line energy here
                    return None
                moved.append(peak)
                scores.append(min(1.0, peak_val / 1.5))
            moved = np.asarray(moved, dtype=np.float32)
            idx = np.arange(n, dtype=np.float32)
            slope, intercept = np.polyfit(idx, moved, 1)
            resid = np.abs(moved - (slope * idx + intercept))
            if float(resid.max()) > max(2.5, spacing * 0.06):
                return None
            out.append(slope * idx + intercept)
        spacing_new = float((np.diff(out[1]).mean() + np.diff(out[0]).mean()) * 0.5)
        return out[1], out[0], spacing_new, float(np.mean(scores))

    def detect_tracked(self, rgb: np.ndarray, screen_origin: tuple[int, int],
                       xs: np.ndarray, ys: np.ndarray, spacing: float,
                       max_shift: float | None = None) -> DetectionResult | None:
        """Track a previous grid and classify stones; cheap alternative to detect()."""
        r = self.track(rgb, xs, ys, spacing, max_shift)
        if r is None:
            return None
        txs, tys, tsp, score = r
        return self._finalize(rgb, rgb, txs, tys, tsp, score, screen_origin)

    def _finalize(self, work: np.ndarray, rgb: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                  spacing: float, line_score: float, screen_origin: tuple[int, int],
                  H_inv=None) -> DetectionResult | None:
        if spacing <= 0 or line_score < 0.05:
            return None
        red_mask = _red_marker_mask(work)
        grid, stone_conf = self._classify_stones(work, xs, ys, spacing, red_mask)
        last_move = None
        if red_mask.any():
            my, mx = np.nonzero(red_mask)
            px, py = float(np.median(mx)), float(np.median(my))
            gi = int(np.argmin(np.abs(xs - px)))
            gj = int(np.argmin(np.abs(ys - py)))
            if (abs(xs[gi] - px) < spacing * 0.55 and abs(ys[gj] - py) < spacing * 0.55
                    and grid[gj, gi] != EMPTY):
                last_move = (gi, gj)
        pts = np.stack(np.meshgrid(xs, ys), axis=-1)
        if H_inv is not None:
            flat = pts.reshape(-1, 1, 2).astype(np.float32)
            mapped = cv2.perspectiveTransform(flat, H_inv).reshape(self.board_size, self.board_size, 2)
        else:
            mapped = pts.copy()
        mapped[:, :, 0] += screen_origin[0]
        mapped[:, :, 1] += screen_origin[1]
        board = Board(self.board_size, grid)
        confidence = float(np.clip(0.45 * min(1.0, line_score * 2.0) + 0.55 * stone_conf, 0.0, 1.0))
        return DetectionResult(board, mapped, confidence, spacing, None, float(line_score), last_move)

    @staticmethod
    def _annotate(rgb: np.ndarray, mapped: np.ndarray, origin: tuple[int, int]) -> np.ndarray:
        out = rgb.copy()
        n = mapped.shape[0]
        ox, oy = origin
        for j in range(n):
            for i in range(n):
                px, py = mapped[j, i]
                ix, iy = int(round(px - ox)), int(round(py - oy))
                if 0 <= ix < out.shape[1] and 0 <= iy < out.shape[0]:
                    cv2.circle(out, (ix, iy), 3, (0, 220, 255), 1)
        return out
