"""The masks. Each takes an RGB uint8 picture and returns a Reading.

A mask is a rule for which pixels count, and how much. `field` holds that weight for every pixel, from 0 to 1.
`center` is the weighted average position of whatever the rule let through, as (x, y) fractions of the picture:
(0, 0) is the top left, (0.5, 0.5) the middle, (1, 1) the bottom right.

The arithmetic follows the Colab notebook "VTL Parallax Mask Suite". Two functions differ on purpose, `edge_direction`
and `noise`; docs/CHANGES.md says how.
"""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as _field

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel, uniform_filter
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull, QhullError
from skimage.measure import find_contours, label, regionprops

EMPTY = 0.18  # a field value below this counts as empty

# Linear sRGB to cone responses (long, medium, short wavelength)
LMS = np.array([[0.31396, 0.63972, 0.04649], [0.15544, 0.75794, 0.08671], [0.01775, 0.10945, 0.87257]])
# Hematoxylin and eosin absorption (Ruifrok & Johnston 2001)
STAINS = np.array([[0.6500286, 0.7040480, 0.2860126], [0.2159610, 0.8012052, 0.5573095]], np.float32)


@dataclass
class Reading:
    """What one mask found."""

    mask: str
    field: np.ndarray | None = None
    center: tuple[float, float] | None = None
    values: dict = _field(default_factory=dict)


# ---- shared steps -----------------------------------------------------------------------------------------------

def _norm(f):
    lo, hi = f.min(), f.max()
    return (f - lo) / (hi - lo) if hi > lo else np.zeros_like(f)


def _lightness(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32) / 255.0


def _sobel(L):
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy, np.sqrt(gx**2 + gy**2)


def _cones(rgb):
    c = rgb.astype(np.float32) / 255.0
    r, g, b = np.moveaxis(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4), 2, 0)
    return tuple(m[0] * r + m[1] * g + m[2] * b for m in LMS)


def _surround(f):
    """Each point minus 0.65 of its surroundings. Because it is 0.65 and not 1, plain areas keep 35% of their level."""
    f = f.astype(np.float32)
    return np.maximum(0, gaussian_filter(f, 1.0) - 0.65 * gaussian_filter(f, 3.0))


def _center(f):
    f = f.astype(np.float64)
    total = f.sum()
    if total <= 0:
        return None
    h, w = f.shape
    x, y = f.sum(axis=0) @ np.arange(w) / total, f.sum(axis=1) @ np.arange(h) / total
    return float(0.5 + (x - (w - 1) / 2) / w), float(0.5 + (y - (h - 1) / 2) / h)


def _empty(f):
    return float((f < EMPTY).mean())


def _top_quarter(f):
    """Share of the field held by its strongest quarter of pixels."""
    total = f.sum()
    return float(f[f >= np.percentile(f, 75)].sum() / total) if total > 0 else None


def _reading(name, f, **values):
    return Reading(name, f, _center(f), {"empty": _empty(f), "top_quarter": _top_quarter(f), **values})


# ---- edges ------------------------------------------------------------------------------------------------------

def edges(rgb):
    return _reading("edges", _norm(_sobel(_lightness(rgb))[2]))


def soft_edges(rgb):
    """Pixels where lightness changes but Canny does not commit to an edge."""
    L = _lightness(rgb)
    fires = _norm(_sobel(L)[2]) > EMPTY
    canny = cv2.Canny((L * 255).astype(np.uint8), 40, 100) > 0
    f = (fires & ~canny).astype(np.float32)
    share = float(f.sum() / fires.sum()) if fires.any() else None
    return Reading("soft_edges", f, _center(f), {"empty": _empty(f), "share_of_edges": share})


def edge_direction(rgb):
    """Edges above the empty level, with the direction they run."""
    gx, gy, mag = _sobel(_lightness(rgb))
    m = _norm(mag)
    keep = m > EMPTY
    f = m * keep
    if not keep.any():
        return Reading("edge_direction", f, None, {"alignment": None, "main_direction": None, "agreement": None})
    # Compute angles in double precision, then round to the notebook's float32 bin edges.
    angles = np.arctan2(gy[keep], gx[keep], dtype=np.float64).astype(np.float32)
    p = np.histogram(angles, bins=8, range=(-np.pi, np.pi))[0].astype(float)
    p /= p.sum() + 1e-9
    alignment = float(1 - (-np.sum(p * np.log2(p + 1e-9))) / np.log2(8))
    # Average the doubled angles, so that light-to-dark and dark-to-light edges of the same line agree.
    z = ((gx[keep] + 1j * gy[keep]) ** 2).sum() / (mag[keep] ** 2).sum()
    # An edge runs at right angles to its gradient. 0 is horizontal, 90 vertical, 45 rises to the right.
    runs = float((90 - np.degrees(np.angle(z)) / 2) % 180)
    return Reading("edge_direction", f, _center(f),
                   {"alignment": alignment, "main_direction": runs, "agreement": float(abs(z))})


# ---- color ------------------------------------------------------------------------------------------------------

def _redder(rgb):
    lc, mc, _ = _cones(rgb)
    return _norm(_surround(np.maximum(0, lc - mc)))


def red_green(rgb):
    return _reading("red_green", _redder(rgb))


def yellow_blue(rgb):
    lc, mc, sc = _cones(rgb)
    return _reading("yellow_blue", _norm(_surround(np.maximum(0, lc + mc - 2 * sc))))


def blue_cone(rgb):
    return _reading("blue_cone", _norm(_surround(_norm(_cones(rgb)[2]))))


def any_cone(rgb):
    return _reading("any_cone", _norm(np.maximum.reduce([_surround(_norm(c)) for c in _cones(rgb)])))


def confirmed_edges(rgb):
    e = _norm(_sobel(_lightness(rgb))[2])
    f = _norm(e * _redder(rgb))
    return _reading("confirmed_edges", f, empty_vs_edges=_empty(f) - _empty(e))


def hidden_color(rgb):
    e = _norm(_sobel(_lightness(rgb))[2])
    return _reading("hidden_color", _norm(_redder(rgb) * (e < EMPTY).astype(np.float32)))


def warm_cool(rgb):
    """Two fields from one unmixing step, so two centers. `field` is warm minus cool, from -1 to 1."""
    m = STAINS / np.linalg.norm(STAINS, axis=1, keepdims=True)
    density = -np.log10(np.clip(rgb.astype(np.float32) / 255.0, 1e-6, 1.0))
    amount = np.clip(density.reshape(-1, 3) @ np.linalg.pinv(m), 0, None).reshape(*rgb.shape[:2], 2)
    cool, warm = _norm(amount[..., 0]), _norm(amount[..., 1])
    c, w = _center(cool), _center(warm)
    apart = float(np.hypot(c[0] - w[0], c[1] - w[1])) if c and w else None
    return Reading("warm_cool", warm - cool, None, {"cool_center": c, "warm_center": w, "distance_apart": apart,
                                                    "cool_empty": _empty(cool), "warm_empty": _empty(warm)})


# ---- light and dark ---------------------------------------------------------------------------------------------

def zones(rgb):
    z = np.clip(np.floor(_lightness(rgb) * 10), 0, 9).astype(int)
    share = np.bincount(z.ravel(), minlength=10) / z.size
    return Reading("zones", z / 9.0, None,
                   {"mean_zone": float(share @ np.arange(10)), "shadow": float(share[:3].sum()),
                    "midtone": float(share[3:7].sum()), "highlight": float(share[7:].sum()), "share": share.tolist()})


def local_contrast(rgb):
    L = _lightness(rgb)
    near, far = uniform_filter(L, 17), uniform_filter(L, 65)
    return _reading("local_contrast", _norm(np.abs(near - far) / (far + 0.01)))


def light(rgb):
    """The lightest quarter of the picture, with how unevenly light is shared across a 5 x 5 grid."""
    L = _lightness(rgb)
    f = (L >= np.percentile(L, 75)).astype(np.float32) * (L.max() > L.min())  # one flat tone has no lightest part
    h, w = L.shape[0] // 5, L.shape[1] // 5
    grid = np.array([[float(L[i * h:(i + 1) * h, j * w:(j + 1) * w].mean()) for j in range(5)] for i in range(5)])
    return Reading("light", f, _center(f), {"unevenness": float(np.clip(grid.std() / 0.5, 0, 1)), "grid": grid.tolist()})


# ---- shapes -----------------------------------------------------------------------------------------------------

def blobs(rgb):
    """Patches lighter than their surroundings, at a small and a large scale."""
    L = _lightness(rgb)

    def at(s1, s2):
        return _norm(np.clip(cv2.GaussianBlur(L, (0, 0), s1) - cv2.GaussianBlur(L, (0, 0), s2), 0, None))

    small, large = at(1.0, 3.0), at(5.0, 15.0)
    a, b = _center(small), _center(large)
    apart = float(np.hypot(a[0] - b[0], a[1] - b[1])) if a and b else None
    return _reading("blobs", _norm(0.4 * small + 0.6 * large), scales_apart=apart)


def saliency(rgb):
    """Spectral residual saliency (Hou & Zhang, CVPR 2007), at 256 x 256."""
    L = _lightness(rgb)
    if L.max() == L.min():
        return Reading("saliency", np.zeros_like(L), None, {"empty": 1.0, "top_quarter": None})
    f = np.fft.fft2(cv2.resize(L, (256, 256), interpolation=cv2.INTER_AREA))
    amp = np.log(np.abs(f) + 1e-9)
    s = np.abs(np.fft.ifft2(np.exp(amp - cv2.GaussianBlur(amp, (9, 9), 0) + 1j * np.angle(f)))) ** 2
    s = _norm(cv2.GaussianBlur(s.astype(np.float32), (11, 11), 0))
    return _reading("saliency", _norm(cv2.resize(s, L.shape[::-1], interpolation=cv2.INTER_LINEAR)))


def edge_grid(rgb):
    """The `edges` field again, added up over a 3 x 3 grid. Its center is the same as that of `edges`."""
    f = _norm(_sobel(_lightness(rgb))[2])
    h, w = f.shape
    rows, cols = [0, h // 3, 2 * h // 3, h], [0, w // 3, 2 * w // 3, w]
    cells = [[f[rows[i]:rows[i + 1], cols[j]:cols[j + 1]] for j in range(3)] for i in range(3)]
    mass = np.array([[c.sum() for c in r] for r in cells], dtype=float)
    if mass.sum() == 0:
        return Reading("edge_grid", f, None, {"share": None})
    share = mass / mass.sum()
    lo, hi = np.percentile(f, 40), np.percentile(f, 75)
    left, right, top, bottom = share[:, 0].sum(), share[:, 2].sum(), share[0].sum(), share[2].sum()
    return Reading("edge_grid", f, _center(f),
                   {"share": share.tolist(), "center_share": float(share[1, 1]),
                    "left_right": float(abs(left - right) / (left + right + 1e-9)),
                    "top_bottom": float(abs(top - bottom) / (top + bottom + 1e-9)),
                    "quiet": [[float((c < lo).mean()) for c in r] for r in cells],
                    "busy": [[float((c > hi).mean()) for c in r] for r in cells]})


def combined(rgb):
    """A weighted sum of edges, nearness to empty areas, curvature and mixed edge direction. Hand-set weights."""
    L = _lightness(rgb)
    gx, gy, mag = _sobel(L)
    h, w = L.shape
    if mag.max() == 0:
        return Reading("combined", np.zeros_like(L))
    void = (mag < np.percentile(mag, 60)).astype(np.uint8)
    far = distance_transform_edt(1 - cv2.morphologyEx(void, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))
    near_void = 1.0 - far / far.max() if far.max() > 0 else np.full((h, w), 0.5, np.float32)
    curve = _norm(gaussian_filter(np.abs(cv2.Laplacian(L, cv2.CV_32F, ksize=3)).astype(np.float32), 2.0))
    bins = ((np.arctan2(gy, gx) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    mixed = np.zeros((h, w), np.float32)
    for y in range(0, h - 16, 8):
        for x in range(0, w - 16, 8):
            p = np.bincount(bins[y:y + 16, x:x + 16].ravel(), weights=mag[y:y + 16, x:x + 16].ravel(), minlength=8)
            p = p / (p.sum() + 1e-8)
            mixed[y:y + 16, x:x + 16] = -np.sum(p * np.log2(p + 1e-12))
    f = 0.35 * _norm(mag) + 0.25 * near_void + 0.20 * curve + 0.20 * _norm(mixed)
    f = _norm(f)
    return Reading("combined", f, _center(f), {})


def fingerprint(rgb):
    """Four numbers and no field: wander, voids, curvature and mixed direction. Their scales were never calibrated."""
    L = _lightness(rgb)
    gx, gy, mag = _sobel(L)
    h, w = L.shape
    if mag.max() == 0:
        return Reading("fingerprint", None, None, dict.fromkeys(["wander", "voids", "curvature", "directions"]))
    ys, xs = np.mgrid[0:h, 0:w]
    path = []
    for s in (1.5, 3, 6, 12, 24):
        b = gaussian_filter(L, s)
        g = np.hypot(sobel(b, axis=1), sobel(b, axis=0))
        t = g.sum() + 1e-9
        path.append([float((xs * g).sum() / t), float((ys * g).sum() / t)])
    step = np.diff(np.array(path), axis=0)
    unit = step / (np.linalg.norm(step, axis=1, keepdims=True) + 1e-8)
    turn = float(np.mean(np.arccos(np.clip((unit[:-1] * unit[1:]).sum(axis=1), -1, 1))))
    wander = np.linalg.norm(step, axis=1).sum() / np.hypot(h, w) * 3 + turn * 2

    regions = label(mag < np.percentile(mag, 60))
    depth = 0.0
    if regions.max() > 0:
        biggest = max(regionprops(regions), key=lambda r: r.area).label
        depth = float(distance_transform_edt(regions == biggest).max())
    voids = np.log1p(regions.max()) / 5 + depth / min(h, w) * 1.5

    smooth, bends, flips = gaussian_filter(L, 1.0), [], 0
    for c in find_contours(smooth, level=float(smooth.mean())):
        if len(c) < 9:
            continue
        x, y = (savgol_filter(c[:, i], 9 if len(c) > 9 else 7, 2, mode="interp") for i in (1, 0))
        dx, dy = np.gradient(x), np.gradient(y)
        k = (dx * np.gradient(dy) - dy * np.gradient(dx)) / ((dx**2 + dy**2) ** 1.5 + 1e-8)
        bends.append(k)
        flips += int((np.sign(k[:-1]) != np.sign(k[1:])).sum())
    curvature = 0.0
    if bends:
        k = np.concatenate(bends)
        curvature = np.log1p(float(np.var(k)) * 100) * 0.4 + flips / len(k) * 10

    p = np.histogram(np.arctan2(gy, gx)[mag > np.percentile(mag, 25)], bins=36, range=(-np.pi, np.pi))[0]
    p = p / (p.sum() + 1e-8)
    directions = -np.sum(p * np.log2(p + 1e-12)) / np.log2(36) * 2.5
    return Reading("fingerprint", None, None, {"wander": float(wander), "voids": float(voids),
                                               "curvature": float(curvature), "directions": float(directions)})


# ---- the check --------------------------------------------------------------------------------------------------

def smooth(L, steps=10, contrast=30 / 255, rate=0.1):
    """Perona-Malik smoothing (1990). Lightness runs from 0 to 1; steps well above `contrast` are kept as edges."""
    u = L.copy()
    for _ in range(steps):
        d = [np.roll(u, s, axis=a) - u for s, a in ((1, 0), (-1, 0), (-1, 1), (1, 1))]
        u = u + rate * sum(np.exp(-(x / contrast) ** 2) * x for x in d)
    return np.clip(u, 0.0, 1.0)


def _edge_numbers(L):
    f = _norm(_sobel(L)[2])
    if f.max() == 0:
        return None
    keep = f >= np.percentile(f, 85)
    ys, xs = np.where(keep)
    m, (h, w) = f[keep], f.shape
    t = m.sum()
    try:
        packing = float(np.clip(len(xs) / ConvexHull(np.stack([xs, ys], 1).astype(float)).volume / 10, 0, 1))
    except QhullError:
        packing = 0.0
    return {"center": (float(0.5 + ((xs * m).sum() / t - (w - 1) / 2) / w),
                       float(0.5 + ((ys * m).sum() / t - (h - 1) / 2) / h)),
            "empty": _empty(f), "packing": packing, "top_quarter": float(m[m >= np.percentile(m, 75)].sum() / t)}


def noise(rgb, contrast=30 / 255):
    """What gentle smoothing removes, and the edge numbers before and after it."""
    L = _lightness(rgb)
    s = smooth(L, contrast=contrast)
    d = np.abs(L - s)
    return Reading("noise", _norm(d), None, {"removed_mean": float(d.mean()), "removed_max": float(d.max()),
                                             "before": _edge_numbers(L), "after": _edge_numbers(s)})


# name: (function, notebook number, what it asks, what else it answers to)
MASKS = {
    "edges": (edges, 1, "Where does lightness change?", "Cracks, grain and texture count as much as outlines."),
    "soft_edges": (soft_edges, 10, "Where does lightness change without a crisp edge?", "Its center shifts with picture size."),
    "edge_direction": (edge_direction, 11, "Which way do the edges run?", "Weak edges are dropped first."),
    "red_green": (red_green, 2, "Where is it redder?", "The amount of red light, so bright warm areas win."),
    "yellow_blue": (yellow_blue, 3, "Where is it yellower?", "Bright yellow far more than dark yellow."),
    "blue_cone": (blue_cone, 7, "Where would the eye's blue cones respond?", "White, which it rates above blue."),
    "any_cone": (any_cone, 5, "Where would any one cone type respond?", "Mostly brightness."),
    "confirmed_edges": (confirmed_edges, 4, "Where do an edge and redness coincide?", "Neutral edges disappear."),
    "hidden_color": (hidden_color, 6, "Where is it redder but without an edge?", "Large plain warm areas."),
    "warm_cool": (warm_cool, 12, "Where do warm and cool darks sit?", "Built for stained tissue. Black counts most, as both."),
    "zones": (zones, 8, "How much of the picture is dark, middle or light?", "Exposure and photograph quality."),
    "local_contrast": (local_contrast, 9, "Where does tone differ from its surroundings?", "Dark areas count for more."),
    "light": (light, 15, "Where is the lightest quarter?", "Glare, or a white border."),
    "blobs": (blobs, 13, "Where are the light patches?", "Dark patches are ignored, and so are plain areas."),
    "saliency": (saliency, 14, "What stands out from the overall pattern?", "No claim about where people look."),
    "edge_grid": (edge_grid, 16, "How are the edges shared across a 3 x 3 grid?", "The same field as edges."),
    "combined": (combined, 18, "Where do four edge-based fields add up?", "Its center is nearly always the middle."),
    "fingerprint": (fingerprint, 17, "Four summary numbers", "Uncalibrated scales; compare like with like."),
    "noise": (noise, 19, "What does gentle smoothing remove?", "Real fine detail as well as noise."),
}
# `combined` runs only when asked for: its center sits near the middle whatever the picture (docs/CHANGES.md).
DEFAULT = [k for k in MASKS if k != "combined"]
# Masks with one center of their own. edge_grid repeats edges, so it is left out.
CENTERED = [k for k in MASKS if k not in ("zones", "warm_cool", "fingerprint", "noise", "edge_grid")]
