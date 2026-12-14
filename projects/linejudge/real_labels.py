"""Build real-frame Line Judge splits from the public RacketVision dataset (MIT).

RacketVision (Dong et al., AAAI 2026, https://huggingface.co/datasets/linfeng302/RacketVision)
gives broadcast tennis clips (1920x1080, 60 fps) with sparse ball x,y labels. It has no
in/out labels and no court keypoints. This script derives labels from geometry:

1. Court: per clip, a median background frame is built; thin white line pixels are found;
   a homography from the ITF court model (metres) to the image is fitted by searching
   line hypotheses and refined on all line pixels. Clips with a poor fit are dropped.
2. Bounce: kinks in the sparse ball track bracket a bounce. Inside the bracket the ball is
   tracked on every frame (frame minus median, blob nearest the labelled path). The
   contact point is the intersection of straight-line fits to the incoming and outgoing
   image tracks. A bounce must keep its direction along the court length (a racket hit
   reverses it). The first bounce of a clip (the serve) is skipped.
3. Label: the contact point is projected to the court plane. The signed margin is the
   distance from the contact patch to the outer edge of the nearest boundary line
   (positive = inside or touching). Boundary = singles court (baselines + singles
   sidelines); for clips flagged as doubles only the baselines are used.
   Threshold, as in render.py:   threshold_cm = k * cm_per_px + offset_cm + fit_cm
     k * cm_per_px : pixel resolution along the line normal at the contact point (k = 2.5)
     offset_cm     : distance between the ball in the shown frame and the estimated contact
                     point, along the line normal (the frame shows the ball before/after
                     contact, so the frame alone cannot resolve more than this)
     fit_cm        : court homography error + contact estimate error, along the normal
   |margin| < threshold -> REVIEW, else IN / OUT. No track or no fit -> frame is dropped.
   Only bounces with |margin| <= --near-cm (default 150) are kept: "near a line".
4. Image: a crop (default 640x640, native pixels) around the contact point from the frame
   nearest to contact, so one boundary line and the ball are in view.

Usage:
  python real_labels.py --raw <dir with RacketVision tennis/ csv + videos> --out data_real
  python real_labels.py --download --raw /tmp/rv --out data_real

Splits follow RacketVision's own clip splits: real_train <- train.json, real_test <- val.json +
test.json (different match ids, no clip overlap). real_test is then hand checked; see
SOURCES.md and real_test_review.json for frames changed or removed by hand.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from generate_dataset import SYSTEM_PROMPT, build_prompt  # noqa: E402

HF_REPO = "linfeng302/RacketVision"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main"
LICENCE = "MIT (RacketVision dataset card); broadcast footage rights not verified"

# ITF tennis & BWF badminton court specs (metres, origin = court centre, dimensions to OUTER edge).
HALF_LEN, SERVICE_Y = 11.885, 6.40
DBL_X, SGL_X = 5.485, 4.115
LINE_W_CM = 5.0
BALL_RADIUS_CM = 3.35
CONTACT_RADIUS_CM = 1.5  # half width of the ball/court contact patch at a typical bounce
THRESHOLD_K = 2.5


def _sample_lines(lines: list[tuple[str, np.ndarray, np.ndarray]], step: float = 0.15) -> np.ndarray:
    pts = []
    for _, a, b in lines:
        n = max(2, int(np.linalg.norm(b - a) / step))
        t = np.linspace(0, 1, n)[:, None]
        pts.append(a + (b - a) * t)
    return np.vstack(pts).astype(np.float32)


def _tennis_lines() -> list[tuple[str, np.ndarray, np.ndarray]]:
    hw = LINE_W_CM / 200.0
    L = []
    for s, nm in ((-1, "far"), (1, "near")):
        L.append((f"{nm}_baseline", np.array([-DBL_X, s * (HALF_LEN - hw)]), np.array([DBL_X, s * (HALF_LEN - hw)])))
        L.append((f"{nm}_service", np.array([-SGL_X, s * (SERVICE_Y - hw)]), np.array([SGL_X, s * (SERVICE_Y - hw)])))
    for x, nm in ((-DBL_X, "dbl_l"), (-SGL_X, "sgl_l"), (SGL_X, "sgl_r"), (DBL_X, "dbl_r")):
        xc = x + hw if x < 0 else x - hw
        L.append((nm, np.array([xc, -HALF_LEN]), np.array([xc, HALF_LEN])))
    L.append(("centre", np.array([0.0, -SERVICE_Y]), np.array([0.0, SERVICE_Y])))
    return L


def _badminton_lines() -> list[tuple[str, np.ndarray, np.ndarray]]:
    # BWF Laws of Badminton: 13.40m x 6.10m (doubles) / 5.18m (singles), 4.0cm lines.
    hl, dx, sx = 6.70, 3.05, 2.59
    short_y, dbl_long_y = 1.98, 5.94
    hw = 4.0 / 200.0
    L = []
    for s, nm in ((-1, "far"), (1, "near")):
        L.append((f"{nm}_baseline", np.array([-dx, s * (hl - hw)]), np.array([dx, s * (hl - hw)])))
        L.append((f"{nm}_dbl_service", np.array([-dx, s * (dbl_long_y - hw)]), np.array([dx, s * (dbl_long_y - hw)])))
        L.append((f"{nm}_short_service", np.array([-dx, s * (short_y - hw)]), np.array([dx, s * (short_y - hw)])))
    for x, nm in ((-dx, "dbl_l"), (-sx, "sgl_l"), (sx, "sgl_r"), (dx, "dbl_r")):
        xc = x + hw if x < 0 else x - hw
        L.append((nm, np.array([xc, -hl]), np.array([xc, hl])))
    L.append(("far_centre", np.array([0.0, -hl]), np.array([0.0, -short_y])))
    L.append(("near_centre", np.array([0.0, short_y]), np.array([0.0, hl])))
    return L


def _build_sport_specs() -> dict[str, dict[str, Any]]:
    t_lines = _tennis_lines()
    b_lines = _badminton_lines()
    return {
        "tennis": {
            "sport": "tennis",
            "obj_name": "ball",
            "skip_first_serve": True,
            "half_len": HALF_LEN,
            "dbl_x": DBL_X,
            "sgl_x": SGL_X,
            "line_w_cm": LINE_W_CM,
            "ball_radius_cm": BALL_RADIUS_CM,
            "contact_radius_cm": CONTACT_RADIUS_CM,
            "lines": t_lines,
            "samples": _sample_lines(t_lines, step=0.15),
            "h_model_y": [-(HALF_LEN - 0.025), -(SERVICE_Y - 0.025), SERVICE_Y - 0.025, HALF_LEN - 0.025],
            "v_model_x": [-(DBL_X - 0.025), -(SGL_X - 0.025), SGL_X - 0.025, DBL_X - 0.025],
            "h_names": ("far_baseline", "far_service", "near_service", "near_baseline"),
            "v_names": ("dbl_l", "sgl_l", "centre", "sgl_r", "dbl_r"),
            "corners": np.array([[-DBL_X, -HALF_LEN], [DBL_X, -HALF_LEN], [DBL_X, HALF_LEN], [-DBL_X, HALF_LEN]]),
            "player_pad_m": (3.0, 4.0),
        },
        "badminton": {
            "sport": "badminton",
            "obj_name": "shuttlecock",
            "skip_first_serve": False,
            "half_len": 6.70,
            "dbl_x": 3.05,
            "sgl_x": 2.59,
            "line_w_cm": 4.0,
            "ball_radius_cm": 1.35,
            "contact_radius_cm": 1.30,
            "lines": b_lines,
            "samples": _sample_lines(b_lines, step=0.10),
            "h_model_y": [-(6.70 - 0.02), -(1.98 - 0.02), 1.98 - 0.02, 6.70 - 0.02],
            "v_model_x": [-(3.05 - 0.02), -(2.59 - 0.02), 2.59 - 0.02, 3.05 - 0.02],
            "h_names": (
                "far_baseline",
                "far_dbl_service",
                "far_short_service",
                "near_short_service",
                "near_dbl_service",
                "near_baseline",
            ),
            "v_names": ("dbl_l", "sgl_l", "far_centre", "near_centre", "sgl_r", "dbl_r"),
            "corners": np.array([[-3.05, -6.70], [3.05, -6.70], [3.05, 6.70], [-3.05, 6.70]]),
            "player_pad_m": (1.5, 2.0),
        },
    }


SPORT_SPECS = _build_sport_specs()


# ----------------------------------------------------------------------------- court model
def model_lines(sport: str = "tennis") -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Model line centre segments (name, p0, p1) in metres."""
    return SPORT_SPECS[sport]["lines"]


MODEL_LINES = SPORT_SPECS["tennis"]["lines"]
H_MODEL_Y = SPORT_SPECS["tennis"]["h_model_y"]
V_MODEL_X = SPORT_SPECS["tennis"]["v_model_x"]
MODEL_SAMPLES = SPORT_SPECS["tennis"]["samples"]


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H)
    return p.reshape(-1, 2)


# ----------------------------------------------------------------------------- court fit
def line_mask(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    m = (th > 25) & (hsv[..., 1] < 90) & (hsv[..., 2] > 140)
    return m.astype(np.uint8)


def _hough(mask: np.ndarray) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    lines = cv2.HoughLines(mask * 255, 1, np.pi / 360, 140)
    if lines is None:
        return [], []
    horiz, other = [], []
    for rho, th in lines[:500, 0]:
        deg = math.degrees(th)
        bucket = horiz if 80 <= deg <= 100 else (other if (deg < 70 or deg > 110) else None)
        if bucket is None:
            continue
        if any(abs(rho - r) < 12 and abs(th - t) < math.radians(2.5) for r, t in bucket):
            continue
        bucket.append((float(rho), float(th)))
    return horiz[:8], other[:10]


def _intersect(l1: tuple[float, float], l2: tuple[float, float]) -> np.ndarray | None:
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[math.cos(t1), math.sin(t1)], [math.cos(t2), math.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([r1, r2]))


_CORNERS = SPORT_SPECS["tennis"]["corners"]


def plausible(H: np.ndarray, w: int, h: int, sport: str = "tennis") -> bool:
    """Broadcast view from behind one baseline: far baseline above and narrower than near baseline."""
    fl, fr, nr, nl = project(H, SPORT_SPECS[sport]["corners"])
    if not np.all(np.isfinite([fl, fr, nr, nl])):
        return False
    far_w, near_w = fr[0] - fl[0], nr[0] - nl[0]
    if far_w < 0.15 * w or near_w < far_w or near_w > 2.5 * w:
        return False
    if min(nl[1], nr[1]) - max(fl[1], fr[1]) < 0.2 * h:
        return False
    area = cv2.contourArea(np.array([fl, fr, nr, nl], np.float32))
    return area > 0.08 * w * h and cv2.isContourConvex(np.array([fl, fr, nr, nl], np.float32))


def _score(H: np.ndarray, dil: np.ndarray, sport: str = "tennis") -> float:
    h, w = dil.shape
    if not plausible(H, w, h, sport=sport):
        return -1.0
    p = project(H, SPORT_SPECS[sport]["samples"])
    inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if inside.sum() < 0.7 * len(p):
        return -1.0
    q = p[inside].astype(int)
    hits = dil[q[:, 1], q[:, 0]].sum()
    return float(hits) / len(p)


def fit_court(img: np.ndarray, sport: str = "tennis") -> dict[str, Any] | None:
    spec = SPORT_SPECS[sport]
    mask = line_mask(img)
    dil = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    horiz, other = _hough(mask)
    if len(horiz) < 2 or len(other) < 2:
        return None
    horiz.sort(key=lambda l: l[0] / max(math.sin(l[1]), 1e-6))  # by y at x=0
    # order slanted lines by x at the image middle row
    ym = img.shape[0] / 2
    other.sort(key=lambda l: (l[0] - ym * math.sin(l[1])) / math.cos(l[1]))
    best = (-1.0, None)
    h_ys = spec["h_model_y"]
    v_xs = spec["v_model_x"]
    hy_pairs = [(i, j) for i in range(len(h_ys)) for j in range(i + 1, len(h_ys))]
    vx_pairs = [(i, j) for i in range(len(v_xs)) for j in range(i + 1, len(v_xs))]
    for a in range(len(horiz)):
        for b in range(a + 1, len(horiz)):
            for c in range(len(other)):
                for d in range(c + 1, len(other)):
                    corners = [_intersect(horiz[a], other[c]), _intersect(horiz[a], other[d]),
                               _intersect(horiz[b], other[c]), _intersect(horiz[b], other[d])]
                    if any(p is None for p in corners):
                        continue
                    src_img = np.array(corners, np.float32)
                    for i, j in hy_pairs:
                        for k, l in vx_pairs:
                            mdl = np.array([[v_xs[k], h_ys[i]], [v_xs[l], h_ys[i]],
                                            [v_xs[k], h_ys[j]], [v_xs[l], h_ys[j]]], np.float32)
                            H = cv2.getPerspectiveTransform(mdl, src_img)
                            s = _score(H, dil, sport=sport)
                            if s > best[0]:
                                best = (s, H)
    if best[1] is None:
        return None
    H = refine(best[1], mask, sport=sport)
    score = _score(H, dil, sport=sport)
    return {"H": H, "score": score, "resid_px": residual_px(H, mask, sport=sport), "explained": explained(H, mask, sport=sport)}


def explained(H: np.ndarray, mask: np.ndarray, sport: str = "tennis") -> float:
    """Share of long straight white structures inside the court area that lie on projected model lines."""
    spec = SPORT_SPECS[sport]
    dx, hl = spec["dbl_x"], spec["half_len"]
    h, w = mask.shape
    poly = project(H, np.array([[-dx - 0.5, -hl - 0.5], [dx + 0.5, -hl - 0.5],
                                [dx + 0.5, hl + 0.5], [-dx - 0.5, hl + 0.5]])).astype(np.int32)
    area = np.zeros_like(mask); cv2.fillPoly(area, [poly], 1)
    segs = cv2.HoughLinesP(mask * 255, 1, np.pi / 360, 60, minLineLength=80, maxLineGap=6)
    if segs is None:
        return 0.0
    model = np.zeros_like(mask)
    for _, a, b in spec["lines"]:
        pa, pb = project(H, np.array([a, b]))
        cv2.line(model, tuple(int(v) for v in pa), tuple(int(v) for v in pb), 1, 9)
    tot = hit = 0.0
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(int):
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        if not (0 <= mx < w and 0 <= my < h) or not area[my, mx]:
            continue
        L = math.hypot(x2 - x1, y2 - y1)
        on = sum(model[int(y1 + (y2 - y1) * t), int(x1 + (x2 - x1) * t)] for t in np.linspace(0, 1, 9)) / 9
        tot += L; hit += L * on
    return hit / tot if tot else 0.0


def _line_pixels(H: np.ndarray, mask: np.ndarray, a: np.ndarray, b: np.ndarray, tol: float = 4.0) -> np.ndarray:
    pa, pb = project(H, np.array([a, b]))
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    d = pb - pa
    L = np.linalg.norm(d)
    if L < 1:
        return np.empty((0, 2))
    n = np.array([-d[1], d[0]]) / L
    t = ((pts - pa) @ d) / (L * L)
    dist = np.abs((pts - pa) @ n)
    sel = (dist < tol) & (t > 0.02) & (t < 0.98)
    return pts[sel]


def refine(H: np.ndarray, mask: np.ndarray, iters: int = 3, sport: str = "tennis") -> np.ndarray:
    """Refit each model line to its nearby white pixels, then re-estimate H from line intersections."""
    spec = SPORT_SPECS[sport]
    lines = spec["lines"]
    for _ in range(iters):
        fitted: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, a, b in lines:
            px = _line_pixels(H, mask, a, b)
            if len(px) < 40:
                continue
            vx, vy, x0, y0 = cv2.fitLine(px.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            fitted[name] = (np.array([x0, y0]), np.array([vx, vy]))
        src, dst = [], []
        mdl = {n: (a, b) for n, a, b in lines}
        for hn in spec["h_names"]:
            for vn in spec["v_names"]:
                if hn not in fitted or vn not in fitted:
                    continue
                if sport == "tennis":
                    if vn == "centre" and "baseline" in hn:
                        continue
                    if vn.startswith("dbl") and "service" in hn:
                        continue
                else:
                    if vn == "far_centre" and not hn.startswith("far_"):
                        continue
                    if vn == "near_centre" and not hn.startswith("near_"):
                        continue
                (p1, d1), (p2, d2) = fitted[hn], fitted[vn]
                A = np.array([d1, -d2]).T
                if abs(np.linalg.det(A)) < 1e-6:
                    continue
                t = np.linalg.solve(A, p2 - p1)
                dst.append(p1 + d1 * t[0])
                src.append([mdl[vn][0][0], mdl[hn][0][1]])
        if len(src) < 6:
            break
        Hn, _ = cv2.findHomography(np.array(src, np.float64), np.array(dst, np.float64), 0)
        if Hn is None:
            break
        H = Hn
    return H


def residual_px(H: np.ndarray, mask: np.ndarray, sport: str = "tennis") -> float:
    """RMS distance of white pixels to the projected model lines they belong to."""
    ds = []
    for _, a, b in SPORT_SPECS[sport]["lines"]:
        px = _line_pixels(H, mask, a, b, tol=4.0)
        if len(px) == 0:
            continue
        pa, pb = project(H, np.array([a, b]))
        d = pb - pa
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        ds.append(np.abs((px - pa) @ n))
    if not ds:
        return 99.0
    v = np.concatenate(ds)
    # the painted line is ~3-8 px wide; centre error is the median abs offset
    return float(np.median(v))


def frame_court_score(frame: np.ndarray, H: np.ndarray, sport: str = "tennis") -> float:
    """Fraction of projected model line samples on white pixels of this frame (camera-cut check)."""
    dil = cv2.dilate(line_mask(frame), np.ones((5, 5), np.uint8))
    return _score(H, dil, sport=sport)


# ----------------------------------------------------------------------------- video helpers
class Clip:
    def __init__(self, path: Path):
        self.cap = cv2.VideoCapture(str(path))
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._pos = -1

    def read(self, f: int) -> np.ndarray | None:
        if f != self._pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = self.cap.read()
        self._pos = f if ok else -1
        return fr if ok else None

    def median(self, k: int = 25, lo: int = 0, hi: int | None = None) -> np.ndarray | None:
        hi = self.n - 1 if hi is None else min(hi, self.n - 1)
        frames = [self.read(int(i)) for i in np.linspace(lo, hi, k)]
        frames = [f for f in frames if f is not None]
        self._pos = -1
        return np.median(np.stack(frames), axis=0).astype(np.uint8) if frames else None


def is_doubles(clip: Clip, med: np.ndarray, H: np.ndarray, sport: str = "tennis") -> bool:
    """Count person-sized foreground blobs standing in or near the court; 3+ in most frames = doubles."""
    spec = SPORT_SPECS[sport]
    dx, hl = spec["dbl_x"], spec["half_len"]
    px_m, py_m = spec["player_pad_m"]
    hgt, wid = med.shape[:2]
    court = project(H, np.array([[-dx - px_m, -hl - py_m], [dx + px_m, -hl - py_m],
                                 [dx + px_m, hl + py_m], [-dx - px_m, hl + py_m]])).astype(np.float32)
    counts = []
    for i in np.linspace(0, clip.n - 1, 12).astype(int):
        fr = clip.read(int(i))
        if fr is None:
            continue
        fg = (np.abs(fr.astype(int) - med.astype(int)).max(2) > 40).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(fg)
        c = 0
        for j in range(1, n):
            x, y, w, h, a = st[j]
            if a < 600 or h < 1.2 * w or h > 0.6 * hgt:
                continue
            if cv2.pointPolygonTest(court, (float(x + w / 2), float(y + h)), False) >= 0:
                c += 1
        counts.append(c)
    clip._pos = -1
    return bool(counts) and float(np.median(counts)) >= 3


# ----------------------------------------------------------------------------- ball track
def read_ball_csv(path: Path) -> list[tuple[int, float, float]]:
    with path.open() as f:
        return [(int(r["Frame"]), float(r["X"]), float(r["Y"])) for r in csv.DictReader(f) if r["Visibility"] == "1"]


def read_interp(path: Path, min_conf: float = 0.3) -> dict[int, tuple[float, float]]:
    """RacketVision interp_ball/<match>/<rally>/results.csv: per-frame BallTrack predictions, gaps interpolated."""
    with path.open() as f:
        return {int(r["Frame"]): (float(r["X"]), float(r["Y"])) for r in csv.DictReader(f)
                if r["Visibility"] == "1" and float(r["Confidence"]) >= min_conf}


def interp_candidates(dense: dict[int, tuple[float, float]], gt: list[tuple[int, float, float]]) -> list[dict[str, Any]]:
    """Slide a 19-frame window over the dense track; keep bounce-shaped kinks; one per 8 frames."""
    gtd = {f: (x, y) for f, x, y in gt}
    found: list[dict[str, Any]] = []
    for t in sorted(dense):
        win = [(f, *dense[f], 0.0) for f in range(t - 9, t + 10) if f in dense]
        if len(win) < 15:
            continue
        ct = contact_from_track(win)
        if ct is None or abs(ct["t_contact"] - t) > 1.5:
            continue
        # the predicted track must agree with a human label near the contact (within 8 frames, 6 px)
        near = [f for f in gtd if abs(f - t) <= 8 and f in dense]
        if not near or min(math.dist(gtd[f], dense[f]) for f in near) > 6:
            continue
        ct["track"] = win
        found.append(ct)
    out: list[dict[str, Any]] = []
    for c in sorted(found, key=lambda c: -c["smooth_rms"] / max(c["piece_rms"], 0.1)):
        if all(abs(c["t_contact"] - o["t_contact"]) > 8 for o in out):
            out.append(c)
    return sorted(out, key=lambda c: c["t_contact"])


def sparse_kinks(pts: list[tuple[int, float, float]]) -> list[tuple[int, int, int]]:
    """Brackets (f0, f1, f2) where the labelled track turns upward in the image (bounce or hit)."""
    out = []
    for i in range(1, len(pts) - 1):
        (f0, x0, y0), (f1, x1, y1), (f2, x2, y2) = pts[i - 1], pts[i], pts[i + 1]
        if f1 - f0 > 13 or f2 - f1 > 13:
            continue
        vy1, vy2 = (y1 - y0) / (f1 - f0), (y2 - y1) / (f2 - f1)
        if vy2 - vy1 < -2.0:
            out.append((f0, f1, f2))
    return out


def dense_track(clip: Clip, med: np.ndarray, pts: list[tuple[int, float, float]], f0: int, f2: int,
                frames: dict[int, np.ndarray]) -> list[tuple[int, float, float, float]]:
    """Per-frame ball centre (f, x, y, elongation px) between two labelled frames."""
    lab = {f: (x, y) for f, x, y in pts}
    fs = sorted(lab)
    def guess(f: int) -> tuple[float, float]:
        lo = max([k for k in fs if k <= f], default=fs[0]); hi = min([k for k in fs if k >= f], default=fs[-1])
        if lo == hi:
            return lab[lo]
        t = (f - lo) / (hi - lo)
        return lab[lo][0] + (lab[hi][0] - lab[lo][0]) * t, lab[lo][1] + (lab[hi][1] - lab[lo][1]) * t
    out = []
    prev = None
    for f in range(f0, f2 + 1):
        fr = frames.get(f)
        if fr is None:
            fr = clip.read(f)
            if fr is None:
                break
            frames[f] = fr
        gx, gy = guess(f) if prev is None else prev
        if prev is None or f in lab:
            gx, gy = guess(f)
        R = 45
        x0, y0 = int(max(0, gx - R)), int(max(0, gy - R))
        x1, y1 = int(min(fr.shape[1], gx + R)), int(min(fr.shape[0], gy + R))
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        d = np.abs(fr[y0:y1, x0:x1].astype(int) - med[y0:y1, x0:x1].astype(int)).max(2)
        m = (d > 35).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        best = None
        for j in range(1, n):
            a = st[j, 4]
            if a < 4 or a > 350:
                continue
            cx, cy = cen[j][0] + x0, cen[j][1] + y0
            dist = math.hypot(cx - gx, cy - gy)
            if best is None or dist < best[0]:
                best = (dist, cx, cy, max(st[j, 2], st[j, 3]))
        if best is not None and best[0] < 30:
            out.append((f, best[1], best[2], float(best[3])))
            prev = (best[1] + (best[1] - out[-2][1] if len(out) > 1 else 0), best[2] + (best[2] - out[-2][2] if len(out) > 1 else 0))
        else:
            prev = None
    return out


def _fit_line(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    c = p.mean(0)
    u, s, vt = np.linalg.svd(p - c)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    rms = float(np.sqrt(np.mean(((p - c) @ n) ** 2)))
    return c, d, rms


def contact_from_track(tr: list[tuple[int, float, float, float]]) -> dict[str, Any] | None:
    """Split the dense track into incoming / outgoing straight runs; contact = their intersection."""
    if len(tr) < 7:
        return None
    best = None
    P = np.array([[x, y] for _, x, y, _ in tr])
    F = np.array([f for f, *_ in tr])
    for s in range(3, len(tr) - 2):
        a, b = P[max(0, s - 4):s], P[s:s + 4]
        if len(a) < 3 or len(b) < 3:
            continue
        ca, da, ra = _fit_line(a)
        cb, db, rb = _fit_line(b)
        # orient along motion
        if (a[-1] - a[0]) @ da < 0: da = -da
        if (b[-1] - b[0]) @ db < 0: db = -db
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(da @ db)))))
        A = np.array([da, -db]).T
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        t = np.linalg.solve(A, cb - ca)
        c = ca + da * t[0]
        cost = ra + rb
        if best is None or cost < best["cost"]:
            best = {"cost": cost, "contact": c, "rms": max(ra, rb), "angle": ang, "split": s,
                    "f_last_in": int(F[s - 1]), "f_first_out": int(F[s]),
                    "p_last_in": P[s - 1], "p_first_out": P[s],
                    "v_in": float(np.linalg.norm(a[-1] - a[0]) / max(1, F[s - 1] - F[max(0, s - 4)])),
                    "v_out": float(np.linalg.norm(b[-1] - b[0]) / max(1, F[min(len(F) - 1, s + 3)] - F[s])),
                    "elong": float(np.median([e for *_, e in tr]))}
    if best is None:
        return None
    # contact must sit between the last incoming and first outgoing ball positions (plus slack)
    c, pi, po = best["contact"], best["p_last_in"], best["p_first_out"]
    if np.linalg.norm(c - pi) > best["v_in"] * 1.5 * (best["f_first_out"] - best["f_last_in"]) + 6:
        return None
    if not (MIN_KINK_DEG <= best["angle"] <= MAX_KINK_DEG) or best["rms"] > 4.0:
        return None
    # time of contact: walk from last incoming frame at incoming speed
    tc = best["f_last_in"] + float(np.linalg.norm(c - pi)) / max(best["v_in"], 1e-3)
    best["t_contact"] = tc
    # A flight arc (including its image-space apex) is smooth: one quadratic in time fits it.
    # A bounce is a velocity jump: one quadratic fails, two pieces split at contact fit well.
    sel = np.abs(F - tc) <= 9
    Fw, Pw = F[sel].astype(float), P[sel]
    pre, post = Fw < tc, Fw >= tc
    if pre.sum() < 3 or post.sum() < 3:
        return None
    def rms(fs: np.ndarray, ps: np.ndarray, deg: int) -> float:
        r = [ps[:, k] - np.polyval(np.polyfit(fs, ps[:, k], deg), fs) for k in (0, 1)]
        return float(np.sqrt(np.mean(np.concatenate(r) ** 2)))
    one = rms(Fw, Pw, 2)
    two = math.sqrt((rms(Fw[pre], Pw[pre], 1) ** 2 * pre.sum() + rms(Fw[post], Pw[post], 1) ** 2 * post.sum()) / len(Fw))
    best["smooth_rms"], best["piece_rms"] = round(one, 2), round(two, 2)
    if one < BOUNCE_MIN_RMS or one < BOUNCE_RATIO * two:
        return None
    return best


def near_player(frame: np.ndarray, med: np.ndarray, p: np.ndarray, pad: int = 50) -> bool:
    """True if a person-sized foreground blob sits at the contact point (likely a racket hit)."""
    fg = (np.abs(frame.astype(int) - med.astype(int)).max(2) > 40).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(fg)
    for j in range(1, n):
        x, y, w, h, a = st[j]
        if a < 600:
            continue
        if x - pad <= p[0] <= x + w + pad and y - pad <= p[1] <= y + h + pad:
            return True
    return False


# ----------------------------------------------------------------------------- labelling
def _px_per_cm(Hinv: np.ndarray, H: np.ndarray, p_img: np.ndarray, axis: int) -> float:
    c = project(Hinv, p_img[None])[0]
    d = np.zeros(2); d[axis] = 0.01  # 1 cm in metres
    q = project(H, np.array([c, c + d]))
    return float(np.linalg.norm(q[1] - q[0]))


def label_contact(H: np.ndarray, resid_px: float, contact_img: np.ndarray, shown_img: np.ndarray,
                  contact_rms_px: float, doubles: bool, sport: str = "tennis") -> dict[str, Any]:
    spec = SPORT_SPECS[sport]
    Hinv = np.linalg.inv(H)
    # ball/cork centre sits one radius above its ground contact; shift down by r in image pixels
    s_x = _px_per_cm(Hinv, H, contact_img, 0)
    ground_img = contact_img + np.array([0.0, spec["ball_radius_cm"] * s_x])
    X, Y = project(Hinv, ground_img[None])[0]
    half_w = spec["dbl_x"] if doubles else spec["sgl_x"]
    dx, dy = half_w - abs(X), spec["half_len"] - abs(Y)  # metres, positive inside, to outer edge
    if not doubles and dx < dy:
        line, d, axis = ("right_sideline" if X > 0 else "left_sideline"), dx, 0
    elif doubles and dx < dy:
        return {"skip": "doubles sideline"}
    else:
        line, d, axis = ("near_baseline" if Y > 0 else "far_baseline"), dy, 1
    if dx < 0 and dy < 0:
        d = -math.hypot(dx, dy)
    margin_cm = d * 100.0 + spec["contact_radius_cm"]
    px_cm = _px_per_cm(Hinv, H, ground_img, axis)
    cm_per_px = 1.0 / max(px_cm, 1e-6)
    shown_ground = shown_img + np.array([0.0, spec["ball_radius_cm"] * s_x])
    Xs, Ys = project(Hinv, shown_ground[None])[0]
    offset_cm = abs((Xs - X) if axis == 0 else (Ys - Y)) * 100.0
    fit_cm = (resid_px + 2.0 * contact_rms_px) * cm_per_px
    threshold_cm = THRESHOLD_K * cm_per_px + offset_cm + fit_cm
    if abs(margin_cm) < threshold_cm:
        gt = "REVIEW"
    else:
        gt = "IN" if margin_cm > 0 else "OUT"
    return {"line": line, "court_xy_m": [round(float(X), 3), round(float(Y), 3)], "margin_cm": round(margin_cm, 2),
            "cm_per_px": round(cm_per_px, 3), "offset_cm": round(offset_cm, 2), "fit_cm": round(fit_cm, 2),
            "threshold_cm": round(threshold_cm, 2), "ground_truth": gt, "ground_img": ground_img.tolist()}


# ----------------------------------------------------------------------------- per clip
MIN_FIT_SCORE = 0.90
MAX_RESID_PX = 2.0
MIN_FRAME_SCORE = 0.75
WINDOW = 300  # frames per court-fit window when the whole clip does not fit
MAX_SHOWN_PX = 12.0
BOUNCE_MIN_RMS = 0.5  # px: a single smooth quadratic must miss the track by at least this
BOUNCE_RATIO = 1.0   # and be this many times worse than the two-piece fit
MIN_KINK_DEG, MAX_KINK_DEG = 20.0, 95.0  # bounce bends the image track; a racket hit reverses it (>95)  # ball in the shown frame must be this close to the estimated contact


def process_clip(raw: Path, match: str, rally: str, near_cm: float, sport: str = "tennis") -> dict[str, Any]:
    spec = SPORT_SPECS[sport]
    vid = raw / sport / "videos" / f"{match}_{rally}.mp4"
    csvp = raw / sport / "all" / match / "csv" / f"{rally}_ball.csv"
    info: dict[str, Any] = {"clip": f"{match}_{rally}", "sport": sport, "bounces": [], "drops": {}}
    def drop(why: str) -> None:
        info["drops"][why] = info["drops"].get(why, 0) + 1
    if not vid.exists() or not csvp.exists():
        info["status"] = "missing"; return info
    clip = Clip(vid)
    med = clip.median()
    if med is None:
        info["status"] = "no_frames"; return info
    def good(ft: dict[str, Any] | None) -> bool:
        return ft is not None and ft["score"] >= MIN_FIT_SCORE and ft["resid_px"] <= MAX_RESID_PX
    fit = fit_court(med, sport=sport)
    # windows: (lo, hi, median, fit). Whole clip if it fits; else 5 s windows (camera cuts, replays)
    if good(fit):
        windows = [(0, clip.n, med, fit)]
    else:
        windows = []
        for lo in range(0, clip.n, WINDOW):
            wm = clip.median(15, lo, lo + WINDOW - 1)
            wf = fit_court(wm, sport=sport) if wm is not None else None
            if good(wf):
                windows.append((lo, lo + WINDOW, wm, wf))
        clip._pos = -1
    if not windows:
        info["status"] = f"court_fit_failed({None if fit is None else round(fit['score'], 2)})"; return info
    med, fit = windows[0][2], windows[0][3]
    doubles = is_doubles(clip, med, fit["H"], sport=sport)
    info.update(status="ok", windows=len(windows), fit_score=round(fit["score"], 3), resid_px=round(fit["resid_px"], 2),
                explained=round(fit["explained"], 3), doubles=doubles)
    pts = read_ball_csv(csvp)
    ip = raw / sport / "interp_ball" / match / rally / "results.csv"
    if not ip.exists():
        info["status"] = "no_interp_ball"; return info
    frames: dict[int, np.ndarray] = {}
    seen_first = False
    for ct in interp_candidates(read_interp(ip), pts):
        tr = ct["track"]
        tc = ct["t_contact"]
        win = [w for w in windows if w[0] <= tc - 9 and tc + 9 < w[1]]
        if not win:
            drop("no_court_window"); continue
        _, _, med, fit = win[0]
        H = fit["H"]
        if spec["skip_first_serve"] and not seen_first:  # first bounce of the tennis clip is the serve
            seen_first = True; drop("serve"); continue
        shown_f = int(round(tc))
        shown = frames.get(shown_f) if shown_f in frames else clip.read(shown_f)
        if shown is None:
            drop("no_frame"); continue
        if near_player(shown, med, ct["contact"]):
            drop("near_player"); continue
        if frame_court_score(shown, H, sport=sport) < MIN_FRAME_SCORE:
            drop("camera_moved"); continue
        trd = {f: (x, y) for f, x, y, _ in tr}
        if shown_f not in trd:
            drop("ball_not_found_in_shown_frame"); continue
        if np.linalg.norm(np.array(trd[shown_f]) - ct["contact"]) > MAX_SHOWN_PX:
            drop("shown_ball_far_from_contact"); continue
        lab = label_contact(H, fit["resid_px"], ct["contact"], np.array(trd[shown_f]), ct["rms"], doubles, sport=sport)
        if "skip" in lab:
            drop(lab["skip"]); continue
        if abs(lab["margin_cm"]) > near_cm:
            drop("far_from_line"); continue
        lab.update(frame=shown_f, contact_img=[round(float(v), 1) for v in ct["contact"]],
                   ball_img=[round(float(v), 1) for v in trd[shown_f]], kink_deg=round(ct["angle"], 1),
                   track_rms_px=round(ct["rms"], 2), smooth_rms_px=ct["smooth_rms"], piece_rms_px=ct["piece_rms"], t_contact=round(tc, 2), elong_px=ct["elong"])
        lab["_frame"] = shown
        info["bounces"].append(lab)
    return info


# ----------------------------------------------------------------------------- output
REASON = {
    "IN": "The {obj} contact patch is on or inside the {line} from this broadcast view.",
    "OUT": "A gap of court surface separates the {obj} contact patch from the outer edge of the {line}.",
    "REVIEW": "The {obj} is too close to the outer edge of the {line} for this frame to resolve the contact.",
}


def make_record(split: str, idx: int, clip_id: str, b: dict[str, Any], out: Path, crop: int, sport: str = "tennis") -> dict[str, Any]:
    spec = SPORT_SPECS[sport]
    fr = b.pop("_frame")
    h, w = fr.shape[:2]
    # crop around the contact with a deterministic jitter so the ball is not always centred
    rng = np.random.default_rng(int(hashlib.sha256(f"{sport}:{clip_id}:{b['frame']}".encode()).hexdigest()[:8], 16))
    cx, cy = np.array(b["contact_img"]) + rng.integers(-crop // 5, crop // 5 + 1, 2)
    x0 = int(min(max(0, cx - crop / 2), w - crop)); y0 = int(min(max(0, cy - crop / 2), h - crop))
    img = fr[y0:y0 + crop, x0:x0 + crop]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    data = buf.tobytes()
    sid = f"{split}_{idx:05d}"
    rel = f"images/{split}/{sid}.jpg"
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    (out / rel).write_bytes(data)
    gt = b["ground_truth"]
    line_txt = b["line"].replace("_", " ")
    target = {"call": gt,
              "margin_cm": round(b["margin_cm"], 1) if gt == "REVIEW" else round(b["margin_cm"] * 2) / 2,
              "reason": REASON[gt].format(obj=spec["obj_name"], line=line_txt)}
    target_json = json.dumps(target, ensure_ascii=True)
    prompt = build_prompt(sport)
    match, rally = clip_id.rsplit("_", 1)
    return {
        "id": sid, "split": split, "image_path": rel, "image_sha256": hashlib.sha256(data).hexdigest(),
        "param_tuple": [sport, clip_id, b["frame"]], "sport": sport, "camera": "broadcast_real",
        "palette_name": "real", "width": crop, "height": crop,
        "line_width_cm": spec["line_w_cm"], "ball_radius_cm": spec["ball_radius_cm"], "contact_radius_cm": spec["contact_radius_cm"],
        "margin_cm": b["margin_cm"], "cm_per_px": b["cm_per_px"], "blur_px": b["elong_px"],
        "blur_width_cm": b["offset_cm"], "threshold_cm": b["threshold_cm"], "jpeg_quality": 92,
        "shadow_strength": None, "occlusion_type": "real", "ground_truth": gt, "is_clear": gt != "REVIEW",
        "prompt": prompt, "target_json": target_json,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
            {"role": "assistant", "content": [{"type": "text", "text": target_json}]},
        ],
        "images": [rel],
        "source": {
            "dataset": f"RacketVision ({HF_REPO})", "licence": LICENCE,
            "video": f"{sport}/videos/{clip_id}.mp4", "ball_csv": f"{sport}/all/{match}/csv/{rally}_ball.csv",
            "frame_index": b["frame"], "crop_xywh": [x0, y0, crop, crop],
            "label_method": "geometry: court homography + dense ball track contact; |margin| < threshold -> REVIEW",
            "line": b["line"], "court_xy_m": b["court_xy_m"], "contact_img": b["contact_img"], "ball_img": b["ball_img"],
            "offset_cm": b["offset_cm"], "fit_cm": b["fit_cm"], "kink_deg": b["kink_deg"],
            "track_rms_px": b["track_rms_px"], "smooth_rms_px": b["smooth_rms_px"], "piece_rms_px": b["piece_rms_px"], "t_contact": b["t_contact"], "hand_checked": False,
        },
    }


def download(raw: Path, clips: list[tuple[str, str]], sport: str = "tennis") -> None:
    import concurrent.futures as cf
    import urllib.request
    files = [f"{sport}/info/train.json", f"{sport}/info/val.json", f"{sport}/info/test.json"]
    for m, r in clips:
        files += [f"{sport}/videos/{m}_{r}.mp4", f"{sport}/all/{m}/csv/{r}_ball.csv",
                  f"{sport}/interp_ball/{m}/{r}/results.csv"]
    def get(rel: str) -> None:
        p = raw / rel
        if p.exists() and p.stat().st_size > 0:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{HF_BASE}/{rel}", p)
    with cf.ThreadPoolExecutor(16) as ex:
        list(ex.map(get, files))


def _work(args: tuple[str, str, str, float, str]) -> dict[str, Any]:
    raw, m, r, near, sport = args
    try:
        return process_clip(Path(raw), m, r, near, sport=sport)
    except Exception as e:  # one bad clip must not stop the run
        return {"clip": f"{m}_{r}", "sport": sport, "status": f"error: {e}", "bounces": [], "drops": {}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="RacketVision root (holds <sport>/videos, <sport>/all, <sport>/info)")
    ap.add_argument("--out", type=Path, default=_THIS_DIR / "data_real")
    ap.add_argument("--sport", choices=["tennis", "badminton"], default="tennis", help="RacketVision sport to process")
    ap.add_argument("--download", action="store_true", help="fetch CSVs, videos and splits from the Hub first")
    ap.add_argument("--near-cm", type=float, default=150.0)
    ap.add_argument("--crop", type=int, default=640)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="max clips per split (debug)")
    a = ap.parse_args()
    import urllib.request
    info_dir = a.raw / a.sport / "info"
    if a.download and not (info_dir / "train.json").exists():
        info_dir.mkdir(parents=True, exist_ok=True)
        for s in ("train", "val", "test"):
            urllib.request.urlretrieve(f"{HF_BASE}/{a.sport}/info/{s}.json", info_dir / f"{s}.json")
    sp = {s: [tuple(x) for x in json.load(open(info_dir / f"{s}.json"))] for s in ("train", "val", "test")}
    prefix = "real" if a.sport == "tennis" else f"real_{a.sport}"
    splits = {f"{prefix}_train": sp["train"], f"{prefix}_test": sp["val"] + sp["test"]}
    tr_m = {m for m, _ in splits[f"{prefix}_train"]}; te_m = {m for m, _ in splits[f"{prefix}_test"]}
    assert not tr_m & te_m, "match overlap between splits"
    if a.limit:
        splits = {k: v[: a.limit] for k, v in splits.items()}
    if a.download:
        download(a.raw, [c for v in splits.values() for c in v], sport=a.sport)
    import multiprocessing as mp
    a.out.mkdir(parents=True, exist_ok=True)
    log_path = a.out / "build_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for split, clips in splits.items():
        with mp.get_context("spawn").Pool(a.workers) as pool:
            infos = pool.map(_work, [(str(a.raw), m, r, a.near_cm, a.sport) for m, r in clips], chunksize=1)
        recs = []
        for inf in infos:
            for b in inf["bounces"]:
                recs.append(make_record(split, len(recs), inf["clip"], b, a.out, a.crop, sport=a.sport))
            inf.pop("bounces")
        with (a.out / f"{split}.jsonl").open("w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=True) + "\n")
        from collections import Counter
        log[split] = {"clips": len(clips), "clips_ok": sum(1 for i in infos if i["status"] == "ok"),
                      "frames": len(recs), "labels": dict(Counter(r["ground_truth"] for r in recs)),
                      "drops": dict(sum((Counter(i["drops"]) for i in infos), Counter())),
                      "clip_status": dict(Counter(i["status"].split("(")[0] for i in infos)), "per_clip": infos}
        print(split, {k: v for k, v in log[split].items() if k != "per_clip"})
    log_path.write_text(json.dumps(log, indent=1, default=str))


def build_real_eval(out_dir: Path) -> dict[str, Any]:
    """Merge tennis + badminton real splits into real_eval.jsonl, keeping each row's split field."""
    from collections import Counter

    source_files = [
        "real_test.jsonl",
        "real_train.jsonl",
        "real_badminton_test.jsonl",
        "real_badminton_train.jsonl",
    ]
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for fname in source_files:
        p = out_dir / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["id"] in seen_ids:
                continue
            seen_ids.add(rec["id"])
            rows.append(rec)

    eval_path = out_dir / "real_eval.jsonl"
    with eval_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")

    by_sport: dict[str, dict[str, int]] = {}
    for sport in sorted({r["sport"] for r in rows}):
        sub = [r for r in rows if r["sport"] == sport]
        by_sport[sport] = {
            "total": len(sub),
            **dict(Counter(r["ground_truth"] for r in sub)),
        }
    return {
        "total": len(rows),
        "labels": dict(Counter(r["ground_truth"] for r in rows)),
        "by_sport": by_sport,
        "path": str(eval_path),
    }


def render_real_contact_sheet(out_dir: Path, jsonl_name: str = "real_eval.jsonl") -> Path:
    """Render a labeled contact sheet of real_eval frames under data_real/images/ (git-ignored)."""
    from PIL import Image, ImageDraw, ImageFont

    rows = [json.loads(line) for line in (out_dir / jsonl_name).read_text(encoding="utf-8").splitlines() if line.strip()]
    cols = 6
    grid_rows = math.ceil(len(rows) / cols)
    tile_w, tile_h = 260, 260
    label_h = 42
    pad = 10
    title_h = 44

    sheet_w = pad + cols * (tile_w + pad)
    sheet_h = title_h + pad + grid_rows * (tile_h + label_h + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (247, 246, 242))
    draw = ImageDraw.Draw(sheet)

    def _font(sz: int):
        for cand in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            if Path(cand).exists():
                try:
                    return ImageFont.truetype(cand, size=sz)
                except OSError:
                    pass
        return ImageFont.load_default()

    f_title = _font(18)
    f_badge = _font(12)
    f_meta = _font(11)
    draw.text((pad, 12), f"Line Judge real_eval contact sheet ({len(rows)} frames; git-ignored review copy)", fill=(28, 30, 34), font=f_title)

    badge_colors = {
        "IN": ((28, 128, 72), (255, 255, 255)),
        "OUT": ((184, 52, 48), (255, 255, 255)),
        "REVIEW": ((188, 124, 24), (255, 255, 255)),
    }

    for idx, rec in enumerate(rows):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = title_h + pad + r * (tile_h + label_h + pad)
        img_p = out_dir / rec["image_path"]
        frame = Image.open(img_p).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        draw.rectangle([x0 - 1, y0 - 1, x0 + tile_w, y0 + tile_h + label_h], fill=(255, 255, 255), outline=(212, 210, 204), width=1)
        sheet.paste(frame, (x0, y0))

        ly = y0 + tile_h + 5
        gt = rec["ground_truth"]
        bg_c, fg_c = badge_colors[gt]
        bw = 56 if gt == "REVIEW" else 38
        draw.rounded_rectangle([x0 + 5, ly, x0 + 5 + bw, ly + 16], radius=3, fill=bg_c)
        draw.text((x0 + 10, ly + 1), gt, fill=fg_c, font=f_badge)
        draw.text((x0 + 10 + bw, ly + 1), f"{rec['sport']} · {rec['id']}", fill=(34, 36, 40), font=f_meta)
        draw.text((x0 + 5, ly + 20), f"m={rec['margin_cm']:+.1f}cm | t={rec['threshold_cm']:.1f}cm | {rec['source']['line']}", fill=(96, 98, 104), font=f_meta)

    sheet_path = out_dir / "images" / "real_eval_contact_sheet.png"
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path, format="PNG", optimize=True)
    return sheet_path


if __name__ == "__main__":
    main()
