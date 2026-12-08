"""Synthetic court frame renderer for Line Judge.

Renders single-frame top-down and oblique views of a ball or shuttlecock
landing near a court boundary line across tennis, pickleball, and badminton.

Coordinate convention (world space, cm):
- Court plane is z = 0.
- Main boundary line occupies x in [-line_width_cm, 0], running along y.
- x = 0 is the outer edge of the line.
- In-bounds court is x <= 0 (interior surface x < -line_width_cm).
- Out-of-bounds apron is x > 0.
- A perpendicular interior line (corner or service T-junction) extends strictly
  into x <= 0 so the in-bounds side is geometrically unambiguous even under
  unseen court color palettes.
- Ball/shuttle contact patch is a disk of radius contact_radius_cm centered at
  (contact_x_cm, contact_y_cm).
- Signed margin: margin_cm = contact_radius_cm - contact_x_cm.
    margin_cm > 0  => contact patch touches or crosses inside the line (IN)
    margin_cm < 0  => gap between outer line edge and contact patch (OUT)
- Per-image resolvable threshold:
    threshold_cm = k * cm_per_px + blur_width_cm
  where cm_per_px is the exact projection scale along the line-normal at the
  contact point and blur_width_cm is the effective motion blur width along
  the line-normal. |margin_cm| < threshold_cm => REVIEW, else IN/OUT.
"""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SPORTS = ("tennis", "pickleball", "badminton")

TRAIN_CAMERAS = (
    "top_down",
    "oblique_baseline",
    "oblique_sideline",
    "oblique_corner",
)
SHIFT_CAMERAS = ("oblique_low_wide",)
ALL_CAMERAS = TRAIN_CAMERAS + SHIFT_CAMERAS

# (name, inner_court_rgb, outer_apron_rgb, line_rgb)
TRAIN_PALETTES: dict[str, list[tuple[str, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]]] = {
    "tennis": [
        ("us_open_blue", (54, 98, 150), (63, 122, 82), (242, 244, 245)),
        ("clay_terracotta", (176, 92, 62), (146, 76, 52), (244, 242, 236)),
        ("grass_classic", (68, 128, 62), (52, 102, 48), (245, 246, 242)),
        ("indoor_slate", (74, 86, 122), (96, 102, 114), (240, 242, 246)),
    ],
    "pickleball": [
        ("tourney_blue_green", (46, 106, 158), (64, 134, 86), (244, 245, 246)),
        ("navy_grey", (48, 68, 108), (118, 124, 130), (243, 243, 240)),
        ("teal_slate", (44, 122, 126), (82, 92, 104), (244, 246, 245)),
    ],
    "badminton": [
        ("emerald_classic", (38, 122, 84), (30, 96, 68), (245, 245, 240)),
        ("forest_yellow_line", (34, 106, 74), (26, 84, 58), (240, 224, 112)),
        ("arena_teal", (36, 110, 116), (48, 86, 96), (244, 245, 242)),
    ],
}

# Unseen palettes strictly reserved for shift-eval
SHIFT_PALETTES: dict[str, list[tuple[str, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]]] = {
    "tennis": [
        ("shift_ochre_teal", (184, 132, 66), (44, 104, 112), (245, 243, 238)),
        ("shift_burgundy_cream", (134, 56, 74), (178, 166, 146), (244, 244, 242)),
        ("shift_charcoal_mint", (62, 68, 76), (92, 146, 128), (240, 244, 242)),
    ],
    "pickleball": [
        ("shift_coral_olive", (182, 96, 84), (96, 114, 68), (245, 244, 240)),
        ("shift_plum_sand", (102, 68, 116), (176, 158, 126), (244, 244, 242)),
        ("shift_rust_cyan", (156, 84, 56), (58, 134, 152), (243, 245, 246)),
    ],
    "badminton": [
        ("shift_maple_wood", (186, 142, 94), (152, 114, 74), (246, 246, 242)),
        ("shift_indigo_slate", (66, 74, 136), (78, 82, 98), (244, 236, 164)),
        ("shift_olive_charcoal", (108, 116, 62), (62, 66, 70), (244, 245, 240)),
    ],
}

BALL_COLORS: dict[str, list[tuple[int, int, int]]] = {
    "tennis": [(214, 234, 72), (204, 226, 64), (222, 238, 84)],
    "pickleball": [(228, 236, 56), (154, 232, 66), (242, 146, 54)],
    "badminton": [(244, 244, 240), (238, 238, 232)],
}

SPORT_SPECS: dict[str, dict[str, tuple[float, float]]] = {
    "tennis": {
        "line_width_cm": (4.8, 5.4),
        "ball_radius_cm": (3.25, 3.45),
        "contact_radius_cm": (1.95, 2.35),
    },
    "pickleball": {
        "line_width_cm": (4.9, 5.3),
        "ball_radius_cm": (3.60, 3.80),
        "contact_radius_cm": (1.55, 1.95),
    },
    "badminton": {
        "line_width_cm": (3.8, 4.2),
        "ball_radius_cm": (1.30, 1.45),
        "contact_radius_cm": (1.20, 1.38),
    },
}

DEFAULT_THRESHOLD_K = 2.5


@dataclass(frozen=True)
class SceneParams:
    seed: int
    sport: str
    camera: str
    palette_name: str
    inner_rgb: tuple[int, int, int]
    outer_rgb: tuple[int, int, int]
    line_rgb: tuple[int, int, int]
    ball_rgb: tuple[int, int, int]
    width: int
    height: int
    line_width_cm: float
    ball_radius_cm: float
    contact_radius_cm: float
    contact_x_cm: float
    contact_y_cm: float
    perp_line_y_cm: float
    cam_elevation_deg: float
    cam_azimuth_deg: float
    cam_distance_cm: float
    cam_fov_deg: float
    cam_roll_deg: float
    cam_look_x_cm: float
    cam_look_y_cm: float
    blur_px: float
    blur_angle_deg: float
    jpeg_quality: int
    shadow_strength: float
    light_azimuth_deg: float
    light_elevation_deg: float
    occlusion_type: str
    occlusion_alpha: float
    threshold_k: float = DEFAULT_THRESHOLD_K

    @property
    def margin_cm(self) -> float:
        return self.contact_radius_cm - self.contact_x_cm

    def param_tuple(self) -> tuple[Any, ...]:
        """Canonical quantized parameter tuple for zero-overlap verification."""
        return (
            self.sport,
            self.camera,
            self.palette_name,
            self.width,
            self.height,
            round(self.line_width_cm, 2),
            round(self.ball_radius_cm, 2),
            round(self.contact_radius_cm, 2),
            round(self.contact_x_cm, 3),
            round(self.contact_y_cm, 2),
            round(self.cam_elevation_deg, 1),
            round(self.cam_azimuth_deg, 1),
            round(self.cam_distance_cm, 1),
            round(self.blur_px, 2),
            self.jpeg_quality,
            self.occlusion_type,
        )


@dataclass
class CameraModel:
    pos: np.ndarray
    right: np.ndarray
    down: np.ndarray
    forward: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float

    def project(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project (..., 3) world coordinates to (u, v, depth)."""
        rel = pts_world - self.pos
        depth = np.einsum("...i,i->...", rel, self.forward)
        depth_safe = np.maximum(depth, 1e-3)
        x_cam = np.einsum("...i,i->...", rel, self.right)
        y_cam = np.einsum("...i,i->...", rel, self.down)
        u = self.cx + self.fx * (x_cam / depth_safe)
        v = self.cy + self.fy * (y_cam / depth_safe)
        return u, v, depth

    def unproject_plane_z0(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Intersect image rays (u, v) with the court plane z = 0."""
        rx = (u - self.cx) / self.fx
        ry = (v - self.cy) / self.fy
        # Ray direction in world coordinates
        dx = rx * self.right[0] + ry * self.down[0] + self.forward[0]
        dy = rx * self.right[1] + ry * self.down[1] + self.forward[1]
        dz = rx * self.right[2] + ry * self.down[2] + self.forward[2]
        valid = dz < -1e-4
        t = np.where(valid, -self.pos[2] / np.where(valid, dz, -1.0), 1e6)
        wx = self.pos[0] + t * dx
        wy = self.pos[1] + t * dy
        return wx, wy, valid


def build_camera(params: SceneParams) -> CameraModel:
    elev = math.radians(params.cam_elevation_deg)
    azim = math.radians(params.cam_azimuth_deg)
    target = np.array([params.cam_look_x_cm, params.cam_look_y_cm, 0.0], dtype=np.float64)
    offset = params.cam_distance_cm * np.array(
        [
            math.cos(elev) * math.cos(azim),
            math.cos(elev) * math.sin(azim),
            math.sin(elev),
        ],
        dtype=np.float64,
    )
    pos = target + offset
    forward = target - pos
    forward /= np.linalg.norm(forward)

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)

    if abs(params.cam_roll_deg) > 1e-6:
        roll = math.radians(params.cam_roll_deg)
        c, s = math.cos(roll), math.sin(roll)
        right_r = c * right + s * down
        down_r = -s * right + c * down
        right, down = right_r, down_r

    min_dim = float(min(params.width, params.height))
    f = 0.5 * min_dim / math.tan(math.radians(params.cam_fov_deg) * 0.5)
    return CameraModel(
        pos=pos,
        right=right,
        down=down,
        forward=forward,
        fx=f,
        fy=f,
        cx=params.width * 0.5,
        cy=params.height * 0.5,
    )


def compute_geometry_metrics(params: SceneParams, cam: CameraModel | None = None) -> dict[str, Any]:
    """Compute exact cm/px at contact point, blur width, threshold, and ground truth."""
    if cam is None:
        cam = build_camera(params)

    delta = 0.1  # cm
    p0 = np.array([params.contact_x_cm, params.contact_y_cm, 0.0], dtype=np.float64)
    p1 = np.array([params.contact_x_cm + delta, params.contact_y_cm, 0.0], dtype=np.float64)
    u0, v0, _ = cam.project(p0)
    u1, v1, _ = cam.project(p1)
    du = float(u1 - u0)
    dv = float(v1 - v0)
    px_per_cm_normal = math.hypot(du, dv) / delta
    cm_per_px = 1.0 / max(px_per_cm_normal, 1e-6)

    # Normal direction in image space
    if px_per_cm_normal > 1e-6:
        nx_img = du / (px_per_cm_normal * delta)
        ny_img = dv / (px_per_cm_normal * delta)
    else:
        nx_img, ny_img = 1.0, 0.0

    blur_rad = math.radians(params.blur_angle_deg)
    bx, by = math.cos(blur_rad), math.sin(blur_rad)
    # Effective blur width along line-normal (with a small isotropic floor)
    align = max(abs(bx * nx_img + by * ny_img), 0.35)
    blur_width_cm = float(params.blur_px * align * cm_per_px)

    threshold_cm = float(params.threshold_k * cm_per_px + blur_width_cm)
    margin_cm = float(params.margin_cm)

    if abs(margin_cm) < threshold_cm:
        ground_truth = "REVIEW"
        is_clear = False
    elif margin_cm >= threshold_cm:
        ground_truth = "IN"
        is_clear = True
    else:
        ground_truth = "OUT"
        is_clear = True

    return {
        "margin_cm": round(margin_cm, 4),
        "cm_per_px": round(cm_per_px, 5),
        "blur_width_cm": round(blur_width_cm, 4),
        "threshold_cm": round(threshold_cm, 4),
        "ground_truth": ground_truth,
        "is_clear": is_clear,
        "contact_uv": [round(float(u0), 2), round(float(v0), 2)],
    }


def _court_texture(wx: np.ndarray, wy: np.ndarray, sport: str, rng: np.random.Generator) -> np.ndarray:
    """Fast procedural surface texture in [-1, 1] range."""
    # Fine grain + subtle low-frequency variation
    phase_x = rng.uniform(0.0, 6.28)
    phase_y = rng.uniform(0.0, 6.28)
    if sport == "badminton":
        # Subtle court/wood directional grain
        grain = 0.5 * np.sin(wy * 0.45 + phase_y) + 0.5 * np.sin(wx * 1.1 + phase_x)
        fine = rng.normal(0.0, 0.25, size=wx.shape).astype(np.float32)
        return (0.25 * grain + fine).astype(np.float32)
    else:
        # Acrylic / clay / grass granular texture
        wave = 0.35 * np.sin(wx * 0.18 + phase_x) * np.cos(wy * 0.18 + phase_y)
        fine = rng.normal(0.0, 0.45, size=wx.shape).astype(np.float32)
        return (wave + fine).astype(np.float32)


def _apply_directional_blur(rgba: np.ndarray, blur_px: float, angle_deg: float) -> np.ndarray:
    """Apply directional 1D motion blur to an RGBA float32 array (H, W, 4)."""
    if blur_px < 0.75:
        return rgba
    steps = max(3, int(round(blur_px * 1.5)))
    if steps % 2 == 0:
        steps += 1
    steps = min(steps, 29)
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)

    h, w, _ = rgba.shape
    acc = np.zeros_like(rgba, dtype=np.float32)
    offsets = np.linspace(-0.5 * blur_px, 0.5 * blur_px, steps)
    for off in offsets:
        sx = int(round(off * dx))
        sy = int(round(off * dy))
        src_x0 = max(0, -sx)
        src_x1 = min(w, w - sx)
        src_y0 = max(0, -sy)
        src_y1 = min(h, h - sy)
        dst_x0 = max(0, sx)
        dst_x1 = min(w, w + sx)
        dst_y0 = max(0, sy)
        dst_y1 = min(h, h + sy)
        if dst_x1 > dst_x0 and dst_y1 > dst_y0:
            acc[dst_y0:dst_y1, dst_x0:dst_x1] += rgba[src_y0:src_y1, src_x0:src_x1]
    return acc / float(steps)


def _render_court_background(
    params: SceneParams,
    cam: CameraModel,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render perspective-projected court surface, boundary line, perpendicular cue, and shadow."""
    h, w = params.height, params.width
    u = np.arange(w, dtype=np.float32)[None, :] + 0.5
    v = np.arange(h, dtype=np.float32)[:, None] + 0.5
    wx, wy, valid = cam.unproject_plane_z0(u, v)

    # Anti-aliased line masks using local screen-space gradient
    dwx_du = np.gradient(wx, axis=1)
    dwx_dv = np.gradient(wx, axis=0)
    px_scale_x = np.maximum(np.hypot(dwx_du, dwx_dv), 1e-4)

    dwy_du = np.gradient(wy, axis=1)
    dwy_dv = np.gradient(wy, axis=0)
    px_scale_y = np.maximum(np.hypot(dwy_du, dwy_dv), 1e-4)

    # Smooth transition for in-bounds (x <= 0) vs out-of-bounds (x > 0)
    # Main line occupies [-line_width_cm, 0]
    lw = params.line_width_cm
    # Signed distance inside main line: positive inside [-lw, 0]
    dist_main = np.minimum(0.0 - wx, wx + lw)
    main_line_alpha = np.clip(0.5 + dist_main / (1.1 * px_scale_x), 0.0, 1.0)

    # Perpendicular interior line at y = perp_line_y_cm, strictly for x <= 0
    dist_perp_y = (lw * 0.5) - np.abs(wy - params.perp_line_y_cm)
    perp_y_alpha = np.clip(0.5 + dist_perp_y / (1.1 * px_scale_y), 0.0, 1.0)
    perp_x_alpha = np.clip(0.5 + (0.0 - wx) / (1.1 * px_scale_x), 0.0, 1.0)
    perp_line_alpha = perp_y_alpha * perp_x_alpha

    line_alpha = np.maximum(main_line_alpha, perp_line_alpha)

    # Surface color: inner court for x < -lw, outer apron for x > 0
    in_mask = np.clip(0.5 + (-wx) / (1.1 * px_scale_x), 0.0, 1.0)
    inner_c = np.array(params.inner_rgb, dtype=np.float32)
    outer_c = np.array(params.outer_rgb, dtype=np.float32)
    line_c = np.array(params.line_rgb, dtype=np.float32)

    img = in_mask[:, :, None] * inner_c + (1.0 - in_mask[:, :, None]) * outer_c
    # Apply surface texture before paint (and lighter texture on paint)
    tex = _court_texture(wx, wy, params.sport, rng)
    tex_scale = 7.5 if params.sport != "badminton" else 5.0
    img = img + tex[:, :, None] * tex_scale

    # Composite court lines
    line_tex = line_c + tex[:, :, None] * 2.5
    img = (1.0 - line_alpha[:, :, None]) * img + line_alpha[:, :, None] * line_tex

    # Horizon / sky fallback for very low cameras if any rays go above z = 0
    if not np.all(valid):
        horizon_c = np.array([38.0, 42.0, 48.0], dtype=np.float32)
        img = np.where(valid[:, :, None], img, horizon_c)

    # Cast shadow + contact ambient occlusion on z = 0
    light_az = math.radians(params.light_azimuth_deg)
    light_el = math.radians(max(params.light_elevation_deg, 18.0))
    # Shadow offset from light direction
    ball_h = params.ball_radius_cm * (1.2 if params.sport == "badminton" else 0.92)
    sh_dx = -ball_h * math.cos(light_az) / math.tan(light_el)
    sh_dy = -ball_h * math.sin(light_az) / math.tan(light_el)

    # Cast shadow ellipse
    dist_cast = np.hypot(
        (wx - (params.contact_x_cm + sh_dx)) / (params.ball_radius_cm * 1.15),
        (wy - (params.contact_y_cm + sh_dy)) / (params.ball_radius_cm * 1.05),
    )
    cast_shadow = np.exp(-2.2 * (dist_cast ** 2)) * params.shadow_strength * 0.55

    # Tight contact shadow right under the contact patch (crucial visual anchor!)
    dist_contact = np.hypot(wx - params.contact_x_cm, wy - params.contact_y_cm) / max(
        params.contact_radius_cm * 1.08, 0.5
    )
    contact_shadow = np.exp(-2.8 * (dist_contact ** 2)) * (0.25 + 0.35 * params.shadow_strength)

    shadow = np.clip(np.maximum(cast_shadow, contact_shadow), 0.0, 0.72)
    img = img * (1.0 - shadow[:, :, None])

    return img, wx, wy


def _render_ball_layer(
    params: SceneParams,
    cam: CameraModel,
) -> np.ndarray:
    """Render 3D shaded ball or shuttlecock onto a transparent RGBA layer."""
    h, w = params.height, params.width
    rgba = np.zeros((h, w, 4), dtype=np.float32)

    light_az = math.radians(params.light_azimuth_deg)
    light_el = math.radians(params.light_elevation_deg)
    light_dir = np.array(
        [
            math.cos(light_el) * math.cos(light_az),
            math.cos(light_el) * math.sin(light_az),
            math.sin(light_el),
        ],
        dtype=np.float64,
    )

    if params.sport == "badminton":
        # Render feathered shuttlecock skirt first, then cork base
        cork_r = params.ball_radius_cm
        cork_center = np.array([params.contact_x_cm, params.contact_y_cm, cork_r * 0.92], dtype=np.float64)

        # Tilt axis slightly so shuttlecock looks naturally landed
        tilt_az = math.radians((params.seed * 53) % 360)
        tilt_el = math.radians(52.0)
        axis = np.array(
            [
                math.cos(tilt_el) * math.cos(tilt_az),
                math.cos(tilt_el) * math.sin(tilt_az),
                math.sin(tilt_el),
            ],
            dtype=np.float64,
        )
        # Orthonormal basis around shuttle axis
        ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        b1 = np.cross(axis, ref)
        b1 /= np.linalg.norm(b1)
        b2 = np.cross(axis, b1)

        skirt_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(skirt_img)

        # Draw 14 feather ribs + translucent white skirt cone
        skirt_len = 6.2
        base_r = cork_r * 1.02
        rim_r = 2.85
        n_feathers = 14
        rim_pts_2d = []
        base_pts_2d = []
        for i in range(n_feathers):
            ang = 2.0 * math.pi * i / n_feathers
            p_base = cork_center + axis * (cork_r * 0.5) + base_r * (math.cos(ang) * b1 + math.sin(ang) * b2)
            p_rim = cork_center + axis * skirt_len + rim_r * (math.cos(ang) * b1 + math.sin(ang) * b2)
            ub, vb, _ = cam.project(p_base)
            ur, vr, _ = cam.project(p_rim)
            base_pts_2d.append((float(ub), float(vb)))
            rim_pts_2d.append((float(ur), float(vr)))

        # Draw feathered panels
        for i in range(n_feathers):
            j = (i + 1) % n_feathers
            poly = [base_pts_2d[i], rim_pts_2d[i], rim_pts_2d[j], base_pts_2d[j]]
            shade = int(224 + 22 * math.sin(2.0 * math.pi * i / n_feathers))
            draw.polygon(poly, fill=(shade, shade, shade - 4, 210), outline=(195, 195, 190, 220))

        # Subtle red/green cork collar ring
        draw.polygon(base_pts_2d, fill=(210, 62, 54, 235))
        rgba = np.array(skirt_img, dtype=np.float32)

        # Cork sphere overlay
        center = cork_center
        radius = cork_r
        base_color = np.array(params.ball_rgb, dtype=np.float32)
    else:
        radius = params.ball_radius_cm
        center = np.array([params.contact_x_cm, params.contact_y_cm, radius * 0.92], dtype=np.float64)
        base_color = np.array(params.ball_rgb, dtype=np.float32)

    # Project sphere bounding box in image space for fast exact ray-sphere intersection
    u_c, v_c, depth_c = cam.project(center)
    u_c_f, v_c_f, depth_c_f = float(u_c), float(v_c), float(depth_c)
    if depth_c_f <= 1.0:
        return rgba

    px_radius = int(math.ceil((radius / depth_c_f) * max(cam.fx, cam.fy) * 1.45)) + 3
    x0 = max(0, int(math.floor(u_c_f)) - px_radius)
    x1 = min(w, int(math.ceil(u_c_f)) + px_radius)
    y0 = max(0, int(math.floor(v_c_f)) - px_radius)
    y1 = min(h, int(math.ceil(v_c_f)) + px_radius)
    if x1 <= x0 or y1 <= y0:
        return rgba

    uu = np.arange(x0, x1, dtype=np.float64)[None, :] + 0.5
    vv = np.arange(y0, y1, dtype=np.float64)[:, None] + 0.5
    rx = (uu - cam.cx) / cam.fx
    ry = (vv - cam.cy) / cam.fy
    rd_x = rx * cam.right[0] + ry * cam.down[0] + cam.forward[0]
    rd_y = rx * cam.right[1] + ry * cam.down[1] + cam.forward[1]
    rd_z = rx * cam.right[2] + ry * cam.down[2] + cam.forward[2]
    rd_norm = np.sqrt(rd_x * rd_x + rd_y * rd_y + rd_z * rd_z)
    rd_x /= rd_norm
    rd_y /= rd_norm
    rd_z /= rd_norm

    oc = cam.pos - center
    b = rd_x * oc[0] + rd_y * oc[1] + rd_z * oc[2]
    c_val = float(np.dot(oc, oc) - radius * radius)
    disc = b * b - c_val

    hit = disc > 0.0
    if not np.any(hit):
        return rgba

    t_hit = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), 0.0)
    px_w = cam.pos[0] + t_hit * rd_x
    py_w = cam.pos[1] + t_hit * rd_y
    pz_w = cam.pos[2] + t_hit * rd_z

    nx = (px_w - center[0]) / radius
    ny = (py_w - center[1]) / radius
    nz = (pz_w - center[2]) / radius

    # Lambertian + ambient + subtle specular shading
    ndotl = np.clip(nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2], 0.0, 1.0)
    # Bounce light from court below
    court_bounce = np.clip(-nz, 0.0, 1.0) * 0.14
    # Specular highlight
    hx = light_dir[0] - rd_x
    hy = light_dir[1] - rd_y
    hz = light_dir[2] - rd_z
    h_norm = np.maximum(np.sqrt(hx * hx + hy * hy + hz * hz), 1e-6)
    ndoth = np.clip((nx * hx + ny * hy + nz * hz) / h_norm, 0.0, 1.0)
    spec_power = 24.0 if params.sport == "pickleball" else 10.0
    spec_weight = 0.28 if params.sport == "pickleball" else 0.08
    spec = (ndoth ** spec_power) * spec_weight

    shade = 0.34 + 0.66 * ndotl + court_bounce
    col = base_color[None, None, :] * shade[:, :, None] + spec[:, :, None] * 255.0

    # Sport-specific surface details
    if params.sport == "tennis":
        # Subtle white tennis ball seam curve
        seam = np.abs(nx * ny - 0.18 * nz) < 0.055
        col = np.where(seam[:, :, None], col * 0.68 + 75.0, col)
    elif params.sport == "pickleball":
        # Perforation holes on plastic ball
        hole_mask = np.zeros_like(hit, dtype=bool)
        # Golden-angle Fibonacci points on sphere for realistic holes
        for k_idx in range(26):
            z_h = 1.0 - 2.0 * (k_idx + 0.5) / 26.0
            r_h = math.sqrt(max(1.0 - z_h * z_h, 0.0))
            phi_h = k_idx * 2.39996323
            hx_p = r_h * math.cos(phi_h)
            hy_p = r_h * math.sin(phi_h)
            ang_dist = (nx - hx_p) ** 2 + (ny - hy_p) ** 2 + (nz - z_h) ** 2
            hole_mask |= ang_dist < 0.022
        col = np.where(hole_mask[:, :, None], col * 0.32, col)

    # Anti-aliased silhouette edge using discriminant gradient
    edge_alpha = np.clip(np.sqrt(np.maximum(disc, 0.0)) / (radius * 0.14), 0.0, 1.0)
    alpha = np.where(hit, edge_alpha * 255.0, 0.0).astype(np.float32)
    col = np.clip(col, 0.0, 255.0).astype(np.float32)

    # Over-composite sphere onto existing rgba (e.g. shuttlecock skirt)
    src_a = alpha / 255.0
    dst = rgba[y0:y1, x0:x1]
    dst_a = dst[:, :, 3] / 255.0
    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.maximum(out_a, 1e-6)
    out_rgb = (col * src_a[:, :, None] + dst[:, :, :3] * dst_a[:, :, None] * (1.0 - src_a[:, :, None])) / safe_a[
        :, :, None
    ]
    rgba[y0:y1, x0:x1, :3] = out_rgb
    rgba[y0:y1, x0:x1, 3] = out_a * 255.0
    return rgba


def _apply_occlusion(img_pil: Image.Image, params: SceneParams, contact_uv: list[float], rng: np.random.Generator) -> Image.Image:
    """Apply subtle partial foreground occlusion (net tape, racket frame, or post edge)."""
    if params.occlusion_type == "none" or params.occlusion_alpha <= 0.0:
        return img_pil

    w, h = img_pil.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    alpha_int = int(np.clip(params.occlusion_alpha * 255, 25, 220))
    cu, cv = contact_uv

    if params.occlusion_type == "net_tape":
        # Out-of-focus horizontal net top tape near top/bottom edge (not hiding clear contact)
        y_band = int(h * rng.uniform(0.06, 0.18)) if cv > h * 0.35 else int(h * rng.uniform(0.80, 0.92))
        band_h = max(10, int(h * rng.uniform(0.04, 0.08)))
        draw.rectangle([0, y_band, w, y_band + band_h], fill=(235, 236, 238, alpha_int))
        # Subtle net mesh lines below tape
        for gx in range(0, w, max(12, w // 28)):
            draw.line([(gx, y_band + band_h), (gx, min(h, y_band + band_h + band_h * 2))], fill=(35, 38, 42, alpha_int // 2), width=2)
    elif params.occlusion_type == "racket_edge":
        # Blurred racket rim entering from one corner away from the contact edge
        side = 0 if cu > w * 0.5 else 1
        rx0 = -int(w * 0.15) if side == 0 else int(w * 0.78)
        rx1 = int(w * 0.24) if side == 0 else int(w * 1.15)
        ry0 = int(h * 0.62)
        ry1 = int(h * 1.15)
        draw.ellipse([rx0, ry0, rx1, ry1], outline=(32, 34, 38, alpha_int), width=max(10, w // 36))
    elif params.occlusion_type == "post_edge":
        # Vertical net-post or court divider along far left or right border
        side = 0 if cu > w * 0.5 else 1
        px0 = 0 if side == 0 else int(w * 0.89)
        px1 = int(w * 0.11) if side == 0 else w
        draw.rectangle([px0, 0, px1, h], fill=(42, 46, 52, alpha_int))

    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=max(2.0, w / 160.0)))
    composed = Image.alpha_composite(img_pil.convert("RGBA"), overlay)
    return composed.convert("RGB")


def render_scene(params: SceneParams) -> tuple[bytes, dict[str, Any]]:
    """Render a scene to JPEG bytes and return (jpeg_bytes, metadata)."""
    rng = np.random.default_rng(params.seed)
    cam = build_camera(params)
    metrics = compute_geometry_metrics(params, cam)

    bg_rgb, _, _ = _render_court_background(params, cam, rng)
    ball_rgba = _render_ball_layer(params, cam)

    # Apply directional motion blur to the moving ball
    if params.blur_px >= 0.75:
        ball_rgba = _apply_directional_blur(ball_rgba, params.blur_px, params.blur_angle_deg)

    # Composite ball over court
    ball_a = np.clip(ball_rgba[:, :, 3:4] / 255.0, 0.0, 1.0)
    comp = bg_rgb * (1.0 - ball_a) + ball_rgba[:, :, :3] * ball_a

    # Subtle sensor noise
    sensor_sigma = float(rng.uniform(1.0, 3.2))
    comp = comp + rng.normal(0.0, sensor_sigma, size=comp.shape).astype(np.float32)
    comp_u8 = np.clip(comp, 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(comp_u8, mode="RGB")

    # Slight camera defocus for very heavy blur frames
    if params.blur_px > 4.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=min(1.4, (params.blur_px - 4.0) * 0.25)))

    img = _apply_occlusion(img, params, metrics["contact_uv"], rng)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(params.jpeg_quality), subsampling="4:2:0")
    jpeg_bytes = buf.getvalue()
    sha256 = hashlib.sha256(jpeg_bytes).hexdigest()

    meta = {
        **asdict(params),
        **metrics,
        "image_sha256": sha256,
        "param_tuple": list(params.param_tuple()),
    }
    return jpeg_bytes, meta


def sample_scene_params(
    seed: int,
    *,
    sport: str | None = None,
    camera: str | None = None,
    target_class: str | None = None,
    shift: bool = False,
) -> SceneParams:
    """Sample a physically grounded SceneParams for train/eval or shift-eval."""
    rng = np.random.default_rng(seed)

    if sport is None:
        sport = str(rng.choice(SPORTS))
    if camera is None:
        cam_pool = SHIFT_CAMERAS if shift else TRAIN_CAMERAS
        camera = str(rng.choice(cam_pool))

    palettes = SHIFT_PALETTES[sport] if shift else TRAIN_PALETTES[sport]
    pal_idx = int(rng.integers(0, len(palettes)))
    palette_name, inner_rgb, outer_rgb, line_rgb = palettes[pal_idx]

    ball_pool = BALL_COLORS[sport]
    ball_rgb = ball_pool[int(rng.integers(0, len(ball_pool)))]

    spec = SPORT_SPECS[sport]
    line_width_cm = float(rng.uniform(*spec["line_width_cm"]))
    ball_radius_cm = float(rng.uniform(*spec["ball_radius_cm"]))
    contact_radius_cm = float(rng.uniform(*spec["contact_radius_cm"]))

    # Resolution between 448 and 768 px
    res_choices = (448, 512, 576, 640, 704, 768)
    width = int(rng.choice(res_choices))
    height = int(rng.choice([width, max(448, int(round(width * 0.75 / 16) * 16))]))

    # Camera pose
    if camera == "top_down":
        cam_elev = float(rng.uniform(83.0, 89.5))
        cam_azim = float(rng.uniform(0.0, 360.0))
        cam_dist = float(rng.uniform(95.0, 145.0))
        cam_roll = float(rng.uniform(-180.0, 180.0))
    elif camera == "oblique_baseline":
        cam_elev = float(rng.uniform(25.0, 42.0))
        base_az = 90.0 if rng.random() < 0.5 else 270.0
        cam_azim = float(base_az + rng.uniform(-16.0, 16.0))
        cam_dist = float(rng.uniform(95.0, 145.0))
        cam_roll = float(rng.uniform(-5.0, 5.0))
    elif camera == "oblique_sideline":
        cam_elev = float(rng.uniform(28.0, 46.0))
        base_az = 0.0 if rng.random() < 0.5 else 180.0
        cam_azim = float((base_az + rng.uniform(-16.0, 16.0)) % 360.0)
        cam_dist = float(rng.uniform(95.0, 145.0))
        cam_roll = float(rng.uniform(-5.0, 5.0))
    elif camera == "oblique_corner":
        cam_elev = float(rng.uniform(26.0, 44.0))
        base_az = float(rng.choice([45.0, 135.0, 225.0, 315.0]))
        cam_azim = float((base_az + rng.uniform(-14.0, 14.0)) % 360.0)
        cam_dist = float(rng.uniform(100.0, 150.0))
        cam_roll = float(rng.uniform(-6.0, 6.0))
    elif camera == "oblique_low_wide":
        # Unseen low broadcast perspective for shift-eval
        cam_elev = float(rng.uniform(15.0, 22.0))
        base_az = float(rng.choice([165.0, 195.0, 245.0]))
        cam_azim = float((base_az + rng.uniform(-10.0, 10.0)) % 360.0)
        cam_dist = float(rng.uniform(110.0, 155.0))
        cam_roll = float(rng.uniform(-6.0, 6.0))
    else:
        raise ValueError(f"Unknown camera: {camera}")

    cam_fov = float(rng.uniform(34.0, 44.0))
    cam_look_x = float(rng.uniform(-4.0, 4.0))
    cam_look_y = float(rng.uniform(-4.0, 4.0))
    contact_y = float(rng.uniform(-6.0, 6.0))
    perp_sign = 1.0 if rng.random() < 0.5 else -1.0
    perp_line_y = float(contact_y + perp_sign * rng.uniform(16.0, 26.0))

    if target_class is None:
        target_class = str(rng.choice(["IN", "OUT", "REVIEW"], p=[0.36, 0.36, 0.28]))

    # Choose motion blur & JPEG quality appropriate to clear vs REVIEW
    if target_class == "REVIEW":
        # Mix of razor-thin geometry (low blur) and motion-blurred close calls
        if rng.random() < 0.55:
            blur_px = float(rng.uniform(0.0, 2.2))
        else:
            blur_px = float(rng.uniform(3.5, 9.5))
        jpeg_quality = int(rng.integers(38, 88))
    else:
        blur_px = float(rng.uniform(0.0, 1.8))
        jpeg_quality = int(rng.integers(68, 96))

    blur_angle_deg = float(rng.uniform(0.0, 180.0))
    shadow_strength = float(rng.uniform(0.18, 0.72))
    light_az = float(rng.uniform(0.0, 360.0))
    light_el = float(rng.uniform(28.0, 72.0))

    occ_roll = rng.random()
    if occ_roll < 0.65:
        occlusion_type = "none"
        occlusion_alpha = 0.0
    else:
        occlusion_type = str(rng.choice(["net_tape", "racket_edge", "post_edge"]))
        occlusion_alpha = float(rng.uniform(0.30, 0.68))

    # Build provisional params at x_c = contact_radius_cm (margin = 0) to get exact threshold_cm
    probe = SceneParams(
        seed=seed,
        sport=sport,
        camera=camera,
        palette_name=palette_name,
        inner_rgb=inner_rgb,
        outer_rgb=outer_rgb,
        line_rgb=line_rgb,
        ball_rgb=ball_rgb,
        width=width,
        height=height,
        line_width_cm=line_width_cm,
        ball_radius_cm=ball_radius_cm,
        contact_radius_cm=contact_radius_cm,
        contact_x_cm=contact_radius_cm,
        contact_y_cm=contact_y,
        perp_line_y_cm=perp_line_y,
        cam_elevation_deg=cam_elev,
        cam_azimuth_deg=cam_azim,
        cam_distance_cm=cam_dist,
        cam_fov_deg=cam_fov,
        cam_roll_deg=cam_roll,
        cam_look_x_cm=cam_look_x,
        cam_look_y_cm=cam_look_y,
        blur_px=blur_px,
        blur_angle_deg=blur_angle_deg,
        jpeg_quality=jpeg_quality,
        shadow_strength=shadow_strength,
        light_azimuth_deg=light_az,
        light_elevation_deg=light_el,
        occlusion_type=occlusion_type,
        occlusion_alpha=occlusion_alpha,
    )
    probe_metrics = compute_geometry_metrics(probe)
    thresh = probe_metrics["threshold_cm"]

    # Sample margin_cm cleanly inside the target regime so human & geometry agree
    if target_class == "REVIEW":
        margin_cm = float(rng.uniform(-0.72 * thresh, 0.72 * thresh))
    elif target_class == "IN":
        lo = max(thresh * 1.5, 1.8)
        hi = max(lo + 4.5, 10.5)
        margin_cm = float(rng.uniform(lo, hi))
    elif target_class == "OUT":
        # Keep clear OUT frames visually unambiguous even under oblique foreshortening
        oblique_floor = ball_radius_cm * 0.95 if camera != "top_down" else 1.8
        lo = max(thresh * 1.6, oblique_floor)
        hi = max(lo + 5.0, 11.5)
        margin_cm = -float(rng.uniform(lo, hi))
    else:
        raise ValueError(f"Unknown target_class: {target_class}")

    contact_x_cm = contact_radius_cm - margin_cm

    return SceneParams(
        seed=seed,
        sport=sport,
        camera=camera,
        palette_name=palette_name,
        inner_rgb=inner_rgb,
        outer_rgb=outer_rgb,
        line_rgb=line_rgb,
        ball_rgb=ball_rgb,
        width=width,
        height=height,
        line_width_cm=line_width_cm,
        ball_radius_cm=ball_radius_cm,
        contact_radius_cm=contact_radius_cm,
        contact_x_cm=contact_x_cm,
        contact_y_cm=contact_y,
        perp_line_y_cm=perp_line_y,
        cam_elevation_deg=cam_elev,
        cam_azimuth_deg=cam_azim,
        cam_distance_cm=cam_dist,
        cam_fov_deg=cam_fov,
        cam_roll_deg=cam_roll,
        cam_look_x_cm=cam_look_x,
        cam_look_y_cm=cam_look_y,
        blur_px=blur_px,
        blur_angle_deg=blur_angle_deg,
        jpeg_quality=jpeg_quality,
        shadow_strength=shadow_strength,
        light_azimuth_deg=light_az,
        light_elevation_deg=light_el,
        occlusion_type=occlusion_type,
        occlusion_alpha=occlusion_alpha,
    )
