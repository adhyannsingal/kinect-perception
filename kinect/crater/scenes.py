"""Analytic nearest-surface depth renderer, not a calibrated Kinect noise model."""
from dataclasses import dataclass, asdict, replace
import hashlib
import json
import numpy as np

from kinect.terrain.contracts import FrameBundle
from kinect.terrain.fixtures import synthetic_config

KINDS = ("recess", "bowl", "edge", "flat", "dropout", "raised", "ramp")


@dataclass(frozen=True)
class Scene:
    kind: str = "recess"
    near_m: float = 2.0
    width_m: float = 0.7
    lateral_m: float = 0.0
    span_m: float = 0.7
    depth_m: float = 0.18
    camera_height_m: float = 0.48
    pitch_deg: float = 20.0
    noise_m: float = 0.0
    dropout_fraction: float = 0.0
    seed: int = 0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError("unknown scene kind")
        for name, value in asdict(self).items():
            if name != "kind" and not np.isfinite(value):
                raise ValueError(f"nonfinite {name}")
        if min(self.near_m, self.width_m, self.span_m, self.depth_m, self.camera_height_m) <= 0:
            raise ValueError("scene dimensions must be positive")
        if self.depth_m > 0.45 or not 0 <= self.pitch_deg < 80:
            raise ValueError("depth must be <=0.45 m and pitch in [0,80)")
        if self.noise_m < 0 or not 0 <= self.dropout_fraction <= 1:
            raise ValueError("invalid synthetic perturbation")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")

    def config(self):
        p = np.deg2rad(self.pitch_deg)
        transform = [[0, -np.sin(p), np.cos(p), 0], [-1, 0, 0, 0],
                     [0, -np.cos(p), -np.sin(p), self.camera_height_m], [0, 0, 0, 1]]
        return replace(synthetic_config(), T_test_ground_from_depth_optical=transform,
                       mount_transform_id=f"synthetic-h{self.camera_height_m}-p{self.pitch_deg}",
                       intrinsics_fx_fy_cx_cy=[220, 220, 159.5, 119.5])

    @property
    def bounds(self):
        return (self.near_m, self.near_m + self.width_m,
                self.lateral_m - self.span_m / 2, self.lateral_m + self.span_m / 2)


def render(scene, sequence_id=0, session_id=None):
    """Exact plane/box/paraboloid intersections; closest positive optical Z wins.

    Semantic labels: 0 reference support, 1 visible negative surface, 2 raised
    surface, 255 unlabelled/no valid return. Hidden floor has no semantic truth.
    Grid hazard truth includes hidden footprint independently of visible returns.
    """
    config = scene.config()
    h, w = config.stream_height, config.stream_width
    fx, fy, cx, cy = config.intrinsics_fx_fy_cx_cy
    v, u = np.indices((h, w))
    optical = np.stack(((u-cx)/fx, (v-cy)/fy, np.ones((h, w))), axis=-1)
    T = np.array(config.T_test_ground_from_depth_optical)
    rays, origin = optical @ T[:3, :3].T, T[:3, 3]
    x0, x1, y0, y1 = scene.bounds
    best = np.full((h, w), np.inf)
    labels = np.full((h, w), 255, dtype=np.uint8)

    def rect(points):
        return ((points[..., 0] >= x0) & (points[..., 0] <= x1) &
                (points[..., 1] >= y0) & (points[..., 1] <= y1))

    def ellipse(points):
        return ((points[..., 0]-(x0+x1)/2)/(scene.width_m/2))**2 + ((points[..., 1]-scene.lateral_m)/(scene.span_m/2))**2 <= 1

    def plane(axis, value):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (value-origin[axis])/rays[..., axis]
            points = origin + t[..., None]*rays
        return t, points

    def offer(t, mask, label):
        take = mask & np.isfinite(t) & (t > 0) & (t < best)
        best[take], labels[take] = t[take], label

    ground_t, ground_p = plane(2, 0)
    cut = rect(ground_p) if scene.kind == "recess" else ellipse(ground_p)
    if scene.kind == "edge":
        cut = ground_p[..., 0] >= x0
    offer(ground_t, ~cut if scene.kind in ("recess", "bowl", "edge") else np.ones((h,w), bool), 0)
    if scene.kind in ("recess", "raised"):
        zlo, zhi = (-scene.depth_m, 0) if scene.kind == "recess" else (0, scene.depth_m)
        label = 1 if scene.kind == "recess" else 2
        t, pts = plane(2, zlo if label == 1 else zhi)
        offer(t, rect(pts), label)
        for axis, value in ((0,x0), (0,x1), (1,y0), (1,y1)):
            t, pts = plane(axis, value)
            other = ((pts[..., 1] >= y0) & (pts[..., 1] <= y1)) if axis == 0 else ((pts[..., 0] >= x0) & (pts[..., 0] <= x1))
            offer(t, other & (pts[...,2] >= zlo) & (pts[...,2] <= zhi), label)
    elif scene.kind == "bowl":
        # z = depth * (elliptical_radius_squared - 1).
        a, b = scene.width_m/2, scene.span_m/2
        ox, oy = -(x0+x1)/2, -scene.lateral_m
        A = scene.depth_m*((rays[...,0]/a)**2 + (rays[...,1]/b)**2)
        B = 2*scene.depth_m*(ox*rays[...,0]/a**2 + oy*rays[...,1]/b**2)-rays[...,2]
        C = scene.depth_m*((ox/a)**2+(oy/b)**2-1)-origin[2]
        disc = B*B-4*A*C
        with np.errstate(divide="ignore", invalid="ignore"):
            for sign in (-1,1):
                t = (-B+sign*np.sqrt(np.maximum(disc,0)))/(2*A)
                pts = origin+t[...,None]*rays
                offer(t, (disc>=0) & ellipse(pts) & (pts[...,2]<=1e-8), 1)
    elif scene.kind == "edge":
        # Downward face; no floor behind it. Missing return is never a label.
        t, pts = plane(0,x0)
        offer(t, (pts[...,2]<0) & (pts[...,2]>=-scene.depth_m), 1)
    elif scene.kind == "ramp":
        # Raised wedge, a hard non-crater control. Nearest sloped plane plus end.
        slope = scene.depth_m/scene.width_m
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (-slope*x0-origin[2])/(rays[...,2]-slope*rays[...,0])
            pts = origin+t[...,None]*rays
        offer(t, rect(pts) & (pts[...,2]>=0), 2)
        t, pts = plane(0,x1)
        offer(t, (pts[...,1]>=y0)&(pts[...,1]<=y1)&(pts[...,2]>=0)&(pts[...,2]<=scene.depth_m), 2)
    if scene.kind == "dropout":
        best[rect(ground_p)] = np.inf
    clean = best.copy()
    rng = np.random.default_rng(scene.seed)
    finite = np.isfinite(best)
    best[finite] += rng.normal(0, scene.noise_m, finite.sum())
    best[rng.random((h,w)) < scene.dropout_fraction] = np.inf
    valid = np.isfinite(best) & (best>=config.qualified_range_m[0]) & (best<=config.qualified_range_m[1])
    labels[~valid] = 255
    depth = np.rint(np.where(valid, best, 0)*1000).astype(np.uint16)
    scene_id = hashlib.sha256(json.dumps(asdict(scene),sort_keys=True).encode()).hexdigest()[:16]
    frame = FrameBundle(session_id or f"synthetic-{scene_id}-{config.config_id}", sequence_id,
                        depth, sequence_id/10, sequence_id/10, "synthetic_seconds",
                        config.calibration_id, config.mount_transform_id,
                        source=f"synthetic:{scene.kind}", capture_time_is_receive_proxy=False)
    truth = grid_truth(scene, config, clean, rays, origin)
    return frame, config, labels, truth


def grid_truth(scene, config, clean, rays, origin):
    """Conservative cell/footprint intersections and clean visible reference cells."""
    b, r = config.bounds_xy_m, config.resolution_m
    ny, nx = round((b[3]-b[2])/r), round((b[1]-b[0])/r)
    row, col = np.indices((ny,nx))
    xl, yl = b[0]+col*r, b[2]+row*r
    x0,x1,y0,y1 = scene.bounds
    footprint = (xl<=x1)&(xl+r>=x0)&(yl<=y1)&(yl+r>=y0)
    if scene.kind == "bowl":
        dx = np.maximum(np.maximum(xl-(x0+x1)/2, (x0+x1)/2-(xl+r)),0)/(scene.width_m/2)
        dy = np.maximum(np.maximum(yl-scene.lateral_m, scene.lateral_m-(yl+r)),0)/(scene.span_m/2)
        footprint = dx*dx+dy*dy <= 1
    if scene.kind == "edge":
        footprint = xl+r >= x0
    hazard = footprint if scene.kind in ("recess","bowl","edge") else np.zeros((ny,nx),bool)
    unsupported = footprint if scene.kind == "dropout" else hazard.copy()
    finite = np.isfinite(clean) & (clean>=config.qualified_range_m[0]) & (clean<=config.qualified_range_m[1])
    pts = origin + clean[finite,None]*rays[finite]
    pts = pts[np.abs(pts[:,2])<1e-6]
    ix = np.floor((pts[:,0]-b[0])/r).astype(int)
    iy = np.floor((pts[:,1]-b[2])/r).astype(int)
    inside = (ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)
    counts = np.zeros((ny,nx),int)
    np.add.at(counts,(iy[inside],ix[inside]),1)
    support = (counts>=config.minimum_cell_points)&~unsupported
    # Complete analytic footprint boundary; visible subset is separately projected.
    padded = np.pad(hazard,1)
    interior = hazard.copy()
    for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
        interior &= padded[1+dy:1+dy+ny,1+dx:1+dx+nx]
    rim = hazard & ~interior
    # Independent clean negative returns constrain which boundary cells can be
    # scored as visible. This is a cell-level proxy, not an exact rim annotation.
    visible_rim = np.zeros_like(hazard)
    clean_valid = np.isfinite(clean) & (clean>=config.qualified_range_m[0]) & (clean<=config.qualified_range_m[1])
    negative_points = origin + clean[clean_valid,None]*rays[clean_valid]
    negative_points = negative_points[negative_points[:,2]<-.001]
    ix = np.floor((negative_points[:,0]-b[0])/r).astype(int)
    iy = np.floor((negative_points[:,1]-b[2])/r).astype(int)
    inside = (ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)
    visible_rim[iy[inside],ix[inside]] = True
    visible_rim &= rim
    return dict(hazard=hazard, unsupported=unsupported, visible_support=support,
                rim=rim, visible_rim=visible_rim, resolution_m=r, scene=asdict(scene), qualification="synthetic_only")
