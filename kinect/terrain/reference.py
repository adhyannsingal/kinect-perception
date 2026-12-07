"""Measured depth checks at the fitted reference surface; never fill a hole.

A ray with a valid farther, below-plane return establishes absent reference
support where it crosses the plane. A zero return establishes only unknown.
Full sampled support is still not a rover-specific safety classification.
"""

import numpy as np

from .config import transform_points
from .grid import summary_labels


def conservative_neighborhood(mask):
    """Require the cell and eight neighbors; outside the grid is unobserved."""
    padded = np.pad(mask, 1, constant_values=False)
    out = np.ones_like(mask)
    h, w = mask.shape
    for dy in range(3):
        for dx in range(3):
            out &= padded[dy:dy+h, dx:dx+w]
    return out


def apply_reference_evidence(frame, grid, model, config, timestamp):
    shape = grid["point_count"].shape
    grid["partial_support"] = grid["observed_support"].copy()
    grid["reference_negative_evidence"] = np.zeros(shape, bool)
    grid["reference_support_fraction"] = np.zeros(shape)
    grid["reference_valid_fraction"] = np.zeros(shape)
    grid["reference_inconsistent"] = np.zeros(shape, bool)
    grid["clearance_candidate"] = np.zeros(shape, bool)
    if model.status != "VALID":
        return
    rows, cols = np.indices(shape)
    bounds, r = config.bounds_xy_m, config.resolution_m
    normal, offset = model.plane[:3], model.plane[3]
    inverse = np.linalg.inv(np.asarray(config.T_test_ground_from_depth_optical))
    transform = np.asarray(config.T_test_ground_from_depth_optical)
    fx, fy, cx, cy = config.intrinsics_fx_fy_cx_cy
    height, width = frame.depth_raw.shape
    uncertainty = config.measurement_uncertainty_m + model.uncertainty_proxy_m
    # Nine interior samples per cell avoid asserting full support from the
    # aggregate return count. A one-cell guard below covers cell mixing and
    # discretization; physical pose/range uncertainty must be qualified separately.
    for sy in (.1, .5, .9):
        for sx in (.1, .5, .9):
            x = bounds[0] + (cols + sx) * r
            y = bounds[2] + (rows + sy) * r
            z = -(normal[0]*x + normal[1]*y + offset) / normal[2]
            optical = transform_points(np.stack((x,y,z),axis=-1).reshape(-1,3), inverse)
            expected = optical[:,2]
            positive = expected > 0
            u, v = np.zeros(len(expected),int), np.zeros(len(expected),int)
            u[positive] = np.rint(fx*optical[positive,0]/expected[positive]+cx).astype(int)
            v[positive] = np.rint(fy*optical[positive,1]/expected[positive]+cy).astype(int)
            inside = positive & (u>=0) & (u<width) & (v>=0) & (v<height)
            inside &= (expected>=config.qualified_range_m[0]) & (expected<=config.qualified_range_m[1])
            depth = np.zeros(len(expected))
            depth[inside] = frame.depth_raw[v[inside],u[inside]]/1000
            valid = inside & (depth>=config.qualified_range_m[0]) & (depth<=config.qualified_range_m[1])
            rays = np.stack(((u-cx)/fx,(v-cy)/fy,np.ones(len(u))),axis=-1)
            measured = transform_points(rays*depth[:,None], transform)
            residual = measured @ normal + offset
            support = valid & (np.abs(residual) <= config.ground_distance_m)
            grid["reference_support_fraction"] += support.reshape(shape)/9
            grid["reference_valid_fraction"] += valid.reshape(shape)/9
            grid["reference_inconsistent"] |= (valid & (np.abs(residual)>uncertainty)).reshape(shape)
            below = (valid & (depth>expected) &
                     (residual < -(config.depression_threshold_m+uncertainty)) &
                     (measured[:,2]>=config.bounds_z_m[0]) & (measured[:,2]<=config.bounds_z_m[1]))
            grid["reference_negative_evidence"] |= below.reshape(shape)
    # Pixel sampling can miss a rim-straddling subregion. Do not advertise those
    # cells as clear merely because another part has measured reference support.
    complete = grid["partial_support"] & (grid["reference_support_fraction"] >= 1-1e-9)
    hazards = (grid["negative_evidence"] | grid["edge_evidence"] | grid["raised_evidence"] |
               grid["reference_negative_evidence"])
    # An adjacent cell is only a guard, never clearance: tolerate <=2 absent
    # samples there but no measured departure beyond uncertainty. The candidate
    # cell itself still needs all nine measured support checks. This avoids
    # multiplying isolated dropout across nine cells while blocking broad gaps
    # and shallow rim departures before the stronger negative threshold.
    neighborhood = ((grid["reference_valid_fraction"] >= 7/9-1e-9) &
                    ~grid["reference_inconsistent"] & ~hazards)
    grid["observed_support"] = complete & conservative_neighborhood(neighborhood)
    grid["clearance_candidate"] = grid["observed_support"].copy()
    partial = grid["partial_support"] & ~grid["observed_support"]
    grid["unknown_reason"][partial] = "INCOMPLETE_REFERENCE_SUPPORT"
    grid["last_support_timestamp"][~grid["observed_support"]] = np.nan
    # Keep plane-crossing evidence separate from measured lower-surface cells;
    # it does not provide an elevation estimate at the reference crossing.
    grid["last_hazard_timestamp"][grid["reference_negative_evidence"]] = timestamp
    grid["summary"] = summary_labels(grid)
