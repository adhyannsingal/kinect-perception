"""Independent measured footprint annotations for stationary session scoring."""
import json
from pathlib import Path
import numpy as np


def measured_truth(config, measurements):
    """Intersect expanded rectangles/ellipses with cells; never use predictions.

    Bounds are measured in test_ground metres. Support regions require a whole
    cell inside a shrunken, independently verified planar patch. Hidden rims
    are not automatically labelled visible.
    """
    if measurements.get("schema_version") != 1 or measurements.get("config_id") != config.config_id:
        raise ValueError("measurement schema/config_id must match the recorded profile")
    if not isinstance(measurements.get("provenance"),str) or not measurements["provenance"].strip():
        raise ValueError("independent measurement provenance is required")
    margin = measurements.get("boundary_uncertainty_m")
    if not isinstance(margin,(int,float)) or not np.isfinite(margin) or margin<=0:
        raise ValueError("positive measured boundary uncertainty is required")
    b,r = config.bounds_xy_m, config.resolution_m
    ny,nx = round((b[3]-b[2])/r),round((b[1]-b[0])/r)
    row,col = np.indices((ny,nx))
    xl,yl = b[0]+col*r,b[2]+row*r
    def raster(shapes, support=False):
        result = np.zeros((ny,nx),bool)
        for item in shapes:
            bounds = np.asarray(item["bounds_xy_m"],float)
            if bounds.shape!=(4,) or not np.isfinite(bounds).all() or not (bounds[0]<bounds[1] and bounds[2]<bounds[3]):
                raise ValueError("shape needs increasing finite [xmin,xmax,ymin,ymax]")
            x0,x1,y0,y1 = bounds
            kind = item["kind"]
            if support:
                if kind!="rectangle":
                    raise ValueError("independently verified support patches must be rectangles")
                mask = (xl>=x0+margin)&(xl+r<=x1-margin)&(yl>=y0+margin)&(yl+r<=y1-margin)
            elif kind=="rectangle":
                mask = (xl<=x1+margin)&(xl+r>=x0-margin)&(yl<=y1+margin)&(yl+r>=y0-margin)
            elif kind=="ellipse":
                # Expand the CELL by uncertainty before testing intersection.
                # Inflating the ellipse's two radii by margin does not enclose
                # its constant-distance boundary for eccentric ellipses. A
                # square expansion conservatively contains the Euclidean one.
                dx = np.maximum(np.maximum(xl-margin-(x0+x1)/2,(x0+x1)/2-(xl+r+margin)),0)/((x1-x0)/2)
                dy = np.maximum(np.maximum(yl-margin-(y0+y1)/2,(y0+y1)/2-(yl+r+margin)),0)/((y1-y0)/2)
                mask = dx*dx+dy*dy <= 1
            else:
                raise ValueError("supported hazard shapes: rectangle and ellipse")
            result |= mask
        return result
    hazard = raster(measurements.get("hazards",[]))
    unsupported = hazard | raster(measurements.get("unsupported",[]))
    support = raster(measurements.get("verified_support",[]),support=True) & ~unsupported
    if not support.any():
        raise ValueError("include an independently verified support region inside the grid")
    interior = hazard.copy()
    pad = np.pad(hazard,1)
    for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
        interior &= pad[1+dy:1+dy+ny,1+dx:1+dx+nx]
    return dict(hazard=hazard,unsupported=unsupported,visible_support=support,rim=hazard&~interior,
                visible_rim=np.zeros_like(hazard),config_id=config.config_id,resolution_m=r,
                annotation_provenance=measurements["provenance"],boundary_uncertainty_m=margin)


def export_truth(session, measurements_path, output):
    from kinect.terrain.session import SessionReplay
    output = Path(output)
    if output.suffix != ".npz":
        raise ValueError("truth output must explicitly end in .npz")
    if output.exists():
        raise FileExistsError(output)
    replay = SessionReplay(session)
    measurements = json.loads(Path(measurements_path).read_text())
    truth = measured_truth(replay.config,measurements)
    # Synthetic annotation examples may exercise this path, but the resulting
    # file still cannot turn a synthetic session into physical evidence.
    np.savez_compressed(output,**truth)
