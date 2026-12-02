"""Advisory model proposals beside, never replacing, Phase 1 evidence."""
import numpy as np
from kinect.terrain.grid import cell_indices


def learned_proposals(result, probabilities, config, threshold=0.8):
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0,1]")
    shape = (config.stream_height, config.stream_width)
    p = np.asarray(probabilities)
    if p.shape != shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("expected finite per-depth-pixel probabilities in [0,1]")
    output = dict(status="UNAVAILABLE", reason="valid fresh ground-relative geometry required",
                  semantics="advisory negative-surface proposals; cannot clear geometry or unknown", cells=[])
    if result.ground.status != "VALID" or result.health["state"] not in ("RUNNING","DEGRADED"):
        return output
    pixels = np.asarray(result.metadata["point_pixels_vu"],int)
    points = result.points_test_ground
    cells, inside, _ = cell_indices(points,config)
    selected = inside & (p[tuple(pixels.T)]>=threshold)
    output.update(status="ADVISORY", reason="uncalibrated model scores; physical qualification pending",
                  cells=np.unique(cells[selected],axis=0).tolist(), threshold=threshold)
    return output
