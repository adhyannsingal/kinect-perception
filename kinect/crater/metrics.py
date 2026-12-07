"""Area-based metrics. Unknown is neither detected hazard nor verified ground."""
import numpy as np


def area_metrics(grid, truth, resolution_m):
    if not np.isfinite(resolution_m) or resolution_m<=0:
        raise ValueError("resolution must be finite and positive")
    hazard = np.asarray(truth["hazard"], bool)
    unsupported = np.asarray(truth["unsupported"], bool)
    support_truth = np.asarray(truth["visible_support"], bool)
    shape = hazard.shape
    if hazard.ndim!=2 or unsupported.shape!=shape or support_truth.shape!=shape:
        raise ValueError("truth masks must have the same 2D shape")
    def field(name):
        value = np.asarray(grid.get(name, np.zeros(shape, bool)), bool)
        if value.shape != shape:
            raise ValueError("grid/truth shape mismatch")
        return value
    surface_detected = field("negative_evidence") | field("edge_evidence")
    reference_detected = field("reference_negative_evidence")
    detected = surface_detected | reference_detected
    any_hazard = detected | field("raised_evidence")
    support = field("observed_support")
    clear = support & ~any_hazard
    unknown = ~support & ~any_hazard
    cell_area = resolution_m**2
    def fraction(mask, target):
        return float((mask & target).sum()/target.sum()) if target.any() else None
    false_ground = clear & unsupported
    target_area = float(hazard.sum()*cell_area)
    rim = np.asarray(truth["rim"], bool)
    visible_rim = np.asarray(truth.get("visible_rim",np.zeros(shape,bool)),bool)
    if rim.shape!=shape or visible_rim.shape!=shape:
        raise ValueError("rim mask shape mismatch")
    targets, estimates = np.argwhere(visible_rim), np.argwhere(detected)
    distances = []
    if len(targets) and len(estimates):
        for chunk in np.array_split(targets,max(1,(len(targets)+255)//256)):
            distances.extend(np.sqrt(((chunk[:,None]-estimates[None])**2).sum(axis=-1)).min(axis=1)*resolution_m)
    return dict(hazard_area_m2=target_area,
                measured_surface_hazard_coverage=fraction(surface_detected,hazard),
                reference_crossing_hazard_coverage=fraction(reference_detected,hazard),
                detected_hazard_area_m2=float((detected&hazard).sum()*cell_area),
                hazard_coverage=fraction(detected,hazard),
                unknown_hazard_fraction=fraction(unknown,hazard),
                mixed_hazard_fraction=fraction(support&any_hazard,hazard),
                false_ground_area_m2=float(false_ground.sum()*cell_area),
                false_ground_fraction=fraction(clear,unsupported),
                blocked_hazard_fraction=fraction(~clear,hazard),
                blocked_unsupported_fraction=fraction(~clear,unsupported),
                useful_support_fraction=fraction(clear,support_truth),
                false_alert_area_m2=float((detected&~hazard).sum()*cell_area),
                # Complete boundary coverage is not a visible-rim localization error.
                full_footprint_rim_coverage=fraction(detected,rim),
                visible_rim_cells=int(visible_rim.sum()),
                visible_rim_coverage=fraction(detected,visible_rim),
                visible_rim_nearest_evidence_p95_m=float(np.percentile(distances,95)) if distances else None,
                rim_metric_note="cell-center proxy with one-cell discretization uncertainty; missing predictions give null distance, not zero error",
                physical_qualification=False)
