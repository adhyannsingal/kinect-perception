# Crater detector: physical validation handoff

Status: Kinect unavailable on December 7, 2026. No physical test has been run for
this revision. A synthetic checkpoint is an experiment, not an arena-qualified
detector. Complete this protocol before relying on it for motion.

## 1. Fix and measure one mount

- Start near the proposed 19-inch optical-center height. Record the measured
  height, pitch, intrinsics, stream resolution and mount ID. Do not treat the
  mounting bracket height as optical-center height.
- Use the measured bench-calibration workflow on `feature/bench-calibration`.
  Check its independent holdout targets, not just the targets used to fit it.
  Keep the profile `bench_unqualified` until its measured acceptance gates pass.
- Secure the stationary camera; no rover driving or wheels near an exposed drop.
  A changed height/tilt requires a new measured profile/session.
- Record empty ground and check the raw depth, transformed point cloud, plane
  residuals and usable ground footprint before introducing a crater proxy.

## 2. Prepare independently measured fixtures

First discovery set: flat reference, visible recess, shallow bowl, wide bowl,
hidden-floor drop, rock next to a depression, raised object, ramp, and missing-depth
control. A taped dark patch or printed crater is not geometric crater truth.

Use a secured raised platform/recess fixture if a real pit is unavailable. Measure
its reference surface, rim coordinates and depth independently of Kinect outputs.
Use several sizes/ranges, including the smallest hazard and farthest range the
team intends to claim. Keep a separate measurement sheet with uncertainty and
photos; do not derive truth from the detector's point cloud or predictions.

At one fixed pose collect at least a short stationary sequence for each layout,
including repeated views to expose flicker. Repeats measure temporal behavior;
they are not independent scenes. After discovery, reserve new layouts and sessions
for held-out validation. Do not tune on those final sessions.

## 3. Record raw depth before processing

From the repository root, in the Kinect environment, using a new directory:

```sh
python scripts/terrain_perception.py record --config /absolute/path/measured-profile.json \
  --session crater_runs/physical-bowl-001 --output crater_runs/capture-bowl-001 --frames 200
```

Preserve original uint16 depth and calibration/timing metadata. Review invalid
pixels and the first measurable rim/depression before investing in neural labels.
If raw depth does not distinguish the hazard at a useful range, adjust the mount
or evaluate another sensor rather than claiming a software fix.

## 4. Create grid truth from measurements

Copy `docs/examples/crater-measurements.example.json` to the experiment directory.
Every number in that example is illustrative: replace it with your measurements,
including `boundary_uncertainty_m`. Obtain the effective configuration ID with:

```sh
python -c 'from kinect.terrain.session import SessionReplay; print(SessionReplay("crater_runs/physical-bowl-001").config.config_id)'
```

Set `config_id` to that value. Rectangles use `[xmin,xmax,ymin,ymax]` in the recorded
`test_ground` frame; ellipses use their measured axis-aligned bounding rectangle.
`hazards` contains measured crater/drop footprints. `unsupported` is for deliberately
unobserved control regions. `verified_support` contains independently verified
planar ground patches, not a claim that the detector sees them.

The exporter expands hazard boundaries by measurement uncertainty, intersects
them conservatively with cells and shrinks support patches. Irregular/non-axis-
aligned craters require independently rasterized masks or a deliberately enclosing
measured rectangle; do not fit a convenient ellipse that excludes part of a hole.
No automatic visible-rim label is created. Exact rim localization remains a separate
measurement task.

```sh
python scripts/crater_detection.py measured-truth \
  --session crater_runs/physical-bowl-001 --measurements crater_runs/bowl-measurements.json \
  --output crater_runs/bowl-truth.npz
python scripts/crater_detection.py score-session \
  --session crater_runs/physical-bowl-001 --truth crater_runs/bowl-truth.npz \
  --output crater_runs/bowl-score.json
python scripts/crater_detection.py inspect-session \
  --session crater_runs/physical-bowl-001 --truth crater_runs/bowl-truth.npz \
  --output crater_runs/bowl-inspect
```

Open the PNGs in `bowl-inspect`. White contours show independent hazard boundaries;
colors show measured terrain evidence. Score every frame; review worst frames,
not just a pleasing image. These commands do not qualify hardware automatically.

## 5. Make a decision from the results

Predeclare the intended hazard sizes, range, mount, materials and lighting before
the qualification run. Development targets:

- Zero false-ground cells intersecting the measured hazard/unsupported region in
  every evaluated frame. Report the discretization and measurement uncertainty.
- Report detected hazard coverage and blocked hazard coverage separately. A hidden
  drop can be blocked because support is unknown while confirmed detection is zero.
  No classification of an unknown floor as a detected crater.
- Require a connected strip of current measured support wide enough for the rover
  plus chosen margins once those dimensions exist. Report useful support fraction
  now; an all-unknown result is not useful traversal performance.
- Measure rim error, first reliable detection distance relative to the leading
  wheel, capture-to-output age, frozen-frame response and p95/p99/max end-to-end
  latency. The current synthetic processing timers exclude several of these stages.
- Retain hazard evidence through missing frames; expire support. Recheck multiple
  representative independent layouts, not hundreds of repeated frames of one hole.

If these fail, keep the failure scenes and fix the demonstrated cause. If no raw
observation exists, the outcome is a restricted sensing envelope or a sensor/mount
change. A clear strip and stopping distance still need rover dimensions, wheel
offsets, braking and moving-camera validation; stationary tests cannot authorize
autonomous traversal by themselves.

## 6. Adapt the learned model to real depth

Use `prepare-labels`, `annotate`, `merge-data` and `validate-data` from
`CRATER_DEVELOPMENT.md`. Store the measured camera configuration for every sample.
Label visible surfaces independently; missing/hidden pixels remain ignored.
Keep physical layouts/session groups separated across train/validation/test.

Fine-tune the v3 checkpoint using real training groups and real validation groups.
Choose checkpoints/thresholds on validation only; then evaluate untouched physical
test groups. Compare geometry, neural proposals and their combination, including
false proposals on flat ground, rocks and ramps. Pixel recall alone is insufficient.
The model's reference-support class must never clear unknown cells or overwrite
measured hazards. Only publish an operating envelope after these measurements.
