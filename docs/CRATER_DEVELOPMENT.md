# Crater detection: implementation and data plan

**December 7 update:** see `CRATER_PROGRESS_2026-12-07.md` for the revised reference
evidence, conservative support and v3 neural model. The original algorithm/model
description below records the December 2 baseline. Use
`CRATER_PHYSICAL_TEST_PROTOCOL.md` for the next hardware session.

December 2, 2026. Source: [crater test plan](CRATER_DETECTION_PLAN.md),
retrieved from `origin/docs/crater-detection-test-plan`. The user's subsequent
request explicitly adds neural-network implementation to that document's
geometry-first scope. No Kinect was connected during this implementation.

## What is implemented

One calibrated depth pipeline serves live capture and replay. The existing
Phase 1 detector remains the measured-evidence baseline; its thresholds were
not retuned against this new sweep. New code adds analytic fixtures, independent
truth, area evaluation, dataset/annotation tools, a trainable depth segmentation
CNN, and advisory inference in live/replay exports. This is a development
implementation with known detection failures, not a qualified crater detector.

### Algorithm

1. Acquire exact uint16 millimetre optical-Z depth, timestamps and matching
   calibration/mount IDs. Record raw frames before inference; replay requires
   no `freenect` import or camera. Reject stale/frozen sources and changed mounts.
2. Project valid depth through camera intrinsics and the rigid ground transform.
   Exclude invalid/out-of-range returns; never interpolate them into ground.
3. Fit the reference plane using constrained seed-region RANSAC. Check height,
   orientation, spatial coverage, residual and temporal consistency. An invalid
   plane suppresses ground-relative interpretations and learned proposals.
4. Preserve original-resolution points for grid evidence. Compute signed plane
   residuals, return count, subcell coverage, min/median/max height, uncertainty,
   support span and conflict flags. Voxel reduction is only for support fitting.
5. Mark measured below-plane patches beyond depression threshold + uncertainty.
   Confirm depressions only with connected reference support in at least three
   quadrants within the context radius. Detect measured anchored discontinuities
   and low returns within mixed cells separately as edges. Large bowls may lack
   this context; report those misses instead of forcing crater labels.
6. Keep invalid/sparse/occluded/out-of-view terrain unknown. Support and hazards
   may coexist. Consumers must check all hazard flags; support alone is insufficient.
   Current support evidence also does not certify every subregion of a grid cell.
7. Optional CNN: `[depth / 5 metres, valid-mask]` -> small convolutional network ->
   per-pixel logits for reference support, visible negative surface, raised surface.
   Missing/uncertain labels use 255 and are ignored in the loss. The network uses
   a stride-2 layer, dilated context layers and bilinear logit upsampling. It is a
   baseline for experiments, with no pretrained weights bundled in Git.
8. Export high-score negative-surface pixels as grid proposals using the same
   point/pixel correspondence. No model output modifies geometry, support,
   unknown reasons or historical hazards. Scores are uncalibrated; 0.8 is an
   exploratory default, not an operating threshold established by experiments.
   The ML layer predicts visible surfaces, not a complete hidden crater outline.
9. In stationary accumulation, expire support but retain negative/edge evidence
   through missing-return frames. A new pose needs a new calibrated session.
10. Score independent hazard/unsupported polygons rasterized conservatively to
    cells: measured negative/edge coverage, unknown coverage, false-ground area,
    mixed cells, useful support and false alerts. Unknown is never credited as a
    detected crater. Report each case and timing tails, not only bounding-box overlap.

Geometry implementation: `kinect/terrain/`; additions: `kinect/crater/`.
Navigation, wheel stopping-distance checks and motion compensation remain later
work dependent on measured rover geometry and braking/latency.

## How will we get enough classifier data?

We cannot establish sufficiency by counting frames, and we do not currently have
an independently labelled real crater training set. Ten thousand nearly identical
frames of one hole provide little coverage of a new surface or mount.

Use three sources, in this order:

| Source | Purpose | Limitation |
|---|---|---|
| Procedural depth rendering | Cheap dense labels, training smoke tests, broad geometry/pose sweeps | Synthetic noise, surfaces and holes do not reproduce the Kinect distribution |
| Measured physical crater proxies | Real depth artefacts and labels; fine-tune and evaluate the actual sensing task | Requires camera, fixed measured mount and independent fixture measurements |
| Representative terrain sessions | Surface/lighting/occlusion diversity and hard negatives; blind final evaluation | Must cover the intended environment rather than convenient indoor scenes only |

Synthetic scenes vary recess/bowl width, depth, lateral offset, range, height,
pitch, noise and missing returns, plus flat/dropout/raised/ramp controls. The
renderer solves actual plane/box/paraboloid intersections and keeps the nearest
surface, so hidden surfaces do not supply visible labels. Grid footprint truth
still includes hidden hazard area. This is deliberately not an accurate Kinect
simulator. [Domain randomization research](https://arxiv.org/abs/1703.06907)
motivates varying simulation conditions; it does not establish transfer for this
sensor or task. Orbital crater photographs have a different viewpoint, scale and
measurement modality and are not substitutes for rover-view depth labels.

Proposed collection targets (planning estimates, not a proven minimum):

- Start with the 12 discovery layouts in the source plan to measure sensing
  feasibility before investing in large-scale annotation.
- Build an initial pilot of about 60 independent physical scene groups: 30 train,
  10 validation and 20 blind test. Capture 5–20 deliberately selected keyframes
  per group rather than annotating every video frame. Include flat ground with
  dropouts, rock shadows, ramps, shallow bowls, wide holes and hidden-floor edges.
- Vary physical dimensions, surface material, camera pose and range. Hold out
  entire physical layouts and collection sessions; repeated views/augmentations
  of the same layout stay in one group. Use the same group ID across those sessions.
- Expand training groups in stages and plot negative-class recall/precision/IoU,
  false-ground area, useful support and per-session failures on an unchanged
  validation set. Collect more examples of the remaining failure modes. If the
  learning curve is still improving, the pilot is not enough. If raw depth has
  no information, additional labels cannot recover the missing observation.
- Lock model/thresholds and evaluate once on blind sessions. If the test set is
  used to tune the detector it becomes development data; collect a new test set.
  Inspect results by size, range, material, mount and floor visibility.

Enough data means meeting predeclared error/coverage targets on independent real
scenes, with acceptable uncertainty and stable learning curves. It cannot be
promised in advance. Even zero failures in 60 independent representative trials
has a one-sided 95% binomial upper failure bound of about 4.9%; zero in 300 gives
about 1% (`1 - 0.05**(1/n)`). Correlated frames and domain shift invalidate that
simple trial interpretation. The pilot is for development, not a reliability claim.

Labels must come from measured fixtures/manual review, not automatic copies of
Phase 1 or the CNN. Synthetic labels are analytic. Physical labels are reviewed
depth-image polygons for actual visible surfaces; hidden/uncertain areas remain
ignored. Unregistered RGB is display-only and cannot be used to place depth labels.
Ground-truth hazard area/rim measurements are separate from visible-surface labels.

## Run now without the Kinect

Use a new output directory each time. Geometry uses the existing environment;
PyTorch is optional and only imported when training/inference is requested.

```sh
conda activate kinect
python -m pip install -r requirements-crater.txt
python -m unittest discover -s tests -v

python scripts/crater_detection.py sweep --output crater_runs/sweep
python scripts/crater_detection.py fixture --kind bowl --width 0.7 --depth 0.18 \
  --height 0.48 --pitch 20 --output crater_runs/bowl-session
python scripts/terrain_perception.py replay --session crater_runs/bowl-session \
  --output crater_runs/bowl-results --display --step
python scripts/crater_detection.py score-session --session crater_runs/bowl-session \
  --truth crater_runs/bowl-session/annotations/crater_truth.npz \
  --output crater_runs/bowl-score.json

python scripts/crater_detection.py dataset --scenes-per-split 140 --seed 19 \
  --output crater_runs/synthetic-data
python scripts/crater_detection.py train --manifest crater_runs/synthetic-data/manifest.json \
  --epochs 30 --output crater_runs/synthetic-model
python scripts/crater_detection.py evaluate-model \
  --manifest crater_runs/synthetic-data/manifest.json \
  --checkpoint crater_runs/synthetic-model/model.pt --output crater_runs/model-test.json
python scripts/terrain_perception.py replay --session crater_runs/bowl-session \
  --output crater_runs/bowl-with-model --crater-model crater_runs/synthetic-model/model.pt
```

The above counts/epochs are experiment starting points. Generated data and
checkpoints are ignored in Git. `learned_crater_proposals` appears in per-frame
JSON metadata; the existing viewer continues to show measured geometry.
An inference timing field is exported; output age includes model inference.
Serialization, JSON export and display latency still need end-to-end measurement.

The dataset has `manifest.json` plus lossless NPZ files (`depth_mm`, `labels`).
Manifest records contain IDs, paths, split, physical scene group, domain,
configuration and annotation provenance. Labels: 0 support, 1 visible negative,
2 raised, 255 ignore. Input is optical-Z depth in millimetres, never an RGB-grid
registered image with depth-camera intrinsics. One training dataset currently
requires one stream resolution; pose may vary when labels remain independently
valid. Manifest validation rejects cross-split groups, identical depth across
splits, invalid labels and unlabelled physical samples. Blank annotation exports
cannot be trained until labelled or removed from the training manifest.

Training uses weighted cross-entropy, training-only horizontal flips, AdamW,
seeded CPU execution and validation mean IoU checkpoint selection. Test data never
selects checkpoints. Checkpoints contain preprocessing/architecture, training
scene IDs/depth hashes/domains and dataset-manifest hash. Fine-tuning preserves
pretraining provenance; evaluation rejects matching training groups/depths.
The checks cannot detect differently encoded near-duplicate views: honest grouping
is essential. [PyTorch loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
and [checkpoint documentation](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
describe the underlying APIs. Different PyTorch versions/platforms may vary.

## Next Kinect session and real-data training

1. Fix one mount near the proposed 19-inch height; measure the optical-center
   height, tilt and targets. Use the existing bench-calibration workflow on its
   separate branch before claiming metric accuracy. Record empty ground first,
   then a visible depression, hidden-floor edge and hard negatives. Do not move
   the mount during a stationary recording. See the source plan's physical matrix.
2. Use the existing recorder with the actual configuration; no synthetic transform
   can qualify a physical camera:

   ```sh
   python scripts/terrain_perception.py record --config measured-profile.json \
     --session crater_runs/physical-session --output crater_runs/capture --frames 200
   python scripts/crater_detection.py prepare-labels \
     --session crater_runs/physical-session --group fixture-layout-001 --split train \
     --output crater_runs/labels-001
   ```

3. Inspect raw depth and measure fixture dimensions/rim positions. Save manual
   polygons on the depth pixel grid as JSON, e.g.
   `[{"label":1,"points_uv":[[140,150],[160,150],[160,170],[140,170]]}]`.
   These are illustrative pixels, not supplied labels for a real frame. List only
   reviewed regions; remaining pixels stay ignored. Later polygons override earlier
   polygons. To apply them:

   ```sh
   python scripts/crater_detection.py annotate --manifest crater_runs/labels-001/manifest.json \
     --sample-id 'SESSION_ID:0' --polygons reviewed-polygons.json \
     --provenance 'annotator, fixture measurements file, date, review record'
   ```

   Annotate selected frames and remove unused unlabelled records from a curated
   manifest (retain raw recordings). Repeat for other groups assigned to validation
   and test before collection/training. Store visual overlays and measurement notes
   beside the dataset for human review; the tool does not infer labels from prose.
4. Merge the curated manifests with `merge-data --manifests ... --output ...` and
   run `validate-data --manifest ...`. Fine-tune on real training scenes with
   `train --manifest ... --init-checkpoint crater_runs/synthetic-model/model.pt
   --output crater_runs/real-model --epochs 20`. Validation should represent the
   real deployment domain. Compare against training from scratch and geometry alone.
5. Score blind real sessions. For fixed-view area scoring, independently create an
   NPZ with same-grid boolean `hazard`, `unsupported`, `visible_support`, `rim`
   and optional `visible_rim` masks, plus exact `config_id` and `resolution_m`.
   Rasterize all intersecting hazard cells, including annotation uncertainty.
   `score-session` rejects a mismatched profile. Visible-rim distance is currently
   a cell-center proxy with one-cell uncertainty, not precise metrology; hidden
   rims are excluded from it. Missing predictions yield null distance plus missed
   coverage, never a zero localization error. Measure precise physical rim errors,
   lead distance, frozen-source response and total p95/p99/max latency separately.
6. Optional live proposals use the same `--crater-model` flag on `live`/`record`.
   Do not enable motion based on this experiment. Gate B requires actual measured
   qualification; Gate C requires rover measurements and stopping-distance checks.

No physical collection, real-data training, sensor adequacy decision, exact
physical rim localization or motion qualification was completed on this laptop.
