# Crater detection and avoidance — build and test plan

**Date:** December 2, 2026  
**Scope:** stationary Kinect v1 perception first; later integration with rover navigation  
**Audience:** coding agents, perception team, and mechanical/integration reviewers  
**Baseline inspected:** `main` at `1b62195`; bench calibration workflow on `feature/bench-calibration` at `2e27066`  
**Status:** implementation/testing instructions; physical crater-detection capability remains unqualified

## 1. Goal and decision to make

Determine whether the Xbox 360 Kinect, mounted approximately 18–20 inches (0.457–0.508 m) above the ground, can identify negative terrain or unverified support early and consistently enough to support avoidance.

The immediate output is an evidence map, not an autonomous drive command. The rover need not recognize every hole semantically as a crater. It must distinguish **observed support**, **measured negative geometry**, and **unknown support** without converting a hidden hole into apparently clear ground.

Do not assume the Kinect is adequate, or replace it solely because it is old. Measure its usable envelope. If that envelope cannot support safe motion, change the mount, add coverage, replace the sensor, or reduce the permitted operating conditions.

## 2. Existing implementation: extend it, do not restart it

| Existing component | What it does | Gap to address |
|---|---|---|
| `kinect/terrain/depth_quality.py` | Valid-depth projection and expected-reference visibility | Qualify noise, range and actual support coverage |
| `kinect/terrain/ground.py` and `kinect/ground.py` | Constrained ground fitting with fit rejection | Real ground/rim robustness and sensitivity to mount error |
| `kinect/terrain/grid.py::build_grid` | Elevation/support evidence, visible-depression and edge flags | Stress-test crater size, occlusion, cell mixing and contextual limits |
| `kinect/terrain/grid.py::observations_from` | Connected visible hazard extents | Verify that observed extents do not imply a fully known crater boundary |
| `kinect/terrain/grid.py::StationaryHistory` | Separate stationary history and support aging | Add explicit negative-hazard persistence regressions |
| `kinect/terrain/fixtures.py` | Flat, raised, depression, dropout, edge, mixed and wall layouts | Add systematic parameter sweeps and realistic occlusion |
| `kinect/terrain/evaluation.py` | Synthetic fixture evaluation | Full hazard-area and rim-coverage metrics, not just overlapping detections |
| `tests/test_terrain_evidence.py` | Core depth/ground/evidence invariants | Crater-specific small, wide, shallow, hidden-floor and mixed-cell cases |
| `scripts/terrain_perception.py` | Fixtures, replay, evaluation, raw recording and live display | Reuse these entry points; document any genuinely new options |

The current depression rule looks for sufficiently measured below-ground patches with surrounding connected reference support in at least three quadrants within a context radius. The edge rule requires measured discontinuity/below-support geometry. These are baseline heuristics, not proven general crater detectors.

A large crater or a partly visible rim may lack the required surrounding context. That may appropriately leave it unknown. Evaluate whether any part is incorrectly marked observed support; do not force a confident crater label merely to increase detection counts.

Current evaluation primarily accepts a same-type observation whose bounding box overlaps the annotated fixture. That does not prove the entire hazard is represented correctly. Strengthen evaluation before tuning the detector.

## 3. Required interpretation of the evidence

| Evidence | Output | What must never be inferred |
|---|---|---|
| Reliable surface below credible surrounding support | Visible depression / negative evidence | The full crater floor or boundary is known |
| Measured drop face or discontinuity anchored in support | Measured edge evidence | Missing pixels alone establish a rim |
| Missing, occluded, sparse, stale or out-of-range ground | Unknown support with reason | The region is flat, clear, or necessarily a crater |
| Credible measured reference surface with adequate coverage | Observed support evidence | The whole rover can traverse it |
| Rejected ground model or changed mount | Dependent terrain interpretation unavailable | A replacement plane is automatically valid ground |

Support and hazard flags can coexist in a grid cell. Preserve that conflict. A later navigation consumer must require adequate fresh support **and no conflicting hazard**, together with footprint/uncertainty checks. Reading only `observed_support` is insufficient.

Keep unknown and confirmed negative geometry separate in reports, even though both must prevent unverified traversal in the future navigator. Counting every unknown pixel as a correctly detected crater is not a meaningful detector metric.

## 4. Algorithm development requirements

### A. Establish credible surrounding support

Use the existing calibrated transform, seed constraints and fit-quality checks. Exclude crater interiors, rocks and dominant walls from redefining the reference surface. Keep a flat/gently varying surface scope until local terrain models are separately implemented and tested.

A missing transform must remain `CALIBRATION_REQUIRED`. For offline development, use explicitly synthetic calibration or a declared assumed bench transform. An assumed profile is unqualified; it must not become a physical accuracy claim.

### B. Preserve original observations

Retain metric depth, validity, pixel correspondence and original-resolution hazard evidence. Downsampling may be used for ground fitting, but must not remove the thin rim, drop face or small depression the detector depends on. Do not fill holes or smooth across the rim before hazard assessment.

### C. Detect negative surfaces and measured edges separately

Compute signed height residuals relative to credible support. Negative residuals beyond a configured feature threshold plus an uncertainty allowance become candidates. Require spatially meaningful surface evidence and context before confirming a depression.

Treat measured sharp drops as edge candidates, even if the floor is not visible. Calculate slopes/discontinuities only from actual measurements; no imaginary heights across missing cells. Include two surfaces inside one cell: median height alone may hide a dangerous low return. Audit the existing min/max and conflict flags before changing rules.

Thresholds define resolvable bench features, not rover capabilities. The existing synthetic depression/edge settings are not validated Kinect limits. Record each threshold and the measured noise/feature evidence supporting it.

### D. Diagnose missing support conservatively

Use expected-reference projection only to explain where support should have been observable under the declared surface/mount model. Missing expected returns remain unknown. Distinguish invalid depth from out-of-view and sparse/occluded support where justified; retain combined reasons where ambiguous.

Never clear a crater because an empty-space ray passes above it, because RGB looks like regolith, or because a classifier found no crater. Missing returns must not erase historical hazards.

### E. Keep history honest

In stationary tests, show current evidence and historical evidence separately. Expire old support to unknown. Retain confirmed negative/edge hazards until explicit reset or a separately validated contrary-evidence rule. A single good-looking frame must not clear a persistent hazard.

Any camera height/pitch change requires a new mount/session. Do not accumulate across tilt changes. Motion-compensated mapping belongs to later localization work.

### F. Output only supported geometry

Export visible hazard cells, observed extent, observed depth range, source time, frame, quality, and unknown reasons. If a complete crater boundary is hidden, say so. Do not turn a bounding box around a visible patch into a claimed complete rim.

No ML dependency is required. YOLO, if later evaluated, may add appearance-based proposals, but cannot clear unknown support or override measured negative geometry.

## 5. Testing options available now

### Option 1 — Existing synthetic replay: run today, no camera or calibration

This exercises current code, the display, negative-versus-missing-depth logic, and failure handling. It does not qualify Kinect sensing. Use the existing `kinect` environment and a new temporary output directory:

```sh
conda activate kinect
crater_run=$(mktemp -d /tmp/crater-check.XXXXXX)
python -m unittest discover -s tests -v
python scripts/terrain_perception.py evaluate --output "$crater_run/evaluation.json"
python scripts/terrain_perception.py replay \
  --session fixtures/phase1/session --output "$crater_run/replay" \
  --display --cloud --step
```

Enter in Terminal advances a frame; `e` toggles evidence/elevation; `q`/Escape exits. DEGRADED for a synthetic profile is expected. STALE at replay completion means recorded history, not a new live sensor fault.

Inspect the existing depression, edge and dropout fixtures separately:

```sh
for layout in depression edge dropout; do
  python scripts/terrain_perception.py fixtures \
    --layout "$layout" --output "$crater_run/$layout-session"
  python scripts/terrain_perception.py replay \
    --session "$crater_run/$layout-session" --output "$crater_run/$layout-results"
done
```

These commands already exist. Parameterized crater sweeps described below are new work, not existing CLI features.

### Option 2 — New analytic depth fixtures: highest-value coding work now

Extend the fixture generator with a reproducible camera, measured synthetic ground/rim geometry, ray intersections and nearest-surface occlusion. Start with a simple box-shaped recess, then a sloped bowl and an edge with a hidden floor. Produce independent ground-truth masks directly from scene geometry.

Sweep width, depth, wall slope, rim position within cells, distance, lateral offset, height and pitch. Add range-dependent noise, isolated bad returns, missing patches and frame freezes as **declared synthetic perturbations**, not claims of an accurate Kinect simulator. Include flat ground with the same missing-depth patterns as a crater.

A height field alone is useful for grid logic, but rendered depth with occlusion is needed to test image-to-grid visibility. Moving the sensor in a fixture requires new per-view transforms/sessions; do not feed unrelated viewpoints into stationary history.

No MuJoCo, ROS or final rover geometry is needed for these fixtures.

### Option 3 — Existing real Kinect recordings: useful but limited

Replay available raw recordings using their actual units, intrinsics and mount metadata. They can test noise, invalid returns, record/replay and display. Unmeasured room scenes do not supply crater ground truth. Unknown mount poses do not support metric rim-location validation. Do not invent ground coordinates or reuse a different mount's profile.

The old hardware log mentions temporary recordings; verify they still exist before depending on them. They are not guaranteed to remain in `/tmp` and are not tracked in Git.

### Option 4 — Stationary physical fixture: essential before a sensor decision

With the Kinect available, build a stable raised test platform with a recess, a controlled tray of suitable material, or a protected drop edge. The rover is not required. Keep the camera and fixture secure; no powered driving near the edge. A bowl resting on top of the floor is a raised object, not a crater.

Measure rim position, width, depth and surrounding support independently. Include visible-floor and hidden-floor views. Use the actual depression surface rather than a printed dark circle. Test on a smooth fixture first, then a representative granular surface under controlled conditions. Do not deliberately create airborne dust for a bench demo.

Without calibration you can record raw depth and compare qualitative coverage. With a measured transform and targets you can quantify ground/rim position and height errors. Keep those qualification levels distinct.

### Option 5 — Laptop RGB camera

Useful for recording/UI and optional appearance-model experiments. It cannot validate Kinect crater geometry. Any monocular predicted depth is a separate estimated source; never count it as measured Kinect depth or physical ground truth.

## 6. Physical setup and test matrix

Test height at the optical center, not the enclosure bottom. Proposed exploration settings are 18, 19 and 20 inches and downward pitches such as 10°, 20° and 30° from horizontal. These are test points, not recommended final settings. First inspect coverage and choose a smaller set of promising poses to calibrate and qualify. Moving the mount invalidates the previous transform.

For each selected fixed pose, record:

- Mount/calibration ID, actual height/pitch, surface, lighting and timestamp behavior.
- Nearest reliably observed floor, gaps/blind region, and farthest useful rim observation.
- A measured crater proxy at near, middle and far positions, including lateral image edges.
- A shallow depression near the observed noise limit and a larger/deeper depression whose floor is hidden.
- An ordinary ramp/slope, a rock casting a depth shadow, empty ground, and partial-depth failure.
- At least one layout where surrounding support is insufficient; rejection/unknown is expected.

Recommended initial discovery set: 3 visible-floor layouts, 3 hidden-floor/edge layouts, 3 shallow/oblique layouts, and 3 non-crater controls. This is an internal starting set, not a statistical reliability guarantee. Keep additional physical layouts and recording sessions held out for qualification after thresholds are chosen.

## 7. Measure the errors that matter

Create ground-truth polygons for rim/negative-ground areas and separately annotated visible support. Map them into cells conservatively: include any intersecting hazard cell or account explicitly for annotation/discretization uncertainty. Center-only inclusion can miss a thin rim.

Report at least:

1. **False-ground area:** annotated hazard/unsupported area incorrectly represented as unconflicted observed ground, in m² and as a fraction of target area. Separately count mixed support-plus-hazard cells and verify consumers do not accept them.
2. **Hazard coverage:** fraction of the annotated danger region covered by negative/edge evidence; report unknown coverage separately. A single overlapping detection is insufficient.
3. **Rim localization error:** observed rim error against measured visible rim, including annotation uncertainty. Do not score hidden rim positions as measured geometry.
4. **Detection distance and lead time:** first reliable evidence relative to the nearest rim; record the sensor pose and the future leading-wheel reference separately.
5. **False alerts and useful support:** incorrect negative/edge evidence on controls and how much genuinely visible ground is retained. An all-unknown map cannot pass usability.
6. **Temporal behavior:** intermittent false-ground episodes, observation age, p95/p99 processing age, maximum observed age, frame drops, and frozen-source response. Do not treat adjacent frames as independent trials.

Separate results by layout, distance, surface, mount and occlusion. Show misses and worst cases, not only mean performance. Synthetic results and physical results must never share an unlabeled aggregate success rate.

## 8. Acceptance gates and Kinect adequacy decision

### Gate A — Software logic, available now

- No missing-depth-only region becomes observed ground or a confirmed crater by default.
- Invalid/wrong support models suppress dependent interpretations.
- Visible depression, measured edge and missing support remain distinct.
- Confirmed negative hazards persist through missing-return frames in stationary history.
- Mixed cells cannot be consumed as clear support.
- Held-out synthetic cases report full-area metrics and useful support, not just detection overlap.

### Gate B — Stationary physical perception

Before qualification, write down the targeted minimum hazard geometry, usable range, rim-error budget and minimum useful-support coverage. Choose these from measurements and the team's clearance needs. Do not silently widen thresholds after a failure.

Require no dangerous false-ground episode on the declared qualification fixtures; report every failure and requalify after fixes. The usable range must hold across the selected surfaces/views and be explicit about blind regions. Passing a finite set is not proof of zero failure probability.

### Gate C — Later motion readiness, blocked on rover measurements

Once speed, latency, braking, wheel location, footprint and localization error are measured, require sufficient verified distance from the **leading wheel/support envelope** to the nearest possible rim:

```text
available distance > speed × worst allowed total delay
                   + speed² / (2 × measured braking deceleration)
                   + uncertainty/clearance margin
```

Include sensor-to-wheel offset, actuator delay, rim error, tracking error and payload. A camera-to-rim distance alone is not the wheel stopping distance. Cover the full swept footprint when turning. No blind reversing or unobserved recovery maneuver.

Gate B can be completed without final rover dimensions; Gate C cannot. A 10 Hz target or attractive point cloud does not establish either gate.

### If Kinect fails

First distinguish an algorithm defect from absent/unusable observations. Inspect raw depth at the rim and support area before changing thresholds.

- Wrong geometry from a bad transform: fix calibration or rigid mounting.
- Useful depth exists but classification misses it: improve the detector and rerun held-out tests.
- Rim is too late/too close or outside field of view: revise mount/coverage, then remeasure.
- Excessive invalid returns/noise or inadequate lookahead persists: evaluate another depth sensor or additional coverage on the same fixtures.
- Unknown handling stops too frequently: improve observation coverage; do not clear unknown terrain optimistically.

An alternative RGB-D/stereo sensor or a suitably positioned scanning sensor may be evaluated. More sensors do not automatically solve negative-obstacle visibility. Selection must use the same measured coverage, error and timing criteria and a separate competition-rules check.

## 9. Ordered agent tickets

| Ticket | Work | Required result |
|---|---|---|
| C1 — Audit and baseline | Run current tests/evaluation; inspect raw grid conflicts and context-radius behavior | Reproducible baseline, code references, documented failure hypotheses |
| C2 — Crater fixture generator | Parameterized recess/bowl/edge scenes, occlusion and declared perturbations | Analytic scene truth, reproducible seeds and separate controls |
| C3 — Stronger evaluator | Full-area false-ground, rim coverage, visible-support and time metrics | Tests proving a tiny overlap and an all-unknown map cannot receive a complete pass |
| C4 — Detector improvements | Fix demonstrated misses without erasing unknown/conflict evidence | Held-out improvements with unchanged or explained control performance |
| C5 — Physical collection | Fixed-mount measurements and saved live recordings | Raw data/config/annotations; uncalibrated scenes remain labeled unqualified |
| C6 — Qualification report | Compare mounts/ranges and list worst failures | Explicit usable envelope or evidence-based sensor-change decision |

C2 and C3 precede broad threshold tuning. Do not rewrite the pipeline, add ROS/ML/planners, or edit known-working Kinect demos as part of these tickets. Preserve human Git attribution and existing environment/dependency choices. Review repository instructions before implementation.

The physical collection ticket may be prepared in software but cannot be declared complete by an agent without actual measurements. No synthetic-to-physical promotion or automatic qualification.

## 10. Deliverables and next session

Deliver a crater fixture suite, stronger evaluator, reproducible regression recordings, annotated physical test protocol, and `docs/CRATER_QUALIFICATION_REPORT.md` when real results exist. Label every capability as implemented, synthetically tested, physically measured, or pending. Do not create a report that claims experiments not performed.

**Next laptop session:** run the existing depression/edge/dropout replays, inspect the evidence maps, then implement C2/C3. No camera or physical calibration is needed for that work.

**Next Kinect session:** fix one mount near 19 inches, record empty ground plus a visible depression and an occluded edge, and inspect raw depth before tuning. Record actual tilt and keep the camera fixed. Physical accuracy evaluation follows the measured-target calibration workflow.

Related documents: [Phase 1 run guide](PHASE1.md), [build spec](specs/PHASE_1_KINECT_PERCEPTION_SPEC.md), and [bench calibration workflow on its current branch](https://github.com/adhyannsingal/kinect-perception/blob/feature/bench-calibration/docs/BENCH_CALIBRATION_WORKFLOW.md). This document does not merge that separate calibration branch.
