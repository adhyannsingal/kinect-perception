# Crater detection progress — December 7, 2026

## Outcome and limits

The repository now has a trained depth segmentation checkpoint and an improved
geometric detector. They run on recordings and synthetic scenes. Kinect hardware
was unavailable; this revision has **no physical qualification**. The model is
advisory and cannot certify traversable ground. Unknown terrain remains blocked.

## What changed

1. Below-reference surface evidence no longer requires reference ground in three
   local quadrants. The accepted, calibrated, seed-anchored ground model supplies
   the reference; this removes a failure for broad and partly occluded depressions.
   This proves a lower surface, not a closed semantic crater outline.
2. Nine depth checks per grid cell compare actual returns with the fitted reference
   plane. A valid farther, below-plane return provides `reference_negative_evidence`
   at its reference crossing. Missing depth provides no such proof. Crossing evidence
   is kept separate from the lower surface and does not invent an elevation there.
3. `partial_support` preserves aggregate support diagnostics. `observed_support`
   and `clearance_candidate` now require all nine sampled support checks and a
   conservative neighboring-cell guard. Adjacent measured departures beyond
   uncertainty or substantial missing coverage block clearance. A small number
   of missing samples may be tolerated in the guard only, never in the candidate
   cell itself. This is discrete evidence, not complete subcell proof or a
   rover-specific clearance margin.
4. New profiles use a 0.03 m depression threshold, plus measurement/model uncertainty,
   instead of 0.06 m. Existing saved profiles retain their explicit thresholds.
   This setting requires measured validation, especially for rough/sloped terrain.
5. Reference-crossing hazards persist in stationary history. Ground invalidity,
   stale frames and mount faults suppress dependent outputs. ML does not rewrite
   geometry, clear unknown, or erase hazards.
6. The v3 network has multiscale context, full-resolution boundary features and an
   additional calibrated signed-height channel. Inverse-frequency cross-entropy
   plus present-class Dice loss addresses the rare negative/raised classes.
   v1/v2 checkpoints remain loadable using their original two-channel contract.

The signed-height feature depends on calibration and the reference plane; this
is not an independent RGB detector and cannot compensate for a bad mount profile.
Training uses the recorded reference frame's z=0 datum. Runtime supplies the
independently accepted fitted plane. Physical validation must cover their residual
offset/normal errors. Model scores are not calibrated probabilities.

## Geometric evaluation

The original 42 development scenes were rerun before edits, then after the changes.
The comparison includes the stricter support definition, new reference-crossing
evidence and lower default depression threshold; it is not an isolated ablation
of a single change. Conservative truth counts whole cells intersecting a hazard.

| Scene | Baseline detected hazard coverage | Revised detected hazard coverage | Maximum false-ground area, before → after |
|---|---:|---:|---:|
| Recess | 0–27.8% | 0–94.4% | 0.17 → 0 m² |
| Bowl | 0–7.7% | 0–81.3% | 0.32 → 0 m² |
| Hidden-floor edge | 0% | 0% | 0.24 → 0 m² |
| Missing-depth control | No crater truth | No crater evidence | 0.27 → 0 m² |

The smallest development recess/bowl at 3 m still has zero confirmed coverage.
Hidden-floor edge scenes have no observed negative surface from this viewpoint;
they remain unknown and blocked, not detected craters. Zero false-ground is not
equivalent to full detection or a proof of reliability.

After locking the geometry changes, an additional 70 scenes (seed 11973) varied
height 0.457–0.508 m, pitch 15–30 degrees, range 1.9–3.2 m, size, offset, noise and
dropout. Maximum false-ground area was zero in all 70 scenes. Mean detected area
coverage was 73.1% for recesses, 56.1% for bowls and 0% for hidden-floor edges.
Mean useful-support fraction across scene types was 39.4–58.8%, avoiding an
all-unknown result. Connectivity and rover-width clearance remain untested.

The additional sweep measured software-stage processing age about 94 ms p95,
157 ms p99 and 214 ms maximum while other experiments ran on this laptop. This
excludes capture/export/display/control and ML. It does not demonstrate a 10 Hz
end-to-end operating rate. Optimize and measure the full pipeline on target compute.

Raw cases, per-kind summaries and model results are in
[`reports/crater-2026-12-07/`](reports/crater-2026-12-07/).

## Trained model

- Architecture: `DepthNet-v3`, three inputs: normalized depth, valid mask and
  calibrated signed reference height divided by 0.3 m (clipped).
- Dataset: 70 independent generated groups each for train, validation and test;
  dataset seed 731. These are synthetic nearest-surface scenes, not a calibrated
  Kinect simulator. Pixels and repeated views are not independent trials.
- Training: 25 epochs, batch size 4, seed 731, CPU. Best validation macro-IoU
  checkpoint selected before examining test performance. The raw-depth v2 pilot
  was rejected using validation because it generated too many false positives.
- Test, pixel argmax: negative-surface recall 99.25%, precision 77.83%, IoU 77.37%.
- Test, default advisory score threshold 0.8: negative-surface recall **97.67%**,
  precision **82.36%** (7,848 TP, 1,681 FP, 187 FN on reviewed synthetic pixels).
  This threshold was reported as-is, not optimized on the test set.
- Checkpoint SHA256:
  `4c255eba86cefa8987a2e52a1a0db134d500e72df8f92178624927cee76d4e8a`.
- Local checkpoint: `crater_runs/model-v3/model.pt` (ignored by Git). Training
  history is beside it. A copy is supplied separately as a downloadable artifact.

These are visible-surface pixel results, not crater-object recall, complete hazard
coverage, stopping performance or real Kinect accuracy. The 82% precision still
indicates false proposals. Do not clear cells from the network's support class.
Any future tuning after inspecting this test set requires fresh final test data.

## Reproduce and inspect without a camera

Run in the repository root with the Kinect Python environment and optional
`requirements-crater.txt` installed. Use fresh output directories on repeats.

```sh
python -m unittest discover -s tests -v
python scripts/crater_detection.py sweep --output crater_runs/revised-sweep
python scripts/crater_detection.py validation-sweep --seed 11973 --output crater_runs/extra-sweep

python scripts/crater_detection.py dataset --scenes-per-split 70 --seed 731 \
  --output crater_runs/reproduce-data
python scripts/crater_detection.py train --manifest crater_runs/reproduce-data/manifest.json \
  --epochs 25 --batch-size 4 --seed 731 --output crater_runs/reproduce-model
python scripts/crater_detection.py evaluate-model \
  --manifest crater_runs/reproduce-data/manifest.json \
  --checkpoint crater_runs/reproduce-model/model.pt --output crater_runs/reproduce-test.json

python scripts/crater_detection.py fixture --kind bowl --width 0.7 --span 0.7 \
  --depth 0.18 --height 0.48 --pitch 20 --output crater_runs/example-bowl
python scripts/crater_detection.py inspect-session --session crater_runs/example-bowl \
  --truth crater_runs/example-bowl/annotations/crater_truth.npz --output crater_runs/example-pictures
python scripts/crater_detection.py score-session --session crater_runs/example-bowl \
  --truth crater_runs/example-bowl/annotations/crater_truth.npz --output crater_runs/example-score.json
python scripts/terrain_perception.py replay --session crater_runs/example-bowl \
  --output crater_runs/example-with-model --crater-model crater_runs/reproduce-model/model.pt
```

The PNG viewer shows geometry evidence. Learned proposals are exported separately
as `metadata.learned_crater_proposals` in frame JSON. Add `--display --cloud --step`
to replay for interactive inspection. An end-of-replay `STALE` heartbeat is expected:
the output is recorded history. Reproducing software metrics is not another
independent qualification trial. Platform/library changes may alter training results.

## Verification and next milestone

76 tests passed, covering the original contracts, checkpoint round trips, legacy
loading, ignored-pixel loss, group leakage, broad bowls, missing-depth controls,
unobservable edges, partial support, stale inputs and stationary hazard persistence.
Headless PNG export, model replay and measured-truth export were exercised. The
measurement exporter was tested using an explicitly synthetic example; no physical
measurements were collected.

Next: follow [`CRATER_PHYSICAL_TEST_PROTOCOL.md`](CRATER_PHYSICAL_TEST_PROTOCOL.md).
Collect measured real depth at one fixed mount, determine the useful sensing range,
then fine-tune and evaluate untouched physical sessions. A rover-ready model and
motion authorization remain pending hardware validation, rover geometry and braking.

## PR review follow-up

Review found that adding uncertainty to both ellipse radii could exclude parts of
the constant-distance uncertainty boundary for elongated craters. The measured
truth exporter now expands grid cells before ellipse intersection, conservatively
including that boundary. It also requires an explicit `.npz` output extension so
NumPy cannot silently append it and overwrite an existing annotation file.

Both issues have regression tests. The final review run passed **78 tests**, syntax
compilation and whitespace checks. A fresh 70-scene geometry rerun again produced
zero false-ground cells. These exporter changes do not change the model checkpoint
or the recorded synthetic model results. Hardware qualification remains pending.
