# Crater offline implementation report

December 2, 2026. No Kinect connected. All measurements below are synthetic
software experiments. No physical qualification report is being issued.

## Verification

- Existing baseline: 50 tests passed in `/opt/anaconda3/envs/kinect/bin/python`
  (Python 3.12). The base Python 3.13 environment lacks Open3D and cannot run
  the original suite; it is not the documented project environment.
- Expanded suite: 65 tests passed, including analytic recess/bowl intersections,
  deterministic perturbations, missing-depth labels, area-metric counterexamples,
  physical annotation mechanics, group/duplicate leakage, CNN checkpoint round trip,
  invalid-ground proposal suppression and negative-history persistence.
- Phase 1 synthetic acceptance evaluation still reports `all_passed: true`.
- Dataset generation, 10-epoch CPU training, checkpoint evaluation, analytic-session
  recording, area scoring and replay with model proposals ran successfully offline.
- Syntax compilation and `git diff --check` passed.

Reproduction commands are in [the development guide](CRATER_DEVELOPMENT.md).
Software tests verify invariants/tool operation; they do not pass the physical gates.

## Geometry failures exposed by the stronger evaluator

The [42-case report](crater-synthetic-sweep.json) uses seven scene kinds,
three width/depth pairs (0.25/0.08, 0.7/0.18, 1.2/0.3 metres), two distances
(2 and 3 metres), height 0.48 m and pitch 20 degrees, with 2 mm Gaussian
noise and 2% independent pixel dropout. Those perturbations are illustrative,
not measured Kinect statistics. These cases were used for development, not
an independent final qualification set. All 42 support fits were accepted.

| Scene | Measured hazard-area coverage across cases | Maximum false-ground area |
|---|---:|---:|
| Recess | 0–27.8% | 0.17 m² |
| Bowl | 0–7.7% | 0.32 m² |
| Hidden-floor edge | 0% | 0.24 m² |
| Flat control | N/A | 0 m² |
| Flat with missing patch | N/A | 0.27 m² |
| Raised control | N/A | 0 m² |
| Ramp control | N/A | 0 m² |

False-ground here means unconflicted support in **any cell intersecting** the
annotated hazard/unsupported footprint. Conservative rasterization includes
rim-straddling cells and boundary contact; this is whole-cell area accounting,
not a subcell measurement of the physically exposed ground. Phase 1 support
can be partial-cell evidence. Never interpret that flag as full-cell clearance.
Unknown area is reported separately and does not improve detection coverage.

These results do not pass the source plan's crater qualification goals. In
particular, broad/shallow bowls exceed the local context heuristic's capability;
missing floors do not yield measured edge/floor evidence; and cell mixing can
hide unsupported subregions. A finite overlap test from Phase 1 can pass while
full-area coverage is poor. The full-area evaluator makes that distinction visible.
Do not fix those failures by counting unknown as detection or clearing it with ML.

The software-stage processing age (without ML) was about 71 ms p95, 78 ms p99,
82 ms maximum in this run. This excludes capture, export, display and control
latency. It is not Kinect frame timing or a motion-readiness measurement.

## Neural-network smoke experiment

[Evaluation artifact](crater-model-smoke-evaluation.json): 14 independent synthetic
scene groups per split, seed 19, 10 epochs, batch size 4, CPU, PyTorch 2.14.0.
Checkpoint selection used validation mean IoU; the selected checkpoint predicted
reference support for every labelled test pixel. Negative-surface recall and
raised-surface recall were both **0%**. Support precision was 98.45%, illustrating
why high background accuracy is insufficient for a crater classifier.

This tiny experiment verifies the training/export/inference plumbing, and fails
as a useful classifier. There is no claim that it is trained adequately or that
these synthetic test scenes are a real-world blind test. Do not deploy its weights;
no trained checkpoint is committed. The next learning experiments need substantially
more independent scenes, rare-class sampling/loss experiments, validation learning
curves and measured physical data. Select those changes on validation scenes and
collect a fresh independent test set for any final performance claim.

## Next work when hardware is available

Collect the measured discovery fixtures, inspect raw rim coverage and qualify one
fixed mount before broad annotation. Use the prepared manifest/polygon workflow,
keep entire physical layouts out of training, and compare geometry alone, CNN alone
and the advisory combination. Fix demonstrated sensing/grid/context limitations
and rerun independent area metrics before considering physical acceptance. Exact
measured rim errors, usable sensing range, real frozen-source/latency behaviour,
real-data model quality and rover motion remain pending.
