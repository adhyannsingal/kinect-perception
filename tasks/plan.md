# Crater detection implementation plan

Source: docs/CRATER_DETECTION_PLAN.md (retrieved from origin/docs/crater-detection-test-plan).
User authorizes implementation, neural-network tooling, commit and push; Kinect unavailable.

## Architecture
Retain Phase 1 as the authoritative measured-evidence pipeline. Add analytic
nearest-surface synthetic scenes and independent area truth, a strict area evaluator,
and an optional depth segmentation CNN. ML predictions are advisory and cannot clear
unknown support or geometry hazards. Synthetic checkpoints are development-only.
Each camera pose has a distinct configuration/session. Real labels must come from
measured scenes rather than copying detector outputs.

## Ordered work
1. Render box recess, paraboloid bowl, hidden-floor edge and hard controls with
   explicit pose, occlusion, perturbations and independent truth.
2. Score full hazard area, unknown, conflicting cells, useful support and visible rim.
   Reuse recording/replay; expose proposals alongside original evidence.
3. Add scene-grouped dataset manifests, annotation preparation, validation, training,
   held-out evaluation and checkpoint-based inference with a small optional CNN.
4. Document data acquisition, sufficiency criteria and hardware qualification.
5. Verify offline, commit with configured identity, and push current branch.

## Risks and mitigations
Synthetic transfer is unknown: collect real fixtures and hold out entire sessions.
Hidden floors: retain unknown instead of hallucinating a crater bottom.
Sparse/large craters: report misses and unknown area, never count unknown as detection.
ML confidence is uncalibrated: output proposals only, retain original evidence.
No physical accuracy or motion readiness claim until measured qualification.

## Verification
Renderer intersection/occlusion tests, metric counterexamples, split leakage and
label validation, missing-depth and persistence regressions, CNN train/save/load
smoke test, existing full suite and synthetic replay. Physical tests remain pending.
