# Crater implementation tasks

- [x] C1: Baseline and source audit. Verify existing suite in Kinect environment.
- [x] C2: Parameterized ray renderer and independent truth; verify intersections,
      deterministic noise, missing-data controls and unique pose/session metadata.
      Depends on C1. Files: kinect/crater/scenes.py, tests/test_crater.py.
- [x] C3: Area/rim evaluator and replay CLI; verify tiny-overlap/all-unknown cannot
      count as full detection and hazards persist. Depends on C2.
      Files: metrics.py, runtime.py, scripts/crater_detection.py, tests/test_crater.py.
- [x] C4: Dataset manifests, annotation export and optional neural network; verify
      group separation, ignored labels, training and checkpoint inference. Depends
      on C2/C3. Files: data.py, learning.py, CLI, tests/test_crater_learning.py.
- [x] Checkpoint: Offline suite and end-to-end generation/training/replay pass.
- [x] C5: Data/algorithm guide and hardware handoff; review commands and limitations.
- C6: Publication is recorded by the implementation commit and remote branch;
  verify the remote hash after pushing.
- [ ] Physical follow-up: collect measured Kinect scenes, train on real data,
      evaluate held-out sessions and qualify usable range (requires hardware).

## December 7 revision

- [x] Remove local-surround requirement for measured below-reference surfaces.
- [x] Add measured reference-crossing evidence and conservative sampled support.
- [x] Rerun 42 development scenes and 70 additional geometry validation scenes.
- [x] Train v3 calibrated-depth CNN and evaluate 70 held-out synthetic groups.
- [x] Add measured-footprint truth export, headless inspection and physical protocol.
- [x] Verify 76 software tests, model replay and artifact export.
- [ ] Collect Kinect data at a measured fixed mount; qualify sensing envelope.
- [ ] Fine-tune and evaluate independent physical sessions before motion integration.

Results and remaining limitations: `docs/CRATER_PROGRESS_2026-12-07.md`.
