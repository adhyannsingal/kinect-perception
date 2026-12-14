# Live Kinect reliability work

## Problem and implementation plan
The December 14 table test produced roughly 45 MB of JSON per processed frame.
A recorded-frame profile measured 1.47 s for one full export, plus 0.35 s of
profiled processing. Latest-frame queue replacements were incorrectly easy to
interpret as USB frame losses. Native synchronous reads can also block; a Python
thread timeout cannot interrupt them. No physical connection qualification exists.

1. Keep original full exports available, but default live runs to grid/evidence
   exports without point clouds, pixel labels or full support-index lists.
2. Calculate subcell coverage in batches, preserving full-resolution measurements,
   ground rejection, unknown semantics and all hazard thresholds.
3. Run native capture in a supervised process with bounded shared-frame storage,
   separate startup/freshness deadlines, bounded restarts and explicit diagnostics.
   Keep a complete native driver log. Depth-only mode must not start RGB capture.
4. Distinguish source frames, intentional consumer skips, capture restarts and
   actual driver errors. Retain STALE health during outages; do not reset the
   perception pipeline/history or declare a recovered sensor physically qualified.
5. Verify equivalent evidence on recorded scenes, simulated failures (including a
   blocked native call), and bounded live trials on the currently attached Kinect.

A loss of necessary perception must lead to a controlled rover stop. Recovery
must not mean driving using old support. This repository supplies evidence/health,
not rover motor control. Competition readiness needs a fixed-mount endurance test,
measured stopping distance and a separate sensor/USB/power assessment.

## What changed

- Live output defaults to a compact, atomically replaced `latest.json`, plus
  `health.json`. It retains every evidence grid, uncertainty, unknown reason and
  observation. Point clouds, per-point labels/pixels and support-index lists stay
  in memory for processing/viewing but are omitted from this compact disk format.
  The number of default result files stays bounded during an indefinite run.
- Replay still defaults to full numbered JSON exports. `--export-detail full`
  restores point diagnostics; `--export-every N` archives every Nth processed
  live result. Zero (the live default) archives none. Raw session recording is
  still opt-in and stores **processed** frames, not every sensor frame.
- Batched subcell occupancy replaces thousands of tiny uniqueness calculations.
  No pixel decimation, hole filling, feature-threshold changes or weaker ground
  checks were introduced. Full-resolution thin/mixed geometry remains available.
- The live CLI uses `SupervisedFrameSource`: one shared-memory depth/RGB snapshot,
  a spawned native worker, 20 s startup grace, 2 s stall deadline and up to three
  restarts with capped exponential backoff. The limits are configurable. A worker
  must stop before another starts; shutdown escalates to termination for a blocked
  native call. The original injectable thread source remains for existing callers.
- Depth is read/copied before optional RGB. `--no-rgb` never starts a video read.
  A depth sample delayed by RGB startup is not relabelled as freshly captured.
- Repeated device timestamps keep their original host receipt age. Continuous
  host receives cannot make a frozen depth source appear fresh.
- Capture recovery preserves sequence ordering and the existing perception
  pipeline/history. It does not clear hazards, change calibration or physically
  requalify a camera. A changed mount still needs a new measured profile/session.
- Native driver messages go to `capture-driver.log`. Startup is INITIALIZING;
  missing/frozen/reconnecting input is STALE; exhausted retries publish ERROR and
  exit nonzero. This is bounded recovery, not an always-on reconnect service.

## Interpret health correctly

`consumer_skipped_frames` counts complete captured frames overwritten before the
consumer requested them. The old `dropped_frames` field remains an alias for
compatibility. At a 30 Hz capture rate and a 10 Hz processing target, approximately
20 skips per second are expected even if USB delivery is perfect. Do not infer
sensor disconnects from that counter. `capture_frames_received`,
`capture_stream_hz`, `capture_restart_count` and `capture_last_error` describe
capture separately. Exact USB packet loss is not available through this wrapper;
`native_usb_packet_loss_count` is null. Review the retained native log.

`health.json` is the current post-export health record. `publication_age_s`
includes processing/model/export time. An output over the freshness budget is
STALE with `fresh_evidence=false`. A consumer must compare the health sequence
with `latest.json` and recompute age from `source_capture_monotonic_s` using the
same host monotonic clock. It must also reject missing, old or stopped heartbeats.
`latest.json` contains measured evidence at export start, not a promise that it is
still fresh when read later. `fresh_evidence` is not a traversability or physical
qualification approval. No rover controller is implemented here.

`performance.json` reports processed output rate, processing/export/publication
age percentiles over at most the last 1,000 outputs, and lifetime maxima. Ages are
host-receipt proxies: sensor/USB transport delay is still unmeasured. Startup and
native fault handling have separate diagnostics.

## Measurements from the saved table scene

Ten identical recorded input frames were processed by the original and optimized
grid implementations, with the same intrinsics, pose assumptions and ground fit.
Every grid field matched (floating fields within 1e-12, including NaNs). These are
software performance tests on the laptop, not physical crater accuracy results.

| Measurement | Original | Updated |
|---|---:|---:|
| Processing median, ten recorded frames | 204 ms | 120 ms |
| Processing p95, same frames | 222 ms | 122 ms |
| Single-frame result export | 1,475 ms, full JSON | 6 ms, grid JSON |
| Single-frame JSON size | 44.9 MB | 0.65 MB |

Timing is a short development sample, not an endurance bound. Processing remains
roughly 8 Hz for this particular scene before optional recording/display, so the
10 Hz target is not yet demonstrated on hardware. Do not count skipped capture
frames as if all 30 sensor frames were processed. Image coverage/occlusion does
not improve merely because the output path is faster.

## Repeatable checks

```sh
conda activate kinect
python -m unittest discover -s tests -v
python scripts/terrain_perception.py replay --session PATH_TO_MEASURED_SESSION \
  --output crater_runs/replay-check --export-detail grid
python scripts/terrain_perception.py live --config PATH_TO_ACTUAL_PROFILE \
  --output crater_runs/live-check --frames 600 --no-rgb
```

Use a new output path per run. To compare RGB overhead, repeat without `--no-rgb`
using the same fixed mount and scene. Add `--display` separately to measure GUI
cost. Add raw `--session NEW_PATH` only when recording is needed; its compression
is still synchronous and has an additional measured cost.

Automated process tests cover native errors, a blocked read, frozen timestamps,
startup timeout, bounded retry exhaustion, frame ownership, sequence continuity,
source-side RGB disablement, bounded result files, export overruns and startup
health. Existing geometry/unknown/history checks still apply.

The real-device follow-up attempt found no Kinect in USB enumeration. The user
confirmed it had been disconnected; this is not evidence of an unexpected device
failure. No improved live rate or real USB reconnect result is claimed yet.

Before competition: run a long stationary trial with the intended computer,
USB cable/hub and power source; record worst output age and actual native faults.
Then test a deliberate USB disconnect/reconnect and a device power cycle while
stationary. Verify STALE/ERROR blocks motion, capture recovery never clears hazards,
and a changed mount cannot silently resume as qualified. Test vibration and the
actual road/sunlight conditions separately. A persistent sensor/power/cable fault
cannot be repaired by a faster serializer or automatically made safe for driving.

Native API reference: [OpenKinect synchronous capture source](https://github.com/OpenKinect/libfreenect/blob/master/wrappers/c_sync/libfreenect_sync.c).
