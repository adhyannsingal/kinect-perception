# Kinect v1 perception fundamentals

Small, reusable perception utilities for an Xbox 360 Kinect v1.  The current
target platform is Apple Silicon macOS with Python 3.12, libfreenect, NumPy,
OpenCV, and Open3D.

```text
Kinect -> RGB + depth -> physical depth -> pixel + depth -> XYZ
       -> RGB-depth registration -> 3D point cloud
```

## Setup

Native dependencies are supplied outside this repository: Homebrew
`libfreenect` and `libusb`, plus the locally compiled arm64 `freenect` Python
extension in the `kinect` Conda environment.  That binding is intentionally
not listed as a pip dependency.  `requirements.txt` contains only the Python
packages used by this repository.

```bash
conda activate kinect
python -m pip install -r requirements.txt
```

## Demos

Run live demos from the repository root with `python demos/<name>.py`.

- `01_rgb_depth.py` — side-by-side RGB and depth viewer. **Implemented and
  hardware validated.**
- `02_depth_click.py` — inspect a depth pixel in physical millimetres.
  **Implemented and hardware validated.**
- `03_xyz_click.py` — project a selected depth pixel into depth-camera XYZ.
  **Implemented and offline validated; live validation pending.**
- `04_registration.py` — show libfreenect `DEPTH_REGISTERED` depth on the RGB
  grid. **Implemented and API validated; live visual alignment pending.**
- `05_pointcloud.py` — geometry-only Open3D cloud from metric depth.
  **Implemented and synthetic-data validated; live validation pending.**

The XYZ convention is metres with +X right in the image, +Y down, and +Z
forward from the depth camera.  `kinect.geometry.DEFAULT_KINECT_V1_DEPTH_INTRINSICS`
contains common approximate Kinect v1 depth-camera values.  They are not a
replacement for calibration and should be replaced for measurement-sensitive
work.

`04_registration.py` uses libfreenect's actual `DEPTH_REGISTERED` mode; it
does not fake registration by resizing.  The current Python wrapper does not
expose lower-level registration controls, and independently captured RGB and
depth frames can be temporally offset during motion.

## Offline development

Use `python demos/capture_sample.py --prefix scene1` while the Kinect is
connected to save a color-correct RGB PNG and an exact uint16 millimetre depth
`.npy` frame.  Generated recordings in `sample_data/` are intentionally not
tracked.

Run hardware-independent checks with:

```bash
python -m unittest discover -s tests -v
```

## Phase 1 terrain perception

The stationary terrain application adds versioned recording/replay, calibrated
coordinates, constrained ground estimation, an elevation/evidence grid, raised
geometry, visible depressions/edges, unknown support, health and export.
It runs offline without a Kinect and preserves the original demos/modules.
Physical calibration and fixture qualification remain incomplete.

```bash
conda activate kinect
python scripts/terrain_perception.py evaluate --output /tmp/phase1-evaluation.json
python scripts/terrain_perception.py replay --session fixtures/phase1/session \
  --output /tmp/phase1-replay
python scripts/terrain_perception.py replay --session fixtures/phase1/session \
  --output /tmp/phase1-view --display --cloud --step
```

Use a new output path for each run. See the [run guide](docs/PHASE1.md),
[calibration handoff](docs/PHASE1_CALIBRATION.md),
[release report](docs/PHASE1_RELEASE_REPORT.md), and
[build specification](docs/specs/PHASE_1_KINECT_PERCEPTION_SPEC.md).
Outputs describe observed geometry, confidence proxies and unknown space; they
do not establish rover safety or enable motion.

## Crater detection development

The [crater algorithm and data guide](docs/CRATER_DEVELOPMENT.md) describes the
geometry baseline, analytic occlusion fixtures, area evaluation, optional depth
segmentation network, real-data annotation/fine-tuning and the next Kinect test.
All development commands work without a connected Kinect. Start with:

```bash
python scripts/crater_detection.py sweep --output crater_runs/sweep
```

The neural-network tools use optional `requirements-crater.txt`. Learned outputs
are advisory proposals in replay/live JSON; measured evidence remains authoritative.
See the [offline results](docs/CRATER_OFFLINE_REPORT.md) for known misses. Physical
crater detection remains unqualified.
