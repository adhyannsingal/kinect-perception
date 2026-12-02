"""Versioned depth/label manifests with scene-group leakage checks."""
import hashlib
import json
from pathlib import Path
import numpy as np

from kinect.terrain.contracts import write_json
from .scenes import Scene, KINDS, render

LABELS = {0: "reference_support", 1: "visible_negative_surface", 2: "raised_surface", 255: "ignore"}
SPLITS = ("train", "val", "test")


def load_manifest(path, *, require_labels=True):
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1 or manifest.get("labels") != {str(k):v for k,v in LABELS.items()}:
        raise ValueError("unsupported dataset schema/labels")
    records = manifest["records"]
    if not records:
        raise ValueError("dataset is empty")
    groups, hashes, ids = {}, {}, set()
    for rec in records:
        if rec["split"] not in SPLITS or rec["domain"] not in ("synthetic", "physical"):
            raise ValueError("invalid split/domain")
        group = rec["group_id"]
        if not isinstance(group,str) or not group.strip():
            raise ValueError("group_id is required")
        if groups.setdefault(group, rec["split"]) != rec["split"]:
            raise ValueError("scene/session group leaks across splits")
        if rec["id"] in ids:
            raise ValueError("duplicate sample ID")
        ids.add(rec["id"])
        sample = (path.parent/rec["path"]).resolve()
        if not sample.is_relative_to(path.parent.resolve()):
            raise ValueError("sample path escapes dataset")
        with np.load(sample, allow_pickle=False) as z:
            depth, labels = z["depth_mm"], z["labels"]
        validate_sample(depth,labels,require_labels=require_labels)
        digest = hashlib.sha256(depth.tobytes()).hexdigest()
        if hashes.setdefault(digest,rec["split"]) != rec["split"]:
            raise ValueError("identical depth leaks across splits")
        if rec["domain"] == "physical" and require_labels and not rec.get("annotation_source"):
            raise ValueError("physical labels require annotation_source provenance")
    return manifest


def validate_sample(depth, labels, *, require_labels=True):
    if depth.dtype != np.uint16 or depth.ndim != 2 or min(depth.shape)<8:
        raise ValueError("depth_mm must be 2D uint16, at least 8x8")
    if labels.dtype != np.uint8 or labels.shape != depth.shape or not np.isin(labels,list(LABELS)).all():
        raise ValueError("labels must be matching uint8 values 0,1,2,255")
    if np.any(((depth==0)|(depth>10000))&(labels!=255)):
        raise ValueError("missing depth cannot carry measured surface labels")
    if require_labels and not np.any(labels!=255):
        raise ValueError("sample has no manual/analytic labels")


def generate_dataset(output, scenes_per_split=21, seed=0):
    if scenes_per_split<1 or seed<0:
        raise ValueError("positive scene count and nonnegative seed required")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(seed)
    records = []
    for split in SPLITS:
        for i in range(scenes_per_split):
            scene_seed = int(rng.integers(0,2**31))
            scene = Scene(kind=KINDS[i%len(KINDS)], near_m=float(rng.uniform(1.85,3.0)),
                          width_m=float(rng.uniform(.25,1.0)), span_m=float(rng.uniform(.3,1.1)),
                          depth_m=float(rng.uniform(.08,.35)), lateral_m=float(rng.uniform(-.45,.45)),
                          camera_height_m=float(rng.uniform(.457,.508)), pitch_deg=float(rng.uniform(10,30)),
                          noise_m=float(rng.uniform(0,.004)), dropout_fraction=float(rng.uniform(0,.08)), seed=scene_seed)
            group = f"synthetic-{split}-{i:06d}"
            frame,config,labels,truth = render(scene,session_id=group)
            filename = f"{group}.npz"
            np.savez_compressed(output/filename,depth_mm=frame.depth_raw,labels=labels)
            records.append(dict(id=group,path=filename,group_id=group,split=split,domain="synthetic",
                                scene=truth["scene"],config=config.__dict__,annotation_source="analytic nearest surface v1"))
    manifest = dict(schema_version=1,labels=LABELS,records=records,seed=seed,
                    qualification="synthetic development data; not evidence of real-world accuracy")
    write_json(output/"manifest.json",manifest)
    load_manifest(output/"manifest.json")
    return manifest


def prepare_session(session, output, group_id, split):
    """Export exact replay depth with blank labels for independent annotation."""
    from kinect.terrain.session import SessionReplay
    if split not in SPLITS or not group_id.strip():
        raise ValueError("valid split and physical scene group required")
    replay = SessionReplay(session)
    if replay.config.calibration_kind == "synthetic":
        raise ValueError("physical annotation preparation requires a physical recording")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    records = []
    for frame in replay:
        name = f"{frame.sequence_id:08d}.npz"
        np.savez_compressed(output/name, depth_mm=frame.depth_raw,
                            labels=np.full(frame.depth_raw.shape,255,np.uint8))
        records.append(dict(id=f"{frame.session_id}:{frame.sequence_id}",path=name,split=split,
                            group_id=group_id,domain="physical",config=replay.config.__dict__,
                            source_session=frame.session_id,source_sequence=frame.sequence_id,
                            annotation_source=None))
    write_json(output/"manifest.json",dict(schema_version=1,labels=LABELS,records=records))


def annotate(manifest_path, sample_id, polygons_path, provenance):
    """Apply manual depth-image polygons; later polygons win; absent returns ignored."""
    import cv2
    if not provenance.strip():
        raise ValueError("measurement/annotator provenance required")
    path = Path(manifest_path)
    manifest = load_manifest(path,require_labels=False)
    rec = next((r for r in manifest["records"] if r["id"]==sample_id),None)
    if rec is None or rec["domain"]!="physical":
        raise ValueError("select a physical sample ID")
    sample = path.parent/rec["path"]
    with np.load(sample,allow_pickle=False) as z:
        depth = z["depth_mm"]
    labels = np.full(depth.shape,255,np.uint8)
    polygons = json.loads(Path(polygons_path).read_text())
    for poly in polygons:
        label = poly["label"]
        points = np.asarray(poly["points_uv"])
        if label not in LABELS or points.ndim!=2 or points.shape[1]!=2 or len(points)<3 or not np.isfinite(points).all():
            raise ValueError("each polygon requires label 0/1/2/255 and >=3 finite [u,v] vertices")
        if np.any(points<0) or np.any(points[:,0]>=depth.shape[1]) or np.any(points[:,1]>=depth.shape[0]):
            raise ValueError("polygon outside image")
        cv2.fillPoly(labels,[np.rint(points).astype(np.int32)],int(label))
    labels[(depth==0)|(depth>10000)] = 255
    validate_sample(depth,labels)
    np.savez_compressed(sample,depth_mm=depth,labels=labels)
    rec["annotation_source"] = provenance
    write_json(path,manifest)


def merge_datasets(paths, output):
    """Copy independently labelled datasets into one validated training manifest."""
    import shutil
    manifests = [(Path(path),load_manifest(path)) for path in paths]
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    records = []
    for path,manifest in manifests:
        for rec in manifest["records"]:
            name = f"{len(records):08d}.npz"
            shutil.copyfile(path.parent/rec["path"],output/name)
            records.append(dict(rec,path=name))
    write_json(output/"manifest.json",dict(schema_version=1,labels=LABELS,records=records))
    load_manifest(output/"manifest.json")
