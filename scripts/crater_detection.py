"""Offline crater experiments and optional depth neural-network workflow."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from kinect.crater.scenes import Scene, KINDS, render
from kinect.terrain.contracts import write_json


def positive(value):
    n = int(value)
    if n<1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def sweep(output, validation_seed=None):
    from kinect.crater.metrics import area_metrics
    from kinect.terrain.pipeline import TerrainPipeline
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    cases = []
    scenes = []
    if validation_seed is None:
        for kind in KINDS:
            for width,depth in ((.25,.08),(.7,.18),(1.2,.3)):
                for distance in (2.0,3.0):
                    scenes.append(Scene(kind=kind,width_m=width,span_m=width,depth_m=depth,near_m=distance,
                                        noise_m=.002,dropout_fraction=.02,seed=len(scenes)))
    else:
        rng = np.random.default_rng(validation_seed)
        for kind in KINDS:
            for _ in range(10):
                scenes.append(Scene(kind=kind,width_m=float(rng.uniform(.3,1.1)),span_m=float(rng.uniform(.3,1.1)),
                                    depth_m=float(rng.uniform(.08,.32)),near_m=float(rng.uniform(1.9,3.2)),
                                    lateral_m=float(rng.uniform(-.4,.4)),camera_height_m=float(rng.uniform(.457,.508)),
                                    pitch_deg=float(rng.uniform(15,30)),noise_m=float(rng.uniform(0,.004)),
                                    dropout_fraction=float(rng.uniform(0,.04)),seed=int(rng.integers(0,2**31))))
    for scene in scenes:
        frame,config,labels,truth = render(scene)
        result = TerrainPipeline(config).process(frame)
        metrics = area_metrics(result.grid,truth,config.resolution_m)
        cases.append(dict(scene=asdict(scene),visible_negative_pixels=int((labels==1).sum()),
                          config_id=config.config_id,ground_status=result.ground.status,
                          health=result.health,metrics=metrics))
    ages = [c["health"]["processing_output_age_s"] for c in cases]
    report = dict(schema_version=1,qualification="synthetic only; physical testing pending",cases=cases,
                  case_set="fixed development" if validation_seed is None else "additional seeded validation",
                  validation_seed=validation_seed,
                  processing_age_s=dict(p95=float(np.percentile(ages,95)),p99=float(np.percentile(ages,99)),maximum=max(ages)),
                  note="Exploratory sweep reports misses; no aggregate pass without predeclared geometry/coverage gates")
    write_json(output/"sweep.json",report)
    print(json.dumps(dict(cases=len(cases),report=str(output/"sweep.json"))))


def record_scene(args):
    from kinect.terrain.session import SessionWriter
    scene = Scene(kind=args.kind,near_m=args.near,width_m=args.width,span_m=args.span,depth_m=args.depth,
                  camera_height_m=args.height,pitch_deg=args.pitch,noise_m=args.noise,
                  dropout_fraction=args.dropout,seed=args.seed)
    frame,config,labels,truth = render(scene)
    with SessionWriter(args.output,config,frame.session_id,scene_metadata=truth["scene"]) as writer:
        writer.write(frame)
    np.savez_compressed(args.output/"annotations/crater_truth.npz",labels=labels,config_id=config.config_id,
                        resolution_m=config.resolution_m,
                        **{k:v for k,v in truth.items() if isinstance(v,np.ndarray)})
    write_json(args.output/"annotations/crater_scene.json",truth["scene"])


def score_session(args):
    from kinect.crater.metrics import area_metrics
    from kinect.terrain.session import SessionReplay
    from kinect.terrain.pipeline import TerrainPipeline
    if args.output.exists():
        raise FileExistsError(args.output)
    replay = SessionReplay(args.session)
    with np.load(args.truth,allow_pickle=False) as archive:
        truth = {k:archive[k] for k in archive.files}
    if str(truth["config_id"]) != replay.config.config_id or not np.isclose(float(truth["resolution_m"]),replay.config.resolution_m):
        raise ValueError("truth configuration/resolution does not match session")
    pipeline = TerrainPipeline(replay.config)
    frames = []
    for frame in replay:
        result = pipeline.process(frame)
        frames.append(dict(sequence_id=frame.sequence_id,health=result.health,
                           metrics=area_metrics(result.grid,truth,replay.config.resolution_m)))
    write_json(args.output,dict(schema_version=1,frames=frames,
                               source_session=replay.manifest["session_id"],truth_source=str(args.truth),
                               calibration_kind=replay.config.calibration_kind,physical_qualification=False))


def inspect_session(args):
    """Save a dashboard and independent truth comparison without a GUI."""
    import cv2
    from kinect.terrain.session import SessionReplay
    from kinect.terrain.pipeline import TerrainPipeline
    from kinect.terrain.visualization import dashboard,grid_image
    replay = SessionReplay(args.session)
    with np.load(args.truth,allow_pickle=False) as archive:
        truth = {k:archive[k] for k in archive.files}
    if str(truth["config_id"])!=replay.config.config_id or not np.isclose(float(truth["resolution_m"]),replay.config.resolution_m):
        raise ValueError("truth configuration/resolution does not match session")
    args.output.mkdir(parents=True,exist_ok=False)
    pipeline = TerrainPipeline(replay.config)
    for frame in replay:
        result = pipeline.process(frame)
        shape = result.grid["point_count"].shape
        if truth["hazard"].shape!=shape:
            raise ValueError("truth grid shape does not match session")
        image = grid_image(result)
        hazard = np.flipud(truth["hazard"]).astype(np.uint8)
        contours,_ = cv2.findContours(hazard,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image,contours,-1,(255,255,255),1)
        image = cv2.resize(image,(960,720),interpolation=cv2.INTER_NEAREST)
        cv2.putText(image,"White = independent hazard boundary; colors = measured evidence",(12,24),
                    cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        for name,value in (("dashboard",dashboard(frame,result)),("truth-overlay",image)):
            path=args.output/f"{frame.sequence_id:08d}-{name}.png"
            if not cv2.imwrite(str(path),value):
                raise OSError(f"could not write {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command",required=True)
    fixture = subs.add_parser("fixture",help="one ray-rendered Phase 1 session plus independent truth")
    fixture.add_argument("--kind",choices=KINDS,default="recess")
    for name,default in (("near",2.),("width",.7),("span",.7),("depth",.18),("height",.48),
                         ("pitch",20.),("noise",0.),("dropout",0.)):
        fixture.add_argument(f"--{name}",type=float,default=default)
    fixture.add_argument("--seed",type=int,default=0)
    fixture.add_argument("--output",type=Path,required=True)
    run = subs.add_parser("sweep",help="area-scored independent synthetic scenes")
    run.add_argument("--output",type=Path,required=True)
    validation = subs.add_parser("validation-sweep",help="additional poses/ranges; never a physical qualification")
    validation.add_argument("--seed",type=int,default=11973)
    validation.add_argument("--output",type=Path,required=True)
    score = subs.add_parser("score-session",help="score fixed-view replay against independent grid masks")
    score.add_argument("--session",type=Path,required=True)
    score.add_argument("--truth",type=Path,required=True)
    score.add_argument("--output",type=Path,required=True)
    truth = subs.add_parser("measured-truth",help="independently measured footprints to session-grid truth")
    truth.add_argument("--session",type=Path,required=True)
    truth.add_argument("--measurements",type=Path,required=True)
    truth.add_argument("--output",type=Path,required=True)
    inspect = subs.add_parser("inspect-session",help="headless dashboard and independent truth-boundary PNGs")
    inspect.add_argument("--session",type=Path,required=True)
    inspect.add_argument("--truth",type=Path,required=True)
    inspect.add_argument("--output",type=Path,required=True)
    generate = subs.add_parser("dataset",help="independent synthetic scene groups in all splits")
    generate.add_argument("--output",type=Path,required=True)
    generate.add_argument("--scenes-per-split",type=positive,default=21)
    generate.add_argument("--seed",type=int,default=0)
    merge = subs.add_parser("merge-data",help="combine labelled datasets, checking scene/duplicate leakage")
    merge.add_argument("--manifests",type=Path,nargs="+",required=True)
    merge.add_argument("--output",type=Path,required=True)
    prepare = subs.add_parser("prepare-labels",help="physical replay to blank depth-pixel labels")
    prepare.add_argument("--session",type=Path,required=True)
    prepare.add_argument("--output",type=Path,required=True)
    prepare.add_argument("--group",required=True,help="same physical layout shares a group across sessions")
    prepare.add_argument("--split",choices=("train","val","test"),required=True)
    annotate = subs.add_parser("annotate",help="apply independently annotated depth-pixel polygons")
    annotate.add_argument("--manifest",type=Path,required=True)
    annotate.add_argument("--sample-id",required=True)
    annotate.add_argument("--polygons",type=Path,required=True)
    annotate.add_argument("--provenance",required=True)
    validate = subs.add_parser("validate-data")
    validate.add_argument("--manifest",type=Path,required=True)
    learn = subs.add_parser("train")
    learn.add_argument("--manifest",type=Path,required=True)
    learn.add_argument("--output",type=Path,required=True)
    learn.add_argument("--init-checkpoint",type=Path,help="fine-tune while preserving pretraining provenance")
    learn.add_argument("--epochs",type=positive,default=10)
    learn.add_argument("--batch-size",type=positive,default=4)
    learn.add_argument("--seed",type=int,default=0)
    evaluate = subs.add_parser("evaluate-model")
    evaluate.add_argument("--manifest",type=Path,required=True)
    evaluate.add_argument("--checkpoint",type=Path,required=True)
    evaluate.add_argument("--output",type=Path,required=True)
    evaluate.add_argument("--split",choices=("val","test"),default="test")
    args = parser.parse_args(argv)
    try:
        if args.command=="fixture":
            record_scene(args)
        elif args.command=="sweep":
            sweep(args.output)
        elif args.command=="validation-sweep":
            if args.seed<0:
                raise ValueError("nonnegative validation seed required")
            sweep(args.output,args.seed)
        elif args.command=="score-session":
            score_session(args)
        elif args.command=="measured-truth":
            from kinect.crater.physical import export_truth
            export_truth(args.session,args.measurements,args.output)
        elif args.command=="inspect-session":
            inspect_session(args)
        elif args.command=="dataset":
            from kinect.crater.data import generate_dataset
            generate_dataset(args.output,args.scenes_per_split,args.seed)
        elif args.command=="merge-data":
            from kinect.crater.data import merge_datasets
            merge_datasets(args.manifests,args.output)
        elif args.command=="prepare-labels":
            from kinect.crater.data import prepare_session
            prepare_session(args.session,args.output,args.group,args.split)
        elif args.command=="annotate":
            from kinect.crater.data import annotate
            annotate(args.manifest,args.sample_id,args.polygons,args.provenance)
        elif args.command=="validate-data":
            from kinect.crater.data import load_manifest
            manifest = load_manifest(args.manifest)
            print(json.dumps(dict(valid=True,samples=len(manifest["records"]))))
        elif args.command=="train":
            from kinect.crater.learning import train
            train(args.manifest,args.output,args.epochs,args.batch_size,args.seed,init_checkpoint=args.init_checkpoint)
        else:
            from kinect.crater.learning import evaluate
            evaluate(args.manifest,args.checkpoint,args.output,args.split)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError,ImportError) as error:
        parser.exit(1,f"error: {error}\n")


if __name__=="__main__":
    main()
