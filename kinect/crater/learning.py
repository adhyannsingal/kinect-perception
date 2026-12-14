"""Optional depth segmentation baseline. Scores are not calibrated probabilities."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from .data import LABELS, load_manifest
from kinect.terrain.contracts import write_json

PREPROCESS = "depth_m_div_5_clipped_0_2_plus_valid_v1"
GEOMETRIC_PREPROCESS = "depth_valid_signed_reference_height_div_0_3_v3"


def inputs(depth, config=None, plane=None):
    depth = np.asarray(depth)
    if depth.ndim!=2 or depth.dtype!=np.uint16:
        raise ValueError("expected uint16 optical-Z millimetres")
    valid = (depth>0)&(depth<=10000)
    channels = [np.where(valid,np.clip(depth.astype(np.float32)/5000,0,2),0),valid.astype(np.float32)]
    if config is not None:
        from kinect.terrain.config import TerrainConfig
        if isinstance(config,dict):
            config = TerrainConfig(**config)
        if not config.calibration_ready or depth.shape != (config.stream_height,config.stream_width):
            raise ValueError("model reference features require matching calibrated stream profile")
        fx,fy,cx,cy = config.intrinsics_fx_fy_cx_cy
        v,u = np.indices(depth.shape)
        rays = np.stack(((u-cx)/fx,(v-cy)/fy,np.ones(depth.shape)),axis=-1)
        transform = np.asarray(config.T_test_ground_from_depth_optical)
        # Training uses the measured reference frame's z=0 datum; live/replay
        # can supply the independently accepted support fit, never CNN labels.
        reference = np.asarray([0,0,1,0] if plane is None else plane,float)
        if reference.shape!=(4,) or not np.isfinite(reference).all() or not np.isclose(np.linalg.norm(reference[:3]),1):
            raise ValueError("reference plane must have a finite unit normal")
        points = (rays*(depth.astype(float)/1000)[...,None]) @ transform[:3,:3].T+transform[:3,3]
        residual = points @ reference[:3]+reference[3]
        channels.append(np.where(valid,np.clip(residual/.3,-2,2),0).astype(np.float32))
    return np.stack(channels).astype(np.float32)


class LegacyDepthNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(2,16,5,padding=2,stride=2),nn.ReLU(),
                                    nn.Conv2d(16,24,3,padding=2,dilation=2),nn.ReLU(),
                                    nn.Conv2d(24,24,3,padding=4,dilation=4),nn.ReLU(),nn.Conv2d(24,3,1))

    def forward(self,x):
        return nn.functional.interpolate(self.layers(x),size=x.shape[-2:],mode="bilinear",align_corners=False)


class DepthNet(nn.Module):
    """Small multiscale network with full-resolution boundary features."""

    def __init__(self, channels=3):
        super().__init__()
        def block(a,b):
            return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(),
                                 nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU())
        self.encoder = block(channels,8)
        self.middle = block(8,16)
        self.context = block(16,32)
        self.decoder_mid = block(48,16)
        self.decoder = block(24,8)
        self.head = nn.Conv2d(8,3,1)

    def forward(self,x):
        a = self.encoder(x)
        b = self.middle(nn.functional.avg_pool2d(a,2))
        c = self.context(nn.functional.avg_pool2d(b,2))
        c = nn.functional.interpolate(c,size=b.shape[-2:],mode="bilinear",align_corners=False)
        b = self.decoder_mid(torch.cat((b,c),dim=1))
        b = nn.functional.interpolate(b,size=a.shape[-2:],mode="bilinear",align_corners=False)
        return self.head(self.decoder(torch.cat((a,b),dim=1)))


def segmentation_loss(logits, labels, weights):
    """Balance rare surfaces and overlap; ignored pixels contribute to neither."""
    valid = labels != 255
    ce = nn.functional.cross_entropy(logits,labels,weight=weights,ignore_index=255)
    targets = nn.functional.one_hot(labels.masked_fill(~valid,0),3).permute(0,3,1,2)
    targets = targets * valid[:,None]
    probabilities = logits.softmax(1) * valid[:,None]
    intersection = (probabilities*targets).sum((0,2,3))
    denominator = probabilities.sum((0,2,3)) + targets.sum((0,2,3))
    present = targets.sum((0,2,3)) > 0
    dice = 1 - (2*intersection[present]+1)/(denominator[present]+1)
    return ce + dice.mean()


class DepthDataset(Dataset):
    def __init__(self,path,manifest,split,augment=False,geometry=True):
        self.root = Path(path).parent
        self.records = [r for r in manifest["records"] if r["split"]==split]
        self.augment = augment
        self.geometry = geometry
        if not self.records:
            raise ValueError(f"no samples in {split}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        with np.load(self.root/self.records[index]["path"],allow_pickle=False) as z:
            config = self.records[index].get("config") if self.geometry else None
            if self.geometry and config is None:
                raise ValueError("reference-feature training requires each sample's measured/synthetic config")
            x,y = inputs(z["depth_mm"],config),z["labels"].astype(np.int64)
        if self.augment and torch.rand(())<.5:
            x,y = x[:,:,::-1].copy(),y[:,::-1].copy()
        return torch.from_numpy(x),torch.from_numpy(y)


def summarize_confusion(matrix):
    classes = []
    for i in range(3):
        tp = int(matrix[i,i]); actual = int(matrix[i].sum()); predicted = int(matrix[:,i].sum())
        classes.append(dict(label=LABELS[i],pixels=actual,recall=tp/actual if actual else None,
                            precision=tp/predicted if predicted else None,
                            iou=tp/(actual+predicted-tp) if actual+predicted-tp else None))
    return dict(confusion_matrix=matrix.tolist(),classes=classes)


def confusion(model, dataset):
    matrix = np.zeros((3,3),np.int64)
    groups = {}
    threshold_counts = np.zeros(3,np.int64)  # TP, FP, FN at runtime's default
    model.eval()
    with torch.no_grad():
        for index,(x,y) in enumerate(DataLoader(dataset,batch_size=1)):
            logits = model(x)
            pred = logits.argmax(1)
            keep = y!=255
            proposed = logits.softmax(1)[:,1] >= .8
            actual = y==1
            threshold_counts += [int((proposed&actual&keep).sum()),
                                 int((proposed&~actual&keep).sum()),
                                 int((~proposed&actual&keep).sum())]
            sample = np.bincount((y[keep]*3+pred[keep]).numpy(),minlength=9).reshape(3,3)
            matrix += sample
            group = dataset.records[index]["group_id"]
            groups.setdefault(group,np.zeros((3,3),np.int64))[:] += sample
    tp,fp,fn = map(int,threshold_counts)
    return dict(**summarize_confusion(matrix),
                negative_proposals_at_0_8=dict(tp=tp,fp=fp,fn=fn,recall=tp/(tp+fn) if tp+fn else None,
                                                precision=tp/(tp+fp) if tp+fp else None),
                groups={key:summarize_confusion(value) for key,value in groups.items()},
                note="correlated pixels; not independent trials; inspect group results; proposals only")


def train(manifest_path, output, epochs=10, batch_size=4, seed=0, learning_rate=.001, init_checkpoint=None):
    if epochs<1 or batch_size<1 or seed<0 or not np.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError("invalid training arguments")
    manifest = load_manifest(manifest_path)
    prior = None
    if init_checkpoint:
        model,prior = load_model(init_checkpoint)
    geometry = prior is None or prior["architecture"]=="DepthNet-v3"
    training = DepthDataset(manifest_path,manifest,"train",augment=True,geometry=geometry)
    validation = DepthDataset(manifest_path,manifest,"val",geometry=geometry)
    training_hashes = set()
    prior_groups = set(prior["training_groups"]) if prior else set()
    prior_hashes = set(prior["training_depth_sha256"]) if prior else set()
    shapes = set()
    counts = np.zeros(3,np.int64)
    for rec in manifest["records"]:
        with np.load(Path(manifest_path).parent/rec["path"],allow_pickle=False) as z:
            shapes.add(z["depth_mm"].shape)
            digest = hashlib.sha256(z["depth_mm"].tobytes()).hexdigest()
            if rec["split"] != "train" and (rec["group_id"] in prior_groups or digest in prior_hashes):
                raise ValueError("held-out data overlaps pretraining data")
            if rec["split"]=="train":
                training_hashes.add(digest)
                counts += np.bincount(z["labels"][z["labels"]!=255],minlength=3)
    if len(shapes)!=1:
        raise ValueError("training currently requires one image resolution; split datasets by stream profile")
    if np.any(counts==0):
        raise ValueError("training requires labelled examples of all three classes")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if prior is None:
        model = DepthNet()
    optimizer = torch.optim.AdamW(model.parameters(),lr=learning_rate)
    weights = torch.tensor(counts.sum()/counts,dtype=torch.float32)
    weights /= weights.mean()
    loader = DataLoader(training,batch_size=batch_size,shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history, best = [], -1.
    for epoch in range(epochs):
        model.train(); loss_sum = 0.
        for x,y in loader:
            optimizer.zero_grad(); loss = segmentation_loss(model(x),y,weights)
            loss.backward(); optimizer.step(); loss_sum += float(loss.detach())
        metrics = confusion(model,validation)
        scores = [c["iou"] for c in metrics["classes"] if c["iou"] is not None]
        score = float(np.mean(scores))
        history.append(dict(epoch=epoch+1,loss=loss_sum/len(loader),validation=metrics))
        print(f"epoch={epoch+1} loss={history[-1]['loss']:.4f} val_mean_iou={score:.4f}",flush=True)
        if score>best:
            best = score
            architecture = "DepthNet-v3" if geometry else ("DepthNet-v1" if isinstance(model,LegacyDepthNet) else "DepthNet-v2")
            torch.save(dict(schema_version=1,architecture=architecture,preprocessing=GEOMETRIC_PREPROCESS if geometry else PREPROCESS,
                            labels=LABELS,state_dict=model.state_dict(),epoch=epoch+1,seed=seed,
                            training_domains=sorted({r["domain"] for r in training.records} | set(prior["training_domains"] if prior else [])),
                            manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
                            training_groups=sorted({r["group_id"] for r in training.records} | prior_groups),
                            training_depth_sha256=sorted(training_hashes | prior_hashes),
                            physical_qualification=False),output/"model.pt")
    write_json(output/"training.json",dict(history=history,counts=counts,seed=seed,torch_version=str(torch.__version__),
                                          loss="inverse_frequency_cross_entropy_plus_present_class_dice",
                                          physical_qualification=False))
    return output/"model.pt"


def load_model(path):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    architecture = checkpoint.get("architecture")
    preprocessing = GEOMETRIC_PREPROCESS if architecture=="DepthNet-v3" else PREPROCESS
    if (checkpoint.get("schema_version")!=1 or architecture not in ("DepthNet-v1","DepthNet-v2","DepthNet-v3") or
        checkpoint.get("preprocessing")!=preprocessing or checkpoint.get("labels")!=LABELS):
        raise ValueError("unsupported checkpoint contract")
    model = LegacyDepthNet() if architecture=="DepthNet-v1" else DepthNet(channels=3 if architecture=="DepthNet-v3" else 2)
    model.requires_reference_features = architecture=="DepthNet-v3"
    model.load_state_dict(checkpoint["state_dict"]); model.eval()
    return model,checkpoint


def predict(model,depth,config=None,plane=None):
    geometry = getattr(model,"requires_reference_features",True)
    if geometry and config is None:
        raise ValueError("this checkpoint requires the measured camera/mount profile")
    with torch.no_grad():
        probability = model(torch.from_numpy(inputs(depth,config if geometry else None,plane))[None]).softmax(1)[0,1].numpy()
    probability[(depth==0)|(depth>10000)] = 0
    return probability


def evaluate(manifest_path,checkpoint_path,output,split="test"):
    if split not in ("val","test"):
        raise ValueError("evaluation requires val or test split")
    if Path(output).exists():
        raise FileExistsError(output)
    manifest = load_manifest(manifest_path)
    model,checkpoint = load_model(checkpoint_path)
    dataset = DepthDataset(manifest_path,manifest,split,geometry=checkpoint["architecture"]=="DepthNet-v3")
    groups = {r["group_id"] for r in dataset.records}
    if groups.intersection(checkpoint["training_groups"]):
        raise ValueError("evaluation groups overlap checkpoint training groups")
    train_hashes = set(checkpoint["training_depth_sha256"])
    for rec in dataset.records:
        with np.load(Path(manifest_path).parent/rec["path"],allow_pickle=False) as z:
            if hashlib.sha256(z["depth_mm"].tobytes()).hexdigest() in train_hashes:
                raise ValueError("evaluation depth overlaps checkpoint training data")
    metrics = confusion(model,dataset)
    report = dict(schema_version=1,split=split,samples=len(dataset),groups=len(groups),
                  checkpoint_sha256=hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
                  manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
                  domains=sorted({r["domain"] for r in dataset.records}),metrics=metrics,
                  training_domains=checkpoint["training_domains"],physical_qualification=False)
    write_json(output,report)
    return report
