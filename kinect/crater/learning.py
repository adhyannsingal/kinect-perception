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


def inputs(depth):
    depth = np.asarray(depth)
    if depth.ndim!=2 or depth.dtype!=np.uint16:
        raise ValueError("expected uint16 optical-Z millimetres")
    valid = (depth>0)&(depth<=10000)
    return np.stack((np.where(valid,np.clip(depth.astype(np.float32)/5000,0,2),0),valid.astype(np.float32)))


class DepthNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(2,16,5,padding=2,stride=2),nn.ReLU(),
                                    nn.Conv2d(16,24,3,padding=2,dilation=2),nn.ReLU(),
                                    nn.Conv2d(24,24,3,padding=4,dilation=4),nn.ReLU(),nn.Conv2d(24,3,1))

    def forward(self,x):
        return nn.functional.interpolate(self.layers(x),size=x.shape[-2:],mode="bilinear",align_corners=False)


class DepthDataset(Dataset):
    def __init__(self,path,manifest,split,augment=False):
        self.root = Path(path).parent
        self.records = [r for r in manifest["records"] if r["split"]==split]
        self.augment = augment
        if not self.records:
            raise ValueError(f"no samples in {split}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        with np.load(self.root/self.records[index]["path"],allow_pickle=False) as z:
            x,y = inputs(z["depth_mm"]),z["labels"].astype(np.int64)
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
    model.eval()
    with torch.no_grad():
        for index,(x,y) in enumerate(DataLoader(dataset,batch_size=1)):
            pred = model(x).argmax(1)
            keep = y!=255
            sample = np.bincount((y[keep]*3+pred[keep]).numpy(),minlength=9).reshape(3,3)
            matrix += sample
            group = dataset.records[index]["group_id"]
            groups.setdefault(group,np.zeros((3,3),np.int64))[:] += sample
    return dict(**summarize_confusion(matrix),
                groups={key:summarize_confusion(value) for key,value in groups.items()},
                note="correlated pixels; not independent trials; inspect group results; proposals only")


def train(manifest_path, output, epochs=10, batch_size=4, seed=0, learning_rate=.001, init_checkpoint=None):
    if epochs<1 or batch_size<1 or seed<0 or not np.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError("invalid training arguments")
    manifest = load_manifest(manifest_path)
    training = DepthDataset(manifest_path,manifest,"train",augment=True)
    validation = DepthDataset(manifest_path,manifest,"val")
    prior = None
    if init_checkpoint:
        model,prior = load_model(init_checkpoint)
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
    weights = torch.tensor(np.sqrt(counts.sum()/counts),dtype=torch.float32)
    weights /= weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=weights,ignore_index=255)
    loader = DataLoader(training,batch_size=batch_size,shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history, best = [], -1.
    for epoch in range(epochs):
        model.train(); loss_sum = 0.
        for x,y in loader:
            optimizer.zero_grad(); loss = loss_fn(model(x),y)
            loss.backward(); optimizer.step(); loss_sum += float(loss.detach())
        metrics = confusion(model,validation)
        scores = [c["iou"] for c in metrics["classes"] if c["iou"] is not None]
        score = float(np.mean(scores))
        history.append(dict(epoch=epoch+1,loss=loss_sum/len(loader),validation=metrics))
        print(f"epoch={epoch+1} loss={history[-1]['loss']:.4f} val_mean_iou={score:.4f}",flush=True)
        if score>best:
            best = score
            torch.save(dict(schema_version=1,architecture="DepthNet-v1",preprocessing=PREPROCESS,
                            labels=LABELS,state_dict=model.state_dict(),epoch=epoch+1,seed=seed,
                            training_domains=sorted({r["domain"] for r in training.records} | set(prior["training_domains"] if prior else [])),
                            manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
                            training_groups=sorted({r["group_id"] for r in training.records} | prior_groups),
                            training_depth_sha256=sorted(training_hashes | prior_hashes),
                            physical_qualification=False),output/"model.pt")
    write_json(output/"training.json",dict(history=history,counts=counts,seed=seed,torch_version=str(torch.__version__),
                                          physical_qualification=False))
    return output/"model.pt"


def load_model(path):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    if (checkpoint.get("schema_version")!=1 or checkpoint.get("architecture")!="DepthNet-v1" or
        checkpoint.get("preprocessing")!=PREPROCESS or checkpoint.get("labels")!=LABELS):
        raise ValueError("unsupported checkpoint contract")
    model = DepthNet(); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    return model,checkpoint


def predict(model,depth):
    with torch.no_grad():
        probability = model(torch.from_numpy(inputs(depth))[None]).softmax(1)[0,1].numpy()
    probability[(depth==0)|(depth>10000)] = 0
    return probability


def evaluate(manifest_path,checkpoint_path,output,split="test"):
    if split not in ("val","test"):
        raise ValueError("evaluation requires val or test split")
    if Path(output).exists():
        raise FileExistsError(output)
    manifest = load_manifest(manifest_path)
    model,checkpoint = load_model(checkpoint_path)
    dataset = DepthDataset(manifest_path,manifest,split)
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
