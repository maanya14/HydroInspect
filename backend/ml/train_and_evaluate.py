"""Reproducible HydroInspect classifier and segmentation training entry point.

Checkpoints are versioned by default.  Existing inference checkpoints are only
replaced when --replace-checkpoint is explicitly supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

try:
    from .classifier import DefectClassifier, FocalLoss
    from .segmenter import CombinedFocalDiceLoss, FocalTverskyDiceLoss, build_segmenter
except ImportError:  # Enables: python backend/ml/train_and_evaluate.py
    from classifier import DefectClassifier, FocalLoss
    from segmenter import CombinedFocalDiceLoss, FocalTverskyDiceLoss, build_segmenter

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "DamSegement"
CLASS_ROOT = DATA_ROOT / "Damage Classification" / "Damage Classification"
SEG_ROOT = DATA_ROOT / "Damage Segmentation" / "Damage Segmentation"
ML_DIR = ROOT / "backend" / "ml"
CHECKPOINT_DIR = ML_DIR / "checkpoints"
RESULTS_FILE = ML_DIR / "experiments.json"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
# Training and evaluation deliberately run on CPU.  This makes saved
# checkpoints and the command-line workflow portable to standard Windows and
# Colab CPU environments without accelerator-specific dependencies.
DEVICE = torch.device("cpu")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN, STD, SEED = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 42
CLASS_NAMES = ("crack", "non_crack")
MASK_CLASSES = {"background": 0, "crack": 1, "spalling": 2}
LOG = logging.getLogger("hydroinspect.training")


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def image_files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in EXTS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def grouped_stratified_split(records, labels, groups, seed=SEED):
    """70/15/15 split by duplicate-image group, stratified where possible."""
    grouped = defaultdict(list)
    for idx, group in enumerate(groups): grouped[group].append(idx)
    group_ids = list(grouped)
    group_labels = []
    for group in group_ids:
        counts = Counter(labels[i] for i in grouped[group])
        group_labels.append(counts.most_common(1)[0][0])
    buckets = defaultdict(list)
    for group, label in zip(group_ids, group_labels): buckets[label].append(group)
    train_g, val_g, test_g = set(), set(), set()
    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket); n = len(bucket)
        if n < 3: raise RuntimeError("Each stratum needs at least three unique image groups for train/validation/test.")
        n_train, n_val = max(1, round(.70*n)), max(1, round(.15*n))
        if n_train + n_val >= n: n_train, n_val = n - 2, 1
        train_g.update(bucket[:n_train]); val_g.update(bucket[n_train:n_train+n_val]); test_g.update(bucket[n_train+n_val:])
    memberships = [{"train": train_g, "val": val_g, "test": test_g}[part] for part in ("train", "val", "test")]
    indices = [[i for i, group in enumerate(groups) if group in member] for member in memberships]
    if any(not split for split in indices): raise RuntimeError("Grouped split produced an empty partition.")
    return indices


class ClassificationDataset(Dataset):
    def __init__(self, samples, image_size=224, train=False):
        self.samples, self.image_size, self.train = samples, image_size, train
        self.norm = transforms.Normalize(MEAN, STD)
    def __len__(self): return len(self.samples)
    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        if self.train:
            if random.random() < .5: image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < .2: image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if random.random() < .35: image = image.rotate(random.uniform(-10, 10), resample=Image.Resampling.BILINEAR)
            if random.random() < .3: image = ImageEnhance.Brightness(image).enhance(random.uniform(.88, 1.12))
            if random.random() < .3: image = ImageEnhance.Contrast(image).enhance(random.uniform(.88, 1.15))
        return self.norm(transforms.ToTensor()(image)), torch.tensor(label, dtype=torch.long)


def decode_rgb_mask(mask_image):
    """black=0 background, red=1 crack, blue=2 spalling."""
    arr = np.asarray(mask_image.convert("RGB"), dtype=np.uint8); r, g, b = arr[...,0], arr[...,1], arr[...,2]
    result = np.zeros(r.shape, dtype=np.uint8)
    result[(r > 80) & (r.astype(np.int16) > 1.25*g) & (r.astype(np.int16) > 1.25*b)] = 1
    result[(b > 80) & (b.astype(np.int16) > 1.15*g) & (b.astype(np.int16) > 1.25*r)] = 2
    if result.max() == 0 and np.asarray(mask_image.convert("L")).max() > 0:
        result[np.asarray(mask_image.convert("L")) > 0] = 1
    return result


class SegmentationDataset(Dataset):
    def __init__(self, samples, image_size=256, train=False):
        self.samples, self.size, self.train = samples, image_size, train
        self.norm = transforms.Normalize(MEAN, STD)
    def __len__(self): return len(self.samples)
    def __getitem__(self, index):
        image_path, mask_path, _ = self.samples[index]
        image, mask = Image.open(image_path).convert("RGB"), Image.open(mask_path).convert("RGB")
        if self.train:
            if random.random() < .5: image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < .2: image, mask = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if random.random() < .35:
                angle = random.uniform(-12, 12); image = image.rotate(angle, resample=Image.Resampling.BILINEAR); mask = mask.rotate(angle, resample=Image.Resampling.NEAREST)
            if random.random() < .3: image = ImageEnhance.Contrast(image).enhance(random.uniform(.88, 1.15))
            if random.random() < .2: image = ImageEnhance.Brightness(image).enhance(random.uniform(.9, 1.1))
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        return self.norm(transforms.ToTensor()(image)), torch.from_numpy(decode_rgb_mask(mask).astype(np.int64))


def pair_segmentation_files(level_dir):
    level_dir = Path(level_dir)
    image_dirs = [p for p in level_dir.rglob("*") if p.is_dir() and p.name.lower() == "images"]
    mask_dirs = [p for p in level_dir.rglob("*") if p.is_dir() and p.name.lower() == "mask"]
    if not image_dirs or not mask_dirs: raise FileNotFoundError(f"Expected Images and Labels/Mask under {level_dir}")
    images = [p for folder in image_dirs for p in image_files(folder)]
    masks = [p for folder in mask_dirs for p in image_files(folder)]
    by_stem = {p.stem.lower(): p for p in masks}
    pairs, missing = [], []
    for image in images:
        candidates = (image.stem.lower(), image.stem.lower()+"_mask", image.stem.lower()+"_label")
        mask = next((by_stem[x] for x in candidates if x in by_stem), None)
        if mask: pairs.append((image, mask, level_dir.name.lower()))
        else: missing.append(image.name)
    if missing: LOG.warning("%s: %d images have no matching RGB mask", level_dir.name, len(missing))
    if not pairs: raise RuntimeError(f"No image/mask pairs in {level_dir}")
    LOG.info("%s: %d valid pairs (%d unmatched images)", level_dir.name, len(pairs), len(missing))
    return pairs


def segmentation_metrics(model, loader):
    model.eval(); cm = torch.zeros((3,3), dtype=torch.int64)
    with torch.inference_mode():
        for images, targets in loader:
            images, targets = images.to(DEVICE), targets.to(DEVICE)
            predictions = model(images).argmax(1)
            encoded = (targets * 3 + predictions).reshape(-1)
            cm += torch.bincount(encoded.cpu(), minlength=9).reshape(3,3)
    matrix = cm.numpy(); per_class = []
    for class_id, name in enumerate(MASK_CLASSES):
        tp = matrix[class_id,class_id]; fp = matrix[:,class_id].sum()-tp; fn = matrix[class_id,:].sum()-tp
        per_class.append({"class_id":class_id,"class_name":name,"iou":float(tp/(tp+fp+fn+1e-9)),"dice":float(2*tp/(2*tp+fp+fn+1e-9)),"precision":float(tp/(tp+fp+1e-9)),"recall":float(tp/(tp+fn+1e-9)),"support_pixels":int(matrix[class_id,:].sum())})
    return {"overall_mIoU":float(np.mean([x["iou"] for x in per_class])),"defect_mIoU":float(np.mean([x["iou"] for x in per_class[1:]])),"mean_dice":float(np.mean([x["dice"] for x in per_class[1:]])),"per_class":per_class,"confusion_matrix":matrix.tolist()}


def classification_metrics(model, loader, threshold=.5):
    model.eval(); actual, probabilities = [], []
    with torch.inference_mode():
        for images, targets in loader:
            probs = torch.softmax(model(images.to(DEVICE)), 1)[:,0]
            actual.extend(targets.numpy().tolist()); probabilities.extend(probs.cpu().numpy().tolist())
    predicted = [0 if prob >= threshold else 1 for prob in probabilities]
    precision, recall, f1, support = precision_recall_fscore_support(actual, predicted, labels=[0,1], zero_division=0)
    return {"accuracy":float(accuracy_score(actual,predicted)),"crack_threshold":threshold,"precision":float(precision[0]),"recall":float(recall[0]),"f1_score":float(f1[0]),"per_class":[{"class_name":CLASS_NAMES[i],"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i]),"support":int(support[i])} for i in range(2)],"confusion_matrix":confusion_matrix(actual,predicted,labels=[0,1]).tolist()}


def tune_threshold(model, loader):
    candidates = np.arange(.05, .96, .05); scored = [(classification_metrics(model, loader, float(t))["f1_score"], float(t)) for t in candidates]
    return max(scored)[1]


def checkpoint_destination(prefix, architecture, run_name, replace):
    legacy = CHECKPOINT_DIR / f"{prefix}_{architecture}.pth"
    return legacy if replace else CHECKPOINT_DIR / f"{prefix}_{architecture}_{run_name}.pth"


def train_segmentation(architecture, samples, args):
    groups = [sha256_file(row[0]) for row in samples]; labels = [row[2] for row in samples]
    train_ids, val_ids, test_ids = grouped_stratified_split(samples, labels, groups, args.seed)
    train_ds, val_ds, test_ds = (SegmentationDataset([samples[i] for i in ids],args.image_size,train=training) for ids, training in ((train_ids,True),(val_ids,False),(test_ids,False)))
    loaders = [DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=args.workers), DataLoader(val_ds,batch_size=args.batch_size,num_workers=args.workers), DataLoader(test_ds,batch_size=args.batch_size,num_workers=args.workers)]
    model=build_segmenter(architecture,3,16).to(DEVICE); criterion=CombinedFocalDiceLoss(3,dice_weight=args.dice_weight,gamma=args.focal_gamma) if args.loss=="focal_dice" else FocalTverskyDiceLoss(3)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=.5,patience=args.lr_patience)
    checkpoint=checkpoint_destination("segmenter",architecture,args.run_name,args.replace_checkpoint)
    best, stale, history, started = -1., 0, [], time.time()
    for epoch in range(1,args.epochs+1):
        model.train(); total=0.
        for images, targets in loaders[0]:
            optimizer.zero_grad(set_to_none=True); images, targets=images.to(DEVICE),targets.to(DEVICE)
            loss=criterion(model(images),targets)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step(); total += loss.item()*len(images)
        validation=segmentation_metrics(model,loaders[1]); validation.update({"epoch":epoch,"train_loss":total/len(train_ds)}); history.append(validation); scheduler.step(validation["defect_mIoU"])
        LOG.info("[%s] %d/%d loss=%.4f val defect mIoU=%.2f%% dice=%.2f%%",architecture,epoch,args.epochs,validation["train_loss"],100*validation["defect_mIoU"],100*validation["mean_dice"])
        if validation["defect_mIoU"] > best:
            best, stale = validation["defect_mIoU"], 0
            torch.save({"model_name":architecture,"state_dict":model.state_dict(),"image_size":args.image_size,"mask_classes":MASK_CLASSES,"best_validation":validation,"run_name":args.run_name},checkpoint)
        else: stale += 1
        if stale >= args.early_stopping: break
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False); model.load_state_dict(payload["state_dict"]); test=segmentation_metrics(model,loaders[2])
    history_path=CHECKPOINT_DIR/f"history_segmentation_{architecture}_{args.run_name}.json"; history_path.write_text(json.dumps(history,indent=2))
    return {"task":"segmentation","model_name":architecture,"architecture":architecture,"loss":args.loss,"metric_scope":"held_out_test","split":{"train":len(train_ds),"validation":len(val_ds),"test":len(test_ds),"grouping":"SHA-256 image content; difficulty-stratified"},"best_validation":max(history,key=lambda row:row["defect_mIoU"]),"test_metrics":test,"training_time_s":round(time.time()-started,2),"checkpoint_file":checkpoint.name,"history_file":history_path.name}


def train_classification(architecture, args):
    samples=[]
    for label, folder_name in enumerate(("Crack","Non-Crack")):
        files=image_files(CLASS_ROOT/folder_name)
        if not files: raise RuntimeError(f"No images found in {CLASS_ROOT/folder_name}")
        samples.extend((path,label) for path in files)
    ids=grouped_stratified_split(samples,[label for _,label in samples],[sha256_file(path) for path,_ in samples],args.seed)
    datasets=[ClassificationDataset([samples[i] for i in split],args.classification_image_size,training) for split,training in zip(ids,(True,False,False))]
    counts=np.bincount([label for _,label in datasets[0].samples],minlength=2); weights=torch.tensor(len(datasets[0])/(2*np.maximum(counts,1)),dtype=torch.float32,device=DEVICE)
    sample_weights=[float(weights[label].cpu()) for _,label in datasets[0].samples]; sampler=WeightedRandomSampler(sample_weights,len(sample_weights),replacement=True)
    loaders=[DataLoader(datasets[0],batch_size=args.batch_size,sampler=sampler,num_workers=args.workers),DataLoader(datasets[1],batch_size=args.batch_size,num_workers=args.workers),DataLoader(datasets[2],batch_size=args.batch_size,num_workers=args.workers)]
    model=DefectClassifier(architecture,2,pretrained=True).to(DEVICE); criterion=FocalLoss(args.focal_gamma,weights); optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=.5,patience=args.lr_patience)
    checkpoint=checkpoint_destination("classifier",architecture,args.run_name,args.replace_checkpoint); best, stale, history, started=-1.,0,[],time.time()
    for epoch in range(1,args.epochs+1):
        model.train(); total=0.
        for images, targets in loaders[0]:
            optimizer.zero_grad(set_to_none=True); images,targets=images.to(DEVICE),targets.to(DEVICE)
            loss=criterion(model(images),targets)
            loss.backward(); optimizer.step(); total += loss.item()*len(images)
        threshold=tune_threshold(model,loaders[1]); validation=classification_metrics(model,loaders[1],threshold); validation.update({"epoch":epoch,"train_loss":total/len(datasets[0])}); history.append(validation); scheduler.step(validation["f1_score"])
        LOG.info("[%s] %d/%d loss=%.4f val F1=%.2f%% threshold=%.2f",architecture,epoch,args.epochs,validation["train_loss"],100*validation["f1_score"],threshold)
        if validation["f1_score"]>best:
            best,stale=validation["f1_score"],0; torch.save({"architecture":architecture,"state_dict":model.state_dict(),"best_validation":validation,"run_name":args.run_name},checkpoint)
        else: stale += 1
        if stale>=args.early_stopping: break
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False); model.load_state_dict(payload["state_dict"]); threshold=payload["best_validation"]["crack_threshold"]; test=classification_metrics(model,loaders[2],threshold)
    history_path=CHECKPOINT_DIR/f"history_classification_{architecture}_{args.run_name}.json"; history_path.write_text(json.dumps(history,indent=2))
    return {"task":"classification","model_name":architecture,"architecture":architecture,"metric_scope":"held_out_test","split":{"train":len(datasets[0]),"validation":len(datasets[1]),"test":len(datasets[2]),"grouping":"SHA-256 image content; class-stratified"},"class_weights":weights.cpu().tolist(),"best_validation":payload["best_validation"],"test_metrics":test,"training_time_s":round(time.time()-started,2),"checkpoint_file":checkpoint.name,"history_file":history_path.name}


def segmentation_samples():
    samples=[]
    for level in ("Easy","Medium","Hard"): samples.extend(pair_segmentation_files(SEG_ROOT/level))
    # A fast distribution audit protects against wrong mask folders and mappings.
    counts=np.zeros(3,dtype=np.int64)
    for _, mask, _ in samples:
        values, frequencies=np.unique(decode_rgb_mask(Image.open(mask)),return_counts=True); counts[values]+=frequencies
    LOG.info("Segmentation pairs=%d class pixels=%s",len(samples),dict(zip(MASK_CLASSES,counts.tolist())))
    return samples


def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",choices=("classification","segmentation","all"),default="segmentation")
    parser.add_argument("--architectures",nargs="+",default=None)
    parser.add_argument("--epochs",type=int,default=45); parser.add_argument("--batch-size",type=int,default=8); parser.add_argument("--image-size",type=int,default=256); parser.add_argument("--classification-image-size",type=int,default=224)
    parser.add_argument("--loss",choices=("focal_dice","focal_tversky_dice"),default="focal_dice"); parser.add_argument("--dice-weight",type=float,default=.6); parser.add_argument("--focal-gamma",type=float,default=2.)
    parser.add_argument("--lr",type=float,default=2e-4); parser.add_argument("--weight-decay",type=float,default=1e-4); parser.add_argument("--lr-patience",type=int,default=4); parser.add_argument("--early-stopping",type=int,default=9); parser.add_argument("--workers",type=int,default=0)
    parser.add_argument("--seed",type=int,default=SEED); parser.add_argument("--run-name",default=datetime.now().strftime("%Y%m%d_%H%M%S")); parser.add_argument("--replace-checkpoint",action="store_true")
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    args=parse_args(); seed_everything(args.seed); LOG.info("device=%s run=%s",DEVICE,args.run_name)
    results=[]
    if args.task in ("classification","all"):
        names=args.architectures or list(DefectClassifier.SUPPORTED_ARCHITECTURES)
        for name in names:
            if name in DefectClassifier.SUPPORTED_ARCHITECTURES: results.append(train_classification(name,args))
    if args.task in ("segmentation","all"):
        names=args.architectures or ["unet","unetpp","attention_unet","hybrid_cracktrnet","cracktrnet","combined_cracktrnet"]
        samples=segmentation_samples()
        for name in names:
            if name in ("unet","unetpp","attention_unet","hybrid_cracktrnet","cracktrnet","combined_cracktrnet"): results.append(train_segmentation(name,samples,args))
    # Keep metrics for architectures not included in this command, so training
    # classification and segmentation in separate commands does not erase the
    # dashboard's other task rows.
    previous = []
    if RESULTS_FILE.exists():
        try:
            old = json.loads(RESULTS_FILE.read_text())
            # Team-merged reports use ``schema_version`` while this CLI writes
            # ``results_schema_version``.  Preserve either form when a new
            # classification or segmentation run is appended.
            if old.get("results_schema_version") == 2 or old.get("schema_version") == 2:
                previous = old.get("experiments", [])
        except (json.JSONDecodeError, OSError) as exc:
            LOG.warning("Could not merge prior experiment results: %s", exc)
    updated_keys = {(row["task"], row["architecture"]) for row in results}
    experiments = [row for row in previous if (row.get("task"), row.get("architecture")) not in updated_keys] + results
    payload={"results_schema_version":2,"run_id":args.run_name,"created_at":datetime.now().isoformat(),"device":str(DEVICE),"experiments":experiments,"notes":["Validation metrics select checkpoints; held_out_test metrics are reported only after selection.","Segmentation mapping: background=0 black, crack=1 red, spalling=2 blue."]}
    RESULTS_FILE.write_text(json.dumps(payload,indent=2)); (CHECKPOINT_DIR/f"experiments_{args.run_name}.json").write_text(json.dumps(payload,indent=2)); LOG.info("saved %s",RESULTS_FILE)


if __name__ == "__main__": main()
