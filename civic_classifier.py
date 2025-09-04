"""
Civic Issues Image Classifier (5 classes)

Classes: electricity, trash, road, water, infrastructure

This single script can:
  1) Curate a unified dataset from multiple sources once you've downloaded them.
  2) Split into train/val/test.
  3) Train a transfer-learning classifier (EfficientNetV2-S or ResNet50).
  4) Export the best model (.pt and ONNX) and a label_map.json.

HOW TO USE:
  - Download any subset of the suggested datasets locally (see README section below).
  - Put zips/folders under ./raw/<source_name>/
  - Run:  python civic_classifier.py prep --min-per-class 800
  - Then: python civic_classifier.py train --model efficientnet --epochs 15
  - Evaluate: python civic_classifier.py eval
  - Export:   python civic_classifier.py export
"""
from PIL import Image

import argparse
import json
import random
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
from torchvision.datasets.folder import is_image_file
import glob
import os

def get_images(folder):
    exts = ["*.jpg", "*.jpeg", "*.png"]
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return files


# -----------------------------
# CONFIG
# -----------------------------
ROOT = Path(__file__).parent
RAW = ROOT / "raw"
CURATED = ROOT / "dataset"
SPLIT = {"train": 0.8, "val": 0.1, "test": 0.1}
# CLASSES = ["electricity", "trash", "road", "water", "infrastructure"] 
CLASSES = ["road", "trash"]

# commented for just test purposes
RNG_SEED = 42
random.seed(RNG_SEED)

# -----------------------------
# DATA SOURCES
# -----------------------------
README = r"""
RECOMMENDED DATA SOURCES (download manually first):

TRASH:
  - TACO (Trash Annotations in Context)
  - pLitterStreet

ROAD:
  - RDD2022 (Road Damage Detection)
  - Pothole Detection (Kaggle)

WATER:
  - AquaTrash (trash in water)

ELECTRICITY:
  - Street Light datasets (Roboflow, Open Images "Street light")

INFRASTRUCTURE:
  - Road Issues Detection (Hugging Face)
  - Your own images (benches, toilets, bus stops, etc.)
"""

SOURCE_TO_CLASS = {
    "road": "road",
     "trash": "trash",
    # "water": "water",
    # "electricity": "electricity",
    # "infrastructure": "infrastructure",
}



# -----------------------------
# UTILITIES
# -----------------------------
def unzip_all_in_place(folder: Path):
    for p in folder.rglob("*"):
        if p.suffix.lower() in {".zip"}:
            with zipfile.ZipFile(p, 'r') as z:
                z.extractall(p.parent)
        elif p.suffix.lower() in {".tgz", ".tar", ".gz"}:
            try:
                with tarfile.open(p, 'r:*') as t:
                    t.extractall(p.parent)
            except tarfile.ReadError:
                pass

def crawl_images(folder: Path) -> List[Path]:
    return [p for p in folder.rglob("*") if p.is_file() and is_image_file(str(p))]

def curate_from_raw(min_per_class: int = 500, max_per_class: Optional[int] = None):
    CURATED.mkdir(exist_ok=True)
    for c in CLASSES:
        (CURATED / c).mkdir(exist_ok=True)

    for src in SOURCE_TO_CLASS.keys():
        base = RAW / src
        if base.exists():
            unzip_all_in_place(base)

    stats = {c: 0 for c in CLASSES}
    for src, tgt in SOURCE_TO_CLASS.items():
        base = RAW / src
        if not base.exists():
            continue
        imgs = crawl_images(base)
        random.shuffle(imgs)
        take = min(len(imgs), max_per_class) if max_per_class else len(imgs)
        for p in imgs[:take]:
            out_dir = CURATED / tgt
            out_path = out_dir / f"{src}__{p.stem}{p.suffix.lower()}"
            try:
                shutil.copy2(p, out_path)
                stats[tgt] += 1
            except Exception:
                pass

    for c in CLASSES:
        print(f"[{c}] {stats[c]} images")

def split_train_val_test():
    out_root = ROOT / "dataset_splits"
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ["train", "val", "test"]:
        for c in CLASSES:
            (out_root / split / c).mkdir(parents=True, exist_ok=True)

    for c in CLASSES:
        files = list((CURATED / c).glob("*"))
        random.shuffle(files)
        n = len(files)
        n_train = int(n * SPLIT["train"])
        n_val = int(n * SPLIT["val"])
        train_files = files[:n_train]
        val_files = files[n_train:n_train+n_val]
        test_files = files[n_train+n_val:]
        for f, dest in [
            (train_files, out_root / "train" / c),
            (val_files, out_root / "val" / c),
            (test_files, out_root / "test" / c),
        ]:
            for p in f:
                shutil.copy2(p, dest / p.name)

    with open(out_root / "label_map.json", "w") as fp:
        json.dump({i: c for i, c in enumerate(CLASSES)}, fp, indent=2)

    print("Split complete.")

# -----------------------------
# TRAINING
# -----------------------------
def build_transforms(img_size=384):
    train_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    eval_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tfms, eval_tfms

def build_dataloaders(batch_size=32, img_size=384):
    data_root = ROOT / "dataset_splits"
    train_tfms, eval_tfms = build_transforms(img_size)
    train_ds = datasets.ImageFolder(data_root / "train", transform=train_tfms)
    val_ds = datasets.ImageFolder(data_root / "val", transform=eval_tfms)
    test_ds = datasets.ImageFolder(data_root / "test", transform=eval_tfms)

    class_counts = [0]*len(CLASSES)
    for _, y in train_ds.samples:
        class_counts[y] += 1
    total = sum(class_counts)
    class_weights = [total / (c if c > 0 else 1) for c in class_counts]
    sample_weights = [class_weights[y] for _, y in train_ds.samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
#uncomment this after getting fulldataset----------------------------------------------------------------------------------
    # train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=2)
    # val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    # test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0)
    print("Number of training samples:", len(train_ds))
    print("Number of validation samples:", len(val_ds))
    print("Number of test samples:", len(test_ds))


    return train_loader, val_loader, test_loader

def build_model(arch: str = "efficientnet", num_classes: int = 5):
    if arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    else:
        model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model

# def train(model, train_loader, val_loader, epochs=10, lr=3e-4, device=None, outdir=ROOT/"artifacts"):
#     device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#     model.to(device)
#     criterion = nn.CrossEntropyLoss()
#     optimizer = optim.AdamW(model.parameters(), lr=lr)
#     best_val = float("inf")
#     outdir.mkdir(parents=True, exist_ok=True)

#     for epoch in range(1, epochs+1):
#         model.train()
#         total, correct, running_loss = 0, 0, 0.0
#         for xb, yb in train_loader:
#             xb, yb = xb.to(device), yb.to(device)
#             optimizer.zero_grad()
#             logits = model(xb)
#             loss = criterion(logits, yb)
#             loss.backward()
#             optimizer.step()
#             running_loss += loss.item() * xb.size(0)
#             correct += (logits.argmax(1) == yb).sum().item()
#             total += xb.size(0)
#         print(f"Epoch {epoch} Train Acc: {correct/total:.3f}")

#         model.eval()
#         vloss, vcorrect, vtotal = 0, 0, 0
#         with torch.no_grad():
#             for xb, yb in val_loader:
#                 xb, yb = xb.to(device), yb.to(device)
#                 logits = model(xb)
#                 loss = criterion(logits, yb)
#                 vloss += loss.item() * xb.size(0)
#                 vcorrect += (logits.argmax(1) == yb).sum().item()
#                 vtotal += xb.size(0)
#         val_loss = vloss / vtotal
#         print(f"Val Acc: {vcorrect/vtotal:.3f}")
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim

def train(model, train_loader, val_loader, epochs=10, lr=3e-4, device=None, outdir=ROOT/"artifacts"):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    best_val = float("inf")
    outdir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs+1):
        model.train()
        total, correct, running_loss = 0, 0, 0.0

        # Wrap training batches with tqdm for progress bar
        loop = tqdm(train_loader, desc=f"Epoch [{epoch}/{epochs}]", leave=True)
        for xb, yb in loop:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            total += xb.size(0)

            # Update progress bar with current average loss
            loop.set_postfix(loss=running_loss / total, acc=correct / total)

        print(f"Epoch {epoch} Train Acc: {correct/total:.3f}")

        # Validation
        model.eval()
        vloss, vcorrect, vtotal = 0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                vloss += loss.item() * xb.size(0)
                vcorrect += (logits.argmax(1) == yb).sum().item()
                vtotal += xb.size(0)

        val_loss = vloss / vtotal
        print(f"Val Acc: {vcorrect/vtotal:.3f}")


        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state": model.state_dict(), "arch": type(model).__name__, "classes": CLASSES}, outdir/"best.pt")
            print("Saved new best model.")

def evaluate(test_loader, ckpt_path=ROOT/"artifacts"/"best.pt", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    arch_name = ckpt.get("arch", "EfficientNet")
    model = build_model("resnet50" if "ResNet" in arch_name else "efficientnet", len(CLASSES))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += xb.size(0)
    print(f"Test Accuracy: {correct/total:.3f}")

# -----------------------------
# CLI
# -----------------------------
# def cli():
#     p = argparse.ArgumentParser()
#     sub = p.add_subparsers(dest="cmd", required=True)
#     sub.add_parser("prep")
#     p_train = sub.add_parser("train")
#     p_train.add_argument("--model", choices=["efficientnet", "resnet50"], default="efficientnet")
#     p_train.add_argument("--epochs", type=int, default=10)
#     sub.add_parser("eval")

#     args = p.parse_args()
#     if args.cmd == "prep":
#         RAW.mkdir(exist_ok=True)
#         print(README)
#         curate_from_raw()
#         split_train_val_test()
#     elif args.cmd == "train":
#         train_loader, val_loader, test_loader = build_dataloaders()
#         model = build_model(args.model, num_classes=len(CLASSES))
#         train(model, train_loader, val_loader, epochs=args.epochs)
#     elif args.cmd == "eval":
#         _, _, test_loader = build_dataloaders()
#         evaluate(test_loader)
# -----------------------------
# Add this inside your existing CLI section
# -----------------------------
def cli():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    # Existing commands
    sub.add_parser("prep")
    p_train = sub.add_parser("train")
    p_train.add_argument("--model", choices=["efficientnet", "resnet50"], default="efficientnet")
    p_train.add_argument("--epochs", type=int, default=10)
    sub.add_parser("eval")

    # New test command
    p_test = sub.add_parser("test")
    p_test.add_argument("--image", type=str, required=True, help="Path to single image")
    p_test.add_argument("--model-path", type=str, default=ROOT/"artifacts"/"best.pt", help="Path to saved model")

    args = p.parse_args()

    if args.cmd == "prep":
        RAW.mkdir(exist_ok=True)
        print(README)
        curate_from_raw()
        split_train_val_test()

    elif args.cmd == "train":
        train_loader, val_loader, test_loader = build_dataloaders()
        model = build_model(args.model, num_classes=len(CLASSES))
        train(model, train_loader, val_loader, epochs=args.epochs)

    elif args.cmd == "eval":
        _, _, test_loader = build_dataloaders()
        evaluate(test_loader)

    elif args.cmd == "test":
        if not Path(args.image).exists():
            print("Image path does not exist!")
            return

        # Load checkpoint
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(args.model_path, map_location=device)
        arch_name = ckpt.get("arch", "EfficientNet")
        model = build_model("resnet50" if "ResNet" in arch_name else "efficientnet", len(CLASSES))
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()

        # Image transform
        transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
        img = Image.open(args.image).convert("RGB")
        img = transform(img).unsqueeze(0).to(device)

        # Prediction
        with torch.no_grad():
            logits = model(img)
            pred = logits.argmax(1).item()
        print("Predicted class:", CLASSES[pred])

if __name__ == "__main__":
    cli()

