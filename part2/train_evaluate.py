"""
Part 2 -- Product Image Categoriser via Transfer Learning (Fashion-MNIST + ResNet-18).

REQUIRES: torch, torchvision, network access to download Fashion-MNIST.
This sandbox has neither, so this script has NOT been executed here.
Run it yourself with: python3 part2/train_evaluate.py
Expected total runtime: a few minutes on GPU, well under an hour on CPU
(frozen-backbone feature extraction is cached, see step 3).

Writes:
  models/product_classifier.pt
  evaluation/confusion_matrix.csv
  evaluation/part2_report.json
  data/sample_images/*.png  (>=5 real test-split images)
"""
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms
from torchvision.datasets import FashionMNIST
from PIL import Image

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

IMG_SIZE = 224  # ResNet-18 expected input
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),      # 1 channel -> 3 channels
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ---------------------------------------------------------------- load dataset
train_full = FashionMNIST(root="./fmnist_data", train=True, download=True, transform=transform)
test_set = FashionMNIST(root="./fmnist_data", train=False, download=True, transform=transform)

# stratified validation split (>=5000 images) out of the 60,000 training images
labels = np.array(train_full.targets)
train_idx, val_idx = train_test_split(
    np.arange(len(train_full)), test_size=5000, stratify=labels, random_state=42
)
report = {
    "train_size": len(train_idx),
    "val_size": len(val_idx),
    "test_size": len(test_set),
    "input_size": IMG_SIZE,
    "channels": "grayscale replicated to 3 channels",
    "normalization": "ImageNet mean/std (backbone was pretrained on ImageNet)",
}
print(report)


def build_loader(base_dataset, indices, batch_size=64, shuffle=False):
    subset = torch.utils.data.Subset(base_dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


train_loader = build_loader(train_full, train_idx, shuffle=True)
val_loader = build_loader(train_full, val_idx)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=0)

# ---------------------------------------------------------------- model: frozen ResNet-18 + head
backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
for p in backbone.parameters():
    p.requires_grad = False
num_features = backbone.fc.in_features
backbone.fc = nn.Identity()  # feature extractor only
backbone = backbone.to(DEVICE).eval()

head = nn.Linear(num_features, len(CLASS_NAMES)).to(DEVICE)


def extract_features(loader):
    """Speed tip from the spec: run the frozen backbone once, cache features,
    then train only the head on cached vectors (order-of-magnitude speedup)."""
    feats, labs = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            f = backbone(x)
            feats.append(f.cpu())
            labs.append(y)
    return torch.cat(feats), torch.cat(labs)


print("Extracting cached features (train/val/test)...")
train_feat, train_lab = extract_features(train_loader)
val_feat, val_lab = extract_features(val_loader)
test_feat, test_lab = extract_features(test_loader)

head_train_loader = DataLoader(TensorDataset(train_feat, train_lab), batch_size=128, shuffle=True)

EPOCHS = 10
LR = 1e-3
BATCH_SIZE = 128
optimizer = torch.optim.Adam(head.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()
report.update({"optimizer": "Adam", "learning_rate": LR, "batch_size": BATCH_SIZE, "epochs": EPOCHS})


def evaluate(feat, lab):
    head.eval()
    with torch.no_grad():
        logits = head(feat.to(DEVICE))
        preds = logits.argmax(1).cpu()
    acc = (preds == lab).float().mean().item()
    return acc, preds


for epoch in range(EPOCHS):
    head.train()
    for xb, yb in head_train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(head(xb), yb)
        loss.backward()
        optimizer.step()
    val_acc, _ = evaluate(val_feat, val_lab)
    print(f"epoch {epoch+1}/{EPOCHS} val_acc={val_acc:.4f}")

frozen_val_acc, _ = evaluate(val_feat, val_lab)
report["frozen_feature_extraction_val_acc"] = frozen_val_acc
print("Frozen feature-extraction val accuracy:", frozen_val_acc)

# ---------------------------------------------------------------- fine-tune if needed
if frozen_val_acc < 0.80:
    print("Val accuracy < 80%: unfreezing late layers for fine-tuning...")
    for name, p in backbone.named_parameters():
        if name.startswith("layer4"):  # unfreeze only the last block
            p.requires_grad = True
    backbone.train()
    finetune_params = list(backbone.layer4.parameters()) + list(head.parameters())
    ft_optimizer = torch.optim.Adam(finetune_params, lr=1e-4)  # lower LR for fine-tuning
    FT_EPOCHS = 5
    for epoch in range(FT_EPOCHS):
        backbone.train()
        head.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            ft_optimizer.zero_grad()
            logits = head(backbone(xb))
            loss = criterion(logits, yb)
            loss.backward()
            ft_optimizer.step()
        backbone.eval()
        head.eval()
        with torch.no_grad():
            correct, total = 0, 0
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                preds = head(backbone(xb)).argmax(1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)
        ft_val_acc = correct / total
        print(f"fine-tune epoch {epoch+1}/{FT_EPOCHS} val_acc={ft_val_acc:.4f}")
    report["finetuned_val_acc"] = ft_val_acc
    report["fine_tuning_required"] = True
else:
    report["fine_tuning_required"] = False
    print("Frozen feature extraction alone was sufficient (>=80% val accuracy).")

# ---------------------------------------------------------------- final test evaluation (ONCE)
backbone.eval()
head.eval()
all_preds, all_true = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(DEVICE)
        preds = head(backbone(xb)).argmax(1).cpu()
        all_preds.append(preds)
        all_true.append(yb)
all_preds = torch.cat(all_preds).numpy()
all_true = torch.cat(all_true).numpy()

test_acc = (all_preds == all_true).mean()
cm = confusion_matrix(all_true, all_preds)
prec = precision_score(all_true, all_preds, average=None, zero_division=0)
rec = recall_score(all_true, all_preds, average=None, zero_division=0)

report["final_test_accuracy"] = float(test_acc)
report["per_class_precision"] = dict(zip(CLASS_NAMES, prec.round(4).tolist()))
report["per_class_recall"] = dict(zip(CLASS_NAMES, rec.round(4).tolist()))
print("Final test accuracy:", test_acc)

# save confusion matrix as a committed artifact
import pandas as pd
cm_df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
cm_df.to_csv("evaluation/confusion_matrix.csv")

# identify top confusion pairs (excluding diagonal) -- read off the ACTUAL matrix, do not guess
off_diag = cm.copy().astype(float)
np.fill_diagonal(off_diag, 0)
pairs = []
for _ in range(2):
    i, j = np.unravel_index(off_diag.argmax(), off_diag.shape)
    pairs.append({"true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j], "count": int(off_diag[i, j])})
    off_diag[i, j] = 0
report["top_confusion_pairs"] = pairs
print("Top confusion pairs (read off real matrix):", pairs)

# ---------------------------------------------------------------- save artifacts
torch.save({"backbone_state_dict": backbone.state_dict(),
            "head_state_dict": head.state_dict(),
            "class_names": CLASS_NAMES}, "models/product_classifier.pt")

with open("evaluation/part2_report.json", "w") as f:
    json.dump(report, f, indent=2, default=str)

# ---------------------------------------------------------------- export real sample PNGs
raw_test = FashionMNIST(root="./fmnist_data", train=False, download=True)  # no transform, raw PIL
picked = {}
for idx in range(len(raw_test)):
    _, label = raw_test[idx]
    if label not in picked:
        picked[label] = idx
    if len(picked) >= 6:
        break

safe_names = {0: "tshirt", 1: "trouser", 2: "pullover", 3: "dress", 4: "coat",
              5: "sandal", 6: "shirt", 7: "sneaker", 8: "bag", 9: "ankleboot"}
for i, (label, idx) in enumerate(sorted(picked.items())):
    img, _ = raw_test[idx]  # PIL Image, 28x28 grayscale
    fname = f"data/sample_images/{i:02d}_{safe_names[label]}.png"
    img.save(fname)
    print("saved", fname)

print("\nDone. See evaluation/part2_report.json for the full metrics.")
