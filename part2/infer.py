"""
Documented loading + single-image prediction function for the saved
Part 2 classifier. Part 3's classify_product_image tool imports predict()
from this module -- there is no separate/duplicate model.
"""
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

_backbone = None
_head = None
_class_names = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path="models/product_classifier.pt"):
    global _backbone, _head, _class_names
    ckpt = torch.load(path, map_location=_device)
    _class_names = ckpt["class_names"]

    backbone = models.resnet18(weights=None)
    num_features = backbone.fc.in_features
    backbone.fc = nn.Identity()
    backbone.load_state_dict(ckpt["backbone_state_dict"])
    backbone.to(_device).eval()

    head = nn.Linear(num_features, len(_class_names))
    head.load_state_dict(ckpt["head_state_dict"])
    head.to(_device).eval()

    _backbone, _head = backbone, head
    return _backbone, _head, _class_names


def predict(image_path: str) -> dict:
    """Loads a real PNG (e.g. from data/sample_images/), runs it through the
    saved backbone+head, and returns the predicted category + confidence."""
    if _backbone is None:
        load_model()
    img = Image.open(image_path).convert("L")  # ensure single-channel source
    x = _transform(img).unsqueeze(0).to(_device)
    with torch.no_grad():
        logits = _head(_backbone(x))
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax())
    return {
        "predicted_category": _class_names[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
    }


if __name__ == "__main__":
    import sys
    print(predict(sys.argv[1]))
