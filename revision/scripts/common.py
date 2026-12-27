"""Shared helpers for the revision analyses: paths, image cache, models, and calibration bins.

Evaluation preprocessing is the same as in train_benchmark.py:
Resize((s, s)), CenterCrop(s), ToTensor, ImageNet normalization, with s = 224
(ResNet-50, EfficientNet-B4, ConvNeXt-Tiny) or 384 (ViT-B/16).
Resized uint8 images are cached on disk.
"""

from __future__ import annotations
import hashlib, os, re, time, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))


def config_path(key):
    p = Path(os.path.expanduser(CFG[key]))
    return p if p.is_absolute() else (ROOT / p).resolve()


DATA, OOD_DIR, CKPT = config_path("data"), config_path("ood"), config_path("checkpoints")
OUT, IMG_CACHE = config_path("out"), config_path("image_cache")
MANIFESTS = ROOT.parent / "manifests"
CLASSES = [
    "Eucalyptus_camaldulensis",
    "Eucalyptus_cladocalyx",
    "Eucalyptus_deglupta",
    "Eucalyptus_diversicolor",
    "Eucalyptus_grandis",
    "Eucalyptus_microcorys",
    "Eucalyptus_saligna",
    "Syzygium_hemisphericum",
]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODELS = {  # key: (checkpoint prefix, input size)
    "resnet50": ("ResNet50", 224),
    "efficientnet_b4": ("EfficientNetB4", 224),
    "convnext_tiny": ("ConvNeXtTiny", 224),
    "vit_b16": ("ViTB16", 384),
}
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
NFC = lambda s: unicodedata.normalize("NFC", s)


def filename_group(stem: str) -> str:
    """Coarser filename rule used to group images for Split B."""
    s = re.sub(r"\s*\(\d+\)$", "", stem.strip()).rstrip(". _-")
    if re.match(r"^A\d{3}\s+-\s+", s):
        return re.match(r"^(A\d{3})", s).group(1)
    if re.fullmatch(r"\d{5,}", s):
        return s[:4]
    m = re.match(r"^(.*?\.\d{4})\.\d+$", s)
    if m and not re.match(r"^\d{4}\.", s):
        return m.group(1)
    return s


def load_split_a() -> pd.DataFrame:
    """Split A manifest with columns cls, fn, split, folder (parsed specimen folder)."""
    a = pd.read_csv(MANIFESTS / "split_A_reference.csv")
    return pd.DataFrame(
        dict(
            cls=a.class_name.str.replace(" ", "_"),
            fn=a.relative_path.map(lambda s: NFC(os.path.basename(s))),
            split=a.split,
            folder=a.group_id.str.split("::").str[-1],
        )
    )


def list_split(split: str) -> list[tuple[Path, int]]:
    """(path, label) for train/val/test (label = class index) or 'ood' (label = -1).
    Order: classes in CLASSES order, files sorted — same as torchvision ImageFolder."""
    if split == "ood":
        return [(p, -1) for p in sorted(OOD_DIR.rglob("*")) if p.suffix.lower() in IMG_EXT]
    items = []
    for ci, c in enumerate(CLASSES):
        d = DATA / split / c
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                items.append((p, ci))
    return items


def _key(path: Path) -> str:
    base = next((d for d in (DATA, OOD_DIR) if d in path.parents), path.parent)
    return hashlib.sha1(NFC(f"{base.name}/{path.relative_to(base)}").encode()).hexdigest()


def cache_file(path: Path, size: int) -> Path:
    return IMG_CACHE / str(size) / f"{_key(path)}.npy"


def build_image_cache(items, sizes=(224, 384), budget_s=150) -> tuple[int, int]:
    """Decode each image once and store Resize((s,s)) uint8 arrays. Resumable."""
    t0, done, todo = time.time(), 0, 0
    for s in sizes:
        (IMG_CACHE / str(s)).mkdir(parents=True, exist_ok=True)
    for path, _ in items:
        need = [s for s in sizes if not cache_file(path, s).exists()]
        if not need:
            done += 1
            continue
        if time.time() - t0 > budget_s:
            todo += 1
            continue
        with Image.open(path) as im:
            im = im.convert("RGB")
            for s in need:
                # torchvision Resize((s,s)) on PIL == PIL bilinear resize with antialias
                arr = np.asarray(im.resize((s, s), Image.BILINEAR), dtype=np.uint8)
                np.save(cache_file(path, s), arr)
        done += 1
    return done, todo


def load_batch(paths, size: int):
    import torch

    x = np.stack([np.load(cache_file(p, size)) for p in paths]).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def build_model(key: str):
    """Architecture only (no pretrained download); weights come from the checkpoint."""
    import torch.nn as nn

    if key == "resnet50":
        from torchvision.models import resnet50

        m = resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 8)
        head = m.fc
    elif key == "convnext_tiny":
        from torchvision.models import convnext_tiny

        m = convnext_tiny(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 8)
        head = m.classifier[2]
    elif key == "efficientnet_b4":
        import timm

        m = timm.create_model("efficientnet_b4", pretrained=False, num_classes=8)
        head = m.get_classifier()
    elif key == "vit_b16":
        import timm

        m = timm.create_model("vit_base_patch16_384", pretrained=False, num_classes=8, img_size=384)
        head = m.get_classifier()
    else:
        raise KeyError(key)
    return m, head


def load_model(key: str, seed: int):
    import torch

    m, head = build_model(key)
    ck = torch.load(CKPT / f"{MODELS[key][0]}_seed{seed}_best.pth", map_location="cpu", weights_only=False)
    state = ck["model_state"] if "model_state" in ck else ck
    m.load_state_dict(state, strict=True)
    meta = {k: ck.get(k) for k in ("epoch", "best_f1") if isinstance(ck, dict)}
    del ck, state
    m.eval()
    return m, head, meta


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece_bins(conf, correct, n_bins=15):
    """Equal-width confidence bins, as in scripts/evaluate_calibration_ood.py."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows, ece, mce = [], 0.0, 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        n = int(mask.sum())
        acc = float(correct[mask].mean()) if n else 0.0
        cf = float(conf[mask].mean()) if n else 0.0
        gap = abs(acc - cf) if n else 0.0
        ece += n / len(conf) * gap
        mce = max(mce, gap)
        rows.append(dict(bin=i, lo=lo, hi=hi, n=n, accuracy=acc, confidence=cf, gap=gap))
    return ece, mce, rows
