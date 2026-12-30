"""Shared logic for training and the app."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = ["healthy", "leaf_spot", "rust"]
LABELS = {"healthy": "Healthy", "leaf_spot": "Leaf spot", "rust": "Rust"}
SIZE = 224
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def label_for(folder):
    """Map a dataset folder name to one of our classes, or None."""
    name = " ".join(folder.lower().replace("_", " ").replace("-", " ").split())
    if "healthy" in name:
        return "healthy"
    if "rust" in name:
        return "rust"
    if "leaf spot" in name or "leafspot" in name or "tikka" in name:
        return "leaf_spot"
    return None


def find_images(root):
    """Return (path, label) for every image under root. The nearest matching parent folder wins."""
    root = Path(root)
    found = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        parents = path.relative_to(root).parts[:-1]
        label = next((label_for(p) for p in reversed(parents) if label_for(p)), None)
        found.append((path, label))
    return found


def load_image(source):
    image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    return np.asarray(image.resize((SIZE, SIZE)), dtype=np.uint8)


def fingerprint(pixels):
    """Same value for an image and its flipped or 90-degree-rotated copies (usually)."""
    grey = Image.fromarray(pixels).convert("L")
    variants = [np.rot90(np.asarray(grey), k) for k in range(4)]
    variants += [np.fliplr(v) for v in variants]
    hashes = []
    for v in variants:
        small = np.asarray(Image.fromarray(np.ascontiguousarray(v)).resize((9, 8)), dtype=np.int16)
        hashes.append(np.packbits(small[:, 1:] > small[:, :-1]).tobytes())
    return hashlib.md5(min(hashes)).hexdigest()


def decide(probabilities, threshold):
    """Return (class or None, score). None means 'not sure'."""
    best = int(np.argmax(probabilities))
    score = float(probabilities[best])
    return (CLASSES[best] if score >= threshold else None), score


def load_config(folder):
    return json.loads((Path(folder) / "config.json").read_text())
