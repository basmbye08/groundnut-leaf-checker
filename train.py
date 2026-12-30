"""Train on one region's images, then test on another region's images.

python train.py --train data/karnataka --external data/west_bengal --out artifacts
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from leaf import CLASSES, SIZE, decide, find_images, fingerprint, load_image

SEED = 42


def load_dataset(root, name, limit):
    """Load mapped images, dropping unreadable files. Prints what was used and skipped."""
    items = find_images(root)
    skipped = Counter(p.parent.name for p, label in items if label is None)
    items = [(p, label) for p, label in items if label]
    if limit:  # quick trial run: keep up to `limit` images per class
        rng = np.random.default_rng(SEED)
        items = [items[i] for i in rng.permutation(len(items))]
        seen = Counter()
        items = [(p, l) for p, l in items if (seen.update([l]) or seen[l] <= limit)]
    pixels, labels, groups, paths, bad = [], [], [], [], 0
    for path, label in items:
        try:
            image = load_image(path)
        except Exception:
            bad += 1
            continue
        pixels.append(image)
        labels.append(CLASSES.index(label))
        groups.append(fingerprint(image))
        paths.append(str(path))
    print(f"\n{name}: folders used -> class")
    for (folder, label), n in sorted(Counter((Path(p).parent.name, CLASSES[l]) for p, l in zip(paths, labels)).items()):
        print(f"  {folder} -> {label}: {n}")
    print(f"  folders skipped: {dict(skipped)}; unreadable files: {bad}")
    if not pixels:
        raise SystemExit(f"No usable images in {root}. Check the folder names.")
    return np.stack(pixels), np.array(labels), np.array(groups), paths


def split(y, groups):
    """About 70/15/15, keeping copies of the same picture in one part."""
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    parts = [test for _, test in folds.split(y, y, groups)]
    return np.concatenate(parts[2:]), parts[0], parts[1]


def colour_features(x):
    return np.stack([np.concatenate([np.histogram(img[..., c], bins=16, range=(0, 256))[0] for c in range(3)])
                     for img in x]) / (SIZE * SIZE)


def build_model(weights):
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.25),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ], name="augment")
    base = tf.keras.applications.MobileNetV3Small(
        input_shape=(SIZE, SIZE, 3), include_top=False, pooling="avg", weights=weights)
    base.trainable = False
    inputs = tf.keras.Input((SIZE, SIZE, 3))
    h = base(augment(inputs), training=False)  # keeps batch-norm statistics frozen
    h = tf.keras.layers.Dropout(0.3)(h)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(h)
    return tf.keras.Model(inputs, outputs), base


def pick_threshold(probs, y, target=0.95):
    """Lowest score cut-off at which answered validation images reach the target accuracy."""
    for t in np.arange(0.60, 0.96, 0.01):
        keep = probs.max(1) >= t
        if keep.any() and (probs[keep].argmax(1) == y[keep]).mean() >= target:
            return round(float(t), 2)
    return 0.95


def evaluate(name, probs, y, paths, threshold, out):
    pred = probs.argmax(1)
    present = sorted(set(y))
    answered = np.array([decide(p, threshold)[0] is not None for p in probs])
    result = {
        "images": int(len(y)),
        "classes_present": [CLASSES[i] for i in present],
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "share_answered": float(answered.mean()),
        "accuracy_when_answered": float((pred[answered] == y[answered]).mean()) if answered.any() else None,
        "report": classification_report(y, pred, labels=range(len(CLASSES)), target_names=CLASSES,
                                        output_dict=True, zero_division=0),
    }
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=range(len(CLASSES)), display_labels=CLASSES)
    plt.title(name)
    plt.savefig(out / f"confusion_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()
    wrong = sorted(np.flatnonzero(pred != y), key=lambda i: -probs[i].max())[:12]
    if wrong:
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        for ax in axes.flat:
            ax.axis("off")
        for ax, i in zip(axes.flat, wrong):
            ax.imshow(load_image(paths[i]))
            ax.set_title(f"true {CLASSES[y[i]]}\nsaid {CLASSES[pred[i]]} {probs[i].max():.0%}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"mistakes_{name}.png", dpi=120)
        plt.close(fig)
    print(f"{name}: accuracy {result['accuracy']:.3f}, macro F1 {result['macro_f1']:.3f}, "
          f"answered {result['share_answered']:.0%}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--external", required=True)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--fine-tune-epochs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="images per class, for a quick trial")
    ap.add_argument("--weights", default="imagenet", help="'none' only for offline code tests")
    args = ap.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    x, y, groups, paths = load_dataset(args.train, "training region", args.limit)
    ex, ey, egroups, epaths = load_dataset(args.external, "external region", args.limit)
    if set(y) != set(range(len(CLASSES))):
        raise SystemExit("The training data must contain all three classes.")
    shared = set(egroups) & set(groups)
    keep = np.array([g not in shared for g in egroups])
    print(f"External images removed as copies of training images: {(~keep).sum()}")
    ex, ey, epaths = ex[keep], ey[keep], [p for p, k in zip(epaths, keep) if k]

    train, val, test = split(y, groups)
    print(f"train {len(train)}, validation {len(val)}, test {len(test)}, external {len(ey)}")

    baseline = LogisticRegression(max_iter=2000).fit(colour_features(x[train]), y[train])
    baselines = {
        "majority_class_test_accuracy": float((y[test] == np.bincount(y[train]).argmax()).mean()),
        "colour_histogram_test_accuracy": float(baseline.score(colour_features(x[test]), y[test])),
        "colour_histogram_external_accuracy": float(baseline.score(colour_features(ex), ey)),
    }

    counts = np.bincount(y[train], minlength=len(CLASSES))
    class_weight = {i: len(train) / (len(CLASSES) * n) for i, n in enumerate(counts)}
    model, base = build_model(None if args.weights == "none" else args.weights)

    def fit(rate, epochs):
        if epochs < 1:
            return
        model.compile(tf.keras.optimizers.Adam(rate), "sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(x[train], y[train], validation_data=(x[val], y[val]), epochs=epochs, batch_size=32,
                  class_weight=class_weight,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

    fit(1e-3, args.epochs)
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    fit(1e-5, args.fine_tune_epochs)

    threshold = pick_threshold(model.predict(x[val], verbose=0), y[val])
    metrics = {
        "threshold": threshold,
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "baselines": baselines,
        "same_region_test": evaluate("same_region", model.predict(x[test], verbose=0), y[test],
                                     [paths[i] for i in test], threshold, out),
        "external_region_test": evaluate("external_region", model.predict(ex, verbose=0), ey, epaths, threshold, out),
    }
    model.save(out / "model.keras")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps(
        {"classes": CLASSES, "threshold": threshold, "tensorflow": tf.__version__,
         "quick_trial": bool(args.limit)}, indent=2))
    (out / "requirements-app.txt").write_text(f"tensorflow=={tf.__version__}\nstreamlit\nnumpy\npillow\n")
    print("\nSaved to", out)


if __name__ == "__main__":
    main()
