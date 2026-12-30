import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from leaf import decide, fingerprint, label_for


def test_folder_names():
    assert label_for("Early_Leaf_Spot") == label_for("late leaf spot") == "leaf_spot"
    assert label_for("early rust") == "rust"
    assert label_for("healthy leaves") == "healthy"
    assert label_for("Nutrition deficiency") is None


def test_not_sure():
    assert decide([0.1, 0.8, 0.1], 0.7) == ("leaf_spot", 0.8)
    assert decide([0.4, 0.35, 0.25], 0.7)[0] is None


def test_fingerprint_matches_flipped_and_rotated_copies():
    image = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    assert fingerprint(image) == fingerprint(np.ascontiguousarray(np.fliplr(image)))
    assert fingerprint(image) == fingerprint(np.ascontiguousarray(np.rot90(image)))
