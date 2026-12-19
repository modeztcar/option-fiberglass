"""Draft labels for U-Net from the rule-based detector, only where it is reliable.

Usage: python labels/seed_labels.py photos/*.jpg  -> labels/<name>.png

Mask values (same size as detect_fiber.load() output, longer side 1200 px):
  0 background, 1 fiber, 2 power line, 255 not labelled (ignored in training).

The detector is trusted only on open sky: a smooth area connected to the top
edge of the frame with few ridges around. There the bright thin lines become
fiber and pixels far from any line become background. Trees, snow, poles and
power lines stay 255: label them in tools/label.html. A draft never
overwrites an existing mask unless --force is given.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import sato
from skimage.morphology import remove_small_objects, skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from detect_fiber import load  # noqa: E402

IGNORE = 255


def sky_mask(img: np.ndarray, clutter: np.ndarray) -> np.ndarray:
    h = img.shape[0]
    bg = cv2.cvtColor(cv2.medianBlur(img, 21), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    mu = cv2.blur(bg, (25, 25))
    sd = np.sqrt(np.maximum(cv2.blur(bg * bg, (25, 25)) - mu * mu, 0))
    cand = ((sd < 0.035) & (clutter < 0.15)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    _, lab = cv2.connectedComponents(cand)
    top = np.setdiff1d(np.unique(lab[: h // 20]), [0])
    sky = np.isin(lab, top).astype(np.uint8)
    return cv2.erode(sky, np.ones((15, 15), np.uint8)) > 0


def seed(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray).astype(np.float32) / 255
    bright = sato(g, sigmas=(1, 2), black_ridges=False)
    dark = sato(g, sigmas=(1, 2), black_ridges=True)
    bm = bright > np.percentile(bright, 92)
    any_line = bm | (dark > np.percentile(dark, 92))
    clutter = cv2.blur(bm.astype(np.float32), (41, 41))
    sky = sky_mask(img, clutter)

    fiber = skeletonize(remove_small_objects(bm & sky, max_size=59))
    fiber = cv2.dilate(fiber.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    far = cv2.dilate(any_line.astype(np.uint8), np.ones((13, 13), np.uint8)) == 0

    mask = np.full(gray.shape, IGNORE, np.uint8)
    mask[sky & far] = 0
    mask[fiber] = 1
    return mask


if __name__ == "__main__":
    force = "--force" in sys.argv
    out_dir = Path(__file__).resolve().parent
    for p in (Path(a) for a in sys.argv[1:] if a != "--force"):
        out = out_dir / f"{p.stem}.png"
        if out.exists() and not force:
            print(f"{out.name}: exists, skipped")
            continue
        m = seed(load(p))
        cv2.imwrite(str(out), m)
        n = m.size / 100
        print(f"{out.name}: fiber {(m == 1).sum() / n:.1f}%, background {(m == 0).sum() / n:.1f}%, "
              f"unlabelled {(m == IGNORE).sum() / n:.1f}%")
