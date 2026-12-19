"""Prototype: find thin bright lines (frost-covered fiber) in photos.

Usage: python detect_fiber.py photos/*.jpg  -> writes results/<name>_overlay.jpg
and prints a rough "fiber density" score per photo.

Idea: under rime/hoarfrost the fiber becomes a thin white line on a darker
background (sky, ground shadows). A ridge filter (Sato) picks out
line-shaped bright structures. Skeletonising the result gives an estimate
of total line length in pixels.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import sato
from skimage.morphology import remove_small_objects, skeletonize

MAX_SIDE = 1200  # resize for speed


def load(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def analyse(path: Path, out_dir: Path) -> dict:
    img = load(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # local contrast so that lines on bright sky and in shadow both stand out
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply((gray * 255).astype(np.uint8)).astype(np.float32) / 255.0

    ridges = sato(gray, sigmas=(1, 2), black_ridges=False)
    thr = np.percentile(ridges, 92)
    mask = ridges > thr
    mask = remove_small_objects(mask, max_size=59)

    skel = skeletonize(mask)
    # keep only elongated components: long lines, not snow texture blobs
    n, labels, stats, _ = cv2.connectedComponentsWithStats(skel.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(skel)
    for i in range(1, n):
        w, h, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        if max(w, h) >= 60 and area >= 60:
            keep[labels == i] = True

    length_px = int(keep.sum())
    density = length_px / (img.shape[0] * img.shape[1]) * 1000  # px of line per 1000 px²

    overlay = img.copy()
    thick = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8))
    overlay[thick > 0] = (0, 0, 255)
    side = np.hstack([img, overlay])
    out_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(out_dir / f"{path.stem}_overlay.jpg"), side, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"photo": path.name, "line_px": length_px, "density": round(density, 1)}


if __name__ == "__main__":
    out = Path("results")
    for p in sys.argv[1:]:
        r = analyse(Path(p), out)
        print(f"{r['photo']}: line length {r['line_px']} px, density {r['density']}")
