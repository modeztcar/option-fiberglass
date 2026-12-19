"""Run the trained U-Net on photos.

Usage: python unet/predict.py photos/*.jpg [--model unet/fiber_unet.pt]
  -> results/<name>_unet.jpg (red fiber, cyan power line) and a density per photo,
     measured the same way as detect_fiber.py: skeleton px per 1000 px².
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "unet"))
from detect_fiber import load  # noqa: E402
from model import device, load_model, predict_probs  # noqa: E402

DEFAULT_MODEL = ROOT / "unet" / "fiber_unet.pt"


def segment(model, img: np.ndarray, dev) -> tuple[np.ndarray, np.ndarray, dict]:
    cls = predict_probs(model, img, dev).argmax(0)
    fiber, power = skeletonize(cls == 1), skeletonize(cls == 2)
    stats = {"fiber_px": int(fiber.sum()), "density": round(fiber.sum() / fiber.size * 1000, 1),
             "power_px": int(power.sum())}
    return cls == 1, cls == 2, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    dev = device()
    model = load_model(args.model, dev)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    for p in map(Path, args.photos):
        img = load(p)
        fiber, power, s = segment(model, img, dev)
        ov = img.copy()
        ov[fiber] = (0, 0, 255)
        ov[power] = (255, 200, 0)
        cv2.imwrite(str(out / f"{p.stem}_unet.jpg"), np.hstack([img, ov]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{p.name}: fiber {s['fiber_px']} px, density {s['density']}, power line {s['power_px']} px")


if __name__ == "__main__":
    main()
