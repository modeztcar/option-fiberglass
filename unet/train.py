"""Train the U-Net on labels/<name>.png + photos/<name>.jpg.

Usage: python unet/train.py [--val 08] [--steps 1500] [--out unet/fiber_unet.pt]

Pixels with value 255 (not labelled) do not count in the loss, so partly
labelled photos are fine. Photos given with --val are held out and only
scored: IoU per class over labelled pixels.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "unet"))
from detect_fiber import load  # noqa: E402
from model import CLASSES, IGNORE, UNet, device, predict_probs, to_tensor  # noqa: E402

CROP = 256


def load_set(names: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    data = []
    for n in names:
        img = load(ROOT / "photos" / f"{n}.jpg")
        mask = cv2.imread(str(ROOT / "labels" / f"{n}.png"), cv2.IMREAD_GRAYSCALE)
        if mask.shape != img.shape[:2]:
            sys.exit(f"labels/{n}.png is {mask.shape[::-1]}, photo is {img.shape[1::-1]}")
        data.append((img, mask))
    return data


def sample(data, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    img, mask = data[rng.integers(len(data))]
    h, w = mask.shape
    lines = np.argwhere((mask == 1) | (mask == 2))
    if len(lines) and rng.random() < 0.6:  # lines are rare: centre most crops on one
        cy, cx = lines[rng.integers(len(lines))]
        y = int(np.clip(cy - CROP // 2, 0, h - CROP))
        x = int(np.clip(cx - CROP // 2, 0, w - CROP))
    else:
        y, x = rng.integers(h - CROP + 1), rng.integers(w - CROP + 1)
    im = img[y:y + CROP, x:x + CROP].astype(np.float32)
    m = mask[y:y + CROP, x:x + CROP]
    if rng.random() < 0.5:
        im, m = im[:, ::-1], m[:, ::-1]
    im = im * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)  # light and exposure
    return np.clip(im, 0, 255).astype(np.uint8), m.copy()


def iou(model, data, dev) -> list[float]:
    inter, union = np.zeros(CLASSES), np.zeros(CLASSES)
    for img, mask in data:
        pred = predict_probs(model, img, dev).argmax(0)
        known = mask != IGNORE
        for c in range(CLASSES):
            p, t = (pred == c) & known, (mask == c) & known
            inter[c] += (p & t).sum()
            union[c] += (p | t).sum()
    return [float(i / u) if u else float("nan") for i, u in zip(inter, union)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="*", default=["08"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "unet" / "fiber_unet.pt"))
    args = ap.parse_args()

    names = sorted(p.stem for p in (ROOT / "labels").glob("*.png"))
    train_names = [n for n in names if n not in args.val]
    val_names = [n for n in names if n in args.val]
    print(f"train: {train_names}  val: {val_names}")
    train, val = load_set(train_names), load_set(val_names)

    # class weights from the labelled pixels: rare classes count more
    counts = np.array([sum((m == c).sum() for _, m in train) for c in range(CLASSES)], np.float64)
    weights = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1)) ** 0.5, 0)
    weights = weights / weights[0]
    print("labelled px per class:", counts.astype(int).tolist(), "weights:", weights.round(1).tolist())

    dev = device()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = UNet(args.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=dev),
                                        ignore_index=IGNORE)
    for step in range(1, args.steps + 1):
        model.train()
        batch = [sample(train, rng) for _ in range(args.batch)]
        x = torch.stack([to_tensor(b[0]) for b in batch]).to(dev)
        y = torch.from_numpy(np.stack([b[1] for b in batch])).long().to(dev)
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            msg = f"step {step}: loss {loss.item():.3f}"
            if val:
                msg += "  val IoU bg/fiber/power: " + " / ".join(f"{v:.2f}" for v in iou(model, val, dev))
            print(msg, flush=True)

    torch.save({"base": args.base, "state": model.state_dict(), "train": train_names, "val": val_names,
                "trained": (counts > 0).tolist()}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
