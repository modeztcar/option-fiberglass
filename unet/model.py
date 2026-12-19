"""Small U-Net: 3 classes (0 background, 1 fiber, 2 power line)."""
import numpy as np
import torch
from torch import nn

CLASSES = 3
IGNORE = 255


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, base: int = 16):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 16]
        self.down = nn.ModuleList([block(3, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(ch[0], CLASSES, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 HxWx3 -> normalised 3xHxW float tensor."""
    rgb = img_bgr[..., ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - 0.5) / 0.25).transpose(2, 0, 1).copy())


@torch.no_grad()
def predict_probs(model: UNet, img_bgr: np.ndarray, dev: torch.device) -> np.ndarray:
    """Class probabilities CLASSES x H x W for a whole image (padded to a multiple of 16).

    A class that had no labelled pixels in training gets probability 0.
    """
    h, w = img_bgr.shape[:2]
    ph, pw = -h % 16, -w % 16
    x = to_tensor(np.pad(img_bgr, ((0, ph), (0, pw), (0, 0)), mode="reflect"))[None].to(dev)
    model.eval()
    logits = model(x)
    untrained = [c for c, ok in enumerate(getattr(model, "trained", [True] * CLASSES)) if not ok]
    logits[:, untrained] = -torch.inf
    return torch.softmax(logits, 1)[0, :, :h, :w].cpu().numpy()


def load_model(path: str, dev: torch.device) -> UNet:
    ckpt = torch.load(path, map_location=dev)
    model = UNet(ckpt["base"]).to(dev)
    model.load_state_dict(ckpt["state"])
    model.trained = ckpt.get("trained", [True] * CLASSES)
    return model
