"""Train and test the empty-shelf classifier.

Photos: 141 shop photos from Open Images (CC BY 2.0, credits in docs/photo_credits.csv).
Labels: eval/shelf_labels.json, regions marked by hand as "empty" or "stocked".
Method: MobileNetV3-small features (ImageNet weights, Apache-2.0) and a logistic
regression on top. Tested with 5-fold cross-validation split by photo, so no photo
is ever in both training and test.

    pip install torch timm scikit-learn onnx
    python scripts/train_shelf.py --photos data/shelf_photos
"""

import argparse
import json
import random
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SIZE, COPIES = 128, 4
# The three photos shown in the demo stay out of the shipped model, so the demo is a fair test.
DEMO = ["f0542d7d732c822d", "5ba94c778183f2b0", "0786a19df83d0375"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def photo(folder: Path, key: str) -> np.ndarray:
    path = folder / f"{key}.jpg"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation", "test"):
            try:
                url = f"https://open-images-dataset.s3.amazonaws.com/{split}/{key}.jpg"
                path.write_bytes(urllib.request.urlopen(url, timeout=30).read())
                break
            except urllib.error.HTTPError:
                path.unlink(missing_ok=True)
    return cv2.imread(str(path))


def cells(image, regions, rng):
    """Cut the labelled regions into roughly square patches of two sizes."""
    h, w = image.shape[:2]
    for label in ("empty", "stocked"):
        boxes = []
        for n, (lab, *r) in enumerate(regions):
            if lab != label:
                continue
            x0, y0, x1, y1 = int(r[0] * w), int(r[1] * h), int(r[2] * w), int(r[3] * h)
            bw, bh = x1 - x0, y1 - y0
            for s in (min(bw, bh, 110), min(bw, bh, 190)):
                if s < 30:
                    continue
                nx, ny = max(1, round(bw / s)), max(1, round(bh / s))
                boxes += [
                    (n, x0 + i * bw // nx, y0 + j * bh // ny, x0 + (i + 1) * bw // nx, y0 + (j + 1) * bh // ny)
                    for i in range(nx) for j in range(ny)
                ]
        boxes = list(dict.fromkeys(boxes))
        rng.shuffle(boxes)
        for n, a, b, c, d in boxes[:16]:
            yield image[b:d, a:c], int(label == "empty"), n


def camera_like(patch, rng, noise):
    """Make a sharp photo look like a small, noisy crop from a ceiling camera."""
    s = rng.choice([24, 32, 48, 64, 96])
    small = cv2.resize(patch, (s, s), interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    out = out * rng.uniform(0.6, 1.35) + rng.uniform(-20, 20) + noise.normal(0, 8, (1, 1, 3))
    out += noise.normal(0, 1, (SIZE, SIZE, 1)) * rng.uniform(0, 6)
    return np.clip(out, 0, 255).astype(np.uint8)


def edge_density(patches):
    """The simple alternative: a full shelf has many edges, an empty one few."""
    out = []
    for p in patches:
        g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
        out.append(-np.hypot(cv2.Sobel(g, 5, 1, 0), cv2.Sobel(g, 5, 0, 1)).mean())
    return np.array(out)


class ShelfNet(torch.nn.Module):
    """Patches in (RGB, 0-1), probability of "empty" out."""

    def __init__(self, backbone, scaler, model):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        w = model.coef_[0] / scaler.scale_
        self.head = torch.nn.Linear(len(w), 1)
        self.head.weight.data = torch.tensor(w[None], dtype=torch.float32)
        bias = model.intercept_[0] - float((w * scaler.mean_).sum())
        self.head.bias.data = torch.tensor([bias], dtype=torch.float32)

    def forward(self, patches):
        return self.head(self.backbone((patches - self.mean) / self.std)).sigmoid()[:, 0]


def fit(x, y):
    scaler = StandardScaler().fit(x)
    return scaler, LogisticRegression(C=1e-3, max_iter=1000, class_weight="balanced").fit(scaler.transform(x), y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--photos", type=Path, default=ROOT / "data/shelf_photos")
    ap.add_argument("--weights", help="local MobileNetV3-small checkpoint instead of a download")
    a = ap.parse_args()
    labels = json.loads((ROOT / "eval/shelf_labels.json").read_text())
    rng, noise = random.Random(0), np.random.default_rng(0)
    patches, y, photo_id, region = [], [], [], []
    for key, regions in labels.items():
        for p, lab, n in cells(photo(a.photos, key), regions, rng):
            patches.append(p)
            y.append(lab)
            photo_id.append(key)
            region.append(f"{key}/{n}")
    y, photo_id, region = np.array(y), np.array(photo_id), np.array(region)
    clean = [cv2.resize(p, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for p in patches]
    images = []
    for p, c in zip(patches, clean):
        images += [c, *(camera_like(p, rng, noise) for _ in range(COPIES - 1))]
    images = np.stack(images)

    net = timm.create_model("mobilenetv3_small_100", num_classes=0, pretrained=not a.weights)
    if a.weights:
        net.load_state_dict(torch.load(a.weights, weights_only=False), strict=False)
    net.eval()
    x = torch.from_numpy(images[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    with torch.inference_mode():
        f = torch.cat([net(x[i : i + 128]) for i in range(0, len(x), 128)]).numpy().reshape(len(y), COPIES, -1)

    p_clean, p_cam = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(f[:, 0], y, photo_id):
        scaler, model = fit(f[tr].reshape(-1, f.shape[-1]), np.repeat(y[tr], COPIES))
        p_clean[te] = model.predict_proba(scaler.transform(f[te, 0]))[:, 1]
        p_cam[te] = model.predict_proba(scaler.transform(f[te, 1]))[:, 1]

    def score(p, t):
        return {
            "auc": round(float(roc_auc_score(t, p)), 3),
            "empty_found": round(float((p[t == 1] > 0.5).mean()), 3),
            "stocked_called_empty": round(float((p[t == 0] > 0.5).mean()), 3),
        }

    names = np.unique(region)
    by_region = np.array([p_cam[region == r].mean() for r in names])
    truth = np.array([y[region == r][0] for r in names])
    edge = edge_density(clean)
    result = {
        "photos": len(labels), "patches": len(y), "empty_patches": int(y.sum()),
        "regions": len(names), "empty_regions": int(truth.sum()),
        "patch_sharp": score(p_clean, y), "patch_camera_quality": score(p_cam, y),
        "region_camera_quality": score(by_region, truth),
        "baseline_edge_density_auc": round(float(roc_auc_score(y, edge)), 3),
    }
    (ROOT / "results/shelf.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))

    keep = ~np.isin(photo_id, DEMO)
    final = ShelfNet(net, *fit(f[keep].reshape(-1, f.shape[-1]), np.repeat(y[keep], COPIES))).eval()
    torch.onnx.export(
        final, (torch.rand(2, 3, SIZE, SIZE),), str(ROOT / "shopfloor/models/shelf.onnx"),
        input_names=["patches"], output_names=["empty"], dynamic_axes={"patches": {0: "n"}, "empty": {0: "n"}},
        opset_version=17, dynamo=False,
    )


if __name__ == "__main__":
    main()
