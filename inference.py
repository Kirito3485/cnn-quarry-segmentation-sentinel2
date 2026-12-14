import argparse
from pathlib import Path

import numpy as np
import rasterio
from prepare_dataset import windows
import torch

from model import UNet


@torch.inference_mode()
def predict(src, model, threshold):
    result = np.zeros(src.shape, dtype=np.uint8)
    for w in windows(src):
        image = src.read(window=w).astype(np.float32) / 10000.0
        if not np.isfinite(image).all():
            raise ValueError("Снимок содержит NaN или Inf")
        logits = model(torch.from_numpy(image)[None])
        result[w.toslices()] = (logits.sigmoid()[0, 0] > threshold).numpy()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1")
    if args.output.exists():
        parser.error("Output already exists")
    model = UNet()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    with rasterio.open(args.image) as src:
        if not src.crs or not src.crs.is_projected or src.crs.linear_units != "metre":
            parser.error("Нужна проекция с единицами в метрах")
        if not np.isclose(abs(src.transform.determinant), 100):
            parser.error("Нужна площадь пикселя 100 м²")
        mask = predict(src, model, args.threshold)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(args.output, "w", driver="GTiff", height=src.height,
                           width=src.width, count=1, dtype="uint8", nodata=0,
                           crs=src.crs, transform=src.transform) as dst:
            dst.write(mask, 1)
    print(f"Площадь класса 1: {int(mask.sum()) / 100:.2f} га")


if __name__ == "__main__":
    main()
