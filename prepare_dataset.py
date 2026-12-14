"""Нарезка уже совмещённых снимка и растровой разметки."""
import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

SIZE = 256


def windows(src):
    if not src.crs or src.count != 4 or min(src.shape) < SIZE:
        raise ValueError("Нужны CRS и четыре полосы размером не менее 256×256")
    if src.width % SIZE or src.height % SIZE:
        print("Неполные окна справа и снизу пропущены")
    for y in range(0, src.height - SIZE + 1, SIZE):
        for x in range(0, src.width - SIZE + 1, SIZE):
            yield Window(x, y, SIZE, SIZE)


def check_grid(src, labels):
    if (not src.crs or src.crs != labels.crs or src.transform != labels.transform
            or src.shape != labels.shape or src.count != 4 or labels.count != 1):
        raise ValueError(f"Проверьте полосы, размеры, CRS и сетку: {labels.name}")


def read_pair(src, labels, window=None):
    image = src.read(window=window)
    mask = labels.read(1, window=window)
    if not np.isfinite(image).all() or not np.isin(mask, [0, 1]).all():
        raise ValueError(f"Нужны конечные значения снимка и маска 0/1: {labels.name}")
    return image, mask.astype("uint8")


def pairs(folder):
    images, masks = folder / "images", folder / "masks"
    names = sorted(p.name for p in images.glob("*.tif") if p.is_file())
    if not names or set(names) != {p.name for p in masks.glob("*.tif") if p.is_file()}:
        raise ValueError("Нужны одинаковые непустые списки .tif в images и masks")
    return [(images / n, masks / n) for n in names]


def read_tile(pair):
    with rasterio.open(pair[0]) as src, rasterio.open(pair[1]) as labels:
        check_grid(src, labels)
        if src.shape != (SIZE, SIZE):
            raise ValueError(f"Ожидался тайл 256×256: {src.name}")
        return read_pair(src, labels)


def prepare(image, mask, folder):
    with rasterio.open(image) as src, rasterio.open(mask) as labels:
        check_grid(src, labels)
        folder.mkdir(parents=True, exist_ok=False)
        for sub in ("images", "masks"):
            (folder / sub).mkdir()
        for w in windows(src):
            img, target = read_pair(src, labels, w)
            name = f"tile_{w.row_off}_{w.col_off}.tif"
            for sub, data in (("images", img), ("masks", target[None])):
                with rasterio.open(folder / sub / name, "w", driver="GTiff",
                                   height=SIZE, width=SIZE, count=len(data),
                                   transform=src.window_transform(w), crs=src.crs,
                                   dtype=data.dtype) as dst:
                    dst.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--mask", type=Path)
    args = parser.parse_args()
    if bool(args.image) != bool(args.mask):
        parser.error("Укажите --image и --mask вместе")
    if args.image:
        prepare(args.image, args.mask, args.folder)
    files = pairs(args.folder)
    for pair in files:
        read_tile(pair)
    print(f"Проверено пар: {len(files)}")
