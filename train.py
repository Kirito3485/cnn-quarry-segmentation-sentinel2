import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from prepare_dataset import pairs, read_tile
from model import UNet


class QuarryDataset(torch.utils.data.Dataset):
    def __init__(self, folder):
        self.files = pairs(folder)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image, mask = read_tile(self.files[index])
        return torch.from_numpy(image).float() / 10000, torch.from_numpy(mask).float()[None]


def dice_loss(preds, targets):
    preds = torch.sigmoid(preds)
    smooth = 1e-06
    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum()
    dice = (2 * intersection + smooth) / (union + smooth)
    return 1 - dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="One batch without saving")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs, batch-size and lr must be positive")
    if args.output.exists() and not args.smoke:
        parser.error("Output already exists")
    dataset = QuarryDataset(args.dataset)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    num_epochs = args.epochs
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            preds = model(images)
            loss = bce(preds, masks) + dice_loss(preds, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if args.smoke:
                print(f"One step, Loss: {loss.item():.4f}")
                return
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        torch.save(model.state_dict(), file)


if __name__ == "__main__":
    main()
