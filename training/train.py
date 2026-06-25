import os
import torch
import torch.nn as nn
import sys
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import segmentation_models_pytorch as smp


sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from dataset.dataset import LaneDataset
from models.unet import get_model


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
EPOCHS = 10
LR = 1e-4


def train():

    dataset = LaneDataset(
        "training/image_2",
        "training/gt_image_2"
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    model = get_model().to(DEVICE)

    dice_loss = smp.losses.DiceLoss(mode="binary")
    bce_loss = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    best_loss = float("inf")

    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0

        pbar = tqdm(train_loader)

        for images, masks in pbar:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = (
                dice_loss(outputs, masks)
                + bce_loss(outputs, masks)
            )

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            pbar.set_description(
                f"Epoch {epoch+1}/{EPOCHS}"
            )

            pbar.set_postfix(
                loss=loss.item()
            )

        train_loss = running_loss / len(train_loader)

        model.eval()

        val_loss = 0

        with torch.no_grad():

            for images, masks in val_loader:

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                outputs = model(images)

                loss = (
                    dice_loss(outputs, masks)
                    + bce_loss(outputs, masks)
                )

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Train Loss: {train_loss:.4f} | Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_loss:

            best_loss = val_loss

            torch.save(
                model.state_dict(),
                "checkpoints/best_model.pth"
            )

            print("✓ Model Saved")


if __name__ == "__main__":
    train()
