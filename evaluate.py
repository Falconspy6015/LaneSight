import os
import cv2
import torch
import numpy as np
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2

from dataset.dataset import LaneDataset
from models.unet import get_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

transform = A.Compose([
    A.Resize(256,512),
    A.Normalize(
        mean=(0.485,0.456,0.406),
        std=(0.229,0.224,0.225)
    ),
    ToTensorV2()
])

dataset = LaneDataset(
    "training/image_2",
    "training/gt_image_2"
)

loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=1,
    shuffle=False
)

model = get_model().to(DEVICE)

model.load_state_dict(
    torch.load(
        "checkpoints/best_model.pth",
        map_location=DEVICE
    )
)

model.eval()

intersection = 0
union = 0

TP=0
FP=0
FN=0

with torch.no_grad():

    for image,mask in tqdm(loader):

        image=image.to(DEVICE)
        mask=mask.to(DEVICE)

        pred=model(image)

        pred=torch.sigmoid(pred)

        pred=(pred>0.5).float()

        intersection += torch.logical_and(
            pred,mask
        ).sum().item()

        union += torch.logical_or(
            pred,mask
        ).sum().item()

        TP += torch.logical_and(pred,mask).sum().item()

        FP += torch.logical_and(pred,1-mask).sum().item()

        FN += torch.logical_and(1-pred,mask).sum().item()

iou=intersection/(union+1e-6)

precision=TP/(TP+FP+1e-6)

recall=TP/(TP+FN+1e-6)

f1=2*precision*recall/(precision+recall+1e-6)

dice=(2*intersection)/(TP+TP+FP+FN+1e-6)

print()

print("========== LaneSight Evaluation ==========")
print(f"IoU       : {iou:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"Dice Score: {dice:.4f}")
