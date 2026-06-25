"""
Real-time inference pipeline.

Steps:
1. Load model
2. Preprocess image
3. Predict lane mask
4. Overlay predictions
"""

import os
import cv2
import torch
import sys

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)


import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

from models.unet import get_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

transform = A.Compose([
    A.Resize(256, 512),
    A.Normalize(
        mean=(0.485,0.456,0.406),
        std=(0.229,0.224,0.225)
    ),
    ToTensorV2()
])

model = get_model().to(DEVICE)

model.load_state_dict(
    torch.load(
        "checkpoints/best_model.pth",
        map_location=DEVICE
    )
)

model.eval()

os.makedirs("results", exist_ok=True)

image_dir = "testing/image_2"

for file in sorted(os.listdir(image_dir))[:10]:

    image = cv2.imread(os.path.join(image_dir,file))

    rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

    transformed = transform(image=rgb)

    x = transformed["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        pred = model(x)

        pred = torch.sigmoid(pred)

        pred = (pred>0.5).float()

    mask = pred.squeeze().cpu().numpy()*255

    mask = mask.astype(np.uint8)

    mask = cv2.resize(
        mask,
        (image.shape[1],image.shape[0])
    )

    overlay = image.copy()

    overlay[mask>127]=(0,255,0)

    cv2.imwrite(
        f"results/{file[:-4]}_mask.png",
        mask
    )

    cv2.imwrite(
        f"results/{file[:-4]}_overlay.png",
        overlay
    )

print("Inference Complete.")
