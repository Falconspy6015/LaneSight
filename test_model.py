import torch
from models.unet import get_model

model = get_model()

x = torch.randn(1, 3, 256, 512)

y = model(x)

print(y.shape)
