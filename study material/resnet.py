
import torch
import torch.nn as nn
from torchvision import models

# 1. Create both models
resnet18 = models.resnet18(weights=None)
resnet50 = models.resnet50(weights=None)

# 2. Create a random input image
# Batch size = 1, RGB channels = 3, Height = 224, Width = 224

x = torch.randn(1, 3, 224, 224)

# 3. Pass image through ResNet-18
resnet18.eval()

with torch.no_grad():
    output18 = resnet18(x)

print("ResNet-18 Output Shape:", output18.shape)

# 4. Pass image through ResNet-50
resnet50.eval()

with torch.no_grad():
    output50 = resnet50(x)

print("ResNet-50 Output Shape:", output50.shape)

# 5. Count parameters

params18 = sum(p.numel() for p in resnet18.parameters())
params50 = sum(p.numel() for p in resnet50.parameters())

print("\nResNet-18 Parameters:", params18)
print("ResNet-50 Parameters:", params50)

# 6. Verify residual block types

print("\nResNet-18 Block:", type(resnet18.layer1[0]).__name__)
print("ResNet-50 Block:", type(resnet50.layer1[0]).__name__)
