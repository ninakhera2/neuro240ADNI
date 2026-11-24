"""Small 3D CNN with a shared trunk and two heads: CDR-SB regression and CN/MCI/AD classification."""
import torch
from torch import nn


class ConvBlock(nn.Sequential):
    """Conv3d 3x3x3 -> InstanceNorm -> ReLU -> MaxPool 2 (halves each spatial dimension)."""

    def __init__(self, c_in, c_out):
        super().__init__(
            nn.Conv3d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(c_out, affine=True),   # stable with small batches, unlike BatchNorm
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
        )


class CNN3D(nn.Module):
    def __init__(self, in_channels=2, channels=(8, 16, 32, 64), dropout=0.5, n_classes=3):
        super().__init__()
        blocks, c = [], in_channels
        for c_out in channels:
            blocks.append(ConvBlock(c, c_out))
            c = c_out
        self.trunk = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool3d(1)            # global average pool -> one value per feature map
        self.drop = nn.Dropout(dropout)
        self.reg_head = nn.Linear(c, 1)                 # CDR-SB (standardized units)
        self.cls_head = nn.Linear(c, n_classes)         # CN / MCI / AD logits

    def forward(self, x):
        z = self.drop(self.pool(self.trunk(x)).flatten(1))
        return self.reg_head(z).squeeze(1), self.cls_head(z)


if __name__ == "__main__":
    # quick shape check: python -m src.models.cnn3d
    m = CNN3D()
    reg, cls = m(torch.zeros(2, 2, 61, 73, 61))
    print("reg", tuple(reg.shape), "cls", tuple(cls.shape),
          "params", sum(p.numel() for p in m.parameters()))
