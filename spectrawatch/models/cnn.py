"""İşlemcide eğitilebilecek küçük bir CNN.

Girdi: (B, 1, F, T) normalize spektrogram (dsp.spectrogram çıktısı).
Global average pooling sayesinde T (zaman uzunluğu) sabit olmak zorunda değil;
ileride farklı pencere boylarıyla deney yapılabilir.

Boyut akışı (256 x 256 girdi için):
  stem : conv 5x5 adım 2 -> 128x128, maxpool -> 64x64      (erken küçültme: hız)
  blok1: 16 -> 32 kanal, 64x64 -> 32x32
  blok2: 32 -> 64 kanal, 32x32 -> 16x16
  blok3: 64 -> 64 kanal, 16x16 -> 8x8
  head : global average pooling -> dropout -> 7 sınıf
"""
import torch
from torch import nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, n_classes=7, width=16, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.features = nn.Sequential(
            conv_block(width, 2 * width),
            conv_block(2 * width, 4 * width),
            conv_block(4 * width, 4 * width),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(4 * width, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(self.stem(x)))

    def embed(self, x):
        """Sınıflandırıcıdan önceki gömme vektörü (ileride open-set için)."""
        return self.head[:3](self.features(self.stem(x)))


def count_params(model):
    return sum(p.numel() for p in model.parameters())
