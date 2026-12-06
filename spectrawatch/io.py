"""Noisy Drone RF v2 veri setini okuma yardımcıları."""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

FS = 14e6                # örnekleme hızı (Hz)
N_SAMPLES = 2 ** 20      # bir örnekteki karmaşık değer sayısı
# class_stats.csv ile doğrulandı (alfabetik sıra)
CLASS_NAMES = ["DJI", "FutabaT14", "FutabaT7", "Graupner", "Noise", "Taranis", "Turnigy"]
NOISE_CLASS = 4

_PATTERN = re.compile(r"IQdata_sample(\d+)_target(\d+)_snr(-?\d+)\.pt$")


@dataclass(frozen=True)
class SampleInfo:
    sample: int
    target: int
    snr: int

    @property
    def class_name(self) -> str:
        return CLASS_NAMES[self.target]


def parse_filename(name: str) -> SampleInfo:
    """Dosya adından örnek no, sınıf ve SNR'ı çıkarır. Dosyayı açmaz."""
    m = _PATTERN.search(name)
    if m is None:
        raise ValueError(f"Tanınmayan dosya adı: {name}")
    return SampleInfo(*map(int, m.groups()))


def load_iq(path) -> tuple[np.ndarray, SampleInfo]:
    """.pt dosyasını okur: (karmaşık IQ dizisi, SampleInfo) döndürür."""
    path = Path(path)
    info = parse_filename(path.name)
    d = torch.load(path, weights_only=True)
    x = d["x_iq"].numpy()

    if x.shape != (2, N_SAMPLES):
        raise ValueError(f"{path.name}: beklenmeyen boyut {x.shape}")
    if int(d["y"]) != info.target or int(d["snr"]) != info.snr:
        raise ValueError(f"{path.name}: dosya adı ile içerik uyuşmuyor")

    return (x[0] + 1j * x[1]).astype(np.complex64), info
