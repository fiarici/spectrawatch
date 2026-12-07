"""data/splits.csv'deki tüm örneklerin spektrogramını bir kez hesaplayıp önbelleğe alır.

Çıktılar (data/cache/):
  spectrograms.npy   (N, 256, 256) float32, splits.csv satır sırasıyla
  spectrograms.json  önbelleği üreten spektrogram ayarları + örnek adları

Ayarlar (config/spectrogram.json) değişirse eğitim script'i önbelleğin eskidiğini
fark edip uyarır; bu script'i tekrar çalıştırmak gerekir.
"""
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from spectrawatch.dsp import load_config, spectrogram
from spectrawatch.io import load_iq

SPLITS = Path("data/splits.csv")
RAW = Path("data/raw")
CACHE = Path("data/cache")


def main():
    cfg = load_config()
    with SPLITS.open(encoding="utf-8") as f:
        names = [r["name"] for r in csv.DictReader(f)]

    CACHE.mkdir(parents=True, exist_ok=True)
    first = spectrogram(load_iq(RAW / names[0])[0], cfg)
    out = np.lib.format.open_memmap(CACHE / "spectrograms.npy", mode="w+",
                                    dtype=np.float32, shape=(len(names), *first.shape))
    for i, name in enumerate(names):
        z, _ = load_iq(RAW / name)
        out[i] = spectrogram(z, cfg)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(names)}")
    out.flush()
    del out

    meta = {"config": asdict(cfg), "names": names}
    (CACHE / "spectrograms.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"Kaydedildi: {CACHE / 'spectrograms.npy'}  ({len(names)} x {first.shape})")


if __name__ == "__main__":
    main()
