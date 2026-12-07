"""data/subset.csv'deki örnekler için rastgele ve blok bölmeleri üretir.

Çıktı: data/splits.csv
  Her satır bir örnek; random_0..random_{K-1} ve block_0..block_{K-1} sütunları
  o kattaki rolünü (train/val/test) verir. Aynı subset.csv ile her çalıştırmada
  aynı dosya üretilir.
"""
import csv
from pathlib import Path

import numpy as np

from spectrawatch.io import CLASS_NAMES
from spectrawatch.splits import ROLES, block_split, neighbor_exposure, random_split

MANIFEST = Path("data/subset.csv")
OUT = Path("data/splits.csv")


def main():
    with MANIFEST.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    targets = np.array([int(r["target"]) for r in rows])
    samples = np.array([int(r["sample"]) for r in rows])
    blocks = np.array([int(r["block"]) for r in rows])
    n_blocks = len(np.unique(blocks))
    per_block = np.sum((targets == targets[0]) & (blocks == blocks[0]))   # ör. 20

    columns, exposure = {}, {"random": [], "block": []}
    for k in range(n_blocks):
        columns[f"random_{k}"] = random_split(targets, k, n_val=per_block, n_test=per_block)
        columns[f"block_{k}"] = block_split(targets, blocks, k, n_blocks)
        for scheme in ("random", "block"):
            exposure[scheme].append(neighbor_exposure(targets, samples, columns[f"{scheme}_{k}"]))

    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "sample", "target", "snr", "block", *columns])
        for i, r in enumerate(rows):
            writer.writerow([r["name"], r["sample"], r["target"], r["snr"], r["block"],
                             *(columns[c][i] for c in columns)])
    print(f"{OUT} yazıldı: {len(rows)} örnek, {n_blocks} kat x 2 yöntem\n")

    roles0 = columns["block_0"]
    print("Kat başına sınıf başı örnek sayısı (block_0):")
    for t, name in enumerate(CLASS_NAMES):
        counts = [int(np.sum((targets == t) & (roles0 == role))) for role in ROLES]
        print(f"  {name:10} train {counts[0]:3}  val {counts[1]:3}  test {counts[2]:3}")

    print("\nKomşu maruziyeti: test örneklerinin ±1 komşusu eğitimde olanların oranı")
    for scheme, vals in exposure.items():
        print(f"  {scheme:6}: ort. {np.mean(vals):.1%}  (katlar: "
              + ", ".join(f"{v:.0%}" for v in vals) + ")")


if __name__ == "__main__":
    main()
