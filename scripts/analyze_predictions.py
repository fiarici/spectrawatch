"""Bir deneyin kat başına tahminlerinden hata analizi tabloları üretir.

Kullanım:
  python scripts/analyze_predictions.py            # results.csv'deki son iki deney
  python scripts/analyze_predictions.py E001 E002  # belirli deneyler

Her deney için:
  1. Sınıf bazında doğruluk
  2. SNR aralığına göre doğruluk (Noise hariç: o sınıfta SNR bir sinyal anlamı taşımıyor)
  3. Kat x sınıf doğruluğu (blok bölmede: "hangi test bloğunda hangi sınıf düştü?")
  4. Karmaşıklık matrisi (tüm katlar toplamı; satır = gerçek, sütun = tahmin)
Tablolar ayrıca experiments/analysis/<exp_id>_*.csv olarak kaydedilir.
"""
import sys
from pathlib import Path

import pandas as pd

from spectrawatch.io import CLASS_NAMES, NOISE_CLASS

RESULTS = Path("experiments/results.csv")
RUNS = Path("experiments/runs")
OUT = Path("experiments/analysis")
SNR_BINS = [-21, -11, -1, 9, 19, 30]
SNR_LABELS = ["-20..-12", "-10..-2", "0..8", "10..18", "20..30"]


def analyze(exp_id, split):
    df = pd.read_csv(RUNS / f"{exp_id}_predictions.csv")
    df["correct"] = df["target"] == df["pred"]
    df["class"] = df["target"].map(dict(enumerate(CLASS_NAMES)))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 70}\n{exp_id}  ({split} bölme, {len(df)} test tahmini)\n{'=' * 70}")

    per_class = df.groupby("class")["correct"].mean().reindex(CLASS_NAMES)
    print("\n1) Sınıf bazında doğruluk")
    print(per_class.round(3).to_string())

    sig = df[df["target"] != NOISE_CLASS].copy()
    sig["snr_bin"] = pd.cut(sig["snr"], SNR_BINS, labels=SNR_LABELS)
    per_snr = sig.groupby("snr_bin", observed=False)["correct"].agg(["mean", "size"])
    print("\n2) SNR aralığına göre doğruluk (Noise hariç)")
    print(per_snr.round(3).to_string())

    fold_class = df.pivot_table(index="fold", columns="class", values="correct",
                                aggfunc="mean")[CLASS_NAMES]
    print("\n3) Kat x sınıf doğruluğu")
    print(fold_class.round(2).to_string())

    cm = pd.crosstab(df["class"], df["pred"].map(dict(enumerate(CLASS_NAMES))))
    cm = cm.reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
    print("\n4) Karmaşıklık matrisi (satır = gerçek, sütun = tahmin)")
    print(cm.to_string())

    per_class.to_csv(OUT / f"{exp_id}_per_class.csv", header=["accuracy"])
    per_snr.to_csv(OUT / f"{exp_id}_per_snr.csv")
    fold_class.to_csv(OUT / f"{exp_id}_fold_class.csv")
    cm.to_csv(OUT / f"{exp_id}_confusion.csv")


def main():
    results = pd.read_csv(RESULTS)
    ids = sys.argv[1:] or list(results["exp_id"].tail(2))
    split_of = dict(zip(results["exp_id"], results["split"]))
    for exp_id in ids:
        analyze(exp_id, split_of.get(exp_id, "?"))
    print(f"\nTablolar kaydedildi: {OUT}/")


if __name__ == "__main__":
    main()
