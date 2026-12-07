"""Deneyleri kat düzeyinde karşılaştırır ve istatistiksel testleri basar.

Kullanım:
  python scripts/compare_experiments.py E001 E002 E003 E004

Her deney çifti için:
  - Aynı modelin rastgele vs blok bölmesi: Welch t-testi (katlar farklı test setleri)
  - Aynı bölmede iki model: eşleştirilmiş t-testi (katlar aynı test setleri)
Ayrıca deney başına sınıf ve SNR bazında doğruluk tablosu basar.
"""
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy import stats

from spectrawatch.io import CLASS_NAMES, NOISE_CLASS

RESULTS = Path("experiments/results.csv")
RUNS = Path("experiments/runs")
SNR_BINS = [-21, -11, -1, 9, 19, 30]
SNR_LABELS = ["-20..-12", "-10..-2", "0..8", "10..18", "20..30"]


def main():
    ids = sys.argv[1:]
    meta = pd.read_csv(RESULTS).set_index("exp_id").loc[ids, ["model", "split"]]
    folds = {e: pd.read_csv(RUNS / f"{e}_folds.csv")["accuracy"].to_numpy() for e in ids}
    preds = {e: pd.read_csv(RUNS / f"{e}_predictions.csv") for e in ids}

    print("Deneyler:")
    for e in ids:
        print(f"  {e}: {meta.loc[e, 'model']:13} {meta.loc[e, 'split']:6} "
              f"doğruluk {folds[e].mean():.3f} ± {folds[e].std(ddof=1):.3f}")

    print("\nİkili karşılaştırmalar (fark = ilk - ikinci):")
    for a, b in combinations(ids, 2):
        same_model = meta.loc[a, "model"] == meta.loc[b, "model"]
        same_split = meta.loc[a, "split"] == meta.loc[b, "split"]
        diff = folds[a].mean() - folds[b].mean()
        if same_model and not same_split:
            p = stats.ttest_ind(folds[a], folds[b], equal_var=False).pvalue
            print(f"  {a} vs {b} (aynı model, farklı bölme; Welch):   fark {diff:+.3f}, p = {p:.3f}")
        elif same_split and not same_model:
            p = stats.ttest_rel(folds[a], folds[b]).pvalue
            wins = int((folds[a] > folds[b]).sum())
            print(f"  {a} vs {b} (aynı bölme, farklı model; eşleştirilmiş): fark {diff:+.3f}, "
                  f"p = {p:.4f}, {a} {wins}/{len(folds[a])} katta önde")

    print("\nSınıf bazında doğruluk:")
    per_class = pd.DataFrame({e: (p["target"] == p["pred"]).groupby(p["target"]).mean()
                              for e, p in preds.items()})
    per_class.index = CLASS_NAMES
    print(per_class.round(2).to_string())

    print("\nSNR aralığına göre doğruluk (Noise hariç):")
    per_snr = {}
    for e, p in preds.items():
        s = p[p["target"] != NOISE_CLASS]
        per_snr[e] = (s["target"] == s["pred"]).groupby(
            pd.cut(s["snr"], SNR_BINS, labels=SNR_LABELS), observed=False).mean()
    print(pd.DataFrame(per_snr).round(2).to_string())


if __name__ == "__main__":
    main()
