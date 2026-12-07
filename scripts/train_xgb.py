"""Klasik baseline: elle öznitelikler + XGBoost, rastgele ve blok bölmede.

2 yöntem x 7 kat = 14 model. Her katta: train'de eğit, val ile erken durdur, test'te ölç.
Çıktılar:
  experiments/results.csv                  yöntem başına bir satır (ortalama ± std)
  experiments/runs/<exp_id>_folds.csv        her katın ayrıntısı
  experiments/runs/<exp_id>_predictions.csv  her katta her test örneğinin tahmini
"""
import csv
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

from spectrawatch.dsp import load_config
from spectrawatch.features import FEATURE_NAMES, extract_all

SPLITS = Path("data/splits.csv")
CACHE = Path("data/cache")
RESULTS = Path("experiments/results.csv")
RUNS = Path("experiments/runs")
RESULT_FIELDS = ["exp_id", "date", "dataset", "model", "split", "n_folds",
                 "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std", "notes"]
XGB_PARAMS = dict(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, early_stopping_rounds=30, eval_metric="mlogloss")


def load_data():
    with SPLITS.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    meta = json.loads((CACHE / "spectrograms.json").read_text(encoding="utf-8"))
    if meta["config"] != asdict(load_config()):
        raise SystemExit("Önbellek eski: config/spectrogram.json değişmiş. "
                         "Önce scripts/cache_spectrograms.py çalıştır.")
    if meta["names"] != [r["name"] for r in rows]:
        raise SystemExit("Önbellek splits.csv ile aynı sırada değil. Önbelleği yeniden üret.")
    specs = np.load(CACHE / "spectrograms.npy", mmap_mode="r")
    return rows, specs


def next_exp_number():
    if not RESULTS.exists():
        return 1
    with RESULTS.open(encoding="utf-8") as f:
        ids = [int(r["exp_id"][1:]) for r in csv.DictReader(f)]
    return max(ids, default=0) + 1


def run_fold(X, y, roles, seed):
    tr, va, te = (roles == "train"), (roles == "val"), (roles == "test")
    model = XGBClassifier(**XGB_PARAMS, random_state=seed, n_jobs=-1)
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    pred = model.predict(X[te])
    return (accuracy_score(y[te], pred), f1_score(y[te], pred, average="macro"),
            model.best_iteration, np.flatnonzero(te), pred)


def main():
    rows, specs = load_data()
    y = np.array([int(r["target"]) for r in rows])
    print(f"{len(rows)} örnek, {len(FEATURE_NAMES)} öznitelik çıkarılıyor...")
    X = extract_all(specs)

    n_folds = sum(1 for c in rows[0] if c.startswith("block_"))
    RUNS.mkdir(parents=True, exist_ok=True)
    new_results, exp_no = [], next_exp_number()

    for scheme in ("random", "block"):
        exp_id = f"E{exp_no:03d}"
        exp_no += 1
        folds, predictions = [], []
        for k in range(n_folds):
            roles = np.array([r[f"{scheme}_{k}"] for r in rows])
            acc, f1, best_it, test_idx, pred = run_fold(X, y, roles, seed=k)
            folds.append({"fold": k, "accuracy": acc, "macro_f1": f1, "best_iteration": best_it})
            for i, p in zip(test_idx, pred):
                r = rows[i]
                predictions.append({"fold": k, "sample": r["sample"], "target": r["target"],
                                    "snr": r["snr"], "block": r["block"], "pred": int(p)})
        with (RUNS / f"{exp_id}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=predictions[0].keys())
            w.writeheader()
            w.writerows(predictions)
        with (RUNS / f"{exp_id}_folds.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=folds[0].keys())
            w.writeheader()
            w.writerows(folds)

        acc = np.array([d["accuracy"] for d in folds])
        f1 = np.array([d["macro_f1"] for d in folds])
        new_results.append({
            "exp_id": exp_id, "date": date.today().isoformat(),
            "dataset": f"noisy_drone_rf_v2/subset{len(rows)}", "model": "features+xgb",
            "split": scheme, "n_folds": n_folds,
            "accuracy_mean": f"{acc.mean():.4f}", "accuracy_std": f"{acc.std(ddof=1):.4f}",
            "macro_f1_mean": f"{f1.mean():.4f}", "macro_f1_std": f"{f1.std(ddof=1):.4f}",
            "notes": f"{len(FEATURE_NAMES)} el yapımı öznitelik, 7 sınıf (Noise dahil)",
        })

    new_file = not RESULTS.exists()
    with RESULTS.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new_file:
            w.writeheader()
        w.writerows(new_results)

    print("\nyöntem | doğruluk (ort ± std) | macro-F1 (ort ± std) | exp_id")
    for r in new_results:
        print(f"{r['split']:6} | {float(r['accuracy_mean']):.3f} ± {float(r['accuracy_std']):.3f}"
              f"        | {float(r['macro_f1_mean']):.3f} ± {float(r['macro_f1_std']):.3f}"
              f"        | {r['exp_id']}")
    gap = float(new_results[0]["accuracy_mean"]) - float(new_results[1]["accuracy_mean"])
    print(f"\nRastgele - blok doğruluk farkı: {gap * 100:+.1f} puan")
    print(f"Sonuçlar: {RESULTS}, ayrıntılar: {RUNS}/")


if __name__ == "__main__":
    main()
