"""SmallCNN'i rastgele ve blok bölmede eğitir (train_xgb.py ile aynı katlar ve çıktılar).

Kullanım:
  python scripts/train_cnn.py --quick      # her yöntemden 1 kat: süre ölçümü ve deneme
  python scripts/train_cnn.py              # 2 yöntem x 7 kat (tam deney)

Her katta: train'de max_epochs boyunca eğit; öğrenme oranı kosinüs eğrisiyle sıfıra iner.
Her epoch sonunda val macro-F1'e bakılır, en iyi epoch'un ağırlıklarıyla test'te ölçülür
(model seçimi test setine hiç bakmaz).
Çıktılar train_xgb.py ile aynı biçimde: experiments/results.csv, runs/<exp_id>_*.csv
"""
import argparse
import csv
import json
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from spectrawatch.dsp import load_config
from spectrawatch.models.cnn import SmallCNN, count_params

SPLITS = Path("data/splits.csv")
CACHE = Path("data/cache")
MODELS = Path("data/models")
RESULTS = Path("experiments/results.csv")
RUNS = Path("experiments/runs")
RESULT_FIELDS = ["exp_id", "date", "dataset", "model", "split", "n_folds",
                 "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std", "notes"]
HP = dict(max_epochs=30, batch_size=32, lr=1e-3, weight_decay=1e-4, width=16,
          schedule="cosine")


def load_data():
    with SPLITS.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    meta = json.loads((CACHE / "spectrograms.json").read_text(encoding="utf-8"))
    if meta["config"] != asdict(load_config()):
        raise SystemExit("Önbellek eski: önce scripts/cache_spectrograms.py çalıştır.")
    if meta["names"] != [r["name"] for r in rows]:
        raise SystemExit("Önbellek splits.csv ile aynı sırada değil.")
    x = torch.from_numpy(np.load(CACHE / "spectrograms.npy")).unsqueeze(1)   # (N,1,F,T)
    y = torch.tensor([int(r["target"]) for r in rows])
    return rows, x, y


def predict(model, x, batch_size=128):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch_size]).argmax(1)
                          for i in range(0, len(x), batch_size)]).numpy()


def train_fold(x, y, roles, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, te = (np.flatnonzero(roles == r) for r in ("train", "val", "test"))
    model = SmallCNN(n_classes=int(y.max()) + 1, width=HP["width"])
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HP["max_epochs"])
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)

    best = {"f1": -1.0, "epoch": -1, "state": None}
    for epoch in range(HP["max_epochs"]):
        t0 = time.time()
        model.train()
        lr_now = opt.param_groups[0]["lr"]
        order = tr[torch.randperm(len(tr), generator=gen).numpy()]
        for i in range(0, len(order), HP["batch_size"]):
            idx = order[i:i + HP["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        sched.step()
        val_f1 = f1_score(y[va].numpy(), predict(model, x[va]), average="macro")
        if val_f1 > best["f1"]:
            best = {"f1": val_f1, "epoch": epoch,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
        print(f"    epoch {epoch:2d}  lr {lr_now:.1e}  loss {loss.item():.3f}"
              f"  val-F1 {val_f1:.3f}  ({time.time() - t0:.1f} s)")

    model.load_state_dict(best["state"])
    pred = predict(model, x[te])
    acc = accuracy_score(y[te].numpy(), pred)
    f1 = f1_score(y[te].numpy(), pred, average="macro")
    return model, acc, f1, best["epoch"], te, pred


def next_exp_number():
    if not RESULTS.exists():
        return 1
    with RESULTS.open(encoding="utf-8") as f:
        return max((int(r["exp_id"][1:]) for r in csv.DictReader(f)), default=0) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="her yöntemden sadece 1 kat (kayıt yok)")
    args = ap.parse_args()

    torch.use_deterministic_algorithms(True)
    rows, x, y = load_data()
    n_folds = sum(1 for c in rows[0] if c.startswith("block_"))
    folds_to_run = [0] if args.quick else list(range(n_folds))
    print(f"{len(rows)} örnek, girdi {tuple(x.shape[1:])}, "
          f"model {count_params(SmallCNN(width=HP['width'])):,} parametre, "
          f"{torch.get_num_threads()} işlemci iş parçacığı")

    RUNS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    new_results, exp_no, t_start = [], next_exp_number(), time.time()

    for scheme in ("random", "block"):
        exp_id = f"E{exp_no:03d}"
        exp_no += 1
        folds, predictions = [], []
        for k in folds_to_run:
            print(f"\n[{scheme} kat {k}]")
            roles = np.array([r[f"{scheme}_{k}"] for r in rows])
            model, acc, f1, best_ep, te, pred = train_fold(x, y, roles, seed=k)
            print(f"  -> test doğruluk {acc:.3f}, macro-F1 {f1:.3f} (en iyi epoch {best_ep})")
            folds.append({"fold": k, "accuracy": acc, "macro_f1": f1, "best_epoch": best_ep})
            for i, p in zip(te, pred):
                r = rows[i]
                predictions.append({"fold": k, "sample": r["sample"], "target": r["target"],
                                    "snr": r["snr"], "block": r["block"], "pred": int(p)})
            if not args.quick:
                torch.save(model.state_dict(), MODELS / f"{exp_id}_fold{k}.pt")

        acc = np.array([d["accuracy"] for d in folds])
        f1 = np.array([d["macro_f1"] for d in folds])
        if args.quick:
            print(f"\n[{scheme}] hızlı deneme: doğruluk {acc[0]:.3f}, macro-F1 {f1[0]:.3f}")
            continue

        for name, data in (("folds", folds), ("predictions", predictions)):
            with (RUNS / f"{exp_id}_{name}.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=data[0].keys())
                w.writeheader()
                w.writerows(data)
        new_results.append({
            "exp_id": exp_id, "date": date.today().isoformat(),
            "dataset": f"noisy_drone_rf_v2/subset{len(rows)}", "model": "small_cnn",
            "split": scheme, "n_folds": len(folds),
            "accuracy_mean": f"{acc.mean():.4f}", "accuracy_std": f"{acc.std(ddof=1):.4f}",
            "macro_f1_mean": f"{f1.mean():.4f}", "macro_f1_std": f"{f1.std(ddof=1):.4f}",
            "notes": f"SmallCNN {count_params(model)} param, artırma yok, " + json.dumps(HP),
        })

    elapsed = (time.time() - t_start) / 60
    if args.quick:
        print(f"\nHızlı deneme {elapsed:.1f} dk sürdü. Tam deney yaklaşık "
              f"{elapsed * n_folds:.0f} dk sürer (kayıt yapılmadı).")
        return

    new_file = not RESULTS.exists()
    with RESULTS.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        if new_file:
            w.writeheader()
        w.writerows(new_results)
    print("\nyöntem | doğruluk (ort ± std) | macro-F1 (ort ± std) | exp_id")
    for r in new_results:
        print(f"{r['split']:6} | {float(r['accuracy_mean']):.3f} ± {float(r['accuracy_std']):.3f}"
              f"        | {float(r['macro_f1_mean']):.3f} ± {float(r['macro_f1_std']):.3f}"
              f"        | {r['exp_id']}")
    gap = float(new_results[0]["accuracy_mean"]) - float(new_results[1]["accuracy_mean"])
    print(f"\nRastgele - blok doğruluk farkı: {gap * 100:+.1f} puan  (toplam {elapsed:.0f} dk)")


if __name__ == "__main__":
    main()
