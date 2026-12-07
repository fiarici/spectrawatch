"""Eğitim alt kümesini seçer ve indirir.

Her sınıfın örnek numarası aralığına eşit aralıklarla N_BLOCKS blok yerleştirir,
her bloktan BLOCK_LEN ardışık örnek alır. Ardışık bloklar, rastgele bölme ile
zamansal blok bölmeyi karşılaştırabilmek için gerekli (bkz. docs/datasets.md).

Seçim deterministik: aynı file_list.csv ile her çalıştırmada aynı dosyalar seçilir.
Seçilen dosyalar data/subset.csv'ye yazılır. Script yarıda kesilirse tekrar
çalıştırılabilir; inmiş dosyaları atlar.
"""
import csv
import subprocess
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATASET = "sgluege/noisy-drone-rf-signal-classification-v2"
LIST = Path("data/file_list.csv")
RAW = Path("data/raw")
MANIFEST = Path("data/subset.csv")
N_BLOCKS = 7        # sınıf başına blok sayısı
BLOCK_LEN = 20      # blok başına ardışık örnek
WORKERS = 4         # aynı anda kaç dosya indirilecek


def select_subset():
    """Her sınıftan N_BLOCKS x BLOCK_LEN örnek seçer."""
    by_target = defaultdict(dict)          # target -> {sample: satır}
    with LIST.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_target[int(r["target"])][int(r["sample"])] = r

    chosen = []
    for target in sorted(by_target):
        rows = by_target[target]
        lo, hi = min(rows), max(rows)
        span = hi - lo + 1 - BLOCK_LEN     # son bloğun başlayabileceği en geç yer
        for b in range(N_BLOCKS):
            start = lo + round(b * span / (N_BLOCKS - 1))
            for s in range(start, start + BLOCK_LEN):
                r = rows[s]                # numaralar ardışık olduğu için her s mevcut
                chosen.append({"name": r["name"], "sample": s, "target": target,
                               "snr": int(r["snr"]), "block": b})
    return chosen


def download(name):
    """Tek dosyayı indirir ve zip'ten çıkarır. Zaten varsa atlar."""
    target = RAW / name
    if target.exists():
        return "var"
    subprocess.run(["kaggle", "datasets", "download", DATASET, "-f", name,
                    "-p", str(RAW), "-q"],
                   check=True, capture_output=True, text=True)
    zpath = target.with_name(target.name + ".zip")
    if zpath.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target.parent)
        zpath.unlink()
    if not target.exists():
        raise RuntimeError("indirme sonrası dosya bulunamadı")
    return "indi"


def main():
    subset = select_subset()
    MANIFEST.parent.mkdir(exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "sample", "target", "snr", "block"])
        writer.writeheader()
        writer.writerows(subset)

    per_class = Counter(r["target"] for r in subset)
    print(f"{len(subset)} dosya seçildi, {MANIFEST} yazıldı. Sınıf başına: {dict(per_class)}")
    print(f"Tahmini boyut: {len(subset) * 8.4 / 1024:.1f} GB\n")

    failed = []
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(download, r["name"]): r["name"] for r in subset}
        for fut in as_completed(futures):
            name = futures[fut]
            done += 1
            try:
                status = fut.result()
            except Exception as e:             # tek dosyanın hatası diğerlerini durdurmasın
                failed.append(name)
                status = f"HATA: {getattr(e, 'stderr', '') or e}".strip()
            if done % 20 == 0 or status.startswith("HATA"):
                print(f"[{done}/{len(subset)}] {Path(name).name}: {status}")

    print(f"\nBitti. Başarılı: {len(subset) - len(failed)}, hatalı: {len(failed)}")
    if failed:
        print("Hatalı dosyalar için script'i tekrar çalıştır; inmiş olanları atlar.")


if __name__ == "__main__":
    main()
