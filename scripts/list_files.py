"""Kaggle veri setindeki tüm dosyaları listeleyip data/file_list.csv'ye yazar."""
import csv
import re
import subprocess
from collections import defaultdict
from pathlib import Path

DATASET = "sgluege/noisy-drone-rf-signal-classification-v2"
OUT = Path("data/file_list.csv")
# Örnek: IQdata_sample10004_target4_snr-18.pt
PATTERN = re.compile(r"IQdata_sample(\d+)_target(\d+)_snr(-?\d+)\.pt$")


def list_page(token):
    """Kaggle CLI'ı çalıştırıp tek bir sayfa döndürür: (satırlar, sonraki_token)."""
    cmd = ["kaggle", "datasets", "files", DATASET, "--csv", "--page-size", "200"]
    if token:
        cmd += ["--page-token", token]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    lines = out.strip().splitlines()

    next_token = None
    if lines and lines[0].startswith("Next Page Token"):
        next_token = lines[0].split("=", 1)[1].strip()
        lines = lines[1:]
    return list(csv.DictReader(lines)), next_token


def main():
    rows, token, page = [], None, 0
    while True:
        page_rows, token = list_page(token)
        if not page_rows:          # güvenlik: boş sayfa gelirse dur
            break
        rows += page_rows
        page += 1
        print(f"sayfa {page}: toplam {len(rows)} dosya")
        if not token:              # son sayfa
            break

    OUT.parent.mkdir(exist_ok=True)
    stats = defaultdict(list)      # sınıf -> örnek numaraları
    others = []                    # .pt olmayan dosyalar (csv'ler)

    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "size", "sample", "target", "snr"])
        for r in rows:
            m = PATTERN.search(r["name"])
            if m is None:
                others.append(r["name"])
                continue
            sample, target, snr = map(int, m.groups())
            writer.writerow([r["name"], r["size"], sample, target, snr])
            stats[target].append(sample)

    print(f"\n{OUT} yazıldı.")
    print("IQ olmayan dosyalar:", others)
    print("\nsınıf | adet | en küçük no | en büyük no | ardışık mı?")
    for t in sorted(stats):
        ids = sorted(stats[t])
        contiguous = ids[-1] - ids[0] + 1 == len(ids)
        print(f"{t:5} | {len(ids):4} | {ids[0]:11} | {ids[-1]:11} | {contiguous}")


if __name__ == "__main__":
    main()