"""Her sınıftan seçili SNR seviyelerinde birer örnek indirir ve zip'ten çıkarır."""
import csv
import subprocess
import zipfile
from pathlib import Path

DATASET = "sgluege/noisy-drone-rf-signal-classification-v2"
LIST = Path("data/file_list.csv")
RAW = Path("data/raw")
SNRS = [30, 10, -10]


def select_files():
    """Her (sınıf, SNR) çifti için numarası en küçük örneği seçer."""
    chosen = {}  # (target, snr) -> (sample, name)
    with LIST.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (int(r["target"]), int(r["snr"]))
            if key[1] not in SNRS:
                continue
            sample = int(r["sample"])
            if key not in chosen or sample < chosen[key][0]:
                chosen[key] = (sample, r["name"])
    return [chosen[k][1] for k in sorted(chosen)]


def download(name):
    target = RAW / name
    if target.exists():                       # daha önce indirildiyse atla
        print("zaten var:", target.name)
        return
    subprocess.run(["kaggle", "datasets", "download", DATASET,
                    "-f", name, "-p", str(RAW)], check=True)
    zpath = target.with_name(target.name + ".zip")
    if zpath.exists():                        # Kaggle büyük dosyaları zip'li veriyor
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target.parent)
        zpath.unlink()


def main():
    files = select_files()
    print(f"{len(files)} dosya seçildi")
    for i, name in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {name}")
        download(name)


if __name__ == "__main__":
    main()