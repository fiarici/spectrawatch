"""İndirilen alt kümeyi inceler.

1. dsp.spectrogram() çıktısını 7 sınıf x 3 SNR aralığı ızgarasında çizer
   -> reports/figures/model_input_grid.png
2. "Ölü çerçeve" sayar: tüm frekanslarda gücü, örneğin ortanca çerçeve gücünün
   DEAD_DB altına düşen zaman dilimleri (Turnigy'deki koyu şeritler gibi).
   Sınıf bazında tablo basar ve data/dead_frames.csv'ye yazar.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from spectrawatch.dsp import freq_axis_hz, load_config, spectrogram, stft_power
from spectrawatch.io import CLASS_NAMES, load_iq

MANIFEST = Path("data/subset.csv")
RAW = Path("data/raw")
FIG = Path("reports/figures/model_input_grid.png")
DEAD_CSV = Path("data/dead_frames.csv")
DEAD_DB = -30.0                                   # ortanca çerçeve gücünün 30 dB altı
SNR_BINS = {"yüksek (≥20 dB)": (20, 30), "orta (0..10 dB)": (0, 10), "düşük (≤-10 dB)": (-20, -10)}


def available_rows():
    """Manifest'teki satırlardan diskte gerçekten inmiş olanları döndürür."""
    with MANIFEST.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (RAW / r["name"]).exists()]
    for r in rows:
        r["target"], r["snr"], r["sample"] = int(r["target"]), int(r["snr"]), int(r["sample"])
    return rows


def dead_frame_count(z, cfg):
    frame_power = stft_power(z, cfg).sum(axis=0)          # her çerçevenin toplam gücü
    ref = np.median(frame_power)
    return int(np.sum(frame_power < ref * 10 ** (DEAD_DB / 10)))


def plot_grid(rows, cfg):
    fig, axes = plt.subplots(len(CLASS_NAMES), len(SNR_BINS), figsize=(11, 18),
                             sharex=True, sharey=True)
    f_mhz = freq_axis_hz(cfg) / 1e6
    duration_ms = 2 ** 20 / cfg.fs_hz * 1e3
    for t, name in enumerate(CLASS_NAMES):
        for c, (label, (lo, hi)) in enumerate(SNR_BINS.items()):
            ax = axes[t, c]
            cand = sorted((r for r in rows if r["target"] == t and lo <= r["snr"] <= hi),
                          key=lambda r: r["sample"])
            if not cand:
                ax.set_axis_off()
                continue
            r = cand[0]
            z, _ = load_iq(RAW / r["name"])
            im = ax.imshow(spectrogram(z, cfg), aspect="auto", origin="lower",
                           cmap="viridis", vmin=-0.5, vmax=3.0,
                           extent=[0, duration_ms, f_mhz[0], f_mhz[-1]])
            ax.text(0.02, 0.95, f"#{r['sample']}  {r['snr']:+d} dB", transform=ax.transAxes,
                    color="white", fontsize=8, va="top")
            if t == 0:
                ax.set_title(f"SNR {label}")
            if c == 0:
                ax.set_ylabel(f"{name}\nfrekans (MHz)")
            if t == len(CLASS_NAMES) - 1:
                ax.set_xlabel("zaman (ms)")
    fig.colorbar(im, ax=axes, shrink=0.3, label="(dB - medyan) / 10")
    fig.suptitle("Modelin göreceği girdi: dsp.spectrogram() çıktısı (256 x 256)")
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=90, bbox_inches="tight")
    print("kaydedildi:", FIG)


def dead_frame_table(rows, cfg):
    counts = defaultdict(list)                     # sınıf -> her örneğin ölü çerçeve sayısı
    DEAD_CSV.parent.mkdir(exist_ok=True)
    with DEAD_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", "target", "snr", "dead_frames"])
        for i, r in enumerate(rows, 1):
            z, _ = load_iq(RAW / r["name"])
            n = dead_frame_count(z, cfg)
            counts[r["target"]].append(n)
            writer.writerow([r["sample"], r["target"], r["snr"], n])
            if i % 100 == 0:
                print(f"  {i}/{len(rows)} örnek tarandı")

    print(f"\nÖlü çerçeve (gücü ortancanın {-DEAD_DB:.0f} dB altında) — toplam 2048 çerçeveden")
    print("sınıf      | örnek | ölü çerçeveli örnek oranı | örnek başına ort. ölü çerçeve")
    for t, name in enumerate(CLASS_NAMES):
        c = np.array(counts.get(t, []))
        if c.size == 0:
            continue
        print(f"{name:10} | {c.size:5} | {np.mean(c > 0):24.1%} | {c.mean():10.1f}")
    print(f"\nDetay: {DEAD_CSV}")


def main():
    cfg = load_config()
    rows = available_rows()
    print(f"Diskte {len(rows)} örnek bulundu.\n")
    plot_grid(rows, cfg)
    dead_frame_table(rows, cfg)


if __name__ == "__main__":
    main()
