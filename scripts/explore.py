"""Her sınıfın farklı SNR'lardaki spektrogramını tek bir ızgarada çizer."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import signal

RAW = Path("data/raw/drone_RF_data")
OUT = Path("reports/figures/spectrogram_grid.png")
FS = 14e6        # örnekleme hızı (Hz)
NFFT = 1024      # FFT boyu = pencere boyu
SNRS = [30, 10, -10]


def class_names():
    with (RAW / "class_stats.csv").open(encoding="utf-8") as f:
        return {int(r["class_int"]): r["class"] for r in csv.DictReader(f)}


def load_iq(path):
    """.pt dosyasından karmaşık IQ sinyali döndürür: I + jQ."""
    d = torch.load(path, weights_only=True)
    x = d["x_iq"].numpy()
    return x[0] + 1j * x[1]


def spectrogram_db(z):
    f, t, S = signal.spectrogram(z, fs=FS, window="hann", nperseg=NFFT,
                                 noverlap=0, return_onesided=False, mode="psd")
    f = np.fft.fftshift(f)            # frekans eksenini [-7, +7] MHz yap
    S = np.fft.fftshift(S, axes=0)
    return f, t, 10 * np.log10(S + 1e-20)


def find_file(target, snr):
    files = sorted(RAW.glob(f"IQdata_sample*_target{target}_snr{snr}.pt"))
    return files[0] if files else None


def main():
    names = class_names()
    fig, axes = plt.subplots(len(names), len(SNRS), figsize=(12, 18),
                             sharex=True, sharey=True)
    for row, target in enumerate(sorted(names)):
        for col, snr in enumerate(SNRS):
            ax = axes[row, col]
            path = find_file(target, snr)
            if path is None:
                ax.set_axis_off()
                continue
            f, t, S = spectrogram_db(load_iq(path))
            vmin, vmax = np.percentile(S, [5, 99.5])
            ax.imshow(S, aspect="auto", origin="lower", cmap="viridis",
                      vmin=vmin, vmax=vmax,
                      extent=[t[0] * 1e3, t[-1] * 1e3, f[0] / 1e6, f[-1] / 1e6])
            if row == 0:
                ax.set_title(f"SNR {snr:+d} dB")
            if col == 0:
                ax.set_ylabel(f"{names[target]}\nfrekans (MHz)")
            if row == len(names) - 1:
                ax.set_xlabel("zaman (ms)")

    fig.suptitle("Noisy Drone RF v2 - sınıf x SNR spektrogramları", y=0.995)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110)
    print("kaydedildi:", OUT)


if __name__ == "__main__":
    main()