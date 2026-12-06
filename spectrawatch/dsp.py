"""IQ sinyalinden modele girecek spektrogramı üretir.

Adımlar (C++ tarafı da birebir aynısını yapar):
  1. Sinyalin sonuna (n_fft - hop) sıfır ekle -> tam olarak N / hop çerçeve çıkar
  2. %50 örtüşen çerçevelere böl, periyodik Hann penceresiyle çarp
  3. Her çerçevenin FFT'si -> |X|^2 güç; fftshift ile frekans ekseni [-fs/2, +fs/2)
  4. Doğrusal güçte blok ortalama: frekansta pool_freq, zamanda pool_time
  5. dB'ye çevir, örneğin medyanını (≈ gürültü tabanı) çıkar, norm_scale_db'ye böl

Çıktı: float32 dizi, şekil (n_fft / pool_freq, n_frames / pool_time),
satırlar frekans (0. satır = -fs/2), sütunlar zaman.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "spectrogram.json"


@dataclass(frozen=True)
class SpectrogramConfig:
    fs_hz: float
    n_fft: int
    hop: int
    window: str
    pool_freq: int
    pool_time: int
    eps: float
    norm_scale_db: float


def load_config(path=DEFAULT_CONFIG) -> SpectrogramConfig:
    with open(path, encoding="utf-8") as f:
        return SpectrogramConfig(**json.load(f))


def hann_periodic(n: int) -> np.ndarray:
    """w[k] = 0.5 - 0.5 cos(2*pi*k / n). Spektral analizde standart (periyodik) Hann."""
    k = np.arange(n)
    return (0.5 - 0.5 * np.cos(2 * np.pi * k / n)).astype(np.float32)


def stft_power(z: np.ndarray, cfg: SpectrogramConfig) -> np.ndarray:
    """Karmaşık sinyalin güç spektrogramı. Şekil: (n_fft, n_frames), frekans fftshift'li."""
    if cfg.window != "hann_periodic":
        raise ValueError(f"Desteklenmeyen pencere: {cfg.window}")
    z = np.asarray(z, dtype=np.complex64)
    pad = np.zeros(cfg.n_fft - cfg.hop, dtype=np.complex64)
    zp = np.concatenate([z, pad])
    frames = np.lib.stride_tricks.sliding_window_view(zp, cfg.n_fft)[::cfg.hop]
    frames = frames * hann_periodic(cfg.n_fft)          # (n_frames, n_fft), kopya oluşur
    spec = np.fft.fft(frames, axis=1)                   # complex64 girdi -> complex64 hesap
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    power = np.fft.fftshift(power, axes=1)              # [-fs/2, +fs/2)
    return power.T                                      # (frekans, zaman)


def pool_mean(p: np.ndarray, pf: int, pt: int) -> np.ndarray:
    """(F, T) diziyi (F/pf, T/pt) boyutuna blok ortalamasıyla indirir."""
    f, t = p.shape
    if f % pf or t % pt:
        raise ValueError(f"{p.shape} boyutu ({pf}, {pt}) bloklarına tam bölünmüyor")
    return p.reshape(f // pf, pf, t // pt, pt).mean(axis=(1, 3))


def normalize_db(p: np.ndarray, cfg: SpectrogramConfig) -> np.ndarray:
    """Güç -> dB, medyan (gürültü tabanı) çıkarılır, sabit ölçeğe bölünür.

    Not: güçteki sabit çarpanlar (FFT ölçeklemesi, alıcı kazancı) dB'de toplamsal
    sabit olur ve medyan çıkarılınca tamamen yok olur. Bu yüzden FFT'yi ölçeklemiyoruz.
    """
    db = 10.0 * np.log10(p + cfg.eps)
    return ((db - np.median(db)) / cfg.norm_scale_db).astype(np.float32)


def spectrogram(z: np.ndarray, cfg: SpectrogramConfig | None = None) -> np.ndarray:
    """IQ -> modele girecek normalize spektrogram."""
    cfg = cfg or load_config()
    p = stft_power(z, cfg)
    p = pool_mean(p, cfg.pool_freq, cfg.pool_time)
    return normalize_db(p, cfg)


def freq_axis_hz(cfg: SpectrogramConfig) -> np.ndarray:
    """Çıktı satırlarının merkez frekansları (Hz)."""
    df = cfg.fs_hz / cfg.n_fft
    bins = (np.arange(cfg.n_fft) - cfg.n_fft // 2) * df
    return bins.reshape(-1, cfg.pool_freq).mean(axis=1)
