"""Normalize spektrogramdan elle tasarlanmış öznitelikler (klasik baseline için).

Girdi: dsp.spectrogram() çıktısı, şekil (F, T). Değerler (dB - medyan) / 10,
yani 1.0 = gürültü tabanının 10 dB üstü.

Öznitelik grupları:
  band_XX      : 16 frekans bandının ortalama seviyesi      -> nerede yayın var?
  occ_*        : eşik üstü piksel / çerçeve / satır oranı   -> ne kadar yoğun?
  burst_*      : bağlantılı bileşenler = patlamalar          -> patlamaların şekli
  glob_*       : genel istatistikler                         -> ne kadar güçlü?
  spec_*       : ortalama spektrumun merkezi, genişliği, düzlüğü
  time_*       : çerçeve enerjisinin zamanda değişkenliği    -> ne kadar kesikli?
"""
import numpy as np
from scipy import ndimage

N_BANDS = 16
THRESHOLD = 1.0        # gürültü tabanının 10 dB üstü
MIN_BURST_PX = 3       # bundan küçük bileşenler gürültü sayılır

FEATURE_NAMES = (
    [f"band_{i:02d}" for i in range(N_BANDS)]
    + ["occ_pixels", "occ_frames", "occ_rows"]
    + ["burst_count", "burst_area_mean", "burst_area_max",
       "burst_height_mean", "burst_height_max", "burst_width_mean", "burst_width_max"]
    + ["glob_max", "glob_p99", "glob_mean", "glob_std"]
    + ["spec_centroid", "spec_bandwidth", "spec_flatness"]
    + ["time_energy_cv"]
)


def _burst_stats(mask):
    labels, n = ndimage.label(mask)
    if n == 0:
        return [0.0] * 7
    areas = ndimage.sum_labels(mask, labels, index=np.arange(1, n + 1))
    boxes = ndimage.find_objects(labels)
    keep = areas >= MIN_BURST_PX
    if not keep.any():
        return [0.0] * 7
    areas = areas[keep]
    heights = np.array([b[0].stop - b[0].start for b, k in zip(boxes, keep) if k])
    widths = np.array([b[1].stop - b[1].start for b, k in zip(boxes, keep) if k])
    return [float(len(areas)), areas.mean(), areas.max(),
            heights.mean(), heights.max(), widths.mean(), widths.max()]


def extract(s: np.ndarray) -> np.ndarray:
    f, t = s.shape
    feats = list(s.reshape(N_BANDS, f // N_BANDS, t).mean(axis=(1, 2)))

    mask = s > THRESHOLD
    feats += [mask.mean(), mask.any(axis=0).mean(), mask.any(axis=1).mean()]
    feats += _burst_stats(mask)
    feats += [s.max(), np.percentile(s, 99), s.mean(), s.std()]

    lin = 10.0 ** s                                   # gürültü tabanına göre doğrusal güç
    spec = lin.mean(axis=1)                           # zamanda ortalama spektrum
    freqs = np.linspace(-0.5, 0.5, f, endpoint=False) # normalize frekans (fs = 1)
    centroid = np.sum(freqs * spec) / np.sum(spec)
    bandwidth = np.sqrt(np.sum((freqs - centroid) ** 2 * spec) / np.sum(spec))
    flatness = np.exp(np.mean(np.log(spec))) / np.mean(spec)
    feats += [centroid, bandwidth, flatness]

    frame_energy = lin.mean(axis=0)
    feats += [frame_energy.std() / frame_energy.mean()]

    out = np.asarray(feats, dtype=np.float32)
    assert out.shape == (len(FEATURE_NAMES),)
    return out


def extract_all(specs: np.ndarray) -> np.ndarray:
    return np.stack([extract(s) for s in specs])
