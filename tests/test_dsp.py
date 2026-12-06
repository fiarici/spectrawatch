from dataclasses import replace

import numpy as np
import pytest

from spectrawatch.dsp import (freq_axis_hz, hann_periodic, load_config, pool_mean,
                              spectrogram, stft_power)
from spectrawatch.io import N_SAMPLES

CFG = load_config()


def tone(freq_hz, n=N_SAMPLES):
    """Tek frekanslı karmaşık üstel: e^(j 2 pi f t). Negatif frekans da olabilir."""
    t = np.arange(n) / CFG.fs_hz
    return np.exp(2j * np.pi * freq_hz * t).astype(np.complex64)


def test_hann_periodic():
    w = hann_periodic(8)
    assert w[0] == 0.0
    assert np.allclose(w[1:], w[1:][::-1])      # periyodik Hann: w[k] == w[N-k]


def test_output_shape_and_dtype():
    s = spectrogram(np.zeros(N_SAMPLES, dtype=np.complex64) + 1e-3)
    assert s.shape == (CFG.n_fft // CFG.pool_freq, N_SAMPLES // CFG.hop // CFG.pool_time)
    assert s.shape == (256, 256)
    assert s.dtype == np.float32


@pytest.mark.parametrize("bin_offset", [146, -219])   # +2.0 MHz ve -3.0 MHz civarı
def test_tone_lands_in_correct_row(bin_offset):
    """IQ'da +f ve -f farklı yerlere düşmeli. Reel sinyal olsaydı ikisi karışırdı."""
    df = CFG.fs_hz / CFG.n_fft
    f = bin_offset * df                         # tam bir FFT bininin üstünde
    s = spectrogram(tone(f))
    row = int(np.argmax(s.mean(axis=1)))
    expected_row = (bin_offset + CFG.n_fft // 2) // CFG.pool_freq
    assert row == expected_row
    assert abs(freq_axis_hz(CFG)[row] - f) < CFG.pool_freq * df


def test_gain_invariance():
    """Alıcı kazancı değişse de çıktı aynı kalmalı (medyan normalizasyonu sayesinde)."""
    rng = np.random.default_rng(0)
    z = (rng.standard_normal(N_SAMPLES) + 1j * rng.standard_normal(N_SAMPLES)).astype(np.complex64)
    assert np.allclose(spectrogram(z), spectrogram(z * 100), atol=1e-4)


def test_median_is_zero():
    rng = np.random.default_rng(1)
    z = (rng.standard_normal(N_SAMPLES) + 1j * rng.standard_normal(N_SAMPLES)).astype(np.complex64)
    assert abs(np.median(spectrogram(z))) < 1e-6


def test_short_burst_on_frame_boundary_survives():
    """Kısa bir patlama örtüşmesiz pencerelerin tam sınırına düşerse Hann kenarında
    neredeyse sıfır ağırlık alır. %50 örtüşmede bir çerçeve onu ortasına alır."""
    z = np.zeros(N_SAMPLES, dtype=np.complex64)
    center = 100 * CFG.n_fft                    # örtüşmesiz pencerelerin sınırı
    z[center - 32:center + 32] = 1.0

    def captured(cfg):
        # Parseval: bir çerçevenin toplam gücü = n_fft * sum(|z * w|^2).
        # Patlama pencerenin tam ortasında olsaydı (w ≈ 1) bu n_fft * 64 olurdu.
        return stft_power(z, cfg).sum(axis=0).max() / (CFG.n_fft * 64)

    assert captured(CFG) > 0.9                                   # %50 örtüşme
    assert captured(replace(CFG, hop=CFG.n_fft)) < 0.01          # örtüşmesiz: kayıp


def test_pool_mean():
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert np.array_equal(pool_mean(a, 2, 2), np.array([[2.5, 4.5], [10.5, 12.5]]))
    with pytest.raises(ValueError):
        pool_mean(a, 3, 2)
