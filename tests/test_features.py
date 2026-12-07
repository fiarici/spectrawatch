import numpy as np

from spectrawatch.features import FEATURE_NAMES, extract

IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def empty_spec():
    rng = np.random.default_rng(0)
    return (rng.standard_normal((256, 256)) * 0.1).astype(np.float32)   # sadece gürültü


def test_length_and_finite():
    f = extract(empty_spec())
    assert f.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(f))


def test_no_burst_in_noise():
    f = extract(empty_spec())
    assert f[IDX["burst_count"]] == 0
    assert f[IDX["occ_pixels"]] == 0


def test_single_burst_shape():
    s = empty_spec()
    s[200:210, 50:70] = 3.0                  # 10 satır yüksekliğinde, 20 sütun genişliğinde
    f = extract(s)
    assert f[IDX["burst_count"]] == 1
    assert f[IDX["burst_height_max"]] == 10
    assert f[IDX["burst_width_max"]] == 20
    assert f[IDX["burst_area_max"]] == 200


def test_centroid_follows_burst_frequency():
    hi, lo = empty_spec(), empty_spec()
    hi[220:230, :] = 3.0                     # pozitif frekans (üst satırlar)
    lo[20:30, :] = 3.0                       # negatif frekans (alt satırlar)
    assert extract(hi)[IDX["spec_centroid"]] > 0 > extract(lo)[IDX["spec_centroid"]]


def test_tiny_components_ignored():
    s = empty_spec()
    s[100, 100] = 3.0                        # tek piksel: patlama sayılmamalı
    assert extract(s)[IDX["burst_count"]] == 0
