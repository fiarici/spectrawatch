import numpy as np
import pytest
import torch

from spectrawatch.io import N_SAMPLES, load_iq, parse_filename


def test_parse_negative_snr():
    info = parse_filename("IQdata_sample10004_target4_snr-18.pt")
    assert (info.sample, info.target, info.snr) == (10004, 4, -18)
    assert info.class_name == "Noise"


def test_parse_with_folder_prefix():
    info = parse_filename("drone_RF_data/IQdata_sample0_target0_snr30.pt")
    assert info.class_name == "DJI" and info.snr == 30


def test_parse_bad_name():
    with pytest.raises(ValueError):
        parse_filename("class_stats.csv")


def _fake_pt(path, y, snr):
    """Gerçek veri dosyasıyla aynı yapıda sahte bir .pt dosyası yazar."""
    x = torch.zeros(2, N_SAMPLES)
    x[0, 0], x[1, 0] = 1.0, -2.0
    torch.save({"x_iq": x, "y": torch.tensor(y), "snr": torch.tensor(snr)}, path)


def test_load_iq(tmp_path):
    p = tmp_path / "IQdata_sample5_target2_snr10.pt"
    _fake_pt(p, y=2, snr=10)
    z, info = load_iq(p)
    assert z.dtype == np.complex64 and z.shape == (N_SAMPLES,)
    assert z[0] == 1 - 2j                 # I + jQ doğru birleşmiş mi?
    assert info.class_name == "FutabaT7"


def test_load_iq_label_mismatch(tmp_path):
    p = tmp_path / "IQdata_sample5_target2_snr10.pt"
    _fake_pt(p, y=3, snr=10)              # içerik ile dosya adı farklı
    with pytest.raises(ValueError):
        load_iq(p)
