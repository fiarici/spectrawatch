import torch

from spectrawatch.models.cnn import SmallCNN, count_params


def test_output_shape():
    model = SmallCNN(n_classes=7).eval()
    assert model(torch.zeros(2, 1, 256, 256)).shape == (2, 7)


def test_accepts_other_time_lengths():
    """Global average pooling sayesinde farklı pencere boyları da çalışmalı."""
    model = SmallCNN(n_classes=7).eval()
    assert model(torch.zeros(1, 1, 256, 128)).shape == (1, 7)


def test_small_enough_for_cpu():
    assert count_params(SmallCNN()) < 100_000


def test_embedding_dim():
    model = SmallCNN(width=16).eval()
    assert model.embed(torch.zeros(3, 1, 256, 256)).shape == (3, 64)
