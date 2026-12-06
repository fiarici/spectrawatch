import numpy as np

from spectrawatch.splits import block_split, neighbor_exposure, random_split

# Gerçek alt kümeyle aynı yapı: 7 sınıf x 7 blok x 20 ardışık örnek
N_CLASSES, N_BLOCKS, BLOCK_LEN = 7, 7, 20
targets = np.repeat(np.arange(N_CLASSES), N_BLOCKS * BLOCK_LEN)
blocks = np.tile(np.repeat(np.arange(N_BLOCKS), BLOCK_LEN), N_CLASSES)
samples = np.array([t * 10_000 + b * 300 + i
                    for t in range(N_CLASSES) for b in range(N_BLOCKS) for i in range(BLOCK_LEN)])


def role_counts(roles, t):
    return [int(np.sum((targets == t) & (roles == r))) for r in ("train", "val", "test")]


def test_same_sizes_for_both_methods():
    for k in range(N_BLOCKS):
        for roles in (block_split(targets, blocks, k, N_BLOCKS),
                      random_split(targets, k, n_val=BLOCK_LEN, n_test=BLOCK_LEN)):
            for t in range(N_CLASSES):
                assert role_counts(roles, t) == [100, 20, 20]


def test_block_never_split():
    for k in range(N_BLOCKS):
        roles = block_split(targets, blocks, k, N_BLOCKS)
        for t in range(N_CLASSES):
            for b in range(N_BLOCKS):
                assert len(set(roles[(targets == t) & (blocks == b)])) == 1


def test_every_sample_tested_exactly_once_in_block_cv():
    times_tested = sum((block_split(targets, blocks, k, N_BLOCKS) == "test").astype(int)
                       for k in range(N_BLOCKS))
    assert np.all(times_tested == 1)


def test_random_split_is_reproducible_and_varies_by_fold():
    a = random_split(targets, 3, BLOCK_LEN, BLOCK_LEN)
    assert np.array_equal(a, random_split(targets, 3, BLOCK_LEN, BLOCK_LEN))
    assert not np.array_equal(a, random_split(targets, 4, BLOCK_LEN, BLOCK_LEN))


def test_neighbor_exposure():
    # blok bölmede test bloğunun komşusu eğitimde olamaz (bloklar arası boşluk var)
    assert neighbor_exposure(targets, samples, block_split(targets, blocks, 0, N_BLOCKS)) == 0.0
    # rastgele bölmede test örneklerinin çoğunun bir komşusu eğitimde olur
    assert neighbor_exposure(targets, samples, random_split(targets, 0, BLOCK_LEN, BLOCK_LEN)) > 0.8
