"""Train/val/test bölmeleri.

İki yöntem, aynı boyutlarda (her sınıftan 100 train / 20 val / 20 test):
  - random_split: örnekler sınıf içinde karıştırılıp bölünür (yazarların yöntemi).
  - block_split:  her sınıfın blokları bütün olarak dağıtılır; bir bloğun tüm
                  örnekleri hep aynı tarafta kalır.

Her ikisi de n_folds kez tekrarlanır. Blok bölmede k. katta k. blok test,
(k+1). blok doğrulama olur; böylece her blok tam bir kez test edilir.
Rastgele bölmede k. kat, k tohumuyla (seed) karıştırılır.

Roller: "train", "val", "test".
"""
import numpy as np

ROLES = ("train", "val", "test")


def block_split(targets, blocks, fold, n_blocks):
    """Blok bölmesi. Dönen dizi her örneğin rolü."""
    targets, blocks = np.asarray(targets), np.asarray(blocks)
    test_block, val_block = fold % n_blocks, (fold + 1) % n_blocks
    roles = np.full(len(blocks), "train", dtype=object)
    roles[blocks == val_block] = "val"
    roles[blocks == test_block] = "test"
    return roles


def random_split(targets, fold, n_val, n_test):
    """Sınıf içinde rastgele bölme. Her sınıftan n_val doğrulama, n_test test örneği."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(fold)
    roles = np.full(len(targets), "train", dtype=object)
    for t in np.unique(targets):
        idx = rng.permutation(np.flatnonzero(targets == t))
        roles[idx[:n_test]] = "test"
        roles[idx[n_test:n_test + n_val]] = "val"
    return roles


def neighbor_exposure(targets, samples, roles):
    """Test örneklerinin kaçının ±1 numaralı komşusu eğitim setinde?

    Örnek numaraları kayıttaki zaman sırasını izliyorsa bu, modelin test örneğinin
    zamanca hemen yanındaki 75 ms'yi eğitimde görmüş olduğu anlamına gelir.
    """
    targets, samples, roles = map(np.asarray, (targets, samples, roles))
    train = set(zip(targets[roles == "train"], samples[roles == "train"]))
    test_mask = roles == "test"
    exposed = [((t, s - 1) in train) or ((t, s + 1) in train)
               for t, s in zip(targets[test_mask], samples[test_mask])]
    return float(np.mean(exposed)) if exposed else 0.0
