import numpy as np
import pytest

from bnn_ref import binary_layer, dot_pm1, dot_words, dot_xnor_popcount, pack_pm1


@pytest.mark.parametrize("n", [32, 64, 256, 1024])
def test_xnor_popcount_equals_pm1_dot(n):
    rng = np.random.default_rng(n)
    for _ in range(50):
        a, w = rng.choice([-1, 1], n), rng.choice([-1, 1], n)
        assert dot_xnor_popcount(pack_pm1(a), pack_pm1(w)) == dot_pm1(a, w)


def test_extremes():
    ones = np.ones(64)
    assert dot_xnor_popcount(pack_pm1(ones), pack_pm1(ones)) == 64
    assert dot_xnor_popcount(pack_pm1(ones), pack_pm1(-ones)) == -64


@pytest.mark.parametrize("word_w", [32, 64, 128])
def test_wide_words_give_the_same_dot(word_w):
    rng = np.random.default_rng(word_w)
    a, w = rng.choice([-1, 1], 256), rng.choice([-1, 1], 256)
    pa, pw = pack_pm1(a), pack_pm1(w)              # 32-bit words, element 0 = bit 0
    k = word_w // 32
    wide = lambda p: [sum(p[i + j] << (32 * j) for j in range(k)) for i in range(0, len(p), k)]
    assert dot_words(wide(pa), wide(pw), word_w) == dot_pm1(a, w)


def test_binary_layer_sign_activation():
    rng = np.random.default_rng(3)
    a = rng.choice([-1, 1], 64)
    ws = [rng.choice([-1, 1], 64) for _ in range(8)]
    thresh = [0, 4, -4, 10, -10, 64, -64, 2]
    dots, bits = binary_layer(pack_pm1(a), [pack_pm1(w) for w in ws], thresh, 32)
    for j, w in enumerate(ws):
        assert dots[j] == dot_pm1(a, w)
        assert ((bits >> j) & 1) == (dot_pm1(a, w) >= thresh[j])
