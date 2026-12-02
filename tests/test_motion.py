"""KltPredictor (app.motion) na sztucznych klatkach."""

import cv2
import numpy as np

from app.motion import KltPredictor

W, H = 1280, 720


def _texture(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (h, w), dtype=np.uint8), (5, 5), 0)


def _frame(x: int, y: int, tex: np.ndarray) -> np.ndarray:
    f = np.full((H, W, 3), 60, np.uint8)
    f[y:y + tex.shape[0], x:x + tex.shape[1]] = tex[..., None]
    return f


def test_predykcja_przesunietego_obrazu():
    """Tekstura przesunieta o (+12, -6) px: przewidziana ramka przesunieta o tyle samo (+-1 px),
    mimo zmniejszenia klatki 1280 -> 640 do KLT."""
    tex = _texture(160, 240)
    k = KltPredictor()
    box = [300.0, 300.0, 540.0, 460.0]
    assert k.predict(_frame(300, 300, tex)) == {}
    k.update({1: box})
    pred = k.predict(_frame(312, 294, tex))
    assert np.allclose(pred[1], [312, 294, 552, 454], atol=1.0)
    assert k.valid[1]


def test_brak_tekstury_ramka_zostaje():
    """Jednolita ramka (brak cech): brak predykcji ruchu, ramka bez zmian."""
    k = KltPredictor()
    flat = np.full((H, W, 3), 60, np.uint8)
    k.predict(flat)
    k.update({1: [100.0, 100.0, 300.0, 200.0]})
    assert k.predict(flat)[1] == [100.0, 100.0, 300.0, 200.0]
    assert not k.valid[1]


def test_predykcja_przez_kilka_klatek_bez_detekcji():
    """Detekcja tylko w pierwszej klatce, potem 10 klatek samej predykcji (ruch 5 px/klatke)."""
    tex = _texture(120, 200, seed=1)
    k = KltPredictor()
    k.predict(_frame(100, 200, tex))
    k.update({7: [100.0, 200.0, 300.0, 320.0]})
    for i in range(1, 11):
        pred = k.predict(_frame(100 + 5 * i, 200, tex))
    assert abs(pred[7][0] - 150) <= 2 and abs(pred[7][1] - 200) <= 2


def test_forget_inherit():
    k = KltPredictor()
    k.predict(np.full((H, W, 3), 60, np.uint8))
    k.update({1: [0.0, 0.0, 50.0, 50.0]})
    k.inherit(1, 2)
    assert 1 not in k.boxes and k.boxes[2] == [0.0, 0.0, 50.0, 50.0]
    k.forget(2)
    assert k.boxes == {} and k.points == {}
