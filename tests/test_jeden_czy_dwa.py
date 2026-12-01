import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "jcd", Path(__file__).resolve().parent.parent / "scripts/jeden_czy_dwa.py")
jcd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jcd)


def test_letterbox_16_9_do_640():
    img = np.zeros((1080, 1920, 3), np.uint8)
    out, ratio, px, py = jcd.letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert abs(ratio - 1 / 3) < 1e-6
    assert px == 0 and py == 140  # 640 - 360 = 280 -> 140 z gory i z dolu
    assert (out[0, 0] == 114).all()


def _wyjscie(nc, wiersze):
    """wiersze: (cx, cy, w, h, klasa, wynik) w przestrzeni letterboxa."""
    out = np.zeros((1, 4 + nc, len(wiersze)), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(wiersze):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + c, i] = s
    return out


def test_dekoduj_przelicza_na_klatke():
    # klatka 1920x1080, letterbox 640: ratio 1/3, pad_y 140
    out = _wyjscie(2, [(320, 320, 60, 30, 1, 0.9)])
    d = jcd.dekoduj(out, 1 / 3, 0, 140, 1920, 1080)
    assert len(d) == 1
    c, s, b = d[0]
    assert c == 1 and abs(s - 0.9) < 1e-6
    assert np.allclose(b, [870, 495, 1050, 585], atol=1e-3)


def test_nms_laczy_nakladajace_i_zostawia_rozlaczne():
    out = _wyjscie(1, [
        (100, 100, 50, 50, 0, 0.9),
        (102, 101, 50, 50, 0, 0.8),   # prawie ta sama ramka -> usuniecie
        (400, 400, 50, 50, 0, 0.7),
    ])
    d = jcd.dekoduj(out, 1.0, 0, 0, 640, 640)
    assert len(d) == 2
    assert sorted(round(x[1], 1) for x in d) == [0.7, 0.9]


def test_dekoduj_prog_odrzuca_slabe():
    out = _wyjscie(1, [(100, 100, 50, 50, 0, 0.1)])
    assert jcd.dekoduj(out, 1.0, 0, 0, 640, 640) == []


def test_rozszerz_ramke_o_15_procent():
    b = jcd.rozszerz_ramke([100, 100, 200, 300], 1000, 1000, 0.15)
    assert b == [92, 85, 208, 315]  # +7,5 px (poziom) i +15 px (pion) na strone, zaokraglone na zewnatrz


def test_rozszerz_ramke_przycieta_do_krawedzi():
    b = jcd.rozszerz_ramke([0, 5, 100, 100], 100, 105, 0.15)
    assert b[0] == 0 and b[1] == 0 and b[2] == 100 and b[3] == 105


def test_ramki_wycinka_na_wspolrzedne_klatki():
    d = jcd.ramki_wycinka_na_klatke([(0, 0.8, [10, 20, 30, 40])], 500, 300)
    assert d == [(0, 0.8, [510, 320, 530, 340])]


def test_wycinek_letterbox_i_powrot_do_klatki():
    # wycinek 200x100 z offsetem (500,300) -> letterbox 640 -> wykrycie -> klatka
    ratio = 640 / 200
    wycinek = np.zeros((100, 200, 3), np.uint8)
    lb, r, px, py = jcd.letterbox(wycinek, 640)
    assert r == ratio and px == 0 and py == 160
    out = _wyjscie(2, [(320, 320, 320, 160, 0, 0.9)])  # polowa wycinka
    d = jcd.dekoduj(out, r, px, py, 200, 100)
    kl = jcd.ramki_wycinka_na_klatke(d, 500, 300)
    assert np.allclose(kl[0][2], [550, 325, 650, 375], atol=1e-3)
