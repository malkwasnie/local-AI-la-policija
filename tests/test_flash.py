"""Detektor migania na sztucznych sekwencjach klatek (bez modeli)."""

import numpy as np

from app.flash import FlashDetector

FPS = 30.0
H, W = 60, 120


def _frame(color_bgr=None, box=(40, 10, 80, 25)):
    """Ciemna klatka z prostokatem swiatla w danym kolorze (albo bez)."""
    f = np.full((H, W, 3), 30, np.uint8)
    if color_bgr is not None:
        x1, y1, x2, y2 = box
        f[y1:y2, x1:x2] = color_bgr
    return f


RED = (0, 0, 255)
BLUE = (255, 0, 0)
ORANGE = (0, 140, 255)  # BGR, hue ok. 16


def _run(frames):
    det = FlashDetector(fps=FPS)
    roi = (0, 0, W, H)
    res = None
    for f in frames:
        res = det.update(1, f, roi)
        det.step()
    return res


def test_miganie_czerwono_niebieskie():
    # 2,5 Hz: 6 klatek czerwony, 6 niebieski, na przemian z przerwami.
    seq = []
    for i in range(40):
        phase = (i // 6) % 4
        seq.append(_frame(RED if phase == 0 else BLUE if phase == 2 else None))
    res = _run(seq)
    assert res.flashing
    assert res.score > 0.6
    x1, y1, x2, y2 = res.lightbar_box
    assert 35 <= x1 <= 45 and 75 <= x2 <= 85 and 5 <= y1 <= 15 and 20 <= y2 <= 30


def test_stale_czerwone_nie_miga():
    res = _run([_frame(RED) for _ in range(40)])
    assert not res.flashing
    assert res.score == 0.0


def test_pomaranczowy_kierunkowskaz_nie_miga():
    seq = [_frame(ORANGE if (i // 10) % 2 == 0 else None) for i in range(40)]
    res = _run(seq)
    assert not res.flashing


def test_czarne_nie_miga():
    res = _run([np.zeros((H, W, 3), np.uint8) for _ in range(40)])
    assert not res.flashing


def test_stale_swiatlo_z_szumem_nie_miga():
    rng = np.random.default_rng(0)
    seq = []
    for _ in range(40):
        f = _frame(RED).astype(np.int16) + rng.integers(-10, 10, (H, W, 3))
        seq.append(np.clip(f, 0, 255).astype(np.uint8))
    assert not _run(seq).flashing


def test_za_krotka_historia_nie_alarmuje():
    seq = [_frame(RED if i % 2 == 0 else None) for i in range(3)]
    assert not _run(seq).flashing


def test_odbicie_w_fazie_jest_tlumione():
    det = FlashDetector(fps=FPS)
    roi = (0, 0, W, H)
    for i in range(40):
        on = (i // 6) % 2 == 0
        det.update(1, _frame(BLUE if on else None), roi)  # zrodlo: duza plama
        det.update(2, _frame(BLUE if on else None, box=(50, 12, 62, 18)), roi)  # odbicie: mala plama
        det.step()
    assert det.reflections([1, 2]) == {2}


def test_niezalezne_migania_nie_sa_tlumione():
    det = FlashDetector(fps=FPS)
    roi = (0, 0, W, H)
    for i in range(40):
        det.update(1, _frame(BLUE if (i // 6) % 2 == 0 else None), roi)
        det.update(2, _frame(RED if (i // 4) % 3 == 0 else None), roi)
        det.step()
    assert det.reflections([1, 2]) == set()


def test_zmiana_ekspozycji_calej_sceny_nie_miga():
    """Cala klatka na przemian niebieskawa i ciemna: to otoczenie, nie lightbar."""
    det = FlashDetector(fps=FPS)
    full_h, full_w = 120, 240
    roi = (60, 30, 180, 90)
    res = None
    for i in range(40):
        on = (i // 6) % 2 == 0
        f = np.full((full_h, full_w, 3), 30, np.uint8)
        if on:
            f[:] = BLUE
        det.set_frame(f)
        x1, y1, x2, y2 = roi
        res = det.update(1, f[y1:y2, x1:x2], roi)
        det.step()
    assert not res.flashing


def test_lightbar_na_tle_sceny_nadal_miga():
    det = FlashDetector(fps=FPS)
    full_h, full_w = 120, 240
    roi = (60, 30, 180, 90)
    res = None
    for i in range(40):
        on = (i // 6) % 2 == 0
        f = np.full((full_h, full_w, 3), 30, np.uint8)
        if on:
            f[40:55, 100:140] = BLUE  # lightbar w obszarze pojazdu
            f[100:102, 0:10] = BLUE  # slaba poswiata poza pojazdem
        det.set_frame(f)
        x1, y1, x2, y2 = roi
        res = det.update(1, f[y1:y2, x1:x2], roi)
        det.step()
    assert res.flashing


def test_belka_naprzemienna_lewa_prawa_tylko_z_polowami(monkeypatch):
    """Niebieskie lampy migaja naprzemiennie lewa/prawa: suma w obszarze stala, miganie
    widac dopiero w sygnalach polowek (FLASH_HALVES=1)."""
    import numpy as np

    import app.flash as fl

    def score(flag):
        monkeypatch.setattr(fl, "FLASH_HALVES", flag)
        det = fl.FlashDetector(fps=30.0)
        best = 0.0
        for i in range(40):
            roi = np.full((32, 64, 3), 40, np.uint8)
            if (i // 4) % 2 == 0:
                roi[4:12, 4:28] = (255, 0, 0)
            else:
                roi[4:12, 36:60] = (255, 0, 0)
            frame = np.full((90, 160, 3), 40, np.uint8)
            det.set_frame(frame)
            best = max(best, det.update(1, roi, (0, 0, 64, 32)).score)
            det.step()
        return best

    assert score(False) == 0.0
    assert score(True) >= fl.SCORE_THRESHOLD
