"""Detektor migania na sztucznych sekwencjach klatek (bez modeli)."""

import numpy as np

from app.flash import TOP_FRACTION, FlashDetector, roof_roi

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


def _box_for_roi(roi):
    """Ramka pojazdu, dla ktorej roof_roi(service=False) daje dokladnie roi."""
    x1, y1, x2, y2 = roi
    return [x1, y1, x2, y1 + (y2 - y1) / TOP_FRACTION]


FULL = _box_for_roi((0, 0, W, H))


def _run(frames):
    det = FlashDetector(fps=FPS)
    res = None
    for i, f in enumerate(frames):
        t = i / FPS
        res = det.update(1, f, FULL, t)
        det.step(t, 1.0)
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
    for i in range(40):
        on = (i // 6) % 2 == 0
        t = i / FPS
        det.update(1, _frame(BLUE if on else None), FULL, t)  # zrodlo: duza plama
        det.update(2, _frame(BLUE if on else None, box=(50, 12, 62, 18)), FULL, t)  # odbicie: mala plama
        det.step(t, 1.0)
    assert det.reflections([1, 2]) == {2}


def test_niezalezne_migania_nie_sa_tlumione():
    det = FlashDetector(fps=FPS)
    for i in range(40):
        t = i / FPS
        det.update(1, _frame(BLUE if (i // 6) % 2 == 0 else None), FULL, t)
        det.update(2, _frame(RED if (i // 4) % 3 == 0 else None), FULL, t)
        det.step(t, 1.0)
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
        res = det.update(1, f, _box_for_roi(roi), i / FPS)
        assert res.roi_box == roi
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
        res = det.update(1, f, _box_for_roi(roi), i / FPS)
        assert res.roi_box == roi
    assert res.flashing


def test_belka_naprzemienna_lewa_prawa_tylko_z_pasami(monkeypatch):
    """Niebieskie lampy migaja naprzemiennie lewa/prawa: suma w obszarze stala, miganie
    widac dopiero w sygnalach pasow (FLASH_STRIPS > 1)."""
    import app.flash as fl

    def score(strips):
        monkeypatch.setattr(fl, "FLASH_STRIPS", strips)
        det = fl.FlashDetector(fps=30.0)
        best = 0.0
        for i in range(40):
            frame = np.full((90, 160, 3), 40, np.uint8)
            if (i // 4) % 2 == 0:
                frame[4:12, 4:28] = (255, 0, 0)
            else:
                frame[4:12, 36:60] = (255, 0, 0)
            det.set_frame(frame)
            best = max(best, det.update(1, frame, _box_for_roi((0, 0, 64, 32)), i / 30.0).score)
        return best

    assert score(1) == 0.0
    assert score(2) >= fl.SCORE_THRESHOLD
    assert score(6) >= fl.SCORE_THRESHOLD


# Pojazd z boku: dluga niska ramka 4:1 na klatce 640x360.
SIDE_H, SIDE_W = 360, 640
SIDE_BOX = [100.0, 100.0, 500.0, 200.0]
LAMPS_X = [(110, 150), (210, 250), (310, 350), (410, 450)]


def _side_frame(i, lamp_y=(105, 115), period=4):
    """Cztery niebieskie lampy wzdluz dachu, 0 i 2 na przemian z 1 i 3 (suma stala)."""
    f = np.full((SIDE_H, SIDE_W, 3), 30, np.uint8)
    f[100:200, 100:500] = (90, 90, 90)  # karoseria
    phase = (i // period) % 2
    y1, y2 = lamp_y
    for k, (x1, x2) in enumerate(LAMPS_X):
        if k % 2 == phase:
            f[y1:y2, x1:x2] = BLUE
    return f


def _run_side(frame_fn, service, n=40, box=SIDE_BOX):
    det = FlashDetector(fps=FPS)
    res, best = None, 0.0
    for i in range(n):
        t = i / FPS
        f = frame_fn(i)
        det.set_frame(f)
        res = det.update(7, f, box, t, service=service)
        best = max(best, res.score)
        det.step(t, 1.0)
    return res, best, det


def test_bok_lampy_naprzemienne_wzdluz_dachu_migaja():
    res, _, det = _run_side(_side_frame, service=False)
    assert res.flashing
    # Suma niebieskiego w obszarze jest stala: miganie tylko z pasow.
    assert np.ptp(det.signal(7, "blue")) < 1e-6


def test_bok_lampy_nad_ramka_tylko_dla_sluzby():
    above = lambda i: _side_frame(i, lamp_y=(82, 92))  # ponad gorna krawedzia ramki (y1=100)
    res, _, _ = _run_side(above, service=True)
    assert res.flashing
    assert res.roi_box == roof_roi(SIDE_BOX, (SIDE_H, SIDE_W), True)
    assert res.roi_box[1] < 82
    _, best, _ = _run_side(above, service=False)
    assert best == 0.0


def test_bok_staly_czerwony_pas_wzdluz_dachu_nie_miga():
    rng = np.random.default_rng(1)

    def frame(i):
        f = np.full((SIDE_H, SIDE_W, 3), 30, np.uint8)
        f[104:114, 105:495] = RED
        f = f.astype(np.int16) + rng.integers(-10, 10, f.shape)
        return np.clip(f, 0, 255).astype(np.uint8)

    jitter = lambda i: [b + (i % 3) - 1 for b in SIDE_BOX]
    det = FlashDetector(fps=FPS)
    best = 0.0
    for i in range(40):
        f = frame(i)
        det.set_frame(f)
        best = max(best, det.update(1, f, jitter(i), i / FPS, service=True).score)
    assert best == 0.0


def test_bok_pomaranczowy_kierunkowskaz_nie_miga():
    def frame(i):
        f = np.full((SIDE_H, SIDE_W, 3), 30, np.uint8)
        if (i // 10) % 2 == 0:
            f[110:130, 100:130] = ORANGE
        return f

    _, best, _ = _run_side(frame, service=True)
    assert best == 0.0


def test_przerwa_w_czasie_nie_skleja_historii():
    det = FlashDetector(fps=FPS)
    seq = [_frame(RED if (i // 4) % 2 == 0 else None) for i in range(30)]
    res = None
    for i, f in enumerate(seq[:20]):
        res = det.update(1, f, FULL, i / FPS)
    assert res.flashing
    # Krotka przerwa (0,2 s) nie kasuje historii.
    t0 = 19 / FPS + 0.2
    det.update(1, seq[20], FULL, t0)
    assert len(det.signal(1, "red")) > 20
    # Przerwa 0,5 s: historia od nowa, kilka probek nie wystarcza do alarmu.
    t1 = t0 + 0.5
    for k, f in enumerate(seq[21:24]):
        res = det.update(1, f, FULL, t1 + k / FPS)
    assert len(det.signal(1, "red")) == 3
    assert not res.flashing


def test_step_usuwa_stare_tracki():
    det = FlashDetector(fps=FPS)
    det.update(1, _frame(RED), FULL, 0.0)
    det.update(2, _frame(RED), FULL, 1.0)
    det.step(1.5, max_age_s=1.0)
    assert set(det.tracks) == {2}


def test_lightbar_box_obejmuje_cala_belke():
    # Lampy rozne: skrajne niskie (2 px), srodkowe wysokie; globalny prog .5*max
    # zmiennosci dawal ramke tylko srodkowych lamp (x ok. 210..348).
    def frame(i):
        f = np.full((SIDE_H, SIDE_W, 3), 30, np.uint8)
        phase = (i // 4) % 2
        for k, (x1, x2) in enumerate(LAMPS_X):
            if k % 2 == phase:
                if k in (0, 3):
                    f[106:108, x1 + 5:x2 - 5] = BLUE
                else:
                    f[104:114, x1:x2] = BLUE
        return f

    res, _, _ = _run_side(frame, service=True)
    assert res.flashing
    x1, y1, x2, y2 = res.lightbar_box
    assert 105 <= x1 <= 125 and 435 <= x2 <= 455
    assert 95 <= y1 <= 108 and 108 <= y2 <= 122


def _blip_frames(lamp, on_frames, n=14):
    """Klatki 32x80; ramka (0, 0, 32, 80) daje obszar 32x32 bez skalowania (pas = 5-6 kolumn)."""
    out = []
    for i in range(n):
        f = np.full((80, 32, 3), 30, np.uint8)
        if i in on_frames:
            x1, y1, x2, y2 = lamp
            f[y1:y2, x1:x2] = RED
        out.append(f)
    return out


def _run_blip(frames):
    det = FlashDetector(fps=FPS)
    res = None
    for i, f in enumerate(frames):
        res = det.update(1, f, [0, 0, 32, 80], i / FPS)
    return res


def test_blysk_kilku_pikseli_w_pasie_nie_miga(monkeypatch):
    # 1.mp4: bialo-czerwona barierka wykryta jako pojazd; 2 czerwone piksele weszly w skrajny pas
    # na 3 klatki (drganie ramki) = 2 przejscia i amplituda 0,01 pasa -> ocena 0,59 przez cale okno.
    import app.flash as flash_mod

    frames = _blip_frames((1, 20, 2, 23), on_frames={5, 6, 7})  # 3 piksele w pasie 0
    monkeypatch.setattr(flash_mod, "STRIP_MIN_PX", 0.0)
    assert _run_blip(frames).flashing  # bez progu pikseli pasa: falszywe miganie
    monkeypatch.undo()
    assert not _run_blip(frames).flashing  # domyslny prog


def test_mala_lampa_w_pasie_nadal_miga():
    # Lampa 3x3 = 9 pikseli (ponizej progu calego obszaru 0,01 * 1024), miga co 3 klatki.
    frames = _blip_frames((1, 2, 4, 5), on_frames={i for i in range(30) if (i // 3) % 2 == 0}, n=30)
    assert _run_blip(frames).flashing
