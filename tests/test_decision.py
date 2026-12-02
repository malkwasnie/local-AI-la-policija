"""Decider.step na sztucznych klatkach (bez modeli)."""

import numpy as np

import app.decision as decision
from app.decision import Decider

FPS = 30.0
W, H = 640, 360
BOX = [200.0, 100.0, 400.0, 300.0]  # pojazd; gorne 40% = y 100..180


def _frame(i: int) -> np.ndarray:
    f = np.full((H, W, 3), 40, np.uint8)
    phase = (i // 4) % 4  # 4 klatki czerwony, 4 przerwa, 4 niebieski, 4 przerwa
    if phase == 0:
        f[110:130, 240:300] = (0, 0, 255)
    elif phase == 2:
        f[110:130, 300:360] = (255, 0, 0)
    return f


def test_decider_wlacza_alarm_po_on_frames():
    d = Decider(FPS, W, H)
    first_flash = None
    first_alarm = None
    active = {}
    for i in range(60):
        rec, active = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, None)
        assert set(rec) == {"frame", "emergency_active", "vehicles"}
        st = d.hyst.states.get(1)
        if first_flash is None and st is not None and st.flash_streak == 1:
            first_flash = i
        if rec["emergency_active"] and first_alarm is None:
            first_alarm = i
            v = rec["vehicles"][0]
            assert v["box_2d"] == [200, 100, 400, 300]
            assert set(v) == {"confidence", "box_2d"}  # bez detektora belki pole pominiete
    assert first_flash is not None and first_alarm is not None
    assert first_alarm - first_flash == decision.ON_FRAMES - 1
    a = active[1]
    assert a["type"] is None and a["score"] >= decision.FLASH_ON and a["held"] is False
    assert a["lightbar_box_2d"] is None


def test_decider_ciemna_scena_bez_alarmu():
    d = Decider(FPS, W, H)
    for i in range(40):
        rec, _ = d.step(np.zeros((H, W, 3), np.uint8), {1: BOX}, {1: 0.9}, None, None)
        assert not rec["emergency_active"]


def test_decider_zwykle_auto_z_detektorem_sluzb():
    d = Decider(FPS, W, H, use_service=True)
    for i in range(60):
        rec, _ = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, [(BOX, 4, 0.9)])
        assert not rec["emergency_active"]
    # Ten sam obraz, ale typ pogotowie: alarm i typ w active.
    d = Decider(FPS, W, H, use_service=True)
    got = False
    for i in range(60):
        rec, active = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, [(BOX, 2, 0.9)] if i % 3 == 0 else None)
        if rec["emergency_active"]:
            got = True
            assert active[1]["type"] == "POGOTOWIE"
    assert got


# ---------------------------------------------------------------- tryb pojazdy (strict)


def test_strict_klasa_4_nigdy_nie_alarmuje_nawet_z_belka():
    """Zwykly samochod (klasa 4) migajacy i ze swiecaca belka z detektora: brak alarmu i brak wycinka."""
    d = Decider(FPS, W, H, strict=True)
    calls = []

    def lb(boxes):
        calls.append(boxes)
        return {t: [([240, 105, 360, 135], 0, 0.95)] for t in boxes}

    for i in range(60):
        rec, _ = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, {1: (4, 0.9)}, lightbar_fn=lb)
        assert not rec["emergency_active"]
    assert calls == []  # brak sluzb w kadrze: detektor belki nie wywolany
    # Pelna lista detekcji belki z calej klatki (DL Streamer) tez nie trafia do klasy 4.
    d = Decider(FPS, W, H, strict=True)
    for i in range(60):
        rec, _ = d.step(_frame(i), {1: BOX}, {1: 0.9}, [([240, 105, 360, 135], 0, 0.95)], {1: (4, 0.9)})
        assert not rec["emergency_active"]
    assert 1 not in d.lb_mem


def test_strict_sluzba_belka_tylko_z_detekcji():
    d = Decider(FPS, W, H, strict=True)
    calls = []
    lb_box = [240.0, 105.0, 360.0, 135.0]

    def lb(boxes):
        calls.append(set(boxes))
        # Belka tylko w klatkach 0..29, potem detektor nic nie widzi.
        return {t: ([(lb_box, 0, 0.9)] if d.n < 30 else []) for t in boxes}

    first = None
    recs = []
    for i in range(60):
        rec, _ = d.step(_frame(i), {1: BOX, 2: [450.0, 100.0, 630.0, 300.0]}, {1: 0.9, 2: 0.8}, None,
                        {1: (2, 0.9), 2: (4, 0.8)}, lightbar_fn=lb)
        recs.append(rec)
        if rec["emergency_active"] and first is None:
            first = i
    assert first is not None
    assert all(c == {1} for c in calls)  # wycinki tylko dla tracku sluzby
    on = [r for r in recs if r["emergency_active"]]
    assert on[0]["vehicles"][0]["lightbar_box_2d"] == [240, 105, 360, 135]
    # Po 30. klatce + LIGHTBAR_TTL bez detekcji: pole pominiete, alarm (miganie) trwa.
    late = recs[30 + decision.LIGHTBAR_TTL + 1:]
    assert any(r["emergency_active"] for r in late)
    assert all("lightbar_box_2d" not in v for r in late for v in r["vehicles"])


def test_strict_ttal_jak_w_trybie_coco():
    """Ten sam film, typ sluzby od pierwszej klatki: pierwszy alarm w tej samej klatce co bez bramki."""
    def first_alarm(dec, **kw):
        for i in range(60):
            rec, _ = dec.step(_frame(i), {1: BOX}, {1: 0.9}, None, **kw)
            if rec["emergency_active"]:
                return i
    assert first_alarm(Decider(FPS, W, H)) == first_alarm(Decider(FPS, W, H, strict=True),
                                                          service_dets={1: (0, 0.9)})


def test_strict_glosy_przechodza_na_zwykly_konczy_alarm():
    """Track aktywny jako sluzba, potem glosowanie przechodzi na klase 4: alarm gasnie od razu,
    bez podtrzymania przez histereze."""
    d = Decider(FPS, W, H, strict=True)
    on = None
    for i in range(40):
        rec, _ = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, {1: (0, 0.9)})
        if rec["emergency_active"]:
            on = i
    assert on is not None
    for i in range(40, 120):
        rec, _ = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, {1: (4, 0.9)})
        if not d.votes.is_service(1):
            assert not rec["emergency_active"]


def test_wiek_ramki_belki_od_detekcji():
    """Ramka belki z jednej detekcji (klatka 15) nie moze przetrwac dluzej niz LIGHTBAR_TTL
    od tej klatki, takze gdy pojazd znika, a alarm trwa z podtrzymania histerezy."""
    d = Decider(FPS, W, H, strict=True)
    lb_box = [240.0, 105.0, 360.0, 135.0]
    det_n = 15
    gone = det_n + decision.LIGHTBAR_TTL + 1

    def lb(boxes):
        return {t: ([(lb_box, 0, 0.9)] if d.n == det_n else []) for t in boxes}

    late_boxes = []
    for i in range(60):
        vis = i < gone
        rec, _ = d.step(_frame(i), {1: BOX} if vis else {}, {1: 0.9} if vis else {}, None,
                        {1: (0, 0.9)} if vis else {}, lightbar_fn=lb)
        if i > det_n + decision.LIGHTBAR_TTL and any("lightbar_box_2d" in v for v in rec["vehicles"]):
            late_boxes.append(i)
    assert late_boxes == []


def test_belka_z_detektora_zapasowego_daje_ramke_bez_premii():
    """Klasa 2 (detektor zapasowy, bez stanu wl./wyl.): ramka w lightbar_box_2d pojazdu w alarmie,
    ale ocena migania i pierwszy alarm jak bez detektora belki (brak premii LIGHTBAR_BOOST)."""
    lb_box = [240.0, 105.0, 360.0, 135.0]

    def run(cls):
        d = Decider(FPS, W, H, strict=True)
        recs = []
        for i in range(40):
            rec, act = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, {1: (0, 0.9)},
                              lightbar_fn=(lambda boxes: {t: [(lb_box, cls, 0.9)] for t in boxes}) if cls is not None else None)
            recs.append((rec, act))
        return recs

    z2, bez = run(2), run(None)
    first = [next(i for i, (r, _) in enumerate(x) if r["emergency_active"]) for x in (z2, bez)]
    assert first[0] == first[1]
    on = [r for r, _ in z2 if r["emergency_active"]]
    assert on and all(v["lightbar_box_2d"] == [240, 105, 360, 135] for r in on for v in r["vehicles"])
    for (_, a), (_, b) in zip(z2, bez):
        for t in a.keys() & b.keys():
            assert a[t]["score"] == b[t]["score"]


def test_belka_wylaczona_bez_ramki_domyslnie(monkeypatch):
    lb_box = [240.0, 105.0, 360.0, 135.0]

    def boxes_for(classes):
        monkeypatch.setattr(decision, "LIGHTBAR_BOX_CLASSES", classes)
        d = Decider(FPS, W, H, strict=True)
        out = []
        for i in range(40):
            rec, _ = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, {1: (0, 0.9)},
                            lightbar_fn=lambda boxes: {t: [(lb_box, 1, 0.3)] for t in boxes})
            out += [v.get("lightbar_box_2d") for v in rec["vehicles"]]
        return out

    assert boxes_for({0, 2}) and all(b is None for b in boxes_for({0, 2}))
    assert all(b == [240, 105, 360, 135] for b in boxes_for({0, 1, 2}))


def test_ramka_belki_z_migania(monkeypatch):
    """LIGHTBAR_FLASH_BOX=1: bez detekcji belki lightbar_box_2d to obszar migajacych pikseli
    (w gornej czesci ramki pojazdu); domyslnie wylaczone. Detekcja belki ma pierwszenstwo."""
    def boxes(flag, lb_fn=None):
        monkeypatch.setattr(decision, "LIGHTBAR_FLASH_BOX", flag)
        d = Decider(FPS, W, H, strict=True)
        out = []
        for i in range(40):
            rec, _ = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, {1: (0, 0.9)}, lightbar_fn=lb_fn)
            out += [v.get("lightbar_box_2d") for v in rec["vehicles"]]
        return out

    assert boxes(False) and all(b is None for b in boxes(False))
    got = [b for b in boxes(True) if b is not None]
    assert got
    for x1, y1, x2, y2 in got:
        # Migajace pola: x 240..360, y 110..130; ROI to gorne 40% ramki (y 100..180).
        assert BOX[0] <= x1 < x2 <= BOX[2] and BOX[1] <= y1 < y2 <= BOX[1] + 0.4 * (BOX[3] - BOX[1])
        assert x1 < 360 and x2 > 240 and y1 < 130 and y2 > 110  # na migajacych polach
    det = [240.0, 105.0, 360.0, 115.0]
    withdet = boxes(True, lambda b: {t: [(det, 0, 0.9)] for t in b})
    assert all(b == [240, 105, 360, 115] for b in withdet if b is not None)


def test_alarm_z_belki_bez_migania(monkeypatch):
    """LIGHTBAR_ALARM=1 (strict): swiecaca belka w >= K z M ostatnich wywolan daje alarm
    na tracku sluzby bez migania; belka wylaczona i track zwykly nie daja."""
    still = np.full((H, W, 3), 40, np.uint8)
    lb_box = [240.0, 105.0, 360.0, 135.0]

    def alarms(flag, cls=0, typ=0, conf=0.9):
        monkeypatch.setattr(decision, "LIGHTBAR_ALARM", flag)
        d = Decider(FPS, W, H, strict=True)
        out = 0
        for i in range(40):
            fn = (lambda b: {t: [(lb_box, cls, conf)] for t in b}) if i % 2 == 0 else (lambda b: None)
            rec, _ = d.step(still, {1: BOX}, {1: 0.9}, None, {1: (typ, 0.9)}, lightbar_fn=fn)
            out += rec["emergency_active"]
        return out

    assert alarms(False) == 0
    on = alarms(True)
    assert on > 0
    assert alarms(True, cls=1) == 0
    assert alarms(True, conf=0.3) == 0
    assert alarms(True, typ=4) == 0


def test_wygladzanie_ramki_belki(monkeypatch):
    """LIGHTBAR_EMA=0,5: druga detekcja przesunieta o 10 px daje ramke w polowie drogi."""
    monkeypatch.setattr(decision, "LIGHTBAR_EMA", 0.5)
    d = Decider(FPS, W, H, strict=True)
    boxes = [[240.0, 105.0, 360.0, 135.0], [250.0, 105.0, 370.0, 135.0]]
    for i in range(2):
        d.step(_frame(i), {1: BOX}, {1: 0.9}, None, {1: (0, 0.9)},
               lightbar_fn=lambda b, k=i: {t: [(boxes[k], 0, 0.9)] for t in b})
    assert d.lb_mem[1][0] == [245.0, 105.0, 365.0, 135.0]


def test_ramka_z_migania_za_wysoka_odrzucona(monkeypatch):
    """Ramka z migania wyzsza niz LIGHTBAR_FLASH_MAX_H wysokosci pojazdu (odblask) nie trafia do pola."""
    monkeypatch.setattr(decision, "LIGHTBAR_FLASH_BOX", True)
    monkeypatch.setattr(decision, "LIGHTBAR_FLASH_MAX_H", 0.05)  # migajace pole ma 20 px z 200
    d = Decider(FPS, W, H, strict=True)
    got = []
    for i in range(40):
        rec, _ = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, {1: (0, 0.9)})
        got += [v.get("lightbar_box_2d") for v in rec["vehicles"]]
    assert got and all(b is None for b in got)


def test_ramka_z_migania_za_nisko_odrzucona(monkeypatch):
    """Srodek ramki z migania nizej niz LIGHTBAR_FLASH_MAX_Y wysokosci pojazdu (swiatla stop) - bez pola."""
    monkeypatch.setattr(decision, "LIGHTBAR_FLASH_BOX", True)
    monkeypatch.setattr(decision, "LIGHTBAR_FLASH_MAX_Y", 0.05)  # migajace pole: srodek ok. 0,1 wysokosci
    d = Decider(FPS, W, H, strict=True)
    got = []
    for i in range(40):
        rec, _ = d.step(_frame(i), {1: BOX}, {1: 0.9}, None, {1: (0, 0.9)})
        got += [v.get("lightbar_box_2d") for v in rec["vehicles"]]
    assert got and all(b is None for b in got)
