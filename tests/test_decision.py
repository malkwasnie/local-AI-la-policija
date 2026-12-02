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
    for i in range(30 + d.lb_ttl + 20):
        rec, _ = d.step(_frame(i), {1: BOX, 2: [450.0, 100.0, 630.0, 300.0]}, {1: 0.9, 2: 0.8}, None,
                        {1: (2, 0.9), 2: (4, 0.8)}, lightbar_fn=lb)
        recs.append(rec)
        if rec["emergency_active"] and first is None:
            first = i
    assert first is not None
    assert all(c == {1} for c in calls)  # wycinki tylko dla tracku sluzby
    on = [r for r in recs if r["emergency_active"]]
    assert on[0]["vehicles"][0]["lightbar_box_2d"] == [240, 105, 360, 135]
    # Po 30. klatce + LIGHTBAR_TTL_S (w klatkach d.lb_ttl) bez detekcji: pole pominiete, alarm trwa.
    late = recs[30 + d.lb_ttl + 1:]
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
    """Ramka belki z jednej detekcji (klatka 15) nie moze przetrwac dluzej niz LIGHTBAR_TTL_S
    od tej klatki, takze gdy pojazd znika, a alarm trwa z podtrzymania histerezy."""
    d = Decider(FPS, W, H, strict=True)
    lb_box = [240.0, 105.0, 360.0, 135.0]
    det_n = 15
    gone = det_n + d.lb_ttl + 1

    def lb(boxes):
        return {t: ([(lb_box, 0, 0.9)] if d.n == det_n else []) for t in boxes}

    late_boxes = []
    for i in range(gone + 30):
        vis = i < gone
        rec, _ = d.step(_frame(i), {1: BOX} if vis else {}, {1: 0.9} if vis else {}, None,
                        {1: (0, 0.9)} if vis else {}, lightbar_fn=lb)
        if i > det_n + d.lb_ttl and any("lightbar_box_2d" in v for v in rec["vehicles"]):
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


# ---------------------------------------------------------------- sledzenie (KLT) i geometria belki


def _moving_frame(x1: int, y1: int, i: int, tex: np.ndarray) -> np.ndarray:
    """Pojazd z tekstura (do KLT) i niebieska belka na dachu migajaca 4 kl. wl. / 4 kl. wyl."""
    f = np.full((H, W, 3), 40, np.uint8)
    h, w = tex.shape
    f[y1 + 20:y1 + h, x1:x1 + w] = tex[20:, :, None]
    if (i // 4) % 2 == 0:
        f[y1 + 4:y1 + 16, x1 + 60:x1 + 140] = (255, 0, 0)
    return f


def test_przerwy_w_detekcji_ramka_podaza_za_pojazdem():
    """Detekcja gubiona co 3. klatke i raz na 12 klatek (0,4 s) przy ruchu 4 px/klatke:
    alarm trwa bez przerw, box_2d w klatkach bez detekcji z predykcji KLT (blad < 10% szerokosci).
    Zamrozona ramka w dlugiej przerwie odjechalaby o 48 px (24% szerokosci)."""
    rng = np.random.default_rng(0)
    import cv2
    tex = cv2.GaussianBlur(rng.integers(0, 200, (120, 200), dtype=np.uint8), (5, 5), 0)
    d = Decider(FPS, W, H)
    first = None
    gap_errs = []
    for i in range(80):
        x1, y1 = 40 + 4 * i, 120
        true = [x1, y1, x1 + 200, y1 + 120]
        seen = i % 3 != 2 and not 50 <= i < 62
        tr = {1: [float(v) for v in true]} if seen else {}
        rec, active = d.step(_moving_frame(x1, y1, i, tex), tr, {1: 0.9} if seen else {})
        if rec["emergency_active"] and first is None:
            first = i
        if first is not None:
            assert rec["emergency_active"], i
            assert len(rec["vehicles"]) == 1
            b = rec["vehicles"][0]["box_2d"]
            err = max(abs(a - c) for a, c in zip(b, true))
            assert err < 0.1 * 200, (i, b, true)
            if not seen:
                gap_errs.append(err)
                assert active[1]["held"] is True
    assert first is not None and first < 30
    assert len(gap_errs) > 12


def test_lb_mem_skaluje_sie_z_ramka_pojazdu():
    """Belka nad ucieta ramka (srodek 0,1 h nad gorna krawedzia) przypisana do pojazdu; gdy ramka
    pojazdu rosnie 2x, ramka belki skaluje sie razem z nia (ulamki szerokosci i wysokosci)."""
    from app.pipeline import current_lightbars

    d = Decider(FPS, W, H, strict=True)
    flat = np.full((H, W, 3), 40, np.uint8)
    a, b = [200.0, 150.0, 300.0, 250.0], [150.0, 100.0, 350.0, 300.0]
    lb = [220.0, 130.0, 280.0, 150.0]
    d.step(flat, {1: a}, {1: 0.9}, None, {1: (2, 0.9)}, lightbar_fn=lambda bx: {t: [(lb, 0, 0.9)] for t in bx})
    assert d.lb_mem[1][0] == lb
    d.step(flat, {1: b}, {1: 0.9}, None, {1: (2, 0.9)}, lightbar_fn=lambda bx: None)
    assert current_lightbars(d.lb_mem, {1: b}, d.n - 1) == [([190, 60, 310, 100], 0, 0.9)]
    assert decision.project_box(lb, a, b) == [190.0, 60.0, 310.0, 100.0]


def test_assign_lightbars_belka_nad_ramka():
    veh = {1: [100.0, 100.0, 300.0, 300.0]}
    above = ([150.0, 60.0, 250.0, 80.0], 0, 0.9)  # srodek 0,15 h nad ramka
    too_high = ([150.0, 20.0, 250.0, 40.0], 0, 0.9)  # srodek 0,35 h nad ramka
    margin = ([270.0, 110.0, 340.0, 130.0], 0, 0.9)  # srodek x = 305, w marginesie 5%
    assert set(decision.assign_lightbars(veh, [above])) == {1}
    assert decision.assign_lightbars(veh, [too_high]) == {}
    assert set(decision.assign_lightbars(veh, [margin])) == {1}


def test_krawedz_kadru_nie_tnie_sluzby():
    """Pojazd przy lewej krawedzi kadru: bez typu sluzby ocena ograniczona do 0,49 (brak alarmu),
    z typem sluzby (glosy) alarm."""
    box = [0.0, 100.0, 200.0, 300.0]

    def frame(i):
        f = np.full((H, W, 3), 40, np.uint8)
        phase = (i // 4) % 4
        if phase == 0:
            f[110:130, 40:100] = (0, 0, 255)
        elif phase == 2:
            f[110:130, 100:160] = (255, 0, 0)
        return f

    assert decision.touches_edge(box, (H, W, 3))
    plain = Decider(FPS, W, H)
    svc = Decider(FPS, W, H, use_service=True)
    n_plain = n_svc = 0
    for i in range(60):
        n_plain += plain.step(frame(i), {1: box}, {1: 0.9})[0]["emergency_active"]
        n_svc += svc.step(frame(i), {1: box}, {1: 0.9}, None, {1: (2, 0.9)})[0]["emergency_active"]
    assert n_plain == 0
    assert n_svc > 0


def test_ramki_w_kadrze_przy_wyjezdzie_przez_krawedz():
    """Sluzba wyjezdza przez lewa krawedz (detekcja przycieta do x1=0, predykcja KLT ujemna):
    box_2d i lightbar_box_2d zawsze w granicach kadru."""
    import cv2
    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur(rng.integers(0, 200, (120, 200), dtype=np.uint8), (5, 5), 0)
    d = Decider(FPS, W, H, use_service=True)
    got = 0
    for i in range(60):
        x1 = 40 - 3 * i
        f = np.full((H, W, 3), 40, np.uint8)
        xs = max(0, x1)
        f[140:240, xs:max(0, x1 + 200)] = tex[20:, xs - x1:][:, :max(0, x1 + 200) - xs, None]
        if (i // 4) % 2 == 0 and x1 + 140 > 0:
            f[104:116, max(0, x1 + 60):x1 + 140] = (255, 0, 0)
        box = [float(xs), 120.0, float(max(xs + 1, x1 + 200)), 240.0]
        seen = i % 3 != 2
        fn = (lambda bx, k=x1: {t: [([k + 60.0, 104.0, k + 140.0, 116.0], 0, 0.9)] for t in bx}) \
            if seen and i < 10 else None
        rec, _ = d.step(f, {1: box} if seen else {}, {1: 0.9} if seen else {}, None,
                        {1: (2, 0.9)} if seen else None, lightbar_fn=fn)
        for v in rec["vehicles"]:
            got += 1
            for k in ("box_2d", "lightbar_box_2d"):
                if k in v:
                    x1b, y1b, x2b, y2b = v[k]
                    assert 0 <= x1b <= x2b <= W and 0 <= y1b <= y2b <= H, (i, k, v[k])
    assert got > 0
