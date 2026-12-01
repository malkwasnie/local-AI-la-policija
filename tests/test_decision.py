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
            assert set(v) == {"confidence", "box_2d", "lightbar_box_2d"}
    assert first_flash is not None and first_alarm is not None
    assert first_alarm - first_flash == decision.ON_FRAMES - 1
    a = active[1]
    assert a["type"] is None and a["score"] >= decision.FLASH_ON and a["held"] is False
    # Ramka migania lezy w gornej czesci pojazdu.
    lx1, ly1, lx2, ly2 = a["lightbar_box_2d"]
    assert 200 <= lx1 < lx2 <= 400 and 100 <= ly1 < ly2 <= 180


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
