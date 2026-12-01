"""Format rekordu JSONL, histereza i przypisanie lightbara (bez modeli)."""

import json

from app.pipeline import Hysteresis, assign_lightbars, build_record


def test_rekord_bez_alarmu():
    rec = build_record(5, [])
    assert rec == {"frame": 5, "emergency_active": False, "vehicles": []}
    assert json.loads(json.dumps(rec)) == rec


def test_rekord_z_pojazdem_piksele_int():
    rec = build_record(
        7,
        [{"confidence": 0.934, "box_2d": [10.4, 20.6, 100.2, 80.9], "lightbar_box_2d": [30.0, 21.2, 60.7, 30.1]}],
    )
    assert rec["emergency_active"] is True
    v = rec["vehicles"][0]
    assert v == {"confidence": 0.93, "box_2d": [10, 21, 100, 81], "lightbar_box_2d": [30, 21, 61, 30]}
    assert all(isinstance(x, int) for x in v["box_2d"] + v["lightbar_box_2d"])
    assert list(v) == ["confidence", "box_2d", "lightbar_box_2d"]


def test_histereza_wlacza_szybko_gasi_wolno():
    h = Hysteresis(on_frames=3, off_frames=10)
    assert [h.update(1, f, True) for f in range(3)] == [False, False, True]
    # 10 klatek bez migania: nadal aktywny; 11. gasi.
    out = [h.update(1, f, False) for f in range(3, 14)]
    assert all(out[:10]) and not out[10]


def test_histereza_pojedynczy_blysk_nie_wlacza():
    h = Hysteresis(on_frames=3, off_frames=10)
    seq = [True, False, True, False, True, False]
    assert not any(h.update(1, f, x) for f, x in enumerate(seq))


def test_przypisanie_lightbara_do_gornej_czesci():
    vehicles = {1: [100, 100, 300, 300], 2: [400, 100, 600, 300]}
    dets = [([150, 105, 250, 130], 0, 0.8),  # dach pojazdu 1
            ([450, 270, 550, 290], 0, 0.9)]  # dol pojazdu 2: odrzucone
    out = assign_lightbars(vehicles, dets)
    assert set(out) == {1}
    assert out[1][1] == 0
