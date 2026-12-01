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


def test_tlumienie_pojazdu_zaslaniajacego_migajacy():
    from app.pipeline import suppress_overlaps

    karetka = ([400, 100, 600, 400], (500, 120), 0.8)
    # Auto z przodu: duza ramka obejmuje karetke, "miga" ten sam obszar.
    auto = ([300, 250, 900, 700], (510, 280), 0.7)
    assert suppress_overlaps({1: karetka, 2: auto}) == {2}


def test_przejecie_historii_po_zmianie_numeru():
    from app.pipeline import Hysteresis, match_lost_tracks

    h = Hysteresis(on_frames=1, off_frames=10)
    h.update(5, 0, True)
    h.states[5].last_box = [100, 100, 200, 200]
    assert match_lost_tracks({9: [105, 102, 205, 203]}, h, 3) == {9: 5}
    assert match_lost_tracks({9: [500, 500, 600, 600]}, h, 3) == {}


def test_podwojna_detekcja_jednego_pojazdu():
    from app.pipeline import dedupe_active

    a = {"confidence": 0.9, "box_2d": [100, 100, 300, 300], "lightbar_box_2d": [0, 0, 1, 1]}
    b = {"confidence": 0.7, "box_2d": [105, 98, 302, 305], "lightbar_box_2d": [0, 0, 1, 1]}
    c = {"confidence": 0.6, "box_2d": [500, 100, 700, 300], "lightbar_box_2d": [0, 0, 1, 1]}
    assert set(dedupe_active({1: a, 2: b, 3: c})) == {1, 3}


def test_dopasowanie_detekcji_sluzb_po_iou():
    from app.pipeline import match_detections

    tracks = {1: [100, 100, 300, 300], 2: [400, 100, 600, 300]}
    dets = [([405, 105, 595, 298], 2, 0.9), ([110, 90, 290, 310], 4, 0.6), ([900, 900, 950, 950], 0, 0.9)]
    assert match_detections(tracks, dets) == {1: (4, 0.6), 2: (2, 0.9)}


def test_glosowanie_typu_w_czasie():
    from app.pipeline import TypeVotes

    v = TypeVotes(maxlen=10)
    for _ in range(6):
        v.add(1, 2, 0.8)  # pogotowie
    for _ in range(3):
        v.add(1, 4, 0.5)  # pojedyncze "zwykly"
    assert v.label(1) == 2 and v.is_service(1)
    for _ in range(10):
        v.add(2, 4, 0.7)
    assert v.label(2) == 4 and not v.is_service(2)
    assert v.label(3) is None and not v.is_service(3)
    v.inherit(1, 7)
    assert v.label(7) == 2 and v.label(1) is None


def test_bramka_sluzb():
    from app.pipeline import TypeVotes, service_gate

    assert service_gate(None, 1, False)  # bez detektora sluzb: jak dawniej
    v = TypeVotes()
    v.add(1, 4, 0.9)
    assert not service_gate(v, 1, False)  # zwykle auto, miga: brak alarmu
    assert service_gate(v, 1, True)  # detektor sluzb nie trafil, lightbar swieci: alarm
    v.add(2, 0, 0.8)
    assert service_gate(v, 2, False)
    assert not service_gate(v, 3, False)  # brak glosow i brak lightbara


# ---------------------------------------------------------------- process_video (bez modeli)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

FPS = 30
W, H = 320, 240
BOX = [80.0, 60.0, 240.0, 200.0]  # pojazd; gorne 40% = y 60..116


def _synthetic_mp4(path, frames: int = 60) -> str:
    """Szare tlo, na dachu pojazdu miga czerwony i niebieski (4 klatki swiatla, 4 przerwy)."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(frames):
        f = np.full((H, W, 3), 40, np.uint8)
        phase = (i // 4) % 4
        if phase == 0:
            f[66:86, 110:160] = (0, 0, 255)
        elif phase == 2:
            f[66:86, 160:210] = (255, 0, 0)
        vw.write(f)
    vw.release()
    return str(path)


class _FakeDetector:
    """Jeden pojazd w stalej ramce, bez detektorow pomocniczych."""

    name = "test"
    use_service = False

    def __init__(self):
        self.calls = 0

    def __call__(self, frame, n):
        self.calls += 1
        return {1: list(BOX)}, {1: 0.9}, None, None


def test_process_video_callbacki_json_i_wideo(tmp_path):
    from app.pipeline import process_video

    src = _synthetic_mp4(tmp_path / "wej.mp4")
    frames, progress = [], []

    def on_frame(frame_bgr, frame_data, cur_fps, latency_ms, idx, total):
        assert frame_bgr.shape == (H, W, 3)
        assert {"emergency_active", "vehicles", "strobe_energy"} <= set(frame_data)
        frames.append((idx, total, cur_fps, latency_ms, frame_data))

    det = _FakeDetector()
    meta, avg_fps = process_video(src, str(tmp_path / "wyj.mp4"), str(tmp_path / "wyj.json"),
                                  device="CPU", progress_callback=progress.append,
                                  frame_callback=on_frame, detector=det)
    assert det.calls == 60 and len(meta) == 60 and avg_fps > 0
    # frame_callback co 4. klatke, idx od 1.
    assert [f[0] for f in frames] == list(range(4, 61, 4))
    assert all(f[1] == 60 and f[2] > 0 and f[3] > 0 for f in frames)
    assert progress[0] == 0.0 and progress[-1] == 1.0 and progress == sorted(progress)
    # Miganie: alarm i dodatnia energia.
    assert any(m["emergency_active"] for m in meta)
    assert max(m["strobe_energy"] for m in meta) >= 0.5
    on = next(m for m in meta if m["emergency_active"])
    assert list(on["vehicles"][0]) == ["confidence", "box_2d", "lightbar_box_2d"]

    data = json.loads((tmp_path / "wyj.json").read_text())
    assert isinstance(data, list) and len(data) == 60
    assert all(list(r) == ["emergency_active", "vehicles"] for r in data)
    lines = [json.loads(x) for x in (tmp_path / "wyj.jsonl").read_text().splitlines()]
    assert [r["frame"] for r in lines] == list(range(60))
    assert [{k: r[k] for k in ("emergency_active", "vehicles")} for r in lines] == data

    cap = cv2.VideoCapture(str(tmp_path / "wyj.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
    cap.release()


def test_process_video_limit_klatek_i_zle_urzadzenie(tmp_path):
    from app.pipeline import process_video

    src = _synthetic_mp4(tmp_path / "wej.mp4", frames=12)
    meta, _ = process_video(src, str(tmp_path / "o.mp4"), str(tmp_path / "o.json"),
                            detector=_FakeDetector(), max_frames=8)
    assert len(meta) == 8
    with pytest.raises(ValueError):
        process_video(src, str(tmp_path / "o.mp4"), str(tmp_path / "o.json"), device="TPU",
                      detector=_FakeDetector())


def test_brak_modelu_czytelny_blad(tmp_path, monkeypatch):
    from app.pipeline import find_model

    monkeypatch.delenv("LIGHTBAR_MODEL", raising=False)
    with pytest.raises(FileNotFoundError, match="LIGHTBAR_MODEL"):
        find_model("lightbar", root=tmp_path / "repo")
    assert find_model("lightbar", required=False, root=tmp_path / "repo") is None
    (tmp_path / "modele-lightbar" / "lightbar-legion-n640-20261201_openvino_model").mkdir(parents=True)
    assert find_model("lightbar", root=tmp_path / "repo").endswith("lightbar-legion-n640-20261201_openvino_model")
    monkeypatch.setenv("LIGHTBAR_MODEL", str(tmp_path / "nie-ma"))
    with pytest.raises(FileNotFoundError, match="nie-ma"):
        find_model("lightbar")


def test_urzadzenie_auto():
    from app.pipeline import resolve_device

    assert resolve_device("AUTO", True) == "auto"
    assert resolve_device("GPU", True) == "xpu"
    assert resolve_device("npu", True) == "npu"
    assert resolve_device("CPU", False) == "cpu"
