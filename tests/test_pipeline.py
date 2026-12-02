"""Format rekordu JSONL, histereza i przypisanie lightbara (bez modeli)."""

import json

from app.pipeline import Hysteresis, assign_lightbars, build_record


def test_rekord_bez_belki_pomija_pole():
    rec = build_record(3, [{"confidence": 0.5, "box_2d": [1, 2, 3, 4], "lightbar_box_2d": None}])
    assert rec["vehicles"] == [{"confidence": 0.5, "box_2d": [1, 2, 3, 4]}]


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
    assert list(on["vehicles"][0]) == ["confidence", "box_2d"]  # bez detektora belki pole pominiete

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


# ---------------------------------------------------------------- tryb pojazdy: wycinki, przelacznik, modele


def test_powiekszenie_ramki_i_przyciecie_przy_krawedzi():
    from app.pipeline import expand_box

    assert expand_box([100, 100, 300, 200], 1000, 1000, 0.15) == [85, 92, 315, 208]
    # Przy krawedzi kadru: przyciete do 0 i do W/H.
    assert expand_box([0, 5, 200, 100], 210, 105, 0.15) == [0, 0, 210, 105]


def test_mapowanie_wycinek_na_klatke():
    from app.pipeline import crop_to_frame

    assert crop_to_frame([([10, 5, 50, 20], 0, 0.8)], [85, 92, 315, 208]) == [([95, 97, 135, 112], 0, 0.8)]


def test_wycinek_gorny_pod_belke():
    from app.pipeline import lightbar_crop_box, top_box

    # Ramka 200 x 100: gora od 10 px nad ramka do 60% wysokosci, szerokosc x1,2 wokol srodka.
    assert top_box([100, 100, 300, 200], 1000, 1000, top=0.6, above=0.1, widen=1.2) == [80, 90, 320, 160]
    # Przy krawedzi: przyciete do kadru.
    assert top_box([0, 5, 200, 105], 210, 1000, top=0.6, above=0.1, widen=1.2) == [0, 0, 210, 65]
    assert lightbar_crop_box([100, 100, 300, 200], 1000, 1000, "ramka") == [85, 92, 315, 208]
    with pytest.raises(ValueError, match="LIGHTBAR_CROP"):
        lightbar_crop_box([100, 100, 300, 200], 1000, 1000, "xyz")


def test_dopelnienie_bez_powiekszenia_i_przyciecie():
    import numpy as np

    from app.pipeline import clip_dets, pad_to

    img = np.zeros((100, 300, 3), np.uint8)
    out = pad_to(img, 640)
    assert out.shape == (640, 640, 3) and (out[:100, :300] == 0).all() and (out[100:] == 114).all()
    big = np.zeros((700, 300, 3), np.uint8)
    assert pad_to(big, 640).shape == (700, 640, 3)
    # Ramki z dopelnienia przyciete do obrazu, ramki w calosci na szarym odrzucone.
    assert clip_dets([([280, 90, 320, 120], 0, 0.9), ([400, 400, 500, 450], 0, 0.8)], 300, 100) == \
        [([280, 90, 300, 100], 0, 0.9)]


def test_detektor_zapasowy_tylko_gdy_brak_belki_wlaczonej(monkeypatch):
    import numpy as np

    import app.pipeline as pl

    det = pl.PojazdyDetector.__new__(pl.PojazdyDetector)
    det.lightbar_calls = det.fallback_calls = 0
    det.fmodel = object()
    main_out = {}
    det.predict_lightbar = lambda crop: main_out["v"]
    det.predict_fallback = lambda crop: [([5, 5, 40, 15], pl.LB_FALLBACK, 0.6)]
    monkeypatch.setattr(pl, "LIGHTBAR_CROP", "ramka")
    frame = np.zeros((360, 640, 3), np.uint8)
    boxes = {1: [100, 100, 300, 200]}  # wycinek ramka +15%: [85, 92, 315, 208]
    main_out["v"] = [([5, 5, 40, 15], 0, 0.9)]
    assert det.lightbar_crops(frame, 0, boxes) == {1: [([90, 97, 125, 107], 0, 0.9)]}
    assert det.fallback_calls == 0
    main_out["v"] = [([5, 5, 40, 15], 1, 0.4)]
    out = det.lightbar_crops(frame, 0, boxes)
    assert det.fallback_calls == 1
    assert out == {1: [([90, 97, 125, 107], 1, 0.4), ([90, 97, 125, 107], pl.LB_FALLBACK, 0.6)]}
    # Bez modelu zapasowego: tylko wynik lightbar-legion.
    det.fmodel = None
    assert det.lightbar_crops(frame, 0, boxes) == {1: [([90, 97, 125, 107], 1, 0.4)]}


def test_backend_auto_wg_trybu(monkeypatch):
    import app.pipeline as pl

    monkeypatch.delenv("INTEL_PIPELINE_BACKEND", raising=False)
    monkeypatch.delenv("POJAZDY_AUTO_BACKEND", raising=False)
    assert pl.auto_backend("coco") == "auto"
    assert pl.auto_backend("pojazdy") == "openvino"  # belka na wycinkach zamiast DL Streamera
    monkeypatch.setenv("POJAZDY_AUTO_BACKEND", "auto")
    assert pl.auto_backend("pojazdy") == "auto"
    monkeypatch.setenv("INTEL_PIPELINE_BACKEND", "dlstreamer")
    assert pl.auto_backend("pojazdy") == "dlstreamer"


class _FakeBoxes:
    def __init__(self, rows):
        import torch

        t = torch.tensor
        self.xyxy = t([r[0] for r in rows], dtype=torch.float32).reshape(-1, 4)
        self.id = t([r[1] for r in rows]) if rows else None
        self.cls = t([float(r[2]) for r in rows])
        self.conf = t([r[3] for r in rows])


class _FakeResult:
    def __init__(self, rows):
        self.boxes = _FakeBoxes(rows)


def _fake_pojazdy(cls: int, lb_hits=True):
    """PojazdyDetector bez modeli: jeden pojazd klasy `cls`, belka w gornej czesci wycinka."""
    from app.pipeline import PojazdyDetector

    det = PojazdyDetector.__new__(PojazdyDetector)
    det.name, det.device, det.lightbar_calls = "test", "cpu", 0
    det.crops = []
    det.track = lambda frame: _FakeResult([(BOX, 1, cls, 0.9)])

    def predict(crop):
        det.crops.append(crop.shape)
        # Wycinek zaczyna sie w (68, 49): belka w pikselach wycinka -> klatka [110, 66, 210, 86].
        return [([42, 17, 142, 37], 0, 0.9)] if lb_hits else []

    det.predict_lightbar = predict
    return det


def test_process_video_tryb_pojazdy_sluzba(tmp_path):
    from app.pipeline import process_video

    src = _synthetic_mp4(tmp_path / "wej.mp4")
    progress = []
    det = _fake_pojazdy(2)
    meta, _ = process_video(src, str(tmp_path / "o.mp4"), str(tmp_path / "o.json"), detector=det,
                            progress_callback=progress.append)
    # Wycinek: BOX [80,60,240,200] powiekszony o 15% -> [68, 49, 252, 210].
    assert det.crops and det.crops[0] == (210 - 49, 252 - 68, 3)
    assert det.lightbar_calls == 30  # co LIGHTBAR_EVERY=2 klatki
    on = [m for m in meta if m["emergency_active"]]
    assert on and on[0]["vehicles"][0]["lightbar_box_2d"] == [110, 66, 210, 86]
    assert progress[0] == 0.0 and progress[-1] == 1.0 and progress == sorted(progress)
    data = json.loads((tmp_path / "o.json").read_text())
    assert all(list(r) == ["emergency_active", "vehicles"] for r in data)
    for r in data:
        assert r["emergency_active"] == bool(r["vehicles"])
        for v in r["vehicles"]:
            assert set(v) <= {"confidence", "box_2d", "lightbar_box_2d"} and {"confidence", "box_2d"} <= set(v)
            assert 0 <= v["confidence"] <= 1 and len(v["box_2d"]) == 4


def test_process_video_tryb_pojazdy_zwykly_bez_alarmu_i_bez_belki(tmp_path):
    from app.pipeline import process_video

    src = _synthetic_mp4(tmp_path / "wej.mp4")
    det = _fake_pojazdy(4)
    meta, _ = process_video(src, str(tmp_path / "o.mp4"), str(tmp_path / "o.json"), detector=det)
    assert det.lightbar_calls == 0 and det.crops == []
    assert not any(m["emergency_active"] for m in meta)


def test_process_video_sluzba_bez_belki_pomija_pole(tmp_path):
    from app.pipeline import process_video

    src = _synthetic_mp4(tmp_path / "wej.mp4")
    meta, _ = process_video(src, str(tmp_path / "o.mp4"), str(tmp_path / "o.json"),
                            detector=_fake_pojazdy(0, lb_hits=False))
    on = [m for m in meta if m["emergency_active"]]
    assert on and all("lightbar_box_2d" not in v for m in on for v in m["vehicles"])


def test_przelacznik_trybu_wybiera_detektor(monkeypatch):
    import app.pipeline as pl

    loaded = []
    monkeypatch.setattr(pl, "load_model", lambda path, dev, ov, kind=None: (loaded.append((path, kind)) or object(), "cpu"))
    monkeypatch.setattr(pl, "find_model", lambda kind, required=True, root=None: f"/m/{kind}")
    monkeypatch.delenv("POJAZDY_TRYB", raising=False)
    assert isinstance(pl.build_detector(None, "CPU"), pl.PojazdyDetector)
    assert loaded == [("/m/vehicle", "vehicle"), ("/m/lightbar", "lightbar")]
    monkeypatch.setenv("POJAZDY_TRYB", "coco")
    loaded.clear()
    det = pl.build_detector(None, "CPU")
    assert isinstance(det, pl.CocoDetector) and det.mode == "coco"
    assert loaded[0] == ("/m/coco", "coco")
    assert isinstance(pl.build_detector("pojazdy", "CPU"), pl.PojazdyDetector)  # argument wygrywa
    monkeypatch.setenv("POJAZDY_TRYB", "xyz")
    with pytest.raises(ValueError, match="POJAZDY_TRYB"):
        pl.get_mode()


def _meta(d, names, imgsz=640):
    d.mkdir(parents=True)
    lines = ["imgsz:", f"- {imgsz}", f"- {imgsz}", "names:"] + [f"  {i}: k{i}" for i in range(names)]
    (d / "metadata.yaml").write_text("\n".join(lines) + "\n")
    return d


def test_metadata_modelu(tmp_path):
    from app.pipeline import ROOT, check_model_metadata, read_metadata

    assert len(check_model_metadata(_meta(tmp_path / "p_openvino_model", 5), "vehicle")["names"]) == 5
    assert check_model_metadata(_meta(tmp_path / "l_openvino_model", 2), "lightbar")
    with pytest.raises(ValueError, match="oczekiwano 5"):
        check_model_metadata(_meta(tmp_path / "zly_openvino_model", 4), "vehicle")
    with pytest.raises(ValueError, match="imgsz"):
        check_model_metadata(_meta(tmp_path / "m_openvino_model", 2, imgsz=512), "lightbar")
    with pytest.raises(FileNotFoundError, match="metadata.yaml"):
        (tmp_path / "pusty_openvino_model").mkdir()
        check_model_metadata(tmp_path / "pusty_openvino_model", "lightbar")
    assert check_model_metadata(tmp_path / "x.pt", "vehicle") is None
    # Prawdziwe metadata.yaml z models/ (gdy sa lokalnie).
    real = ROOT / "models" / "pojazdy-legion-n640-20261201_openvino_model" / "metadata.yaml"
    if real.exists():
        assert read_metadata(real)["names"][4] == "zwykly" and read_metadata(real)["imgsz"] == [640, 640]


EVDET_NAMES = ["police force", "emergency medical services", "car", "motorcycle", "fire department",
               "bus", "rescue vehicle", "truck", "military vehicle"]


def _meta_names(d, names, imgsz):
    d.mkdir(parents=True)
    lines = ["imgsz:", f"- {imgsz}", f"- {imgsz}", "names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    (d / "metadata.yaml").write_text("\n".join(lines) + "\n")
    return d


def test_model_pojazdow_9_klas_evdet_mapowanie(tmp_path):
    from app.pipeline import check_model_metadata, model_imgsz

    for sz in (640, 1024):
        d = _meta_names(tmp_path / f"evdet-{sz}_openvino_model", EVDET_NAMES, sz)
        meta = check_model_metadata(d, "vehicle")
        assert meta["class_map"] == {0: 0, 1: 2, 2: 4, 3: 4, 4: 1, 5: 4, 6: 3, 7: 4, 8: 4}
        assert model_imgsz(d) == sz
    # Nasz model 5 klas: bez mapowania; 1024 dla belki nadal blad.
    assert check_model_metadata(_meta(tmp_path / "p_openvino_model", 5), "vehicle")["class_map"] is None
    with pytest.raises(ValueError, match="imgsz"):
        check_model_metadata(_meta(tmp_path / "l_openvino_model", 2, imgsz=1024), "lightbar")
    with pytest.raises(ValueError, match="imgsz"):
        check_model_metadata(_meta_names(tmp_path / "e512_openvino_model", EVDET_NAMES, 512), "vehicle")
    # 9 klas bez nazw sluzb: blad jak dotad; 9 klas w modelu belki: blad.
    with pytest.raises(ValueError, match="oczekiwano 5"):
        check_model_metadata(_meta(tmp_path / "z9_openvino_model", 9), "vehicle")
    with pytest.raises(ValueError, match="oczekiwano 2"):
        check_model_metadata(_meta_names(tmp_path / "lb9_openvino_model", EVDET_NAMES, 640), "lightbar")
    assert model_imgsz(tmp_path / "x.pt") == 640


def test_detektor_pojazdow_mapuje_klasy_i_imgsz():
    import numpy as np
    import torch

    import app.pipeline as pl

    class Boxes:
        xyxy = torch.tensor([[0, 0, 10, 10], [20, 20, 40, 40], [50, 50, 60, 60]], dtype=torch.float32)
        id = torch.tensor([1, 2, 3])
        cls = torch.tensor([4.0, 6.0, 9.0])  # fire department, rescue vehicle, klasa spoza mapy
        conf = torch.tensor([0.9, 0.8, 0.7])

    class Res:
        boxes = Boxes()

    class Model:
        names = dict(enumerate(EVDET_NAMES))
        kw = {}

        def track(self, frame, **kw):
            Model.kw = kw
            return [Res()]

    det = pl.PojazdyDetector.__new__(pl.PojazdyDetector)
    det.vmodel, det.vdev, det.vimgsz = Model(), "cpu", 1024
    det.vmap = pl.check_names(det.vmodel, "evdet", "vehicle")
    tracks, confs, lb, classes = det(np.zeros((64, 64, 3), np.uint8), 0)
    assert Model.kw["imgsz"] == 1024
    assert classes == {1: (1, pytest.approx(0.9)), 2: (3, pytest.approx(0.8))}
    assert set(tracks) == {1, 2} and lb is None
    # Model 5 klas: klasy bez zmian.
    Model.names = {i: f"k{i}" for i in range(5)}
    assert pl.check_names(Model(), "legion", "vehicle") is None
    Model.names = dict(enumerate(EVDET_NAMES))
    with pytest.raises(ValueError, match="oczekiwano 2"):
        pl.check_names(Model(), "evdet", "lightbar")


def test_brak_modelu_pojazdy_czytelny_blad(tmp_path, monkeypatch):
    from app.pipeline import find_model

    monkeypatch.delenv("VEHICLE_MODEL", raising=False)
    with pytest.raises(FileNotFoundError, match="pojazdy-legion-n640-20261201_openvino_model"):
        find_model("vehicle", root=tmp_path / "repo")


def test_current_lightbars_swieze_i_przesuniete():
    from app.pipeline import current_lightbars
    mem = {
        1: ([100, 50, 140, 60], 0, 0.8, 10, [90, 40, 200, 150]),   # swieza, wlaczona
        2: ([300, 50, 340, 60], 1, 0.7, 9, [290, 40, 400, 150]),   # swieza, wylaczona
        3: ([500, 50, 540, 60], 0, 0.9, 2, [490, 40, 600, 150]),   # stara
        4: ([700, 50, 740, 60], 0, 0.9, 10, [690, 40, 800, 150]),  # brak tracku
    }
    tracks = {1: [95, 45, 205, 155], 2: [290, 40, 400, 150], 3: [490, 40, 600, 150]}
    out = current_lightbars(mem, tracks, 10)
    assert ([105, 55, 145, 65], 0, 0.8) in out
    assert ([300, 50, 340, 60], 1, 0.7) in out
    assert len(out) == 2


def test_process_video_argumenty_modeli_i_progow(tmp_path, monkeypatch):
    """Argumenty vehicle_model, lightbar_model ("brak"), progi i tryb trafiaja do detektora,
    backend auto przechodzi wtedy na OpenVINO, a last_run opisuje przebieg."""
    import app.pipeline as pl

    loaded = []
    monkeypatch.setattr(pl, "load_model",
                        lambda path, dev, ov, kind=None: (loaded.append((path, kind)) or object(), "cpu"))
    monkeypatch.setattr(pl, "find_model", lambda kind, required=True, root=None: f"/m/{kind}")
    monkeypatch.setattr(pl, "LIGHTBAR_FALLBACK", "0")
    seen = {}

    def fake_analyze(cap, det, *a, **kw):
        seen["det"] = det
        return iter(())

    monkeypatch.setattr(pl, "analyze", fake_analyze)
    src = _synthetic_mp4(tmp_path / "wej.mp4")
    pl.process_video(src, str(tmp_path / "o.mp4"), str(tmp_path / "o.json"), "CPU",
                     vehicle_model="/x/pojazdy", lightbar_model="brak", vehicle_conf=0.4,
                     lightbar_conf=0.1, tryb="pojazdy")
    det = seen["det"]
    assert isinstance(det, pl.PojazdyDetector)
    assert loaded == [("/x/pojazdy", "vehicle")]  # bez detektora belki
    assert det.lmodel is None and det.vconf == 0.4 and det.lconf == 0.1
    assert det.lightbar_crops(None, 0, {1: [0, 0, 10, 10]}) is None
    run = pl.process_video.last_run
    assert run["backend"] == "OpenVINO" and run["vehicle_model"] == "/x/pojazdy"
    assert run["lightbar_model"] is None and run["vehicle_conf"] == 0.4 and run["tryb"] == "pojazdy"
    loaded.clear()
    pl.process_video(src, str(tmp_path / "o.mp4"), str(tmp_path / "o.json"), "CPU", backend="openvino",
                     tryb="coco")
    assert isinstance(seen["det"], pl.CocoDetector) and loaded[0] == ("/m/coco", "coco")


def test_process_video_alarm_z_belki_przelacznik(tmp_path, monkeypatch):
    import app.pipeline as pl

    seen = []
    real = pl.Decider.__init__

    def init(self, *a, **kw):
        real(self, *a, **kw)
        seen.append(self.lightbar_alarm)

    monkeypatch.setattr(pl.Decider, "__init__", init)
    src = _synthetic_mp4(tmp_path / "wej.mp4")
    for flag in (False, True):
        pl.process_video(src, str(tmp_path / "o.mp4"), str(tmp_path / "o.json"), detector=_fake_pojazdy(0),
                         alarm_z_belki=flag)
        assert pl.process_video.last_run["alarm_z_belki"] is flag
    assert seen == [False, True]
