"""Backend DL Streamer bez GStreamera: parsowanie JSONL z gvametapublish i wybor trybu."""

import json
import subprocess
from pathlib import Path

import app.dlstreamer as dls
from app.dlstreamer import DLStreamerDetector, parse_jsonl

# Trzy klatki 30 FPS w formacie gvametaconvert + gvametapublish (json-lines), po gvatrack.
# Klatka 1 bez obiektow (add-empty-results=true), w klatce 2 osoba (klasa 0) i dwa auta.
SAMPLE = [
    {"objects": [{"detection": {"bounding_box": {"x_max": 0.5, "x_min": 0.25, "y_max": 0.75, "y_min": 0.25},
                                "confidence": 0.81, "label": "car", "label_id": 2},
                  "h": 180, "id": 1, "region_id": 11, "roi_type": "car", "w": 160, "x": 160, "y": 90}],
     "resolution": {"height": 360, "width": 640}, "timestamp": 1000000000},
    {"resolution": {"height": 360, "width": 640}, "timestamp": 1033333333},
    {"objects": [{"detection": {"confidence": 0.9, "label": "person", "label_id": 0},
                  "h": 50, "id": 5, "w": 20, "x": 10, "y": 10},
                 {"detection": {"confidence": 0.77, "label": "car", "label_id": 2},
                  "h": 180, "id": 1, "w": 160, "x": 166, "y": 92},
                 {"detection": {"confidence": 0.6, "label": "truck", "label_id": 7},
                  "h": 100, "id": 2, "w": 100, "x": 400, "y": 100}],
     "resolution": {"height": 360, "width": 640}, "timestamp": 1066666666},
]


def _write(tmp_path, rows) -> Path:
    p = tmp_path / "frames.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_parse_jsonl_klatki_ramki_id(tmp_path):
    frames = parse_jsonl(_write(tmp_path, SAMPLE), fps=30)
    assert sorted(frames) == [0, 1, 2]
    assert frames[1] == []
    assert frames[0] == [([160, 90, 320, 270], 2, 0.81, 1)]
    assert [o[1] for o in frames[2]] == [0, 2, 7]
    assert [o[3] for o in frames[2]] == [5, 1, 2]


def test_parse_jsonl_skaluje_do_rozdzielczosci_wideo(tmp_path):
    frames = parse_jsonl(_write(tmp_path, SAMPLE[:1]), fps=30, width=1280, height=720)
    assert frames[0][0][0] == [320, 180, 640, 540]


def test_parse_jsonl_bez_fps_kolejnosc_wierszy(tmp_path):
    rows = [dict(r) for r in SAMPLE]
    for r in rows:
        r.pop("timestamp")
    assert sorted(parse_jsonl(_write(tmp_path, rows))) == [0, 1, 2]


def test_detektor_daje_tracki_pojazdow_jak_ultralytics(tmp_path):
    frames = parse_jsonl(_write(tmp_path, SAMPLE), fps=30)
    lb = {2: [([200, 95, 280, 110], 0, 0.7, 9)], 0: [([0, 0, 5, 5], 1, 0.1, None)]}
    det = DLStreamerDetector(frames, lightbar=lb, service=None)
    assert not det.use_service
    tracks, confs, lb_dets, sv = det(None, 2)
    assert set(tracks) == {1, 2}  # osoba (klasa 0) odrzucona
    assert tracks[1] == [166, 92, 326, 272] and confs[1] == 0.77
    assert lb_dets == [([200, 95, 280, 110], 0, 0.7)] and sv is None
    # Klatka bez pojazdow: detektory pomocnicze None; lightbar ponizej progu odfiltrowany.
    assert det(None, 1) == ({}, {}, None, None)
    assert det(None, 0)[2] == []
    assert DLStreamerDetector(frames, service={})(None, 0)[3] == []


def test_process_video_na_detekcjach_dlstreamera(tmp_path):
    """Ta sama petla i Decider co przy OpenVINO, detekcje z JSONL."""
    from app.pipeline import process_video
    from tests.test_pipeline import BOX, _synthetic_mp4

    x1, y1, x2, y2 = BOX
    rows = [{"objects": [{"detection": {"confidence": 0.9, "label_id": 2}, "id": 3,
                          "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}],
             "resolution": {"width": 320, "height": 240}, "timestamp": int(i * 1e9 / 30)} for i in range(60)]
    det = DLStreamerDetector(parse_jsonl(_write(tmp_path, rows), fps=30))
    src = _synthetic_mp4(tmp_path / "wej.mp4")
    meta, _ = process_video(src, str(tmp_path / "o.mp4"), str(tmp_path / "o.json"), detector=det)
    assert len(meta) == 60 and any(m["emergency_active"] for m in meta)


def test_brak_gstreamera_i_obrazu_daje_none(monkeypatch):
    monkeypatch.setattr(dls.shutil, "which", lambda name: None)
    monkeypatch.setattr(dls, "SETUP", Path("/nie/ma/setup_dls_env.sh"))
    assert dls.detect_mode() is None


def test_uruchomienie_skryptu_kuby(tmp_path, monkeypatch):
    model = tmp_path / "m_openvino_model"
    model.mkdir()
    (model / "best.xml").write_text("<net/>")
    calls = []

    def fake_run(cmd, check):
        calls.append(cmd)
        Path(cmd[-2]).write_text(json.dumps(SAMPLE[0]) + "\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(dls.subprocess, "run", fake_run)
    out = dls.run_script("wej.mp4", model, tmp_path / "o.jsonl", "auto", "docker")
    cmd = calls[0]
    assert cmd[:3] == ["bash", str(dls.SCRIPT), "--docker"]
    assert cmd[4].endswith("best.xml") and cmd[-1] == "AUTO"
    assert parse_jsonl(out)[0][0][3] == 1


def test_detektor_tryb_pojazdy_klasy_jako_glosy(tmp_path):
    """pojazdy-legion w DL Streamer: wszystkie klasy 0-4 sa trackami, klasa idzie jako glos typu."""
    frames = parse_jsonl(_write(tmp_path, SAMPLE), fps=30)
    det = DLStreamerDetector(frames, lightbar={2: [([200, 95, 280, 110], 0, 0.7, None)]}, mode="pojazdy")
    assert det.use_service and det.mode == "pojazdy"
    tracks, confs, lb, classes = det(None, 2)
    assert set(tracks) == {5, 1}  # klasa 7 poza 0-4 odrzucona
    assert classes == {5: (0, 0.9), 1: (2, 0.77)}
    assert lb == [([200, 95, 280, 110], 0, 0.7)]
