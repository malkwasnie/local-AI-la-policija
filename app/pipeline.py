"""Pipeline wideo: aktywne pojazdy uprzywilejowane (YOLO + ByteTrack + detektor migania).

Uzycie:
    uv run python -m app.pipeline WIDEO.mp4 --out wynik.mp4 --json wynik.jsonl \
        [--device CPU|GPU|NPU] [--lightbar SCIEZKA.onnx|.pt|katalog_openvino] \
        [--vehicle-model yolo11n.pt|katalog_openvino] [--openvino]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import deque
from pathlib import Path

import cv2

from app.decision import (  # noqa: F401  (stare nazwy eksportowane dla testow i wariantu DL Streamer)
    SERVICE_NAMES,
    Decider,
    Hysteresis,
    TypeVotes,
    _ibox,
    assign_lightbars,
    build_record,
    dedupe_active,
    iou,
    match_detections,
    match_lost_tracks,
    service_gate,
    suppress_overlaps,
    touches_edge,
)


def _env_f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# Klasy COCO pojazdow: car, motorcycle, bus, truck.
VEHICLE_CLASSES = [2, 3, 5, 7]
VEHICLE_CONF = _env_f("VEHICLE_CONF", 0.25)
IMGSZ = int(_env_f("IMGSZ", 640))
# Detektor lightbara: co ile klatek i prog pewnosci.
LIGHTBAR_EVERY = int(_env_f("LIGHTBAR_EVERY", 2))
LIGHTBAR_CONF = _env_f("LIGHTBAR_CONF", 0.25)
# Detektor pojazdow sluzb (opcjonalny, --service-model): co ile klatek i prog pewnosci.
SERVICE_EVERY = int(_env_f("SERVICE_EVERY", 1))
SERVICE_CONF = _env_f("SERVICE_CONF", 0.25)


# ---------------------------------------------------------------- modele i urzadzenie


def is_openvino_path(path: str) -> bool:
    p = Path(path)
    return p.is_dir() or path.rstrip("/").endswith("_openvino_model")


def resolve_device(device: str, openvino: bool) -> str:
    """Nazwa urzadzenia dla ultralytics.

    OpenVINO (ultralytics >= 8.4): cpu -> CPU, xpu -> iGPU Intela, npu -> NPU (dawne intel:gpu).
    PyTorch: cpu, mps na Macu, cuda 0 gdzie indziej.
    """
    d = device.upper()
    if openvino:
        return {"CPU": "cpu", "GPU": "xpu", "NPU": "npu"}[d]
    if d == "GPU":
        if platform.system() == "Darwin":
            return "mps"
        return "0"
    return "cpu"


def export_openvino(pt_path: str) -> str:
    """Eksportuje .pt do OpenVINO (raz, katalog obok pliku) i zwraca sciezke katalogu."""
    from ultralytics import YOLO

    out = Path(pt_path).with_suffix("")
    ov_dir = Path(str(out) + "_openvino_model")
    if not ov_dir.exists():
        print(f"Eksport {pt_path} do OpenVINO ...", file=sys.stderr)
        YOLO(pt_path).export(format="openvino", imgsz=IMGSZ, half=False)
    return str(ov_dir)


def load_model(path: str, device: str, openvino_flag: bool):
    """Zwraca (model, device_str). OpenVINO: katalog *_openvino_model albo --openvino z .pt."""
    from ultralytics import YOLO

    if openvino_flag and path.endswith(".pt"):
        path = export_openvino(path)
    ov = is_openvino_path(path)
    model = YOLO(path, task="detect")
    return model, resolve_device(device, ov)


def _dets(result) -> list[tuple[list[float], int, float]]:
    """Wynik ultralytics -> lista (box xyxy, klasa, pewnosc)."""
    return [(b.tolist(), int(k), float(c)) for b, k, c in
            zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist())]


# ---------------------------------------------------------------- rysowanie


def draw(frame, all_tracks, active, fps, emergency):
    for tid, box in all_tracks.items():
        if tid in active:
            continue
        x1, y1, x2, y2 = _ibox(box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
        cv2.putText(frame, f"#{tid}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    for tid, v in active.items():
        x1, y1, x2, y2 = _ibox(v["box_2d"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        label = f"#{tid} {v.get('label', 'SYGNALY')} {v['confidence']:.2f}"
        cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        lx1, ly1, lx2, ly2 = _ibox(v["lightbar_box_2d"])
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 255, 255), 2)
    h = frame.shape[0]
    scale = max(0.6, h / 1080 * 1.2)
    cv2.putText(frame, f"FPS {fps:5.1f}", (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, f"FPS {fps:5.1f}", (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), 2)
    if emergency:
        cv2.putText(frame, "POJAZD UPRZYWILEJOWANY", (10, int(65 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 255), 2)


# ---------------------------------------------------------------- petla


def run(args) -> dict:
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Nie moge otworzyc wideo: {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    vmodel, vdev = load_model(args.vehicle_model, args.device, args.openvino)
    lmodel, ldev = (None, None)
    if args.lightbar:
        if Path(args.lightbar).exists():
            lmodel, ldev = load_model(args.lightbar, args.device, args.openvino)
        else:
            print(f"Brak modelu lightbara {args.lightbar}, tylko detektor migania.", file=sys.stderr)

    smodel, sdev = (None, None)
    if args.service_model:
        if Path(args.service_model).exists():
            smodel, sdev = load_model(args.service_model, args.device, args.openvino)
        else:
            print(f"Brak modelu sluzb {args.service_model}, alarm bez sprawdzania typu.", file=sys.stderr)

    writer = None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (W, H))
    jf = None
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        jf = open(args.json, "w", encoding="utf-8")

    decider = Decider(src_fps, W, H, use_service=smodel is not None)
    times: deque = deque(maxlen=30)
    n = 0
    alarm_frames = 0
    t_start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames and n >= args.max_frames:
            break
        res = vmodel.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=VEHICLE_CLASSES,
            conf=VEHICLE_CONF, imgsz=IMGSZ, device=vdev, verbose=False,
        )[0]
        tracks: dict[int, list[float]] = {}
        confs: dict[int, float] = {}
        if res.boxes is not None and res.boxes.id is not None:
            for b, tid, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.int().cpu().tolist(),
                                 res.boxes.conf.cpu().tolist()):
                tracks[tid] = b.tolist()
                confs[tid] = c

        # Detektory pomocnicze tylko co N klatek i gdy sa pojazdy; None = nie uruchamiany.
        lb_dets = None
        if lmodel is not None and n % LIGHTBAR_EVERY == 0 and tracks:
            lb_dets = _dets(lmodel.predict(frame, conf=LIGHTBAR_CONF, imgsz=IMGSZ, device=ldev, verbose=False)[0])
        service_dets = None
        if smodel is not None and n % SERVICE_EVERY == 0 and tracks:
            service_dets = _dets(smodel.predict(frame, conf=SERVICE_CONF, imgsz=IMGSZ, device=sdev, verbose=False)[0])

        rec, active = decider.step(frame, tracks, confs, lb_dets, service_dets)
        if rec["emergency_active"]:
            alarm_frames += 1
        if jf:
            jf.write(json.dumps(rec) + "\n")
        times.append(time.perf_counter() - t0)
        fps = len(times) / sum(times)
        if writer:
            draw(frame, tracks, active, fps, rec["emergency_active"])
            writer.write(frame)
        n += 1
        if n % 50 == 0:
            print(f"klatka {n}  FPS {fps:.1f}  alarm w {alarm_frames} klatkach", file=sys.stderr)

    total = time.perf_counter() - t_start
    cap.release()
    if writer:
        writer.release()
    if jf:
        jf.close()
    summary = {"frames": n, "alarm_frames": alarm_frames, "seconds": round(total, 2),
               "fps": round(n / total, 2) if total > 0 else 0.0, "device": vdev}
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description="Wykrywanie aktywnych pojazdow uprzywilejowanych na wideo.")
    p.add_argument("video", help="plik wejsciowy MP4")
    p.add_argument("--out", help="wideo wynikowe z ramkami i FPS")
    p.add_argument("--json", help="plik JSONL, jeden wiersz na klatke")
    p.add_argument("--device", default="CPU", choices=["CPU", "GPU", "NPU", "cpu", "gpu", "npu"])
    p.add_argument("--lightbar", default=os.environ.get("LIGHTBAR_MODEL"),
                   help="model detektora lightbara (.onnx/.pt/katalog OpenVINO); opcjonalny")
    p.add_argument("--vehicle-model", default=os.environ.get("VEHICLE_MODEL", "yolo11n.pt"))
    p.add_argument("--service-model", default=os.environ.get("SERVICE_MODEL"),
                   help="detektor pojazdow sluzb (klasy 0-3 sluzby, 4 zwykly); alarm wymaga typu "
                        "sluzby albo swiecacego lightbara; bez opcji tylko miganie")
    p.add_argument("--openvino", action="store_true",
                   help="eksportuj modele .pt do OpenVINO i uruchom przez OpenVINO")
    p.add_argument("--max-frames", type=int, default=0, help="przerwij po N klatkach (0 = calosc)")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
