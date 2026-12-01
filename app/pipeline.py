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
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.flash import FlashDetector, candidate_roi


def _env_f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# Klasy COCO pojazdow: car, motorcycle, bus, truck.
VEHICLE_CLASSES = [2, 3, 5, 7]
VEHICLE_CONF = _env_f("VEHICLE_CONF", 0.25)
IMGSZ = int(_env_f("IMGSZ", 640))
# Histereza decyzji: wlacza po ON_FRAMES kolejnych klatkach z miganiem, gasnie po OFF_S bez migania.
ON_FRAMES = int(_env_f("ON_FRAMES", 3))
OFF_S = _env_f("OFF_S", 1.0)
# Detektor lightbara: co ile klatek, prog pewnosci, jak dlugo pamietac ramke (klatki).
LIGHTBAR_EVERY = int(_env_f("LIGHTBAR_EVERY", 2))
LIGHTBAR_CONF = _env_f("LIGHTBAR_CONF", 0.25)
LIGHTBAR_ON_BOOST_CONF = _env_f("LIGHTBAR_ON_BOOST_CONF", 0.5)
LIGHTBAR_BOOST = _env_f("LIGHTBAR_BOOST", 0.15)
LIGHTBAR_OFF_PENALTY = _env_f("LIGHTBAR_OFF_PENALTY", 0.2)
LIGHTBAR_TTL = int(_env_f("LIGHTBAR_TTL", 6))


# ---------------------------------------------------------------- modele i urzadzenie


def is_openvino_path(path: str) -> bool:
    p = Path(path)
    return p.is_dir() or path.rstrip("/").endswith("_openvino_model")


def resolve_device(device: str, openvino: bool) -> str:
    """Nazwa urzadzenia dla ultralytics: intel:cpu/gpu/npu dla OpenVINO, inaczej cpu/mps."""
    d = device.upper()
    if openvino:
        return f"intel:{d.lower()}"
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


# ---------------------------------------------------------------- decyzja i format


@dataclass
class TrackState:
    flash_streak: int = 0
    last_flash_frame: int = -(10**9)
    active: bool = False
    last_box: list[int] | None = None
    last_lightbar: list[int] | None = None
    last_conf: float = 0.0
    last_seen: int = 0


@dataclass
class Hysteresis:
    """Wlacza szybko (on_frames kolejnych klatek migania), gasi wolno (off_frames bez migania)."""

    on_frames: int = ON_FRAMES
    off_frames: int = 30
    states: dict[int, TrackState] = field(default_factory=dict)

    def update(self, tid: int, frame: int, flashing: bool) -> bool:
        st = self.states.setdefault(tid, TrackState())
        st.last_seen = frame
        if flashing:
            st.flash_streak += 1
            st.last_flash_frame = frame
        else:
            st.flash_streak = 0
        if not st.active and st.flash_streak >= self.on_frames:
            st.active = True
        elif st.active and frame - st.last_flash_frame > self.off_frames:
            st.active = False
        return st.active

    def held(self, frame: int, seen: set[int]) -> list[tuple[int, TrackState]]:
        """Aktywne tracki niewidoczne w tej klatce (zgubione przez YOLO), w czasie podtrzymania."""
        out = []
        for tid, st in list(self.states.items()):
            if tid in seen:
                continue
            if st.active and frame - st.last_flash_frame <= self.off_frames and st.last_box:
                out.append((tid, st))
            elif frame - st.last_seen > 4 * self.off_frames:
                del self.states[tid]
            else:
                st.active = st.active and frame - st.last_flash_frame <= self.off_frames
        return out


def _ibox(b) -> list[int]:
    return [int(round(float(v))) for v in b]


def build_record(frame: int, vehicles: list[dict]) -> dict:
    """Rekord JSONL dla klatki. vehicles: dict z confidence, box_2d, lightbar_box_2d."""
    vs = [
        {
            "confidence": round(float(v["confidence"]), 2),
            "box_2d": _ibox(v["box_2d"]),
            "lightbar_box_2d": _ibox(v["lightbar_box_2d"]),
        }
        for v in vehicles
    ]
    return {"frame": int(frame), "emergency_active": bool(vs), "vehicles": vs}


def combine_confidence(flash_score: float, vehicle_conf: float) -> float:
    return float(np.clip(0.6 * flash_score + 0.4 * vehicle_conf, 0.0, 1.0))


def assign_lightbars(vehicle_boxes: dict[int, list[float]], lb_dets: list[tuple[list[float], int, float]]):
    """Przypisuje ramke lightbara do pojazdu, gdy jej srodek lezy w gornych 60% ramki pojazdu.

    Zwraca {track_id: (box, cls, conf)}; przy kilku kandydatach wybiera najpewniejszy.
    """
    out: dict[int, tuple[list[float], int, float]] = {}
    for box, cls, conf in lb_dets:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        best, best_area = None, None
        for tid, (x1, y1, x2, y2) in vehicle_boxes.items():
            if x1 <= cx <= x2 and y1 <= cy <= y1 + 0.6 * (y2 - y1):
                area = (x2 - x1) * (y2 - y1)
                if best is None or area < best_area:
                    best, best_area = tid, area
        if best is not None and (best not in out or conf > out[best][2]):
            out[best] = (box, cls, conf)
    return out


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
        label = f"#{tid} SYGNALY {v['confidence']:.2f}"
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

    writer = None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (W, H))
    jf = None
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        jf = open(args.json, "w", encoding="utf-8")

    flash = FlashDetector(fps=src_fps)
    hyst = Hysteresis(off_frames=max(1, int(round(OFF_S * src_fps))))
    lb_mem: dict[int, tuple[list[float], int, float, int, list[float]]] = {}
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

        # Detektor lightbara co LIGHTBAR_EVERY klatek; ramka pamietana wzgledem pojazdu.
        if lmodel is not None and n % LIGHTBAR_EVERY == 0 and tracks:
            lr = lmodel.predict(frame, conf=LIGHTBAR_CONF, imgsz=IMGSZ, device=ldev, verbose=False)[0]
            dets = [(b.tolist(), int(k), float(c)) for b, k, c in
                    zip(lr.boxes.xyxy.cpu().numpy(), lr.boxes.cls.cpu().tolist(), lr.boxes.conf.cpu().tolist())]
            for tid, (box, cls, conf) in assign_lightbars(tracks, dets).items():
                lb_mem[tid] = (box, cls, conf, n, tracks[tid])

        active: dict[int, dict] = {}
        for tid, box in tracks.items():
            roi_box = candidate_roi(box, frame.shape)
            if roi_box is None:
                continue
            x1, y1, x2, y2 = roi_box
            fr = flash.update(tid, frame[y1:y2, x1:x2], roi_box)
            score = fr.score
            lb_box = fr.lightbar_box
            mem = lb_mem.get(tid)
            if mem and n - mem[3] <= LIGHTBAR_TTL:
                mbox, mcls, mconf, _, vbox_then = mem
                # Przesuniecie ramki lightbara razem z pojazdem.
                dx, dy = box[0] - vbox_then[0], box[1] - vbox_then[1]
                det_box = [mbox[0] + dx, mbox[1] + dy, mbox[2] + dx, mbox[3] + dy]
                if mcls == 0 and mconf >= LIGHTBAR_ON_BOOST_CONF and score > 0:
                    score = min(1.0, score + LIGHTBAR_BOOST)
                elif mcls == 1 and mconf >= LIGHTBAR_ON_BOOST_CONF:
                    score = max(0.0, score - LIGHTBAR_OFF_PENALTY)
                if mcls == 0:
                    lb_box = det_box
            flashing = score >= 0.5
            is_active = hyst.update(tid, n, flashing)
            st = hyst.states[tid]
            st.last_box = _ibox(box)
            if lb_box is not None:
                st.last_lightbar = _ibox(lb_box)
            if flashing:
                st.last_conf = combine_confidence(score, confs[tid])
            if is_active:
                active[tid] = {
                    "confidence": st.last_conf,
                    "box_2d": box,
                    "lightbar_box_2d": st.last_lightbar or list(roi_box),
                }
        for tid, st in hyst.held(n, set(tracks)):
            active[tid] = {"confidence": st.last_conf, "box_2d": st.last_box,
                           "lightbar_box_2d": st.last_lightbar or st.last_box}
        flash.step(max_age_frames=hyst.off_frames * 2)

        rec = build_record(n, list(active.values()))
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
    p.add_argument("--openvino", action="store_true",
                   help="eksportuj modele .pt do OpenVINO i uruchom przez OpenVINO")
    p.add_argument("--max-frames", type=int, default=0, help="przerwij po N klatkach (0 = calosc)")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
