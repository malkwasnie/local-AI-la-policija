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
DEBUG = bool(os.environ.get("DEBUG_FLASH"))
MIN_BOX_FRAC = _env_f("MIN_BOX_FRAC", 0.035)  # min. krotszy bok ramki pojazdu / szerokosc klatki
FLASH_ON = _env_f("FLASH_ON", 0.5)  # prog score migania dla jednej klatki
# Detektor pojazdow sluzb (opcjonalny, --service-model): klasy 0-3 sluzby, 4 zwykly.
SERVICE_NAMES = {0: "POLICJA", 1: "STRAZ", 2: "POGOTOWIE", 3: "SLUZBY", 4: "ZWYKLY"}
SERVICE_CLASSES = {0, 1, 2, 3}
SERVICE_EVERY = int(_env_f("SERVICE_EVERY", 1))
SERVICE_CONF = _env_f("SERVICE_CONF", 0.25)
SERVICE_MATCH_IOU = _env_f("SERVICE_MATCH_IOU", 0.3)
SERVICE_VOTES = int(_env_f("SERVICE_VOTES", 30))  # ile ostatnich trafien detektora pamietac
SERVICE_SHARE = _env_f("SERVICE_SHARE", 0.5)  # udzial pewnosci klas sluzb wsrod glosow
# Furtka bez typu sluzby: lightbar swiatla_wlaczone z wysoka pewnoscia w ostatnich LIGHTBAR_GATE_S s.
LIGHTBAR_GATE_CONF = _env_f("LIGHTBAR_GATE_CONF", 0.5)
LIGHTBAR_GATE_S = _env_f("LIGHTBAR_GATE_S", 1.5)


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


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def touches_edge(box, shape, margin: int = 3) -> bool:
    H, W = shape[:2]
    return box[0] <= margin or box[2] >= W - margin


def suppress_overlaps(cands: dict[int, tuple]) -> set[int]:
    """Tlumi pojazd, ktory "miga" tylko dlatego, ze jego ramka zaslania inny pojazd ze swiatlami.

    cands: {tid: (box, peak|None, score)}, peak = punkt najwiekszej zmiennosci (x, y).
    Gdy punkt migania pojazdu A lezy w ramce mniejszego pojazdu B, swiatlo nalezy do B
    (np. karetka za autem, ktorego ramka ja obejmuje), wiec A jest tlumiony.
    """
    out: set[int] = set()
    for ta, (ba, pa, sa) in cands.items():
        if sa < FLASH_ON or pa is None:
            continue
        area_a = (ba[2] - ba[0]) * (ba[3] - ba[1])
        for tb, (bb, _, _) in cands.items():
            if tb == ta:
                continue
            area_b = (bb[2] - bb[0]) * (bb[3] - bb[1])
            if area_b < 0.7 * area_a and bb[0] <= pa[0] <= bb[2] and bb[1] <= pa[1] <= bb[3]:
                out.add(ta)
                break
    return out


def dedupe_active(active: dict[int, dict], max_iou: float = 0.6) -> dict[int, dict]:
    """Dwa tracki na tym samym pojezdzie (podwojna detekcja YOLO): zostaje pewniejszy."""
    keep: dict[int, dict] = {}
    for tid, v in sorted(active.items(), key=lambda kv: -kv[1]["confidence"]):
        if all(iou(v["box_2d"], k["box_2d"]) <= max_iou for k in keep.values()):
            keep[tid] = v
    return keep


def match_detections(tracks: dict[int, list[float]], dets: list[tuple[list[float], int, float]],
                     min_iou: float = SERVICE_MATCH_IOU) -> dict[int, tuple[int, float]]:
    """Zachlanne dopasowanie detekcji (box, klasa, pewnosc) do trackow po IoU."""
    pairs = sorted(((iou(tb, d[0]), tid, j) for tid, tb in tracks.items() for j, d in enumerate(dets)),
                   reverse=True)
    out: dict[int, tuple[int, float]] = {}
    used: set[int] = set()
    for v, tid, j in pairs:
        if v < min_iou:
            break
        if tid in out or j in used:
            continue
        out[tid] = (dets[j][1], dets[j][2])
        used.add(j)
    return out


class TypeVotes:
    """Typ pojazdu z glosowania w czasie: ostatnie SERVICE_VOTES trafien detektora sluzb."""

    def __init__(self, maxlen: int = SERVICE_VOTES):
        self.maxlen = maxlen
        self.votes: dict[int, deque] = {}

    def add(self, tid: int, cls: int, conf: float) -> None:
        self.votes.setdefault(tid, deque(maxlen=self.maxlen)).append((cls, conf))

    def inherit(self, old: int, new: int) -> None:
        if old in self.votes:
            self.votes[new] = self.votes.pop(old)

    def label(self, tid: int) -> int | None:
        """Klasa o najwiekszej sumie pewnosci albo None, gdy brak glosow."""
        v = self.votes.get(tid)
        if not v:
            return None
        sums: dict[int, float] = {}
        for c, p in v:
            sums[c] = sums.get(c, 0.0) + p
        return max(sums, key=sums.get)

    def service_share(self, tid: int) -> float:
        v = self.votes.get(tid)
        if not v:
            return 0.0
        tot = sum(p for _, p in v)
        return sum(p for c, p in v if c in SERVICE_CLASSES) / tot if tot > 0 else 0.0

    def is_service(self, tid: int) -> bool:
        return self.service_share(tid) >= SERVICE_SHARE


def service_gate(votes: TypeVotes | None, tid: int, lightbar_on_recent: bool) -> bool:
    """Czy migajacy track moze dac alarm: typ sluzby z glosowania albo swiecacy lightbar.

    Bez detektora sluzb (votes None) zawsze True, jak w wersji tylko z miganiem.
    """
    if votes is None:
        return True
    return votes.is_service(tid) or lightbar_on_recent


def match_lost_tracks(tracks: dict[int, list[float]], hyst: "Hysteresis", frame: int) -> dict[int, int]:
    """Nowe numery trackow, ktore pokrywaja sie (IoU > 0,3) z niedawno zgubionym trackiem."""
    out: dict[int, int] = {}
    lost = {t: st for t, st in hyst.states.items()
            if t not in tracks and st.last_box and frame - st.last_seen <= hyst.off_frames}
    for tid, box in tracks.items():
        if tid in hyst.states or not lost:
            continue
        best = max(lost, key=lambda t: iou(box, lost[t].last_box))
        if iou(box, lost[best].last_box) > 0.3:
            out[tid] = best
            del lost[best]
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
    votes: TypeVotes | None = None
    if args.service_model:
        if Path(args.service_model).exists():
            smodel, sdev = load_model(args.service_model, args.device, args.openvino)
            votes = TypeVotes()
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

    flash = FlashDetector(fps=src_fps)
    hyst = Hysteresis(off_frames=max(1, int(round(OFF_S * src_fps))))
    lb_mem: dict[int, tuple[list[float], int, float, int, list[float]]] = {}
    lb_on_last: dict[int, int] = {}  # ostatnia klatka z lightbarem swiatla_wlaczone >= LIGHTBAR_GATE_CONF
    gate_frames = max(1, int(round(LIGHTBAR_GATE_S * src_fps)))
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
                if cls == 0 and conf >= LIGHTBAR_GATE_CONF:
                    lb_on_last[tid] = n

        # Detektor sluzb co SERVICE_EVERY klatek; glos dla tracku dopasowanego po IoU.
        if smodel is not None and n % SERVICE_EVERY == 0 and tracks:
            sr = smodel.predict(frame, conf=SERVICE_CONF, imgsz=IMGSZ, device=sdev, verbose=False)[0]
            sdets = [(b.tolist(), int(k), float(c)) for b, k, c in
                     zip(sr.boxes.xyxy.cpu().numpy(), sr.boxes.cls.cpu().tolist(), sr.boxes.conf.cpu().tolist())]
            for tid, (cls, conf) in match_detections(tracks, sdets).items():
                votes.add(tid, cls, conf)

        # Zmiana numeru tracku przez ByteTrack: nowy track przejmuje historie zgubionego.
        for new_tid, old_tid in match_lost_tracks(tracks, hyst, n).items():
            flash.inherit(old_tid, new_tid)
            hyst.states[new_tid] = hyst.states.pop(old_tid)
            if old_tid in lb_mem:
                lb_mem[new_tid] = lb_mem.pop(old_tid)
            if old_tid in lb_on_last:
                lb_on_last[new_tid] = lb_on_last.pop(old_tid)
            if votes is not None:
                votes.inherit(old_tid, new_tid)

        flash.set_frame(frame)
        cands: dict[int, tuple] = {}
        for tid, box in tracks.items():
            if min(box[2] - box[0], box[3] - box[1]) < MIN_BOX_FRAC * W:
                continue  # za maly pojazd: kilka pikseli swiatla, szum kompresji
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
            # Pojazd uciety przez krawedz kadru: ksztalt obszaru zmienia sie z klatki na klatke.
            if touches_edge(box, frame.shape):
                score = min(score, 0.49)
            if DEBUG and fr.score > 0:
                print(f"dbg f={n} t={tid} s={score:.2f} " + " ".join(f"{k}={v:.2f}" for k, v in fr.per_color.items()) + f" peak={fr.peak} box={_ibox(box)}", file=sys.stderr)
            cands[tid] = (box, lb_box, score, roi_box, fr.peak)

        suppressed = suppress_overlaps({t: (c[0], c[4], c[2]) for t, c in cands.items()})
        suppressed |= flash.reflections([t for t, c in cands.items() if c[2] >= FLASH_ON])
        active: dict[int, dict] = {}
        for tid, (box, lb_box, score, roi_box, _) in cands.items():
            lb_recent = n - lb_on_last.get(tid, -(10**9)) <= gate_frames
            flashing = (score >= FLASH_ON and tid not in suppressed
                        and service_gate(votes, tid, lb_recent))
            is_active = hyst.update(tid, n, flashing)
            st = hyst.states[tid]
            st.last_box = _ibox(box)
            if lb_box is not None and flashing:
                st.last_lightbar = _ibox(lb_box)
            if flashing:
                st.last_conf = combine_confidence(score, confs[tid])
            if is_active and tid not in suppressed:
                active[tid] = {
                    "confidence": st.last_conf,
                    "box_2d": box,
                    "lightbar_box_2d": st.last_lightbar or list(roi_box),
                }
        for tid, st in hyst.held(n, set(tracks)):
            active[tid] = {"confidence": st.last_conf, "box_2d": st.last_box,
                           "lightbar_box_2d": st.last_lightbar or st.last_box}
        if votes is not None:
            for tid, v in active.items():
                lab = votes.label(tid)
                v["label"] = SERVICE_NAMES.get(lab, "?") if lab is not None else "LIGHTBAR"
        active = dedupe_active(active)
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
    p.add_argument("--service-model", default=os.environ.get("SERVICE_MODEL"),
                   help="detektor pojazdow sluzb (klasy 0-3 sluzby, 4 zwykly); alarm wymaga typu "
                        "sluzby albo swiecacego lightbara; bez opcji tylko miganie")
    p.add_argument("--openvino", action="store_true",
                   help="eksportuj modele .pt do OpenVINO i uruchom przez OpenVINO")
    p.add_argument("--max-frames", type=int, default=0, help="przerwij po N klatkach (0 = calosc)")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
