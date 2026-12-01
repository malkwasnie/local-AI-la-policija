"""Pipeline wideo: aktywne pojazdy uprzywilejowane (YOLO + ByteTrack + detektor migania).

Uzycie:
    uv run python -m app.pipeline WIDEO.mp4 --out wynik.mp4 --json wynik.jsonl \
        [--device AUTO|CPU|GPU|NPU] [--lightbar SCIEZKA.onnx|.pt|katalog_openvino] \
        [--vehicle-model yolo11n.pt|katalog_openvino] [--openvino]

Z Pythona (interfejs Streamlit `app.py`, `run_cli.py`):
    metadata, avg_fps = process_video(wejscie.mp4, wynik.mp4, wynik.json, device="AUTO")
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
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

ROOT = Path(__file__).resolve().parent.parent
# Domyslne modele (format OpenVINO, bez pobierania): zmienna srodowiskowa -> models/ -> ../modele-lightbar/.
DEFAULT_MODELS = {
    "vehicle": ("VEHICLE_MODEL", "yolo11n_openvino_model"),
    "lightbar": ("LIGHTBAR_MODEL", "lightbar-legion-n640-20261201_openvino_model"),
    "service": ("SERVICE_MODEL", "pojazdy-legion-n640-20261201_openvino_model"),
}
DEVICES = ("AUTO", "CPU", "GPU", "NPU")


def model_dirs(root: Path | None = None) -> list[Path]:
    root = root or ROOT
    return [root / "models", root.parent / "modele-lightbar"]


def find_model(kind: str, required: bool = True, root: Path | None = None) -> str | None:
    """Sciezka modelu `kind` (vehicle, lightbar, service) bez siegania do sieci.

    Kolejnosc: zmienna srodowiskowa (VEHICLE_MODEL, LIGHTBAR_MODEL, SERVICE_MODEL),
    `models/` w repo, `../modele-lightbar/`. Brak modelu: FileNotFoundError z lista
    sprawdzonych miejsc (albo None przy required=False).
    """
    env, name = DEFAULT_MODELS[kind]
    value = os.environ.get(env)
    if value:
        if Path(value).exists():
            return value
        raise FileNotFoundError(f"{env}={value}: brak pliku lub katalogu modelu.")
    checked = [d / name for d in model_dirs(root)]
    for path in checked:
        if path.exists():
            return str(path)
    if not required:
        return None
    raise FileNotFoundError(
        f"Brak modelu {kind} ({name}). Sprawdzone: {', '.join(str(p) for p in checked)}. "
        f"Ustaw {env}=sciezka albo skopiuj katalog do models/. Modele nie sa pobierane z sieci."
    )


def is_openvino_path(path: str) -> bool:
    p = Path(path)
    return p.is_dir() or path.rstrip("/").endswith("_openvino_model")


def resolve_device(device: str, openvino: bool) -> str:
    """Nazwa urzadzenia dla ultralytics.

    OpenVINO (ultralytics >= 8.4): cpu -> CPU, xpu -> iGPU Intela, npu -> NPU (dawne intel:gpu),
    auto -> urzadzenie AUTO OpenVINO (CPU, gdy OpenVINO nie widzi innych urzadzen).
    PyTorch: cpu, mps na Macu, cuda 0 gdzie indziej; AUTO -> wybor ultralytics (cuda albo cpu).
    """
    d = device.upper()
    if openvino:
        return {"AUTO": "auto", "CPU": "cpu", "GPU": "xpu", "NPU": "npu"}[d]
    if d == "AUTO":
        return ""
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


# Detekcje jednej klatki: (tracki {id: box}, pewnosci {id: conf}, lightbar albo None, sluzby albo None).
FrameDets = tuple[dict[int, list[float]], dict[int, float], list | None, list | None]


class UltralyticsDetector:
    """Detektory przez ultralytics (OpenVINO albo PyTorch): pojazdy + ByteTrack, lightbar, sluzby.

    Wywolanie `det(frame, n)` zwraca FrameDets dla klatki n. Detektory pomocnicze dzialaja
    co LIGHTBAR_EVERY / SERVICE_EVERY klatek i tylko gdy sa pojazdy (inaczej None).
    """

    def __init__(self, vehicle_model: str, lightbar: str | None, service_model: str | None,
                 device: str, openvino: bool):
        self.vmodel, self.vdev = load_model(vehicle_model, device, openvino)
        self.lmodel, self.ldev = load_model(lightbar, device, openvino) if lightbar else (None, None)
        self.smodel, self.sdev = load_model(service_model, device, openvino) if service_model else (None, None)
        self.use_service = self.smodel is not None
        self.device = self.vdev
        self.name = "OpenVINO" if is_openvino_path(vehicle_model) or openvino else "PyTorch"

    def __call__(self, frame, n: int) -> FrameDets:
        res = self.vmodel.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=VEHICLE_CLASSES,
            conf=VEHICLE_CONF, imgsz=IMGSZ, device=self.vdev, verbose=False,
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
        if self.lmodel is not None and n % LIGHTBAR_EVERY == 0 and tracks:
            lb_dets = _dets(self.lmodel.predict(frame, conf=LIGHTBAR_CONF, imgsz=IMGSZ, device=self.ldev,
                                                verbose=False)[0])
        service_dets = None
        if self.smodel is not None and n % SERVICE_EVERY == 0 and tracks:
            service_dets = _dets(self.smodel.predict(frame, conf=SERVICE_CONF, imgsz=IMGSZ, device=self.sdev,
                                                     verbose=False)[0])
        return tracks, confs, lb_dets, service_dets


# ---------------------------------------------------------------- rysowanie


def draw(frame, all_tracks, active, fps, emergency, label: str | None = None):
    for tid, box in all_tracks.items():
        if tid in active:
            continue
        x1, y1, x2, y2 = _ibox(box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
        cv2.putText(frame, f"#{tid}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    for tid, v in active.items():
        x1, y1, x2, y2 = _ibox(v["box_2d"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        text = f"#{tid} {v.get('label', 'SYGNALY')} {v['confidence']:.2f}"
        cv2.putText(frame, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        lx1, ly1, lx2, ly2 = _ibox(v["lightbar_box_2d"])
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 255, 255), 2)
    h = frame.shape[0]
    scale = max(0.6, h / 1080 * 1.2)
    head = f"FPS {fps:5.1f}" + (f"  {label}" if label else "")
    cv2.putText(frame, head, (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, head, (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), 2)
    if emergency:
        cv2.putText(frame, "POJAZD UPRZYWILEJOWANY", (10, int(65 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 255), 2)


# ---------------------------------------------------------------- petla


@dataclass
class FrameResult:
    index: int  # numer klatki od 0
    frame: object  # obraz BGR (numpy), jeszcze bez rysunkow
    tracks: dict[int, list[float]]
    record: dict  # {frame, emergency_active, vehicles}
    active: dict[int, dict]
    strobe_energy: float  # najwyzsza ocena migania w klatce (0..1)
    latency_ms: float  # odczyt + detekcja + decyzja tej klatki
    fps: float  # srednia kroczaca z 30 ostatnich klatek


def analyze(cap, detect: Callable[[object, int], FrameDets], fps: float, width: int, height: int,
            use_service: bool = False, max_frames: int = 0) -> Iterator[FrameResult]:
    """Petla klatka po klatce: odczyt -> detekcje -> Decider. Wspolna dla run() i process_video()."""
    decider = Decider(fps, width, height, use_service=use_service)
    times: deque = deque(maxlen=30)
    n = 0
    while not (max_frames and n >= max_frames):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        tracks, confs, lb_dets, service_dets = detect(frame, n)
        rec, active = decider.step(frame, tracks, confs, lb_dets, service_dets)
        dt = time.perf_counter() - t0
        times.append(dt)
        yield FrameResult(n, frame, tracks, rec, active, decider.strobe_energy, dt * 1000.0,
                          len(times) / sum(times) if sum(times) > 0 else 0.0)
        n += 1


def run(args) -> dict:
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Nie moge otworzyc wideo: {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    lightbar = args.lightbar
    if lightbar and not Path(lightbar).exists():
        print(f"Brak modelu lightbara {lightbar}, tylko detektor migania.", file=sys.stderr)
        lightbar = None
    service = args.service_model
    if service and not Path(service).exists():
        print(f"Brak modelu sluzb {service}, alarm bez sprawdzania typu.", file=sys.stderr)
        service = None
    det = UltralyticsDetector(args.vehicle_model, lightbar, service, args.device, args.openvino)

    writer = None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (W, H))
    jf = None
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        jf = open(args.json, "w", encoding="utf-8")

    n = 0
    alarm_frames = 0
    t_start = time.perf_counter()
    for r in analyze(cap, det, src_fps, W, H, use_service=det.use_service, max_frames=args.max_frames):
        if r.record["emergency_active"]:
            alarm_frames += 1
        if jf:
            jf.write(json.dumps(r.record) + "\n")
        if writer:
            draw(r.frame, r.tracks, r.active, r.fps, r.record["emergency_active"])
            writer.write(r.frame)
        n += 1
        if n % 50 == 0:
            print(f"klatka {n}  FPS {r.fps:.1f}  alarm w {alarm_frames} klatkach", file=sys.stderr)

    total = time.perf_counter() - t_start
    cap.release()
    if writer:
        writer.release()
    if jf:
        jf.close()
    summary = {"frames": n, "alarm_frames": alarm_frames, "seconds": round(total, 2),
               "fps": round(n / total, 2) if total > 0 else 0.0, "device": det.vdev}
    print(json.dumps(summary, ensure_ascii=False))
    return summary


# ---------------------------------------------------------------- process_video (interfejs UI)


def ffmpeg_exe() -> str | None:
    """ffmpeg z paczki imageio-ffmpeg (dziala offline), inaczej systemowy."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001  (brak paczki albo binarki)
        return shutil.which("ffmpeg")


class VideoOut:
    """Zapis MP4 odtwarzalny w przegladarce (H.264, yuv420p, faststart) przez ffmpeg na potoku.

    Dzwiek z pliku zrodlowego jest kopiowany (AAC), gdy jest. Bez ffmpeg: cv2 mp4v
    (st.video w przegladarce takiego pliku zwykle nie odtworzy).
    """

    def __init__(self, path: str, fps: float, width: int, height: int, audio_from: str | None = None):
        self.path = path
        self.proc = None
        self.cv_writer = None
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        exe = ffmpeg_exe()
        if exe is None:
            print("Brak ffmpeg, zapis mp4v przez OpenCV (bez H.264).", file=sys.stderr)
            self.cv_writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            return
        cmd = [exe, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.6f}", "-i", "pipe:0"]
        if audio_from:
            cmd += ["-i", audio_from, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"]
        cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame) -> None:
        if self.cv_writer is not None:
            self.cv_writer.write(frame)
            return
        try:
            self.proc.stdin.write(frame.tobytes())
        except BrokenPipeError as e:
            raise RuntimeError(f"ffmpeg przerwal zapis: {self.proc.stderr.read().decode(errors='replace')}") from e

    def close(self) -> None:
        if self.cv_writer is not None:
            self.cv_writer.release()
            return
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg zakonczyl sie bledem: {err.strip()}")


def jsonl_path(output_json_path: str) -> Path:
    p = Path(output_json_path)
    out = p.with_suffix(".jsonl")
    return out if out != p else p.with_name(p.stem + ".frames.jsonl")


def _openvino_detector(device: str) -> UltralyticsDetector:
    return UltralyticsDetector(find_model("vehicle"), find_model("lightbar"), find_model("service"),
                               device, openvino=True)


def make_detector(backend: str, video: str, device: str, fps: float, width: int, height: int):
    """Zwraca (detektor, nazwa backendu). backend: auto, openvino, dlstreamer."""
    from app import dlstreamer

    if backend == "auto":
        backend = os.environ.get("INTEL_PIPELINE_BACKEND", "auto")
    if backend not in {"auto", "openvino", "dlstreamer"}:
        raise ValueError(f"Nieznany backend {backend!r}: auto, openvino albo dlstreamer.")
    if backend in {"auto", "dlstreamer"}:
        mode = dlstreamer.detect_mode()
        if mode is None and backend == "dlstreamer":
            raise RuntimeError("DL Streamer niedostepny: brak gvadetect w GStreamerze i obrazu "
                               f"{dlstreamer.IMAGE} w Dockerze.")
        if mode is not None:
            try:
                det = dlstreamer.run_detector(video, device, fps, width, height, mode=mode)
                return det, f"DL Streamer ({mode})"
            except Exception as e:  # noqa: BLE001
                if backend == "dlstreamer":
                    raise
                print(f"DL Streamer nie zadzialal ({e}), przechodze na OpenVINO.", file=sys.stderr)
    return _openvino_detector(device), "OpenVINO"


def process_video(
    input_mp4_path: str,
    output_mp4_path: str,
    output_json_path: str,
    device: str = "AUTO",
    progress_callback: Callable[[float], None] | None = None,
    frame_callback: Callable | None = None,
    backend: str = "auto",
    *,
    detector: Callable[[object, int], FrameDets] | None = None,
    max_frames: int | None = None,
) -> tuple[list[dict], float]:
    """Analiza MP4 dla interfejsu (`app.py`) i `run_cli.py`.

    Zapisuje: wideo H.264 z ramkami i FPS (output_mp4_path), JSON z tablica rekordow
    {frame, emergency_active, vehicles} (output_json_path) i JSONL obok (to samo, wiersz na klatke).

    device: AUTO, CPU, GPU, NPU (OpenVINO). backend: auto (DL Streamer, gdy dostepny,
    inaczej OpenVINO; zmienna INTEL_PIPELINE_BACKEND nadpisuje auto), openvino, dlstreamer.
    progress_callback(p): p w 0..1. frame_callback(frame_bgr, frame_data, cur_fps, latency_ms,
    idx, total) co 4. klatke; idx liczony od 1, frame_data = rekord + strobe_energy.
    detector: wlasne zrodlo detekcji `det(frame, n) -> FrameDets` (testy); pomija wybor backendu.
    max_frames: limit klatek (None = zmienna MAX_FRAMES albo calosc).

    Zwraca (metadata, avg_fps): metadata = lista rekordow z dodanym strobe_energy,
    avg_fps = klatki / czas calego przetwarzania.
    """
    device = device.upper().replace("IGPU", "GPU")
    if device not in DEVICES:
        raise ValueError(f"Nieobslugiwane urzadzenie {device}: {', '.join(DEVICES)}.")
    if max_frames is None:
        max_frames = int(os.environ.get("MAX_FRAMES", 0))
    paths = {Path(p).resolve() for p in (input_mp4_path, output_mp4_path, output_json_path)}
    if len(paths) != 3:
        raise ValueError("Wejscie, wyjscie MP4 i JSON musza miec rozne sciezki.")

    t_start = time.perf_counter()
    cap = cv2.VideoCapture(str(input_mp4_path))
    if not cap.isOpened():
        raise ValueError(f"Nie moge otworzyc wideo: {input_mp4_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames) if total > 0 else max_frames

    try:
        if detector is not None:
            label = getattr(detector, "name", "detektor")
        else:
            detector, label = make_detector(backend, str(input_mp4_path), device, fps, W, H)
        label = f"{label} {device}"
        if progress_callback:
            progress_callback(0.0)

        out = VideoOut(str(output_mp4_path), fps, W, H, audio_from=str(input_mp4_path))
        jl = jsonl_path(output_json_path)
        jl.parent.mkdir(parents=True, exist_ok=True)
        metadata: list[dict] = []
        try:
            with open(jl, "w", encoding="utf-8") as jf:
                for r in analyze(cap, detector, fps, W, H, use_service=getattr(detector, "use_service", False),
                                 max_frames=max_frames):
                    jf.write(json.dumps(r.record) + "\n")
                    frame_data = {**r.record, "strobe_energy": round(float(r.strobe_energy), 3)}
                    metadata.append(frame_data)
                    draw(r.frame, r.tracks, r.active, r.fps, r.record["emergency_active"], label)
                    out.write(r.frame)
                    idx = r.index + 1
                    if frame_callback and idx % 4 == 0:
                        frame_callback(r.frame, frame_data, r.fps, r.latency_ms, idx, total)
                    if progress_callback and total > 0 and idx % 4 == 0:
                        progress_callback(min(idx / total, 1.0))
        finally:
            out.close()
    finally:
        cap.release()

    Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        # format jury: lista klatek w kolejnosci, bez numeru klatki i strobe_energy
        json.dump([{k: m[k] for k in ("emergency_active", "vehicles")} for m in metadata], f, indent=1)
    if progress_callback:
        progress_callback(1.0)
    elapsed = time.perf_counter() - t_start
    avg_fps = len(metadata) / elapsed if elapsed > 0 else 0.0
    return metadata, avg_fps


def main(argv=None):
    p = argparse.ArgumentParser(description="Wykrywanie aktywnych pojazdow uprzywilejowanych na wideo.")
    p.add_argument("video", help="plik wejsciowy MP4")
    p.add_argument("--out", help="wideo wynikowe z ramkami i FPS")
    p.add_argument("--json", help="plik JSONL, jeden wiersz na klatke")
    p.add_argument("--device", default="CPU", type=str.upper, choices=list(DEVICES))
    p.add_argument("--lightbar", default=os.environ.get("LIGHTBAR_MODEL"),
                   help="model detektora lightbara (.onnx/.pt/katalog OpenVINO); opcjonalny")
    p.add_argument("--vehicle-model", default=os.environ.get("VEHICLE_MODEL")
                   or find_model("vehicle", required=False) or "yolo11n.pt",
                   help="detektor pojazdow COCO; domyslnie models/yolo11n_openvino_model "
                        "(albo ../modele-lightbar/), yolo11n.pt gdy go nie ma")
    p.add_argument("--service-model", default=os.environ.get("SERVICE_MODEL"),
                   help="detektor pojazdow sluzb (klasy 0-3 sluzby, 4 zwykly); alarm wymaga typu "
                        "sluzby albo swiecacego lightbara; bez opcji tylko miganie")
    p.add_argument("--openvino", action="store_true",
                   help="eksportuj modele .pt do OpenVINO i uruchom przez OpenVINO")
    p.add_argument("--max-frames", type=int, default=0, help="przerwij po N klatkach (0 = calosc)")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
