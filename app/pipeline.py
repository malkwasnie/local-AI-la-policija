"""Pipeline wideo: aktywne pojazdy uprzywilejowane (YOLO + ByteTrack + detektor migania).

Tryby (zmienna POJAZDY_TRYB albo --tryb):
    pojazdy (domyslny): sledzenie na detektorze `pojazdy-legion` (5 klas), typ tracku z glosowania,
        detektor belki tylko na wycinkach trackow sluzb (klasy 0-3).
    coco (zapas): sledzenie na COCO yolo11n, detektor belki i sluzb na calej klatce, jak przed zmiana.

Uzycie:
    uv run python -m app.pipeline WIDEO.mp4 --out wynik.mp4 --json wynik.jsonl \
        [--device AUTO|CPU|GPU|NPU] [--tryb pojazdy|coco] [--openvino]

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
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from app import decision as decision_mod

from app.decision import (  # noqa: F401  (stare nazwy eksportowane dla testow i wariantu DL Streamer)
    LB_FALLBACK,
    LIGHTBAR_TTL,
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
    project_box,
    service_gate,
    suppress_overlaps,
    touches_edge,
)


def _env_f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# Klasy COCO pojazdow (tryb coco): car, motorcycle, bus, truck.
VEHICLE_CLASSES = [2, 3, 5, 7]
# Wycinek do detektora belki: ramka tracku powiekszona o 15% (po 7,5% z kazdej strony).
LIGHTBAR_CROP_EXPAND = _env_f("LIGHTBAR_CROP_EXPAND", 0.15)
MODES = ("pojazdy", "coco")
VEHICLE_CONF = _env_f("VEHICLE_CONF", 0.2)
# Wlasny yaml ByteTracka (track_buffer 60, new_track_thresh 0.3); TRACKER_YAML nadpisuje.
TRACKER_YAML = os.environ.get("TRACKER_YAML", str(Path(__file__).with_name("bytetrack_miniony.yaml")))
IMGSZ = int(_env_f("IMGSZ", 640))
# Detektor lightbara: co ile klatek i prog pewnosci.
LIGHTBAR_EVERY = int(_env_f("LIGHTBAR_EVERY", 2))
LIGHTBAR_CONF = _env_f("LIGHTBAR_CONF", 0.25)
# Wycinek pod detektor belki (tryb pojazdy): "ramka" = cala ramka tracku powiekszona
# o LIGHTBAR_CROP_EXPAND; "gora" = gorna czesc ramki (LIGHTBAR_CROP_TOP wysokosci, od
# LIGHTBAR_CROP_ABOVE wysokosci nad ramka), szerokosc x LIGHTBAR_CROP_WIDEN.
LIGHTBAR_CROP = os.environ.get("LIGHTBAR_CROP", "ramka").strip().lower()
LIGHTBAR_CROP_TOP = _env_f("LIGHTBAR_CROP_TOP", 0.6)
LIGHTBAR_CROP_ABOVE = _env_f("LIGHTBAR_CROP_ABOVE", 0.1)
LIGHTBAR_CROP_WIDEN = _env_f("LIGHTBAR_CROP_WIDEN", 1.15)
# 0: wycinek mniejszy niz wejscie modelu nie jest powiekszany (dopelnienie szarym do IMGSZ).
LIGHTBAR_UPSCALE = bool(int(_env_f("LIGHTBAR_UPSCALE", 1)))
# Zapasowy detektor belki (yolo26n-512px-40ep, klasa 3 lightbar, bez stanu wl./wyl.):
# uruchamiany na tym samym wycinku, gdy lightbar-legion nie dal ramki swiatla_wlaczone.
# 1 = model z models/ (LIGHTBAR_FALLBACK_MODEL), 0 = wylaczony.
LIGHTBAR_FALLBACK = os.environ.get("LIGHTBAR_FALLBACK", "0").strip()
LIGHTBAR_FALLBACK_CONF = _env_f("LIGHTBAR_FALLBACK_CONF", 0.25)
LIGHTBAR_FALLBACK_CLASS = 3  # lightbar w yolo26n-512px-40ep
# Detektor pojazdow sluzb (opcjonalny, --service-model): co ile klatek i prog pewnosci.
SERVICE_EVERY = int(_env_f("SERVICE_EVERY", 1))
SERVICE_CONF = _env_f("SERVICE_CONF", 0.25)


# ---------------------------------------------------------------- modele i urzadzenie

ROOT = Path(__file__).resolve().parent.parent
# Domyslne modele (format OpenVINO, bez pobierania): zmienna srodowiskowa -> models/ -> ../modele-lightbar/.
# vehicle: detektor sledzacy trybu pojazdy; coco: detektor sledzacy trybu coco;
# service: detektor typu na calej klatce w trybie coco (ten sam model co vehicle).
DEFAULT_MODELS = {
    "vehicle": ("VEHICLE_MODEL", "pojazdy-legion-n640-20261201_openvino_model"),
    "lightbar": ("LIGHTBAR_MODEL", "lightbar-legion-n640-20261201_openvino_model"),
    "service": ("SERVICE_MODEL", "pojazdy-legion-n640-20261201_openvino_model"),
    "coco": ("COCO_MODEL", "yolo11n_openvino_model"),
    "fallback": ("LIGHTBAR_FALLBACK_MODEL", "yolo26n-512px-40ep_openvino_model"),
}
# Oczekiwana liczba klas i rozmiar wejscia (sprawdzane w metadata.yaml i po wczytaniu modelu).
EXPECTED_CLASSES = {"vehicle": 5, "service": 5, "lightbar": 2, "coco": 80, "fallback": 4}
EXPECTED_IMGSZ = 640
IMGSZ_BY_KIND = {"fallback": 512}  # wyjatki od EXPECTED_IMGSZ
# Model pojazdow moze miec wejscie 640 albo 1024 (EVdet z internetu jest uczony na 1024).
VEHICLE_IMGSZ = (640, 1024)
# Model pojazdow z innym zestawem klas (np. EVdet, 9 klas): nazwa klasy modelu -> nasza klasa
# (0 policja, 1 straz_pozarna, 2 pogotowie, 3 inne_sluzby, 4 zwykly). Dopasowanie po fragmencie
# nazwy (bez wielkosci liter), pierwsza pasujaca pozycja wygrywa; klasy bez dopasowania sa pomijane.
VEHICLE_NAME_MAP = (
    (("policja", "police"), 0),
    (("straz", "fire"), 1),
    (("pogotowie", "ambulance", "medical"), 2),
    (("inne_sluzby", "rescue"), 3),
    (("zwykly", "car", "motorcycle", "bus", "truck", "van", "military"), 4),
)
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


def get_mode(mode: str | None = None) -> str:
    """Tryb silnika: argument, inaczej zmienna POJAZDY_TRYB, inaczej "pojazdy"."""
    m = (mode or os.environ.get("POJAZDY_TRYB") or "pojazdy").strip().lower()
    if m not in MODES:
        raise ValueError(f"Nieznany tryb {m!r} (POJAZDY_TRYB): {', '.join(MODES)}.")
    return m


def _metadata_file(path: str | Path) -> Path | None:
    p = Path(path)
    if p.is_dir():
        return p / "metadata.yaml"
    if p.suffix == ".xml":
        return p.parent / "metadata.yaml"
    return None


def read_metadata(f: Path) -> dict:
    """Pola `imgsz` (lista albo liczba) i `names` ({id: nazwa}) z metadata.yaml eksportu ultralytics.

    Wlasny parser tych dwoch pol: PyYAML nie jest w zaleznosciach projektu.
    """
    meta: dict = {}
    key = None
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith((" ", "-")):
            k, _, v = line.partition(":")
            key = k.strip()
            v = v.strip()
            if key == "imgsz":
                meta["imgsz"] = int(v) if v else []
            elif key == "names":
                meta["names"] = {}
            continue
        item = line.strip()
        if key == "imgsz" and item.startswith("-"):
            meta["imgsz"].append(int(item[1:].strip()))
        elif key == "names" and ":" in item:
            i, _, name = item.partition(":")
            meta["names"][int(i)] = name.strip().strip("'\"")
    return meta


def vehicle_class_map(names: dict[int, str]) -> dict[int, int]:
    """{klasa modelu: nasza klasa 0..4} wg VEHICLE_NAME_MAP; klasy bez dopasowania pominiete."""
    out = {}
    for i, name in names.items():
        low = str(name).lower()
        for keys, ours in VEHICLE_NAME_MAP:
            if any(k in low for k in keys):
                out[int(i)] = ours
                break
    return out


def class_map(names: dict[int, str] | None, kind: str) -> dict[int, int] | None:
    """Mapowanie klas modelu na nasza konwencje albo None (klasy modelu juz sa nasze).

    Liczba klas rowna EXPECTED_CLASSES[kind]: None. Model pojazdow (vehicle) z inna liczba klas:
    mapowanie po nazwach, jesli trafia co najmniej jedna klase sluzby (0..3). Inaczej None i
    sprawdzenie liczby klas zglasza blad.
    """
    if names is None or len(names) == EXPECTED_CLASSES[kind] or kind != "vehicle":
        return None
    m = vehicle_class_map(dict(names))
    return m if any(v < 4 for v in m.values()) else None


def check_model_metadata(path: str | Path, kind: str) -> dict | None:
    """Sprawdza metadata.yaml modelu OpenVINO: liczba klas (`names`) i `imgsz`.

    imgsz: 640 (model pojazdow: 640 albo 1024, IMGSZ_BY_KIND dla wyjatkow). Model pojazdow z innym
    zestawem klas jest przyjmowany, gdy nazwy klas daja sie zmapowac (class_map); mapowanie
    trafia do meta["class_map"]. Dla .pt/.onnx bez metadata.yaml nic nie robi (klasy sa sprawdzane
    po wczytaniu, check_names). Zwraca wczytane metadane albo None. Niezgodnosc: ValueError.
    """
    f = _metadata_file(path)
    if f is None or not f.exists():
        if f is not None:
            raise FileNotFoundError(f"Brak {f}: katalog modelu OpenVINO bez metadata.yaml.")
        return None
    meta = read_metadata(f)
    names = meta.get("names") or {}
    want = EXPECTED_CLASSES[kind]
    meta["class_map"] = class_map(names, kind)
    if len(names) != want and meta["class_map"] is None:
        raise ValueError(f"{f}: model {kind} ma {len(names)} klas ({list(names.values())[:6]}), "
                         f"oczekiwano {want}. Zly model w {DEFAULT_MODELS[kind][0]}?")
    imgsz = meta.get("imgsz")
    sizes = imgsz if isinstance(imgsz, list) else [imgsz]
    allowed = VEHICLE_IMGSZ if kind == "vehicle" else (IMGSZ_BY_KIND.get(kind, EXPECTED_IMGSZ),)
    if imgsz is None or any(int(v) not in allowed or int(v) != int(sizes[0]) for v in sizes if v is not None):
        want_sz = " albo ".join(f"{v}x{v}" for v in allowed)
        raise ValueError(f"{f}: imgsz={imgsz}, oczekiwano {want_sz}.")
    return meta


def check_names(model, path: str, kind: str) -> dict[int, int] | None:
    """Liczba klas wczytanego modelu (dotyczy tez .pt/.onnx bez metadata.yaml).

    Zwraca mapowanie klas (class_map) dla modelu pojazdow z innym zestawem klas, inaczej None.
    """
    names = getattr(model, "names", None)
    cmap = class_map(names, kind)
    if names is not None and len(names) != EXPECTED_CLASSES[kind] and cmap is None:
        raise ValueError(f"{path}: model {kind} ma {len(names)} klas, oczekiwano {EXPECTED_CLASSES[kind]}.")
    return cmap


def model_imgsz(path: str | Path) -> int:
    """Rozmiar wejscia z metadata.yaml modelu OpenVINO; bez metadata.yaml IMGSZ."""
    f = _metadata_file(path)
    if f is None or not f.exists():
        return IMGSZ
    sz = read_metadata(f).get("imgsz")
    sz = sz[0] if isinstance(sz, list) and sz else sz
    return int(sz) if sz else IMGSZ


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


def load_model(path: str, device: str, openvino_flag: bool, kind: str | None = None):
    """Zwraca (model, device_str). OpenVINO: katalog *_openvino_model albo --openvino z .pt.

    kind (vehicle, lightbar, service, coco): sprawdzenie metadata.yaml i liczby klas.
    """
    from ultralytics import YOLO

    if openvino_flag and path.endswith(".pt"):
        path = export_openvino(path)
    ov = is_openvino_path(path)
    if kind:
        check_model_metadata(path, kind)
    model = YOLO(path, task="detect")
    if kind:
        check_names(model, path, kind)
    return model, resolve_device(device, ov)


def expand_box(box, width: int, height: int, frac: float = LIGHTBAR_CROP_EXPAND) -> list[int]:
    """Ramka powiekszona o `frac` szerokosci i wysokosci (po polowie z kazdej strony), w kadrze."""
    x1, y1, x2, y2 = (float(v) for v in box)
    dx, dy = (x2 - x1) * frac / 2, (y2 - y1) * frac / 2
    return [max(0, int(x1 - dx)), max(0, int(y1 - dy)),
            min(width, int(round(x2 + dx))), min(height, int(round(y2 + dy)))]


def top_box(box, width: int, height: int, top: float = LIGHTBAR_CROP_TOP, above: float = LIGHTBAR_CROP_ABOVE,
            widen: float = LIGHTBAR_CROP_WIDEN) -> list[int]:
    """Gorna czesc ramki pojazdu pod detektor belki, w kadrze.

    Wysokosc: od `above` wysokosci ramki nad gorna krawedzia do `top` wysokosci w dol;
    szerokosc: x `widen` wokol srodka. Belka zajmuje wtedy wiekszy ulamek wejscia modelu.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = x2 - x1, y2 - y1
    cx, half = (x1 + x2) / 2, bw * widen / 2
    return [max(0, int(cx - half)), max(0, int(y1 - above * bh)),
            min(width, int(round(cx + half))), min(height, int(round(y1 + top * bh)))]


def lightbar_crop_box(box, width: int, height: int, kind: str | None = None) -> list[int]:
    """Wycinek pod detektor belki wg LIGHTBAR_CROP (ramka albo gora)."""
    kind = kind or LIGHTBAR_CROP
    if kind == "gora":
        return top_box(box, width, height)
    if kind == "ramka":
        return expand_box(box, width, height)
    raise ValueError(f"LIGHTBAR_CROP={kind!r}: ramka albo gora.")


def pad_to(img, size: int):
    """Obraz mniejszy niz size x size dopelniony szarym (114) w prawo i w dol, bez skalowania.

    Wspolrzedne detekcji na wyniku sa wspolrzednymi obrazu wejsciowego (lewy gorny rog w 0, 0).
    """
    import numpy as np

    h, w = img.shape[:2]
    if h >= size and w >= size:
        return img
    out = np.full((max(h, size), max(w, size), 3), 114, dtype=img.dtype)
    out[:h, :w] = img
    return out


def clip_dets(dets, w: int, h: int) -> list[tuple[list[float], int, float]]:
    """Ramki przyciete do obrazu w x h; ramki calkiem poza nim odrzucone."""
    out = []
    for b, cls, conf in dets:
        x1, y1, x2, y2 = max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3])
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            out.append(([x1, y1, x2, y2], cls, conf))
    return out


def crop_to_frame(dets, crop_box) -> list[tuple[list[float], int, float]]:
    """Detekcje z wycinka (box w pikselach wycinka) -> piksele klatki."""
    ox, oy = crop_box[0], crop_box[1]
    return [([b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy], cls, conf) for b, cls, conf in dets]


def _dets(result) -> list[tuple[list[float], int, float]]:
    """Wynik ultralytics -> lista (box xyxy, klasa, pewnosc)."""
    return [(b.tolist(), int(k), float(c)) for b, k, c in
            zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist())]


# Detekcje jednej klatki: (tracki {id: box}, pewnosci {id: conf}, lightbar albo None, sluzby albo None).
FrameDets = tuple[dict[int, list[float]], dict[int, float], list | None, list | None]


class CocoDetector:
    """Tryb coco (zapas): COCO yolo11n + ByteTrack, detektor belki i sluzb na calej klatce.

    Wywolanie `det(frame, n)` zwraca FrameDets dla klatki n. Detektory pomocnicze dzialaja
    co LIGHTBAR_EVERY / SERVICE_EVERY klatek i tylko gdy sa pojazdy (inaczej None).
    """

    mode = "coco"

    def __init__(self, vehicle_model: str, lightbar: str | None, service_model: str | None,
                 device: str, openvino: bool, vehicle_conf: float | None = None,
                 lightbar_conf: float | None = None):
        self.vconf = VEHICLE_CONF if vehicle_conf is None else vehicle_conf
        self.lconf = LIGHTBAR_CONF if lightbar_conf is None else lightbar_conf
        self.vpath, self.lpath = vehicle_model, lightbar
        self.vmodel, self.vdev = load_model(vehicle_model, device, openvino, "coco")
        self.lmodel, self.ldev = load_model(lightbar, device, openvino, "lightbar") if lightbar else (None, None)
        self.smodel, self.sdev = (load_model(service_model, device, openvino, "service")
                                  if service_model else (None, None))
        self.use_service = self.smodel is not None
        self.device = self.vdev
        self.name = "OpenVINO" if is_openvino_path(vehicle_model) or openvino else "PyTorch"
        self.lightbar_calls = 0  # liczba wywolan detektora belki (do pomiarow)

    def __call__(self, frame, n: int) -> FrameDets:
        res = self.vmodel.track(
            frame, persist=True, tracker=TRACKER_YAML, classes=VEHICLE_CLASSES,
            conf=self.vconf, imgsz=IMGSZ, device=self.vdev, verbose=False,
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
            self.lightbar_calls += 1
            lb_dets = _dets(self.lmodel.predict(frame, conf=self.lconf, imgsz=IMGSZ, device=self.ldev,
                                                verbose=False)[0])
        service_dets = None
        if self.smodel is not None and n % SERVICE_EVERY == 0 and tracks:
            service_dets = _dets(self.smodel.predict(frame, conf=SERVICE_CONF, imgsz=IMGSZ, device=self.sdev,
                                                     verbose=False)[0])
        return tracks, confs, lb_dets, service_dets


# Dawna nazwa (tryb coco).
UltralyticsDetector = CocoDetector


class PojazdyDetector:
    """Tryb pojazdy: `pojazdy-legion` (0 policja, 1 straz, 2 pogotowie, 3 inne_sluzby, 4 zwykly) + ByteTrack.

    `det(frame, n)` zwraca tracki wszystkich 5 klas i {track_id: (klasa, pewnosc)} jako glosy typu;
    model z innym zestawem klas (EVdet, 9 klas) jest mapowany na te 5 klas po nazwach (vmap);
    lightbar nie jest liczony tutaj, tylko w `lightbar_crops`, ktore Decider wola dla trackow
    z typem sluzby (po glosowaniu).
    """

    mode = "pojazdy"
    use_service = True
    fmodel = None  # detektor zapasowy belki (LIGHTBAR_FALLBACK), domyslnie brak
    fallback_calls = 0
    vconf = VEHICLE_CONF
    lconf = LIGHTBAR_CONF
    vmap: dict[int, int] | None = None  # klasy modelu pojazdow -> nasze 0..4 (None: juz nasze)
    vimgsz = IMGSZ  # wejscie modelu pojazdow (z metadata.yaml)

    def __init__(self, vehicle_model: str, lightbar: str | None, device: str, openvino: bool,
                 fallback: str | None = None, vehicle_conf: float | None = None,
                 lightbar_conf: float | None = None):
        """lightbar None: bez detektora belki (alarm tylko z migania i typu)."""
        self.vconf = VEHICLE_CONF if vehicle_conf is None else vehicle_conf
        self.lconf = LIGHTBAR_CONF if lightbar_conf is None else lightbar_conf
        self.vpath, self.lpath, self.fpath = vehicle_model, lightbar, fallback
        self.vmodel, self.vdev = load_model(vehicle_model, device, openvino, "vehicle")
        self.vmap = check_names(self.vmodel, vehicle_model, "vehicle")
        self.vimgsz = model_imgsz(vehicle_model)
        self.lmodel, self.ldev = load_model(lightbar, device, openvino, "lightbar") if lightbar else (None, None)
        self.fmodel, self.fdev = load_model(fallback, device, openvino, "fallback") if fallback else (None, None)
        self.device = self.vdev
        self.name = "OpenVINO" if is_openvino_path(vehicle_model) or openvino else "PyTorch"
        self.lightbar_calls = 0  # liczba wycinkow przepuszczonych przez detektor belki
        self.fallback_calls = 0  # wywolania detektora zapasowego

    def track(self, frame):
        return self.vmodel.track(frame, persist=True, tracker=TRACKER_YAML, conf=self.vconf,
                                 imgsz=self.vimgsz, device=self.vdev, verbose=False)[0]

    def predict_lightbar(self, crop):
        h, w = crop.shape[:2]
        img = crop if LIGHTBAR_UPSCALE else pad_to(crop, IMGSZ)
        dets = _dets(self.lmodel.predict(img, conf=self.lconf, imgsz=IMGSZ, device=self.ldev,
                                         verbose=False)[0])
        return dets if img is crop else clip_dets(dets, w, h)

    def predict_fallback(self, crop):
        """Detektor zapasowy: tylko klasa lightbar, zwracana jako LB_FALLBACK (bez stanu wl./wyl.)."""
        sz = IMGSZ_BY_KIND["fallback"]
        h, w = crop.shape[:2]
        img = crop if LIGHTBAR_UPSCALE else pad_to(crop, sz)
        dets = _dets(self.fmodel.predict(img, conf=LIGHTBAR_FALLBACK_CONF, imgsz=sz, device=self.fdev,
                                         classes=[LIGHTBAR_FALLBACK_CLASS], verbose=False)[0])
        dets = [(b, LB_FALLBACK, c) for b, k, c in dets if k == LIGHTBAR_FALLBACK_CLASS]
        return dets if img is crop else clip_dets(dets, w, h)

    def __call__(self, frame, n: int) -> FrameDets:
        res = self.track(frame)
        tracks: dict[int, list[float]] = {}
        confs: dict[int, float] = {}
        classes: dict[int, tuple[int, float]] = {}
        if res.boxes is not None and res.boxes.id is not None:
            for b, tid, k, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.int().cpu().tolist(),
                                    res.boxes.cls.cpu().tolist(), res.boxes.conf.cpu().tolist()):
                k = int(k)
                if self.vmap is not None:
                    if k not in self.vmap:
                        continue  # klasa modelu spoza naszej konwencji
                    k = self.vmap[k]
                tracks[tid] = b.tolist()
                confs[tid] = c
                classes[tid] = (k, float(c))
        return tracks, confs, None, classes

    def lightbar_crops(self, frame, n: int, boxes: dict[int, list[float]]):
        """Detektor belki na wycinkach trackow sluzb; {track_id: [(box, klasa, pewnosc)]} albo None.

        Co LIGHTBAR_EVERY klatek; wycinek wg LIGHTBAR_CROP (lightbar_crop_box), przyciety do kadru,
        wyniki przeliczone na piksele klatki. Wycinki po kolei (model OpenVINO ma batch 1).
        Gdy lightbar-legion nie dal ramki swiatla_wlaczone, a detektor zapasowy jest wczytany,
        ten sam wycinek idzie do niego (klasa LB_FALLBACK).
        """
        if n % LIGHTBAR_EVERY != 0 or not boxes or getattr(self, "lmodel", True) is None:
            return None
        h, w = frame.shape[:2]
        out: dict[int, list] = {}
        for tid, box in boxes.items():
            cb = lightbar_crop_box(box, w, h)
            if cb[2] - cb[0] < 8 or cb[3] - cb[1] < 8:
                continue
            crop = frame[cb[1]:cb[3], cb[0]:cb[2]]
            self.lightbar_calls += 1
            dets = self.predict_lightbar(crop)
            if self.fmodel is not None and not any(cls == 0 for _, cls, _ in dets):
                self.fallback_calls += 1
                dets = dets + self.predict_fallback(crop)
            out[tid] = crop_to_frame(dets, cb)
        return out


# ---------------------------------------------------------------- rysowanie


FPS_MIN_SAMPLES = 10  # napis FPS na wideo dopiero od tej klatki (wczesniej "FPS --")
# Ramki belki rysowane przez tyle klatek od detekcji (przesuwane z pojazdem); domyslnie LIGHTBAR_TTL.
LIGHTBAR_DRAW_AGE = int(_env_f("LIGHTBAR_DRAW_AGE", LIGHTBAR_TTL))


def current_lightbars(lb_mem: dict, tracks: dict, n: int) -> list[tuple[list[int], int, float]]:
    """Swieze wykrycia belki (obie klasy) przeniesione na ramke pojazdu; tylko do rysowania."""
    out = []
    for tid, (mbox, cls, conf, seen, vbox_then) in lb_mem.items():
        if tid not in tracks or n - seen > LIGHTBAR_DRAW_AGE:
            continue
        out.append((_ibox(project_box(mbox, vbox_then, tracks[tid])), cls, conf))
    return out


def draw(frame, all_tracks, active, fps, emergency, label: str | None = None,
         lightbars: list | None = None):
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
        if v.get("lightbar_box_2d") is not None:
            lx1, ly1, lx2, ly2 = _ibox(v["lightbar_box_2d"])
            cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 255, 255), 2)
    # Wszystkie swieze wykrycia belki: wlaczone zolta cienka ramka, wylaczone szara.
    for (lx1, ly1, lx2, ly2), cls, conf in lightbars or []:
        color = {0: (0, 255, 255), LB_FALLBACK: (0, 165, 255)}.get(cls, (170, 170, 170))
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), color, 1)
        txt = f"belka {({0: 'wl', LB_FALLBACK: 'z2'}).get(cls, 'wyl')} {conf:.2f}"
        cv2.putText(frame, txt, (lx1, ly2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    h = frame.shape[0]
    scale = max(0.6, h / 1080 * 1.2)
    head = (f"FPS {fps:5.1f}" if fps > 0 else "FPS   --") + (f"  {label}" if label else "")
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
    lightbars: list = field(default_factory=list)  # swieze wykrycia belki do rysowania


def analyze(cap, detect: Callable[[object, int], FrameDets], fps: float, width: int, height: int,
            use_service: bool = False, max_frames: int = 0,
            lightbar_alarm: bool | None = None) -> Iterator[FrameResult]:
    """Petla klatka po klatce: odczyt -> detekcje -> Decider. Wspolna dla run() i process_video()."""
    decider = Decider(fps, width, height, use_service=use_service,
                      strict=getattr(detect, "mode", None) == "pojazdy", lightbar_alarm=lightbar_alarm)
    lb_crops = getattr(detect, "lightbar_crops", None)
    times: deque = deque(maxlen=30)
    n = 0
    while not (max_frames and n >= max_frames):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        tracks, confs, lb_dets, service_dets = detect(frame, n)
        lb_fn = (lambda boxes, f=frame, k=n: lb_crops(f, k, boxes)) if lb_crops else None
        rec, active = decider.step(frame, tracks, confs, lb_dets, service_dets, lightbar_fn=lb_fn)
        dt = time.perf_counter() - t0
        if n > 0:  # pierwsza klatka zawiera kompilacje modelu na urzadzeniu (sekundy)
            times.append(dt)
        roll_fps = len(times) / sum(times) if sum(times) > 0 else 0.0
        yield FrameResult(n, frame, tracks, rec, active, decider.strobe_energy, dt * 1000.0,
                          roll_fps,
                          current_lightbars(decider.lb_mem, tracks, n))
        n += 1


def run(args) -> dict:
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Nie moge otworzyc wideo: {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    det = build_detector(getattr(args, "tryb", None), args.device, args.openvino,
                         vehicle=args.vehicle_model, lightbar=args.lightbar, service=args.service_model)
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
    first_alarm = None
    t_start = time.perf_counter()
    for r in analyze(cap, det, src_fps, W, H, use_service=det.use_service, max_frames=args.max_frames):
        if r.record["emergency_active"]:
            alarm_frames += 1
            first_alarm = r.index if first_alarm is None else first_alarm
        if jf:
            jf.write(json.dumps(r.record) + "\n")
        if writer:
            draw(r.frame, r.tracks, r.active, r.fps if r.index >= FPS_MIN_SAMPLES else 0.0, r.record["emergency_active"], lightbars=r.lightbars)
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
    summary = {"mode": det.mode, "frames": n, "alarm_frames": alarm_frames, "first_alarm": first_alarm,
               "seconds": round(total, 2), "fps": round(n / total, 2) if total > 0 else 0.0,
               "lightbar_calls_per_frame": round(det.lightbar_calls / n, 3) if n else 0.0,
               "device": det.vdev}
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


NO_LIGHTBAR = "brak"  # lightbar_model="brak": bez detektora belki


def build_detector(mode: str | None, device: str, openvino: bool = True, *, vehicle: str | None = None,
                   lightbar: str | None = None, service: str | None = None,
                   vehicle_conf: float | None = None, lightbar_conf: float | None = None):
    """Detektor ultralytics dla trybu (get_mode). Sciezki None = find_model (zmienne srodowiskowe, models/).

    pojazdy: VEHICLE_MODEL i LIGHTBAR_MODEL wymagane. coco: COCO_MODEL wymagany, lightbar
    i SERVICE_MODEL opcjonalne (brak = tylko miganie / bez typu sluzby).
    lightbar="brak": bez detektora belki. vehicle_conf, lightbar_conf None: VEHICLE_CONF, LIGHTBAR_CONF.
    """
    mode = get_mode(mode)
    confs = {"vehicle_conf": vehicle_conf, "lightbar_conf": lightbar_conf}
    no_lb = lightbar == NO_LIGHTBAR
    if mode == "pojazdy":
        fallback = None
        if LIGHTBAR_FALLBACK not in {"", "0"} and not no_lb:
            fallback = LIGHTBAR_FALLBACK if LIGHTBAR_FALLBACK != "1" else find_model("fallback")
        return PojazdyDetector(vehicle or find_model("vehicle"),
                               None if no_lb else (lightbar or find_model("lightbar")),
                               device, openvino, fallback=fallback, **confs)
    lightbar = None if no_lb else (lightbar or find_model("lightbar", required=False))
    service = service or find_model("service", required=False)
    return CocoDetector(vehicle or find_model("coco"), lightbar, service, device, openvino, **confs)


def _openvino_detector(device: str, **kw):
    return build_detector(kw.pop("tryb", None), device, openvino=True, **kw)


def auto_backend(mode: str | None = None) -> str:
    """Backend dla backend="auto": INTEL_PIPELINE_BACKEND, gdy ustawiona; inaczej wg trybu.

    pojazdy: POJAZDY_AUTO_BACKEND (domyslnie "openvino": belka na wycinkach; "auto" = DL Streamer,
    gdy dostepny, jak przed zmiana).
    coco: "auto" (DL Streamer, gdy dostepny, inaczej OpenVINO).
    """
    env = os.environ.get("INTEL_PIPELINE_BACKEND", "").strip().lower()
    if env:
        return env
    if get_mode(mode) == "pojazdy":
        return os.environ.get("POJAZDY_AUTO_BACKEND", "openvino").strip().lower()
    return "auto"


def make_detector(backend: str, video: str, device: str, fps: float, width: int, height: int, **opts):
    """Zwraca (detektor, nazwa backendu). backend: auto, openvino, dlstreamer.

    opts: tryb, vehicle, lightbar, vehicle_conf, lightbar_conf (None = domyslne). Wlasne modele
    lub progi przy backend="auto" wybieraja OpenVINO (DL Streamer bierze modele z find_model).
    """
    from app import dlstreamer

    custom = any(v is not None for k, v in opts.items() if k != "tryb")
    if backend == "auto":
        backend = "openvino" if custom else auto_backend(opts.get("tryb"))
    if backend not in {"auto", "openvino", "dlstreamer"}:
        raise ValueError(f"Nieznany backend {backend!r}: auto, openvino albo dlstreamer.")
    if backend in {"auto", "dlstreamer"}:
        mode = dlstreamer.detect_mode()
        if mode is None and backend == "dlstreamer":
            raise RuntimeError("DL Streamer niedostepny: brak gvadetect w GStreamerze i obrazu "
                               f"{dlstreamer.IMAGE} w Dockerze.")
        if mode is not None:
            try:
                det = dlstreamer.run_detector(video, device, fps, width, height, mode=mode,
                                              tryb=opts.get("tryb"))
                return det, f"DL Streamer ({mode})"
            except Exception as e:  # noqa: BLE001
                if backend == "dlstreamer":
                    raise
                print(f"DL Streamer nie zadzialal ({e}), przechodze na OpenVINO.", file=sys.stderr)
    return _openvino_detector(device, **opts), "OpenVINO"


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
    vehicle_model: str | None = None,
    lightbar_model: str | None = None,
    vehicle_conf: float | None = None,
    lightbar_conf: float | None = None,
    tryb: str | None = None,
    alarm_z_belki: bool | None = None,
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
    vehicle_model, lightbar_model: sciezki modeli (lightbar_model="brak" = bez detektora belki);
    vehicle_conf, lightbar_conf: progi; tryb: pojazdy albo coco. None = zmienne srodowiskowe
    i domyslne. Podanie modelu lub progu przy backend="auto" wybiera OpenVINO.
    alarm_z_belki: alarm, gdy detektor belki widzi swiatla_wlaczone na tracku sluzby, takze bez
    migania (tryb pojazdy); None = zmienna POJAZDY_ALARM_Z_BELKI (domyslnie wlaczone).

    Po zakonczeniu `process_video.last_run` (dict): backend, device, tryb, modele i progi
    faktycznie uzyte, liczba klatek i avg_fps (do wyswietlenia w UI; nie trafia do JSON jury).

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
            backend_label = label
        else:
            detector, label = make_detector(backend, str(input_mp4_path), device, fps, W, H,
                                            tryb=tryb, vehicle=vehicle_model, lightbar=lightbar_model,
                                            vehicle_conf=vehicle_conf, lightbar_conf=lightbar_conf)
        backend_label = label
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
                                 max_frames=max_frames, lightbar_alarm=alarm_z_belki):
                    jf.write(json.dumps(r.record) + "\n")
                    frame_data = {**r.record, "strobe_energy": round(float(r.strobe_energy), 3)}
                    metadata.append(frame_data)
                    draw(r.frame, r.tracks, r.active, r.fps if r.index >= FPS_MIN_SAMPLES else 0.0, r.record["emergency_active"], label,
                         lightbars=r.lightbars)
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
    process_video.last_run = run_info(detector, backend_label, device, len(metadata), avg_fps)
    process_video.last_run["alarm_z_belki"] = (decision_mod.LIGHTBAR_ALARM if alarm_z_belki is None
                                               else bool(alarm_z_belki))
    return metadata, avg_fps


def run_info(detector, backend: str, device: str, frames: int, avg_fps: float) -> dict:
    """Opis przebiegu dla UI: backend, modele, progi i przelaczniki wariantu belki."""
    from app import decision, flash

    return {
        "backend": backend, "device": device, "tryb": getattr(detector, "mode", None),
        "vehicle_model": getattr(detector, "vpath", None),
        "lightbar_model": getattr(detector, "lpath", None),
        "fallback_model": getattr(detector, "fpath", None),
        "vehicle_conf": getattr(detector, "vconf", VEHICLE_CONF),
        "lightbar_conf": getattr(detector, "lconf", LIGHTBAR_CONF),
        "lightbar_crop": LIGHTBAR_CROP, "lightbar_every": LIGHTBAR_EVERY,
"lightbar_flash_box": decision.LIGHTBAR_FLASH_BOX,
        "flash_halves": flash.FLASH_HALVES,
        "frames": frames, "avg_fps": round(avg_fps, 2),
    }


process_video.last_run = {}


def main(argv=None):
    p = argparse.ArgumentParser(description="Wykrywanie aktywnych pojazdow uprzywilejowanych na wideo.")
    p.add_argument("video", help="plik wejsciowy MP4")
    p.add_argument("--out", help="wideo wynikowe z ramkami i FPS")
    p.add_argument("--json", help="plik JSONL, jeden wiersz na klatke")
    p.add_argument("--device", default="CPU", type=str.upper, choices=list(DEVICES))
    p.add_argument("--tryb", choices=list(MODES), default=None,
                   help="pojazdy (domyslnie, albo zmienna POJAZDY_TRYB): sledzenie na pojazdy-legion, "
                        "belka na wycinkach sluzb; coco: dawny silnik na COCO yolo11n")
    p.add_argument("--lightbar", default=None,
                   help="model detektora belki (.onnx/.pt/katalog OpenVINO); domyslnie LIGHTBAR_MODEL albo models/")
    p.add_argument("--vehicle-model", default=None,
                   help="detektor sledzacy: tryb pojazdy VEHICLE_MODEL (5 klas albo mapowane po nazwach), tryb coco COCO_MODEL "
                        "(yolo11n); domyslnie z models/ albo ../modele-lightbar/")
    p.add_argument("--service-model", default=None,
                   help="tryb coco: detektor typu sluzby na calej klatce (domyslnie SERVICE_MODEL albo models/)")
    p.add_argument("--openvino", action="store_true",
                   help="eksportuj modele .pt do OpenVINO i uruchom przez OpenVINO")
    p.add_argument("--max-frames", type=int, default=0, help="przerwij po N klatkach (0 = calosc)")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
