"""Backend Intel DL Streamer: detekcje i sledzenie z potoku GStreamer, decyzja w Pythonie.

Potok (skrypt `start-dlstreamer.sh` w korzeniu repo, natywnie albo w Dockerze `intel/dlstreamer`):

    filesrc ! qtdemux ! decodebin ! videoconvert ! gvadetect model=<xml> device=<dev>
      ! gvatrack ! gvametaconvert add-empty-results=true
      ! gvametapublish method=file file-format=json-lines

Skrypt jest uruchamiany osobno dla kazdego modelu. Tryb pojazdy (domyslny, POJAZDY_TRYB):
`pojazdy-legion` z gvatrack (5 klas, klasa = glos typu tracku) i lightbar (2 klasy) na calej
klatce; Decider przypisuje belke tylko do trackow sluzb. Wycinki pod detektor belki nie sa
robione (wymagaloby gvadetect inference-region=roi-list w jednym potoku, skryptu nie zmieniamy).
Tryb coco: pojazdy COCO (yolo11n), lightbar i typ sluzby (5 klas). Kazdy przebieg daje JSONL,
wiersz na klatke. Osobne przebiegi, bo `label_id` z kilku gvadetect w jednym potoku nakladaja sie
(klasa 0 to `person`, `swiatla_wlaczone` i `policja`), a skryptu nie zmieniamy.

Klatki do detektora migania i do rysowania czyta dalej cv2 w `app.pipeline.process_video`;
detekcje z JSONL trafiaja do tego samego `Decider` co przy ultralytics.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from app.pipeline import (
    LIGHTBAR_CONF,
    ROOT,
    SERVICE_CONF,
    VEHICLE_CLASSES,
    VEHICLE_CONF,
    check_model_metadata,
    find_model,
    get_mode,
)

SCRIPT = ROOT / "start-dlstreamer.sh"
SETUP = Path("/opt/intel/dlstreamer/scripts/setup_dls_env.sh")
IMAGE = os.environ.get("DLS_IMAGE", "intel/dlstreamer:latest")
# Numery dla obiektow bez id z gvatrack (nie powinny wystapic, gdy gvatrack jest w potoku).
NO_ID_BASE = 1_000_000

Obj = tuple[list[float], int, float, int | None]  # (box xyxy, label_id, pewnosc, object_id)


# ---------------------------------------------------------------- dostepnosc


def _ok(cmd: list[str], timeout: float = 20) -> bool:
    try:
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=timeout).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def detect_mode() -> str | None:
    """"native" (gvadetect w GStreamerze), "docker" (obraz IMAGE jest juz lokalnie, Linux) albo None.

    Docker tylko z obrazem pobranym wczesniej: auto nie pobiera obrazu (praca offline).
    """
    if shutil.which("gst-inspect-1.0") and _ok(["gst-inspect-1.0", "gvadetect"]):
        return "native"
    if SETUP.exists() and _ok(["bash", "-c", f"source {SETUP} >/dev/null 2>&1 && gst-inspect-1.0 gvadetect"]):
        return "native"
    if platform.system() == "Linux" and shutil.which("docker") and _ok(["docker", "image", "inspect", IMAGE]):
        return "docker"
    return None


# ---------------------------------------------------------------- JSONL z gvametapublish


def parse_jsonl(path: str | Path, fps: float | None = None, width: int | None = None,
                height: int | None = None) -> dict[int, list[Obj]]:
    """JSONL z gvametapublish -> {numer klatki: [(box, label_id, pewnosc, object_id)]}.

    Wiersz: {"objects": [{"x", "y", "w", "h", "id"?, "detection": {"label_id", "confidence", ...}}],
    "resolution": {"width", "height"}, "timestamp": ns}. Bez "objects" = pusta klatka.
    Numer klatki z timestampu (wzgledem pierwszego wiersza) gdy znane fps, inaczej kolejnosc
    wierszy. Ramki skalowane do width x height, gdy rozdzielczosc potoku jest inna.
    """
    frames: dict[int, list[Obj]] = {}
    t0 = None
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    for i, line in enumerate(lines):
        row = json.loads(line)
        ts = row.get("timestamp")
        if fps and ts is not None:
            t0 = ts if t0 is None else t0
            idx = int(round((ts - t0) * fps / 1e9))
        else:
            idx = i
        res = row.get("resolution") or {}
        sx = width / res["width"] if width and res.get("width") else 1.0
        sy = height / res["height"] if height and res.get("height") else 1.0
        objs = frames.setdefault(idx, [])
        for obj in row.get("objects", []):
            d = obj.get("detection") or {}
            if "label_id" not in d:
                continue
            x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]
            box = [x * sx, y * sy, (x + w) * sx, (y + h) * sy]
            objs.append((box, int(d["label_id"]), float(d.get("confidence", 0.0)), obj.get("id")))
    return frames


class DLStreamerDetector:
    """Zrodlo detekcji dla `app.pipeline.analyze` z gotowych JSONL (bez GStreamera w petli).

    mode "coco": vehicles z modelu COCO (klasy VEHICLE_CLASSES, id z gvatrack jako numer tracku),
    service: klatki z detektora typu albo None.
    mode "pojazdy": vehicles z `pojazdy-legion` (klasy 0-4), klasa obiektu idzie jako glos typu
    tracku ({track_id: (klasa, pewnosc)}); service ignorowane.
    lightbar: klatki z detektora belki (cala klatka) albo None.
    """

    name = "DL Streamer"

    def __init__(self, vehicles: dict[int, list[Obj]], lightbar: dict[int, list[Obj]] | None = None,
                 service: dict[int, list[Obj]] | None = None, mode: str = "coco"):
        self.vehicles, self.lightbar, self.service = vehicles, lightbar, service
        self.mode = mode
        self.use_service = service is not None or mode == "pojazdy"
        self.lightbar_calls = 0

    @staticmethod
    def _dets(frames: dict[int, list[Obj]] | None, n: int, conf: float):
        if frames is None:
            return None
        return [(box, cls, c) for box, cls, c, _ in frames.get(n, []) if c >= conf]

    def __call__(self, frame, n: int):
        tracks: dict[int, list[float]] = {}
        confs: dict[int, float] = {}
        classes: dict[int, tuple[int, float]] = {}
        allowed = range(5) if self.mode == "pojazdy" else VEHICLE_CLASSES
        for j, (box, cls, c, oid) in enumerate(self.vehicles.get(n, [])):
            if cls not in allowed or c < VEHICLE_CONF:
                continue
            tid = int(oid) if oid is not None else NO_ID_BASE + j
            if tid not in tracks or c > confs[tid]:
                tracks[tid], confs[tid], classes[tid] = box, c, (cls, c)
        if not tracks:  # jak przy ultralytics: detektory pomocnicze tylko przy pojazdach
            return tracks, confs, None, None
        if self.mode == "pojazdy":
            return tracks, confs, self._dets(self.lightbar, n, LIGHTBAR_CONF), classes
        return (tracks, confs, self._dets(self.lightbar, n, LIGHTBAR_CONF),
                self._dets(self.service, n, SERVICE_CONF))


# ---------------------------------------------------------------- uruchomienie potoku


def model_xml(model_dir: str | Path) -> Path:
    p = Path(model_dir)
    if p.suffix == ".xml":
        return p
    xmls = sorted(p.glob("*.xml"))
    if not xmls:
        raise FileNotFoundError(f"Brak pliku .xml w {p}")
    return xmls[0]


def run_script(video: str, model: str | Path, out_jsonl: str | Path, device: str, mode: str) -> Path:
    """Jeden przebieg `start-dlstreamer.sh` (gvadetect + gvatrack -> JSONL)."""
    cmd = ["bash", str(SCRIPT), f"--{mode}", str(Path(video).resolve()), str(model_xml(model)),
           str(out_jsonl), device.upper()]
    print("DL Streamer: " + " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)
    return Path(out_jsonl)


def run_detector(video: str, device: str, fps: float, width: int, height: int, mode: str = "native",
                 workdir: str | Path | None = None, tryb: str | None = None) -> DLStreamerDetector:
    """Uruchamia potok dla modeli trybu (get_mode); zwraca DLStreamerDetector.

    pojazdy: pojazdy-legion (sledzenie i typ) + lightbar. coco: COCO yolo11n + lightbar + typ sluzby.
    """
    tryb = get_mode(tryb)
    if tryb == "pojazdy":
        models = {"vehicle": find_model("vehicle"), "lightbar": find_model("lightbar"), "service": None}
    else:
        models = {"vehicle": find_model("coco"), "lightbar": find_model("lightbar", required=False),
                  "service": find_model("service", required=False)}
    for kind, path in models.items():
        if path is not None:
            check_model_metadata(path, "coco" if kind == "vehicle" and tryb == "coco" else kind)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        frames: dict[str, dict[int, list[Obj]] | None] = {}
        for kind, path in models.items():
            if path is None:
                frames[kind] = None
                continue
            out = run_script(video, path, Path(tmp) / f"{kind}.jsonl", device, mode)
            frames[kind] = parse_jsonl(out, fps, width, height)
    return DLStreamerDetector(frames["vehicle"], frames["lightbar"], frames["service"], mode=tryb)
