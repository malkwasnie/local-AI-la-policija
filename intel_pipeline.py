"""Lokalny silnik MP4. INTEL_PIPELINE_BACKEND=dlstreamer wymusza DL Streamer; auto i openvino to silnik OpenVINO.

Zmienne srodowiskowe sciezki OpenVINO (czytane przy tworzeniu detektora):
  VEHICLE_MODEL, LIGHTBAR_MODEL  katalog z jednym *.xml albo sciezka do .xml (wzgledna od ROOT);
                                 domyslnie modele legion n640. Rozmiar wejscia (H, W) z modelu.
  VEHICLE_CONF (0.44), VEHICLE_CONF_ZOOM (0.34), LIGHTBAR_CONF (0.20)  progi pewnosci.
  PIPELINE_ZOOM  auto (domyslnie: zoom gdy wejscie pojazdow < 1024 px szer.) | 1 | 0.
  LIGHTBAR_MODE  kadr (domyslnie: lightbar na tym samym widoku co pojazdy) |
                 wycinki (lightbar na wycinkach wokol max. 3 pojazdow sluzb).
Zmienne obu silnikow (czytane w process_video):
  ROOF_ROI  luzny (domyslnie) | ostry | brak: alarm z gornych 25% ramki pojazdu, gdy model nie wykryl belki.
  LIGHTBAR_STATE  uzycie klasy z modelu belki (swiatla_wlaczone / swiatla_wylaczone):
                  nigdy (domyslnie): alarm z migania HSV albo z 3 detekcji swiatla_wlaczone w ostatniej sekundzie;
                    bez alarmu dla pojazdu, u ktorego model widzial tylko zgaszona belke,
                  dodaj: jak nigdy, bez tej blokady,  ignoruj: tylko miganie HSV (zachowanie sprzed zmiany),
                  blokuj | wymagaj | model: warianty z pomiaru, opis w README.
  DRAW_UNCONFIRMED  0 (domyslnie: rysowane sa pojazdy z belka z modelu albo z alarmem) | 1 (wszystkie pojazdy sluzb).
  DLS_MODE  --native | --docker | --sudo-docker: wymusza sposob uruchomienia DL Streamera (domyslnie wybor skryptu).
Po process_video slownik LAST_RUN opisuje ostatni przebieg (modele, wejscia, czasy inferencji).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings
import imageio_ffmpeg
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from siren_audio import siren_seconds

ROOT = Path(__file__).resolve().parent

# Klasy: 0..2 pojazdy uprzywilejowane (policja, straz_pozarna, pogotowie), 3 lightbar.
# Modele pojazdow moga miec wiecej klas (np. 1280px: inne_sluzby, zwykly) - uwzgledniane sa tylko 0..2.
# Modele i progi: zmienne srodowiskowe opisane w docstringu modulu.
LABELS = ["policja", "straz_pozarna", "pogotowie", "lightbar"]
EMERGENCY_CLASSES = {0, 1, 2}
LIGHTBAR_CLASS = 3
LIGHTBAR_OFF_CLASS = 4  # belka, ktora model belki opisal jako swiatla_wylaczone
LIGHTBAR_CLASSES = {LIGHTBAR_CLASS, LIGHTBAR_OFF_CLASS}
LIGHTBAR_OFF_NAME = "swiatla_wylaczone"
LIGHTBAR_STATE_WINDOW = 1.0  # s; okno, w ktorym liczone sa detekcje swiatla_wlaczone
VEHICLE_CLASS_NAMES = ["policja", "straz_pozarna", "pogotowie"]
LAST_RUN = {}


def _env_float(name, default):
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} nie jest liczba") from None


def _env_choice(name, default, allowed):
    value = os.getenv(name, default)
    if value not in allowed:
        raise ValueError(f"{name}={value!r}; dozwolone: {', '.join(allowed)}")
    return value


def _resolve_model(env_name, default):
    """Zwraca sciezke do jedynego pliku .xml wskazanego zmienna (katalog albo .xml)."""
    value = os.getenv(env_name, default)
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    if path.is_dir():
        xmls = sorted(path.glob("*.xml"))
        if not xmls:
            raise FileNotFoundError(f"{env_name}: brak pliku .xml w katalogu {path}")
        if len(xmls) > 1:
            raise ValueError(f"{env_name}: wiele plikow .xml w {path}: "
                             f"{[x.name for x in xmls]}; wskaz konkretny plik")
        return xmls[0]
    if path.suffix == ".xml" and path.is_file():
        return path
    raise FileNotFoundError(f"{env_name}: {path} nie jest katalogiem modelu ani plikiem .xml")


def _read_names(xml_path):
    """Nazwy klas z metadata.yaml obok .xml (prosty parser, bez PyYAML); None gdy brak pliku."""
    meta = xml_path.parent / "metadata.yaml"
    if not meta.is_file():
        return None
    names, inside = {}, False
    for line in meta.read_text(encoding="utf-8").splitlines():
        if not inside:
            inside = line.strip() == "names:" and not line.startswith(" ")
            continue
        m = re.match(r"^\s+(\d+):\s*(.*?)\s*$", line)
        if not m:
            break
        names[int(m.group(1))] = m.group(2).strip("'\"")
    if not names:
        raise ValueError(f"{meta}: brak sekcji names:")
    return [names[i] for i in sorted(names)]


def _load_model(core, env_name, default, device, is_vehicle):
    xml = _resolve_model(env_name, default)
    compiled = core.compile_model(str(xml), device, {"PERFORMANCE_HINT": "LATENCY"})
    in_shape = compiled.input(0).partial_shape
    if not in_shape.is_static or len(in_shape) != 4:
        raise ValueError(f"{xml}: wymagane statyczne wejscie NCHW, jest {in_shape}")
    h, w = int(in_shape[2].get_length()), int(in_shape[3].get_length())
    channels = int(compiled.output(0).partial_shape[1].get_length())
    names = _read_names(xml)
    if names is None:
        warnings.warn(f"{xml.parent}: brak metadata.yaml, pomijam kontrole klas")
    else:
        if is_vehicle and names[:3] != VEHICLE_CLASS_NAMES:
            raise ValueError(f"{xml}: pierwsze 3 klasy to {names}, oczekiwano {VEHICLE_CLASS_NAMES}")
        if channels != 4 + len(names):
            raise ValueError(f"{xml}: wyjscie ma {channels} kanalow, a klas {len(names)} "
                             f"({names}); oczekiwano {4 + len(names)}")
    return compiled, (h, w), xml


def _letterbox(img_bgr, hw):
    """Letterbox do (H, W) z wypelnieniem 114; zwraca tensor NCHW i (ratio, px, py)."""
    H, W = hw
    ch, cw = img_bgr.shape[:2]
    ratio = min(H / ch, W / cw)
    rw, rh = max(1, round(cw * ratio)), max(1, round(ch * ratio))
    px, py = (W - rw) // 2, (H - rh) // 2
    image = np.full((H, W, 3), 114, np.uint8)
    image[py:py + rh, px:px + rw] = cv2.resize(img_bgr, (rw, rh))
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return tensor, (ratio, px, py)


def _decode(out, thresh, is_vehicle, mapping, offset, off_index=None):
    """Wyjscie [1, 4+nc, N] -> lista (klasa, pewnosc, [x1, y1, x2, y2]) w ukladzie kadru."""
    ratio, px, py = mapping
    ox, oy = offset
    rows = out[0].T
    if is_vehicle:
        classes = rows[:, 4:].argmax(axis=1)
        scores = rows[:, 4:].max(axis=1)
        keep = (scores >= thresh) & (classes < 3)
        labels = classes[keep]
    else:
        scores = rows[:, 4:].max(axis=1)
        keep = scores >= thresh
        labels = rows[:, 4:].argmax(axis=1)[keep]
    boxes = rows[keep, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    confidence = scores[keep]
    result = []
    for i in np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), confidence.tolist(), thresh, .55)).flatten():
        a, b, bw, bh = boxes[i]
        coords = (np.array([a - px, b - py, a + bw - px, b + bh - py]) / ratio).round().astype(int)
        coords = [coords[0] + ox, coords[1] + oy, coords[2] + ox, coords[3] + oy]
        if coords[2] > coords[0] and coords[3] > coords[1]:
            if is_vehicle:
                cls_id = int(labels[i])
            else:
                cls_id = LIGHTBAR_OFF_CLASS if int(labels[i]) == off_index else LIGHTBAR_CLASS
            result.append((cls_id, float(confidence[i]), coords))
    return result


def _detector(device, tmp, source, backend=None):
    backend = backend or os.getenv("INTEL_PIPELINE_BACKEND", "auto")
    if backend not in {"auto", "dlstreamer", "openvino"}:
        raise ValueError("Nieznany INTEL_PIPELINE_BACKEND")
    if backend == "dlstreamer":
        # Pojazdy i belka: dwa gvadetect na pelnym kadrze; progi i mapowanie klas po nazwie tutaj.
        v_xml = _resolve_model("VEHICLE_MODEL", "models/pojazdy-legion-n640-20261201_openvino_model")
        l_xml = _resolve_model("LIGHTBAR_MODEL", "models/lightbar-legion-n640-20261201_openvino_model")
        v_conf = _env_float("VEHICLE_CONF", .44)
        l_conf = _env_float("LIGHTBAR_CONF", .20)
        if min(v_conf, l_conf) < .1:
            raise ValueError("DL Streamer wykrywa od progu 0.1; VEHICLE_CONF i LIGHTBAR_CONF musza byc >= 0.1")
        l_names = _read_names(l_xml)
        if l_names is None:
            raise FileNotFoundError(f"{l_xml.parent}: brak metadata.yaml, nie znam etykiet belki")
        vehicle_ids = {name: i for i, name in enumerate(VEHICLE_CLASS_NAMES)}
        path = tmp / "frames.jsonl"
        dls_mode = _env_choice("DLS_MODE", "", ("", "--native", "--docker", "--sudo-docker"))
        subprocess.run(["bash", ROOT / "start-dlstreamer.sh", *([dls_mode] if dls_mode else []), source, v_xml,
                        path, device, l_xml], check=True)
        _detector.dls_info = dict(
            backend="dlstreamer",
            vehicle_model=str(v_xml.relative_to(ROOT)) if v_xml.is_relative_to(ROOT) else str(v_xml),
            lightbar_model=str(l_xml.relative_to(ROOT)) if l_xml.is_relative_to(ROOT) else str(l_xml),
            zoom=False, lightbar_mode="kadr")
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                vehicles, lights = [], []
                for item in json.loads(line).get("objects", []):
                    d = item["detection"]
                    x, y = item["x"], item["y"]
                    box = [x, y, x + item["w"], y + item["h"]]
                    if d["label"] in vehicle_ids and d["confidence"] >= v_conf:
                        vehicles.append((vehicle_ids[d["label"]], d["confidence"], box))
                    elif d["label"] in l_names and d["confidence"] >= l_conf:
                        state = LIGHTBAR_OFF_CLASS if d["label"] == LIGHTBAR_OFF_NAME else LIGHTBAR_CLASS
                        lights.append((state, d["confidence"], box))
                # jak LIGHTBAR_MODE=kadr: belka liczy sie tylko w klatce z pojazdem sluzb
                yield vehicles + lights if vehicles else vehicles
        return

    v_conf = _env_float("VEHICLE_CONF", .44)
    v_conf_zoom = _env_float("VEHICLE_CONF_ZOOM", .34)
    l_conf = _env_float("LIGHTBAR_CONF", .20)
    zoom_mode = _env_choice("PIPELINE_ZOOM", "auto", ("auto", "1", "0"))
    lightbar_mode = _env_choice("LIGHTBAR_MODE", "kadr", ("kadr", "wycinki"))

    core = ov.Core()
    core.set_property({"CACHE_DIR": str(ROOT / ".cache" / "openvino")})
    vehicles, v_hw, v_xml = _load_model(core, "VEHICLE_MODEL",
                                        "models/pojazdy-legion-n640-20261201_openvino_model",
                                        device, True)
    lights, l_hw, l_xml = _load_model(core, "LIGHTBAR_MODEL",
                                      "models/lightbar-legion-n640-20261201_openvino_model",
                                      device, False)
    zoom = {"auto": v_hw[1] < 1024, "1": True, "0": False}[zoom_mode]

    l_names = _read_names(l_xml) or []
    l_off = l_names.index(LIGHTBAR_OFF_NAME) if LIGHTBAR_OFF_NAME in l_names else None

    def _run_lights(crop_bgr, offset):
        tensor, mapping = _letterbox(crop_bgr, l_hw)
        return _decode(lights(tensor)[lights.output(0)], l_conf, False, mapping, offset, l_off)

    def _infer_crop(crop_bgr, offset_x, offset_y, is_zoom=False):
        tensor, mapping = _letterbox(crop_bgr, v_hw)
        crop_res = _decode(vehicles(tensor)[vehicles.output(0)],
                           v_conf_zoom if is_zoom else v_conf, True, mapping, (offset_x, offset_y))
        if lightbar_mode == "kadr" and any(d[0] in EMERGENCY_CLASSES for d in crop_res):
            crop_res.extend(_run_lights(crop_bgr, (offset_x, offset_y)))
        return crop_res

    def _lightbar_crops(frame, vehicles_final):
        h, w = frame.shape[:2]
        found = []
        for _, _, (x1, y1, x2, y2) in sorted(vehicles_final, key=lambda d: -d[1])[:3]:
            mx, my = .15 * (x2 - x1), .15 * (y2 - y1)
            cx1, cy1 = max(0, int(round(x1 - mx))), max(0, int(round(y1 - my)))
            cx2, cy2 = min(w, int(round(x2 + mx))), min(h, int(round(y2 + my)))
            if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                continue
            found.extend(_run_lights(frame[cy1:cy2, cx1:cx2], (cx1, cy1)))
        return found

    def predict(frame):
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        # 1. Detekcja na pelnym kadrze (bliskie i srednie pojazdy)
        raw_detections = _infer_crop(frame, 0, 0, is_zoom=False)

        # 2. ZOOM na szeroka strefe drogi (10%-90% szerokosci, 15%-80% wysokosci)
        zx1, zy1 = int(w * 0.10), int(h * 0.15)
        zx2, zy2 = int(w * 0.90), int(h * 0.80)
        if zoom and (zx2 - zx1) >= 160 and (zy2 - zy1) >= 120:
            raw_detections.extend(_infer_crop(frame[zy1:zy2, zx1:zx2], zx1, zy1, is_zoom=True))

        # 3. Polaczenie wynikow z widokow i usuniecie duplikatow przez NMS
        final_result = []
        for cls_group in (EMERGENCY_CLASSES, LIGHTBAR_CLASSES):
            if lightbar_mode == "wycinki" and LIGHTBAR_CLASS in cls_group:
                raw_detections.extend(_lightbar_crops(frame, final_result))
            grp = [d for d in raw_detections if d[0] in cls_group]
            if not grp:
                continue
            g_boxes = [[d[2][0], d[2][1], d[2][2] - d[2][0], d[2][3] - d[2][1]] for d in grp]
            g_scores = [d[1] for d in grp]
            for idx in np.asarray(cv2.dnn.NMSBoxes(g_boxes, g_scores, .20, .50)).flatten():
                cls_id, conf, coords = grp[idx]
                coords = np.clip(coords, 0, [w, h, w, h]).tolist()
                final_result.append((cls_id, conf, coords))

        predict.last_ms = (time.perf_counter() - t0) * 1000
        return final_result

    predict.last_ms = None
    predict.info = dict(
        vehicle_model=str(v_xml.relative_to(ROOT)) if v_xml.is_relative_to(ROOT) else str(v_xml),
        lightbar_model=str(l_xml.relative_to(ROOT)) if l_xml.is_relative_to(ROOT) else str(l_xml),
        vehicle_input_hw=f"{v_hw[0]}x{v_hw[1]}", lightbar_input_hw=f"{l_hw[0]}x{l_hw[1]}",
        zoom=zoom, lightbar_mode=lightbar_mode)

    while True:
        yield predict


def _iou(a, b):
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return overlap / max(1, area(a) + area(b) - overlap)


def _klt_features(gray, box):
    h, w = gray.shape
    x1, y1, x2, y2 = np.asarray(box).round().astype(int)
    x1, x2 = np.clip([x1, x2], 0, w)
    y1, y2 = np.clip([y1, y2], 0, h)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None
    points = cv2.goodFeaturesToTrack(
        gray[y1:y2, x1:x2], maxCorners=40, qualityLevel=.01,
        minDistance=4, blockSize=5,
    )
    if points is not None:
        points += np.array([[[x1, y1]]], dtype=np.float32)
    return points


def _klt_step(frame, tracks, state):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    previous = state.get("gray")
    if previous is not None:
        h, w = gray.shape
        for track in tracks.values():
            points = track.get("points")
            if points is None or len(points) < 3:
                track["flow_valid"] = False
                track["points"] = _klt_features(gray, track["klt_box"])
                continue
            moved, status, _ = cv2.calcOpticalFlowPyrLK(
                previous, gray, points, None, winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01),
            )
            if moved is None or status is None:
                track["flow_valid"] = False
                track["points"] = _klt_features(gray, track["klt_box"])
                continue
            valid = status.reshape(-1).astype(bool)
            new_points = moved.reshape(-1, 2)
            valid &= np.isfinite(new_points).all(axis=1)
            old, new = points.reshape(-1, 2)[valid], new_points[valid]
            if len(new) < 3:
                track["flow_valid"] = False
                track["points"] = _klt_features(gray, track["klt_box"])
                continue
            dx, dy = np.median(new - old, axis=0)
            box = np.asarray(track["klt_box"], dtype=float) + [dx, dy, dx, dy]
            track["klt_box"] = box.clip([0, 0, 0, 0], [w, h, w, h]).tolist()
            track["points"] = new.reshape(-1, 1, 2).astype(np.float32)
            track["flow_valid"] = True
    state["gray"] = gray
    return gray


def _annotate(frame, boxes, tracks, t, klt_state, hsv_sensitivity=.5, roof_roi="luzny", draw_unconfirmed=False,
              lightbar_state="nigdy"):
    gray = _klt_step(frame, tracks, klt_state)
    observed = boxes is not None
    boxes = boxes or []
    h, w = frame.shape[:2]

    cars = sorted(
        (b for b in boxes if b[0] in EMERGENCY_CLASSES and ((b[2][2] - b[2][0]) * (b[2][3] - b[2][1])) < 0.6 * w * h),
        key=lambda b: -b[1]
    )

    predictions = {}
    for key, track in list(tracks.items()):
        age = t - track["t"]
        if age > .65:
            del tracks[key]
            continue
        predictions[key] = np.asarray(track["klt_box"]).round().clip(0, [w, h, w, h]).astype(int).tolist()

    keys = []
    used = set()
    for index, (cls, score, box) in enumerate(cars):
        matches = [(_iou(box, pred), k) for k, pred in predictions.items()
                   if k not in used]
        overlap, k = max(matches, default=(0, 0))
        if overlap < .15:
            k = max(tracks, default=0) + 1
            tracks[k] = dict(history=deque(), until=-1, hits=0, has_lightbar=False, was_confirmed=False,
                             cls_votes={}, cls=cls)
        if overlap >= .25:
            box = np.rint(.65 * np.array(box) + .35 * np.array(predictions[k])).astype(int).tolist()
            cars[index] = (cls, score, box)
        track = tracks[k]
        # Klasa toru z glosowania wazonego pewnoscia; obecna klasa ma premie 1,25, zeby etykieta nie skakala
        votes = track["cls_votes"]
        votes[cls] = votes.get(cls, 0.) + float(score)
        voted = max(votes, key=lambda c: votes[c] * (1.25 if c == track["cls"] else 1.))
        track.update(cls=voted, score=score, box=box, t=t, hits=track["hits"] + 1)
        track["klt_box"] = box
        track["points"] = _klt_features(gray, box)
        track["flow_valid"] = False
        used.add(k)
        keys.append(k)

    for k, box in predictions.items():
        if k not in used and (t - tracks[k]["t"]) > .35:
            if observed:
                del tracks[k]
            continue
        if (k not in used and tracks[k].get("flow_valid")
                and box[2] > box[0] and box[3] > box[1]):
            cars.append((tracks[k]["cls"], tracks[k]["score"], box))
            keys.append(k)

    # Dopasowanie wykrytego koguta (lightbar) do górnych 65% bryły pojazdu
    lamps = {}
    for cls, score, box in boxes:
        if cls not in LIGHTBAR_CLASSES:
            continue
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        owners = [((c - a) * (d - b), i) for i, (_, _, (a, b, c, d)) in enumerate(cars)
                  if a <= x <= c and b <= y <= b + 0.65 * (d - b)]
        if owners:
            i = min(owners)[1]
            if i not in lamps or score > lamps[i][0]:
                lamps[i] = score, box, cls

    active = []
    drawings = []
    strobe_energy = 0.0
    min_saturation = round(140 - 100 * hsv_sensitivity)
    min_pulse = 55 - 40 * hsv_sensitivity

    # 3. Dla każdego wykrytego pojazdu służb wyznaczamy belkę (z modelu lights lub górę dachu)
    for i, (cls, score, box) in enumerate(cars):
        s = tracks[keys[i]]
        a, b, c, d = box
        bw, bh = max(c - a, 1), max(d - b, 1)

        lamp = lamps.get(i)
        if lamp:
            _, (l, u, r, v), lamp_cls = lamp
            s["lb_last"] = lamp_cls
            if lamp_cls == LIGHTBAR_CLASS:
                s.setdefault("lb_on_times", deque()).append(t)
                s["lb_seen_on"] = True
            else:
                s["lb_seen_off"] = True
            s["relative"] = [(l - a) / bw, (u - b) / bh, (r - a) / bw, (v - b) / bh]
            s["has_lightbar"] = True
        elif "relative" not in s:
            # Jeśli dalekie auto nie ma jeszcze osobnego boxa lightbar, sprawdzamy górne 25% jego dachu
            s["relative"] = [0.20, 0.0, 0.80, 0.25]

        # Zgadniety dach (brak belki z modelu): "ostry" wymaga silnego blysku do pierwszego alarmu, "brak" go pomija
        guessed = not s["has_lightbar"]
        strict = guessed and roof_roi == "ostry" and not s["was_confirmed"]
        req_pulse, req_high = (max(min_pulse, 95), 175) if strict else (min_pulse, 80)

        lightbar = None
        if "relative" in s and not (guessed and roof_roi == "brak"):
            projected = np.array(s["relative"]) * [bw, bh, bw, bh] + [a, b, a, b]
            l, u, r, v = projected.round().clip(0, [w, h, w, h]).astype(int).tolist()
            if r > l and v > u:
                lightbar = [l, u, r, v]

        if lightbar:
            roi = frame[u:v, l:r]
            if roi.size:
                hist = s["history"]
                sample = roi[::max(1, (roi.shape[0] + 31) // 32), ::max(1, (roi.shape[1] + 63) // 64)]
                hue, sat, val = cv2.split(cv2.cvtColor(sample, cv2.COLOR_BGR2HSV))
                is_white_glare = (sat < 85) & (val > 235)
                beacon = ((hue <= 10) | (hue >= 170) | ((hue >= 95) & (hue <= 135))) & (~is_white_glare)
                colored = np.where(beacon & (sat >= min_saturation), val, 0)
                middle = max(1, colored.shape[1] // 2)
                halves = (colored[:, :middle], colored[:, middle:])
                levels = []
                for half in halves:
                    pixels = half.ravel()
                    count = max(2, (pixels.size + 19) // 20)
                    levels.append(float(np.partition(pixels, -count)[-count:].mean())
                                  if pixels.size >= count else 0.)
                if hist and t - hist[-1][0] > .45:
                    hist.clear()
                hist.append((t, *levels))
                while hist and t - hist[0][0] > 1.8:
                    hist.popleft()
                times, left, right = np.asarray(hist).T
                for values in (left, right):
                    low, high = np.percentile(values, [15, 90])
                    pulse = high - low
                    strobe_energy = max(strobe_energy, float(pulse / 255))
                    if pulse < req_pulse or high < req_high:
                        continue
                    stable = (values <= low + .3 * pulse) | (values >= high - .3 * pulse)
                    states = values[stable] > (low + high) / 2
                    rises = times[stable][1:][states[1:] & ~states[:-1]]
                    periods = np.diff(rises)
                    repeated = rises[1:][(periods >= .10) & (periods <= 1.1)]
                    if repeated.size:
                        s["until"] = max(s["until"], float(repeated[-1]) + .75)

        # Klasa belki z modelu: on_times to chwile detekcji swiatla_wlaczone z ostatniej sekundy.
        # Pojazd jest zablokowany, gdy ostatnia detekcja belki to swiatla_wylaczone i w ostatniej sekundzie nie bylo wlaczonej.
        on_times = s.get("lb_on_times", ())
        while on_times and t - on_times[0] > LIGHTBAR_STATE_WINDOW:
            on_times.popleft()
        blocked = s.get("lb_last") == LIGHTBAR_OFF_CLASS and not on_times
        hsv_on = lightbar is not None and t <= s["until"]
        if lightbar_state == "ignoruj":
            on = hsv_on
        elif lightbar_state == "blokuj":
            on = hsv_on and not blocked
        elif lightbar_state == "wymagaj":
            on = hsv_on and bool(on_times)
        elif lightbar_state == "model":  # blokada + miganie z HSV albo 3 detekcje swiatla_wlaczone w ostatniej sekundzie
            on = lightbar is not None and not blocked and (hsv_on or len(on_times) >= 3)
        elif lightbar_state == "dodaj":  # bez blokady: HSV albo 3 detekcje swiatla_wlaczone w ostatniej sekundzie
            on = lightbar is not None and (hsv_on or len(on_times) >= 3)
        else:  # "nigdy": jak dodaj, ale bez alarmu dla pojazdu, u ktorego model widzial tylko zgaszona belke
            never_on = s.get("lb_seen_off", False) and not s.get("lb_seen_on", False)
            on = lightbar is not None and not never_on and (hsv_on or len(on_times) >= 3)
        if on:
            s["was_confirmed"] = True
            active.append(dict(confidence=score, box_2d=box, lightbar_box_2d=lightbar))
        elif t > s["until"] + .8:
            s["was_confirmed"] = False
        drawings.append((s["cls"], box, lightbar, on,
                         on or s["has_lightbar"] or s["was_confirmed"] or draw_unconfirmed))

    # Rysujemy pojazdy sluzb z belka z modelu albo z alarmem (czerwony = aktywny, zielony = nie miga);
    # sama klasa pojazdu bez belki nie wystarcza, chyba ze DRAW_UNCONFIRMED=1
    for cls, (a, b, c, d), lightbar, on, show in drawings:
        if not show:
            continue
        if lightbar:
            l, u, r, v = lightbar
            cv2.rectangle(frame, (l, u), (r, v), (0, 255, 255), 2)
            cv2.putText(frame, "LIGHTBAR ROI", (l, max(15, u - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)
        color = (0, 0, 255) if on else (0, 220, 80)
        status_txt = " [EMERGENCY MIGA]" if on else " (nie miga)"
        cv2.rectangle(frame, (a, b), (c, d), color, 4 if on else 2)
        cv2.putText(frame, LABELS[cls].upper() + status_txt, (a, max(20, b - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)

    for k in list(tracks):
        if t - tracks[k]["t"] > 1.2:
            del tracks[k]

    return dict(emergency_active=bool(active), vehicles=active, strobe_energy=strobe_energy)


def process_video(
    input_mp4_path: str,
    output_mp4_path: str,
    output_json_path: str,
    device: str = "AUTO",
    progress_callback=None,
    *,
    hsv_sensitivity: float = .5,
    detect_siren: bool = True,
    frame_callback=None,
    backend: str | None = None,
) -> tuple[list[dict], float]:
    source, video, metadata = map(lambda p: Path(p).resolve(),
                                  (input_mp4_path, output_mp4_path, output_json_path))
    if len({source, video, metadata}) != 3:
        raise ValueError("Wejście, wyjście MP4 i JSON wymagają różnych ścieżek")
    device = device.upper().replace("IGPU", "GPU")
    if device not in {"AUTO", "CPU", "GPU", "NPU"}:
        raise ValueError("Obsługiwane urządzenia: AUTO, CPU, GPU, NPU")
    if not 0 <= hsv_sensitivity <= 1:
        raise ValueError("Czułość HSV musi być w zakresie od 0 do 1")
    roof_roi = _env_choice("ROOF_ROI", "luzny", ("luzny", "ostry", "brak"))
    lightbar_state = _env_choice("LIGHTBAR_STATE", "nigdy", ("nigdy", "dodaj", "ignoruj", "blokuj", "wymagaj", "model"))
    draw_unconfirmed = _env_choice("DRAW_UNCONFIRMED", "0", ("0", "1")) == "1"
    start = time.monotonic()
    records, tracks, klt_state = [], {}, {}
    infer_ms, run_info = [], {}
    for target in (video, metadata):
        target.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=video.parent)))
        jtmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=metadata.parent))) / "frames.json"
        cap = cv2.VideoCapture(str(source))
        stack.callback(cap.release)
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, frame = cap.read()
        if not ok or not fps > 0:
            raise ValueError(f"Nie można odczytać filmu {source}")
        if not 1 <= fps <= 240:
            # Kontener z blednym FPS (np. 1000 albo 90000) rozjechalby okna czasowe sledzenia i migania.
            print(f"FPS z pliku {fps:g} poza zakresem 1-240, przyjmuje 30", file=sys.stderr)
            fps = 30.0
        h, w = frame.shape[:2]
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        audio_flags = siren_seconds(source) if detect_siren else []
        detector = _detector(device, tmp, source, backend)
        stack.callback(detector.close)
        if progress_callback:
            progress_callback(0.)
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "pipe:0", "-i", str(source), "-map", "0:v", "-map", "1:a:0?",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-threads", "4", "-preset", "ultrafast",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(tmp / "output.mp4")]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            while ok:
                det = next(detector, None)
                if det is None:
                    raise RuntimeError("Brakuje klatki w metadanych DL Streamera")
                measured = None
                if callable(det):
                    run_info = det.info
                    if len(records) % 2 == 0:
                        boxes = det(frame)
                        measured = det.last_ms
                        infer_ms.append(measured)
                    else:
                        boxes = None
                else:
                    run_info = _detector.dls_info
                    boxes = det
                records.append(_annotate(frame, boxes, tracks, len(records) / fps, klt_state, hsv_sensitivity,
                                         roof_roi, draw_unconfirmed, lightbar_state))
                if measured is not None:
                    records[-1]["infer_ms"] = measured
                second = int((len(records) - 1) / fps)
                audible = second < len(audio_flags) and audio_flags[second]
                records[-1]["siren_active"] = audible
                if audible:
                    cv2.putText(frame, "SYRENA", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, .85, (0, 200, 255), 2)
                rate = len(records) / max(time.monotonic() - start, .0001)
                cv2.putText(frame, f"{rate:.1f} FPS", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
                proc.stdin.write(frame.tobytes())
                if frame_callback and len(records) % 3 == 0:
                    frame_callback(frame.copy(), records[-1], rate, len(records), int(total))
                if progress_callback and total > 0 and len(records) % 8 == 0:
                    progress_callback(min(.99, len(records) / total))
                ok, frame = cap.read()
            if not callable(det) and next(detector, None) is not None:
                raise RuntimeError("Nadmiar klatek w metadanych DL Streamera")
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Błąd kodowania MP4")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdin.close()
        jury_records = [
            {"emergency_active": record["emergency_active"], "vehicles": record["vehicles"]}
            for record in records
        ]
        jtmp.write_text(json.dumps(jury_records, allow_nan=False))
        (tmp / "output.mp4").replace(video)
        jtmp.replace(metadata)
    average = len(records) / (time.monotonic() - start)
    global LAST_RUN
    LAST_RUN = dict(
        run_info, roof_roi=roof_roi, lightbar_state=lightbar_state, detection_frames=len(infer_ms), frames=len(records), fps=average,
        infer_ms_mean=float(np.mean(infer_ms)) if infer_ms else None,
        infer_ms_p95=float(np.percentile(infer_ms, 95)) if infer_ms else None)
    if progress_callback:
        progress_callback(1.)
    return records, average