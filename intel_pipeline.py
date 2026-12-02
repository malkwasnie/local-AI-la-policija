"""Lokalny silnik MP4. INTEL_PIPELINE_BACKEND=dlstreamer wymusza DL Streamer."""
import json
import os
import shutil
import subprocess
import tempfile
import time
import imageio_ffmpeg
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from siren_audio import siren_seconds

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/yolo26n-512px-40ep_openvino_model/yolo26n-512px-40ep.xml"

# Klasy zgodne z modelem legion: 0..2 pojazdy uprzywilejowane, 3 lightbar
LABELS = ["policja", "straz_pozarna", "pogotowie", "lightbar"]
EMERGENCY_CLASSES = {0, 1, 2}
LIGHTBAR_CLASS = 3


def _detector(device, tmp, source):
    def available(args):
        return shutil.which(args[0]) and subprocess.run(
            args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ).returncode == 0

    backend = os.getenv("INTEL_PIPELINE_BACKEND", "auto")
    if backend not in {"auto", "dlstreamer", "openvino"}:
        raise ValueError("Nieznany INTEL_PIPELINE_BACKEND")
    if backend == "dlstreamer":
        path = tmp / "frames.jsonl"
        subprocess.run(["bash", ROOT / "start-dlstreamer.sh", source, MODEL,
                        path, device], check=True)
        with path.open() as stream:
            for line in stream:
                boxes = []
                for item in json.loads(line).get("objects", []):
                    d = item.get("detection", {})
                    if "label_id" in d:
                        x, y = item["x"], item["y"]
                        boxes.append((d["label_id"], d["confidence"],
                                      [x, y, x + item["w"], y + item["h"]]))
                yield boxes
        return

    core = ov.Core()
    def load(rel_path):
        return core.compile_model(str(ROOT / "models" / rel_path / "best.xml"), device,
                                  {"PERFORMANCE_HINT": "LATENCY"})

    vehicles = load("pojazdy-legion-n640-20261201_openvino_model")
    lights = load("lightbar-legion-n640-20261201_openvino_model")

    def _infer_crop(crop_bgr, offset_x, offset_y, is_zoom=False):
        ch, cw = crop_bgr.shape[:2]
        ratio = min(640 / ch, 640 / cw)
        rw, rh = max(1, round(cw * ratio)), max(1, round(ch * ratio))
        px, py = (640 - rw) // 2, (640 - rh) // 2
        image = np.full((640, 640, 3), 114, np.uint8)
        image[py:py + rh, px:px + rw] = cv2.resize(crop_bgr, (rw, rh))
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255

        crop_res = []
        v_thresh = .34 if is_zoom else .44
        rows = vehicles(tensor)[vehicles.output(0)][0].T
        classes = rows[:, 4:].argmax(axis=1)
        scores = rows[:, 4:].max(axis=1)
        keep = (scores >= v_thresh) & (classes < 3)
        boxes = rows[keep, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        labels, confidence = classes[keep], scores[keep]

        has_emerg = False
        for i in np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), confidence.tolist(), v_thresh, .55)).flatten():
            a, b, bw, bh = boxes[i]
            coords = (np.array([a - px, b - py, a + bw - px, b + bh - py]) / ratio).round().astype(int)
            coords = [coords[0] + offset_x, coords[1] + offset_y, coords[2] + offset_x, coords[3] + offset_y]
            if coords[2] > coords[0] and coords[3] > coords[1]:
                cls_id = int(labels[i])
                crop_res.append((cls_id, float(confidence[i]), coords))
                if cls_id in EMERGENCY_CLASSES:
                    has_emerg = True

        if has_emerg:
            l_rows = lights(tensor)[lights.output(0)][0].T
            l_scores = l_rows[:, 4:].max(axis=1)
            l_keep = l_scores >= .20
            l_boxes = l_rows[l_keep, :4].copy()
            l_boxes[:, :2] -= l_boxes[:, 2:] / 2
            l_conf = l_scores[l_keep]
            for i in np.asarray(cv2.dnn.NMSBoxes(l_boxes.tolist(), l_conf.tolist(), .20, .55)).flatten():
                a, b, bw, bh = l_boxes[i]
                coords = (np.array([a - px, b - py, a + bw - px, b + bh - py]) / ratio).round().astype(int)
                coords = [coords[0] + offset_x, coords[1] + offset_y, coords[2] + offset_x, coords[3] + offset_y]
                if coords[2] > coords[0] and coords[3] > coords[1]:
                    crop_res.append((LIGHTBAR_CLASS, float(l_conf[i]), coords))

        return crop_res

    def predict(frame):
        h, w = frame.shape[:2]
        # 1. Detekcja na pełnym kadrze (bliskie i średnie pojazdy)
        raw_detections = _infer_crop(frame, 0, 0, is_zoom=False)

        # 2. ZOOM na szeroką strefę drogi (10%-90% szerokości, 15%-80% wysokości)
        zx1, zy1 = int(w * 0.10), int(h * 0.15)
        zx2, zy2 = int(w * 0.90), int(h * 0.80)
        if (zx2 - zx1) >= 160 and (zy2 - zy1) >= 120:
            raw_detections.extend(_infer_crop(frame[zy1:zy2, zx1:zx2], zx1, zy1, is_zoom=True))

        # 3. Połączenie wyników z obu widoków i usunięcie duplikatów przez NMS
        final_result = []
        for cls_group in (EMERGENCY_CLASSES, {LIGHTBAR_CLASS}):
            grp = [d for d in raw_detections if d[0] in cls_group]
            if not grp:
                continue
            g_boxes = [[d[2][0], d[2][1], d[2][2] - d[2][0], d[2][3] - d[2][1]] for d in grp]
            g_scores = [d[1] for d in grp]
            for idx in np.asarray(cv2.dnn.NMSBoxes(g_boxes, g_scores, .20, .50)).flatten():
                cls_id, conf, coords = grp[idx]
                coords = np.clip(coords, 0, [w, h, w, h]).tolist()
                final_result.append((cls_id, conf, coords))

        return final_result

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


def _annotate(frame, boxes, tracks, t, klt_state, hsv_sensitivity=.5):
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
            tracks[k] = dict(history=deque(), until=-1, hits=0)
        if overlap >= .25:
            box = np.rint(.65 * np.array(box) + .35 * np.array(predictions[k])).astype(int).tolist()
            cars[index] = (cls, score, box)
        track = tracks[k]
        track.update(cls=cls, score=score, box=box, t=t, hits=track["hits"] + 1)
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
        if cls != LIGHTBAR_CLASS:
            continue
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        owners = [((c - a) * (d - b), i) for i, (_, _, (a, b, c, d)) in enumerate(cars)
                  if a <= x <= c and b <= y <= b + 0.65 * (d - b)]
        if owners:
            i = min(owners)[1]
            if i not in lamps or score > lamps[i][0]:
                lamps[i] = score, box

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
            _, (l, u, r, v) = lamp
            s["relative"] = [(l - a) / bw, (u - b) / bh, (r - a) / bw, (v - b) / bh]
        elif "relative" not in s:
            # Jeśli dalekie auto nie ma jeszcze osobnego boxa lightbar, sprawdzamy górne 25% jego dachu
            s["relative"] = [0.20, 0.0, 0.80, 0.25]

        lightbar = None
        if "relative" in s:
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
                    if pulse < min_pulse or high < 80:
                        continue
                    stable = (values <= low + .3 * pulse) | (values >= high - .3 * pulse)
                    states = values[stable] > (low + high) / 2
                    rises = times[stable][1:][states[1:] & ~states[:-1]]
                    periods = np.diff(rises)
                    repeated = rises[1:][(periods >= .10) & (periods <= 1.1)]
                    if repeated.size:
                        s["until"] = max(s["until"], float(repeated[-1]) + .75)

        on = lightbar is not None and t <= s["until"]
        if on:
            active.append(dict(confidence=score, box_2d=box, lightbar_box_2d=lightbar))
        drawings.append((cls, box, lightbar, on, keys[i] not in used))

    # Rysujemy wszystkie wykryte pojazdy służb (czerwony = aktywny, zielony = wykryty/nie miga)
    for cls, (a, b, c, d), lightbar, on, predicted in drawings:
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
    start = time.monotonic()
    records, tracks, klt_state = [], {}, {}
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
        h, w = frame.shape[:2]
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        audio_flags = siren_seconds(source) if detect_siren else []
        detector = _detector(device, tmp, source)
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
                if callable(det):
                    boxes = det(frame) if len(records) % 2 == 0 else None
                else:
                    boxes = det
                records.append(_annotate(frame, boxes, tracks, len(records) / fps, klt_state, hsv_sensitivity))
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
    if progress_callback:
        progress_callback(1.)
    return records, average