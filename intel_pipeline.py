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
VEHICLES_MODEL = ROOT / "models/pojazdy-legion-n640-20261201_openvino_model/best.xml"
LIGHTBAR_MODEL = ROOT / "models/lightbar-legion-n640-20261201_openvino_model/best.xml"

LABELS = ["policja", "straz_pozarna", "pogotowie", "lightbar"]
EMERGENCY_CLASSES = {0, 1, 2}
LIGHTBAR_CLASS = 3

# 2.2% powierzchni kadru jako granica trybu BLISKO / DALEKO
FAR_AREA_RATIO = 0.022


def _has_beacon_color_hint(frame, box):
    """Szybki filtr: sprawdza, czy na dachu auta (górne 28%) jest jakikolwiek ślad koloru R/B."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    rx1 = max(0, int(x1 + 0.15 * bw))
    rx2 = min(w, int(x2 - 0.15 * bw))
    ry1 = max(0, int(y1 - 0.05 * bh))
    ry2 = min(h, int(y1 + 0.28 * bh))
    if rx2 <= rx1 or ry2 <= ry1:
        return False
    roi = frame[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    beacon = ((hue <= 10) | (hue >= 170) | ((hue >= 95) & (hue <= 135))) & (sat >= 65) & (val >= 75)
    return (np.count_nonzero(beacon) / max(1, beacon.size)) >= 0.02


def _parse_dlstreamer_object(item, boxes):
    """Rekurencyjnie wyciąga detekcje pojazdów oraz zagnieżdżone belki lightbar z ROI."""
    x, y, bw, bh = item.get("x", 0), item.get("y", 0), item.get("w", 0), item.get("h", 0)
    d = item.get("detection", {})
    if "label_id" in d and bw > 0 and bh > 0:
        cls_id = int(d["label_id"])
        conf = float(d["confidence"])
        coords = [int(round(x)), int(round(y)), int(round(x + bw)), int(round(y + bh))]
        if cls_id in EMERGENCY_CLASSES:
            boxes.append((cls_id, conf, coords))
        elif cls_id == LIGHTBAR_CLASS or d.get("label") == "lightbar":
            boxes.append((LIGHTBAR_CLASS, conf, coords))

    for sub in item.get("objects", []):
        sd = sub.get("detection", {})
        sx, sy, sbw, sbh = sub.get("x", 0), sub.get("y", 0), sub.get("w", 0), sub.get("h", 0)
        if "label_id" in sd and sbw > 0 and sbh > 0:
            boxes.append((
                LIGHTBAR_CLASS,
                float(sd["confidence"]),
                [int(round(sx)), int(round(sy)), int(round(sx + sbw)), int(round(sy + sbh))],
            ))


def _detector(device, tmp, source):
    def available(args):
        return shutil.which(args[0]) and subprocess.run(
            args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ).returncode == 0

    backend = os.getenv("INTEL_PIPELINE_BACKEND", "auto")
    if backend not in {"auto", "dlstreamer", "openvino"}:
        raise ValueError("Nieznany INTEL_PIPELINE_BACKEND")

    use_dlstreamer = backend == "dlstreamer" or (
        backend == "auto"
        and os.name != "nt"
        and available(["bash", "--version"])
        and (available(["gst-inspect-1.0", "gvadetect"]) or available(["docker", "info"]))
    )

    if use_dlstreamer:
        path = tmp / "frames.jsonl"
        dls_mode = os.getenv("DLS_MODE", "")
        cmd = ["bash", str(ROOT / "start-dlstreamer.sh")]
        if dls_mode in {"--native", "--docker", "--sudo-docker"}:
            cmd.append(dls_mode)
        cmd.extend([str(source), str(VEHICLES_MODEL), str(LIGHTBAR_MODEL), str(path), device])
        subprocess.run(cmd, check=True)
        with path.open() as stream:
            for line in stream:
                boxes = []
                for item in json.loads(line).get("objects", []):
                    _parse_dlstreamer_object(item, boxes)
                yield boxes
        return

    core = ov.Core()
    def load(xml_path):
        return core.compile_model(str(xml_path), device, {"PERFORMANCE_HINT": "LATENCY"})

    vehicles = load(VEHICLES_MODEL)
    lights = load(LIGHTBAR_MODEL)

    def _prepare_tensor(bgr_img):
        ch, cw = bgr_img.shape[:2]
        ratio = min(640 / ch, 640 / cw)
        rw, rh = max(1, round(cw * ratio)), max(1, round(ch * ratio))
        px, py = (640 - rw) // 2, (640 - rh) // 2
        image = np.full((640, 640, 3), 114, np.uint8)
        image[py:py + rh, px:px + rw] = cv2.resize(bgr_img, (rw, rh))
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        return tensor, ratio, px, py

    def _find_vehicles(crop_bgr, offset_x, offset_y, thresh):
        tensor, ratio, px, py = _prepare_tensor(crop_bgr)
        rows = vehicles(tensor)[vehicles.output(0)][0].T
        classes = rows[:, 4:].argmax(axis=1)
        scores = rows[:, 4:].max(axis=1)
        keep = (scores >= thresh) & (classes < 3)
        boxes = rows[keep, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        labels, confidence = classes[keep], scores[keep]

        found = []
        for i in np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), confidence.tolist(), thresh, .40)).flatten():
            a, b, bw, bh = boxes[i]
            coords = (np.array([a - px, b - py, a + bw - px, b + bh - py]) / ratio).round().astype(int)
            coords = [coords[0] + offset_x, coords[1] + offset_y, coords[2] + offset_x, coords[3] + offset_y]
            if coords[2] > coords[0] and coords[3] > coords[1]:
                found.append((int(labels[i]), float(confidence[i]), coords))
        return found

    def predict(frame, active_tracks=None):
        h, w = frame.shape[:2]
        frame_area = max(1, w * h)

        raw_cars = _find_vehicles(frame, 0, 0, thresh=.52)

        zx1, zy1 = int(w * 0.15), int(h * 0.20)
        zx2, zy2 = int(w * 0.85), int(h * 0.75)
        if (zx2 - zx1) >= 160 and (zy2 - zy1) >= 120:
            for cls_id, conf, coords in _find_vehicles(frame[zy1:zy2, zx1:zx2], zx1, zy1, thresh=.44):
                if conf >= .54 or _has_beacon_color_hint(frame, coords):
                    raw_cars.append((cls_id, conf, coords))

        if active_tracks:
            for tr in active_tracks.values():
                if not tr.get("was_confirmed"):
                    continue
                bx1, by1, bx2, by2 = tr["klt_box"]
                bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                if (bw * bh) / frame_area < FAR_AREA_RATIO * 1.6:
                    cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
                    half_win = max(150, int(max(bw, bh) * 2.5))
                    rx1, ry1 = max(0, int(cx - half_win)), max(0, int(cy - half_win))
                    rx2, ry2 = min(w, int(cx + half_win)), min(h, int(cy + half_win))
                    if (rx2 - rx1) >= 80 and (ry2 - ry1) >= 80:
                        raw_cars.extend(_find_vehicles(frame[ry1:ry2, rx1:rx2], rx1, ry1, thresh=.30))

        if not raw_cars:
            return []

        g_boxes = [[d[2][0], d[2][1], d[2][2] - d[2][0], d[2][3] - d[2][1]] for d in raw_cars]
        g_scores = [d[1] for d in raw_cars]
        kept = np.asarray(cv2.dnn.NMSBoxes(g_boxes, g_scores, .25, .30)).flatten()
        candidates = sorted(
            [(raw_cars[i][0], raw_cars[i][1], np.clip(raw_cars[i][2], 0, [w, h, w, h]).tolist()) for i in kept],
            key=lambda item: -item[1]
        )

        final_cars = []
        for cls_id, conf, box in candidates:
            bx1, by1, bx2, by2 = box
            b_area = max(1, (bx2 - bx1) * (by2 - by1))
            if any((max(0, min(bx2, fx2) - max(bx1, fx1)) * max(0, min(by2, fy2) - max(by1, fy1))) / min(b_area, max(1, (fx2 - fx1) * (fy2 - fy1))) > 0.65
                   for _, _, (fx1, fy1, fx2, fy2) in final_cars):
                continue
            final_cars.append((cls_id, conf, box))

        final_result = list(final_cars)

        for cls_id, conf, (vx1, vy1, vx2, vy2) in final_cars[:4]:
            vw, vh = vx2 - vx1, vy2 - vy1
            is_far = (vw * vh) / frame_area < FAR_AREA_RATIO
            cx1 = max(0, int(vx1 - vw * 0.15))
            cy1 = max(0, int(vy1 - vh * 0.25))
            cx2 = min(w, int(vx2 + vw * 0.15))
            cy2 = min(h, int(vy2 + vh * 0.10))
            car_crop = frame[cy1:cy2, cx1:cx2]
            if car_crop.size == 0:
                continue

            c_tensor, c_ratio, c_px, c_py = _prepare_tensor(car_crop)
            l_rows = lights(c_tensor)[lights.output(0)][0].T
            l_scores = l_rows[:, 4:].max(axis=1)
            l_thresh = .26 if is_far else .32
            l_keep = l_scores >= l_thresh
            l_boxes = l_rows[l_keep, :4].copy()
            l_boxes[:, :2] -= l_boxes[:, 2:] / 2
            l_conf = l_scores[l_keep]

            for i in np.asarray(cv2.dnn.NMSBoxes(l_boxes.tolist(), l_conf.tolist(), l_thresh, .35)).flatten():
                a, b, bw, bh = l_boxes[i]
                l_coords = (np.array([a - c_px, b - c_py, a + bw - c_px, b + bh - c_py]) / c_ratio).round().astype(int)
                l_coords = [
                    int(np.clip(l_coords[0] + cx1, 0, w)),
                    int(np.clip(l_coords[1] + cy1, 0, h)),
                    int(np.clip(l_coords[2] + cx1, 0, w)),
                    int(np.clip(l_coords[3] + cy1, 0, h)),
                ]
                if l_coords[2] > l_coords[0] and l_coords[3] > l_coords[1]:
                    final_result.append((LIGHTBAR_CLASS, float(l_conf[i]), l_coords))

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
    frame_area = max(1, w * h)

    cars = sorted(
        (b for b in boxes if b[0] in EMERGENCY_CLASSES and ((b[2][2] - b[2][0]) * (b[2][3] - b[2][1])) < 0.6 * frame_area),
        key=lambda b: -b[1]
    )

    predictions = {}
    for key, track in list(tracks.items()):
        age = t - track["t"]
        max_age = .95 if track.get("was_confirmed") else .60
        if age > max_age:
            del tracks[key]
            continue
        predictions[key] = np.asarray(track["klt_box"]).round().clip(0, [w, h, w, h]).astype(int).tolist()

    keys = []
    used = set()
    for index, (cls, score, box) in enumerate(cars):
        matches = [(_iou(box, pred), k) for k, pred in predictions.items()
                   if k not in used]
        overlap, k = max(matches, default=(0, 0))
        if overlap < .08:
            k = max(tracks, default=0) + 1
            tracks[k] = dict(
                history=deque(), until=-1, hits=0, has_lightbar=False,
                was_confirmed=False, lb_hits=0, cls_votes={}, cls=cls
            )
        if overlap >= .20:
            box = np.rint(.65 * np.array(box) + .35 * np.array(predictions[k])).astype(int).tolist()
            cars[index] = (cls, score, box)
        track = tracks[k]

        # Ważone głosowanie klasy na przestrzeni całego toru (eliminuje skakanie Policja <-> Straż Pożarna)
        votes = track["cls_votes"]
        votes[cls] = votes.get(cls, 0.0) + float(score)
        current_cls = track["cls"]
        best_cls = max(
            votes.keys(),
            key=lambda c: votes[c] * (1.25 if c == current_cls else 1.0)
        )

        track.update(cls=best_cls, score=score, box=box, t=t, hits=track["hits"] + 1)
        track["klt_box"] = box
        track["points"] = _klt_features(gray, box)
        track["flow_valid"] = False
        used.add(k)
        keys.append(k)

    for k, box in predictions.items():
        if k not in used and (t - tracks[k]["t"]) > .50:
            if observed:
                del tracks[k]
            continue
        if (k not in used and tracks[k].get("flow_valid")
                and box[2] > box[0] and box[3] > box[1]):
            cars.append((tracks[k]["cls"], tracks[k]["score"], box))
            keys.append(k)

    lamps = {}
    for cls, score, box in boxes:
        if cls != LIGHTBAR_CLASS:
            continue
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        owners = [((c - a) * (d - b), i) for i, (_, _, (a, b, c, d)) in enumerate(cars)
                  if a <= x <= c and b <= y <= b + 0.50 * (d - b)]
        if owners:
            i = min(owners)[1]
            if i not in lamps or score > lamps[i][0]:
                lamps[i] = score, box

    active = []
    drawings = []
    strobe_energy = 0.0
    min_saturation = round(140 - 100 * hsv_sensitivity)
    min_pulse = 55 - 40 * hsv_sensitivity

    for i, (cls, score, box) in enumerate(cars):
        s = tracks[keys[i]]
        a, b, c, d = box
        bw, bh = max(c - a, 1), max(d - b, 1)
        is_far = (bw * bh) / frame_area < FAR_AREA_RATIO

        lamp = lamps.get(i)
        if lamp:
            _, (l, u, r, v) = lamp
            new_rel = np.array([(l - a) / bw, (u - b) / bh, (r - a) / bw, (v - b) / bh])
            if 0.0 <= new_rel[1] <= 0.45 and new_rel[2] > new_rel[0] and new_rel[3] > new_rel[1]:
                if "relative" not in s or not s.get("has_lightbar"):
                    s["relative"] = new_rel.tolist()
                    s["lb_hits"] = 1
                elif is_far or s.get("lb_hits", 0) < 5:
                    alpha = 0.40 if is_far else 0.25
                    smoothed = alpha * new_rel + (1.0 - alpha) * np.array(s["relative"])
                    s["relative"] = smoothed.tolist()
                    s["lb_hits"] = s.get("lb_hits", 0) + 1
                s["has_lightbar"] = True
        elif "relative" not in s:
            s["relative"] = [0.20, 0.0, 0.80, 0.25]
            s["has_lightbar"] = False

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
                eff_sat = max(55, min_saturation - 25) if is_far else min_saturation
                colored = np.where(beacon & (sat >= eff_sat), val, 0)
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
                while hist and t - hist[0][0] > 0.85:
                    hist.popleft()
                times, left, right = np.asarray(hist).T

                if s.get("was_confirmed"):
                    min_req_high = 85 if is_far else 95
                    min_req_pulse = max(30, min_pulse - 10) if is_far else min_pulse
                elif s.get("has_lightbar"):
                    min_req_high = 105
                    min_req_pulse = min_pulse
                else:
                    min_req_high = 175
                    min_req_pulse = max(min_pulse, 95)

                for values in (left, right):
                    low, high = np.percentile(values, [15, 90])
                    pulse = high - low
                    strobe_energy = max(strobe_energy, float(pulse / 255))
                    if pulse < min_req_pulse or high < min_req_high:
                        continue
                    stable = (values <= low + .3 * pulse) | (values >= high - .3 * pulse)
                    states = values[stable] > (low + high) / 2
                    rises = times[stable][1:][states[1:] & ~states[:-1]]
                    periods = np.diff(rises)
                    repeated = rises[1:][(periods >= .10) & (periods <= 0.75)]
                    if repeated.size or (s.get("was_confirmed") and rises.size >= 1 and (t - float(rises[-1])) <= 0.30):
                        last_rise = float(repeated[-1]) if repeated.size else float(rises[-1])
                        s["until"] = max(s["until"], last_rise + 0.35)
                        s["was_confirmed"] = True

        on = lightbar is not None and t <= s["until"]
        if not on and t > s["until"] + 0.80:
            s["was_confirmed"] = False
        if on:
            s["was_confirmed"] = True
            active.append(dict(confidence=score, box_2d=box, lightbar_box_2d=lightbar))
        drawings.append((s["cls"], box, lightbar, on, s.get("has_lightbar", False) or s.get("was_confirmed", False), is_far))

    for cls, (a, b, c, d), lightbar, on, show_box, is_far in drawings:
        if not show_box and not on:
            continue
        if lightbar:
            l, u, r, v = lightbar
            cv2.rectangle(frame, (l, u), (r, v), (0, 255, 255), 2)
        color = (0, 0, 255) if on else (0, 220, 80)
        mode_tag = " [DALEKO]" if is_far else ""
        status_txt = " [EMERGENCY MIGA]" if on else " (nie miga)"
        cv2.rectangle(frame, (a, b), (c, d), color, 4 if on else 2)
        cv2.putText(frame, LABELS[cls].upper() + mode_tag + status_txt, (a, max(20, b - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2)

    for k in list(tracks):
        if t - tracks[k]["t"] > 1.4:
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
                    boxes = det(frame, tracks) if len(records) % 2 == 0 else None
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