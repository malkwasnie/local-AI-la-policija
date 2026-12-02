"""Logika decyzji o alarmie, niezalezna od sposobu inferencji.

Wejscie na klatke: obraz BGR, tracki pojazdow {track_id: [x1, y1, x2, y2]} z pewnosciami
oraz (opcjonalnie) detekcje lightbara i pojazdow sluzb w postaci (box, klasa, pewnosc).
Wyjscie: rekord JSONL i slownik aktywnych pojazdow do rysowania.

Uzywane przez `app.pipeline` (ultralytics) i wariant DL Streamer. Modul nie importuje
ultralytics: tylko cv2, numpy, stdlib i `app.flash`.
"""

from __future__ import annotations

import os
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app.flash import FlashDetector, candidate_roi


def _env_f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# Histereza decyzji: wlacza po ON_FRAMES kolejnych klatkach z miganiem, gasnie po OFF_S bez migania.
ON_FRAMES = int(_env_f("ON_FRAMES", 3))
OFF_S = _env_f("OFF_S", 1.0)
# Lightbar: prog dla boost/penalty, wartosci, jak dlugo pamietac ramke (klatki).
LIGHTBAR_ON_BOOST_CONF = _env_f("LIGHTBAR_ON_BOOST_CONF", 0.5)
LIGHTBAR_BOOST = _env_f("LIGHTBAR_BOOST", 0.15)
LIGHTBAR_OFF_PENALTY = _env_f("LIGHTBAR_OFF_PENALTY", 0.2)
LIGHTBAR_TTL = int(_env_f("LIGHTBAR_TTL", 6))
# Klasy belki, ktorych ramka trafia do lightbar_box_2d pojazdu w alarmie:
# 0 swiatla_wlaczone, 1 swiatla_wylaczone, 2 detektor zapasowy (belka bez stanu wl./wyl.).
# Ramka belki z detektora migania (app.flash: obszar migajacych pikseli w gornej czesci ramki
# pojazdu), gdy detektor belki nie dal ramki swiatla_wlaczone: 1 = wlaczone, 0 = wylaczone.
# Kolejnosc zrodel: lightbar-legion (klasy 0/1) -> miganie -> detektor zapasowy (klasa 2).
LIGHTBAR_FLASH_BOX = bool(int(_env_f("LIGHTBAR_FLASH_BOX", 1)))
LIGHTBAR_FLASH_MIN_PX = int(_env_f("LIGHTBAR_FLASH_MIN_PX", 4))  # min. bok ramki z migania
# Maks. wysokosc ramki z migania jako ulamek wysokosci pojazdu: wyzsza ramka to zwykle odblask
# slonca na szybie lub karoserii, nie belka.
LIGHTBAR_FLASH_MAX_H = _env_f("LIGHTBAR_FLASH_MAX_H", 0.2)
# Srodek ramki z migania musi lezec w gornych LIGHTBAR_FLASH_MAX_Y wysokosci pojazdu
# (nizej sa swiatla stop i odblaski na karoserii).
LIGHTBAR_FLASH_MAX_Y = _env_f("LIGHTBAR_FLASH_MAX_Y", 0.25)
# Alarm z detektora belki bez migania (tryb strict): track sluzby ma swiatla_wlaczone
# z pewnoscia >= LIGHTBAR_ALARM_CONF w >= LIGHTBAR_ALARM_K z ostatnich LIGHTBAR_ALARM_M
# wywolan detektora belki na tym tracku. Domyslnie wlaczone; POJAZDY_ALARM_Z_BELKI=0 (albo
# LIGHTBAR_ALARM=0) wylacza: alarm tylko z migania, jak przed zmiana.
LIGHTBAR_ALARM = bool(int(os.environ.get("POJAZDY_ALARM_Z_BELKI", os.environ.get("LIGHTBAR_ALARM", "1"))))
LIGHTBAR_ALARM_K = int(_env_f("LIGHTBAR_ALARM_K", 3))
LIGHTBAR_ALARM_M = int(_env_f("LIGHTBAR_ALARM_M", 10))
LIGHTBAR_ALARM_CONF = _env_f("LIGHTBAR_ALARM_CONF", 0.4)
# Wygladzanie ramki belki: nowa detekcja tej samej klasy na tym samym miejscu (IoU >= 0,2 z poprzednia,
# przesunieta z pojazdem) = a * nowa + (1 - a) * poprzednia. 1 = bez wygladzania.
LIGHTBAR_EMA = _env_f("LIGHTBAR_EMA", 0.5)
LIGHTBAR_BOX_CLASSES = {int(c) for c in os.environ.get("LIGHTBAR_BOX_CLASSES", "0,2").split(",") if c.strip()}
DEBUG = bool(os.environ.get("DEBUG_FLASH"))
MIN_BOX_FRAC = _env_f("MIN_BOX_FRAC", 0.035)  # min. krotszy bok ramki pojazdu / szerokosc klatki
FLASH_ON = _env_f("FLASH_ON", 0.5)  # prog score migania dla jednej klatki
# Detektor pojazdow sluzb: klasy 0-3 sluzby, 4 zwykly.
SERVICE_NAMES = {0: "POLICJA", 1: "STRAZ", 2: "POGOTOWIE", 3: "SLUZBY", 4: "ZWYKLY"}
SERVICE_CLASSES = {0, 1, 2, 3}
SERVICE_MATCH_IOU = _env_f("SERVICE_MATCH_IOU", 0.3)
SERVICE_VOTES = int(_env_f("SERVICE_VOTES", 30))  # ile ostatnich trafien detektora pamietac
SERVICE_SHARE = _env_f("SERVICE_SHARE", 0.5)  # udzial pewnosci klas sluzb wsrod glosow
# Furtka bez typu sluzby: lightbar swiatla_wlaczone z wysoka pewnoscia w ostatnich LIGHTBAR_GATE_S s.
LIGHTBAR_GATE_CONF = _env_f("LIGHTBAR_GATE_CONF", 0.5)
LIGHTBAR_GATE_S = _env_f("LIGHTBAR_GATE_S", 1.5)

LB_FALLBACK = 2  # klasa belki z detektora zapasowego (bez stanu wl./wyl.)

Det = tuple[list[float], int, float]  # (box xyxy, klasa, pewnosc)


# ---------------------------------------------------------------- stan i format


@dataclass
class TrackState:
    flash_streak: int = 0
    last_flash_frame: int = -(10**9)
    active: bool = False
    last_box: list[int] | None = None
    last_lightbar: list[int] | None = None
    last_lightbar_n: int = -(10**9)  # klatka, w ktorej detektor belki ostatnio dal ramke
    last_conf: float = 0.0
    last_score: float = 0.0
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
    """Rekord JSONL dla klatki. vehicles: dict z confidence, box_2d i opcjonalnie lightbar_box_2d.

    lightbar_box_2d trafia do rekordu tylko, gdy nie jest None (ramka z detektora belki).
    """
    vs = []
    for v in vehicles:
        out = {"confidence": round(float(v["confidence"]), 2), "box_2d": _ibox(v["box_2d"])}
        if v.get("lightbar_box_2d") is not None:
            out["lightbar_box_2d"] = _ibox(v["lightbar_box_2d"])
        vs.append(out)
    return {"frame": int(frame), "emergency_active": bool(vs), "vehicles": vs}


def combine_confidence(flash_score: float, vehicle_conf: float) -> float:
    return float(np.clip(0.6 * flash_score + 0.4 * vehicle_conf, 0.0, 1.0))


# ---------------------------------------------------------------- geometria i dopasowania


def assign_lightbars(vehicle_boxes: dict[int, list[float]], lb_dets: list[Det]):
    """Przypisuje ramke lightbara do pojazdu, gdy jej srodek lezy w gornych 60% ramki pojazdu.

    Zwraca {track_id: (box, cls, conf)}; przy kilku kandydatach wybiera najpewniejszy.
    """
    out: dict[int, Det] = {}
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


def match_detections(tracks: dict[int, list[float]], dets: list[Det],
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


def service_gate(votes: TypeVotes | None, tid: int, lightbar_on_recent: bool, strict: bool = False) -> bool:
    """Czy migajacy track moze dac alarm.

    strict=False (tryb coco): typ sluzby z glosowania albo swiecacy lightbar.
    strict=True (tryb pojazdy): tylko typ sluzby; track z przewaga klasy 4 (zwykly) nigdy.
    Bez detektora sluzb (votes None) zawsze True, jak w wersji tylko z miganiem.
    """
    if votes is None:
        return True
    if strict:
        return votes.is_service(tid)
    return votes.is_service(tid) or lightbar_on_recent


def match_lost_tracks(tracks: dict[int, list[float]], hyst: Hysteresis, frame: int) -> dict[int, int]:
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


# ---------------------------------------------------------------- decyzja na klatke


class Decider:
    """Stan decyzji dla jednego strumienia wideo.

    step() przyjmuje wyniki detektorow z jednej klatki i zwraca (rekord JSONL, aktywne).
    `lb_dets=None` / `service_dets=None`: detektor nie byl uruchamiany w tej klatce
    (pamiec ramek lightbara dziala dalej przez LIGHTBAR_TTL, glosy typu sie nie zmieniaja).
    Pusta lista: detektor uruchomiony, nic nie znalazl.

    use_service: czy alarm wymaga typu sluzby (albo swiecacego lightbara). Wlacza sie tez
    samo przy pierwszym `service_dets` innym niz None.
    strict: tryb pojazdy, alarm tylko dla tracku z typem sluzby (klasy 0-3), bez furtki
    przez lightbar; detekcje belki z calej klatki przypisywane tylko do takich trackow.

    service_dets: lista (box, klasa, pewnosc) dopasowywana do trackow po IoU (detektor sluzb
    na calej klatce) albo slownik {track_id: (klasa, pewnosc)} (klasa z detektora sledzacego).
    lightbar_fn: wywolywane po glosowaniu typu z {track_id: box} trackow sluzb (tylko gdy
    jakis jest); zwraca {track_id: [(box, klasa, pewnosc)]} w pikselach klatki albo None
    (detektor belki pominiety w tej klatce). Zastepuje lb_dets.

    Kazdy element `active` ({track_id: dict}) ma klucze: confidence, box_2d,
    lightbar_box_2d (ramka z detektora belki przesuwana z pojazdem przez LIGHTBAR_TTL
    klatek od ostatniej detekcji, inaczej None), score (ocena migania 0..1), type (nazwa typu z SERVICE_NAMES,
    "LIGHTBAR" gdy brak glosow, None bez detektora sluzb), held (True, gdy pojazd
    zgubiony przez detektor i podtrzymany z ostatniej ramki) oraz label (tylko z detektorem
    sluzb, jak type).

    Po step() atrybut `strobe_energy` to najwyzsza ocena migania z `app.flash` wsrod
    pojazdow w tej klatce (przed tlumieniem i histereza), 0 gdy brak kandydatow.
    """

    def __init__(self, fps: float, width: int, height: int, use_service: bool = False, strict: bool = False,
                 lightbar_alarm: bool | None = None):
        self.fps = fps if fps and fps > 0 else 30.0
        self.width, self.height = int(width), int(height)
        self.flash = FlashDetector(fps=self.fps)
        self.hyst = Hysteresis(off_frames=max(1, int(round(OFF_S * self.fps))))
        self.lb_mem: dict[int, tuple[list[float], int, float, int, list[float]]] = {}
        self.flash_mem: dict[int, tuple[list[int], int, list[float]]] = {}  # ramka z migania, klatka, pojazd
        self.lb_hits: dict[int, deque] = {}  # ostatnie LIGHTBAR_ALARM_M wywolan belki: 1 = swiatla_wlaczone
        self.lb_on_last: dict[int, int] = {}  # ostatnia klatka z swiatla_wlaczone >= LIGHTBAR_GATE_CONF
        self.gate_frames = max(1, int(round(LIGHTBAR_GATE_S * self.fps)))
        self.votes: TypeVotes | None = TypeVotes() if use_service or strict else None
        self.strict = strict
        # Alarm ze swiecacej belki bez migania (tylko strict); None = LIGHTBAR_ALARM.
        self.lightbar_alarm = LIGHTBAR_ALARM if lightbar_alarm is None else bool(lightbar_alarm)
        self.n = 0
        self.lightbar_without_alarm = False  # po step(): belka wl. na tracku bez alarmu
        self.strobe_energy = 0.0  # najwyzsza ocena migania z app.flash w ostatniej klatce (0..1)

    def step(self, frame_bgr: np.ndarray, tracks: dict[int, list[float]], confs: dict[int, float],
             lb_dets: list[Det] | None = None, service_dets: list[Det] | dict | None = None,
             lightbar_fn: Callable[[dict[int, list[float]]], dict[int, list[Det]] | None] | None = None):
        n = self.n
        frame = frame_bgr
        flash, hyst, lb_mem, lb_on_last = self.flash, self.hyst, self.lb_mem, self.lb_on_last

        # Typ pojazdu: glos dla tracku (po IoU albo wprost z klasy detektora sledzacego).
        if service_dets is not None:
            if self.votes is None:
                self.votes = TypeVotes()
            matched = (service_dets if isinstance(service_dets, dict)
                       else match_detections(tracks, service_dets))
            for tid, (cls, conf) in matched.items():
                if tid in tracks:
                    self.votes.add(tid, cls, conf)
        votes = self.votes

        # Zmiana numeru tracku przez ByteTrack: nowy track przejmuje historie zgubionego.
        for new_tid, old_tid in match_lost_tracks(tracks, hyst, n).items():
            flash.inherit(old_tid, new_tid)
            hyst.states[new_tid] = hyst.states.pop(old_tid)
            if old_tid in lb_mem:
                lb_mem[new_tid] = lb_mem.pop(old_tid)
            if old_tid in self.lb_hits:
                self.lb_hits[new_tid] = self.lb_hits.pop(old_tid)
            if old_tid in self.flash_mem:
                self.flash_mem[new_tid] = self.flash_mem.pop(old_tid)
            if old_tid in lb_on_last:
                lb_on_last[new_tid] = lb_on_last.pop(old_tid)
            if votes is not None:
                votes.inherit(old_tid, new_tid)

        # Lightbar: ramka pamietana wzgledem pojazdu.
        if lightbar_fn is not None:
            svc = {t: b for t, b in tracks.items() if votes is not None and votes.is_service(t)}
            per_track = lightbar_fn(svc) if svc else None
            lb_assigned = {}
            for tid, dets in (per_track or {}).items():
                if tid in tracks and dets:
                    lb_assigned.update(assign_lightbars({tid: tracks[tid]}, dets))
            checked = set(per_track or {}) & set(tracks)
        else:
            lb_assigned = {}
            if lb_dets is not None:
                allowed = tracks
                if self.strict and votes is not None:
                    allowed = {t: b for t, b in tracks.items() if votes.is_service(t)}
                lb_assigned = assign_lightbars(allowed, lb_dets)
                checked = set(allowed)
            else:
                checked = set()
        for tid in checked:
            hit = tid in lb_assigned and lb_assigned[tid][1] == 0 and lb_assigned[tid][2] >= LIGHTBAR_ALARM_CONF
            self.lb_hits.setdefault(tid, deque(maxlen=LIGHTBAR_ALARM_M)).append(int(hit))
        for tid, (box, cls, conf) in lb_assigned.items():
            prev = lb_mem.get(tid)
            if LIGHTBAR_EMA < 1 and prev and prev[1] == cls and n - prev[3] <= LIGHTBAR_TTL:
                pdx, pdy = tracks[tid][0] - prev[4][0], tracks[tid][1] - prev[4][1]
                old_box = [prev[0][0] + pdx, prev[0][1] + pdy, prev[0][2] + pdx, prev[0][3] + pdy]
                if iou(old_box, box) >= 0.2:
                    box = [LIGHTBAR_EMA * b + (1 - LIGHTBAR_EMA) * o for b, o in zip(box, old_box)]
            lb_mem[tid] = (box, cls, conf, n, tracks[tid])
            if cls == 0 and conf >= LIGHTBAR_GATE_CONF:
                lb_on_last[tid] = n

        flash.set_frame(frame)
        cands: dict[int, tuple] = {}
        strobe = 0.0
        for tid, box in tracks.items():
            if min(box[2] - box[0], box[3] - box[1]) < MIN_BOX_FRAC * self.width:
                continue  # za maly pojazd: kilka pikseli swiatla, szum kompresji
            roi_box = candidate_roi(box, frame.shape)
            if roi_box is None:
                continue
            x1, y1, x2, y2 = roi_box
            fr = flash.update(tid, frame[y1:y2, x1:x2], roi_box)
            score = fr.score
            strobe = max(strobe, fr.score)
            lb_box = None  # tylko ramka z detektora belki (swiatla_wlaczone), bez zgadywania
            lb_seen = None  # klatka, w ktorej detektor faktycznie widzial belke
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
                if mcls in LIGHTBAR_BOX_CLASSES - {LB_FALLBACK}:
                    lb_box = det_box
                    lb_seen = mem[3]
            fb = fr.lightbar_box
            if (fb is not None and min(fb[2] - fb[0], fb[3] - fb[1]) >= LIGHTBAR_FLASH_MIN_PX
                    and fb[3] - fb[1] <= LIGHTBAR_FLASH_MAX_H * (box[3] - box[1])
                    and (fb[1] + fb[3]) / 2 - box[1] <= LIGHTBAR_FLASH_MAX_Y * (box[3] - box[1])):
                self.flash_mem[tid] = (fb, n, box)
            fm = self.flash_mem.get(tid)
            if lb_box is None and LIGHTBAR_FLASH_BOX and fm and n - fm[1] <= LIGHTBAR_TTL:
                # Ramka pikseli migajacych w gornej czesci pojazdu, przesuwana razem z pojazdem.
                fdx, fdy = box[0] - fm[2][0], box[1] - fm[2][1]
                lb_box = [fm[0][0] + fdx, fm[0][1] + fdy, fm[0][2] + fdx, fm[0][3] + fdy]
                lb_seen = fm[1]
            if lb_box is None and mem and n - mem[3] <= LIGHTBAR_TTL and mem[1] == LB_FALLBACK \
                    and LB_FALLBACK in LIGHTBAR_BOX_CLASSES:
                lb_box = det_box
                lb_seen = mem[3]
            # Pojazd uciety przez krawedz kadru: ksztalt obszaru zmienia sie z klatki na klatke.
            if touches_edge(box, frame.shape):
                score = min(score, 0.49)
            if DEBUG and fr.score > 0:
                print(f"dbg f={n} t={tid} s={score:.2f} "
                      + " ".join(f"{k}={v:.2f}" for k, v in fr.per_color.items())
                      + f" peak={fr.peak} box={_ibox(box)}", file=sys.stderr)
            cands[tid] = (box, lb_box, score, roi_box, fr.peak, lb_seen)

        suppressed = suppress_overlaps({t: (c[0], c[4], c[2]) for t, c in cands.items()})
        suppressed |= flash.reflections([t for t, c in cands.items() if c[2] >= FLASH_ON])
        active: dict[int, dict] = {}
        for tid, (box, lb_box, score, roi_box, _, lb_seen) in cands.items():
            lb_recent = n - lb_on_last.get(tid, -(10**9)) <= self.gate_frames
            lb_alarm = (self.lightbar_alarm and self.strict
                        and sum(self.lb_hits.get(tid, ())) >= LIGHTBAR_ALARM_K)
            if lb_alarm and score < FLASH_ON:
                # Belka swiecaca wg detektora, miganie niewidoczne (np. LED naprzemiennie, slonce):
                # ocena = srednia pewnosc ostatnich trafien belki, nie mniej niz prog migania.
                mem = lb_mem.get(tid)
                score = max(FLASH_ON, mem[2] if mem and mem[1] == 0 else FLASH_ON)
            flashing = ((score >= FLASH_ON and tid not in suppressed) or lb_alarm) \
                and service_gate(votes, tid, lb_recent, self.strict)
            is_active = hyst.update(tid, n, flashing)
            st = hyst.states[tid]
            st.last_box = _ibox(box)
            if lb_box is not None:
                st.last_lightbar = _ibox(lb_box)
                # Wiek ramki liczony od detekcji, nie od klatki, w ktorej ja przesunieto.
                st.last_lightbar_n = lb_seen
            if flashing:
                st.last_conf = combine_confidence(score, confs[tid])
                st.last_score = score
            if is_active and tid not in suppressed:
                active[tid] = {
                    "confidence": st.last_conf,
                    "box_2d": box,
                    "lightbar_box_2d": _ibox(lb_box) if lb_box is not None else None,
                    "score": score,
                    "held": False,
                }
        for tid, st in hyst.held(n, set(tracks)):
            active[tid] = {"confidence": st.last_conf, "box_2d": st.last_box,
                           "lightbar_box_2d": (st.last_lightbar
                                               if n - st.last_lightbar_n <= LIGHTBAR_TTL else None),
                           "score": st.last_score, "held": True}
        if self.strict and votes is not None:
            # Tryb pojazdy: podtrzymanie histerezy nie moze trzymac alarmu na tracku,
            # ktorego glosowanie przeszlo na klase zwykly.
            active = {t: v for t, v in active.items() if votes.is_service(t)}
        for tid, v in active.items():
            v["type"] = None
            if votes is not None:
                lab = votes.label(tid)
                v["type"] = SERVICE_NAMES.get(lab, "?") if lab is not None else "LIGHTBAR"
                v["label"] = v["type"]
        active = dedupe_active(active)
        flash.step(max_age_frames=hyst.off_frames * 2)

        # Do pomiarow: track z detekcja belki swiatla_wlaczone (nie starsza niz LIGHTBAR_TTL), bez alarmu.
        self.lightbar_without_alarm = any(
            m[1] == 0 and n - m[3] <= LIGHTBAR_TTL and t in tracks and t not in active
            for t, m in lb_mem.items())
        rec = build_record(n, list(active.values()))
        self.strobe_energy = float(strobe)
        self.n += 1
        return rec, active
