"""Detektor migania swiatel sygnalowych w czasie.

Dla kazdego sledzonego pojazdu trzymamy historie z ostatnich ~1,2 s. Obszar kandydata
(gorna czesc ramki pojazdu albo ramka lightbara) jest skalowany do stalego rozmiaru,
a w HSV liczony jest udzial jasnych, nasyconych pikseli czerwonych i niebieskich oraz
bardzo jasnych bialych. Kazdy kolor to osobny sygnal w czasie. Sygnal "miga", gdy:
- ma wyrazna amplitude (bezwzglednie i wzgledem wlasnego maksimum: swiatlo gasnie),
- przechodzi przez progi z histereza (35% i 65% zakresu) co najmniej MIN_TRANSITIONS razy,
- liczba przejsc na sekunde nie przekracza MAX_TRANSITIONS_PER_S (szum, drgania ramki).
Stale swiatlo (stop, reflektory) ma mala amplitude wzgledna. Pomaranczowy kierunkowskaz
nie trafia do zadnej maski koloru (hue pomaranczu jest pomiedzy czerwienia a niebieskim).

Ramka lightbara bez detektora: piksele o najwiekszej zmiennosci maski kolorow w czasie.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


def _env_f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# Okno historii i rozmiar obszaru po przeskalowaniu.
WINDOW_S = _env_f("FLASH_WINDOW_S", 1.2)
ROI_W, ROI_H = 64, 32
# Gorna czesc ramki pojazdu jako obszar kandydata (gdy brak lightbara z detektora).
TOP_FRACTION = _env_f("FLASH_TOP_FRACTION", 0.4)

# Progi HSV (OpenCV: H 0..179, S i V 0..255).
SAT_MIN = int(_env_f("FLASH_SAT_MIN", 110))
VAL_MIN = int(_env_f("FLASH_VAL_MIN", 160))
RED_HUE_LOW, RED_HUE_HIGH = 7, 168  # czerwony: H <= 7 albo H >= 168; pomarancz 8..25 odpada
BLUE_HUE = (95, 135)
WHITE_SAT_MAX, WHITE_VAL_MIN = 40, 235

# Kryteria migania.
MIN_AMPLITUDE = _env_f("FLASH_MIN_AMPLITUDE", 0.02)  # udzial pikseli w obszarze
MIN_REL_AMPLITUDE = _env_f("FLASH_MIN_REL_AMPLITUDE", 0.6)  # (max-min)/max
MIN_TRANSITIONS = int(_env_f("FLASH_MIN_TRANSITIONS", 2))
MAX_TRANSITIONS_PER_S = _env_f("FLASH_MAX_TRANSITIONS_PER_S", 16.0)
MIN_FRAMES = int(_env_f("FLASH_MIN_FRAMES", 6))
WHITE_WEIGHT = _env_f("FLASH_WHITE_WEIGHT", 0.5)  # sam bialy blysk liczy sie slabiej
SCORE_THRESHOLD = _env_f("FLASH_SCORE_THRESHOLD", 0.5)

COLORS = ("red", "blue", "white")


def color_masks(roi_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Maski (bool) jasnych czerwonych, niebieskich i bialych pikseli w obszarze BGR."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bright_sat = (s >= SAT_MIN) & (v >= VAL_MIN)
    red = bright_sat & ((h <= RED_HUE_LOW) | (h >= RED_HUE_HIGH))
    blue = bright_sat & (h >= BLUE_HUE[0]) & (h <= BLUE_HUE[1])
    white = (s <= WHITE_SAT_MAX) & (v >= WHITE_VAL_MIN)
    return {"red": red, "blue": blue, "white": white}


def count_transitions(signal: np.ndarray) -> tuple[int, float, float]:
    """Liczba przejsc jasno/ciemno z histereza; zwraca (przejscia, amplituda, amp. wzgledna)."""
    lo, hi = float(signal.min()), float(signal.max())
    amp = hi - lo
    rel = amp / hi if hi > 0 else 0.0
    if amp <= 0:
        return 0, 0.0, 0.0
    t_low, t_high = lo + 0.35 * amp, lo + 0.65 * amp
    state = None
    transitions = 0
    for x in signal:
        if x >= t_high:
            new = True
        elif x <= t_low:
            new = False
        else:
            continue
        if state is not None and new != state:
            transitions += 1
        state = new
    return transitions, amp, rel


def color_flash_score(signal: np.ndarray, fps: float) -> float:
    """Ocena 0..1, czy sygnal jednego koloru miga."""
    if len(signal) < MIN_FRAMES:
        return 0.0
    trans, amp, rel = count_transitions(signal)
    if amp < MIN_AMPLITUDE or rel < MIN_REL_AMPLITUDE or trans < MIN_TRANSITIONS:
        return 0.0
    dur = len(signal) / fps
    if trans / dur > MAX_TRANSITIONS_PER_S:
        return 0.0
    s_amp = min(1.0, amp / (3 * MIN_AMPLITUDE))
    s_trans = min(1.0, trans / (MIN_TRANSITIONS + 2))
    return 0.5 + 0.5 * s_amp * s_trans


@dataclass
class FlashResult:
    score: float
    flashing: bool
    per_color: dict[str, float]
    lightbar_box: list[int] | None  # piksele obrazu albo None


@dataclass
class _Track:
    signals: dict[str, deque] = field(default_factory=dict)
    maps: deque = field(default_factory=deque)


def candidate_roi(box: list[float], frame_shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    """Gorna czesc ramki pojazdu: (x1, y1, x2, y2) w pikselach, przyciete do obrazu."""
    x1, y1, x2, y2 = box
    H, W = frame_shape[:2]
    rx1, ry1 = max(0, int(x1)), max(0, int(y1))
    rx2 = min(W, int(x2))
    ry2 = min(H, int(y1 + (y2 - y1) * TOP_FRACTION))
    if rx2 - rx1 < 4 or ry2 - ry1 < 3:
        return None
    return rx1, ry1, rx2, ry2


class FlashDetector:
    """Historia sygnalow kolorow per track_id i ocena migania."""

    def __init__(self, fps: float = 30.0, window_s: float = WINDOW_S):
        self.fps = fps if fps and fps > 0 else 30.0
        self.maxlen = max(MIN_FRAMES, int(round(window_s * self.fps)))
        self.tracks: dict[int, _Track] = {}
        self.last_seen: dict[int, int] = {}
        self.frame_idx = 0

    def _track(self, tid: int) -> _Track:
        tr = self.tracks.get(tid)
        if tr is None:
            tr = _Track(
                signals={c: deque(maxlen=self.maxlen) for c in COLORS},
                maps=deque(maxlen=self.maxlen),
            )
            self.tracks[tid] = tr
        return tr

    def update(self, tid: int, roi_bgr: np.ndarray, roi_box: tuple[int, int, int, int]) -> FlashResult:
        """Dodaje obszar kandydata z biezacej klatki i zwraca ocene migania."""
        self.last_seen[tid] = self.frame_idx
        tr = self._track(tid)
        small = cv2.resize(roi_bgr, (ROI_W, ROI_H), interpolation=cv2.INTER_AREA)
        masks = color_masks(small)
        for c in COLORS:
            tr.signals[c].append(float(masks[c].mean()))
        # Mapa do lokalizacji: czerwony + niebieski (+ bialy z waga).
        tr.maps.append(
            masks["red"].astype(np.float32) + masks["blue"] + WHITE_WEIGHT * masks["white"]
        )
        per_color = {c: color_flash_score(np.asarray(tr.signals[c]), self.fps) for c in COLORS}
        per_color["white"] *= WHITE_WEIGHT
        score = max(per_color.values())
        if per_color["red"] > 0 and per_color["blue"] > 0:
            score = min(1.0, score + 0.15)  # czerwony i niebieski razem: typowy lightbar
        flashing = score >= SCORE_THRESHOLD
        lb = self._lightbar_box(tr, roi_box) if flashing else None
        return FlashResult(score=score, flashing=flashing, per_color=per_color, lightbar_box=lb)

    def _lightbar_box(self, tr: _Track, roi_box: tuple[int, int, int, int]) -> list[int] | None:
        if len(tr.maps) < 2:
            return None
        std = np.stack(tr.maps).std(axis=0)
        mx = float(std.max())
        if mx <= 0:
            return None
        ys, xs = np.nonzero(std >= 0.4 * mx)
        x1, y1, x2, y2 = roi_box
        sx, sy = (x2 - x1) / ROI_W, (y2 - y1) / ROI_H
        return [
            int(x1 + xs.min() * sx),
            int(y1 + ys.min() * sy),
            int(x1 + (xs.max() + 1) * sx),
            int(y1 + (ys.max() + 1) * sy),
        ]

    def step(self, max_age_frames: int | None = None) -> None:
        """Koniec klatki: usuwa historie trackow niewidzianych dluzej niz okno."""
        self.frame_idx += 1
        age = max_age_frames if max_age_frames is not None else self.maxlen
        for tid in [t for t, f in self.last_seen.items() if self.frame_idx - f > age]:
            self.tracks.pop(tid, None)
            self.last_seen.pop(tid, None)
