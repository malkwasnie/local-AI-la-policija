"""Detektor migania swiatel sygnalowych w czasie.

Dla kazdego sledzonego pojazdu trzymamy historie z ostatnich ~1,2 s. Obszar kandydata
(gorne 40% ramki pojazdu) jest skalowany do stalego rozmiaru 64x32,
a w HSV liczony jest udzial jasnych, nasyconych pikseli czerwonych i niebieskich oraz
bardzo jasnych bialych. Kazdy kolor to osobny sygnal w czasie. Sygnal "miga", gdy:
- ma wyrazna amplitude (bezwzglednie i wzgledem wlasnego maksimum: swiatlo gasnie),
- przechodzi przez progi z histereza (35% i 65% zakresu p10..p90) co najmniej MIN_TRANSITIONS
  razy, a kazdy nowy stan trwa co najmniej DEBOUNCE_FRAMES klatek,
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
MIN_AMPLITUDE = _env_f("FLASH_MIN_AMPLITUDE", 0.01)  # udzial pikseli w obszarze
MIN_REL_AMPLITUDE = _env_f("FLASH_MIN_REL_AMPLITUDE", 0.6)  # (p90-p10)/p90
MIN_TRANSITIONS = int(_env_f("FLASH_MIN_TRANSITIONS", 2))
MAX_TRANSITIONS_PER_S = _env_f("FLASH_MAX_TRANSITIONS_PER_S", 16.0)
DEBOUNCE_FRAMES = int(_env_f("FLASH_DEBOUNCE_FRAMES", 2))
MIN_FRAMES = int(_env_f("FLASH_MIN_FRAMES", 6))
WHITE_WEIGHT = _env_f("FLASH_WHITE_WEIGHT", 0.5)  # sam bialy blysk liczy sie slabiej
SCORE_THRESHOLD = _env_f("FLASH_SCORE_THRESHOLD", 0.5)
REFLECTION_CORR = _env_f("FLASH_REFLECTION_CORR", 0.7)
# Swiatlo otoczenia: zmiana ekspozycji kamery, poswiata na calej scenie.
AMBIENT_W, AMBIENT_H = 160, 90
AMBIENT_CORR = _env_f("FLASH_AMBIENT_CORR", 0.7)
AMBIENT_RATIO = _env_f("FLASH_AMBIENT_RATIO", 4.0)  # zrodlo swiatla: amplituda >= 4x tla
LIGHTBAR_STD_FRACTION = _env_f("FLASH_LIGHTBAR_STD_FRACTION", 0.5)

COLORS = ("red", "blue", "white")
# Sygnaly czerwonego i niebieskiego takze osobno dla lewej i prawej polowy obszaru:
# belki LED migaja naprzemiennie lewa/prawa (suma w calym obszarze prawie stala), a mala
# belka w duzym obszarze ma za mala amplitude. 1 = wlaczone, 0 = tylko caly obszar.
FLASH_HALVES = bool(int(_env_f("FLASH_HALVES", 1)))
HALF_COLORS = ("red", "blue")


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
    """Liczba przejsc jasno/ciemno z histereza; zwraca (przejscia, amplituda, amp. wzgledna).

    Amplituda z percentyli 10/90 (odporna na pojedyncze klatki). Nowy stan liczy sie
    dopiero, gdy trwa DEBOUNCE_FRAMES kolejnych probek: pojedyncze zaniki maski przy
    przeswietlonym stalym swietle (kompresja wideo) nie daja przejsc.
    """
    lo, hi = float(np.percentile(signal, 10)), float(np.percentile(signal, 90))
    amp = hi - lo
    rel = amp / hi if hi > 0 else 0.0
    if amp <= 0:
        return 0, 0.0, 0.0
    t_low, t_high = lo + 0.35 * amp, lo + 0.65 * amp
    state = None
    pending, run = None, 0
    transitions = 0
    for x in signal:
        if x >= t_high:
            new = True
        elif x <= t_low:
            new = False
        else:
            continue
        if new == pending:
            run += 1
        else:
            pending, run = new, 1
        if run >= DEBOUNCE_FRAMES and new != state:
            if state is not None:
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
    peak: tuple[int, int] | None = None  # punkt najwiekszej zmiennosci (x, y) w pikselach


@dataclass
class _Track:
    signals: dict[str, deque] = field(default_factory=dict)
    ambient: dict[str, deque] = field(default_factory=dict)
    maps: deque = field(default_factory=deque)
    per_color: dict[str, float] = field(default_factory=dict)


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
        self._amb: dict[str, np.ndarray] | None = None
        self._amb_scale = (1.0, 1.0)

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        """Maski kolorow calej klatki (zmniejszonej) do oceny swiatla otoczenia."""
        small = cv2.resize(frame_bgr, (AMBIENT_W, AMBIENT_H), interpolation=cv2.INTER_AREA)
        self._amb = {c: m.astype(np.float32) for c, m in color_masks(small).items()}
        self._amb_scale = (AMBIENT_W / frame_bgr.shape[1], AMBIENT_H / frame_bgr.shape[0])

    def _track(self, tid: int) -> _Track:
        tr = self.tracks.get(tid)
        if tr is None:
            tr = _Track(
                signals={k: deque(maxlen=self.maxlen)
                         for k in COLORS + tuple(c + h for c in HALF_COLORS for h in "LR")},
                ambient={c: deque(maxlen=self.maxlen) for c in COLORS},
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
        for c in HALF_COLORS:
            tr.signals[c + "L"].append(float(masks[c][:, :ROI_W // 2].mean()))
            tr.signals[c + "R"].append(float(masks[c][:, ROI_W // 2:].mean()))
        # Maski do lokalizacji jako bity: 1 = czerwony, 2 = niebieski, 4 = bialy.
        tr.maps.append(
            masks["red"].astype(np.uint8) | (masks["blue"].astype(np.uint8) << 1)
            | (masks["white"].astype(np.uint8) << 2)
        )
        if self._amb is not None:
            sx, sy = self._amb_scale
            x1, y1, x2, y2 = roi_box
            ax1, ay1 = int(x1 * sx), int(y1 * sy)
            ax2, ay2 = max(ax1 + 1, int(np.ceil(x2 * sx))), max(ay1 + 1, int(np.ceil(y2 * sy)))
            n_out = AMBIENT_W * AMBIENT_H - (ax2 - ax1) * (ay2 - ay1)
            for c in COLORS:
                m = self._amb[c]
                tr.ambient[c].append(float((m.sum() - m[ay1:ay2, ax1:ax2].sum()) / max(1, n_out)))
        per_color = {c: color_flash_score(np.asarray(tr.signals[c]), self.fps) for c in COLORS}
        for c in COLORS:
            if per_color[c] > 0 and self._is_ambient(tr, c):
                per_color[c] = 0.0
        if FLASH_HALVES:
            for c in HALF_COLORS:
                for k in (c + "L", c + "R"):
                    sc = color_flash_score(np.asarray(tr.signals[k]), self.fps)
                    if sc > per_color[c] and not self._is_ambient(tr, c, k):
                        per_color[c] = sc
        per_color["white"] *= WHITE_WEIGHT
        tr.per_color = per_color
        score = max(per_color.values())
        if per_color["red"] > 0 and per_color["blue"] > 0:
            score = min(1.0, score + 0.15)  # czerwony i niebieski razem: typowy lightbar
        flashing = score >= SCORE_THRESHOLD
        lb, peak = self._lightbar_box(tr, roi_box) if flashing else (None, None)
        return FlashResult(score=score, flashing=flashing, per_color=per_color, lightbar_box=lb, peak=peak)

    def _lightbar_box(self, tr: _Track, roi_box: tuple[int, int, int, int]):
        """(ramka pikseli o duzej zmiennosci w czasie, punkt maksimum) w pikselach obrazu."""
        if len(tr.maps) < 2:
            return None, None
        # Tylko kolory, ktore migaja (inaczej np. zmiany bieli karoserii przesuwaja ramke).
        bits = 0
        for i, c in enumerate(COLORS):
            if tr.per_color.get(c, 0.0) > 0:
                bits |= 1 << i
        if bits == 0:
            bits = 3
        stack = ((np.stack(tr.maps) & bits) > 0).astype(np.float32)
        std = cv2.GaussianBlur(stack.std(axis=0), (5, 5), 0)
        mx = float(std.max())
        if mx <= 0:
            return None, None
        ys, xs = np.nonzero(std >= LIGHTBAR_STD_FRACTION * mx)
        py, px = np.unravel_index(int(std.argmax()), std.shape)
        x1, y1, x2, y2 = roi_box
        sx, sy = (x2 - x1) / ROI_W, (y2 - y1) / ROI_H
        box = [
            int(x1 + xs.min() * sx),
            int(y1 + ys.min() * sy),
            int(x1 + (xs.max() + 1) * sx),
            int(y1 + (ys.max() + 1) * sy),
        ]
        return box, (int(x1 + (px + 0.5) * sx), int(y1 + (py + 0.5) * sy))

    @staticmethod
    def _is_ambient(tr: _Track, c: str, key: str | None = None) -> bool:
        """Sygnal koloru zmienia sie razem z reszta sceny i nie jest od niej wyraznie silniejszy."""
        sig, amb = np.asarray(tr.signals[key or c]), np.asarray(tr.ambient[c])
        k = min(len(sig), len(amb))
        if k < MIN_FRAMES:
            return False
        sig, amb = sig[-k:], amb[-k:]
        if sig.std() == 0 or amb.std() == 0:
            return False
        r = float(np.corrcoef(sig, amb)[0, 1])
        return r >= AMBIENT_CORR and np.ptp(sig) < AMBIENT_RATIO * np.ptp(amb)

    def signal(self, tid: int, color: str) -> np.ndarray:
        tr = self.tracks.get(tid)
        return np.asarray(tr.signals[color]) if tr else np.zeros(0)

    def dominant_color(self, tid: int) -> str:
        """Kolor, ktory najmocniej miga (najwyzsza ocena), przy remisie wieksza amplituda."""
        tr = self.tracks.get(tid)
        if tr is None:
            return "blue"
        def key(c):
            sig = self.signal(tid, c)
            return (tr.per_color.get(c, 0.0), float(np.ptp(sig)) if len(sig) else 0.0)
        return max(COLORS, key=key)

    def reflections(self, tids: list[int], min_corr: float = REFLECTION_CORR) -> set[int]:
        """Tracki, ktorych miganie jest odbiciem (albo duplikatem) migania innego tracku.

        Odbicie niebieskich swiatel na mokrym dachu auta obok miga w tej samej fazie co
        zrodlo, ale z mniejsza amplituda. Dla pary migajacych trackow liczymy korelacje
        sygnalu dominujacego koloru; przy korelacji >= min_corr tlumimy slabszy.
        """
        out: set[int] = set()
        for i, a in enumerate(tids):
            for b in tids[i + 1:]:
                best = None
                for c in {self.dominant_color(a), self.dominant_color(b)}:
                    sa, sb = self.signal(a, c), self.signal(b, c)
                    k = min(len(sa), len(sb))
                    if k < MIN_FRAMES:
                        continue
                    sa, sb = sa[-k:], sb[-k:]
                    if sa.std() == 0 or sb.std() == 0:
                        continue
                    r = float(np.corrcoef(sa, sb)[0, 1])
                    if r >= min_corr and (best is None or r > best[0]):
                        best = (r, np.ptp(sa), np.ptp(sb))
                if best is not None:
                    out.add(a if best[1] < best[2] else b)
        return out

    def inherit(self, old_tid: int, new_tid: int) -> None:
        """Przenosi historie po zmianie numeru tracku."""
        if old_tid in self.tracks:
            self.tracks[new_tid] = self.tracks.pop(old_tid)
            self.last_seen[new_tid] = self.last_seen.pop(old_tid)

    def step(self, max_age_frames: int | None = None) -> None:
        """Koniec klatki: usuwa historie trackow niewidzianych dluzej niz okno."""
        self.frame_idx += 1
        age = max_age_frames if max_age_frames is not None else self.maxlen
        for tid in [t for t, f in self.last_seen.items() if self.frame_idx - f > age]:
            self.tracks.pop(tid, None)
            self.last_seen.pop(tid, None)
