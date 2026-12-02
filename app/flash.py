"""Detektor migania swiatel sygnalowych w czasie.

Dla kazdego sledzonego pojazdu trzymamy historie probek (t, wartosci) z ostatnich WINDOW_S
sekund. Obszar kandydata to pas dachu (roof_roi): dla sluzb na calej dlugosci pojazdu
i ponad ramka (YOLO ucina lampy), dla pozostalych gorne 40% ramki. Obszar jest skalowany
z zachowaniem proporcji (wysokosc ROI_H, szerokosc ROI_W_MIN..ROI_W_MAX), a w HSV liczony
jest udzial jasnych, nasyconych pikseli czerwonych i niebieskich oraz bardzo jasnych bialych:
w calym obszarze (sygnal sumaryczny) i w FLASH_STRIPS pasach pionowych wzdluz dlugosci.
Miganie dowolnego pasa wystarcza: lampy tego samego koloru migajace naprzemiennie wzdluz
dachu daja stala sume, ale migajace pasy. Sygnal "miga", gdy:
- ma wyrazna amplitude (bezwzglednie i wzgledem wlasnego maksimum: swiatlo gasnie),
- przechodzi przez progi z histereza (35% i 65% zakresu p10..p90) co najmniej MIN_TRANSITIONS
  razy, a kazdy nowy stan trwa co najmniej DEBOUNCE_FRAMES probek,
- liczba przejsc na sekunde (z faktycznych czasow probek) nie przekracza MAX_TRANSITIONS_PER_S.
Przerwa w probkach dluzsza niz FLASH_GAP_S kasuje historie (bez sklejania).
Stale swiatlo (stop, reflektory) ma mala amplitude wzgledna. Pomaranczowy kierunkowskaz
nie trafia do zadnej maski koloru (hue pomaranczu jest pomiedzy czerwienia a niebieskim).

Ramka lightbara bez detektora: pasy, ktore migaja (w osi x), i piksele o najwiekszej
zmiennosci maski kolorow w czasie (w osi y).
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


def _env_f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# Okno historii (sekundy) i przerwa w probkach, po ktorej historia jest kasowana.
WINDOW_S = _env_f("FLASH_WINDOW_S", 1.2)
GAP_S = _env_f("FLASH_GAP_S", 0.35)
# Rozmiar obszaru po przeskalowaniu: stala wysokosc, szerokosc wg proporcji obszaru.
ROI_H = 32
ROI_W_MIN, ROI_W_MAX = 32, 128
ROI_W = 64  # dawny staly rozmiar (zgodnosc); nie uzywany w obliczeniach
# Gorna czesc ramki pojazdu jako obszar kandydata (pojazd nie uznany za sluzbe).
TOP_FRACTION = _env_f("FLASH_TOP_FRACTION", 0.4)
# Pas dachu sluzby: margines w poziomie oraz zasieg ponad ramke i w dol od gornej krawedzi
# (ulamki szerokosci/wysokosci ramki).
ROOF_MARGIN_X = _env_f("FLASH_ROOF_MARGIN_X", 0.05)
ROOF_ABOVE = _env_f("FLASH_ROOF_ABOVE", 0.20)
ROOF_BELOW = _env_f("FLASH_ROOF_BELOW", 0.35)

# Progi HSV (OpenCV: H 0..179, S i V 0..255).
SAT_MIN = int(_env_f("FLASH_SAT_MIN", 110))
VAL_MIN = int(_env_f("FLASH_VAL_MIN", 160))
RED_HUE_LOW, RED_HUE_HIGH = 7, 168  # czerwony: H <= 7 albo H >= 168; pomarancz 8..25 odpada
BLUE_HUE = (95, 135)
WHITE_SAT_MAX, WHITE_VAL_MIN = 40, 235

# Kryteria migania.
MIN_AMPLITUDE = _env_f("FLASH_MIN_AMPLITUDE", 0.01)  # udzial pikseli w obszarze/pasie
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
# Sygnaly kolorow takze osobno w FLASH_STRIPS pasach pionowych wzdluz dlugosci obszaru:
# lampy migaja naprzemiennie wzdluz belki (suma w calym obszarze prawie stala), a mala
# belka w duzym obszarze ma za mala amplitude. 1 = tylko caly obszar.
FLASH_STRIPS = max(1, int(_env_f("FLASH_STRIPS", 6)))
FLASH_HALVES = FLASH_STRIPS > 1  # dawny przelacznik polowek L/R (alias, raport w run_info)
# Minimalna amplituda pasa w pikselach obszaru po przeskalowaniu (ROI_H x roi_w). Pas ma 1/FLASH_STRIPS
# powierzchni, wiec sam ulamek MIN_AMPLITUDE przepuszczalby blysk 2 pikseli (np. krawedz
# bialo-czerwonej barierki wchodzaca w obszar przy drganiu ramki, 1.mp4). Najslabszy pas, ktory
# dal pierwszy alarm na filmach ze sluzbami: ok. 6-7 px (najszybsza; przy 7 px alarm 5,1 -> 9,9 s).
STRIP_MIN_PX = _env_f("FLASH_STRIP_MIN_PX", 4.0)


def color_masks(roi_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Maski (bool) jasnych czerwonych, niebieskich i bialych pikseli w obszarze BGR."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bright_sat = (s >= SAT_MIN) & (v >= VAL_MIN)
    red = bright_sat & ((h <= RED_HUE_LOW) | (h >= RED_HUE_HIGH))
    blue = bright_sat & (h >= BLUE_HUE[0]) & (h <= BLUE_HUE[1])
    white = (s <= WHITE_SAT_MAX) & (v >= WHITE_VAL_MIN)
    return {"red": red, "blue": blue, "white": white}


def count_transitions(signal: np.ndarray,
                      bounds: tuple[float, float] | None = None) -> tuple[int, float, float]:
    """Liczba przejsc jasno/ciemno z histereza; zwraca (przejscia, amplituda, amp. wzgledna).

    Amplituda z percentyli 10/90 (odporna na pojedyncze klatki). Nowy stan liczy sie
    dopiero, gdy trwa DEBOUNCE_FRAMES kolejnych probek: pojedyncze zaniki maski przy
    przeswietlonym stalym swietle (kompresja wideo) nie daja przejsc.
    bounds = gotowe (p10, p90), gdy liczone wektorowo dla wielu sygnalow naraz.
    """
    if bounds is None:
        lo, hi = float(np.percentile(signal, 10)), float(np.percentile(signal, 90))
    else:
        lo, hi = float(bounds[0]), float(bounds[1])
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




def _duration(n: int, times: np.ndarray | None, fps: float | None) -> float:
    """Czas trwania n probek: z faktycznych czasow (rozpietosc * n/(n-1)) albo n/fps."""
    if times is not None and len(times) >= 2 and times[-1] > times[0]:
        return float(times[-1] - times[0]) * n / (n - 1)
    return n / (fps if fps and fps > 0 else 30.0)


def color_flash_score(signal: np.ndarray, fps: float | None = None,
                      times: np.ndarray | None = None,
                      bounds: tuple[float, float] | None = None) -> float:
    """Ocena 0..1, czy sygnal jednego koloru miga. times = czasy probek w sekundach."""
    if len(signal) < MIN_FRAMES:
        return 0.0
    trans, amp, rel = count_transitions(signal, bounds)
    if amp < MIN_AMPLITUDE or rel < MIN_REL_AMPLITUDE or trans < MIN_TRANSITIONS:
        return 0.0
    if trans / _duration(len(signal), times, fps) > MAX_TRANSITIONS_PER_S:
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
    roi_box: tuple[int, int, int, int] | None = None  # uzyty obszar w pikselach klatki


@dataclass
class _Track:
    times: deque = field(default_factory=deque)  # t probki [s]
    vals: deque = field(default_factory=deque)  # (3, 1 + pasy): suma, potem pasy
    ambient: deque = field(default_factory=deque)  # (3,) albo NaN bez set_frame
    maps: deque = field(default_factory=deque)  # bity kolorow (ROI_H, roi_w)
    per_color: dict[str, float] = field(default_factory=dict)
    strip_scores: np.ndarray | None = None  # (3, pasy): ocena migania pasow
    roi_w: int = 0  # szerokosc obszaru po przeskalowaniu, stala do skasowania historii
    last_t: float = float("-inf")

    def clear(self) -> None:
        for d in (self.times, self.vals, self.ambient, self.maps):
            d.clear()
        self.roi_w = 0


def roof_roi(box: list[float], frame_shape: tuple[int, ...],
             service: bool) -> tuple[int, int, int, int] | None:
    """Obszar kandydata (x1, y1, x2, y2) w pikselach, przyciety do obrazu; None gdy za maly.

    service=True: pas dachu na calej dlugosci pojazdu z marginesem ROOF_MARGIN_X i ponad
    ramka (ROOF_ABOVE wysokosci; detektor ucina lampy) do ROOF_BELOW ponizej gornej krawedzi.
    service=False: pelna szerokosc ramki, gorne TOP_FRACTION wysokosci.
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = frame_shape[:2]
    if service:
        fx1, fx2 = x1 - ROOF_MARGIN_X * w, x2 + ROOF_MARGIN_X * w
        fy1, fy2 = y1 - ROOF_ABOVE * h, y1 + ROOF_BELOW * h
    else:
        fx1, fx2, fy1, fy2 = x1, x2, y1, y1 + h * TOP_FRACTION
    rx1, ry1 = max(0, int(fx1)), max(0, int(fy1))
    rx2, ry2 = min(W, int(fx2)), min(H, int(fy2))
    if rx2 - rx1 < 4 or ry2 - ry1 < 3:
        return None
    return rx1, ry1, rx2, ry2


def candidate_roi(box: list[float], frame_shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    """Gorna czesc ramki pojazdu (dawne API): roof_roi(box, frame_shape, False)."""
    return roof_roi(box, frame_shape, False)


def _strip_edges(width: int, n: int) -> np.ndarray:
    return np.linspace(0, width, n + 1).round().astype(int)


class FlashDetector:
    """Historia sygnalow kolorow per track_id i ocena migania."""

    def __init__(self, fps: float = 30.0, window_s: float = WINDOW_S):
        self.fps = fps if fps and fps > 0 else 30.0
        self.window_s = window_s
        self.strips = FLASH_STRIPS
        self.tracks: dict[int, _Track] = {}
        self._amb: dict[str, np.ndarray] | None = None
        self._amb_scale = (1.0, 1.0)

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        """Maski kolorow calej klatki (zmniejszonej) do oceny swiatla otoczenia."""
        small = cv2.resize(frame_bgr, (AMBIENT_W, AMBIENT_H), interpolation=cv2.INTER_AREA)
        self._amb = {c: m.astype(np.float32) for c, m in color_masks(small).items()}
        self._amb_scale = (AMBIENT_W / frame_bgr.shape[1], AMBIENT_H / frame_bgr.shape[0])

    def _ambient_sample(self, roi_box: tuple[int, int, int, int]) -> np.ndarray:
        """Udzial pikseli kazdego koloru w klatce poza obszarem kandydata."""
        if self._amb is None:
            return np.full(len(COLORS), np.nan)
        sx, sy = self._amb_scale
        x1, y1, x2, y2 = roi_box
        ax1, ay1 = int(x1 * sx), int(y1 * sy)
        ax2, ay2 = max(ax1 + 1, int(np.ceil(x2 * sx))), max(ay1 + 1, int(np.ceil(y2 * sy)))
        n_out = max(1, AMBIENT_W * AMBIENT_H - (ax2 - ax1) * (ay2 - ay1))
        return np.array([(self._amb[c].sum() - self._amb[c][ay1:ay2, ax1:ax2].sum()) / n_out
                         for c in COLORS])

    def update(self, tid: int, frame_bgr: np.ndarray, box: list[float], t: float,
               service: bool = False) -> FlashResult:
        """Dodaje probke pasa dachu pojazdu z biezacej (calej) klatki i zwraca ocene migania.

        t = czas klatki w sekundach. Gdy obszar jest za maly: wynik zerowy bez probki.
        """
        roi_box = roof_roi(box, frame_bgr.shape, service)
        if roi_box is None:
            return FlashResult(score=0.0, flashing=False, per_color={c: 0.0 for c in COLORS},
                               lightbar_box=None, roi_box=None)
        tr = self.tracks.get(tid)
        if tr is None:
            tr = self.tracks[tid] = _Track()
        # Przerwa w probkach (albo czas wstecz) = nowa historia, bez sklejania.
        if tr.times and (t - tr.times[-1] > GAP_S or t < tr.times[-1]):
            tr.clear()
        tr.last_t = t
        x1, y1, x2, y2 = roi_box
        if tr.roi_w == 0:
            aspect = (x2 - x1) / (y2 - y1)
            tr.roi_w = int(np.clip(round(ROI_H * aspect), ROI_W_MIN, ROI_W_MAX))
        small = cv2.resize(frame_bgr[y1:y2, x1:x2], (tr.roi_w, ROI_H), interpolation=cv2.INTER_AREA)
        masks = color_masks(small)
        m3 = np.stack([masks[c] for c in COLORS]).astype(np.float32)  # (3, H, W)
        cols = m3.mean(axis=1)  # (3, W): udzial w kazdej kolumnie
        vals = [cols.mean(axis=1, keepdims=True)]
        if self.strips > 1:
            e = _strip_edges(tr.roi_w, self.strips)
            vals.append(np.add.reduceat(cols, e[:-1], axis=1) / np.diff(e))
        tr.times.append(t)
        tr.vals.append(np.concatenate(vals, axis=1))
        tr.ambient.append(self._ambient_sample(roi_box))
        # Maski do lokalizacji jako bity: 1 = czerwony, 2 = niebieski, 4 = bialy.
        tr.maps.append(
            masks["red"].astype(np.uint8) | (masks["blue"].astype(np.uint8) << 1)
            | (masks["white"].astype(np.uint8) << 2)
        )
        while tr.times and t - tr.times[0] > self.window_s:
            for d in (tr.times, tr.vals, tr.ambient, tr.maps):
                d.popleft()

        per_color = self._score(tr)
        tr.per_color = per_color
        score = max(per_color.values())
        if per_color["red"] > 0 and per_color["blue"] > 0:
            score = min(1.0, score + 0.15)  # czerwony i niebieski razem: typowy lightbar
        flashing = score >= SCORE_THRESHOLD
        lb, peak = self._lightbar_box(tr, roi_box) if flashing else (None, None)
        return FlashResult(score=score, flashing=flashing, per_color=per_color,
                           lightbar_box=lb, peak=peak, roi_box=roi_box)

    def _score(self, tr: _Track) -> dict[str, float]:
        """Ocena per kolor: max z sumy i pasow; zero, gdy suma albo zwyciezca to otoczenie."""
        n_strips = self.strips if self.strips > 1 else 0
        tr.strip_scores = np.zeros((len(COLORS), n_strips))
        per_color = {c: 0.0 for c in COLORS}
        if len(tr.times) < MIN_FRAMES:
            return per_color
        times = np.asarray(tr.times)
        S = np.stack(tr.vals)  # (T, 3, 1 + pasy)
        A = np.stack(tr.ambient)  # (T, 3)
        # Wstepny filtr amplitudy wektorowo; pelna ocena tylko dla kandydatow.
        p10, p90 = np.percentile(S, [10, 90], axis=0)
        amp = p90 - p10
        rel = np.divide(amp, p90, out=np.zeros_like(amp), where=p90 > 0)
        cand = (amp >= MIN_AMPLITUDE) & (rel >= MIN_REL_AMPLITUDE)
        if S.shape[2] > 1:
            strip_px = ROI_H * np.diff(_strip_edges(tr.roi_w, S.shape[2] - 1))
            cand[:, 1:] &= amp[:, 1:] * strip_px >= STRIP_MIN_PX
        for ci, c in enumerate(COLORS):
            ks = np.nonzero(cand[ci])[0]
            if ks.size == 0:
                continue
            scores = np.zeros(S.shape[2])
            for k in ks:
                scores[k] = color_flash_score(S[:, ci, k], self.fps, times,
                                              (p10[ci, k], p90[ci, k]))
            if scores.max() <= 0 or self._is_ambient(S[:, ci, 0], A[:, ci]):
                continue
            for k in np.argsort(-scores):
                if scores[k] <= 0:
                    break
                if k == 0 or not self._is_ambient(S[:, ci, k], A[:, ci]):
                    per_color[c] = float(scores[k])
                    break
            if n_strips:
                tr.strip_scores[ci] = scores[1:]
        per_color["white"] *= WHITE_WEIGHT
        return per_color

    def _lightbar_box(self, tr: _Track, roi_box: tuple[int, int, int, int]):
        """(ramka migajacej belki, punkt najwiekszej zmiennosci) w pikselach obrazu.

        Os x: migajace pasy (scalone, przerwa najwyzej jednego pasa), w kazdym pasie kolumny
        o zmiennosci >= LIGHTBAR_STD_FRACTION maksimum pasa. Os y: wiersze o zmiennosci
        >= LIGHTBAR_STD_FRACTION maksimum w wybranych kolumnach. Bez migajacych pasow:
        piksele >= LIGHTBAR_STD_FRACTION globalnego maksimum.
        """
        if len(tr.maps) < 2:
            return None, None
        # Tylko kolory, ktore migaja (inaczej np. zmiany bieli karoserii przesuwaja ramke).
        flashing_c = [i for i, c in enumerate(COLORS) if tr.per_color.get(c, 0.0) > 0]
        bits = sum(1 << i for i in flashing_c) or 3
        stack = ((np.stack(tr.maps) & bits) > 0).astype(np.float32)
        std = cv2.GaussianBlur(stack.std(axis=0), (5, 5), 0)
        mx = float(std.max())
        if mx <= 0:
            return None, None
        roi_w = std.shape[1]
        col_s = std.max(axis=0)
        xs = None
        ss = tr.strip_scores
        if ss is not None and ss.shape[1] > 0 and flashing_c:
            on = ss[flashing_c].max(axis=0) >= SCORE_THRESHOLD
            idx = np.nonzero(on)[0]
            if idx.size:
                # Ciagi pasow z przerwa <= 1; wybieramy ciag z najwyzsza ocena.
                runs, cur = [], [idx[0]]
                for i in idx[1:]:
                    if i - cur[-1] <= 2:
                        cur.append(i)
                    else:
                        runs.append(cur)
                        cur = [i]
                runs.append(cur)
                best = max(runs, key=lambda r: (ss[flashing_c][:, r].max(), len(r)))
                e = _strip_edges(roi_w, ss.shape[1])
                sel = np.zeros(roi_w, bool)
                for i in best:
                    if not on[i]:
                        continue
                    seg = col_s[e[i]:e[i + 1]]
                    thr = max(LIGHTBAR_STD_FRACTION * float(seg.max()), 0.2 * mx)
                    sel[e[i]:e[i + 1]] = seg >= thr
                xs = np.nonzero(sel)[0]
        if xs is not None and xs.size:
            cx1, cx2 = int(xs.min()), int(xs.max()) + 1
            row_s = std[:, cx1:cx2].max(axis=1)
            ys = np.nonzero(row_s >= LIGHTBAR_STD_FRACTION * float(row_s.max()))[0]
            sub = std[:, cx1:cx2]
            py, px = np.unravel_index(int(sub.argmax()), sub.shape)
            px += cx1
        else:
            ys, xs = np.nonzero(std >= LIGHTBAR_STD_FRACTION * mx)
            cx1, cx2 = int(xs.min()), int(xs.max()) + 1
            py, px = np.unravel_index(int(std.argmax()), std.shape)
        x1, y1, x2, y2 = roi_box
        sx, sy = (x2 - x1) / roi_w, (y2 - y1) / ROI_H
        box = [
            int(x1 + cx1 * sx),
            int(y1 + ys.min() * sy),
            int(x1 + cx2 * sx),
            int(y1 + (ys.max() + 1) * sy),
        ]
        return box, (int(x1 + (px + 0.5) * sx), int(y1 + (py + 0.5) * sy))

    @staticmethod
    def _is_ambient(sig: np.ndarray, amb: np.ndarray) -> bool:
        """Sygnal koloru zmienia sie razem z reszta sceny i nie jest od niej wyraznie silniejszy."""
        ok = ~np.isnan(amb)
        if int(ok.sum()) < MIN_FRAMES:
            return False
        sig, amb = sig[ok], amb[ok]
        if sig.std() == 0 or amb.std() == 0:
            return False
        r = float(np.corrcoef(sig, amb)[0, 1])
        return r >= AMBIENT_CORR and np.ptp(sig) < AMBIENT_RATIO * np.ptp(amb)

    def signal(self, tid: int, color: str) -> np.ndarray:
        """Sygnal sumaryczny koloru (caly obszar) z biezacego okna."""
        tr = self.tracks.get(tid)
        if tr is None or not tr.vals:
            return np.zeros(0)
        return np.stack(tr.vals)[:, COLORS.index(color), 0]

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

    def step(self, t: float, max_age_s: float) -> None:
        """Usuwa historie trackow, ktorych ostatnie update() bylo dawniej niz max_age_s przed t."""
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_t > max_age_s]:
            self.tracks.pop(tid, None)
