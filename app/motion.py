"""Przewidywanie ruchu ramek pojazdow przepływem optycznym KLT (Lucas-Kanade).

Wzorzec: `_klt_features` / `_klt_step` z `intel_pipeline.py` (galaz jakub/czerwona-ramka-miga).
Roznice: jedna klatka w skali szarosci zmniejszona do szerokosci <= KLT_MAX_W (szybciej),
jedno wywolanie calcOpticalFlowPyrLK (w przod i wstecz) dla punktow wszystkich trackow, kontrola przod-tyl (punkt sledzony wstecz musi wrocic na miejsce), ramki trzymane
bez przycinania do kadru (przycina dopiero wywolujacy).

Uzycie na klatke:
    preds = klt.predict(frame_bgr)       # {tid: przewidziany box} dla wszystkich znanych trackow
    ... wygladzenie detekcji z preds ...
    klt.update({tid: box})               # ramki dopasowane w tej klatce, nowe punkty cech
"""

from __future__ import annotations

import os

import cv2
import numpy as np

KLT_MAX_W = int(float(os.environ.get("KLT_MAX_W", 640)))  # szerokosc klatki do KLT (px)
KLT_MAX_CORNERS = 20  # punkty cech na track
KLT_MIN_POINTS = 3  # mniej punktow = brak predykcji, nowe cechy w ramce
KLT_FB_MAX = 1.0  # maks. blad przod-tyl (px w zmniejszonej klatce)
_WIN = (15, 15)
_LEVELS = 2
_CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)


def _features(gray: np.ndarray, box_s) -> np.ndarray | None:
    """Punkty cech (N,1,2) w ramce box_s (wspolrzedne zmniejszonej klatki)."""
    h, w = gray.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box_s)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    pts = cv2.goodFeaturesToTrack(gray[y1:y2, x1:x2], maxCorners=KLT_MAX_CORNERS, qualityLevel=0.01,
                                  minDistance=3, blockSize=5)
    if pts is None or len(pts) < KLT_MIN_POINTS:
        return None
    return pts.astype(np.float32) + np.array([[[x1, y1]]], dtype=np.float32)


class KltPredictor:
    """Stan KLT dla jednego strumienia: ramki trackow (piksele klatki) i punkty cech."""

    def __init__(self, max_w: int = KLT_MAX_W):
        self.max_w = max_w
        self.scale = 1.0
        self.pyr = None  # poprzednia klatka (szara, zmniejszona)
        self.gray: np.ndarray | None = None
        self.boxes: dict[int, list[float]] = {}
        self.points: dict[int, np.ndarray | None] = {}
        self.valid: dict[int, bool] = {}  # czy ostatnia predykcja wynikala z przeplywu

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        self.scale = min(1.0, self.max_w / w) if w > 0 else 1.0
        if self.scale < 1.0:
            frame = cv2.resize(frame, (int(round(w * self.scale)), int(round(h * self.scale))),
                               interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

    def predict(self, frame: np.ndarray) -> dict[int, list[float]]:
        """Przesuwa ramki wszystkich znanych trackow o mediane przesuniec ich punktow.

        Track bez waznego przeplywu (< KLT_MIN_POINTS punktow) zostaje w miejscu i dostaje nowe
        cechy z biezacej klatki. Zwraca {tid: box} (bez przycinania do kadru).
        """
        gray = self._prepare(frame)
        pyr = gray  # piramide buduje calcOpticalFlowPyrLK (lista z buildOpticalFlowPyramid nie przechodzi w cv2 5)
        s = self.scale
        tids = [t for t, p in self.points.items() if p is not None and len(p) >= KLT_MIN_POINTS]
        for t in self.boxes:
            self.valid[t] = False
        if self.pyr is not None and tids:
            p0 = np.concatenate([self.points[t] for t in tids]).astype(np.float32)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.pyr, pyr, p0, None, winSize=_WIN, maxLevel=_LEVELS,
                                                  criteria=_CRIT)
            if p1 is not None:
                pb, st2, _ = cv2.calcOpticalFlowPyrLK(pyr, self.pyr, p1, None, winSize=_WIN,
                                                      maxLevel=_LEVELS, criteria=_CRIT)
                ok = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1)
                ok &= np.isfinite(p1.reshape(-1, 2)).all(axis=1)
                ok &= np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) <= KLT_FB_MAX
                i = 0
                for t in tids:
                    k = len(self.points[t])
                    m = ok[i:i + k]
                    old, new = p0[i:i + k].reshape(-1, 2)[m], p1[i:i + k].reshape(-1, 2)[m]
                    i += k
                    if len(new) < KLT_MIN_POINTS:
                        self.points[t] = None
                        continue
                    dx, dy = (float(v) for v in np.median(new - old, axis=0) / s)
                    b = self.boxes[t]
                    if abs(dx) > 0.5 * (b[2] - b[0]) or abs(dy) > 0.5 * (b[3] - b[1]):
                        self.points[t] = None  # skok o pol ramki: blad przeplywu, nie ruch
                        continue
                    self.boxes[t] = [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]
                    self.points[t] = new.reshape(-1, 1, 2).astype(np.float32)
                    self.valid[t] = True
            else:
                for t in tids:
                    self.points[t] = None
        for t, p in self.points.items():
            if p is None or len(p) < KLT_MIN_POINTS:
                self.points[t] = _features(gray, [v * s for v in self.boxes[t]])
        self.gray, self.pyr = gray, pyr
        return {t: list(b) for t, b in self.boxes.items()}

    def update(self, boxes: dict[int, list[float]]) -> None:
        """Ramki dopasowane w biezacej klatce: zapamietuje je i bierze nowe cechy z ich wnetrza."""
        if self.gray is None:
            return
        s = self.scale
        for t, b in boxes.items():
            b = [float(v) for v in b]
            self.boxes[t] = b
            self.points[t] = _features(self.gray, [v * s for v in b])
            self.valid.setdefault(t, False)

    def step(self, frame: np.ndarray, tracks: dict[int, list[float]]) -> dict[int, list[float]]:
        """predict + update w jednym kroku (bez wygladzania): zwraca predykcje sprzed update."""
        preds = self.predict(frame)
        self.update(tracks)
        return preds

    def forget(self, tid: int) -> None:
        self.boxes.pop(tid, None)
        self.points.pop(tid, None)
        self.valid.pop(tid, None)

    def inherit(self, old: int, new: int) -> None:
        if old in self.boxes:
            self.boxes[new] = self.boxes.pop(old)
            self.points[new] = self.points.pop(old, None)
            self.valid[new] = self.valid.pop(old, False)
