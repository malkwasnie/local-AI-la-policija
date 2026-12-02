"""Pomiar: jeden model YOLO (4 klasy) czy dwa (pojazdy + lightbar). MIN-40.

Warianty:
  jeden       yolo26n 512 na calej klatce
  dwa-pelne   pojazdy 640 na calej klatce, potem lightbar 640 na calej klatce
  dwa-wycinki pojazdy 640 na calej klatce, lightbar 640 tylko na wycinkach
              ramek sluzb (klasy 0-3, conf >= 0.4, ramka powiekszona o 15%)

Letterbox i dekodowanie wyjscia [1, 4+nc, N] + NMS (cv2.dnn.NMSBoxes) jak
w intel_pipeline.py (predict), uogolnione na dowolny rozmiar i liczbe klas.

Uruchomienie:
  uv run python scripts/jeden_czy_dwa.py --wideo a.mp4 b.mp4 \
      --urzadzenia CPU,GPU,NPU --para GPU:NPU
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELE = {
    "jeden": ROOT / "models/yolo26n-512px-40ep_openvino_model/yolo26n-512px-40ep.xml",
    "pojazdy": ROOT / "models/pojazdy-legion-n640-20261201_openvino_model/best.xml",
    "lightbar": ROOT / "models/lightbar-legion-n640-20261201_openvino_model/best.xml",
}
ROZMIAR = {"jeden": 512, "pojazdy": 640, "lightbar": 640}
KLASY_SLUZB = (0, 1, 2)  # jeden: policja, straz, pogotowie (3 = lightbar)
KLASY_SLUZB_POJAZDY = (0, 1, 2, 3)  # pojazdy: klasy 0-3 to sluzby, 4 = zwykly
PROG_SLUZB = 0.4
PROG_LICZENIA = 0.5  # prog dla swiatel wlaczonych i liczby ramek (jak w models/porownanie.md)
MARGINES = 0.15
WARMUP = 10
POLE_CSV = [
    "wideo", "wariant", "urzadzenie", "klatki", "dekodowanie_ms_klatka",
    "przetwarzanie_ms_srednia", "przetwarzanie_ms_p50", "przetwarzanie_ms_p95",
    "fps", "lightbar_wywolan_na_klatke", "klatki_ze_sluzbami",
    "klatki_ze_swiatlami_wlaczonymi", "ramek_na_klatke",
]


# --- pre/post-processing (bez modeli, testowane w tests/test_jeden_czy_dwa.py) ---

def letterbox(img: np.ndarray, rozmiar: int):
    """Skaluje z zachowaniem proporcji i dopelnia szarym (114). Zwraca (obraz, ratio, pad_x, pad_y)."""
    h, w = img.shape[:2]
    ratio = min(rozmiar / h, rozmiar / w)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = (rozmiar - rw) // 2, (rozmiar - rh) // 2
    out = np.full((rozmiar, rozmiar, 3), 114, np.uint8)
    out[y:y + rh, x:x + rw] = cv2.resize(img, (rw, rh))
    return out, ratio, x, y


def do_tensora(img_bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img_bgr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255


def dekoduj(wyjscie: np.ndarray, ratio: float, pad_x: int, pad_y: int,
            szer: int, wys: int, prog: float = 0.25, iou: float = 0.45):
    """Wyjscie [1, 4+nc, N] (cx, cy, w, h + wyniki klas) -> [(klasa, wynik, [x1,y1,x2,y2])]
    we wspolrzednych obrazu sprzed letterboxa. NMS osobno dla kazdej klasy."""
    rows = np.asarray(wyjscie)[0].T
    wyniki = rows[:, 4:]
    best = wyniki.max(axis=1)
    klasa = wyniki.argmax(axis=1)
    out = []
    for c in np.unique(klasa[best > prog]):
        keep = (klasa == c) & (best > prog)
        boxes = rows[keep, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        sc = best[keep]
        idx = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), sc.tolist(), prog, iou)).flatten()
        for i in idx:
            a, b, bw, bh = boxes[i]
            xy = np.array([a - pad_x, b - pad_y, a + bw - pad_x, b + bh - pad_y]) / ratio
            xy = xy.clip(0, [szer, wys, szer, wys])
            out.append((int(c), float(sc[i]), [float(v) for v in xy]))
    return out


def rozszerz_ramke(box, szer: int, wys: int, margines: float = MARGINES):
    """Kazdy wymiar ramki rosnie o `margines` (np. 0,15 => x1,15), po polowie na kazda strone;
    wynik przyciety do kadru. Zwraca calkowite [x1,y1,x2,y2]."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margines / 2, (y2 - y1) * margines / 2
    return [
        int(max(0, np.floor(x1 - dx))), int(max(0, np.floor(y1 - dy))),
        int(min(szer, np.ceil(x2 + dx))), int(min(wys, np.ceil(y2 + dy))),
    ]


def ramki_wycinka_na_klatke(dets, x_off: int, y_off: int):
    """Przesuwa ramki wykryte w wycinku do wspolrzednych klatki."""
    return [(c, s, [b[0] + x_off, b[1] + y_off, b[2] + x_off, b[3] + y_off]) for c, s, b in dets]


# --- detektor OpenVINO ---

class Detektor:
    def __init__(self, core, nazwa: str, urzadzenie: str):
        self.rozmiar = ROZMIAR[nazwa]
        self.skompilowany = core.compile_model(
            str(MODELE[nazwa]), urzadzenie, {"PERFORMANCE_HINT": "LATENCY"})
        self.req = self.skompilowany.create_infer_request()
        self.kolejka = None

    def przygotuj(self, img):
        lb, ratio, px, py = letterbox(img, self.rozmiar)
        return do_tensora(lb), (ratio, px, py)

    def wykryj(self, img, prog=0.25):
        h, w = img.shape[:2]
        tensor, (ratio, px, py) = self.przygotuj(img)
        out = self.req.infer({0: tensor})[self.skompilowany.output(0)]
        return dekoduj(out, ratio, px, py, w, h, prog)

    def start_async(self, img):
        """Zaczyna inferencje na wlasnym zadaniu; wynik odbiera `koniec_async`."""
        tensor, meta = self.przygotuj(img)
        req = self.skompilowany.create_infer_request()
        req.start_async({0: tensor})
        return req, meta, img.shape[:2]

    def koniec_async(self, uchwyt, prog=0.25):
        req, (ratio, px, py), (h, w) = uchwyt
        req.wait()
        return dekoduj(req.get_output_tensor(0).data, ratio, px, py, w, h, prog)


# --- warianty; kazdy zwraca (ramki, wywolania_lightbar) ---

def wariant_jeden(m, img):
    return m["jeden"].wykryj(img), 0


def wariant_dwa_pelne(m, img, para: bool):
    if para:
        uch = m["lightbar"].start_async(img)
        poj = m["pojazdy"].wykryj(img)
        lb = m["lightbar"].koniec_async(uch)
    else:
        poj = m["pojazdy"].wykryj(img)
        lb = m["lightbar"].wykryj(img)
    return poj, lb, 1


def wariant_dwa_wycinki(m, img, para: bool):
    h, w = img.shape[:2]
    poj = m["pojazdy"].wykryj(img)
    sluzby = [d for d in poj if d[0] in KLASY_SLUZB_POJAZDY and d[1] >= PROG_SLUZB]
    wycinki = []
    for _, _, b in sluzby:
        x1, y1, x2, y2 = rozszerz_ramke(b, w, h)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            wycinki.append((x1, y1, img[y1:y2, x1:x2]))
    lb = []
    if para:
        uchwyty = [(x, y, m["lightbar"].start_async(c)) for x, y, c in wycinki]
        for x, y, u in uchwyty:
            lb += ramki_wycinka_na_klatke(m["lightbar"].koniec_async(u), x, y)
    else:
        for x, y, c in wycinki:
            lb += ramki_wycinka_na_klatke(m["lightbar"].wykryj(c), x, y)
    return poj, lb, len(wycinki)


def policz(wariant, ramki, ramki2):
    """(jest_sluzba, sa_swiatla_wlaczone, liczba_ramek); swiatla i ramki przy progu PROG_LICZENIA."""
    mocne = lambda r: [d for d in r if d[1] >= PROG_LICZENIA]
    if wariant == "jeden":
        sl = any(c in KLASY_SLUZB and s >= PROG_SLUZB for c, s, _ in ramki)
        sw = any(c == 3 for c, s, _ in mocne(ramki))
        return sl, sw, len(mocne(ramki))
    sl = any(c in KLASY_SLUZB_POJAZDY and s >= PROG_SLUZB for c, s, _ in ramki)
    sw = any(c == 0 for c, s, _ in mocne(ramki2))
    return sl, sw, len(mocne(ramki)) + len(mocne(ramki2))


def uruchom(wideo: Path, wariant: str, m, para: bool, limit: int):
    cap = cv2.VideoCapture(str(wideo))
    t_dek, t_prz = [], []
    wywolan = sl_kl = sw_kl = ramek = 0
    n = 0
    t_calosc = None
    while n < limit + WARMUP:
        t0 = time.perf_counter()
        ok, img = cap.read()
        t1 = time.perf_counter()
        if not ok:
            break
        if wariant == "jeden":
            r1, w = wariant_jeden(m, img)
            r2 = []
        elif wariant == "dwa-pelne":
            r1, r2, w = wariant_dwa_pelne(m, img, para)
        else:
            r1, r2, w = wariant_dwa_wycinki(m, img, para)
        t2 = time.perf_counter()
        n += 1
        if n == WARMUP:
            t_calosc = t2  # liczymy od klatki po rozgrzewce
            continue
        if n < WARMUP:
            continue
        t_dek.append((t1 - t0) * 1000)
        t_prz.append((t2 - t1) * 1000)
        wywolan += w
        sl, sw, nr = policz(wariant, r1, r2)
        sl_kl += sl
        sw_kl += sw
        ramek += nr
    t_koniec = time.perf_counter()
    cap.release()
    k = len(t_prz)
    if k == 0:
        return None
    return {
        "klatki": k,
        "dekodowanie_ms_klatka": round(float(np.mean(t_dek)), 2),
        "przetwarzanie_ms_srednia": round(float(np.mean(t_prz)), 1),
        "przetwarzanie_ms_p50": round(float(np.percentile(t_prz, 50)), 1),
        "przetwarzanie_ms_p95": round(float(np.percentile(t_prz, 95)), 1),
        "fps": round(k / (t_koniec - t_calosc), 1),
        "lightbar_wywolan_na_klatke": round(wywolan / k, 2),
        "klatki_ze_sluzbami": sl_kl,
        "klatki_ze_swiatlami_wlaczonymi": sw_kl,
        "ramek_na_klatke": round(ramek / k, 2),
    }


def tabela_md(wiersze):
    kol = ["wideo", "wariant", "urzadzenie", "klatki", "dekodowanie_ms_klatka",
           "przetwarzanie_ms_srednia", "przetwarzanie_ms_p50", "przetwarzanie_ms_p95", "fps",
           "lightbar_wywolan_na_klatke", "klatki_ze_sluzbami",
           "klatki_ze_swiatlami_wlaczonymi", "ramek_na_klatke"]
    naglowek = ["wideo", "wariant", "urzadzenie", "klatki", "dekod. ms", "ms/kl. sr.", "p50", "p95",
                "FPS", "lightbar/kl.", "kl. sluzby", "kl. swiatla wl.", "ramek/kl."]
    out = ["| " + " | ".join(naglowek) + " |", "|" + "---|" * len(kol)]
    for r in wiersze:
        out.append("| " + " | ".join(str(r[k]) for k in kol) + " |")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description="Jeden czy dwa modele YOLO: pomiar FPS i wykryc.")
    p.add_argument("--wideo", nargs="+", required=True, type=Path, help="jeden lub wiecej plikow MP4")
    p.add_argument("--urzadzenia", default="CPU", help="np. CPU,GPU,NPU (niedostepne sa pomijane)")
    p.add_argument("--klatki", type=int, default=300, help="limit klatek na wideo (bez rozgrzewki)")
    p.add_argument("--para", default=None, metavar="A:B",
                   help="dwa urzadzenia, np. GPU:NPU: pojazdy na A, lightbar na B (asynchronicznie)")
    p.add_argument("--wyjscie", type=Path, default=Path("docs/jeden-czy-dwa-modele.csv"))
    a = p.parse_args(argv)

    import openvino as ov
    core = ov.Core()
    dostepne = core.available_devices
    print(f"Dostepne urzadzenia OpenVINO: {dostepne}", file=sys.stderr)

    konfiguracje = []  # (etykieta, urz_jeden/pojazdy, urz_lightbar, para)
    for d in [x.strip() for x in a.urzadzenia.split(",") if x.strip()]:
        if d not in dostepne:
            print(f"Pomijam {d}: niedostepne.", file=sys.stderr)
            continue
        konfiguracje.append((d, d, d, False))
    if a.para:
        da, db = a.para.split(":")
        brak = [d for d in (da, db) if d not in dostepne]
        if brak:
            print(f"Pomijam pare {a.para}: niedostepne {brak}.", file=sys.stderr)
        else:
            konfiguracje.append((a.para, da, db, True))
    if not konfiguracje:
        sys.exit("Brak dostepnych urzadzen do pomiaru.")

    for w in a.wideo:
        if not w.exists():
            sys.exit(f"Nie ma pliku: {w}")

    wiersze = []
    for etykieta, d1, d2, para in konfiguracje:
        print(f"Kompiluje modele na {etykieta}...", file=sys.stderr)
        m = {"jeden": Detektor(core, "jeden", d1),
             "pojazdy": Detektor(core, "pojazdy", d1),
             "lightbar": Detektor(core, "lightbar", d2)}
        for wideo in a.wideo:
            for wariant in ("jeden", "dwa-pelne", "dwa-wycinki"):
                if wariant == "jeden" and para:
                    continue  # jeden model nie uzywa pary
                w = uruchom(wideo, wariant, m, para, a.klatki)
                if w is None:
                    print(f"Pusty film: {wideo}", file=sys.stderr)
                    continue
                w.update(wideo=wideo.name, wariant=wariant, urzadzenie=etykieta)
                wiersze.append(w)
                print(f"  {wideo.name} {wariant} {etykieta}: {w['fps']} FPS", file=sys.stderr)

    a.wyjscie.parent.mkdir(parents=True, exist_ok=True)
    with open(a.wyjscie, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=POLE_CSV)
        wr.writeheader()
        wr.writerows(wiersze)
    print(tabela_md(wiersze))
    print(f"\nZapisano: {a.wyjscie}", file=sys.stderr)


if __name__ == "__main__":
    main()
