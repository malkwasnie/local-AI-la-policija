#!/usr/bin/env python3
"""Diagnostyka detekcji na klatkach filmow: porownanie modeli YOLO (OpenVINO, surowe wyjscie [1,4+nc,N]).

Samodzielny: numpy, cv2, openvino. Przyklad:
  python scripts/diagnostyka_klatek.py --filmy dane/filmy \
    --modele A=models/.../best.xml B=... C=... --co-ile 10 --wyjscie /sciezka
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

PROG = 0.25
NMS_IOU = 0.55
PROGI_RAPORT = (0.25, 0.34, 0.44)
SLUZBY = (0, 1, 2)
ZWYKLY = 4
NAGLOWEK = ["model", "film", "klatka", "typ_segmentu", "klasa_top", "pewnosc_top", "wynik_sluzb",
            "wynik_zwykly", "x1", "y1", "x2", "y2", "wys_ramki_px", "wys_ramki_proc_kadru"]


def letterbox(img, H, W):
    h, w = img.shape[:2]
    r = min(H / h, W / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    dw, dh = (W - nw) / 2, (H - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(res, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if out.shape[:2] != (H, W):
        raise RuntimeError(f"letterbox daje {out.shape[:2]}, oczekiwano {(H, W)}")
    return out, r, left, top


def przygotuj(frame, H, W):
    lb, r, padx, pady = letterbox(frame, H, W)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), r, padx, pady


def dekoduj(out, r, padx, pady, fw, fh):
    rows = out[0].T  # [N, 4+nc]
    cls = rows[:, 4:]
    top = cls.argmax(1)
    conf = cls.max(1)
    m = conf >= PROG
    rows, cls, top, conf = rows[m], cls[m], top[m], conf[m]
    if len(rows) == 0:
        return []
    cx, cy, w, h = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    x1 = (cx - w / 2 - padx) / r
    y1 = (cy - h / 2 - pady) / r
    x2 = (cx + w / 2 - padx) / r
    y2 = (cy + h / 2 - pady) / r
    x1, x2 = np.clip(x1, 0, fw), np.clip(x2, 0, fw)
    y1, y2 = np.clip(y1, 0, fh), np.clip(y2, 0, fh)
    boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
    idx = cv2.dnn.NMSBoxes(boxes, conf.astype(float).tolist(), PROG, NMS_IOU)
    res = []
    for i in np.array(idx).reshape(-1):
        res.append(dict(klasa=int(top[i]), pewnosc=float(conf[i]),
                        sluzb=float(cls[i, list(SLUZBY)].max()), zwykly=float(cls[i, ZWYKLY]),
                        x1=float(x1[i]), y1=float(y1[i]), x2=float(x2[i]), y2=float(y2[i])))
    return res


def wczytaj_segmenty(katalog):
    seg = {}
    with open(Path(katalog) / "segmenty.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            seg.setdefault(r["film"], []).append((r["typ"], float(r["start_s"]), float(r["koniec_s"])))
    return seg


def typ_segmentu(seg, film, t):
    for typ, a, b in seg.get(film, []):
        if a <= t <= b:
            return typ
    return "poza"


def przelicz(args):
    """Podsumowanie z istniejacych CSV (bez inferencji)."""
    d = Path(args.wyjscie)
    with open(d / "ramki.csv", encoding="utf-8", newline="") as f:
        wiersze = [[r[0], r[1], int(r[2])] + r[3:] for r in list(csv.reader(f))[1:]]
    with open(d / "klatki.csv", encoding="utf-8", newline="") as f:
        klatki = [(m, fi, int(n), t) for m, fi, n, t in list(csv.reader(f))[1:]]
    with open(d / "czasy.csv", encoding="utf-8", newline="") as f:
        czasy = [(m, float(t)) for m, t in list(csv.reader(f))[1:]]
    modele = list(dict.fromkeys(m for m, *_ in klatki))
    md = podsumowanie(modele, klatki, wiersze, czasy)
    (d / "podsumowanie.md").write_text(md, encoding="utf-8")
    print(md)


def uruchom(args):
    seg = wczytaj_segmenty(args.filmy)
    core = ov.Core()
    modele = {}
    for spec in args.modele:
        nazwa, _, sciezka = spec.partition("=")
        if not sciezka:
            raise SystemExit(f"zly argument --modele: {spec}")
        comp = core.compile_model(sciezka, args.urzadzenie)
        _, _, H, W = [int(v) for v in comp.input(0).shape]
        modele[nazwa] = (comp, H, W)
        print(f"model {nazwa}: wejscie {H}x{W}, {sciezka}", file=sys.stderr)
    out_dir = Path(args.wyjscie)
    out_dir.mkdir(parents=True, exist_ok=True)
    pliki = sorted(Path(args.filmy).glob("*.mp4"))
    if args.tylko:
        pliki = [p for p in pliki if p.stem in args.tylko]
    if not pliki:
        raise SystemExit("brak filmow")
    wiersze, czasy, klatki = [], [], []  # klatki: (model, film, klatka, typ)
    for p in pliki:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise SystemExit(f"nie mozna otworzyc {p}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if n % args.co_ile == 0:
                fh, fw = fr.shape[:2]
                typ = typ_segmentu(seg, p.stem, n / fps)
                for nazwa, (comp, H, W) in modele.items():
                    x, r, px, py = przygotuj(fr, H, W)
                    t0 = time.perf_counter()
                    out = comp([x])[comp.output(0)]
                    dt = (time.perf_counter() - t0) * 1000
                    czasy.append((nazwa, dt))
                    klatki.append((nazwa, p.stem, n, typ))
                    for d in dekoduj(out, r, px, py, fw, fh):
                        wys = d["y2"] - d["y1"]
                        wiersze.append([nazwa, p.stem, n, typ, d["klasa"], f"{d['pewnosc']:.4f}",
                                        f"{d['sluzb']:.4f}", f"{d['zwykly']:.4f}", f"{d['x1']:.1f}", f"{d['y1']:.1f}",
                                        f"{d['x2']:.1f}", f"{d['y2']:.1f}", f"{wys:.1f}", f"{100 * wys / fh:.2f}"])
            n += 1
        cap.release()
        print(f"{p.name}: {n} klatek", file=sys.stderr, flush=True)
    with open(out_dir / "ramki.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(NAGLOWEK)
        w.writerows(wiersze)
    with open(out_dir / "klatki.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "film", "klatka", "typ_segmentu"])
        w.writerows(klatki)
    with open(out_dir / "czasy.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "czas_ms"])
        w.writerows([[m, f"{t:.2f}"] for m, t in czasy])
    md = podsumowanie(list(modele), klatki, wiersze, czasy)
    (out_dir / "podsumowanie.md").write_text(md, encoding="utf-8")
    print(md)


def pct(a, b):
    return f"{100 * a / b:.1f}% ({a}/{b})" if b else "brak klatek"


def statystyki(klatki, wiersze, model, film=None):
    """Zwraca slownik metryk dla modelu (i opcjonalnie filmu)."""
    kl = [(f, n, t) for m, f, n, t in klatki if m == model and (film is None or f == film)]
    rm = [r for r in wiersze if r[0] == model and (film is None or r[1] == film)]
    por = {}
    for r in rm:
        por.setdefault((r[1], r[2]), []).append(r)
    res = {}
    for typ in ("sluzby", "negatyw"):
        ks = [(f, n) for f, n, t in kl if t == typ]
        res[typ + "_n"] = len(ks)
        for th in PROGI_RAPORT:
            c = sum(1 for k in ks if any(int(r[4]) in SLUZBY and float(r[5]) >= th for r in por.get(k, [])))
            res[f"{typ}_{th}"] = c
    ks = [(f, n) for f, n, t in kl if t == "sluzby"]
    res["przegrywa"] = sum(1 for k in ks if any(int(r[4]) == ZWYKLY and float(r[6]) >= 0.25 for r in por.get(k, [])))
    wys = [float(r[13]) for r in rm if r[3] == "sluzby" and int(r[4]) in SLUZBY]
    res["wys"] = wys
    for typ in ("sluzby", "negatyw"):
        ks = [(f, n) for f, n, t in kl if t == typ]
        res[typ + "_zwykly"] = sum(1 for k in ks if any(int(r[4]) == ZWYKLY and float(r[5]) >= 0.44 for r in por.get(k, [])))
        res[typ + "_pusto"] = sum(1 for k in ks if not por.get(k))
    return res


def podsumowanie(modele, klatki, wiersze, czasy):
    L = ["# Diagnostyka klatek", ""]
    L.append(f"Progi: detekcja {PROG}, NMS IoU {NMS_IOU}. Klatki: co N-ta z kazdego filmu; typ segmentu z `segmenty.csv` (granice +-1-3 s).")
    L.append("Ramka sluzb = klasa top 0-2 (policja, straz_pozarna, pogotowie) z pewnoscia >= prog. "
             "Sluzba przegrywa = ramka z klasa top `zwykly`, ale wynik_sluzb (max z kolumn 0-2) >= 0,25.")
    L.append("")
    for m in modele:
        s = statystyki(klatki, wiersze, m)
        L += [f"## Model {m}", "", "### (a) segmenty `sluzby`", ""]
        L.append("| prog | klatki z ramka sluzb |\n|---|---|")
        for th in PROGI_RAPORT:
            L.append(f"| {th} | {pct(s[f'sluzby_{th}'], s['sluzby_n'])} |")
        L += ["", f"Sluzba przegrywa ze zwykłym (klatki): {pct(s['przegrywa'], s['sluzby_n'])}",
              f"Klatki z ramka klasy top `zwykly` o pewnosci >= 0,44 (w segmencie sluzby): {pct(s['sluzby_zwykly'], s['sluzby_n'])}",
              f"Klatki bez zadnej ramki >= 0,25: {pct(s['sluzby_pusto'], s['sluzby_n'])}"]
        if s["wys"]:
            L.append(f"Wysokosc ramek sluzb (% kadru, {len(s['wys'])} ramek): mediana {np.median(s['wys']):.1f}, "
                     f"10. percentyl {np.percentile(s['wys'], 10):.1f}")
        else:
            L.append("Wysokosc ramek sluzb: brak ramek")
        L += ["", "### (b) segmenty `negatyw` (falszywe sluzby)", "", "| prog | klatki z ramka sluzb |\n|---|---|"]
        for th in PROGI_RAPORT:
            L.append(f"| {th} | {pct(s[f'negatyw_{th}'], s['negatyw_n'])} |")
        L += ["", f"Klatki z ramka klasy top `zwykly` >= 0,44 (negatyw): {pct(s['negatyw_zwykly'], s['negatyw_n'])}"]
        L += ["", "### (c) rozbicie na filmy", "",
              "| film | sluzby 0,25 | sluzby 0,34 | sluzby 0,44 | przegrywa | zwykly>=0,44 w sluzby | negatyw 0,25 | negatyw 0,34 | negatyw 0,44 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for f in sorted({f for mm, f, n, t in klatki if mm == m}):
            q = statystyki(klatki, wiersze, m, f)

            def c(typ, th=None, key=None):
                k = key or f"{typ}_{th}"
                return f"{q[k]}/{q[typ + '_n']}" if q[typ + "_n"] else "-"
            L.append(f"| {f} | {c('sluzby', 0.25)} | {c('sluzby', 0.34)} | {c('sluzby', 0.44)} | "
                     f"{c('sluzby', key='przegrywa')} | {c('sluzby', key='sluzby_zwykly')} | {c('negatyw', 0.25)} | {c('negatyw', 0.34)} | {c('negatyw', 0.44)} |")
        t = [x for mm, x in czasy if mm == m]
        L += ["", "### (d) czas inferencji", "", f"srednia {np.mean(t):.1f} ms, mediana {np.median(t):.1f} ms ({len(t)} klatek)", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filmy")
    ap.add_argument("--modele", nargs="+", help="nazwa=sciezka_do_xml")
    ap.add_argument("--przelicz", action="store_true", help="tylko przelicz podsumowanie z CSV w --wyjscie")
    ap.add_argument("--co-ile", type=int, default=10, dest="co_ile")
    ap.add_argument("--wyjscie", required=True)
    ap.add_argument("--urzadzenie", default="CPU")
    ap.add_argument("--tylko", nargs="*", help="ogranicz do filmow (nazwy bez .mp4)")
    a = ap.parse_args()
    if a.przelicz:
        przelicz(a)
    else:
        if not a.filmy or not a.modele:
            ap.error("--filmy i --modele sa wymagane")
        uruchom(a)


if __name__ == "__main__":
    main()
