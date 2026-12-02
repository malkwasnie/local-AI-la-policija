"""Pomiar na liscie filmow: app.pipeline.process_video -> CSV + JSON (alarm, FPS, urzadzenie).

Przyklad:
  python scripts/pomiar_filmow.py --filmy /srv/filmy/filmy_flat --wyjscie /tmp/pomiar \
      --urzadzenie GPU --zapisz-wideo 7s 19s 4s

Kolumny: film, klatki, fps_filmu, pierwsza_klatka_alarmu (od 0, puste = brak), czas_alarmu_s,
proc_klatek_alarm, fps_przetwarzania (wynik process_video), urzadzenie, backend, modele.
--rownolegle N > 1 uruchamia N procesow naraz; wtedy FPS sie zanizaja i nie sa porownywalne.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

POLA = ["film", "klatki", "fps_filmu", "pierwsza_klatka_alarmu", "czas_alarmu_s",
        "proc_klatek_alarm", "fps_przetwarzania", "urzadzenie", "backend",
        "model_pojazdy", "model_lightbar", "blad"]


def zbierz_filmy(wejscia: list[str]) -> list[Path]:
    filmy: list[Path] = []
    for w in wejscia:
        p = Path(w)
        if p.is_dir():
            filmy += sorted(f for f in p.glob("*.mp4") if not f.name.startswith("."))
        elif p.is_file():
            filmy.append(p)
        else:
            raise SystemExit(f"Brak pliku lub katalogu: {w}")
    return filmy


def zmierz(args: tuple) -> dict:
    film, wyjscie, urzadzenie, pojazdy, lightbar, zapisz = args
    import cv2
    from app.pipeline import process_video

    film = Path(film)
    wyjscie = Path(wyjscie)
    wynik = {k: "" for k in POLA}
    wynik["film"] = film.stem
    cap = cv2.VideoCapture(str(film))
    fps_filmu = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    wynik["fps_filmu"] = round(fps_filmu, 3)
    tmp = None
    try:
        if film.stem in zapisz or film.name in zapisz:
            mp4 = wyjscie / "wideo" / f"{film.stem}_wynik.mp4"
            mp4.parent.mkdir(parents=True, exist_ok=True)
            js = wyjscie / "wideo" / f"{film.stem}_wynik.json"
        else:
            tmp = Path(tempfile.mkdtemp(prefix="pomiar_"))
            mp4, js = tmp / "w.mp4", tmp / "w.json"
        kw = {}
        if urzadzenie:
            kw["device"] = urzadzenie
        if pojazdy:
            kw["vehicle_model"] = pojazdy
        if lightbar:
            kw["lightbar_model"] = lightbar
        t0 = time.perf_counter()
        meta, avg_fps = process_video(str(film), str(mp4), str(js), **kw)
        czas = time.perf_counter() - t0
        info = dict(getattr(process_video, "last_run", {}) or {})
        n = len(meta)
        akt = [i for i, m in enumerate(meta) if m.get("emergency_active")]
        wynik["klatki"] = n
        if akt:
            wynik["pierwsza_klatka_alarmu"] = akt[0]
            wynik["czas_alarmu_s"] = round(akt[0] / fps_filmu, 2) if fps_filmu else ""
        wynik["proc_klatek_alarm"] = round(100 * len(akt) / n, 1) if n else 0.0
        wynik["fps_przetwarzania"] = round(avg_fps or (n / czas if czas else 0.0), 2)
        wynik["urzadzenie"] = info.get("device", urzadzenie or "AUTO")
        wynik["backend"] = info.get("backend", "")
        wynik["model_pojazdy"] = info.get("vehicle_model") or ""
        wynik["model_lightbar"] = info.get("lightbar_model") or ""
    except Exception as e:  # noqa: BLE001
        wynik["blad"] = f"{type(e).__name__}: {e}"
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"{wynik['film']}: klatki={wynik['klatki']} alarm_od={wynik['czas_alarmu_s']}s "
          f"alarm={wynik['proc_klatek_alarm']}% fps={wynik['fps_przetwarzania']} {wynik['blad']}",
          flush=True)
    return wynik


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filmy", nargs="+", required=True, help="katalog z *.mp4 albo lista plikow")
    ap.add_argument("--wyjscie", required=True, help="katalog na pomiar.csv, pomiar.json i wideo")
    ap.add_argument("--urzadzenie", choices=["CPU", "GPU", "NPU", "AUTO"], default=None,
                    help="domyslnie jak process_video (AUTO)")
    ap.add_argument("--modele", nargs=2, metavar=("POJAZDY", "LIGHTBAR"), default=None,
                    help="sciezki modeli pojazdow i lightbara; domyslnie jak w pipeline")
    ap.add_argument("--zapisz-wideo", nargs="*", default=[], metavar="FILM",
                    help="nazwy filmow (bez .mp4), dla ktorych zachowac MP4 wynikowe")
    ap.add_argument("--rownolegle", type=int, default=1, help="liczba procesow (domyslnie 1)")
    a = ap.parse_args()

    filmy = zbierz_filmy(a.filmy)
    wyj = Path(a.wyjscie)
    wyj.mkdir(parents=True, exist_ok=True)
    pojazdy, lightbar = a.modele if a.modele else (None, None)
    zadania = [(str(f), str(wyj), a.urzadzenie, pojazdy, lightbar, set(a.zapisz_wideo)) for f in filmy]
    if a.rownolegle > 1:
        print("UWAGA: --rownolegle > 1, FPS nie sa porownywalne z pomiarem sekwencyjnym.", flush=True)
        with ProcessPoolExecutor(a.rownolegle) as ex:
            wyniki = list(ex.map(zmierz, zadania))
    else:
        wyniki = [zmierz(z) for z in zadania]

    with open(wyj / "pomiar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, POLA)
        w.writeheader()
        w.writerows(wyniki)
    with open(wyj / "pomiar.json", "w", encoding="utf-8") as f:
        json.dump({"urzadzenie": a.urzadzenie or "AUTO", "rownolegle": a.rownolegle,
                   "modele": {"pojazdy": pojazdy, "lightbar": lightbar}, "filmy": wyniki},
                  f, indent=1, ensure_ascii=False)
    print(f"Zapisano {wyj / 'pomiar.csv'} i {wyj / 'pomiar.json'}")


if __name__ == "__main__":
    main()
