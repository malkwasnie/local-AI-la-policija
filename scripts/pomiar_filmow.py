"""Pomiar silnika intel_pipeline na liscie filmow -> wyniki.csv.

Przyklad:
  python scripts/pomiar_filmow.py --filmy dane/filmy --wyjscie /tmp/pomiar \
      --urzadzenie CPU --etykieta baza --bez-syreny

Modele i progi wybiera sie zmiennymi srodowiskowymi (VEHICLE_MODEL, LIGHTBAR_MODEL,
VEHICLE_CONF, PIPELINE_ZOOM, LIGHTBAR_MODE, ...), skrypt tylko je odczytuje z
intel_pipeline.LAST_RUN (jesli ten atrybut istnieje).
Jesli obok filmow lezy segmenty.csv (film,typ,start_s,koniec_s,...), dochodza kolumny
z liczba klatek w segmentach 'sluzby' / 'negatyw' i liczba z alarmem.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

POLA = ["wariant", "film", "klatki", "fps_filmu", "klatki_alarm", "proc_klatek_alarm",
        "pierwsza_klatka_alarmu", "czas_alarmu_s", "fps_przetwarzania",
        "infer_ms_srednia", "infer_ms_p95", "model_pojazdy", "model_lightbar",
        "wejscie_pojazdy_hw", "blad"]
POLA_SEG = ["klatki_sluzby", "alarm_w_sluzby", "klatki_negatyw", "alarm_w_negatyw"]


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


def wczytaj_segmenty(katalogi: set[Path]) -> dict[str, list[tuple[str, float, float]]]:
    seg: dict[str, list[tuple[str, float, float]]] = {}
    for kat in katalogi:
        plik = kat / "segmenty.csv"
        if not plik.is_file():
            continue
        with plik.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seg.setdefault(r["film"], []).append(
                    (r["typ"], float(r["start_s"]), float(r["koniec_s"])))
    return seg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filmy", nargs="+", required=True, help="katalog z *.mp4 albo lista plikow")
    ap.add_argument("--wyjscie", required=True, help="katalog na wyniki.csv, MP4 i JSON")
    ap.add_argument("--urzadzenie", choices=["CPU", "GPU", "NPU", "AUTO"], default="CPU")
    ap.add_argument("--etykieta", default="", help="nazwa wariantu (kolumna 'wariant')")
    ap.add_argument("--bez-syreny", action="store_true", help="detect_siren=False")
    a = ap.parse_args()

    import intel_pipeline

    filmy = zbierz_filmy(a.filmy)
    wyj = Path(a.wyjscie)
    wyj.mkdir(parents=True, exist_ok=True)
    seg = wczytaj_segmenty({f.parent for f in filmy})
    pola = POLA + (POLA_SEG if seg else [])
    wiersze = []
    for film in filmy:
        w = {k: "" for k in pola}
        w["wariant"], w["film"] = a.etykieta, film.stem
        if hasattr(intel_pipeline, "LAST_RUN"):
            intel_pipeline.LAST_RUN = {}
        try:
            t0 = time.perf_counter()
            meta, avg = intel_pipeline.process_video(
                str(film), str(wyj / f"{film.stem}.mp4"), str(wyj / f"{film.stem}.json"),
                device=a.urzadzenie, detect_siren=not a.bez_syreny)
            czas = time.perf_counter() - t0
            import cv2
            cap = cv2.VideoCapture(str(film))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            n = len(meta)
            akt = [i for i, m in enumerate(meta) if m.get("emergency_active")]
            w.update(klatki=n, fps_filmu=round(fps, 3), klatki_alarm=len(akt),
                     proc_klatek_alarm=round(100 * len(akt) / n, 2) if n else 0.0,
                     fps_przetwarzania=round(avg or n / czas, 2))
            if akt:
                w["pierwsza_klatka_alarmu"] = akt[0]
                w["czas_alarmu_s"] = round(akt[0] / fps, 2)
            lr = getattr(intel_pipeline, "LAST_RUN", None) or {}
            for k_out, k_in in (("infer_ms_srednia", "infer_ms_mean"), ("infer_ms_p95", "infer_ms_p95"),
                                ("model_pojazdy", "vehicle_model"), ("model_lightbar", "lightbar_model"),
                                ("wejscie_pojazdy_hw", "vehicle_input_hw")):
                v = lr.get(k_in, "")
                w[k_out] = round(v, 2) if isinstance(v, float) else v
            if seg:
                for typ, kk, ka in (("sluzby", "klatki_sluzby", "alarm_w_sluzby"),
                                    ("negatyw", "klatki_negatyw", "alarm_w_negatyw")):
                    zakresy = [(s, e) for t, s, e in seg.get(film.stem, []) if t == typ]
                    idx = [i for i in range(n) if any(s <= i / fps < e for s, e in zakresy)]
                    w[kk] = len(idx)
                    w[ka] = sum(1 for i in idx if meta[i].get("emergency_active"))
        except Exception as e:  # blad zapisany w CSV, pelny traceback na stderr
            import traceback
            traceback.print_exc()
            w["blad"] = f"{type(e).__name__}: {e}"
        print({k: v for k, v in w.items() if v != ""}, flush=True)
        wiersze.append(w)

    with (wyj / "wyniki.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, pola)
        wr.writeheader()
        wr.writerows(wiersze)
    print(f"Zapisano {wyj / 'wyniki.csv'}")
    if any(w["blad"] for w in wiersze):
        sys.exit(1)


if __name__ == "__main__":
    main()
