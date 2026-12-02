"""Diagnostyka etykiet klas i zrodla alarmu w silniku intel_pipeline na katalogu filmow.

Uzycie (z katalogu repo):
  python scripts/diagnostyka_klas.py --filmy /srv/filmy/filmy_flat --wyjscie klasy.json [--urzadzenie NPU]

Dla kazdego filmu zapisuje:
  detekcje      liczba detekcji pojazdow sluzb wg klasy modelu (przed sledzeniem),
  tory          liczba torow z co najmniej 3 detekcjami,
  tory_klasa    liczba torow wg klasy, ktora tor mial najczesciej,
  zmiany_klasy  ile razy etykieta toru zmienila sie miedzy kolejnymi detekcjami,
  alarm_belka   klatki z alarmem, w ktorych aktywny tor mial belke wykryta modelem,
  alarm_dach    klatki z alarmem tylko z gornych 25% ramki pojazdu (bez belki z modelu).
Skrypt podmienia intel_pipeline._annotate na czas pomiaru; wynik silnika sie nie zmienia.
"""
import argparse
import collections
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.getcwd())
import intel_pipeline as ip  # noqa: E402

DACH = [0.20, 0.0, 0.80, 0.25]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filmy", required=True)
    ap.add_argument("--wyjscie", required=True)
    ap.add_argument("--urzadzenie", default="NPU")
    a = ap.parse_args()

    oryginal = ip._annotate
    numer = itertools.count()
    stan = {}

    def podmiana(frame, boxes, tracks, t, klt_state, *reszta):
        for cls, _, _ in boxes or []:
            if cls in ip.EMERGENCY_CLASSES:
                stan["det"][ip.LABELS[cls]] += 1
        rekord = oryginal(frame, boxes, tracks, t, klt_state, *reszta)
        belka = False
        for s in tracks.values():
            if s.get("t") == t:
                stan["tory"].setdefault(s.setdefault("_uid", next(numer)), []).append(s["cls"])
            if t - s.get("t", -9) <= .35 and t <= s["until"] and s.get("relative") != DACH:
                belka = True
        if rekord["emergency_active"]:
            stan["alarm_belka" if belka else "alarm_dach"] += 1
        return rekord

    ip._annotate = podmiana
    wynik = {}
    with tempfile.TemporaryDirectory() as tmp:
        for film in sorted(Path(a.filmy).glob("*.mp4")):
            stan.clear()
            stan.update(det=collections.Counter(), tory={}, alarm_belka=0, alarm_dach=0)
            ip.process_video(str(film), f"{tmp}/o.mp4", f"{tmp}/o.json", a.urzadzenie,
                             detect_siren=False, backend="openvino")
            tory = [v for v in stan["tory"].values() if len(v) >= 3]
            klasy = collections.Counter(ip.LABELS[collections.Counter(v).most_common(1)[0][0]] for v in tory)
            wynik[film.stem] = dict(
                detekcje=dict(stan["det"]), tory=len(tory), tory_klasa=dict(klasy),
                zmiany_klasy=sum(sum(x != y for x, y in zip(v, v[1:])) for v in tory),
                alarm_belka=stan["alarm_belka"], alarm_dach=stan["alarm_dach"])
            print(film.stem, json.dumps(wynik[film.stem]), flush=True)
    Path(a.wyjscie).write_text(json.dumps(wynik, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
