"""Pomiar wariantow detekcji belki: pelny process_video na filmach, jeden wiersz CSV na film.

Wariant ustawiaja zmienne srodowiskowe (LIGHTBAR_CROP, LIGHTBAR_CONF, LIGHTBAR_FALLBACK, ...,
INTEL_PIPELINE_BACKEND), ustawione przed uruchomieniem. Uruchomienie:

    LIGHTBAR_CROP=gora uv run python scripts/pomiar_belki.py WARIANT NPU /srv/filmy/filmy_flat [filmy...]

Wynik: wyniki/belki/WARIANT.csv i wyniki/belki/WARIANT/<film>.{mp4,json}.
Kolumny: klatki, fps_zegar (klatki / czas calego process_video), alarm (klatki z alarmem),
pierwszy (pierwsza klatka z alarmem), z_belka (klatki z lightbar_box_2d), belek (ramek belki),
belka_w_ramce (ramek belki, ktorych srodek lezy w ramce pojazdu), belka_bez_alarmu (klatki,
w ktorych track z detekcja belki swiatla_wlaczone nie ma alarmu).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app.decision as decision  # noqa: E402
from app.pipeline import process_video  # noqa: E402

# Licznik klatek "belka bez alarmu": detekcja belki swiatla_wlaczone na tracku bez alarmu.
_step = decision.Decider.step
LB_NO_ALARM = [0]


def _counting_step(self, *a, **kw):
    out = _step(self, *a, **kw)
    LB_NO_ALARM[0] += self.lightbar_without_alarm
    return out


decision.Decider.step = _counting_step


def stats(jury: list[dict]) -> dict:
    al = [i for i, r in enumerate(jury) if r["emergency_active"]]
    z_belka = belek = w_ramce = 0
    for r in jury:
        vs = [v for v in r["vehicles"] if "lightbar_box_2d" in v]
        z_belka += bool(vs)
        for v in vs:
            belek += 1
            lb, b = v["lightbar_box_2d"], v["box_2d"]
            cx, cy = (lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2
            w_ramce += b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
    return {"alarm": len(al), "pierwszy": al[0] if al else "", "z_belka": z_belka,
            "belek": belek, "belka_w_ramce": w_ramce}


def main() -> None:
    wariant, dev, src = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    filmy = sys.argv[4:] or sorted(p.name for p in src.glob("*.mp4") if not p.name.startswith("._"))
    out = Path("wyniki/belki") / wariant
    out.mkdir(parents=True, exist_ok=True)
    backend = os.environ.get("POMIAR_BACKEND", "auto")
    rows = []
    for f in filmy:
        stem = Path(f).stem
        LB_NO_ALARM[0] = 0
        t0 = time.perf_counter()
        _, fps = process_video(str(src / f), str(out / f"{stem}.mp4"), str(out / f"{stem}.json"), dev,
                               backend=backend)
        wall = time.perf_counter() - t0
        jury = json.loads((out / f"{stem}.json").read_text())
        row = {"wariant": wariant, "film": f, "urz": dev, "klatki": len(jury),
               "fps_zegar": round(len(jury) / wall, 1), **stats(jury),
               "belka_bez_alarmu": LB_NO_ALARM[0]}
        rows.append(row)
        print(row, flush=True)
    with open(Path("wyniki/belki") / f"{wariant}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
