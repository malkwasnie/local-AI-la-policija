"""Zestawienie wariantow z wynikow scripts/pomiar_filmow.py.

Uzycie:
  python scripts/zestawienie_wariantow.py <katalog> --segmenty <segmenty.csv> [--filmy]
      [--kolejnosc wariant1,wariant2,...] [--zapisz <katalog>]

<katalog> ma podkatalogi wariantow, w kazdym wyniki.csv oraz <film>.json (albo alarmy.csv).
Alarmy sa liczone od nowa z pol emergency_active w JSON-ach wedlug podanego segmenty.csv
(kolumny: film,typ,start_s,koniec_s; typ = sluzby albo negatyw), wiec etykiety mozna poprawiac
bez powtarzania pomiaru. Opoznienie alarmu = liczba klatek od poczatku segmentu sluzby
do pierwszej klatki z alarmem w tym segmencie.

--filmy      dopisuje tabele film x wariant (klatki z alarmem w segmencie sluzby / opoznienie)
--kolejnosc  wybiera warianty i ustala ich kolejnosc w tabelach (nazwy podkatalogow po przecinku)
--zapisz     kopiuje do podanego katalogu wyniki.csv i zapisuje alarmy.csv (film, ciag 0/1 na klatke),
             z ktorych to zestawienie da sie odtworzyc bez plikow JSON
Wynik: tabele Markdown na stdout.
"""
import argparse
import csv
import json
import shutil
import statistics
from pathlib import Path


def wczytaj_segmenty(plik):
    segmenty = {}
    with open(plik, encoding="utf-8", newline="") as f:
        for w in csv.DictReader(f):
            segmenty.setdefault(w["film"], []).append((w["typ"], float(w["start_s"]), float(w["koniec_s"])))
    return segmenty


def wczytaj_alarmy(katalog):
    """Zwraca {film: [0/1 na klatke]} z plikow JSON albo z alarmy.csv."""
    alarmy = {}
    plik = katalog / "alarmy.csv"
    if plik.exists():
        with open(plik, encoding="utf-8", newline="") as f:
            for w in csv.DictReader(f):
                alarmy[w["film"]] = [int(z) for z in w["alarmy"]]
    for j in katalog.glob("*.json"):
        with open(j, encoding="utf-8") as f:
            alarmy[j.stem] = [1 if klatka.get("emergency_active") else 0 for klatka in json.load(f)]
    return alarmy


def wczytaj(katalog):
    warianty = {}
    for plik in sorted(Path(katalog).glob("*/wyniki.csv")):
        with open(plik, encoding="utf-8", newline="") as f:
            wiersze = [w for w in csv.DictReader(f)]
        if wiersze:
            warianty[plik.parent.name] = (wiersze, wczytaj_alarmy(plik.parent))
    return warianty


def policz_film(alarmy, fps, segmenty_filmu):
    """Zwraca (klatki_sluzby, alarm_sluzby, opoznienie albo None, klatki_negatyw, alarm_negatyw)."""
    ks = as_ = kn = an = 0
    opoznienie = None
    for typ, start_s, koniec_s in segmenty_filmu:
        a, b = int(round(start_s * fps)), min(len(alarmy), int(round(koniec_s * fps)))
        wycinek = alarmy[a:b]
        if typ == "sluzby":
            ks += len(wycinek)
            as_ += sum(wycinek)
            if opoznienie is None and 1 in wycinek:
                opoznienie = wycinek.index(1)
        elif typ == "negatyw":
            kn += len(wycinek)
            an += sum(wycinek)
    return ks, as_, opoznienie, kn, an


def podsumuj(wiersze, alarmy, segmenty):
    filmy = {}
    for w in wiersze:
        film = w["film"]
        if film in alarmy and film in segmenty:
            filmy[film] = policz_film(alarmy[film], float(w["fps_filmu"]), segmenty[film])
    sluzby = {f: v for f, v in filmy.items() if v[0] > 0}
    negatyw = {f: v for f, v in filmy.items() if v[3] > 0}
    opoznienia = [v[2] for v in sluzby.values() if v[2] is not None]
    fps = [float(w["fps_przetwarzania"]) for w in wiersze if w["fps_przetwarzania"]]
    infer = [float(w["infer_ms_srednia"]) for w in wiersze if w.get("infer_ms_srednia")]
    klatki = sum(int(float(w["klatki"])) for w in wiersze if w["fps_przetwarzania"])
    czas = sum(float(w["klatki"]) / float(w["fps_przetwarzania"]) for w in wiersze if w["fps_przetwarzania"])
    return dict(
        filmy=filmy,
        bledy=sum(1 for w in wiersze if w.get("blad")),
        alarm_sluzby=sum(v[1] for v in sluzby.values()),
        klatki_sluzby=sum(v[0] for v in sluzby.values()),
        filmy_z_alarmem=f"{len(opoznienia)}/{len(sluzby)}",
        mediana_opoznienia=statistics.median(opoznienia) if opoznienia else None,
        do_15_klatek=sum(1 for o in opoznienia if o <= 15),
        alarm_negatyw=sum(v[4] for v in negatyw.values()),
        klatki_negatyw=sum(v[3] for v in negatyw.values()),
        filmy_negatyw_z_alarmem=f"{sum(1 for v in negatyw.values() if v[4])}/{len(negatyw)}",
        fps_lacznie=klatki / czas if czas else None,
        fps_min=min(fps) if fps else None,
        infer_ms=statistics.mean(infer) if infer else None,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("katalog")
    ap.add_argument("--segmenty", required=True)
    ap.add_argument("--filmy", action="store_true")
    ap.add_argument("--kolejnosc")
    ap.add_argument("--zapisz")
    args = ap.parse_args()

    segmenty = wczytaj_segmenty(args.segmenty)
    warianty = wczytaj(args.katalog)
    if not warianty:
        raise SystemExit(f"Brak plikow */wyniki.csv w {args.katalog}")
    if args.kolejnosc:
        nazwy = [n.strip() for n in args.kolejnosc.split(",") if n.strip()]
        brak = [n for n in nazwy if n not in warianty]
        if brak:
            raise SystemExit(f"Brak wariantow: {', '.join(brak)}; dostepne: {', '.join(warianty)}")
        warianty = {n: warianty[n] for n in nazwy}
    wyniki = {n: podsumuj(w, a, segmenty) for n, (w, a) in warianty.items()}

    print("| Wariant | Klatki z alarmem w segmentach `sluzby` | Filmy z alarmem | Mediana opóźnienia alarmu (klatki) "
          "| Alarm w ciągu 15 klatek (0,5 s) | Klatki z alarmem w segmentach `negatyw` | Filmy `negatyw` z alarmem "
          "| FPS łącznie / najwolniejszy film | ms na klatkę z detekcją |")
    print("|---|---|---|---|---|---|---|---|---|")
    for nazwa, p in wyniki.items():
        mediana = "-" if p["mediana_opoznienia"] is None else f"{p['mediana_opoznienia']:g}"
        infer = "-" if p["infer_ms"] is None else f"{p['infer_ms']:.1f}"
        blad = f" (błędy: {p['bledy']})" if p["bledy"] else ""
        print(f"| `{nazwa}`{blad} | {p['alarm_sluzby']} / {p['klatki_sluzby']} | {p['filmy_z_alarmem']} | {mediana} "
              f"| {p['do_15_klatek']} | {p['alarm_negatyw']} / {p['klatki_negatyw']} | {p['filmy_negatyw_z_alarmem']} "
              f"| {p['fps_lacznie']:.1f} / {p['fps_min']:.1f} | {infer} |")

    if args.filmy:
        nazwy = list(wyniki)
        filmy = sorted({f for p in wyniki.values() for f in p["filmy"]})
        print("\nKomórka: klatki z alarmem w `sluzby` / opóźnienie alarmu w klatkach; po średniku klatki z alarmem w `negatyw`.\n")
        print("| Film | " + " | ".join(f"`{n}`" for n in nazwy) + " |")
        print("|---|" + "---|" * len(nazwy))
        for film in filmy:
            komorki = []
            for n in nazwy:
                v = wyniki[n]["filmy"].get(film)
                if v is None:
                    komorki.append("-")
                    continue
                czesci = []
                if v[0]:
                    czesci.append(f"{v[1]} / {'brak' if v[2] is None else v[2]}")
                if v[3]:
                    czesci.append(f"neg. {v[4]}")
                komorki.append("; ".join(czesci))
            print(f"| {film} | " + " | ".join(komorki) + " |")

    if args.zapisz:
        for nazwa, (wiersze, alarmy) in warianty.items():
            cel = Path(args.zapisz) / nazwa
            cel.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(args.katalog) / nazwa / "wyniki.csv", cel / "wyniki.csv")
            with open(cel / "alarmy.csv", "w", encoding="utf-8", newline="") as f:
                zapis = csv.writer(f)
                zapis.writerow(["film", "alarmy"])
                for film in sorted(alarmy):
                    zapis.writerow([film, "".join(str(z) for z in alarmy[film])])


if __name__ == "__main__":
    main()
