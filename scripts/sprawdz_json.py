"""Sprawdza pliki JSON z potoku pod wzgledem formatu wymaganego w zadaniu.

Uzycie:
  python scripts/sprawdz_json.py <plik.json albo katalog> [...]

Wymagany format (README, sekcja "Format wyjscia"): lista rekordow, jeden na klatke; rekord ma
dokladnie pola emergency_active (bool) i vehicles (lista). Pojazd ma confidence (0-1),
box_2d [x_min, y_min, x_max, y_max] w pikselach i opcjonalnie lightbar_box_2d w tym samym ukladzie.
Lista vehicles jest pusta wtedy i tylko wtedy, gdy emergency_active jest falszem.

Wynik: jedna linia na plik i podsumowanie. Kod wyjscia 1, gdy jest choc jedno odstepstwo.
"""
import json
import sys
from pathlib import Path

POLA_REKORDU = {"emergency_active", "vehicles"}
POLA_POJAZDU = {"confidence", "box_2d", "lightbar_box_2d"}


def ramka_ok(ramka):
    return (isinstance(ramka, list) and len(ramka) == 4 and all(type(v) is int for v in ramka)
            and 0 <= ramka[0] < ramka[2] and 0 <= ramka[1] < ramka[3])


def sprawdz(plik):
    """Zwraca (klatki, pojazdy, pojazdy z lightbar_box_2d, lista odstepstw)."""
    bledy = []
    with open(plik, encoding="utf-8") as f:
        dane = json.load(f)
    if not isinstance(dane, list):
        return 0, 0, 0, ["plik nie jest lista rekordow"]
    pojazdy = z_belka = 0
    for nr, rekord in enumerate(dane):
        if not isinstance(rekord, dict) or set(rekord) != POLA_REKORDU:
            bledy.append(f"klatka {nr}: pola rekordu inne niz {sorted(POLA_REKORDU)}")
            continue
        alarm, lista = rekord["emergency_active"], rekord["vehicles"]
        if type(alarm) is not bool or not isinstance(lista, list):
            bledy.append(f"klatka {nr}: zly typ emergency_active albo vehicles")
            continue
        if alarm != bool(lista):
            bledy.append(f"klatka {nr}: emergency_active={alarm}, a vehicles ma {len(lista)} pozycji")
        for pojazd in lista:
            pojazdy += 1
            if not isinstance(pojazd, dict) or not {"confidence", "box_2d"} <= set(pojazd) <= POLA_POJAZDU:
                bledy.append(f"klatka {nr}: pola pojazdu inne niz {sorted(POLA_POJAZDU)}")
                continue
            pewnosc = pojazd["confidence"]
            if type(pewnosc) not in (int, float) or not 0 <= pewnosc <= 1:
                bledy.append(f"klatka {nr}: confidence poza 0-1")
            if not ramka_ok(pojazd["box_2d"]):
                bledy.append(f"klatka {nr}: zla ramka box_2d {pojazd['box_2d']}")
            if "lightbar_box_2d" in pojazd:
                z_belka += 1
                if not ramka_ok(pojazd["lightbar_box_2d"]):
                    bledy.append(f"klatka {nr}: zla ramka lightbar_box_2d {pojazd['lightbar_box_2d']}")
    return len(dane), pojazdy, z_belka, bledy


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        raise SystemExit(__doc__)
    pliki = []
    for arg in sys.argv[1:]:
        sciezka = Path(arg)
        pliki += sorted(sciezka.glob("*.json")) if sciezka.is_dir() else [sciezka]
    if not pliki:
        raise SystemExit("Brak plikow JSON do sprawdzenia")
    suma = [0, 0, 0, 0]
    for plik in pliki:
        klatki, pojazdy, z_belka, bledy = sprawdz(plik)
        print(f"{plik}: klatki {klatki}, pojazdy {pojazdy}, z lightbar_box_2d {z_belka}, odstepstwa {len(bledy)}")
        for blad in bledy[:5]:
            print(f"  {blad}")
        for i, wartosc in enumerate((klatki, pojazdy, z_belka, len(bledy))):
            suma[i] += wartosc
    print(f"Razem: pliki {len(pliki)}, klatki {suma[0]}, pojazdy {suma[1]}, z lightbar_box_2d {suma[2]}, odstepstwa {suma[3]}")
    sys.exit(1 if suma[3] else 0)


if __name__ == "__main__":
    main()
