"""Wykresy do README, sekcja o polaczeniu z galezia wersja-z-rana-v2.

Uzycie (z katalogu repo):
  python scripts/wykresy_polaczenia.py

Czyta docs/pomiar-intel/<wariant>/{wyniki.csv,alarmy.csv}, segmenty-zespol.csv i klasy-torow.csv.
Zapisuje docs/wykres-warianty-wersja-z-rana.png i docs/wykres-zmiany-klasy.png.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from zestawienie_wariantow import podsumuj, wczytaj, wczytaj_segmenty  # noqa: E402

DANE = REPO / "docs/pomiar-intel"
NIEBIESKI, POMARANCZ = "#257de0", "#f47230"  # paleta sprawdzona na rozroznialnosc (dwie serie)
TEKST, TEKST2, SIATKA = "#191919", "#666666", "#e3e3e3"
NASZA, RANA = "test-jakub-pipeline-v2-1280", "wersja-z-rana-v2"
WARIANTY = [
    ("n640-zoom-NPU", "OpenVINO + zoom", NASZA),
    ("dlstreamer-n640-NPU", "DL Streamer", NASZA),
    ("rana-v2-openvino-NPU", "OpenVINO", RANA),
    ("rana-v2-dls-NPU", "DL Streamer\n(po poprawce pustej linii)", RANA),
]
KOLOR = {NASZA: NIEBIESKI, RANA: POMARANCZ}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEKST,
                     "axes.labelcolor": TEKST2, "xtick.color": TEKST2, "ytick.color": TEKST})


def os_pozioma(ax):
    for bok in ("top", "right", "left"):
        ax.spines[bok].set_visible(False)
    ax.spines["bottom"].set_color(SIATKA)
    ax.xaxis.grid(True, color=SIATKA, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def warianty():
    segmenty = wczytaj_segmenty(DANE / "segmenty-zespol.csv")
    dane = wczytaj(DANE)
    wyniki = [(opis, galaz, podsumuj(*dane[nazwa], segmenty)) for nazwa, opis, galaz in WARIANTY]
    panele = [
        ("Klatki z alarmem w segmentach „sluzby”\n(z 4312; więcej to lepiej)", "alarm_sluzby", "{:.0f}"),
        ("Klatki z alarmem w segmentach „negatyw”\n(z 1273; mniej to lepiej)", "alarm_negatyw", "{:.0f}"),
        ("FPS łącznie, 24 filmy na NPU\n(więcej to lepiej)", "fps_lacznie", "{:.1f}"),
    ]
    fig, osie = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    y = list(range(len(wyniki)))[::-1]
    for ax, (tytul, pole, fmt) in zip(osie, panele):
        wartosci = [w[pole] for _, _, w in wyniki]
        ax.barh(y, wartosci, height=.56, color=[KOLOR[g] for _, g, _ in wyniki])
        for yi, v in zip(y, wartosci):
            ax.text(v + max(wartosci) * .015, yi, fmt.format(v).replace(".", ","), va="center", color=TEKST)
        ax.set_xlim(0, max(wartosci) * 1.16)
        ax.set_title(tytul, fontsize=10, loc="left", color=TEKST)
        ax.set_yticks(y, [opis for opis, _, _ in wyniki])
        os_pozioma(ax)
    uchwyty = [plt.Rectangle((0, 0), 1, 1, color=KOLOR[g]) for g in (NASZA, RANA)]
    fig.legend(uchwyty, [f"gałąź {NASZA}", f"gałąź {RANA} (commit 503fceb)"], loc="upper left",
               bbox_to_anchor=(.01, 1.0), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(REPO / "docs/wykres-warianty-wersja-z-rana.png", dpi=150, facecolor="white")
    plt.close(fig)


def zmiany_klasy():
    with open(DANE / "klasy-torow.csv", encoding="utf-8", newline="") as f:
        wiersze = list(csv.DictReader(f))
    przed = sum(int(w["zmiany_klasy_przed"]) for w in wiersze)
    po = sum(int(w["zmiany_klasy_po"]) for w in wiersze)
    wybrane = sorted((w for w in wiersze if int(w["zmiany_klasy_przed"]) or int(w["zmiany_klasy_po"])),
                     key=lambda w: int(w["zmiany_klasy_przed"]))
    fig, ax = plt.subplots(figsize=(8.5, .42 * len(wybrane) + 1.6))
    for i, w in enumerate(wybrane):
        for przes, pole, kolor in ((.2, "zmiany_klasy_przed", NIEBIESKI), (-.2, "zmiany_klasy_po", POMARANCZ)):
            v = int(w[pole])
            ax.barh(i + przes, v, height=.36, color=kolor)
            ax.text(v + .4, i + przes, str(v), va="center", color=TEKST, fontsize=9)
    ax.set_yticks(range(len(wybrane)), [w["film"] for w in wybrane])
    ax.set_xlabel("zmiany etykiety klasy na ścieżkach filmu")
    ax.set_title(f"Zmiany etykiety klasy pojazdu, 24 filmy: {przed} przed, {po} po głosowaniu\n"
                 "(pokazane filmy z co najmniej jedną zmianą)", fontsize=10, loc="left", color=TEKST)
    uchwyty = [plt.Rectangle((0, 0), 1, 1, color=k) for k in (NIEBIESKI, POMARANCZ)]
    ax.legend(uchwyty, ["przed: klasa z ostatniej detekcji", "po: głosowanie ważone pewnością"],
              loc="lower right", frameon=False)
    os_pozioma(ax)
    fig.tight_layout()
    fig.savefig(REPO / "docs/wykres-zmiany-klasy.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    warianty()
    zmiany_klasy()
    print("zapisano docs/wykres-warianty-wersja-z-rana.png i docs/wykres-zmiany-klasy.png")
