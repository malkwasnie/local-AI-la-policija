# Jeden czy dwa modele (MIN-40)

## Cel

Rozstrzygnąć, czy pipeline ma używać jednego modelu YOLO (4 klasy: policja, straż, pogotowie, lightbar) czy dwóch (pojazdy + lightbar). Pomiar: FPS, czas na klatkę i liczba wykryć na tych samych klatkach. Skrypt `scripts/jeden_czy_dwa.py` działa na CPU, GPU i NPU przez OpenVINO.

## Warianty

| Wariant | Model(e) | Co działa na klatce |
|---|---|---|
| `jeden` | `yolo26n-512px-40ep` (512 px, klasy: policja, straż, pogotowie, lightbar) | jedno przejście na całej klatce |
| `dwa-pelne` | `pojazdy-legion-n640-20261201` (640 px, 5 klas) + `lightbar-legion-n640-20261201` (640 px, 2 klasy) | pojazdy na całej klatce, potem lightbar na całej klatce; z `--para A:B` oba przejścia równolegle na dwóch urządzeniach |
| `dwa-wycinki` | jak wyżej | pojazdy na całej klatce; lightbar tylko na wycinkach ramek klas 0-3 z pewnością >= 0,4; wycinek = ramka z każdym wymiarem większym o 15% (po 7,5% na stronę), przycięta do kadru, letterbox do 640; brak służb = brak drugiego przejścia; z `--para A:B` wycinki idą asynchronicznie na urządzenie B |

Wszystkie modele mają `end2end: false`, wyjście `[1, 4+nc, N]` (512 px: `[1,8,5376]`, pojazdy: `[1,9,8400]`, lightbar: `[1,6,8400]`). Pre/postprocessing (letterbox 114, NMS osobno dla klasy przez `cv2.dnn.NMSBoxes`, próg 0,25, IoU 0,45) skopiowany z `predict` w `intel_pipeline.py` i uogólniony na rozmiar i liczbę klas.

Liczone przy progach: służby = klasy 0-2 (`jeden`) lub 0-3 (`pojazdy`) z pewnością >= 0,4; światła włączone = klasa `lightbar` (`jeden`) albo `swiatla_wlaczone` (lightbar) z pewnością >= 0,5 (jak w `models/porownanie.md`); liczba ramek = ramki z pewnością >= 0,5. Rozgrzewka: 10 klatek, nieliczone. FPS = klatki / czas pętli (dekodowanie + inferencja + postprocessing), bez zapisu wideo. Kolumna „ms/kl.” to przetwarzanie bez dekodowania.

## Uruchomienie

Intel (CPU, GPU, NPU, para GPU:NPU):

```
uv run python scripts/jeden_czy_dwa.py --wideo film1.mp4 film2.mp4 \
    --urzadzenia CPU,GPU,NPU --para GPU:NPU --klatki 300 \
    --wyjscie docs/jeden-czy-dwa-modele-intel.csv
```

Mac (CPU): `uv run python scripts/jeden_czy_dwa.py --wideo a.mp4 b.mp4 --urzadzenia CPU`. Skrypt wypisuje `ov.Core().available_devices` i pomija niedostępne urządzenia. Tabela markdown idzie na stdout, CSV do `--wyjscie` (domyślnie `docs/jeden-czy-dwa-modele.csv`). Testy bez modeli: `uv run pytest tests/test_jeden_czy_dwa.py -q`.

## Dane z `models/porownanie.md` (PyTorch, M1 CPU, zbiór testowy 233 zdjęcia)

| Model | Służby AP50 | Lightbar AP50 / R | Fałszywe „służby” na 200 zwykłych autach | Filmy: klatki ze służbami / z lightbarem | ms/kl. |
|---|---|---|---|---|---|
| `yolo26n-512px-40ep` | 0,994 | 0,675 / 0,42 | 27/200 (14%) | 60% / 20% | 62 |
| `pojazdy-legion-n640` | 0,998 | nie dotyczy | 20/200 (10%) | 65% / nie dotyczy | 77 |
| `lightbar-legion-n640` | nie dotyczy | 0,737 / 0,22 | nie dotyczy | nie dotyczy / 13% | 86 |

## Wyniki: MacBook Air M1, CPU (nie Intel)

Zastrzeżenia:

- Wideo `15s.mp4`, `6s.mp4`, `1.mp4` pochodzą z `local-AI-la-policija/wyniki/`; to mogą być filmy z narysowanymi adnotacjami (ramki, napisy), co zmienia to, co widzą modele. Liczby wykryć nie mówią o trafności, bo filmy nie mają oznaczeń.
- Podczas pomiaru na Macu (8 GB RAM) równolegle działały procesy innych sesji (load average ok. 25). Czasy są zawyżone i niepowtarzalne; poniżej dwa przebiegi.
- Liczba mierzonych klatek: 259 (15s), 269 (6s) i 300 (1); 15s i 6s mają mniej klatek niż limit 300 plus rozgrzewka.

Przebieg 2 (`docs/jeden-czy-dwa-modele.csv`, progi jak wyżej, duże obciążenie Maca):

| wideo | wariant | klatki | ms/kl. śr. | p50 | p95 | FPS | lightbar/kl. | kl. służby | kl. światła wł. | ramek/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| 15s | jeden | 259 | 115,3 | 89,2 | 244,9 | 8,4 | 0 | 250 | 256 | 5,68 |
| 15s | dwa-pelne | 259 | 186,3 | 160,0 | 369,3 | 5,3 | 1,00 | 259 | 68 | 1,43 |
| 15s | dwa-wycinki | 259 | 169,3 | 152,9 | 280,8 | 5,9 | 1,19 | 259 | 8 | 1,20 |
| 6s | jeden | 269 | 58,3 | 49,0 | 104,6 | 17,0 | 0 | 246 | 184 | 1,70 |
| 6s | dwa-pelne | 269 | 508,5 | 354,3 | 1279,7 | 1,9 | 1,00 | 143 | 7 | 0,80 |
| 6s | dwa-wycinki | 269 | 681,0 | 512,3 | 1568,2 | 1,5 | 0,70 | 143 | 1 | 0,77 |
| 1 | jeden | 300 | 259,6 | 207,9 | 614,2 | 3,7 | 0 | 294 | 128 | 1,70 |
| 1 | dwa-pelne | 300 | 607,6 | 432,1 | 1525,3 | 1,6 | 1,00 | 58 | 0 | 0,36 |
| 1 | dwa-wycinki | 300 | 385,1 | 302,7 | 1023,8 | 2,5 | 0,21 | 58 | 0 | 0,34 |

Przebieg 1 (mniejsze obciążenie Maca; liczby wykryć przy progu 0,25 dla świateł, więc nieporównywalne z przebiegiem 2, FPS porównywalny):

| wideo | jeden FPS (ms/kl.) | dwa-pelne FPS (ms/kl.) | dwa-wycinki FPS (ms/kl.) | lightbar/kl. w dwa-wycinki |
|---|---|---|---|---|
| 15s | 8,2 (119,7) | 5,8 (171,5) | 4,6 (215,2) | 1,19 |
| 6s | 20,4 (48,5) | 4,3 (232,7) | 5,5 (178,9) | 0,70 |
| 1 | 22,7 (43,2) | 3,6 (276,5) | 6,9 (142,2) | 0,21 |

Obserwacje (oba przebiegi):

- `jeden` jest najszybszy na wszystkich trzech filmach, 1,4-9 razy szybciej niż `dwa-pelne`.
- `dwa-wycinki` jest szybszy od `dwa-pelne` w 4 z 6 porównań (6s i 1 w przebiegu 1, 15s i 1 w przebiegu 2) i wolniejszy w 15s (przebieg 1) oraz 6s (przebieg 2). Zysk zależy od liczby służb w kadrze.
- Liczba wywołań lightbar na klatkę w `dwa-wycinki`: 1,19 (15s), 0,70 (6s), 0,21 (1). Na 15s przeciętnie więcej niż jedno wywołanie na klatkę, więc wycinki mogą kosztować więcej niż jedno przejście na całej klatce.
- `jeden` zgłasza światła włączone w 43-99% klatek (próg 0,5: 256/259, 184/269, 128/300), `lightbar` na wycinkach w 0-3% klatek. Różnica jest zbyt duża, żeby wynikać z samej architektury; na filmach bez oznaczeń nie wiadomo, który ma rację (zob. fałszywe alarmy w `models/porownanie.md`).
- `p95` jest 2-4 razy większy od p50, czyli rozrzut wynika głównie z obciążenia Maca.

## Wyniki: Intel (CPU, GPU, NPU)

Do uzupełnienia po uruchomieniu na laptopie z Intelem.

| wideo | wariant | urządzenie | ms/kl. śr. | p50 | p95 | FPS | lightbar/kl. | kl. służby | kl. światła wl. |
|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | |

## Reguła decyzji

Zostają dwa modele (`pojazdy` + `lightbar`), chyba że model 7-klasowy (jeden detektor ze wszystkimi klasami służb i `swiatla_wlaczone`) spełni jednocześnie:

1. AP50 lightbar >= 0,737 (wynik `lightbar-legion-n640`),
2. fałszywe „służby” na zwykłych autach <= 10% (wynik `pojazdy-legion-n640`),
3. FPS wyższy niż wariant `dwa-wycinki` na tym samym urządzeniu.

Obecny `yolo26n-512px-40ep` nie spełnia warunków 1 i 2 (AP50 lightbar 0,675, fałszywe służby 14%). Szybkość `jeden` (tabele wyżej) nie wystarcza do zmiany decyzji.
