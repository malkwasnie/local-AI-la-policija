# local-AI-la-policija

Lokalny system wykrywania pojazdów uprzywilejowanych (policja, straż pożarna, pogotowie) w filmach MP4. Działa bez chmury na OpenVINO (YOLO11 + YOLO26n), projekt hackathonowy BCM 2026. Silnik czyta film, rysuje ramki, zapisuje MP4 z adnotacjami oraz JSON z decyzją `emergency_active` dla każdej klatki.

Gałąź `test-jakub-pipeline-v2-1280` wychodzi z `test-jakub-pipeline-v2` (commit `8828b83`). Model 1280 px pochodzi z gałęzi `model-yolo11-pojazdy-1280px` (commit `9ce7d9dd`). Silnik OpenVINO czyta modele i progi ze zmiennych środowiskowych (tabela poniżej; refaktor w commicie `0b186d6`).

## Jak działa silnik

Plik `intel_pipeline.py`, funkcja `process_video`. Kroki dla każdej klatki:

1. Dekodowanie klatki z MP4 (OpenCV). Klatki są kodowane do wynikowego MP4 przez FFmpeg z `imageio-ffmpeg` (libx264, preset `ultrafast`), dźwięk jest kopiowany z oryginału jako AAC.
2. Detekcja pojazdów co 2. klatkę (klatki o parzystym numerze). Model pojazdów daje klasy `policja`, `straz_pozarna`, `pogotowie`; klasy `inne_sluzby` i `zwykly` są odrzucane. Wynik przechodzi przez NMS (IoU 0,55). Przy wejściu modelu węższym niż 1024 px (`PIPELINE_ZOOM=auto`) silnik robi drugie przejście na wycinku 10–90% szerokości i 15–80% wysokości kadru, z niższym progiem (`VEHICLE_CONF_ZOOM`). Wyniki obu przejść łączy NMS (IoU 0,50).
3. Śledzenie KLT (Lucas–Kanade) między detekcjami. Dla każdego pojazdu silnik wybiera do 40 punktów charakterystycznych i przesuwa ramkę o medianę przesunięcia punktów. Nowa detekcja z IoU co najmniej 0,25 względem przewidzianej ramki jest uśredniana z przewidywaniem (0,65 detekcja, 0,35 przewidywanie). Ścieżka bez nowej detekcji żyje 0,35 s (rysowana tylko, gdy przepływ jest poprawny) i jest usuwana po 0,65 s. Ramki większe niż 60% kadru są pomijane.
4. ROI belki. Model belki działa na tym samym widoku co pojazdy (`LIGHTBAR_MODE=kadr`, tylko gdy w widoku jest pojazd służb) albo na wycinkach maksymalnie 3 pojazdów (`wycinki`). Gdy model belki (`LIGHTBAR_MODEL`, klasy `swiatla_wlaczone`, `swiatla_wylaczone`) znajdzie belkę w górnych 65% ramki pojazdu, silnik zapamiętuje jej położenie względem ramki pojazdu. Bez detekcji belki ROI to górne 25% ramki pojazdu (od 20% do 80% szerokości).
5. Analiza migania w HSV na ROI belki. ROI jest próbkowane do około 32x64 px. Piksele czerwone (odcień do 10 lub od 170) i niebieskie (95–135) o nasyceniu powyżej progu liczą się jako światło; biały odblask (nasycenie poniżej 85, jasność powyżej 235) jest wykluczany. Próg nasycenia wynosi `140 - 100 * czułość`. ROI dzieli się na lewą i prawą połowę, a poziom jasności to średnia z górnych 5% pikseli każdej połowy. Z historii 1,8 s silnik liczy amplitudę (percentyl 90 minus percentyl 15) i narastania sygnału. Próg amplitudy wynosi `55 - 40 * czułość`, a poziom górny musi być co najmniej 80. Okres między narastaniami musi mieścić się w 0,10–1,1 s.
6. Decyzja. Pojazd jest aktywny, gdy w ostatnich 0,75 s od powtórzonego narastania wykryto miganie. `emergency_active` jest prawdą, gdy aktywny jest co najmniej jeden pojazd. Aktywny pojazd ma czerwoną ramkę, nieaktywny zieloną.
7. Wyjście: MP4 z ramkami i napisem FPS oraz JSON (format niżej).

Pomiar i pamięć podręczna:

- `process_video` dopisuje `infer_ms` do rekordów w pamięci dla klatek z detekcją (czas `predict`, bez dekodowania, audio i kodowania).
- Po zakończeniu `process_video` ustawia słownik `intel_pipeline.LAST_RUN`: ścieżki modeli, rozmiary wejść, stan zoomu, tryb belki, liczba klatek i klatek z detekcją, FPS całego potoku, średni i p95 czas inferencji.
- OpenVINO zapisuje skompilowane modele w `.cache/openvino` (`CACHE_DIR`), więc kolejne uruchomienia na NPU i iGPU nie kompilują ich od nowa.
- Regresja: w konfiguracji domyślnej JSON jest bajt w bajt identyczny przed i po refaktorze, sprawdzone na 2 klipach (389 i 429 klatek, CPU).

Analiza syreny (`siren_audio.py`) działa osobno na ścieżce audio, raz na sekundę:

- Dźwięk jest dekodowany do mono 8 kHz.
- Dla każdej sekundy liczone są cechy: widmo 32 pasm z okien 256 próbek (przesunięcie 128), z nich średnia, odchylenie standardowe i średnia zmiana między oknami.
- Wektor cech jest porównywany z próbkami z `models/siren_reference.npz`. Syrena jest wykryta, gdy co najmniej 6 z 7 najbliższych próbek ma etykietę syreny.
- Sekundy krótsze niż 0,5 s albo ze szczytem poniżej 0,003 są uznawane za bez syreny.
- Wynik rysuje napis `SYRENA` na klatce i trafia do rekordu w pamięci jako `siren_active`. Nie wpływa na `emergency_active` i nie trafia do pliku JSON.

## Uruchomienie

```bash
./start-app.sh
```

Skrypt tworzy `.venv`, instaluje `requirements.txt` i uruchamia Streamlit na `127.0.0.1` (konfiguracja motywu w `.streamlit/config.toml`). W interfejsie wybierz plik MP4 (wgranie albo ścieżka lokalna), urządzenie (`AUTO`, `NPU`, `GPU`, `CPU`) i kliknij **Analizuj film**. Film z ramkami i JSON można odtworzyć lub pobrać ze strony. Plik nie jest wysyłany do chmury.

Wymagania: Python 3.11 lub nowszy, `venv`, pakiety z `requirements.txt`. Skrypt wymaga też systemowego `ffmpeg` (sprawdza `command -v ffmpeg`, komunikat podaje `sudo apt install ffmpeg`), choć kod używa FFmpeg z `imageio-ffmpeg`.

Wybór modelu zmienną środowiskową, przykład z eksportem 736x1280:

```bash
VEHICLE_MODEL=models/pojazdy-1280px-736x1280-fp16_openvino_model \
VEHICLE_CONF=0.44 PIPELINE_ZOOM=0 \
./start-app.sh
```

Backend Intel DL Streamer: `INTEL_PIPELINE_BACKEND=dlstreamer` uruchamia `start-dlstreamer.sh` na modelu `models/yolo26n-512px-40ep_openvino_model` (4 klasy, próg 0,25). Zmienne `VEHICLE_MODEL` i `LIGHTBAR_MODEL` nie dotyczą tego backendu. Domyślny model w `start-dlstreamer.sh` (`model-demo_openvino_model/`) nie leży w repo, więc skrypt trzeba wywołać z jawną ścieżką do `.xml`.

## Jak przetestować

Zestawy testowe:

- Zestaw z repo `dane-wideo-sluzby`: 12 klipów w `dane/filmy/` (poza git) z etykietami segmentów `sluzby` / `negatyw` w `dane/filmy/segmenty.csv` (granice segmentów ±1–3 s). Lista plików: `docs/diagnostyka/podsumowanie.md`.
- Filmy zespołu na laptopie Intel: 24 filmy w `/srv/filmy/filmy_flat`. `1.mp4` i `2.mp4` są bez służb, `18s.mp4` jest nieokreślony, w pozostałych służba jest od początku.

Pomiar silnika na filmach (zapisuje `wyniki.csv`, MP4 i JSON do katalogu wyjściowego; gdy obok filmów leży `segmenty.csv`, dolicza klatki z alarmem w segmentach `sluzby` i `negatyw`; model i progi wybierają zmienne środowiskowe):

```bash
VEHICLE_MODEL=models/pojazdy-legion-n640-736x1280-fp16_openvino_model PIPELINE_ZOOM=0 \
python scripts/pomiar_filmow.py --filmy dane/filmy --wyjscie /tmp/pomiar \
  --urzadzenie CPU --etykieta legion-736x1280 --bez-syreny
```

| Argument | Znaczenie |
|---|---|
| `--filmy` | katalog z `*.mp4` albo lista plików |
| `--wyjscie` | katalog na `wyniki.csv`, MP4 i JSON |
| `--urzadzenie` | `CPU`, `GPU`, `NPU` albo `AUTO` |
| `--etykieta` | nazwa wariantu w kolumnie `wariant` |
| `--bez-syreny` | pomija analizę syreny (`detect_siren=False`) |

Diagnostyka modeli na klatkach (surowe wyjście modeli, bez zoomu i śledzenia; co N-ta klatka; zapisuje `ramki.csv`, `klatki.csv`, `czasy.csv` i `podsumowanie.md`). Skrypt wymaga `numpy`, `cv2` i `openvino` (środowisko z `requirements.txt`):

```bash
python scripts/diagnostyka_klatek.py --filmy dane/filmy \
  --modele A=models/pojazdy-legion-n640-20261201_openvino_model/best.xml \
           B=models/pojazdy-1280px/best_openvino_model/best.xml \
           C=models/pojazdy-1280px-736x1280-fp16_openvino_model/yolo11-pojazdy-1280px.xml \
  --co-ile 10 --wyjscie /tmp/diagnostyka
```

| Argument | Znaczenie |
|---|---|
| `--filmy` | katalog z filmami i `segmenty.csv` |
| `--modele` | lista `nazwa=ścieżka_do_xml` |
| `--co-ile` | analizowana jest co N-ta klatka (domyślnie 10) |
| `--wyjscie` | katalog wyników (wymagany) |
| `--urzadzenie` | domyślnie `CPU` |
| `--tylko` | ogranicza do wskazanych filmów (nazwy bez `.mp4`) |
| `--przelicz` | tylko przelicza `podsumowanie.md` z CSV w `--wyjscie` |

Przed wpięciem każdego nowego modelu do potoku uruchom oba skrypty na filmach. mAP na własnym zbiorze walidacyjnym nie wykrywa modelu, który na filmach nie rozpoznaje służb (patrz Wyniki).

## Format wyjścia

Plik JSON to lista rekordów, jeden na klatkę wejściową, w kolejności klatek:

```json
[
  {
    "emergency_active": true,
    "vehicles": [
      {
        "confidence": 0.81,
        "box_2d": [412, 230, 655, 398],
        "lightbar_box_2d": [452, 230, 612, 272]
      }
    ]
  }
]
```

| Pole | Typ | Znaczenie |
|---|---|---|
| `emergency_active` | bool | co najmniej jeden pojazd ma aktywne miganie belki w tej klatce |
| `vehicles` | lista | tylko pojazdy z aktywną belką; pusta, gdy `emergency_active` jest fałszem |
| `vehicles[].confidence` | float | pewność detekcji pojazdu |
| `vehicles[].box_2d` | `[x1, y1, x2, y2]` | ramka pojazdu w pikselach klatki |
| `vehicles[].lightbar_box_2d` | `[x1, y1, x2, y2]` | ROI belki w pikselach klatki (detekcja albo oszacowanie, patrz ograniczenia) |

Wartości w przykładzie są ilustracją formatu, nie wynikiem pomiaru. Pola `strobe_energy`, `siren_active` i `infer_ms` są w rekordach w pamięci (`process_video` zwraca je w liście `records`), ale nie trafiają do pliku.

## Modele w `models/`

Dane z plików `metadata.yaml`. Wszystkie eksporty: format OpenVINO, kształt statyczny, `batch: 1`, bez NMS w grafie (`nms` puste, `end2end: false`). Precyzja wynika z pola `quantize` (16 = FP16, brak = FP32).

| Katalog | Architektura | Wejście | Precyzja | Klasy | Pochodzenie | Użycie |
|---|---|---|---|---|---|---|
| `pojazdy-legion-n640-20261201_openvino_model` | YOLO11n | 640x640 | FP16 | `policja, straz_pozarna, pogotowie, inne_sluzby, zwykly` | trening na Legionie, eksport 2026-12-01 | domyślny `VEHICLE_MODEL` |
| `lightbar-legion-n640-20261201_openvino_model` | YOLO11n | 640x640 | FP16 | `swiatla_wlaczone, swiatla_wylaczone` | trening na Legionie, eksport 2026-12-01 | domyślny `LIGHTBAR_MODEL` |
| `pojazdy/best_openvino_model` | YOLO11n | 640x640 | FP32 | jak wyżej (5 klas) | douczanie YOLO11, eksport 2026-12-01 | niewpięty domyślnie |
| `lightbar/best_openvino_model` | YOLO11n | 640x640 | FP32 | 2 klasy belki | douczanie YOLO11, eksport 2026-12-01 | niewpięty domyślnie |
| `pojazdy-1280px/best_openvino_model` | YOLO11n | 1280x1280 | FP32 | 5 klas pojazdów | gałąź `model-yolo11-pojazdy-1280px`, eksport 2026-12-02 | porównanie na filmach; odrzucony jako domyślny (Wyniki) |
| `pojazdy-1280px-736x1280-fp16_openvino_model` | YOLO11n | 736x1280 | FP16 | 5 klas pojazdów | wagi `yolo11-pojazdy-1280px.pt` (1280 px, wagi douczone) | porównanie na filmach; odrzucony jako domyślny (Wyniki) |
| `pojazdy-legion-n640-736x1280-fp16_openvino_model` | YOLO11n | 736x1280 | FP16 | 5 klas pojazdów | wagi Legiona `pojazdy-legion-n640-20261201.pt` bez treningu, eksport `yolo export format=openvino imgsz=736,1280 quantize=16` (ultralytics 8.4.224) | kandydat na `VEHICLE_MODEL` (Legion 736x1280) |
| `yolo26n-512px-40ep_openvino_model` | YOLO26n | 512x512 | FP32 | `policja, straz_pozarna, pogotowie, lightbar` | trening 40 epok | backend DL Streamer |

W dalszym tekście: „Legion n640” to model domyślny, „1280 px (wagi douczone)” to eksporty z `pojazdy-1280px`, „Legion 736x1280” to eksport wag Legiona bez treningu.

Inne pliki: `models/yolo26n-512px-40ep.pt` (wagi YOLO26n), `models/pojazdy-1280px/yolo11-pojazdy-1280px.pt` (wagi modelu 1280), `models/siren_reference.npz` (próbki referencyjne syreny), `models/plots/` (wykresy treningu YOLO26n).

Silnik czyta rozmiar wejścia z modelu (`compiled.input(0).shape`) i sprawdza kolejność klas w `metadata.yaml`: pierwsze trzy muszą być `policja, straz_pozarna, pogotowie`.

Kontrakt eksportu modelu dla silnika: OpenVINO, kształt statyczny, bez NMS w grafie, wyjście `[1, 4+nc, N]`, `metadata.yaml` obok pliku `.xml`. Katalog modelu ma zawierać dokładnie jeden `.xml`.

## Zmienne środowiskowe

| Zmienna | Domyślnie | Znaczenie |
|---|---|---|
| `VEHICLE_MODEL` | `models/pojazdy-legion-n640-20261201_openvino_model` | katalog z jednym `.xml` modelu pojazdów albo ścieżka do `.xml` |
| `LIGHTBAR_MODEL` | `models/lightbar-legion-n640-20261201_openvino_model` | to samo dla modelu belki |
| `VEHICLE_CONF` | 0.44 | próg pewności pojazdów na pełnym kadrze |
| `VEHICLE_CONF_ZOOM` | 0.34 | próg pojazdów w przejściu „zoom” |
| `LIGHTBAR_CONF` | 0.20 | próg belki |
| `PIPELINE_ZOOM` | `auto` | drugie przejście na wycinku 10–90% szerokości i 15–80% wysokości kadru; `auto` włącza je, gdy wejście modelu pojazdów jest węższe niż 1024 px; `1` / `0` wymusza |
| `LIGHTBAR_MODE` | `kadr` | `kadr`: belka szukana na tym samym widoku co pojazdy; `wycinki`: belka szukana na wycinkach maksymalnie 3 pojazdów służb (ramka powiększona o 15%) |
| `INTEL_PIPELINE_BACKEND` | `auto` | `dlstreamer` wymusza Intel DL Streamer (zostaje na modelu YOLO26n 512, 4 klasy); `openvino` wymusza OpenVINO |

## Wyniki

Wniosek: model 1280 px (wagi douczone, gałąź `model-yolo11-pojazdy-1280px`) nie nadaje się na domyślny. Klasy służb mają na filmach wynik bliski zera, a te same pojazdy dostają klasę `zwykly`. mAP z README tego modelu (0,920) tego nie pokazuje, bo jest liczony na innym zbiorze niż filmy. Przyczyna po stronie treningu lub zbioru nie została zbadana (nieustalone). Eksport i mapowanie współrzędnych są poprawne: eksporty B i C są zgodne, a ramki leżą na pojazdach.

### Walidacja modelu 1280 px (własny zbiór modelu)

Źródło: `models/pojazdy-1280px/README.md` i `wyniki-testu.json`. Douczanie z wag z Legiona, rozdzielczość 1280, batch 8, cache na dysku.

| Metryka | 640 px | 1280 px | Zmiana |
|---|---|---|---|
| mAP50 | 0.922 | 0.920 | -0.002 |
| mAP50-95 | 0.748 | 0.668 | -0.080 |

| Klasa | mAP50 (1280 px) |
|---|---|
| policja | 0.910 |
| straz_pozarna | 0.941 |
| pogotowie | 0.928 |
| zwykly | 0.903 |

Klasa `inne_sluzby` nie występuje w zbiorze walidacyjnym. Wniosek z README modelu: wyższa rozdzielczość nie poprawiła ogólnego mAP, a mAP50-95 spadł o 0,08. Ewentualna przewaga na małych i odległych obiektach wymaga osobnej ewaluacji z filtrowaniem po rozmiarze obiektu, bo ogólny mAP tego nie mierzy.

![Krzywe treningu modelu 1280 px](models/pojazdy-1280px/results.png)

Dla porównania, model YOLO26n 512 px (`models/README.md`): mAP50 0.886, mAP50-95 0.668, precyzja 0.900, recall 0.860; klasa `lightbar` mAP50 0.668.

### Diagnostyka na klatkach, zestaw `dane-wideo-sluzby`

Zestaw A: 12 klipów z repo `dane-wideo-sluzby` (nagrania z USA i Wielkiej Brytanii), co 10. klatka: 251 klatek w segmentach `sluzby`, 451 w `negatyw`. Skrypt `scripts/diagnostyka_klatek.py`, surowe wyjście modeli, próg detekcji 0,25, NMS IoU 0,55. Pełne dane z rozbiciem na filmy: [docs/diagnostyka/podsumowanie.md](docs/diagnostyka/podsumowanie.md).

Modele: A = Legion n640 (640x640), B = 1280 px kwadrat FP32, C = 1280 px 736x1280 FP16 (wagi douczone). Ramka służb = klasa top 0–2 z pewnością co najmniej równą progowi.

| Miara | A: Legion n640 | B: 1280x1280 FP32 | C: 1280 px 736x1280 FP16 |
|---|---|---|---|
| `sluzby`: klatki z ramką służb, próg 0,25 | 38,2% (96/251) | 1,2% (3/251) | 1,2% (3/251) |
| `sluzby`: klatki z ramką służb, próg 0,34 | 34,3% (86/251) | 1,2% (3/251) | 0,4% (1/251) |
| `sluzby`: klatki z ramką służb, próg 0,44 | 30,3% (76/251) | 0,8% (2/251) | 0,0% (0/251) |
| `sluzby`: klatki z ramką `zwykly` co najmniej 0,44 | 2,4% (6/251) | 72,1% (181/251) | 72,5% (182/251) |
| `sluzby`: klatki bez ramki co najmniej 0,25 | 59,0% (148/251) | 23,5% (59/251) | 20,7% (52/251) |
| `negatyw`: fałszywe służby, próg 0,25 | 14,0% (63/451) | 0,4% (2/451) | 0,4% (2/451) |
| `negatyw`: fałszywe służby, próg 0,34 | 10,4% (47/451) | 0,4% (2/451) | 0,4% (2/451) |
| `negatyw`: fałszywe służby, próg 0,44 | 8,2% (37/451) | 0,4% (2/451) | 0,4% (2/451) |
| `negatyw`: klatki z ramką `zwykly` co najmniej 0,44 | 15,1% (68/451) | 63,4% (286/451) | 63,4% (286/451) |
| Średni czas inferencji, MacBook Air M1 CPU (orientacyjny, przy obciążeniu) | 90,3 ms | 287,2 ms | 176,0 ms |

- Ze 141 ramek służb modelu A (co najmniej 0,44) model C w tym samym miejscu (IoU co najmniej 0,5) daje `zwykly` 133 razy, brak ramki 7 razy i służbę 1 raz.
- Model C prawie nie zgłasza służb w ogóle, więc niski odsetek fałszywych służb w `negatyw` nie jest zaletą.
- Zgodność eksportów B i C: 95,2% ramek co najmniej 0,44 ma odpowiednik o IoU co najmniej 0,9 i tej samej klasie (244 klatki).
- Część „fałszywych” służb modelu A w `negatyw` to granica etykiety segmentu (±1–3 s): na obrazie 6 w kadrze widać radiowóz z niebieskimi światłami.

Obrazy porównawcze: po lewej Legion n640, po prawej 1280 px 736x1280.

![Klatka 170 filmu fdny_gridlock: Legion oznacza pojazd FDNY jako policja 0,72 i białą furgonetkę jako policja 0,88, model 1280 oba jako zwykly](docs/diagnostyka/1_straz_A_sluzba_C_zwykly.jpg)

Obraz 1. fdny_gridlock, klatka 170. Legion: pojazd FDNY jako `policja` 0,72, biała furgonetka jako `policja` 0,88. Model 1280: oba jako `zwykly`.

![Klatka 870 filmu minneapolis, noc: Legion pogotowie 0,78 i policja 0,70, model 1280 oba jako zwykly](docs/diagnostyka/2_minneapolis_A_sluzba_C_zwykly.jpg)

Obraz 2. minneapolis, noc, klatka 870. Legion: `pogotowie` 0,78 i `policja` 0,70. Model 1280: oba jako `zwykly`.

![Klatka 370 filmu escalade: wyraźna karetka, Legion straz_pozarna 0,84, model 1280 zwykly 0,93](docs/diagnostyka/3_escalade_A_sluzba_C_zwykly.jpg)

Obraz 3. escalade, klatka 370. Wyraźna karetka. Legion: `straz_pozarna` 0,84. Model 1280: `zwykly` 0,93.

![Klatka 590 filmu real_ambulance_approaching_behind_red: brytyjska karetka z boku, Legion ramka służb, model 1280 zwykly](docs/diagnostyka/4_za_czerwonym_A_sluzba_C_zwykly.jpg)

Obraz 4. real_ambulance_approaching_behind_red, klatka 590. Brytyjska karetka z boku. Legion: ramka służb. Model 1280: `zwykly`.

![Klatka 260 filmu fdny_gridlock: Legion 5 ramek policja, model 1280 same zwykly także na pojeździe FDNY](docs/diagnostyka/5_A_widzi_C_nie.jpg)

Obraz 5. fdny_gridlock, klatka 260. Legion: 5 ramek `policja` (część to zwykłe auta). Model 1280: same `zwykly`, także na pojeździe FDNY.

![Klatka 360 filmu minneapolis, segment negatyw przy granicy: Legion pogotowie 0,90 i policja 0,76, w kadrze radiowóz z niebieskimi światłami](docs/diagnostyka/6_negatyw_falszywa_sluzba_A.jpg)

Obraz 6. minneapolis, klatka 360, segment `negatyw` przy granicy. Legion: `pogotowie` 0,90 i `policja` 0,76. W kadrze widać radiowóz z niebieskimi światłami, więc część „fałszywych” to granica etykiety segmentu.

### Diagnostyka na klatkach z filmów zespołu

Te same modele (Legion n640, 1280 px, Legion 736x1280) na klatkach z 24 filmów zespołu.

<!-- DO UZUPELNIENIA: KLATKI-ZESPOL -->

### Pomiar na filmach zespołu (laptop Intel, NPU)

Test dymny na laptopie Intel Core Ultra 7 165U, OpenVINO 2026.5, urządzenie NPU, film `15s.mp4` (269 klatek), model Legion 736x1280 (pojazdy 736x1280, belka 640):

| Miara | Wartość |
|---|---|
| FPS całego potoku | 32,4 kl./s |
| Średni czas na klatkę z detekcją | 35,5 ms |
| Klatki z alarmem | 260 |
| Pierwszy alarm | klatka 9 |

Wejście prostokątne 736x1280 kompiluje się i działa na NPU. Test dotyczy jednego filmu.

<!-- DO UZUPELNIENIA: POMIAR-INTEL -->

## Fine-tuning modelu 1280 px

Wniosek z pomiarów:

- Douczanie na zbiorze, z którego powstał model 1280 px, dało model, który na filmach nie rozpoznaje służb. Każdy nowy model trzeba sprawdzić `scripts/diagnostyka_klatek.py` i `scripts/pomiar_filmow.py` na filmach, zanim trafi do potoku, bo mAP na własnym zbiorze walidacyjnym tego nie wykrywa.
- Kolejne douczanie robić na zbiorze Legiona (`C:\miniony\pojazdy\data.yaml`), z którego pochodzi model działający na filmach.
- Najtańszy wariant, bez treningu: te same wagi Legiona wyeksportowane w 736x1280 (`models/pojazdy-legion-n640-736x1280-fp16_openvino_model`).

Dotychczasowe treningi szły na ustawieniach domyślnych Ultralytics: `optimizer=auto` (AdamW, lr0 0,00111), 60 epok, batch 16–32, `scale` 0,5–0,7. `optimizer=auto` ignoruje podane `lr0`, więc optymalizator musi być jawny. Zbiór to zdjęcia z dużymi pojazdami, a problemem są pojazdy dalekie, dlatego ogólny mAP nie rośnie.

Trening (Legion: `data=C:\miniony\pojazdy\data.yaml`; wagi startowe: `best.pt` modelu `pojazdy-legion-n640`):

```
yolo detect train model=<pojazdy-legion-n640 best.pt> data=<data.yaml> imgsz=1280 batch=-1 ^
  optimizer=AdamW lr0=0.0005 lrf=0.1 warmup_epochs=1 scale=0.9 close_mosaic=3 ^
  time=2 patience=10 cache=disk workers=4 name=n1280-v2
```

| Parametr | Znaczenie |
|---|---|
| `imgsz=1280` | rozdzielczość treningu zgodna z celem |
| `batch=-1` | AutoBatch; przy błędzie pamięci GPU użyj `batch=4` |
| `optimizer=AdamW lr0=0.0005` | start z własnych wag, więc połowa dotychczasowego LR; optymalizator jawny |
| `lrf=0.1`, `warmup_epochs=1` | końcowy LR jako 0,1 początkowego; jedna epoka rozgrzewki |
| `scale=0.9` | mozaika z silnym pomniejszaniem, symuluje dalekie pojazdy |
| `close_mosaic=3` | mozaika wyłączona w 3 ostatnich epokach |
| `time=2` | limit 2 godziny zamiast liczby epok; harmonogram LR dopasowuje się do limitu; `best.pt` zapisuje się co epokę, więc wersję pośrednią można eksportować w trakcie |
| `patience=10` | zatrzymanie po 10 epokach bez poprawy |
| `cache=disk`, `workers=4` | cache obrazów na dysku, 4 procesy ładujące dane |

Dobór `lr0=0.0005` i `scale=0.9` jest założeniem autorów, nie wynikiem pomiaru.

Eksport zgodny z kontraktem silnika (statyczny kształt, bez NMS, FP16, `metadata.yaml` obok):

```
yolo export model=<best.pt> format=openvino imgsz=736,1280 quantize=16
```

Uzasadnienie 736x1280: dla wideo 16:9 kwadrat 1280x1280 ma 44% wejścia w szarych pasach, a prostokąt 736x1280 ma 2,3x pikseli wejścia 640 zamiast 4x.

Kryterium oceny: mAP na zdjęciach jest tylko bramką „nie gorzej”. Decyduje pomiar na filmach (tabela w sekcji Wyniki): model zastępuje obecny tylko wtedy, gdy nie traci alarmów i nie daje alarmu na filmach bez służb. Po terminie hackathonu: ramki z klatek wideo z `dane-wideo-sluzby` (12 519 klatek bez ramek) przez pseudo-etykiety, wariant YOLO11s, INT8 (`quantize=8`).

## Struktura repo

| Ścieżka | Zawartość |
|---|---|
| `app.py` | interfejs Streamlit: wybór pliku i urządzenia, podgląd, pobieranie MP4 i JSON |
| `intel_pipeline.py` | silnik: detekcja, śledzenie KLT, analiza HSV, zapis MP4 i JSON |
| `siren_audio.py` | wykrywanie syreny w audio, raz na sekundę |
| `start-app.sh` | tworzy `.venv`, instaluje zależności, uruchamia Streamlit |
| `start-dlstreamer.sh` | uruchamia pipeline Intel DL Streamer (natywnie albo w Dockerze), zapis JSONL |
| `requirements.txt` | pakiety z PyPI |
| `models/` | modele OpenVINO i wagi (tabela wyżej), `siren_reference.npz`, `plots/` |
| `models/README.md` | opis modelu YOLO26n 512 px: metryki, trening, wykresy |
| `models/pojazdy-1280px/` | wagi, eksport, wyniki walidacji i README modelu 1280 px |
| `models/pojazdy-1280px-736x1280-fp16_openvino_model/`, `models/pojazdy-legion-n640-736x1280-fp16_openvino_model/` | eksporty prostokątne 736x1280 FP16 |
| `.cache/openvino` | pamięć podręczna skompilowanych modeli (generowana) |
| `scripts/` | `pomiar_filmow.py` (pomiar silnika na filmach), `diagnostyka_klatek.py` (diagnostyka modeli na klatkach) |
| `docs/dysk-sieciowy.md` | dostęp do wspólnego dysku z danymi |
| `docs/diagnostyka/` | `podsumowanie.md` (wyniki diagnostyki na klatkach) i 6 obrazów porównawczych |
| `dane/` | zdjęcia i filmy (poza git, `.gitignore`) |
| `.streamlit/config.toml` | motyw interfejsu (katalog jest w `.gitignore`) |
| `output_metadata.json`, `output_annotated.mp4` | wynik przykładowego uruchomienia, leżą w gałęzi |
| `venv/` | środowisko z Windows, leży w gałęzi, nie jest używane |

## Stan etapów

| Etap | Stan |
|---|---|
| Silnik OpenVINO z modelami z `models/` (n640, KLT, HSV) | gotowe |
| Analiza syreny w audio | gotowe |
| Refaktor `intel_pipeline.py` (zmienne środowiskowe, wejście z modelu, kontrola klas, `LAST_RUN`, `CACHE_DIR`), commit `0b186d6` | gotowe |
| Eksporty prostokątne 736x1280 FP16 (1280 px wagi douczone, Legion 736x1280) | gotowe |
| `scripts/pomiar_filmow.py`, `scripts/diagnostyka_klatek.py` | gotowe |
| Diagnostyka na klatkach, zestaw `dane-wideo-sluzby` | gotowe |
| Diagnostyka na klatkach z filmów zespołu | do uzupełnienia (znacznik KLATKI-ZESPOL) |
| Pełny pomiar wariantów na 24 filmach zespołu i wybór modelu domyślnego | do uzupełnienia (znacznik POMIAR-INTEL) |
| NPU z wejściem 736x1280 | zweryfikowane testem dymnym na `15s.mp4` (pełny pomiar: znacznik POMIAR-INTEL) |
| iGPU | niezweryfikowane |
| `LIGHTBAR_MODE=wycinki` | zaimplementowane, skuteczność w pomiarze (znacznik POMIAR-INTEL) |
| Fine-tuning według procedury wyżej | niewykonane |

Rozwój i testy poprawności: MacBook Air M1, tylko CPU. Docelowy sprzęt: laptop Intel Core Ultra 7 165U (CPU, iGPU, NPU), OpenVINO 2026.5.

Znane ograniczenia:

- Domyślny ROI dachu (górne 25% ramki pojazdu) sprawia, że `lightbar_box_2d` w JSON bywa oszacowaniem, a nie detekcją. Alarm nie wymaga wtedy detekcji belki.
- Klasa belki `swiatla_wylaczone` jest traktowana jak `swiatla_wlaczone`.
- Klasa pojazdu jest nadpisywana przy każdej detekcji, bez głosowania.
- FPS na ekranie zawiera kompilację modelu, analizę audio i kodowanie x264, więc nie jest czasem samej inferencji; czas inferencji podaje `infer_ms` i `LAST_RUN`.
- Panel „Telemetria Hardware” w `app.py` pokazuje stałe wartości NPU (78%) i iGPU (64%), nie pomiar. CPU i RAM są mierzone przez `psutil`.
- Tytuł w `app.py` mówi o modelach 640 px, niezależnie od wybranego modelu.
- Klasy `inne_sluzby` i `zwykly` są odrzucane przy detekcji; pojazd z inną służbą nie wywoła alarmu.
- W gałęzi leży katalog `venv/` (Windows) i `output_annotated.mp4`.
- `start-app.sh` sprawdza tylko import `cv2`, `openvino`, `streamlit`; brak `imageio_ffmpeg`, `psutil` albo `pandas` nie uruchomi doinstalowania zależności.

## Odstępstwa od `test-jakub-pipeline-v2`

| Zmiana | Powód |
|---|---|
| Modele i ścieżki ze zmiennych `VEHICLE_MODEL`, `LIGHTBAR_MODEL` zamiast stałych w kodzie | podmiana modelu bez edycji kodu |
| Rozmiar wejścia z `compiled.input(0).shape`, osobny letterbox dla każdego modelu | wersja v2 miała 640 wpisane na sztywno i jeden tensor dla obu modeli; pojazdy 1280 i belka 640 by się wywróciły |
| Progi `VEHICLE_CONF`, `VEHICLE_CONF_ZOOM`, `LIGHTBAR_CONF` ze zmiennych | progi 0,44 / 0,34 / 0,20 były dobrane pod model n640 |
| Przejście „zoom” sterowane `PIPELINE_ZOOM` (`auto`: wyłączone dla wejścia 1024 px i szerszego) | zoom to drugi pełny przebieg modeli (około 2x koszt); model 1280 widzi dalekie pojazdy w jednym przebiegu |
| Czas inferencji (`infer_ms`, `LAST_RUN`) i `CACHE_DIR` w `.cache/openvino` | FPS na ekranie zawiera kompilację, audio i x264; bez pamięci podręcznej NPU i iGPU kompilują modele przy każdym uruchomieniu |
| Kontrola kolejności klas z `metadata.yaml` | inna kolejność dałaby błędne klasy bez komunikatu |
| Eksporty prostokątne 736x1280 FP16 (1280 px wagi douczone i Legion 736x1280) | 44% wejścia kwadratu 1280x1280 to szare pasy dla wideo 16:9 |
| `LIGHTBAR_MODE=wycinki` jako opcja | belka dalekiego auta ma kilka pikseli na pełnym kadrze 640; wcześniejszy pomiar zespołu na filmie 15 s (dokument `docs/jeden-czy-dwa-modele.md` z innej gałęzi, nie ma go w tej) pokazał światła w 137 klatkach zamiast 53 |
| `requirements.txt`: dopisane `imageio-ffmpeg`, `psutil`, `pandas` | importy w `intel_pipeline.py`, `siren_audio.py` i `app.py`; świeża instalacja przez `start-app.sh` kończyła się błędem importu |
| README przepisany | poprzedni opisywał model YOLO26n 512 px, którego silnik OpenVINO już nie używa |
| Backend DL Streamer bez zmian | zostaje na YOLO26n 512 px, 4 klasy |

## Dane

Zdjęcia i filmy leżą na wspólnym dysku zespołu: [docs/dysk-sieciowy.md](docs/dysk-sieciowy.md). Dane nie są w repo.
