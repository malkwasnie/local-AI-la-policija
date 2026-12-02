# local-AI-la-policija
We created a local AI that detects emergenecy vehicle in real-time - hackathon BCM 2026

## Lokalna aplikacja do analizy MP4

Uruchom aplikację Streamlit, aby wczytać lokalny film, wybrać urządzenie i obejrzeć
MP4 z ramkami. Aplikacja zapisuje też JSON dla każdej klatki. Plik nie jest wysyłany
do chmury.

Na Ubuntu z zainstalowanym Pythonem 3.11 lub nowszym, FFmpeg i `venv` uruchom:

```bash
./start-app.sh
```

Skrypt tworzy lokalne `.venv`, doinstalowuje pakiety z `requirements.txt` i otwiera
aplikację pod adresem wyświetlonym w terminalu. W interfejsie wybierz plik MP4,
urządzenie `AUTO`, a następnie kliknij **Analizuj film**. Gotowy film i JSON można
odtworzyć lub pobrać z tej samej strony.

Model YOLO26n 512 px / 40 epok jest w `models/yolo26n-512px-40ep.pt`. Pipeline
korzysta z eksportu OpenVINO obok niego. Standardowo używa OpenVINO. Ustaw
`INTEL_PIPELINE_BACKEND=dlstreamer`, żeby wymusić Intel DL Streamer.
Pozycje pojazdów pomiędzy kolejnymi detekcjami YOLO są śledzone metodą KLT
(Lucas–Kanade), a nowe detekcje korygują położenie ramek.

Gdy FFmpeg nie jest zainstalowany, dodaj go poleceniem `sudo apt install ffmpeg`.

## Dane

Zdjęcia i filmy leżą na wspólnym dysku zespołu: [docs/dysk-sieciowy.md](docs/dysk-sieciowy.md).

## Pipeline wideo (`app/pipeline.py`)

Wykrywa na nagraniu pojazdy uprzywilejowane z włączonymi, migającymi sygnałami świetlnymi.
Na wyjściu: wideo z ramkami, numerem śledzenia i FPS całego pipeline'u oraz JSONL
z jednym wierszem na klatkę. Inferencja lokalnie (PyTorch na CPU albo OpenVINO).

![Radiowóz od tyłu: ramka pojazdu (czerwona) i ramka migającej belki (żółta)](docs/pipeline-policja.jpg)

![Karetka z naprzeciwka, samochód z przodu z odbiciem niebieskiego światła na dachu nie jest oznaczony](docs/pipeline-karetka.jpg)

![Radiowóz z przodu, numer śledzenia #19](docs/pipeline-policja-przod.jpg)

### Uruchomienie

```bash
uv sync
uv run pytest
uv run python -m app.pipeline WIDEO.mp4 --out wynik.mp4 --json wynik.jsonl --device CPU
# dawny silnik (COCO yolo11n do śledzenia) jako zapas:
POJAZDY_TRYB=coco uv run python -m app.pipeline WIDEO.mp4 --json wynik.jsonl --device CPU
```

Dwa tryby silnika (zmienna `POJAZDY_TRYB` albo `--tryb`, dotyczy też `process_video` i DL Streamera):

| Tryb | Śledzenie (ByteTrack) | Typ pojazdu | Detektor belki | Warunek alarmu |
|---|---|---|---|---|
| `pojazdy` (domyślny) | `pojazdy-legion-n640-20261201`, wszystkie 5 klas | głosowanie klas tracku z tego samego detektora | tylko na wycinkach tracków służb (klasy 0–3), co 2 klatki | (miganie albo belka `swiatla_wlaczone` ≥ 0,4 w ≥ 3 z 10 ostatnich wywołań detektora belki) + typ służby; klasa 4 `zwykly` nigdy |
| `coco` (zapas) | COCO `yolo11n`, klasy car, motorcycle, bus, truck | `pojazdy-legion` na całej klatce, dopasowanie po IoU | na całej klatce, co 2 klatki | miganie + (typ służby albo świecąca belka) |

Modele (katalogi OpenVINO) szukane w kolejności: zmienna środowiskowa, `models/`, `../modele-lightbar/`.
Brak wymaganego modelu kończy się błędem `FileNotFoundError` z listą sprawdzonych ścieżek.

| Zmienna | Domyślny katalog | Tryb | Wymagany |
|---|---|---|---|
| `VEHICLE_MODEL` | `pojazdy-legion-n640-20261201_openvino_model` | `pojazdy` | tak |
| `LIGHTBAR_MODEL` | `lightbar-legion-n640-20261201_openvino_model` | oba | `pojazdy`: tak, `coco`: nie |
| `COCO_MODEL` | `yolo11n_openvino_model` | `coco` | tak |
| `SERVICE_MODEL` | `pojazdy-legion-n640-20261201_openvino_model` | `coco` | nie |

Podmiana modeli na douczone: nowy katalog `*_openvino_model` do `models/` pod tą samą nazwą
albo ścieżka w zmiennej. Przy wczytaniu `check_model_metadata` sprawdza `metadata.yaml`:
`names` ma mieć 5 klas (pojazdy, służby), 2 (belka) albo 80 (COCO), `imgsz` 640x640;
niezgodność = `ValueError` z nazwą pliku. Modele `.pt`/`.onnx` są sprawdzane po wczytaniu
(liczba klas).

| Opcja | Znaczenie |
|---|---|
| `WIDEO.mp4` | plik wejściowy |
| `--out` | wideo wynikowe (mp4v) z ramkami i FPS |
| `--json` | JSONL, jeden wiersz na klatkę |
| `--device CPU\|GPU\|NPU` | urządzenie; z OpenVINO mapowane na `cpu`/`xpu`/`npu` (ultralytics 8.4), bez OpenVINO: `cpu`, `mps` (Mac), `0` (CUDA) |
| `--tryb pojazdy\|coco` | tryb silnika; domyślnie `POJAZDY_TRYB` albo `pojazdy` |
| `--vehicle-model` | detektor śledzący: `.pt`, `.onnx` albo katalog `*_openvino_model`; domyślnie z tabeli zmiennych wyżej |
| `--lightbar` | detektor belki świetlnej; domyślnie `LIGHTBAR_MODEL` albo `models/` |
| `--service-model` | tryb `coco`: detektor typu służby na całej klatce |
| `--openvino` | eksportuje modele `.pt` do OpenVINO (raz, katalog obok pliku) i uruchamia przez OpenVINO |
| `--max-frames N` | przerwij po N klatkach |

Wagi nie są w repo (`.gitignore`: `*.pt`, `*.onnx`, `*_openvino_model/`). Lokalnie leżą
w `../modele-lightbar/`, źródło: `/Volumes/filmy/modele/` (dysk zespołu). Detektor belki:
YOLO11n, klasy `0 = swiatla_wlaczone`, `1 = swiatla_wylaczone`, wersja
`lightbar-legion-n640-20261201` (mAP50 0,606).

Ten sam kod działa na Macu i na laptopie z Intelem: katalog `*_openvino_model` albo
`--openvino` przełącza na OpenVINO, `--device GPU` daje wtedy iGPU Intela, `--device NPU` NPU.

### Format JSONL

```json
{"frame": 120, "emergency_active": true, "vehicles": [{"confidence": 0.81, "box_2d": [1523, 444, 1840, 712], "lightbar_box_2d": [1600, 445, 1700, 470]}]}
{"frame": 121, "emergency_active": false, "vehicles": []}
```

Piksele jako liczby całkowite w rozdzielczości wideo. `vehicles` jest puste, gdy
`emergency_active` jest `false`. `confidence = 0,6 * ocena migania + 0,4 * pewność YOLO`.
`lightbar_box_2d` pochodzi z pomiaru obrazu, nie jest zgadywane. Źródła po kolei:
(1) ramka `swiatla_wlaczone` z detektora belki z ostatnich `LIGHTBAR_TTL` (6) klatek,
wygładzana (`LIGHTBAR_EMA` 0,5); (2) gdy jej brak: ramka migających pikseli z `app/flash.py`
(niższa niż 0,2 wysokości pojazdu, środek w górnych 25% ramki pojazdu), też do 6 klatek wstecz;
(3) opcjonalnie detektor zapasowy `yolo26n-512px-40ep` (`LIGHTBAR_FALLBACK=1`, domyślnie wyłączony).
Ramka jest przesuwana razem z ramką pojazdu. Bez żadnego źródła pole jest pominięte. `process_video` zapisuje do pliku JSON
listę rekordów bez `frame`.

### Architektura

Tryb `pojazdy`:

```
klatka -> pojazdy-legion (5 klas) + ByteTrack (track_id, klasa, pewność)   PojazdyDetector
       -> app/decision.py: Decider.step(..., lightbar_fn=...)
            głos typu tracku = klasa z tej klatki (ostatnie 30, suma pewności)
            tracki z typem służby (klasy 0-3 >= 50% sumy pewności)
              -> [co 2 klatki] wycinek ramki +15% (przycięty do kadru) -> lightbar-legion
                 -> ramki przeliczone na piksele klatki, przypisane do tracku wycinka
            app/flash.py: historia kolorów górnej części pojazdu, ocena migania 0..1,
            belka swiatla_wlaczone >= 0,5: +0,15 do oceny, swiatla_wylaczone >= 0,5: -0,2,
            tłumienie (odbicia, zasłonięcia, poświata, krawędź, podwójne ramki),
            warunek: (miganie albo belka wl. w >= 3 z 10 wywolan) + typ służby (klasa 4 nigdy),
            histereza per track
       -> rekord JSON + aktywne pojazdy -> rysowanie i zapis (app/pipeline.py)
```

Tryb `coco`: śledzenie na COCO `yolo11n` (`CocoDetector`), belka i typ służby na całej
klatce, dopasowanie do tracków po położeniu (belka) i IoU (typ); bramka przepuszcza też
pojazd bez typu służby, gdy belka `swiatla_wlaczone` świeciła w ostatnich 1,5 s.

Podział modułów:

| Plik | Zawartość |
|---|---|
| `app/pipeline.py` | CLI, wczytanie modeli (ultralytics, OpenVINO), śledzenie, uruchamianie detektorów co N klatek, rysowanie, zapis wideo i JSONL |
| `app/decision.py` | cała logika decyzji, bez ultralytics (tylko cv2, numpy, stdlib, `app.flash`); ten sam kod może wołać wariant DL Streamer |
| `app/flash.py` | detektor migania w czasie |
| `app/dlstreamer.py` | backend Intel DL Streamer: detekcje i śledzenie z `start-dlstreamer.sh` (JSONL), decyzja w tym samym `Decider`; w trybie `pojazdy` śledzi `pojazdy-legion`, a belkę liczy na całej klatce (wycinki wymagałyby zmiany potoku GStreamer) i `Decider` przypisuje ją tylko do tracków służb |

Interfejs `app/decision.py`:

```python
d = Decider(fps, width, height, use_service=False, strict=False)  # strict=True: tryb pojazdy
rec, active = d.step(frame_bgr, tracks, confs, lb_dets, service_dets, lightbar_fn=None)
# tracks: {track_id: [x1, y1, x2, y2]}, confs: {track_id: pewnosc}
# lb_dets: [(box, klasa, pewnosc)] albo None = detektor nie dzialal w tej klatce
# service_dets: jak lb_dets (dopasowanie po IoU) albo {track_id: (klasa, pewnosc)}
# lightbar_fn({track_id: box} trackow sluzb) -> {track_id: [(box, klasa, pewnosc)]} albo None
# rec: wiersz JSONL; active: {track_id: {confidence, box_2d, lightbar_box_2d,
#                                        score, type, held}}
```

`None` w `lb_dets` znaczy, że ramka belki z poprzedniego uruchomienia obowiązuje dalej przez
`LIGHTBAR_TTL` klatek; `None` w `service_dets` znaczy brak nowych głosów. `use_service`
włącza warunek typu służby (włącza się też sam przy pierwszym `service_dets` innym niż `None`).

### Algorytm migania (`app/flash.py`)

1. Obszar kandydata: górne 40% ramki pojazdu, przeskalowane do 64x32 px.
2. W HSV trzy maski: czerwony (H ≤ 7 lub H ≥ 168, S ≥ 110, V ≥ 160), niebieski
   (H 95–135, te same progi S i V), biały (S ≤ 40, V ≥ 235). Pomarańczowy kierunkowskaz
   (H ok. 8–25) nie wpada do żadnej maski.
3. Dla każdego koloru udział pikseli w obszarze to sygnał w czasie; okno 1,2 s (36 klatek przy 30 FPS).
4. Kolor „miga”, gdy: amplituda p90−p10 ≥ 0,01 udziału obszaru, amplituda względna
   (p90−p10)/p90 ≥ 0,6 (światło gaśnie), co najmniej 2 przejścia jasno/ciemno przez progi
   z histerezą (35% i 65% zakresu), nowy stan musi trwać ≥ 2 klatki, najwyżej 16 przejść/s.
   Stałe światło stopu ma małą amplitudę względną; pojedyncze klatki z prześwietlonym
   środkiem lampy nie dają przejść dzięki percentylom i odbiciu stanu.
5. Ocena = 0,5 + 0,5 · (amplituda) · (liczba przejść), biały z wagą 0,5,
   +0,15 gdy migają jednocześnie czerwony i niebieski. „Miga” przy ocenie ≥ 0,5.
6. Czerwony i niebieski są liczone też osobno dla lewej i prawej połowy obszaru
   (`FLASH_HALVES=1`, domyślnie): belki LED migające naprzemiennie lewa/prawa dają prawie stałą
   sumę w całym obszarze (7s: amplituda względna 0,97, ale 0 przejść w oknie), a mała belka
   w dużym obszarze ma amplitudę poniżej 0,01 (20s: 0,009 w całości, 0,016 w lewej połowie).
   Ocena koloru = największa z trzech (cały obszar, lewa, prawa).
7. `lightbar_box_2d` z migania: ramka pikseli o największym odchyleniu maski migającego koloru
   (`FlashResult.lightbar_box`), gdy detektor belki nie dał ramki (szczegóły w „Format JSONL”).

Tłumienie fałszywych alarmów, wszystkie liczone z tych samych sygnałów:

| Mechanizm | Przypadek | Reguła |
|---|---|---|
| Zasłonięcie | auto z przodu, którego ramka obejmuje migającą karetkę | punkt największej zmienności leży w ramce innego pojazdu o polu < 0,7 pola tego auta → tłumione |
| Odbicie w fazie | dwa tracki migają tym samym kolorem w tej samej fazie | korelacja sygnałów ≥ 0,7 → zostaje track o większej amplitudzie |
| Poświata sceny | zmiana ekspozycji kamery, niebieska poświata na całej scenie | sygnał koreluje (≥ 0,7) z udziałem koloru w reszcie klatki (160x90, bez obszaru pojazdu) i amplituda < 4x amplitudy tła → kolor wyzerowany |
| Krawędź kadru | pojazd ucięty przez krawędź, kształt obszaru zmienia się | ocena ograniczona do 0,49 |
| Mały pojazd | odległe auta, kilka pikseli świateł, szum kompresji | krótszy bok ramki < 3,5% szerokości klatki → pomijany |
| Podwójna ramka | YOLO daje dwie ramki na jednym pojeździe | IoU > 0,6 → zostaje pewniejsza |
| Zmiana numeru | ByteTrack nadaje nowy numer temu samemu pojazdowi | nowy track z IoU > 0,3 z niedawno zgubionym przejmuje historię i stan histerezy |

Detektor belki modyfikuje ocenę: `swiatla_wlaczone` z pewnością ≥ 0,5 dodaje 0,15
(tylko gdy miganie już ma ocenę > 0), `swiatla_wylaczone` ≥ 0,5 odejmuje 0,2.
W trybie `pojazdy` daje też alarm bez migania (alarm z belki, `POJAZDY_ALARM_Z_BELKI`, domyślnie
włączony): track służby, na którym detektor belki widział `swiatla_wlaczone` z pewnością ≥ 0,4
w co najmniej 3 z 10 ostatnich wywołań. Ocena takiego tracku = max(0,5, pewność belki).
Skutek na 24 filmach w tabeli „Warianty belki i alarmu” niżej.

### Typ pojazdu w trybie `pojazdy`

Klasa każdej detekcji `pojazdy-legion` jest głosem dla jej tracku (`TypeVotes`, te same
reguły co niżej). Detektor belki dostaje wycinki tylko tracków z typem służby; brak służb
w kadrze = brak wywołania detektora belki. Track z przewagą `zwykly` nie daje alarmu,
nawet gdy miga i ma świecącą belkę (bramka przeciw światłom stop).

### Typ pojazdu w trybie `coco`

COCO YOLO11n zostaje do śledzenia. Detektor służb (`pojazdy-legion-n640-20261201`,
mAP50 0,762: policja 0,90, straż 0,94, pogotowie 0,95, zwykły 0,26) działa co
`SERVICE_EVERY` klatek na całej klatce, a jego ramki są dopasowane do tracków po IoU ≥ 0,3.
Każdy track zbiera ostatnie 30 trafień (klasa, pewność). Typ tracku to klasa o największej
sumie pewności, a track „jest służbą”, gdy klasy 0–3 mają co najmniej 50% sumy pewności.

Migający track daje alarm, gdy jest służbą **albo** detektor belki widział na nim
`swiatla_wlaczone` z pewnością ≥ 0,5 w ostatnich 1,5 s. Druga furtka jest dla pojazdów,
których detektor służb nie rozpozna (np. karetka w barwach z USA na wideo jury).
Typ służby jest w etykiecie na wideo (`#3 POLICJA 0.81`, `LIGHTBAR`, gdy brak głosów);
do JSON nie trafia.

### Histereza

Track włącza alarm po 3 kolejnych klatkach z miganiem, gasi po 1 s bez migania.
Gdy YOLO zgubi aktywny pojazd, jego ostatnia ramka zostaje w wyniku do 1 s.
`emergency_active` = co najmniej jeden aktywny pojazd. Minimalny czas do alarmu
(TTAL) wynika z okna: 2 przejścia z odbiciem 2 klatek i 3 klatki histerezy, czyli
ok. 0,3–0,8 s od pierwszego błysku przy 30 FPS.

### Parametry

Stałe na górze `app/flash.py` i `app/pipeline.py`, każdą można nadpisać zmienną środowiskową.

| Zmienna | Domyślnie | Znaczenie |
|---|---|---|
| `FLASH_WINDOW_S` | 1,2 | okno historii [s] |
| `FLASH_TOP_FRACTION` | 0,4 | górna część ramki pojazdu jako obszar kandydata |
| `FLASH_SAT_MIN`, `FLASH_VAL_MIN` | 110, 160 | progi S i V dla czerwieni i niebieskiego |
| `FLASH_MIN_AMPLITUDE` | 0,01 | minimalna amplituda udziału pikseli |
| `FLASH_MIN_REL_AMPLITUDE` | 0,6 | minimalna amplituda względna |
| `FLASH_MIN_TRANSITIONS` | 2 | minimalna liczba przejść w oknie |
| `FLASH_MAX_TRANSITIONS_PER_S` | 16 | górna granica przejść na sekundę |
| `FLASH_DEBOUNCE_FRAMES` | 2 | ile klatek musi trwać nowy stan |
| `FLASH_WHITE_WEIGHT` | 0,5 | waga samego białego |
| `FLASH_REFLECTION_CORR` | 0,7 | korelacja dla odbić między trackami |
| `FLASH_AMBIENT_CORR`, `FLASH_AMBIENT_RATIO` | 0,7, 4 | poświata sceny |
| `ON_FRAMES`, `OFF_S` | 3, 1,0 | histereza: włączenie [klatki], wyłączenie [s] |
| `MIN_BOX_FRAC` | 0,035 | minimalny krótszy bok pojazdu / szerokość klatki |
| `POJAZDY_TRYB` | `pojazdy` | tryb silnika: `pojazdy` albo `coco` |
| `VEHICLE_CONF`, `IMGSZ` | 0,25, 640 | próg i rozmiar wejścia YOLO |
| `LIGHTBAR_CROP_EXPAND` | 0,15 | tryb `pojazdy`: powiększenie wycinka pod detektor belki (po połowie z każdej strony) |
| `LIGHTBAR_CROP` | `ramka` | wycinek pod belkę: `ramka` (cała ramka +15%) albo `gora` (`LIGHTBAR_CROP_TOP` 0,6, `LIGHTBAR_CROP_ABOVE` 0,1, `LIGHTBAR_CROP_WIDEN` 1,15) |
| `LIGHTBAR_UPSCALE` | 1 | 0: wycinek mniejszy niż 640 dopełniony szarym zamiast powiększania |
| `LIGHTBAR_FALLBACK`, `LIGHTBAR_FALLBACK_CONF` | 0, 0,25 | 1: detektor zapasowy `yolo26n-512px-40ep` (klasa lightbar) na wycinku, gdy lightbar-legion nie dał `swiatla_wlaczone` |
| `POJAZDY_ALARM_Z_BELKI` (albo `LIGHTBAR_ALARM`) | 1 | alarm z belki bez migania; `LIGHTBAR_ALARM_K`, `LIGHTBAR_ALARM_M`, `LIGHTBAR_ALARM_CONF` = 3, 10, 0,4 |
| `FLASH_HALVES` | 1 | sygnały czerwonego i niebieskiego także dla lewej i prawej połowy obszaru |
| `LIGHTBAR_FLASH_BOX`, `LIGHTBAR_FLASH_MAX_H`, `LIGHTBAR_FLASH_MAX_Y` | 1, 0,2, 0,25 | ramka belki z migania, gdy brak detekcji; maks. wysokość i położenie środka (ułamek wysokości pojazdu) |
| `LIGHTBAR_BOX_CLASSES` | `0,2` | klasy belki dające `lightbar_box_2d` (0 wł., 1 wył., 2 detektor zapasowy) |
| `LIGHTBAR_EMA` | 0,5 | wygładzanie ramki belki między detekcjami (1 = bez) |
| `LIGHTBAR_DRAW_AGE` | 6 | ile klatek od detekcji rysować cienką ramkę belki (wcześniej 2) |
| `POJAZDY_AUTO_BACKEND` | `openvino` | backend `process_video(backend="auto")` w trybie `pojazdy`; `auto` = DL Streamer, gdy dostępny (jak przed zmianą); `INTEL_PIPELINE_BACKEND` nadpisuje |
| `LIGHTBAR_EVERY`, `LIGHTBAR_CONF`, `LIGHTBAR_TTL` | 2, 0,25, 6 | detektor belki: co ile klatek, próg, ile klatek pamiętać ramkę |
| `SERVICE_EVERY`, `SERVICE_CONF`, `SERVICE_MATCH_IOU` | 1, 0,25, 0,3 | detektor służb: co ile klatek, próg, IoU dopasowania do tracku |
| `SERVICE_VOTES`, `SERVICE_SHARE` | 30, 0,5 | głosowanie typu: ile trafień, udział klas służb |
| `LIGHTBAR_GATE_CONF`, `LIGHTBAR_GATE_S` | 0,5, 1,5 | tryb `coco`, furtka bez typu służby: pewność `swiatla_wlaczone`, jak długo ważna [s] |
| `DEBUG_FLASH` | brak | `1` wypisuje oceny kolorów per track na stderr |

Zachowanie sprzed 2.12.2026 (DL Streamer, alarm tylko z migania, belka tylko z detekcji):
`POJAZDY_AUTO_BACKEND=auto POJAZDY_ALARM_Z_BELKI=0 FLASH_HALVES=0 LIGHTBAR_FLASH_BOX=0 LIGHTBAR_EMA=1 LIGHTBAR_DRAW_AGE=2`.
Ten zestaw na Intelu odtwarza dzisiejsze liczby co do klatki (wiersz `przed` w tabeli niżej).

`process_video` przyjmuje też argumenty tylko-nazwane (None = zmienne i domyślne):
`vehicle_model`, `lightbar_model` (`"brak"` = bez detektora belki), `vehicle_conf`, `lightbar_conf`,
`tryb`, `alarm_z_belki`. Własny model lub próg przy `backend="auto"` wybiera OpenVINO.
Po przebiegu `process_video.last_run` (dict) podaje backend, urządzenie, tryb, ścieżki modeli,
progi, przełączniki belki, liczbę klatek i `avg_fps`; do JSON jury nic nie dochodzi.

### Tryb `pojazdy` a tryb `coco`: pomiar na MacBooku Air M1 (OpenVINO CPU, 1.12.2026)

M1 CPU, nie Intel. Wejście: pliki z `local-AI-la-policija/wyniki/` (5 filmów jak niżej),
czyli wideo wynikowe wcześniejszej wersji silnika z naniesionymi ramkami (czerwona ramka
pojazdu, żółta belki, czerwony napis); surowych plików nie było na dysku lokalnym.
Czerwone ramki leżą w obszarze, w którym liczone jest miganie, więc liczby mogą być
przesunięte w stronę wyników poprzedniej wersji. Oba tryby liczone na tych samych plikach,
po kolei, `uv run python -m app.pipeline FILM --json ... --device CPU --tryb T`, bez zapisu wideo.
Tryb `coco` liczony z detektorem typu służby (`SERVICE_MODEL`), tabela niżej (wersja
z README sprzed zmiany) była bez niego.

| Film | Klatki | Alarm `pojazdy` | Alarm `coco` | Pierwszy alarm `pojazdy` / `coco` | Klatki z >1 pojazdem w alarmie `pojazdy` / `coco` | Wywołania detektora belki na klatkę `pojazdy` / `coco` |
|---|---|---|---|---|---|---|
| `15s.mp4` | 269 | 254 | 254 | 15 / 15 | 0 / 0 | 0,61 / 0,50 |
| `14s.mp4` | 193 | 174 | 174 | 19 / 19 | 0 / 13 | 0,76 / 0,50 |
| `6s.mp4` | 279 | 142 | 154 | 42 / 55 | 62 / 84 | 0,56 / 0,50 |
| `4s.mp4` | 183 | 67 | 109 | 108 / 53 | 0 / 31 | 0,22 / 0,46 |
| `1.mp4` | 490 | 0 | 0 | brak / brak | 0 / 0 | 0,06 / 0,26 |

W trybie `coco` detektor belki działa raz na całej klatce co 2 klatki (0,5 na klatkę, gdy
są pojazdy); w trybie `pojazdy` raz na każdy track służby co 2 klatki.

Fałszywe alarmy (bez oznaczeń klatek, ocena z położenia ramek): w `6s.mp4` radiowóz jest
w lewej połowie kadru, a ramki alarmu w prawej połowie (białe auto ze światłami stop,
które `pojazdy-legion` głosuje jako służbę) są w 86 klatkach w trybie `pojazdy` i 113
w trybie `coco`. `1.mp4` w obu trybach bez alarmu. W `4s.mp4` (tunel) tryb `pojazdy`
nie daje alarmów na sąsiednich autach (0 klatek z więcej niż jednym pojazdem), ale pierwszy
alarm jest 55 klatek później.

FPS: podczas pełnego przebiegu na tym samym Macu działały inne procesy (średnie obciążenie
13–67), wyniki 0,8–4,6 FPS nie nadają się do porównania z tabelą niżej. Krótki pomiar
`15s.mp4`, 150 klatek, tryby na przemian, obciążenie 12–15:

| Tryb | Modele na klatkę | FPS (2 przebiegi) |
|---|---|---|
| `pojazdy` | `pojazdy-legion` + belka na wycinkach służb | 5,7; 6,6 |
| `coco` | `yolo11n` + belka na całej klatce + `pojazdy-legion` na całej klatce | 3,7; 3,2 |

### Wyniki na MacBooku Air M1 (CPU, 8 GB), wersja przed trybem `pojazdy`

FPS całego pipeline'u (odczyt, YOLO + ByteTrack, detektor belki, miganie, zapis wideo
i JSONL), `15s.mp4` 1280x720, 269 klatek:

| Wariant | FPS |
|---|---|
| OpenVINO (CPU), pojazdy + belka, bez zapisu wideo | 12,6 |
| OpenVINO (CPU), tylko pojazdy, bez zapisu wideo | 16,1 |
| PyTorch `.pt` (CPU), pojazdy + belka, bez zapisu wideo | 12,5 |
| OpenVINO (CPU), pojazdy + belka, z zapisem wideo | 9,1–11,6 (zależnie od filmu) |

Filmy z `/Volumes/filmy/filmy_flat/` (ocena na oko, bez oznaczeń klatek):

| Film | Klatki | Klatki z alarmem | Pierwszy alarm | Co widać |
|---|---|---|---|---|
| `15s.mp4` | 269 | 242 | klatka 24 (0,8 s) | karetka z niebieskimi światłami jedzie z naprzeciwka; alarm na karetce przez cały przejazd, przerwa 3 klatek; czarne auto z przodu z odbiciem niebieskiego na dachu nie jest oznaczone; w 22 klatkach dwie ramki na karetce |
| `14s.mp4` | 193 | 157 | klatka 36 (1,2 s) | radiowóz z przodu; niebieskie lampy w grillu migają od początku, ale są poniżej górnych 40% ramki, alarm włącza się dopiero od belki na dachu |
| `6s.mp4` | 279 | 227 | klatka 28 | radiowóz od tyłu; alarm poprawny, przerwa ok. 0,8 s, gdy belka była słabo widoczna; fałszywe alarmy na małych autach obok radiowozu (światła stop) w ok. 69 klatkach z więcej niż jednym pojazdem |
| `4s.mp4` | 183 | 104 | klatka 70 | tunel, wyjazd w niebieską poświatę; alarm na aucie z niebieskimi światłami przed kamerą; fałszywe alarmy na sąsiednich autach w 42 klatkach |
| `1.mp4` | 490 | 0 | — | radiowóz stoi na poboczu, światła wyłączone; brak alarmu (poprawnie) |

Przed regułami tłumienia (pierwsza wersja) `1.mp4` miał 127 klatek z alarmem, a `6s.mp4`
562 ramki alarmowe zamiast 336.

### Pomiar na laptopie z Intelem (1.12.2026, około 23:50)

Intel Core Ultra 7 165U, OpenVINO 2026.5, pełny `process_video` z zapisem wideo H.264 i JSON,
surowe filmy z `/srv/filmy/filmy_flat` (bez naniesionych ramek). FPS z zegara całego potoku.
Plik JSON na wszystkich filmach ma tylko klucze `emergency_active` i `vehicles`.

| Film | `pojazdy` NPU: FPS / alarm / pierwszy | `coco` NPU: FPS / alarm / pierwszy | `pojazdy` GPU FPS | `pojazdy` CPU FPS |
|---|---|---|---|---|
| 15s (269 kl.) | 24,2 / 254 / 15 | 16,9 / 245 / 24 | 13,1 | 10,6 |
| 14s (193 kl.) | 22,2 / 174 / 19 | 13,8 / 175 / 18 | 11,0 | 10,3 |
| 6s (279 kl.) | 25,2 / 161 / 66 | 16,0 / 176 / 65 | 13,6 | 10,8 |
| 4s (183 kl.) | 20,0 / 68 / 91 | 13,9 / 102 / 53 | 10,8 | 10,5 |
| 1 (490 kl.) | 19,9 / 0 / – | 15,4 / 0 / – | 11,5 | 9,9 |

„Alarm” to liczba klatek z `emergency_active: true`, „pierwszy” to numer pierwszej takiej klatki.
Klatki z `lightbar_box_2d` w trybie `pojazdy` na NPU: 15s 228, 14s 148, 6s 58, 4s 0.
Sama inferencja dwóch modeli na NPU daje 42–66 FPS (`docs/jeden-czy-dwa-modele.md` w MIN-40),
więc w pełnym potoku czas zajmują głównie śledzenie, detektor migania i kodowanie wideo.
GPU (`xpu` w ultralytics) jest w pełnym potoku wolniejsze niż NPU; przyczyna niesprawdzona.
Ten pomiar szedł przez `backend="auto"`, czyli DL Streamer w Dockerze (obraz był na laptopie),
nie przez OpenVINO z wycinkami; belka była liczona na całej klatce.
Bez oznaczeń klatek nie wiadomo, ile z różnicy w alarmach na `6s` i `4s` to usunięte fałszywe alarmy.

### Warianty belki i alarmu na Intelu (2.12.2026)

Core Ultra 7 165U, NPU, pełny `process_video` (zapis H.264 i JSON) na 24 surowych filmach
z `/srv/filmy/filmy_flat`, skrypt `scripts/pomiar_belki.py` (wariant = zmienne środowiskowe).
„Belka” = klatki z `lightbar_box_2d` / klatki z alarmem, suma po 24 filmach. „Bez alarmu” =
klatki, w których track ma detekcję belki `swiatla_wlaczone` (≤ 6 klatek), a nie ma alarmu.
FPS = suma klatek / suma czasu `process_video` (z wczytaniem modeli); „min” = najwolniejszy film.
FPS tego samego kodu `ov` wyszedł 33,1 w jednym przebiegu i 21,7 w drugim (inne procesy na
laptopie), więc różnice FPS poniżej ok. 10 nie są wynikiem wariantu.

| Wariant | Belka | % | Bez alarmu | Alarm 1 / 2 / 18s / 7s / 20s | Pierwszy 15s / 14s | FPS / min |
|---|---|---|---|---|---|---|
| `przed`: DL Streamer, alarm tylko z migania (zachowanie z 1.12) | 1391/2285 | 60,9 | 753 | 0 / 0 / 0 / 0 / 0 | 15 / 19 | 21,6 / 11 |
| `ov`: OpenVINO, wycinek ramka +15%, reszta jak `przed` | 1380/2277 | 60,6 | 761 | 0 / 0 / 0 / 0 / 0 | 15 / 19 | 21,7 / 17 |
| `ov` + wycinek `gora` | 1344/2220 | 60,5 | 744 | 0 / 0 / 3 / 0 / 0 | 15 / 19 | 30,5 / 18 |
| `ov` + `LIGHTBAR_CONF=0,15` | 1276/2230 | 57,2 | 806 | 0 / 0 / 0 / 0 / 0 | 15 / 19 | 32,7 / 20 |
| `ov` + ramka z migania | 1945/2277 | 85,4 | 761 | 0 / 0 / 0 / 0 / 0 | 15 / 19 | 35,2 / 27 |
| `ov` + tylko ramka z migania (bez ramek detektora) | 1836/2277 | 80,6 | 761 | 0 / 0 / 0 / 0 / 0 | 15 / 19 | 33,9 / 27 |
| `ov` + alarm z belki | 1705/2797 | 61,0 | 467 | 0 / 0 / 33 / 93 / 101 | 6 / 12 | 33,4 / 24 |
| `ov` + połówki migania | 1718/3021 | 56,9 | 436 | 0 / 0 / 30 / 56 / 151 | 11 / 17 | 34,0 / 23 |
| `ov` + model pojazdów Szymona | 996/1509 | 66,0 | 595 | 0 / 0 / 0 / 94 / 0 | 15 / 20 | 37,5 / 27 |
| **domyślne**: `ov` + alarm z belki + połówki + ramka z migania + EMA | **2199/3206** | **68,6** | **342** | 0 / 0 / 33 / 93 / 204 | 6 / 12 | 34,5 / 24,5 |
| domyślne + `MIN_BOX_FRAC=0,02` | 2234/3220 | 69,4 | 336 | 0 / 0 / 33 / 93 / 204 | 6 / 12 | 32,0 / 22 |
| domyślne + `MIN_BOX_FRAC=0,02` + `ON_FRAMES=2` | 2262/3251 | 69,6 | 313 | 0 / 0 / 34 / 95 / 205 | 5 / 11 | 30,0 / 20 |
| domyślne + model Szymona | 1591/2179 | 73,0 | 345 | 0 / 0 / 30 / 106 / 192 | 6 / 20 | 36,7 / 24 |
| domyślne + model Szymona, `VEHICLE_CONF=0,3` | 1567/2146 | 73,0 | 344 | 0 / 0 / 30 / 106 / 166 | 6 / 21 | 37,7 / 29 |

Nie zmierzone na 24 filmach: wycinek bez powiększania (`LIGHTBAR_UPSCALE=0`), detektor
zapasowy (`LIGHTBAR_FALLBACK=1`), belka co klatkę (`LIGHTBAR_EVERY=1`). Na 4s i 15s próbnie:
wycinek `gora` + bez powiększania + detektor zapasowy dał 4s 38 klatek z belką zamiast 15.

Pierwsza klatka z alarmem / liczba klatek z alarmem, `przed` (= wyniki z 1.12, identyczne)
i domyślne po zmianie:

| Film | przed | domyślne | Film | przed | domyślne | Film | przed | domyślne |
|---|---|---|---|---|---|---|---|---|
| 1 | – / 0 | – / 0 | 10s | 12 / 79 | 10 / 83 | 18s | – / 0 | 24 / 33 |
| 2 | – / 0 | – / 0 | 11s | 18 / 191 | 11 / 207 | 19s | 287 / 39 | 365 / 34 |
| 3s | 33 / 137 | 18 / 158 | 12s | 53 / 145 | 8 / 190 | 20s | – / 0 | 11 / 204 |
| 4s | 91 / 68 | 57 / 121 | 13s | 9 / 112 | 8 / 125 | 21s | 61 / 109 | 61 / 240 |
| 5s | 16 / 217 | 6 / 232 | 14s | 19 / 174 | 12 / 177 | 23s | 10 / 101 | 10 / 101 |
| 6s | 66 / 131 | 37 / 160 | 15s | 15 / 254 | 6 / 263 | 24s | 112 / 27 | 10 / 115 |
| 7s | – / 0 | 16 / 93 | 16s | 11 / 144 | 11 / 144 | najszybsza_w_historii | 303 / 32 | 434 / 68 |
| 8s | 10 / 127 | 10 / 208 | 17s | 21 / 138 | 9 / 150 | 9s | 63 / 60 | 60 / 100 |

Klatki „belka bez alarmu” per film, przed → domyślne: 7s 82 → 18, 20s 90 → 9,
24s 78 → 42, najszybsza_w_historii 142 → 45, 12s 53 → 6, 3s 37 → 20, 21s 42 → 21,
11s 32 → 18, 8s 38 → 4, 9s 28 → 17, 13s 30 → 20, 14s 9 → 30, 10s 4 → 17, pozostałe ≤ 16.

Decyzje z pomiaru:
- Backend: OpenVINO z wycinkami. Udział klatek z belką jest taki sam jak w DL Streamerze
  (60,6% wobec 60,9%), ale DL Streamer jest wolniejszy (najwolniejszy film 11 FPS, wcześniej
  6,5–10,8 FPS na krótkich filmach przez start kontenera). OpenVINO traci za to alarm na 19s
  (DL Streamer: pierwszy 287) i najszybsza_w_historii (303): małe, dalekie pojazdy.
- Wycinek `gora` i próg 0,15 nie zwiększyły liczby klatek z belką.
- Model pojazdów Szymona (`cae9565` w repo zespołu, YOLO11n, mAP50 0,922 na jego walidacji)
  nie jest domyślny: 0 alarmów na 3s, 4s, 5s, 6s (radiowozy na sygnale, `docs/belka-6s.jpg`),
  pierwszy alarm na 14s 20 zamiast 12, na 21s 101 zamiast 61, na 24s 95 zamiast 10.
- `MIN_BOX_FRAC=0,02` i `ON_FRAMES=2` przesuwają pierwszy alarm o najwyżej 1 klatkę.
- Ramka z migania bywała na światłach stop (6s, kl. 37–46, auto ucięte krawędzią kadru),
  więc jej środek musi leżeć w górnych 25% ramki pojazdu. Po tej zmianie w domyślnych
  2214 ramkach belki 62 mają środek niżej niż 25% wysokości pojazdu, z tego 20 na 23s i 13 na 3s
  z detektora belki (tak samo jak w `ov`).

![7s: karetka z niebieską belką, alarm z belki i ramka belki od kl. 16](docs/belka-7s.jpg)

![20s: karetka w słońcu, alarm od kl. 11 (wcześniej brak)](docs/belka-20s.jpg)

![6s: radiowóz od tyłu, ramka belki na dachu](docs/belka-6s.jpg)

18s nie ma oznaczeń. Po zmianie ma 33 klatki alarmu (kl. 24–56) na karetce; alarm dają
niezależnie alarm z belki (33 klatki) i połówki migania (30 klatek). Z klatek nie da się
rozstrzygnąć, czy belka świeci:

![18s: karetka, alarm od kl. 24 po zmianie, stan belki niepewny](docs/belka-18s.jpg)

### Model z internetu: EVdet (2.12.2026)

Źródło: https://github.com/PeterLoukas/Autonomous-Vehicle-Detection, licencja MIT (plik `LICENSE`),
commit `41349d6` (2026-09-21), plik `weights/best.pt` w repozytorium. Artykuł: Loukas, Bassir,
Amanatiadis, „YOLOv8-EVdet”, 2026, DOI 10.1177/17298806261486243. Model YOLOv8m uczony na
13 953 klatkach z nagrań kamer samochodowych z YouTube; autorzy używają `imgsz=1024`.
Repozytorium ma 0 gwiazdek i jednego autora. `best.pt` (sha256 `37fb714a…4fdba8ad`) przed
wczytaniem sprawdzony `pickletools` (tylko klasy `torch` i `ultralytics`), wczytany i
wyeksportowany w osobnym środowisku poza repo (`~/Documents/GitHub/modele-zewnetrzne/evdet/`,
tam `ZRODLO.md` z pełnymi sumami). Eksport OpenVINO FP16 w dwóch rozmiarach wejścia:
`models/evdet-640_openvino_model` i `models/evdet-1024_openvino_model`, po 51,7 MB.
Katalogów nie ma w git (rozmiar); trzeba je odtworzyć wg `ZRODLO.md` albo skopiować.

Mapowanie klas EVdet na klasy `pojazdy-legion` (`VEHICLE_NAME_MAP` w `app/pipeline.py`,
dopasowanie po fragmencie nazwy z `metadata.yaml`; klasy bez dopasowania są pomijane):

| id EVdet | nazwa | nasza klasa |
|---|---|---|
| 0 | police force | 0 policja |
| 1 | emergency medical services | 2 pogotowie |
| 2 | car | 4 zwykly |
| 3 | motorcycle | 4 zwykly |
| 4 | fire department | 1 straz_pozarna |
| 5 | bus | 4 zwykly |
| 6 | rescue vehicle | 3 inne_sluzby |
| 7 | truck | 4 zwykly |
| 8 | military vehicle | 4 zwykly (w danych EVdet to pojazdy wojskowe bez sygnałów) |

Model pojazdów może mieć wejście 640 albo 1024; `PojazdyDetector` bierze `imgsz` z
`metadata.yaml` modelu. Mapowanie działa w backendzie OpenVINO (domyślny w trybie `pojazdy`);
DL Streamer (`POJAZDY_AUTO_BACKEND=auto`) bierze klasy modelu bez mapowania. W UI: pozycje
„EVdet (internet, 640)” i „EVdet (internet, 1024)” na liście „Model pojazdów”.

Pomiar: Core Ultra 7 165U, NPU, `scripts/pomiar_belki.py` z ustawieniami domyślnymi,
24 filmy z `/srv/filmy/filmy_flat`, zmienia się tylko `VEHICLE_MODEL`. Wiersz Legion
z tego samego przebiegu jest identyczny z wierszem „domyślne” w tabeli wyżej. Komórka:
pierwsza klatka z alarmem / klatki z alarmem („–” = brak alarmu).

| Film | Legion | EVdet 640 | EVdet 1024 |
|---|---|---|---|
| 1 | – / 0 | – / 0 | – / 0 |
| 2 | – / 0 | – / 0 | – / 0 |
| 3s | 18 / 158 | 24 / 145 | 23 / 144 |
| 4s | 57 / 121 | 16 / 146 | 21 / 157 |
| 5s | 6 / 232 | 26 / 114 | 24 / 141 |
| 6s | 37 / 160 | – / 0 | – / 0 |
| 7s | 16 / 93 | 14 / 98 | 14 / 97 |
| 8s | 10 / 208 | 10 / 208 | 11 / 207 |
| 9s | 60 / 100 | 74 / 85 | 67 / 85 |
| 10s | 10 / 83 | 10 / 74 | 22 / 53 |
| 11s | 11 / 207 | 101 / 98 | 227 / 49 |
| 12s | 8 / 190 | 8 / 190 | 8 / 177 |
| 13s | 8 / 125 | 9 / 101 | 9 / 85 |
| 14s | 12 / 177 | 95 / 3 | – / 0 |
| 15s | 6 / 263 | 36 / 219 | 56 / 212 |
| 16s | 11 / 144 | 52 / 103 | 75 / 80 |
| 17s | 9 / 150 | 12 / 147 | 29 / 130 |
| 18s | 24 / 33 | 24 / 33 | 54 / 3 |
| 19s | 365 / 34 | 365 / 34 | 87 / 66 |
| 20s | 11 / 204 | 19 / 137 | 11 / 180 |
| 21s | 61 / 240 | 201 / 68 | 150 / 84 |
| 23s | 10 / 101 | 8 / 103 | 8 / 103 |
| 24s | 10 / 115 | 54 / 85 | 52 / 51 |
| najszybsza_w_historii | 434 / 68 | – / 0 | – / 0 |
| Klatki z alarmem, suma | 3206 | 2191 | 2104 |
| Belka / alarm | 2199/3206 (68,6%) | 1619/2191 (73,9%) | 1411/2104 (67,1%) |
| FPS łącznie / najwolniejszy film | 35,5 / 28,0 | 16,4 / 12,7 | 8,5 / 6,2 |

FPS = suma klatek / suma czasu `process_video` (z wczytaniem modeli i zapisem wideo). Na
laptopie działały w tym czasie dwa inne procesy Streamlit (ok. 45% i 20% jednego rdzenia).

Decyzja: domyślnym modelem pojazdów zostaje Legion. EVdet daje wcześniejszy pierwszy alarm
na 4s (16 i 21 zamiast 57), a EVdet 1024 na 19s (87 zamiast 365); na 7s i 23s o 2 klatki
wcześniej. Pierwszy alarm jest później na 14 z 22 filmów ze służbą (EVdet 640) i na 15 z 22
(EVdet 1024); na 6s, 14s (1024) i najszybsza_w_historii nie ma go wcale, na 11s, 21s, 24s
pojawia się 42–216 klatek później. EVdet (YOLOv8m) jest 2–4 razy wolniejszy
od Legiona (YOLO11n). Fałszywych alarmów na 1.mp4 i 2.mp4 nie ma w żadnym wariancie.

### Stan

| Element | Stan |
|---|---|
| Pipeline MP4 → wideo z ramkami i FPS + JSONL | działa na Macu M1 (CPU, PyTorch i OpenVINO) |
| Śledzenie ByteTrack, numer na wideo | działa |
| Detektor migania, `lightbar_box_2d` | działa; połówki obszaru i ramka z migania od 2.12.2026; progi dobrane na oko, bez oznaczeń klatek |
| Detektor belki (ONNX, PT, OpenVINO) | wpięty; alarm z belki (domyślny) daje alarm na 7s i 20s (wcześniej brak), wcześniejszy pierwszy alarm na 13 filmach, późniejszy na 19s i najszybsza_w_historii (tabela wyżej) |
| OpenVINO na laptopie z Intelem (CPU, iGPU `xpu`, NPU) | działa; domyślny backend trybu `pojazdy`; NPU 34,5 FPS łącznie na 24 filmach, najwolniejszy film 24,5 |
| Pomiar TTAL, F1, odsetka fałszywych alarmów na oznaczonych nagraniach | niezrobione, brak oznaczeń klatek |
| Tryb `pojazdy` (śledzenie na `pojazdy-legion`, belka na wycinkach służb) | domyślny; uruchomiony na 5 surowych filmach na Intelu (NPU, GPU, CPU) |
| Tryb `coco` (dawny silnik) | zapas za `POJAZDY_TRYB=coco`, uruchomiony na tych samych filmach |
| `lightbar_box_2d` z detekcji belki albo z migania | 2199 z 3206 klatek z alarmem (68,6%) na 24 filmach, wcześniej 1391 z 2285 |
| Backend DL Streamer w trybie `pojazdy` | zapas (`POJAZDY_AUTO_BACKEND=auto`); uruchomiony na Intelu na 24 filmach (wiersz `przed`), wolniejszy niż OpenVINO (najwolniejszy film 11 FPS) |
| Model pojazdów Szymona (`pojazdy-szymon-n640-20261201`, YOLO11n) | w `models/`, nie domyślny: 0 alarmów na 3s, 4s, 5s, 6s (tabela wyżej) |
| Detektor belki Szymona (`lightbar-szymon-n640-20261201`) | w `models/` do porównań (`LIGHTBAR_MODEL`, argument `lightbar_model`); nie mierzony w potoku |
| Daleko i małe pojazdy (4s tunel, 21s, 19s, najszybsza_w_historii) | pierwszy alarm nadal późno; do zrobienia: drugie przejście detektora na kafelkach |
| Model pojazdów EVdet z internetu (640, 1024) | wybieralny (`VEHICLE_MODEL`, UI), nie domyślny: późniejszy pierwszy alarm na 14 (640) i 15 (1024) z 22 filmów ze służbą, 16,4 i 8,5 FPS na NPU |
| Testy `uv run pytest` | 75 testów bez modeli |

Znane ograniczenia: `pojazdy-legion` rozpoznaje klasę `zwykly` słabo (mAP50 0,26), więc
część zwykłych aut ze światłami stop dostaje typ służby i przechodzi bramkę; lampy w grillu lub zderzaku (poniżej górnych 40% ramki) nie są
brane pod uwagę; światła stop małych aut obok radiowozu dają pojedyncze fałszywe alarmy.

## Interfejs (Streamlit)

Plik `app.py`. Wybór nagrania MP4 (upload do 200 MB albo ścieżka lokalna), analiza
lokalna, odtwarzacz wyniku, metryki, wykresy po klatkach, podgląd JSON jednej klatki,
pobieranie MP4 i JSON.

```bash
uv sync
uv run streamlit run app.py
```

Silnik wybiera model pojazdów z panelu bocznego (zmienna `POJAZDY_SILNIK` nie jest już czytana):

| Model pojazdów | Silnik | Tryb | Katalog modelu |
|---|---|---|---|
| Szymon 4070 (nowy), domyślny | `pipeline` | `pojazdy` | `models/pojazdy-szymon-n640-20261201_openvino_model` |
| Legion | `pipeline` | `pojazdy` | `models/pojazdy-legion-n640-20261201_openvino_model` |
| YOLO26n 512, 4 klasy (silnik Kuby) | `intel_pipeline` | n/d | `models/yolo26n-512px-40ep_openvino_model` |
| COCO yolo11n (dawny tryb) | `pipeline` | `coco` | brak |

Model belki: Legion (domyślny, `models/lightbar-legion-n640-20261201_openvino_model`),
Szymon 4070 (nowy, `models/lightbar-szymon-n640-20261201_openvino_model`) albo Brak (`"brak"`).
Domyślny model pojazdów to stała `DOMYSLNY_MODEL_POJAZDOW` na górze `app.py`.
Opcje bez katalogu na dysku mają w liście dopisek „(brak pliku)”, a uruchomienie jest zablokowane
z komunikatem. Przy silniku Kuby selectbox belki, oba progi i przełącznik alarmu są wyłączone
(belka z tego samego modelu, progi w kodzie silnika); w trybie COCO wyłączony jest model belki.

Pozostałe ustawienia: urządzenie AUTO/CPU/GPU/NPU (domyślnie NPU tylko gdy
`openvino.Core().available_devices` go zawiera, inaczej CPU; sprawdzane raz), próg pewności
pojazdów (0,20), próg belki (0,25), krok 0,05, przełącznik „Alarm z detekcji belki (bez
potwierdzenia migania)” (domyślnie włączony).

Źródło nagrania: „Film testowy” (domyślne; pliki `*.mp4` z katalogu `POJAZDY_FILMY_DIR`,
domyślnie `/srv/filmy/filmy_flat`, sortowanie naturalne, miniatura pierwszej klatki; gdy katalogu
nie ma, UI pokazuje komunikat), „Wgraj plik”, „Ścieżka lokalna”.

Wywołanie `pipeline`: `process_video(src, mp4, json, device, callback, vehicle_model=...,
lightbar_model=..., vehicle_conf=..., lightbar_conf=..., tryb=..., alarm_z_belki=...)`.
Gdy `inspect.signature` pokazuje, że silnik tych argumentów nie ma, UI ustawia na czas wywołania
(pod `threading.Lock`) zmienne `VEHICLE_MODEL`, `LIGHTBAR_MODEL`, `POJAZDY_TRYB`, `VEHICLE_CONF`,
`LIGHTBAR_CONF`, `POJAZDY_ALARM_Z_BELKI` (1/0) i pokazuje ostrzeżenie, że progi mogą nie zadziałać.
`intel_pipeline` dostaje tylko 5 argumentów kontraktu:
`process_video(wejscie, wyjscie_mp4, wyjscie_json, urzadzenie, callback)`.
Klucze rekordu inne niż `emergency_active` i `vehicles` czyta przez `.get()`:
`strobe_energy` (wykres energii błysków) i `backend` (podpis pod alarmem). Gdy ich nie ma,
UI ich nie pokazuje. Plik JSON dla jury ma tylko `emergency_active` i `vehicles`.

Zapamiętanie ustawień przebiegu:

- pobierane pliki nazywają się `<film>__<model-pojazdow>__<model-belki>__<urzadzenie>__p<prog>`
  (`.mp4`, `.json`), np. `15s__legion__legion__cpu__p030.mp4`;
- `przebieg.json` zawiera modele ze ścieżkami, progi, przełącznik alarmu z belki, urządzenie, silnik,
  tryb, FPS, liczbę klatek, klatek z alarmem i z belką, pierwszą klatkę alarmu i datę;
- tabela „Porównanie przebiegów” (sesja Streamlit) dostaje wiersz po każdym przebiegu; przycisk
  „Wyczyść porównanie” ją zeruje.

![Wybór modeli i porównanie przebiegów, 1440 px](docs/ui/wybor-modeli-1440.png)

Zrzut: `15s.mp4`, Legion/Legion, CPU, progi pojazdów 0,3 i 0,5. Silnik na tej gałęzi nie przyjmuje
jeszcze argumentów modeli i progów, więc oba przebiegi dały 254 z 269 klatek z alarmem (progi nie
zadziałały), FPS 4,25 i 5,82.

Co pokazuje po analizie:

- komunikat alarmu tekstem: liczba klatek z alarmem i czas pierwszego (z FPS pliku wynikowego),
- 5 metryk: średni FPS potoku, czas na klatkę (1000/FPS), klatki z alarmem, klatki z ramką belki,
  maksymalna pewność detekcji,
- wideo z ramkami i suwak klatki z JSON tej klatki (wynik trzymany w `st.session_state`,
  suwak nie czyta MP4 ponownie),
- wykres alarmu po klatkach i wykres pewności (oraz energii błysków, jeśli silnik ją zwraca),
- w panelu bocznym: obciążenie CPU/RAM z `psutil` z chwili odświeżenia strony (ustawienia modeli, progów i urządzenia opisane wyżej).

- podgląd klatki z suwaka: wybrana klatka z wynikowego MP4 z ramkami z jej rekordu (`box_2d`
  czerwony przy alarmie, niebieski bez; `lightbar_box_2d` żółty), jako `<img>` z opisowym `alt`;
  MP4 trafia raz do pliku tymczasowego, wynik jest w cache po (id wyniku, numer klatki);
- FPS potoku z `process_video.last_run["avg_fps"]` (klatki / czas całego przetwarzania: start modelu,
  detekcja, rysowanie, zapis); napis na wideo to średnia krocząca samej pętli, więc bywa wyższy;
- urządzenie faktycznie użyte (`last_run["device"]`) obok wybranego oraz stan przełącznika „Alarm
  z detekcji belki” w podpisie pod wynikiem. Przełącznik jest domyślnie włączony (decyzja zespołu);
  wyłączenie = alarm tylko z migania (definicja z kartki zadania).

![Podgląd klatki z ramkami, 1440 px](docs/ui/podglad-klatki-1440.png)

Zrzut: `15s.mp4`, Legion/Legion, CPU, klatka 6 (alarm, ramka pojazdu czerwona, belki żółta).

### Test zbiorczy „Wszystkie filmy”

Osobna sekcja pod wyborem nagrania. Przycisk uruchamia bieżące ustawienia z panelu po kolei na
wszystkich `*.mp4` z `POJAZDY_FILMY_DIR` (pasek „Film k z N”). Silnik zawsze zapisuje wideo, więc
każdy film idzie do katalogu tymczasowego, usuwanym po filmie. Oczekiwania są w słowniku
`OCZEKIWANIA` na górze `app.py`: `1.mp4` i `2.mp4` = brak służb (alarm to „fałszywy alarm”),
`18s.mp4` = nieznane (bez oceny), reszta = służba na sygnale od początku.

| Ocena | Warunek |
|---|---|
| OK | służba: pierwszy alarm najpóźniej 0,5 s od początku filmu (TTAL); brak służb: 0 alarmów |
| późno | służba: pierwszy alarm po 0,5 s |
| brak | służba: ani jednego alarmu |
| fałszywy alarm | brak służb, a są alarmy |

Tabela: film, klatki, klatki z alarmem, % alarmu, pierwszy alarm (klatka i sekundy), klatki
z belką, FPS, oczekiwane, ocena. Nad nią: liczba OK / późno / brak / fałszywy alarm, mediana TTAL
(filmy ze służbą), średni FPS. Dla silnika Kuby dochodzi kolumna „Śr. szerokość box_2d / kadr”.
CSV do pobrania ma ustawienia w nazwie (`wszystkie-filmy__<model>__<belka>__<urzadzenie>__p<prog>.csv`),
a do tabeli „Porównanie przebiegów” trafia wiersz „wszystkie filmy”.

![Test zbiorczy na 7 filmach z katalogu wyników, CPU, 1440 px](docs/ui/test-zbiorczy-1440.png)

Zrzut: katalog `local-AI-la-policija/wyniki` (7 filmów, filmy z naniesionymi starymi ramkami, test
samego UI), Legion/Legion, CPU, próg 0,25: 4 OK, 3 późno, mediana TTAL 0,36 s, średni FPS 7,6.

Silnik Kuby (YOLO26n 512) na `15s.mp4`, CPU: średnia szerokość `box_2d` = 0,60 szerokości kadru
(292 ramki w 269 klatkach), czyli ramki obejmują większą część kadru, a nie sam pojazd.

`.streamlit/config.toml` ma `[client] toolbarMode = "viewer"` (bez przycisku „Deploy”).

Sygnał dźwiękowy jest domyślnie wyłączony. Po włączeniu gra raz, po zakończeniu analizy
z alarmem, nie przy ruchu suwakiem. Pliki robocze leżą w katalogu tymczasowym, usuwanym
zaraz po odczytaniu wyników; wideo i JSON zostają w pamięci sesji.

Motyw w `.streamlit/config.toml`, bez własnego CSS. Kontrast (WCAG, obliczony z luminancji):

| Para | Stosunek |
|---|---|
| tekst `#E8EDF3` na tle `#0F141C` | 15,7:1 |
| tekst na tle drugorzędnym `#1A222E` | 13,6:1 |
| biały tekst na akcencie `#1C74D4` (przycisk) | 4,67:1 |
| akcent `#1C74D4` na tle `#0F141C` | 3,96:1 |
| czerwień alarmu `#FF6B6B` na `#0F141C` | 6,65:1 |

Odstępstwo: akcent jako kolor tekstu na ciemnym tle (wartość suwaka) ma 3,96:1, poniżej 4,5:1.
Jaśniejszy akcent dawałby biały tekst na przycisku poniżej 4,5:1; oba progi naraz są
przy tym tle nieosiągalne.

![Stan pusty, 1440 px](docs/ui/pusty-1440.png)

![Wynik analizy 15s.mp4, 1440 px](docs/ui/wynik-1440.png)

![Wynik analizy 15s.mp4, 390 px](docs/ui/wynik-390.png)

Zrzuty: silnik `intel_pipeline`, OpenVINO CPU, MacBook Air M1. Na GPU i NPU interfejs nie był sprawdzany.
