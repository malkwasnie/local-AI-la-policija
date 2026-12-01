# local-AI-la-policija
We created a local AI that detects emergenecy vehicle in real-time - hackathon BCM 2026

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
| `pojazdy` (domyślny) | `pojazdy-legion-n640-20261201`, wszystkie 5 klas | głosowanie klas tracku z tego samego detektora | tylko na wycinkach tracków służb (klasy 0–3), co 2 klatki | miganie + typ służby; klasa 4 `zwykly` nigdy |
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
`lightbar_box_2d` jest tylko wtedy, gdy detektor belki dał na tym pojeździe ramkę
`swiatla_wlaczone` w ostatnich `LIGHTBAR_TTL` (6) klatkach; ramka jest przesuwana razem
z ramką pojazdu. Bez detekcji pole jest pominięte. `process_video` zapisuje do pliku JSON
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
            warunek: typ służby (klasa 4 nigdy), histereza per track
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
6. `lightbar_box_2d`: tylko ramka z detektora belki (klasa `swiatla_wlaczone`). Ramka pikseli
   o największym odchyleniu maski migającego koloru (`FlashResult.lightbar_box`) jest liczona,
   ale nie trafia do wyniku.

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
Na testowanych filmach nie zmienił liczby klatek z alarmem; daje ciaśniejszą `lightbar_box_2d`.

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
| `LIGHTBAR_EVERY`, `LIGHTBAR_CONF`, `LIGHTBAR_TTL` | 2, 0,25, 6 | detektor belki: co ile klatek, próg, ile klatek pamiętać ramkę |
| `SERVICE_EVERY`, `SERVICE_CONF`, `SERVICE_MATCH_IOU` | 1, 0,25, 0,3 | detektor służb: co ile klatek, próg, IoU dopasowania do tracku |
| `SERVICE_VOTES`, `SERVICE_SHARE` | 30, 0,5 | głosowanie typu: ile trafień, udział klas służb |
| `LIGHTBAR_GATE_CONF`, `LIGHTBAR_GATE_S` | 0,5, 1,5 | tryb `coco`, furtka bez typu służby: pewność `swiatla_wlaczone`, jak długo ważna [s] |
| `DEBUG_FLASH` | brak | `1` wypisuje oceny kolorów per track na stderr |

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
Bez oznaczeń klatek nie wiadomo, ile z różnicy w alarmach na `6s` i `4s` to usunięte fałszywe alarmy.

### Stan

| Element | Stan |
|---|---|
| Pipeline MP4 → wideo z ramkami i FPS + JSONL | działa na Macu M1 (CPU, PyTorch i OpenVINO) |
| Śledzenie ByteTrack, numer na wideo | działa |
| Detektor migania, `lightbar_box_2d` | działa, progi dobrane na 5 filmach na oko |
| Detektor belki (ONNX, PT, OpenVINO) | wpięty, wpływ na alarm na testowanych filmach zerowy |
| OpenVINO na laptopie z Intelem (CPU, iGPU `xpu`, NPU) | działa; NPU 20–25 FPS całego potoku (tabela wyżej) |
| Pomiar TTAL, F1, odsetka fałszywych alarmów na oznaczonych nagraniach | niezrobione, brak oznaczeń klatek |
| Tryb `pojazdy` (śledzenie na `pojazdy-legion`, belka na wycinkach służb) | domyślny; uruchomiony na 5 surowych filmach na Intelu (NPU, GPU, CPU) |
| Tryb `coco` (dawny silnik) | zapas za `POJAZDY_TRYB=coco`, uruchomiony na tych samych filmach |
| `lightbar_box_2d` tylko z detekcji belki | działa; na `15s.mp4` pole jest w 167 z 254 klatek z alarmem |
| Backend DL Streamer w trybie `pojazdy` | śledzi `pojazdy-legion`, belka na całej klatce (bez wycinków); testy na JSONL przechodzą, na sprzęcie niezweryfikowany |
| Testy `uv run pytest` | 48 testów bez modeli |

Znane ograniczenia: `pojazdy-legion` rozpoznaje klasę `zwykly` słabo (mAP50 0,26), więc
część zwykłych aut ze światłami stop dostaje typ służby i przechodzi bramkę; lampy w grillu lub zderzaku (poniżej górnych 40% ramki) nie są
brane pod uwagę; światła stop małych aut obok radiowozu dają pojedyncze fałszywe alarmy.
