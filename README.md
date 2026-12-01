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
uv run python -m app.pipeline WIDEO.mp4 --out wynik.mp4 --json wynik.jsonl \
    --vehicle-model ../modele-lightbar/yolo11n.pt \
    --lightbar ../modele-lightbar/lightbar-legion-n640-20261201_openvino_model \
    --openvino --device CPU
```

| Opcja | Znaczenie |
|---|---|
| `WIDEO.mp4` | plik wejściowy |
| `--out` | wideo wynikowe (mp4v) z ramkami i FPS |
| `--json` | JSONL, jeden wiersz na klatkę |
| `--device CPU\|GPU\|NPU` | urządzenie; z OpenVINO mapowane na `cpu`/`xpu`/`npu` (ultralytics 8.4), bez OpenVINO: `cpu`, `mps` (Mac), `0` (CUDA) |
| `--vehicle-model` | detektor pojazdów: `.pt`, `.onnx` albo katalog `*_openvino_model`; domyślnie `yolo11n.pt` (pobierany przez ultralytics, gdy go nie ma) |
| `--lightbar` | opcjonalny detektor belki świetlnej: `.pt`, `.onnx` albo katalog OpenVINO; brak pliku = tylko detektor migania |
| `--service-model` | opcjonalny detektor pojazdów służb (YOLO11n, klasy `0 policja`, `1 straz_pozarna`, `2 pogotowie`, `3 inne_sluzby`, `4 zwykly`); z nim alarm wymaga typu służby albo świecącego lightbara, bez niego zachowanie jak dotąd |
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

### Architektura

```
klatka -> YOLO11n COCO (car, motorcycle, bus, truck) + ByteTrack (track_id)
       -> [co 2 klatki] detektor belki, [co klatkę, opcjonalnie] detektor służb
       -> app/decision.py: Decider.step(...)
            przypisanie belki do pojazdu (środek w górnych 60% ramki), głosy typu po IoU,
            app/flash.py: historia kolorów górnej części pojazdu, ocena migania 0..1,
            tłumienie (odbicia, zasłonięcia, poświata, krawędź, podwójne ramki),
            warunek typu służby, histereza per track
       -> rekord JSONL + aktywne pojazdy -> rysowanie i zapis (app/pipeline.py)
```

Podział modułów:

| Plik | Zawartość |
|---|---|
| `app/pipeline.py` | CLI, wczytanie modeli (ultralytics, OpenVINO), śledzenie, uruchamianie detektorów co N klatek, rysowanie, zapis wideo i JSONL |
| `app/decision.py` | cała logika decyzji, bez ultralytics (tylko cv2, numpy, stdlib, `app.flash`); ten sam kod może wołać wariant DL Streamer |
| `app/flash.py` | detektor migania w czasie |

Interfejs `app/decision.py`:

```python
d = Decider(fps, width, height, use_service=False)
rec, active = d.step(frame_bgr, tracks, confs, lb_dets, service_dets)
# tracks: {track_id: [x1, y1, x2, y2]}, confs: {track_id: pewnosc}
# lb_dets, service_dets: [(box, klasa, pewnosc)] albo None = detektor nie dzialal w tej klatce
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
6. `lightbar_box_2d`: ramka z detektora belki (klasa `swiatla_wlaczone`), a gdy jej brak,
   ramka pikseli o największym odchyleniu standardowym maski migającego koloru w oknie
   (próg 50% maksimum).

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

### Typ pojazdu (`--service-model`)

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
| `VEHICLE_CONF`, `IMGSZ` | 0,25, 640 | próg i rozmiar wejścia YOLO |
| `LIGHTBAR_EVERY`, `LIGHTBAR_CONF`, `LIGHTBAR_TTL` | 2, 0,25, 6 | detektor belki: co ile klatek, próg, ile klatek pamiętać ramkę |
| `SERVICE_EVERY`, `SERVICE_CONF`, `SERVICE_MATCH_IOU` | 1, 0,25, 0,3 | detektor służb: co ile klatek, próg, IoU dopasowania do tracku |
| `SERVICE_VOTES`, `SERVICE_SHARE` | 30, 0,5 | głosowanie typu: ile trafień, udział klas służb |
| `LIGHTBAR_GATE_CONF`, `LIGHTBAR_GATE_S` | 0,5, 1,5 | furtka bez typu służby: pewność `swiatla_wlaczone`, jak długo ważna [s] |
| `DEBUG_FLASH` | brak | `1` wypisuje oceny kolorów per track na stderr |

### Wyniki na MacBooku Air M1 (CPU, 8 GB)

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

### Stan

| Element | Stan |
|---|---|
| Pipeline MP4 → wideo z ramkami i FPS + JSONL | działa na Macu M1 (CPU, PyTorch i OpenVINO) |
| Śledzenie ByteTrack, numer na wideo | działa |
| Detektor migania, `lightbar_box_2d` | działa, progi dobrane na 5 filmach na oko |
| Detektor belki (ONNX, PT, OpenVINO) | wpięty, wpływ na alarm na testowanych filmach zerowy |
| Testy `uv run pytest` | 24 testy bez modeli (sztuczne klatki numpy, podstawione detekcje) |
| OpenVINO na laptopie z Intelem (CPU, iGPU `xpu`, NPU) | niezweryfikowane |
| Pomiar TTAL, F1, odsetka fałszywych alarmów na oznaczonych nagraniach | niezrobione, brak oznaczeń klatek |
| Detektor typu pojazdu (`--service-model`) | wpięty, testy jednostkowe przechodzą; nieuruchomiony na filmach, bo dysk `/Volumes/filmy` z modelem i filmami odłączył się przed pomiarem; tabela wyników wyżej jest bez tej opcji |

Znane ograniczenia: lampy w grillu lub zderzaku (poniżej górnych 40% ramki) nie są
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
pojazdów (0,30), próg belki (0,25), krok 0,05, przełącznik „Alarm z detekcji belki (bez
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
