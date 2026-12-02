# local-AI-la-policija

Lokalny system wykrywania pojazdów uprzywilejowanych (policja, straż pożarna, pogotowie) w filmach MP4. Działa bez chmury na OpenVINO (dwa modele YOLO11n), opcjonalnie z detekcją w potoku Intel DL Streamer; projekt hackathonowy BCM 2026. Silnik czyta film, rysuje ramki, zapisuje MP4 z adnotacjami oraz JSON z decyzją `emergency_active` dla każdej klatki.

Gałąź `wersja-polaczona` to `test-jakub-pipeline-v2-1280` (commit `b93f484`) z dołożonymi elementami gałęzi `wersja-z-rana-v2` (sekcja „Połączenie z gałęzią `wersja-z-rana-v2`”). Gałąź `test-jakub-pipeline-v2-1280` wychodzi z `test-jakub-pipeline-v2` (commit `8828b83`). Model 1280 px pochodzi z gałęzi `model-yolo11-pojazdy-1280px` (commit `9ce7d9dd`). Silnik OpenVINO czyta modele i progi ze zmiennych środowiskowych (tabela poniżej; refaktor w commicie `0b186d6`).

## Jak działa silnik

Plik `intel_pipeline.py`, funkcja `process_video`. Kroki dla każdej klatki:

1. Dekodowanie klatki z MP4 (OpenCV). Klatki są kodowane do wynikowego MP4 przez FFmpeg z `imageio-ffmpeg` (libx264, preset `ultrafast`), dźwięk jest kopiowany z oryginału jako AAC.
2. Detekcja pojazdów co 2. klatkę (klatki o parzystym numerze). Model pojazdów daje klasy `policja`, `straz_pozarna`, `pogotowie`; klasy `inne_sluzby` i `zwykly` są odrzucane. Wynik przechodzi przez NMS (IoU 0,55). Przy wejściu modelu węższym niż 1024 px (`PIPELINE_ZOOM=auto`) silnik robi drugie przejście na wycinku 10–90% szerokości i 15–80% wysokości kadru, z niższym progiem (`VEHICLE_CONF_ZOOM`). Wyniki obu przejść łączy NMS (IoU 0,50).
3. Śledzenie KLT (Lucas–Kanade) między detekcjami. Dla każdego pojazdu silnik wybiera do 40 punktów charakterystycznych i przesuwa ramkę o medianę przesunięcia punktów. Nowa detekcja z IoU co najmniej 0,25 względem przewidzianej ramki jest uśredniana z przewidywaniem (0,65 detekcja, 0,35 przewidywanie). Ścieżka bez nowej detekcji żyje 0,35 s (rysowana tylko, gdy przepływ jest poprawny) i jest usuwana po 0,65 s. Ramki większe niż 60% kadru są pomijane. Klasa ścieżki pochodzi z głosowania: każda detekcja dodaje swoją pewność do sumy swojej klasy, a obecna klasa ścieżki liczy się z mnożnikiem 1,25.
4. ROI belki. Model belki działa na tym samym widoku co pojazdy (`LIGHTBAR_MODE=kadr`, tylko gdy w widoku jest pojazd służb) albo na wycinkach maksymalnie 3 pojazdów (`wycinki`). Gdy model belki (`LIGHTBAR_MODEL`, klasy `swiatla_wlaczone`, `swiatla_wylaczone`) znajdzie belkę w górnych 65% ramki pojazdu, silnik zapamiętuje jej położenie względem ramki pojazdu. Bez detekcji belki ROI to górne 25% ramki pojazdu (od 20% do 80% szerokości). `ROOF_ROI` ustala, czy takie zgadnięte ROI może dać alarm: `luzny` (domyślnie) na zwykłych progach, `ostry` dopiero przy amplitudzie co najmniej 95 i poziomie górnym co najmniej 175, `brak` nigdy.
5. Analiza migania w HSV na ROI belki. ROI jest próbkowane do około 32x64 px. Piksele czerwone (odcień do 10 lub od 170) i niebieskie (95–135) o nasyceniu powyżej progu liczą się jako światło; biały odblask (nasycenie poniżej 85, jasność powyżej 235) jest wykluczany. Próg nasycenia wynosi `140 - 100 * czułość`. ROI dzieli się na lewą i prawą połowę, a poziom jasności to średnia z górnych 5% pikseli każdej połowy. Z historii 1,8 s silnik liczy amplitudę (percentyl 90 minus percentyl 15) i narastania sygnału. Próg amplitudy wynosi `55 - 40 * czułość`, a poziom górny musi być co najmniej 80. Okres między narastaniami musi mieścić się w 0,10–1,1 s.
6. Decyzja. Pojazd jest aktywny, gdy w ostatnich 0,75 s od powtórzonego narastania wykryto miganie albo gdy model belki dał u niego klasę `swiatla_wlaczone` co najmniej 3 razy w ostatniej sekundzie. Pojazd, u którego model belki widział `swiatla_wylaczone` i ani razu `swiatla_wlaczone`, nie dostaje alarmu (`LIGHTBAR_STATE=nigdy`, domyślnie; inne wartości w tabeli zmiennych). `emergency_active` jest prawdą, gdy aktywny jest co najmniej jeden pojazd. Aktywny pojazd ma czerwoną ramkę. Nieaktywny pojazd służb jest rysowany (zielona ramka) tylko wtedy, gdy model belki wykrył u niego belkę albo gdy jego alarm skończył się mniej niż 0,8 s temu. `DRAW_UNCONFIRMED=1` rysuje wszystkie wykryte pojazdy służb.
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

Skrypt tworzy `.venv`, instaluje `requirements.txt` i uruchamia Streamlit na `127.0.0.1` (konfiguracja motywu w `.streamlit/config.toml`). W interfejsie wybierz plik MP4 (wgranie albo ścieżka lokalna), urządzenie (`AUTO`, `NPU`, `GPU`, `CPU`), silnik potoku i kliknij **Uruchom analizę wideo**. W trakcie analizy strona pokazuje podgląd klatek, JSON bieżącej klatki, zmierzone obciążenie CPU, RAM, NPU i iGPU oraz wizualizację sygnalizacji świetlnej zależną od `emergency_active`. Po analizie: 5 metryk, wideo, inspektor klatek JSON (suwak albo auto-odtwarzanie), wykres alarmu i wykres energii pulsowania. Film z ramkami i JSON można odtworzyć lub pobrać ze strony. Plik nie jest wysyłany do chmury.

Wymagania: Python 3.11 lub nowszy, `venv`, pakiety z `requirements.txt`. Systemowy `ffmpeg` nie jest potrzebny: kod używa binarki z pakietu `imageio-ffmpeg`.

Dostęp z innych komputerów w sieci lokalnej (domyślnie aplikacja słucha tylko na `127.0.0.1`):

```bash
APP_ADDRESS=0.0.0.0 APP_PORT=8530 ./start-app.sh
```

Aplikacja jest wtedy pod `http://<adres IP komputera>:8530` i nie ma logowania: każdy w tej sieci może uruchomić analizę, wgrać film albo wskazać ścieżkę pliku MP4 na komputerze z aplikacją. Przycisk „Wybierz MP4 z komputera” otwiera okno na ekranie komputera z aplikacją, więc z innego komputera używaj pola ścieżki albo wgrania przez przeglądarkę. Sprawdzone 2026-12-02 z drugiego komputera w tej samej sieci (film `15s`, urządzenie `AUTO`, silnik OpenVINO): 260 z 269 klatek z alarmem, 18,0 kl./s, wynik 16 s po kliknięciu.

![Wynik analizy filmu 15s w aplikacji otwartej z innego komputera w sieci](docs/app-siec-wynik.jpg)

Interfejs po połączeniu z gałęzią `wersja-z-rana-v2` (film `21s` w trakcie analizy, przeglądarka na innym komputerze w sieci, urządzenie `AUTO`):

![Aplikacja w trakcie analizy filmu 21s: podgląd na żywo, JSON klatki i zmierzona telemetria](docs/app-polaczone-live.jpg)

Wybór modelu zmienną środowiskową, przykład z eksportem 736x1280:

```bash
VEHICLE_MODEL=models/pojazdy-1280px-736x1280-fp16_openvino_model \
VEHICLE_CONF=0.44 PIPELINE_ZOOM=0 \
./start-app.sh
```

Tryb Intel DL Streamer: `INTEL_PIPELINE_BACKEND=dlstreamer ./start-app.sh` albo wybór „Silnik potoku: Intel DL Streamer” w panelu bocznym. Detekcję obu modeli wykonuje wtedy potok GStreamer z `start-dlstreamer.sh`, a reszta silnika działa bez zmian. Opis, wymagania (DL Streamer w systemie albo Docker) i pomiar: sekcja „Tryb Intel DL Streamer”.

## Jak przetestować

Zestawy testowe:

- Zestaw z repo `dane-wideo-sluzby`: 12 klipów w `dane/filmy/` (poza git) z etykietami segmentów `sluzby` / `negatyw` w `dane/filmy/segmenty.csv` (granice segmentów ±1–3 s). Lista plików: `docs/diagnostyka/podsumowanie.md`.
- Filmy zespołu na laptopie Intel: 24 filmy w `/srv/filmy/filmy_flat`. Etykiety segmentów: `docs/pomiar-intel/segmenty-zespol.csv`. Film `1`: radiowóz stoi ze zgaszonymi światłami (`negatyw`). Film `2`: brak służb. Film `5s`: służby 0–4,0 s, `negatyw` od 4,7 s. Film `najszybsza_w_historii`: służby od 8,0 s. Film `18s` jest pominięty. Pozostałe 18 filmów: służby przez cały film. Etykiety są na poziomie segmentów, nie klatek.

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

Zestawienie wariantów (`scripts/zestawienie_wariantow.py`): czyta podkatalogi wariantów z `wyniki.csv` i JSON-ami (albo `alarmy.csv`) i liczy alarmy od nowa według `segmenty.csv`, więc poprawka etykiet nie wymaga powtórki pomiaru. Wynik to tabele Markdown na stdout.

```bash
python scripts/zestawienie_wariantow.py docs/pomiar-intel \
  --segmenty docs/pomiar-intel/segmenty-zespol.csv --filmy
```

| Argument | Znaczenie |
|---|---|
| `katalog` | katalog z podkatalogami wariantów (w każdym `wyniki.csv` i `<film>.json` albo `alarmy.csv`) |
| `--segmenty` | plik CSV z kolumnami `film,typ,start_s,koniec_s` (typ: `sluzby` albo `negatyw`); wymagany |
| `--filmy` | dopisuje tabelę film x wariant (klatki z alarmem w `sluzby`, opóźnienie alarmu) |
| `--kolejnosc` | warianty i ich kolejność w tabelach, nazwy podkatalogów po przecinku |
| `--zapisz` | kopiuje `wyniki.csv` i zapisuje `alarmy.csv` (ciąg 0/1 na klatkę) do podanego katalogu |

Przed wpięciem każdego nowego modelu do potoku uruchom skrypty pomiarowe na filmach. mAP na własnym zbiorze walidacyjnym nie wykrywa modelu, który na filmach nie rozpoznaje służb (patrz Wyniki).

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

## Zgodność z wymaganiami zadania

Treść zadania: `docs/zadanie.md` w repo `local-ai-pojazdy-uprzywilejowane` (przepisana z wydruku organizatorów, rozdziały 2 i 3). Stan na 2026-12-02 dla ustawień domyślnych, pomiar na 24 filmach zespołu (5903 klatki) na laptopie Intel.

| Wymaganie | Stan | Dowód |
|---|---|---|
| Wejście: ścieżka do pliku MP4 | spełnione | `process_video(input_mp4_path, ...)`; w `app.py` pole ścieżki i wgranie pliku |
| Wideo z adnotacjami i FPS całego potoku | spełnione | na każdej klatce napis z FPS liczonym jako liczba przetworzonych klatek przez czas od startu `process_video` (z kompilacją modeli, audio i kodowaniem MP4) |
| JSON z metadanymi dla każdej klatki: `emergency_active`, `vehicles[].confidence`, `vehicles[].box_2d` | spełnione | `scripts/sprawdz_json.py`: 24 pliki, 5903 rekordy na 5903 klatki, 3563 pojazdy, 0 odstępstw |
| `vehicles` zawiera tylko aktywne pojazdy uprzywilejowane i jest puste, gdy `emergency_active` jest fałszem | spełnione | ta sama kontrola: 0 klatek z alarmem bez pojazdu i 0 klatek z pojazdem bez alarmu |
| Inferencja lokalnie na sprzęcie Intela, bez chmury | spełnione | NPU: 24 filmy, 34,3 kl./s całego potoku (przed `LIGHTBAR_STATE` 36,6 i 37,7 w dwóch pomiarach); iGPU: 24 filmy (pomiar sprzed `LIGHTBAR_STATE`); kod nie wysyła danych poza komputer |
| Cel dodatkowy: `lightbar_box_2d` dla każdego pojazdu | spełnione co do formatu | pole ma 3563 z 3563 pojazdów; gdy model belki nie da detekcji, ramka jest oszacowaniem (górne 25% ramki pojazdu) |
| Bonus: cała inferencja przez OpenVINO | spełnione | oba modele YOLO11n działają przez `openvino.Core`; wykrywanie syreny to FFT i 7 najbliższych sąsiadów w `numpy`, bez sieci neuronowej |
| Bonus: potok zbudowany na Intel DL Streamer | tryb opcjonalny, nie domyślny | `INTEL_PIPELINE_BACKEND=dlstreamer`: dekodowanie i detekcja obu modeli w potoku GStreamer (`gvadetect`); 24 z 24 filmów na NPU, 3035 klatek z alarmem wobec 3294 w trybie domyślnym, 26,1 wobec 34,3 kl./s; CPU mierzone przed `LIGHTBAR_STATE` (sekcja „Tryb Intel DL Streamer”) |

Dodatkowe kontrole z 2026-12-02 (commit `3bd834a`): plik do pobrania w `app.py` to plik zapisany przez silnik, bez pól pomocniczych; analiza syreny nie zmienia `emergency_active`; wynikowy MP4 filmów `5s`, `15s` i `21s` ma rozdzielczość, liczbę klatek i FPS wejścia (1280x720, 30 kl./s), a ramki w JSON mieszczą się w kadrze.

KPI z zadania (rozdział 4), 24 filmy zespołu, NPU, ustawienia domyślne. Jury ocenia wzrokowo na własnym filmie, więc liczby niżej to pomiar zespołu na własnych etykietach segmentów:

| KPI | Wynik | Jak liczone |
|---|---|---|
| Time-to-Alert Latency | mediana 14 klatek (około 0,47 s przy 30 kl./s); 12 z 21 filmów w ciągu 15 klatek | od początku segmentu `sluzby` do pierwszej klatki z `emergency_active`; etykieta segmentu nie wskazuje pierwszego błysku |
| Pipeline Throughput | 34,3 kl./s łącznie, najwolniejszy film 24,7 kl./s | cały potok z dekodowaniem i kodowaniem MP4, bez analizy syreny |
| Overall Accuracy (F1) | 0,865 | klatki: 3294 trafione, 1018 pominiętych, 10 fałszywych |
| False Positive Rate | 0,8% (10 z 1273 klatek `negatyw`), alarm w 1 z 3 filmów `negatyw` | klatki z alarmem w segmentach bez aktywnego pojazdu służb |

Kontrola formatu przed oddaniem wyniku:

```bash
python scripts/sprawdz_json.py <wynik>.json
```

Argumentem jest plik JSON albo katalog z plikami `*.json`. Skrypt wypisuje liczbę klatek, pojazdów i odstępstw; kod wyjścia 1 oznacza co najmniej jedno odstępstwo.

## Tryb Intel DL Streamer

`INTEL_PIPELINE_BACKEND=dlstreamer` (albo „Silnik potoku: Intel DL Streamer” w panelu bocznym `app.py`, albo `process_video(..., backend="dlstreamer")`) przenosi detekcję do potoku GStreamer z elementami Intel DL Streamer. Tryb jest opcjonalny; domyślnie działa silnik OpenVINO.

Potok z `start-dlstreamer.sh`:

```
filesrc ! qtdemux ! decodebin ! videoconvert ! video/x-raw,format=BGR
  ! gvadetect model=<pojazdy.xml> device=<CPU|GPU|NPU> threshold=0.1
  ! gvadetect model=<belka.xml>   device=<CPU|GPU|NPU> threshold=0.1
  ! gvatrack ! gvametaconvert add-empty-results=true
  ! gvametapublish method=file file-format=json-lines ! gvafpscounter ! fakesink
```

| Krok | Gdzie | Co robi |
|---|---|---|
| Dekodowanie i detekcja obu modeli | GStreamer + DL Streamer (`gvadetect`, inferencja OpenVINO) | cały film, każda klatka, wynik w pliku JSON Lines (jedna linia na klatkę) |
| Mapowanie klas i progi | `intel_pipeline.py`, `_detector` | klasy po nazwie etykiety (`policja`, `straz_pozarna`, `pogotowie`; etykiety belki z `metadata.yaml`), progi `VEHICLE_CONF` i `LIGHTBAR_CONF` (nie niższe niż 0,1) |
| Śledzenie KLT, analiza migania HSV, adnotacje, MP4 i JSON | `intel_pipeline.py`, ten sam kod co w trybie OpenVINO | bez zmian |

Modele wybierają te same zmienne co w trybie OpenVINO (`VEHICLE_MODEL`, `LIGHTBAR_MODEL`). `gvadetect` czyta typ modelu i etykiety z pliku `.xml` eksportu Ultralytics, bez pliku `model-proc`. Skrypt używa DL Streamera z systemu; gdy systemowy GStreamer nie ma `gvadetect` (tak jest na laptopie zespołu), uruchamia kontener `intel/dlstreamer:latest` (inny obraz: zmienna `DLS_IMAGE`) i przekazuje do niego `/dev/accel` dla NPU albo `/dev/dri` dla GPU. Wymaga to dostępu użytkownika do Dockera.

Różnice względem trybu domyślnego:

- brak drugiego przejścia na wycinku kadru („zoom”); `PIPELINE_ZOOM`, `VEHICLE_CONF_ZOOM` i `LIGHTBAR_MODE=wycinki` nie działają,
- detekcja na każdej klatce (tryb domyślny: co druga),
- cały film przechodzi przez GStreamer przed rysowaniem, więc podgląd na żywo w `app.py` rusza dopiero po zakończeniu detekcji,
- brak pomiaru czasu inferencji (`infer_ms` puste),
- urządzenie `AUTO` oznacza w tym trybie NPU, gdy system ma `/dev/accel/accel*`, a w przeciwnym razie CPU (`start-dlstreamer.sh`). Sam `gvadetect` z `device=AUTO` liczył w kontenerze na CPU: film `15s` 6,9 kl./s wobec 24,4 kl./s na NPU (`scripts/pomiar_filmow.py`),
- identyfikatory z `gvatrack` nie są używane; śledzenie robi KLT w Pythonie.

Pomiar na 24 filmach zespołu (laptop Intel, Docker 29.1.3, obraz `intel/dlstreamer:latest` o identyfikatorze `0c7db4a0f014`, 2026-12-02; metoda i etykiety jak w sekcji „Pomiar na filmach zespołu”). Pierwszy wiersz to tryb domyślny dla porównania:

| Wariant | Klatki z alarmem w segmentach `sluzby` | Filmy z alarmem | Mediana opóźnienia alarmu (klatki) | Alarm w ciągu 15 klatek (0,5 s) | Klatki z alarmem w segmentach `negatyw` | Filmy `negatyw` z alarmem | FPS łącznie / najwolniejszy film | ms na klatkę z detekcją |
|---|---|---|---|---|---|---|---|---|
| `n640-zoom-NPU` | 3263 / 4312 | 21/21 | 17 | 9 | 37 / 1273 | 3/3 | 36.6 / 29.3 | 42.6 |
| `dlstreamer-n640-NPU` | 2739 / 4312 | 21/21 | 16 | 10 | 0 / 1273 | 0/3 | 24.6 / 12.4 | - |
| `dlstreamer-n640-CPU` | 2733 / 4312 | 21/21 | 16 | 10 | 19 / 1273 | 1/3 | 9.2 / 5.3 | - |
| `dlstreamer-legion736-NPU` | 2906 / 4312 | 21/21 | 16 | 9 | 61 / 1273 | 3/3 | 18.2 / 9.7 | - |

Klatki z alarmem w poszczególnych filmach:

| Film | `n640-zoom-NPU` | `dlstreamer-n640-NPU` | `dlstreamer-n640-CPU` | `dlstreamer-legion736-NPU` |
|---|---|---|---|---|
| 1 | neg. 13 | neg. 0 | neg. 19 | neg. 42 |
| 10s | 79 / 14 | 79 / 14 | 79 / 14 | 79 / 14 |
| 11s | 199 / 9 | 197 / 5 | 197 / 5 | 184 / 12 |
| 12s | 183 / 8 | 190 / 8 | 190 / 8 | 190 / 8 |
| 13s | 124 / 6 | 127 / 6 | 127 / 6 | 97 / 16 |
| 14s | 177 / 8 | 169 / 13 | 169 / 13 | 123 / 13 |
| 15s | 260 / 9 | 257 / 12 | 257 / 12 | 260 / 9 |
| 16s | 137 / 18 | 137 / 18 | 137 / 18 | 115 / 27 |
| 17s | 149 / 10 | 149 / 10 | 149 / 10 | 149 / 10 |
| 19s | 139 / 58 | 146 / 42 | 136 / 42 | 169 / 93 |
| 2 | neg. 6 | neg. 0 | neg. 0 | neg. 2 |
| 20s | 193 / 14 | 174 / 7 | 174 / 7 | 147 / 17 |
| 21s | 272 / 18 | 144 / 69 | 140 / 62 | 241 / 34 |
| 23s | 95 / 16 | 95 / 16 | 95 / 16 | 95 / 16 |
| 24s | 96 / 17 | 72 / 17 | 72 / 17 | 42 / 15 |
| 3s | 231 / 18 | 75 / 13 | 75 / 13 | 232 / 18 |
| 4s | 42 / 21 | 5 / 96 | 5 / 96 | 53 / 54 |
| 5s | 102 / 18; neg. 18 | 45 / 18; neg. 0 | 45 / 18; neg. 0 | 58 / 20; neg. 17 |
| 6s | 238 / 41 | 167 / 60 | 167 / 60 | 223 / 37 |
| 7s | 105 / 7 | 80 / 19 | 80 / 19 | 105 / 7 |
| 8s | 194 / 24 | 208 / 10 | 208 / 10 | 174 / 39 |
| 9s | 135 / 34 | 122 / 19 | 118 / 19 | 149 / 15 |
| najszybsza_w_historii | 113 / 152 | 101 / 153 | 113 / 153 | 21 / 157 |

Wnioski z pomiaru:

1. Tryb działa na NPU i CPU: 24 z 24 filmów bez błędu, alarm w 21 z 21 filmów ze służbami, format JSON bez odstępstw (`scripts/sprawdz_json.py`).
2. Z modelami domyślnymi daje 2739 klatek z alarmem w segmentach `sluzby` wobec 3263 w trybie domyślnym (−16%). Strata jest w filmach z dalekimi pojazdami (`3s`, `21s`, `4s`), które w trybie domyślnym wykrywa przejście „zoom”. W segmentach `negatyw` ten wariant dał na NPU 0 klatek alarmu (tryb domyślny: 37), a na CPU 19 klatek w filmie `1`.
3. Wagi Legiona w wejściu 736x1280 (`VEHICLE_MODEL=models/pojazdy-legion-n640-736x1280-fp16_openvino_model`) odzyskują dalekie pojazdy (2906 klatek, −11%), ale dają 61 klatek alarmu w segmentach `negatyw` wobec 0 z modelami domyślnymi i tracą w `najszybsza_w_historii`, `13s`, `14s` i `20s`.
4. FPS całego potoku jest niższy niż w trybie domyślnym (36,6 kl./s): 24,6 kl./s (`dlstreamer-n640-NPU`) i 18,2 kl./s (`dlstreamer-legion736-NPU`). Dopasowanie liniowe czasu filmu do liczby klatek daje stały narzut 3,2 s na film i 28 ms na klatkę; tryb domyślny: 1,2 s i 23 ms. Narzut obejmuje start kontenera i kompilację modeli; udział każdego z nich nie był mierzony.
5. GPU w tym trybie nie było mierzone.

Decyzja: tryb domyślny zostaje (więcej klatek z alarmem i wyższy FPS). Tryb DL Streamer jest do pokazania wymagania bonusowego: z modelami domyślnymi i urządzeniem NPU, bo ten wariant nie dał alarmu w segmentach `negatyw` i ma najwyższy FPS w tym trybie.

Pomiar trybu na filmach:

```bash
INTEL_PIPELINE_BACKEND=dlstreamer \
python scripts/pomiar_filmow.py --filmy /srv/filmy/filmy_flat --wyjscie /tmp/dls \
  --urzadzenie NPU --etykieta dlstreamer-n640-NPU --bez-syreny
```

## Połączenie z gałęzią `wersja-z-rana-v2`

Gałąź `wersja-z-rana-v2` (Gosia, 2026-12-02, commity `a063a06`, `503fceb`, `9494422`) wychodzi z tego samego commitu `8828b83` co ta gałąź i zmienia `intel_pipeline.py`, `start-dlstreamer.sh` oraz `app.py`. `git merge` kończy się konfliktami w `intel_pipeline.py` (4 miejsca) i w `start-dlstreamer.sh`, więc elementy zostały przeniesione ręcznie, po pomiarze na 24 filmach zespołu (laptop Intel, NPU, 2026-12-02). Kryterium: element wchodzi, gdy nie zmniejsza liczby klatek z alarmem w segmentach `sluzby` i nie zwiększa jej w segmentach `negatyw`.

### Pomiar silnika z `wersja-z-rana-v2`

| Wariant | Klatki z alarmem w segmentach `sluzby` | Filmy z alarmem | Mediana opóźnienia alarmu (klatki) | Alarm w ciągu 15 klatek (0,5 s) | Klatki z alarmem w segmentach `negatyw` | Filmy `negatyw` z alarmem | FPS łącznie / najwolniejszy film | ms na klatkę z detekcją |
|---|---|---|---|---|---|---|---|---|
| `n640-zoom-NPU` | 3263 / 4312 | 21/21 | 17 | 9 | 37 / 1273 | 3/3 | 36.6 / 29.3 | 42.6 |
| `dlstreamer-n640-NPU` | 2739 / 4312 | 21/21 | 16 | 10 | 0 / 1273 | 0/3 | 24.6 / 12.4 | - |
| `rana-v2-openvino-NPU` | 2182 / 4312 | 21/21 | 30 | 3 | 98 / 1273 | 2/3 | 39.4 / 29.4 | - |
| `rana-v2-dls-NPU` | 2455 / 4312 | 20/21 | 17 | 9 | 9 / 1273 | 1/3 | 24.2 / 11.4 | - |
| `roof-ostry-NPU` | 3263 / 4312 | 21/21 | 17 | 9 | 37 / 1273 | 3/3 | 33.1 / 25.2 | 47.7 |
| `roof-brak-NPU` | 3225 / 4312 | 21/21 | 17 | 9 | 37 / 1273 | 3/3 | 34.4 / 27.9 | 45.8 |

![Klatki z alarmem i FPS: ta gałąź i wersja-z-rana-v2, 24 filmy na NPU](docs/wykres-warianty-wersja-z-rana.png)

- `n640-zoom-NPU` i `dlstreamer-n640-NPU`: ta gałąź, ustawienia domyślne i tryb DL Streamer.
- `rana-v2-openvino-NPU`: `intel_pipeline.py` z commitu `503fceb`, `INTEL_PIPELINE_BACKEND=openvino`.
- `rana-v2-dls-NPU`: ten sam plik, `INTEL_PIPELINE_BACKEND=dlstreamer`, z jedną poprawką (pominięcie pustej linii w pliku JSON Lines). Bez niej przebieg kończy się wyjątkiem `JSONDecodeError: Expecting value: line 2 column 1` (sprawdzone na filmie `15s`). W `503fceb` tryb `auto` wybiera DL Streamer, gdy w systemie jest Docker albo `gvadetect`, więc na laptopie Intel ten wyjątek pojawia się bez ustawiania zmiennej.
- `roof-ostry-NPU`, `roof-brak-NPU`: ta gałąź z `ROOF_ROI=ostry` i `ROOF_ROI=brak`.
- FPS wariantów `roof-*` mierzony przy laptopie używanym równolegle przez inne osoby; do porównania służą kolumny alarmów.
- Wyniki dla każdego filmu: `docs/pomiar-intel/zestawienie.md`. Największe straty `rana-v2-openvino-NPU` wobec ustawień domyślnych: `20s` (25 wobec 193 klatek), `23s` (13 wobec 95), `5s` (16 wobec 102), `8s` (101 wobec 194).

W ścieżce DL Streamer z `503fceb` klasy są mapowane po `label_id`, a numery klas obu modeli się pokrywają (pojazdy: 0 `policja`, 1 `straz_pozarna`, 2 `pogotowie`, 3 `inne_sluzby`, 4 `zwykly`; belka: 0 `swiatla_wlaczone`, 1 `swiatla_wylaczone`). Detekcja belki `swiatla_wlaczone` trafia do silnika jako pojazd `policja`, `swiatla_wylaczone` jako `straz_pozarna`, a pojazd `inne_sluzby` jako belka. Kontrola na filmie `2` (bez służb): potok zwrócił 401 obiektów `zwykly`, 50 `pogotowie` i 8 `swiatla_wylaczone`, bez obiektów zagnieżdżonych. Ta gałąź mapuje klasy po nazwie etykiety.

### Co przeniesiono, a co nie

| Element (commit źródłowy) | Wynik pomiaru | Decyzja |
|---|---|---|
| Głosowanie klasy na ścieżce (`503fceb`) | zmiany etykiety klasy na ścieżkach: 128 → 12 na 24 filmach (wykres niżej); JSON bez zmian | przeniesione |
| Rysowanie tylko pojazdów z belką z modelu albo z alarmem (`a063a06`) | znikają zielone ramki na obiektach bez belki (obrazy niżej); JSON bez zmian | przeniesione, `DRAW_UNCONFIRMED=1` przywraca poprzednie rysowanie |
| Ostrzejsze progi dla zgadniętego ROI dachu (`a063a06`: poziom górny ≥ 175, amplituda ≥ 95) | `ROOF_ROI=ostry`: 3263 i 37 klatek, bez zmiany wobec ustawień domyślnych; `ROOF_ROI=brak`: 3225 i 37 (−38 klatek w `sluzby`) | przeniesione jako opcja, domyślnie `luzny` |
| `DLS_MODE` (`503fceb`) | `DLS_MODE=--docker` na filmie `15s`: JSON identyczny z trybem bez zmiennej; błędna wartość kończy się `ValueError` | przeniesione |
| Interfejs `app.py` (`9494422`): wizualizacja sygnalizacji świetlnej, 5 metryk, auto-odtwarzanie klatek z JSON, lista wykrytych urządzeń, teksty bez emoji | przebieg przez `streamlit.testing` na obu silnikach i analiza z przeglądarki na innym komputerze (tabela testów niżej) | przeniesione w całości; zachowane z tej gałęzi: lista „Silnik potoku” i panel ze zmierzoną telemetrią (w `9494422` panelu telemetrii nie ma) |
| Detekcja z `a063a06`: strefa drogi 15–85% x 20–75% kadru zamiast zoomu 10–90% x 15–80%, progi 0,52 / 0,44 / 0,54, zoom tylko dla potwierdzonych dalekich ścieżek, belka na wycinku 640 px każdego pojazdu, okno historii 0,85 s, podtrzymanie alarmu 0,35 s | 2182 wobec 3263 klatek w `sluzby` (−33%), 98 wobec 37 w `negatyw`, mediana opóźnienia alarmu 30 wobec 17 klatek | nieprzeniesione; elementy były mierzone razem, jako cała wersja, nie pojedynczo |
| Potok DL Streamer z `503fceb`: `inference-interval=2`, `gvatrack tracking-type=short-term-imageless`, belka na `inference-region=roi-list`, klasy po `label_id` | 2455 wobec 2739 klatek w `sluzby`, 9 wobec 0 w `negatyw`, alarm w 20 z 21 filmów (brak w `najszybsza_w_historii`), 24,2 wobec 24,6 kl./s | nieprzeniesione |
| `auto` wybiera DL Streamer, gdy jest Docker (`503fceb`) | tryb DL Streamer daje mniej klatek z alarmem i nie pokazuje podglądu, dopóki potok nie przejdzie całego filmu | nieprzeniesione; silnik wybiera się listą w `app.py` |

Rysowanie przed zmianą i po niej, ten sam JSON. Film `2` (bez służb w kadrze), klatka 175: model pojazdów dał klasy `pogotowie` i `straz_pozarna` drzewu i barierze przy drodze.

![Film 2, klatka 175: przed zmianą dwie zielone ramki na obiektach bez belki, po zmianie brak ramek](docs/rysowanie-przed-po-film2.jpg)

Film `21s`, klatka 28: karetka z alarmem zostaje, ramki `pogotowie (nie miga)` na wiacie przystanku i na samochodzie osobowym znikają.

![Film 21s, klatka 28: przed zmianą trzy ramki, po zmianie tylko karetka z alarmem](docs/rysowanie-przed-po-film21s.jpg)

![Zmiany etykiety klasy na ścieżkach, przed głosowaniem i po nim](docs/wykres-zmiany-klasy.png)

### Skąd błędne ramki i alarmy

Pomiar `scripts/diagnostyka_klas.py` na 24 filmach (NPU, ustawienia domyślne), dane w `docs/pomiar-intel/klasy-torow.csv`:

| Wielkość | Wartość |
|---|---|
| Detekcje pojazdów służb (przed śledzeniem) | 2979: `policja` 1427, `pogotowie` 1407, `straz_pozarna` 145 |
| Ścieżki z co najmniej 3 detekcjami | 97: `pogotowie` 47, `policja` 42, `straz_pozarna` 8 |
| Film `2` (bez służb w kadrze) | 38 detekcji służb (`pogotowie` 33, `straz_pozarna` 5), 4 ścieżki, 6 klatek z alarmem |
| Film `1` (radiowóz ze zgaszonymi światłami i ruch uliczny) | 56 detekcji służb (`policja` 40, `pogotowie` 14, `straz_pozarna` 2), 5 ścieżek, 13 klatek z alarmem |
| Zmiany etykiety klasy na ścieżkach | 128 w 13 filmach przed głosowaniem, 12 w 8 filmach po |
| Klatki z alarmem wg źródła ROI (wszystkie filmy) | 3366 ze ścieżką, która ma belkę z modelu; 2 tylko ze zgadniętego ROI dachu |

Wnioski:

1. Silnik zostawia tylko klasy `policja`, `straz_pozarna` i `pogotowie`; ramki `zwykly` i `inne_sluzby` są odrzucane. Każda narysowana ramka ma więc etykietę służb, a zwykły samochód albo obiekt przy drodze pojawia się na obrazie wtedy, gdy model pojazdów pomyli klasę. W diagnostyce klatek (model Legion n640, pełny kadr, co 10. klatka, segmenty `negatyw`, pewność ≥ 0,44) klasę służb dostało 10 z 39 ramek: `policja` 5, `pogotowie` 4, `straz_pozarna` 1.
2. Przed zmianą każda taka ramka była rysowana na zielono z napisem „(nie miga)”. Po zmianie do narysowania potrzebna jest belka z modelu albo alarm.
3. Alarm prawie zawsze idzie przez belkę wykrytą modelem (3366 z 3368 klatek), więc zaostrzanie progów dla zgadniętego dachu nie zmienia liczby klatek z alarmem w `negatyw` (37 przy `luzny`, `ostry` i `brak`).
4. 37 klatek z alarmem w `negatyw` pochodzi z pojazdów, u których model belki znalazł belkę, a analiza HSV znalazła miganie w jej ROI. W chwili tego pomiaru silnik nie używał klasy belki (`swiatla_wlaczone` albo `swiatla_wylaczone`). Zmienił to `LIGHTBAR_STATE`, opisany w następnej podsekcji: z ustawieniem domyślnym zostaje 10 klatek.

### Klasa z modelu belki (`LIGHTBAR_STATE`)

Zgłoszenie: w filmie `5s` radiowóz z włączonymi światłami nie miał alarmu na początku filmu, a alarm dostawało białe auto po prawej.

Ślad klatka po klatce (film `5s`, 495 klatek, NPU, silnik sprzed zmiany):

| Pojazd | Miganie w analizie HSV | Klasa z modelu belki |
|---|---|---|
| Radiowóz przy lewej krawędzi (`policja`, pewność 0,89) | klatki 20–71 i 131–136 | `swiatla_wlaczone` w ostatniej sekundzie dla klatek 0–154, potem tylko `swiatla_wylaczone` |
| Białe auto po prawej (`policja`, pewność 0,60) | klatki 18–138 i 327–344 | ani razu `swiatla_wlaczone`; `swiatla_wylaczone` w klatkach 8–42 |

Przyczyna: o alarmie decydowała wyłącznie analiza HSV, a klasa z modelu belki była pomijana. HSV widziało miganie radiowozu tylko w części klatek, a na dachu białego auta widziało je przez 4 s.

`LIGHTBAR_STATE` ustala, jak silnik używa klasy belki. Model belki działa na klatkach z detekcją (co 2. klatka), więc „ostatnia sekunda” to do 15 detekcji.

| Wartość | Reguła alarmu dla pojazdu |
|---|---|
| `ignoruj` | tylko miganie z HSV (zachowanie sprzed zmiany) |
| `blokuj` | miganie z HSV; bez alarmu, gdy ostatnia klasa belki to `swiatla_wylaczone` i w ostatniej sekundzie nie było `swiatla_wlaczone` |
| `wymagaj` | miganie z HSV i co najmniej jedna detekcja `swiatla_wlaczone` w ostatniej sekundzie |
| `model` | blokada jak w `blokuj`; alarm z HSV albo z 3 detekcji `swiatla_wlaczone` w ostatniej sekundzie |
| `dodaj` | alarm z HSV albo z 3 detekcji `swiatla_wlaczone` w ostatniej sekundzie, bez blokady |
| `nigdy` (domyślnie) | jak `dodaj`; bez alarmu dla ścieżki, u której model widział `swiatla_wylaczone` i ani razu `swiatla_wlaczone` |

Pomiar na 24 filmach zespołu, NPU, 2026-12-02:

| Wariant | Klatki z alarmem w segmentach `sluzby` | Filmy z alarmem | Mediana opóźnienia alarmu (klatki) | Alarm w ciągu 15 klatek (0,5 s) | Klatki z alarmem w segmentach `negatyw` | Filmy `negatyw` z alarmem | FPS łącznie / najwolniejszy film | ms na klatkę z detekcją |
|---|---|---|---|---|---|---|---|---|
| `n640-zoom-NPU` | 3263 / 4312 | 21/21 | 17 | 9 | 37 / 1273 | 3/3 | 36.6 / 29.3 | 42.6 |
| `belka-blokuj-NPU` | 2958 / 4312 | 21/21 | 17 | 9 | 0 / 1273 | 0/3 | 13.7 / 9.5 | 134.1 |
| `belka-wymagaj-NPU` | 2928 / 4312 | 21/21 | 17 | 9 | 0 / 1273 | 0/3 | 13.7 / 9.4 | 134.5 |
| `belka-model-NPU` | 3154 / 4312 | 21/21 | 14 | 12 | 10 / 1273 | 1/3 | 13.7 / 9.4 | 134.7 |
| `belka-dodaj-NPU` | 3409 / 4312 | 21/21 | 14 | 12 | 47 / 1273 | 3/3 | 25.6 / 20.8 | 65.5 |
| `n640-zoom-nigdy-NPU` | 3294 / 4312 | 21/21 | 14 | 12 | 10 / 1273 | 1/3 | 34.3 / 24.7 | 46.7 |
| `dlstreamer-n640-NPU` | 2739 / 4312 | 21/21 | 16 | 10 | 0 / 1273 | 0/3 | 24.6 / 12.4 | - |
| `dlstreamer-n640-nigdy-NPU` | 3035 / 4312 | 21/21 | 6 | 15 | 13 / 1273 | 1/3 | 26.1 / 10.4 | - |

`n640-zoom-NPU` to silnik sprzed zmiany, równy `LIGHTBAR_STATE=ignoruj`. `n640-zoom-nigdy-NPU` i `dlstreamer-n640-nigdy-NPU` to ustawienia domyślne po zmianie, mierzone pojedynczo. Warianty `belka-blokuj`, `belka-wymagaj` i `belka-model` szły czterema procesami naraz, `belka-dodaj` dwoma, więc ich FPS jest niemiarodajny.

Filmy, w których `nigdy` zmienia wynik silnika OpenVINO (klatki z alarmem w `sluzby` / opóźnienie alarmu w klatkach; „neg.” to klatki z alarmem w `negatyw`):

| Film | `ignoruj` | `nigdy` | Co się zmieniło |
|---|---|---|---|
| `5s` | 102 / 18; neg. 18 | 116 / 4; neg. 10 | radiowóz ma alarm w klatkach 4–150; białe auto nie dostaje alarmu (wcześniej klatki 18–138 i 327–344); 10 klatek `negatyw` to klatki 141–150, w których model belki nadal podaje `swiatla_wlaczone` |
| `1` | neg. 13 | neg. 0 | znikają klatki 260–270 i 272–273 |
| `2` | neg. 6 | neg. 0 | znikają klatki 353–358 |
| `najszybsza_w_historii` | 113 / 152 | 186 / 132 | alarm z klasy belki, zanim HSV zobaczy miganie |
| `24s` | 96 / 17 | 117 / 6 | jak wyżej |
| `12s` | 183 / 8 | 194 / 4 | jak wyżej |
| `23s` | 95 / 16 | 105 / 6 | jak wyżej |
| `8s` | 194 / 24 | 202 / 16 | jak wyżej |
| `15s` | 260 / 9 | 265 / 4 | jak wyżej |
| `17s` | 149 / 10 | 151 / 8 | jak wyżej |
| `4s` | 42 / 21 | 43 / 21 | jak wyżej |
| `19s` | 139 / 58 | 55 / 109 | strata klatek 58–68, 155–176, 192–222 i 379–398: model belki podaje u tych pojazdów tylko `swiatla_wylaczone` |
| `13s` | 124 / 6 | 109 / 6 | strata klatek 47–58 i 68–71 |
| `21s` | 272 / 18 | 262 / 28 | strata klatek 18–27 (daleka karetka) |
| `11s` | 199 / 9 | 194 / 9 | strata klatek 215–219 |

Suma: 145 klatek zysku i 114 klatek straty w `sluzby`, 27 klatek mniej w `negatyw`.

![Film 5s, klatki 12, 70, 124 i 336: silnik sprzed zmiany i z LIGHTBAR_STATE=nigdy](docs/belka-5s-przed-po.jpg)

Macierz pomyłek decyzji `emergency_active` na poziomie klatki. Stan faktyczny to etykieta segmentu z `docs/pomiar-intel/segmenty-zespol.csv`: 4312 klatek `sluzby` w 21 filmach i 1273 klatki `negatyw` w 3 filmach; 318 klatek poza segmentami nie wchodzi do macierzy.

![Macierz pomyłek decyzji alarmu: silnik sprzed zmiany, ustawienia domyślne i tryb DL Streamer](docs/wykres-macierz-pomylek.png)

| Wariant | Alarm w `sluzby` (TP) | Brak alarmu w `sluzby` (FN) | Alarm w `negatyw` (FP) | Brak alarmu w `negatyw` (TN) | Czułość | Precyzja | F1 |
|---|---|---|---|---|---|---|---|
| OpenVINO, `ignoruj` (przed zmianą) | 3263 | 1049 | 37 | 1236 | 75,7% | 98,9% | 0,857 |
| OpenVINO, `nigdy` (domyślne) | 3294 | 1018 | 10 | 1263 | 76,4% | 99,7% | 0,865 |
| DL Streamer, `nigdy` | 3035 | 1277 | 13 | 1260 | 70,4% | 99,6% | 0,825 |

Macierzy pomyłek klas dla modeli Legion (pojazdy i belka) nie ma w repo; powstają przy treningu na komputerze Legion. `models/plots/confusion_matrix.png` dotyczy starszego modelu YOLO26n 512 px, którego silnik nie używa.

Wybór wartości domyślnej:

- `blokuj` i `wymagaj` usuwają wszystkie alarmy w `negatyw`, ale tracą około 300 klatek w `sluzby` (2958 i 2928 wobec 3263). Model belki podaje `swiatla_wylaczone` także dla belek, które migają; przykład z filmu `21s` niżej.
- `dodaj` daje najwięcej klatek w `sluzby` (3409), ale zostawia alarm białego auta w `5s` (28 klatek `negatyw` w tym filmie) i alarmy w filmach `1` i `2`.
- `nigdy` usuwa alarm białego auta i alarmy w filmach `1` i `2`, a traci 114 klatek w czterech filmach, z tego 84 w `19s`.

![Film 21s, klatki 22, 146, 172 i 250: ignoruj i odrzucony wariant model](docs/belka-21s-ignoruj-model.jpg)

Niesprawdzone: czy pojazdy tracące alarm w `19s` mają w tych klatkach włączone światła (etykieta segmentu mówi `sluzby`, pojedyncze klatki tego nie rozstrzygają). `LIGHTBAR_STATE=dodaj` przywraca te alarmy kosztem białego auta w `5s`.

### Testy po połączeniu

Laptop Intel, NPU, 2026-12-02. Pierwsza tabela dotyczy commitu `349750d` (połączenie, przed `LIGHTBAR_STATE`), druga ustawień domyślnych po zmianie `LIGHTBAR_STATE`.

| Test | Wynik |
|---|---|
| 24 filmy, silnik OpenVINO, `scripts/pomiar_filmow.py --bez-syreny` | 24 pliki JSON identyczne bajt po bajcie z wynikiem sprzed połączenia (`n640-zoom-NPU`); 37,7 kl./s łącznie |
| 24 filmy, tryb DL Streamer | 24 pliki JSON identyczne z wynikiem sprzed połączenia (`dlstreamer-n640-NPU`); 24,5 kl./s łącznie |
| `scripts/sprawdz_json.py` na obu kompletach | 5903 rekordy w każdym, 0 odstępstw od formatu z zadania |
| `app.py` przez `streamlit.testing`, film `15s`, NPU, z analizą syreny | OpenVINO: 260 z 269 klatek z alarmem, 28,0 kl./s; Intel DL Streamer: 257 z 269, 24,9 kl./s; bez wyjątków, wizualizacja sygnalizacji w obu przebiegach |
| `app.py` z przeglądarki na innym komputerze w sieci, film `21s`, `AUTO`, OpenVINO | 278 z 306 klatek z alarmem, 18,0 kl./s (równolegle szedł test trybu DL Streamer); zrzut w sekcji „Uruchomienie” |
| `DLS_MODE=--docker`, film `15s` | 257 klatek z alarmem, JSON identyczny z trybem bez zmiennej |

Niesprawdzone po połączeniu: tryb DL Streamer i wgranie pliku z przeglądarki na innym komputerze, auto-odtwarzanie klatek i sygnał dźwiękowy w przeglądarce (kod z `9494422` bez zmian), `DLS_MODE=--native` i `--sudo-docker`.

Po zmianie `LIGHTBAR_STATE`:

| Test | Wynik |
|---|---|
| 24 filmy, silnik OpenVINO, bez zmiennej `LIGHTBAR_STATE` | 24 pliki JSON identyczne z przebiegiem `LIGHTBAR_STATE=nigdy`; 3294 klatki z alarmem w `sluzby`, 10 w `negatyw`; 34,3 kl./s łącznie |
| 24 filmy, `LIGHTBAR_STATE=ignoruj` | 24 pliki JSON identyczne bajt po bajcie z wynikiem sprzed zmiany (`n640-zoom-NPU`) |
| 24 filmy, tryb DL Streamer, bez zmiennej | 3035 klatek z alarmem w `sluzby`, 13 w `negatyw`; 26,1 kl./s łącznie |
| `scripts/sprawdz_json.py` na obu kompletach | 5903 rekordy w każdym, 0 odstępstw; 3563 i 3195 pojazdów, każdy z `lightbar_box_2d` |
| `app.py` przez `streamlit.testing`, film `15s`, NPU, z analizą syreny | OpenVINO: 265 z 269 klatek z alarmem, 28,9 kl./s; Intel DL Streamer: 266 z 269, 26,5 kl./s; bez wyjątków |
| Po poprawkach z przeglądu kodu (podgląd 960 px, kontrola FPS, usunięta martwa funkcja): 24 filmy, silnik OpenVINO | 24 pliki JSON identyczne z wynikiem sprzed poprawek |
| Po tych samych poprawkach: `app.py` przez `streamlit.testing`, film `15s`, NPU | OpenVINO: 265 z 269 klatek z alarmem, 30,8 kl./s; Intel DL Streamer: 266 z 269, 26,4 kl./s; bez wyjątków |

Niesprawdzone po zmianie `LIGHTBAR_STATE`: aplikacja w przeglądarce (sprawdzona tylko odpowiedź HTTP 200 po restarcie na porcie 8530), urządzenia iGPU i CPU.

Odtworzenie wykresów: `python scripts/wykresy_polaczenia.py`.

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
| `pojazdy-legion-n640-736x1280-fp16_openvino_model` | YOLO11n | 736x1280 | FP16 | 5 klas pojazdów | wagi Legiona `pojazdy-legion-n640-20261201.pt` bez treningu, eksport `yolo export format=openvino imgsz=736,1280 quantize=16` (ultralytics 8.4.224) | opcja: `VEHICLE_MODEL=... LIGHTBAR_MODE=wycinki`; nie jest domyślny (Wyniki) |
| `yolo26n-512px-40ep_openvino_model` | YOLO26n | 512x512 | FP32 | `policja, straz_pozarna, pogotowie, lightbar` | trening 40 epok | nieużywany przez silnik (do commita z trybem DL Streamer: model tego backendu) |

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
| `ROOF_ROI` | `luzny` | alarm z górnych 25% ramki pojazdu, gdy model nie wykrył belki: `luzny` (zwykłe progi), `ostry` (pierwszy alarm przy amplitudzie ≥ 95 i poziomie górnym ≥ 175), `brak` (bez alarmu z takiego ROI) |
| `LIGHTBAR_STATE` | `nigdy` | użycie klasy z modelu belki przy decyzji o alarmie: `nigdy`, `dodaj`, `ignoruj`, `blokuj`, `wymagaj`, `model`; reguły i pomiar w podsekcji „Klasa z modelu belki” |
| `DRAW_UNCONFIRMED` | `0` | `1`: rysuj także pojazdy służb bez belki z modelu i bez alarmu (zachowanie sprzed połączenia z `wersja-z-rana-v2`); nie zmienia JSON |
| `INTEL_PIPELINE_BACKEND` | `auto` | `dlstreamer`: detekcja w potoku Intel DL Streamer (te same modele i progi, bez zoomu i bez `LIGHTBAR_MODE=wycinki`); `openvino` i `auto`: silnik OpenVINO. W `app.py` zmienna ustawia tylko początkową pozycję listy „Silnik potoku”; wybór z listy trafia do `process_video` parametrem `backend` |
| `APP_ADDRESS` | `127.0.0.1` | adres, na którym `start-app.sh` uruchamia Streamlit; `0.0.0.0` udostępnia aplikację w sieci lokalnej |
| `APP_PORT` | `8501` (domyślny port Streamlit) | port aplikacji w `start-app.sh` |
| `DLS_IMAGE` | `intel/dlstreamer:latest` | obraz Dockera dla `start-dlstreamer.sh`, gdy w systemie nie ma `gvadetect` |
| `DLS_MODE` | puste | `--native`, `--docker` albo `--sudo-docker`: wymusza sposób uruchomienia DL Streamera w `start-dlstreamer.sh`; puste: skrypt wybiera sam |

## Wyniki

Pomiary w tej sekcji wykonano przed wprowadzeniem `LIGHTBAR_STATE`, czyli odpowiadają `LIGHTBAR_STATE=ignoruj`. Z ustawieniem domyślnym `nigdy` silnik OpenVINO daje 3294 klatki z alarmem w `sluzby` i 10 w `negatyw` (wcześniej 3263 i 37), a tryb DL Streamer 3035 i 13 (wcześniej 2739 i 0); szczegóły w podsekcji „Klasa z modelu belki”.

Wniosek: model 1280 px (wagi douczone, gałąź `model-yolo11-pojazdy-1280px`) nie nadaje się na domyślny. Klasy służb mają na filmach wynik bliski zera, a te same pojazdy dostają klasę `zwykly`. mAP z README tego modelu (0,920) tego nie pokazuje, bo jest liczony na innym zbiorze niż filmy. Przyczyna po stronie treningu lub zbioru nie została zbadana (nieustalone). Eksport i mapowanie współrzędnych są poprawne: eksporty B i C są zgodne, a ramki leżą na pojazdach.

Legion 736x1280 (te same wagi co Legion n640, eksport bez treningu) na 24 filmach zespołu na NPU daje 3114 klatek z alarmem w segmentach `sluzby` wobec 3263 w ustawieniach domyślnych (−4,6%), alarm we wszystkich 21 filmach i 38,9 wobec 36,6 kl./s. Zyskuje na pojazdach dalekich, traci na bliskich (film `24s`: alarm 2,5 s później). Decyzja: ustawienia domyślne zostają jak w `test-jakub-pipeline-v2` (Legion n640, zoom, belka na kadrze). Legion 736x1280 jest opcją włączaną zmiennymi (`VEHICLE_MODEL=... LIGHTBAR_MODE=wycinki`); liczby w sekcji „Pomiar na filmach zespołu”.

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

Te same trzy modele pojazdów na co 10. klatce 24 filmów zespołu (surowe pliki, laptop Intel, CPU, `scripts/diagnostyka_klatek.py`): jeden przebieg na pełnym kadrze, bez zoomu, śledzenia i belki. 501 klatek w segmentach `sluzby`, 92 w `negatyw`. Etykiety do tej diagnostyki mówią o obecności pojazdu służb w filmie, nie o stanie świateł: filmy `1` i `2` to `negatyw`, `18s` jest pominięty, pozostałe są w całości `sluzby`. Wyniki z rozbiciem na filmy: [docs/pomiar-intel/diagnostyka-klatek-zespol.md](docs/pomiar-intel/diagnostyka-klatek-zespol.md).

| Model | Klatki `sluzby` z ramką służb ≥ 0,25 | Klatki `sluzby` z ramką służb ≥ 0,44 | Klatki `sluzby` z ramką `zwykly` ≥ 0,44 | Klatki `sluzby` bez żadnej ramki ≥ 0,25 | Klatki `negatyw` z ramką służb ≥ 0,44 | Średni czas inferencji, CPU (ms) |
|---|---|---|---|---|---|---|
| A: Legion n640 (640x640) | 85.4% (428/501) | 79.0% (396/501) | 7.8% (39/501) | 7.8% (39/501) | 9.8% (9/92) | 58.8 |
| C: 1280 px, wagi douczone (736x1280) | 36.3% (182/501) | 31.9% (160/501) | 70.5% (353/501) | 4.6% (23/501) | 5.4% (5/92) | 120.7 |
| D: Legion 736x1280 | 90.0% (451/501) | 83.6% (419/501) | 16.2% (81/501) | 7.6% (38/501) | 18.5% (17/92) | 121.0 |

- Model 1280 px (wagi douczone) daje ramkę służb w 31,9% klatek wobec 79,0% dla Legion n640, a w 70,5% klatek oznacza pojazd jako `zwykly`. Na filmach zespołu wypada lepiej niż na zestawie `dane-wideo-sluzby` (0,0%), ale ponad dwukrotnie gorzej niż Legion n640.
- Legion 736x1280 w jednym przebiegu daje ramkę służb w 83,6% klatek wobec 79,0% dla Legion n640. Zysk jest tam, gdzie pojazd jest daleko albo mały w kadrze: `3s` 24/25 wobec 9/25 klatek, `4s` 12/19 wobec 7/19, `7s` 12/12 wobec 7/12, `najszybsza_w_historii` 35/56 wobec 27/56. Strata jest w `24s`: 2/14 wobec 11/14 (karetka blisko, zasłonięta autami).
- Legion 736x1280 częściej daje ramkę służb tam, gdzie służb nie ma: w filmie `2` 5/43 wobec 3/43 klatek. W filmie `1` (12/49 wobec 6/49) część ramek to stojący radiowóz, czyli poprawna detekcja pojazdu.
- Czas jednego przebiegu na CPU laptopa: 58,8 ms (640x640) i 121 ms (736x1280), mierzony przy innych zadaniach działających na laptopie.

W pełnym potoku (niżej) przewagę większego wejścia na klatkach wyrównuje przejście „zoom” i śledzenie w ustawieniach domyślnych.

### Pomiar na filmach zespołu (laptop Intel, NPU)

Sprzęt i metoda: laptop Intel Core Ultra 7 165U, OpenVINO 2026.5, urządzenie NPU, 2026-12-02. 24 filmy zespołu z `/srv/filmy/filmy_flat` (5903 klatki, 30 kl./s). Każdy wariant to jedno przejście `scripts/pomiar_filmow.py --urzadzenie NPU --bez-syreny` po wszystkich filmach, warianty po kolei. Przed startem na laptopie nie działał inny pomiar. Od około 06:42 działały na nim równolegle inne zadania (aplikacja Streamlit innej osoby z zespołu, do 80% jednego rdzenia CPU, oraz krótkie testy DL Streamer), więc FPS wariantów `legion-736x1280-conf34-wycinki-NPU` i `legion-736x1280-zoom-wycinki-NPU` jest zaniżony. Liczba klatek z alarmem nie zależy od obciążenia, bo potok przetwarza każdą klatkę. Wyniki na klatkę i tabele źródłowe: `docs/pomiar-intel/<wariant>/` (`wyniki.csv`, `alarmy.csv`), pełna tabela film x wariant: [docs/pomiar-intel/zestawienie.md](docs/pomiar-intel/zestawienie.md).

Etykiety filmów: [docs/pomiar-intel/segmenty-zespol.csv](docs/pomiar-intel/segmenty-zespol.csv). Powstały po obejrzeniu 6 klatek z każdego filmu (arkusze niżej), nie klatka po klatce:

| Film | Etykieta | Uzasadnienie |
|---|---|---|
| `1` | `negatyw`, cały film | radiowóz stoi przy drodze ze zgaszonymi światłami (kontrola drogowa) |
| `2` | `negatyw`, cały film | brak służb w kadrze |
| `5s` | `sluzby` 0–4,0 s, `negatyw` od 4,7 s | światła radiowozu gasną około klatki 125, potem radiowóz stoi |
| `najszybsza_w_historii` | `sluzby` od 8,0 s | karetka wjeżdża w kadr około klatki 240, daleko; wcześniejsza część nieoznaczona |
| `18s` | pominięty | zespół oznaczył go jako nieokreślony |
| pozostałe 18 filmów | `sluzby`, cały film | pojazd służb z włączonymi światłami od początku |

`emergency_active` wymaga pojazdu służb i migającej belki, dlatego radiowóz ze zgaszonymi światłami jest negatywem. W segmencie `sluzby` pojazd bywa zasłonięty albo poza kadrem, więc 100% klatek z alarmem nie jest osiągalne. Liczby służą do porównania wariantów między sobą.

![Radiowóz w filmie 1: stoi przy drodze, belka zgaszona, klatki 205–255](docs/pomiar-intel/1_radiowoz_zgaszone_swiatla.jpg)

Film `1`, klatki 205–255: radiowóz ze zgaszoną belką. Alarm w tym filmie jest fałszywy.

![Film 5s, klatki 50–150: belka radiowozu świeci do około klatki 120, potem gaśnie](docs/pomiar-intel/5s_swiatla_gasna.jpg)

Film `5s`, klatki 50–150: belka świeci do około klatki 120, potem gaśnie.

Warianty (nazwa = podkatalog w `docs/pomiar-intel/`):

| Wariant | Zmienne środowiskowe |
|---|---|
| `n640-zoom-NPU` | brak, ustawienia domyślne (Legion n640, zoom, belka na kadrze) |
| `n640-zoom-wycinki-NPU` | `LIGHTBAR_MODE=wycinki` |
| `legion-736x1280-NPU` | `VEHICLE_MODEL=models/pojazdy-legion-n640-736x1280-fp16_openvino_model` (zoom wyłącza się sam) |
| `legion-736x1280-conf34-NPU` | jak wyżej + `VEHICLE_CONF=0.34` |
| `legion-736x1280-wycinki-NPU` | Legion 736x1280 + `LIGHTBAR_MODE=wycinki` |
| `legion-736x1280-conf34-wycinki-NPU` | Legion 736x1280 + `VEHICLE_CONF=0.34` + `LIGHTBAR_MODE=wycinki` |
| `legion-736x1280-zoom-wycinki-NPU` | Legion 736x1280 + `PIPELINE_ZOOM=1` + `LIGHTBAR_MODE=wycinki` |
| `1280px-736x1280-NPU` | `VEHICLE_MODEL=models/pojazdy-1280px-736x1280-fp16_openvino_model` (1280 px, wagi douczone) |

Wynik. Opóźnienie alarmu to liczba klatek od początku segmentu `sluzby` do pierwszej klatki z alarmem. FPS dotyczy całego potoku z zapisem MP4, bez analizy syreny.

| Wariant | Klatki z alarmem w segmentach `sluzby` | Filmy z alarmem | Mediana opóźnienia alarmu (klatki) | Alarm w ciągu 15 klatek (0,5 s) | Klatki z alarmem w segmentach `negatyw` | Filmy `negatyw` z alarmem | FPS łącznie / najwolniejszy film | ms na klatkę z detekcją |
|---|---|---|---|---|---|---|---|---|
| `n640-zoom-NPU` | 3263 / 4312 | 21/21 | 17 | 9 | 37 / 1273 | 3/3 | 36.6 / 29.3 | 42.6 |
| `n640-zoom-wycinki-NPU` | 3257 / 4312 | 21/21 | 14 | 11 | 72 / 1273 | 1/3 | 38.9 / 30.4 | 38.6 |
| `legion-736x1280-NPU` | 3114 / 4312 | 21/21 | 15 | 11 | 54 / 1273 | 1/3 | 38.9 / 31.7 | 38.8 |
| `legion-736x1280-conf34-NPU` | 3113 / 4312 | 21/21 | 15 | 11 | 25 / 1273 | 1/3 | 37.7 / 31.5 | 39.1 |
| `legion-736x1280-wycinki-NPU` | 3141 / 4312 | 21/21 | 18 | 10 | 7 / 1273 | 1/3 | 37.5 / 28.7 | 40.9 |
| `legion-736x1280-conf34-wycinki-NPU` | 3204 / 4312 | 21/21 | 18 | 10 | 30 / 1273 | 2/3 | 31.4 / 23.2 | 47.3 |
| `legion-736x1280-zoom-wycinki-NPU` | 3280 / 4312 | 21/21 | 15 | 11 | 97 / 1273 | 3/3 | 21.9 / 11.0 | 75.7 |
| `1280px-736x1280-NPU` | 1360 / 4312 | 15/21 | 35 | 7 | 17 / 1273 | 1/3 | 45.6 / 35.9 | 33.1 |

Wszystkie filmy, cztery warianty (komórka: klatki z alarmem w `sluzby` / opóźnienie alarmu w klatkach; „neg.” to klatki z alarmem w segmencie `negatyw`):

| Film | `n640-zoom-NPU` | `legion-736x1280-NPU` | `legion-736x1280-wycinki-NPU` | `1280px-736x1280-NPU` |
|---|---|---|---|---|
| 1 | neg. 13 | neg. 54 | neg. 0 | neg. 17 |
| 10s | 79 / 14 | 79 / 14 | 79 / 14 | 0 / brak |
| 11s | 199 / 9 | 179 / 12 | 178 / 10 | 97 / 39 |
| 12s | 183 / 8 | 187 / 8 | 192 / 6 | 128 / 8 |
| 13s | 124 / 6 | 127 / 6 | 127 / 6 | 107 / 6 |
| 14s | 177 / 8 | 150 / 13 | 155 / 8 | 35 / 158 |
| 15s | 260 / 9 | 260 / 9 | 260 / 9 | 260 / 9 |
| 16s | 137 / 18 | 137 / 18 | 135 / 20 | 5 / 76 |
| 17s | 149 / 10 | 149 / 10 | 141 / 18 | 101 / 10 |
| 19s | 139 / 58 | 177 / 94 | 161 / 95 | 12 / 147 |
| 2 | neg. 6 | neg. 0 | neg. 0 | neg. 0 |
| 20s | 193 / 14 | 201 / 14 | 201 / 14 | 56 / 14 |
| 21s | 272 / 18 | 204 / 39 | 249 / 39 | 70 / 74 |
| 23s | 95 / 16 | 95 / 16 | 97 / 14 | 44 / 45 |
| 24s | 96 / 17 | 25 / 92 | 25 / 92 | 36 / 35 |
| 3s | 231 / 18 | 232 / 18 | 203 / 47 | 0 / brak |
| 4s | 42 / 21 | 71 / 61 | 77 / 59 | 0 / brak |
| 5s | 102 / 18; neg. 18 | 52 / 20; neg. 0 | 64 / 20; neg. 7 | 0 / brak; neg. 0 |
| 6s | 238 / 41 | 238 / 37 | 227 / 46 | 0 / brak |
| 7s | 105 / 7 | 105 / 7 | 105 / 7 | 105 / 7 |
| 8s | 194 / 24 | 208 / 10 | 208 / 10 | 207 / 10 |
| 9s | 135 / 34 | 135 / 15 | 158 / 19 | 0 / brak |
| najszybsza_w_historii | 113 / 152 | 103 / 149 | 99 / 145 | 97 / 153 |

Wnioski:

1. Model 1280 px (wagi douczone) daje 1360 klatek z alarmem wobec 3263 w ustawieniach domyślnych i alarm w 15 z 21 filmów. Bez alarmu zostają wszystkie cztery filmy z radiowozami (`3s`, `4s`, `5s`, `6s`) oraz `9s` i `10s`. Potwierdza to diagnostykę na klatkach: model nie nadaje się do potoku.
2. Legion 736x1280 (te same wagi, większe wejście, jeden przebieg) wychodzi blisko ustawień domyślnych: 3114 wobec 3263 klatek z alarmem (−4,6%), alarm we wszystkich 21 filmach, 38,9 wobec 36,6 kl./s. Zyskuje na pojazdach dalekich: `19s` 177 wobec 139 klatek, `4s` 71 wobec 42, w `8s` alarm o 14 klatek wcześniej, w `9s` o 19. Traci na pojazdach bliskich i częściowo zasłoniętych: `24s` 25 wobec 96 klatek i alarm 75 klatek (2,5 s) później, `21s` 204 wobec 272 i alarm 21 klatek później.
3. Strata w `24s`: karetka zajmuje dużą część kadru, a model w 736x1280 nie daje dla niej ramki (obraz niżej, klatka 80). Prawdopodobna przyczyna: wagi były trenowane w 640 px, więc w wejściu 1280 px ten sam pojazd ma dwukrotnie większy wymiar w pikselach niż w treningu. Obniżenie progu do 0,34 tego nie zmienia (3113 klatek, `24s` 26 klatek). W ustawieniach domyślnych czerwona ramka z alarmem w klatkach 20 i 35 obejmuje auta na pierwszym planie, a nie samą karetkę.
4. Fałszywe alarmy ustawień domyślnych: 13 klatek w filmie `1` (radiowóz ze zgaszonymi światłami), 6 klatek w filmie `2` (brak służb), 18 klatek w `5s` po zgaszeniu belki. Legion 736x1280 ma 54 klatki w filmie `1` i 0 w pozostałych.
5. `LIGHTBAR_MODE=wycinki` usuwa alarmy w filmach `1` i `2` przy obu modelach pojazdów. Z modelem Legion n640 daje za to 72 klatki alarmu w `5s` po zgaszeniu belki (wobec 18). Z modelem Legion 736x1280 daje najmniej fałszywych alarmów ze wszystkich wariantów (7 klatek, wszystkie w `5s` tuż po zgaszeniu belki) przy 3141 klatkach z alarmem, ale w `3s` alarm przychodzi 29 klatek później niż w ustawieniach domyślnych, a `24s` zostaje bez zmian (25 klatek).
6. W `najszybsza_w_historii` każdy wariant podnosi alarm 135–153 klatki (około 5 s) po wjeździe karetki w kadr. Karetka jest daleko i widziana z góry; większe wejście tego nie poprawia (149 wobec 152 klatek).
7. Pozostałe kombinacje z modelem Legion 736x1280 też nie spełniają kryterium. Próg 0,34 z belką na wycinkach: 3204 klatki z alarmem i 30 fałszywych (23 w filmie `1`). Dodatkowy zoom z belką na wycinkach: 3280 klatek z alarmem (o 17 więcej niż ustawienia domyślne) i alarm w `24s` po 47 klatkach, ale 97 fałszywych klatek w trzech filmach i dwa przebiegi modelu 736x1280 na klatkę z detekcją (75,7 ms wobec 42,6 ms, przy obciążonym laptopie).

![Film 24s, klatki 20, 35, 60, 80: u góry ustawienia domyślne, u dołu Legion 736x1280](docs/pomiar-intel/24s_pasek_n640zoom_i_legion736.jpg)

Film `24s`, klatki 20, 35, 60, 80. Góra: ustawienia domyślne (czerwona ramka z alarmem obejmuje też auta na pierwszym planie). Dół: Legion 736x1280 (w klatce 80 brak ramki mimo dobrze widocznej karetki).

![Film 5s, klatka 200: ustawienia domyślne oznaczają białe auto jako policję, Legion 736x1280 nie](docs/pomiar-intel/5s_kl200_n640zoom_i_legion736.jpg)

Film `5s`, klatka 200 (belka zgaszona). Lewa: ustawienia domyślne oznaczają także białe auto cywilne jako `POLICJA`. Prawa: Legion 736x1280 oznacza tylko radiowóz.

![Film 1, klatka 230: oba warianty wykrywają stojący radiowóz, ustawienia domyślne dodatkowo ramkę przy barierce](docs/pomiar-intel/1_kl230_n640zoom_i_legion736.jpg)

Film `1`, klatka 230. Oba warianty wykrywają stojący radiowóz (`nie miga`); ustawienia domyślne dają dodatkową ramkę przy barierce.

![Film najszybsza_w_historii, klatki 240–392: karetka daleko w kadrze, alarm dopiero w klatce 392](docs/pomiar-intel/najszybsza_karetka_w_kadrze.jpg)

Film `najszybsza_w_historii`, klatki 240–392 (wycinek kadru): karetka jest w kadrze od klatki 240, alarm w ustawieniach domyślnych pojawia się w klatce 392.

Decyzja: ustawienia domyślne zostają takie jak w `test-jakub-pipeline-v2` (Legion n640, zoom, belka na kadrze). Kryterium zmiany modelu domyślnego było: nie traci alarmów względem n640 i nie daje alarmu w filmach bez służb. Żaden wariant nie spełnia obu warunków naraz. Najbliżej jest Legion 736x1280 z belką na wycinkach: 0 klatek alarmu w filmach `1` i `2`, ale o 122 klatki alarmu mniej (−3,7%) i późny alarm w `24s` i `3s`. Włączenie tego wariantu bez zmiany kodu:

```bash
VEHICLE_MODEL=models/pojazdy-legion-n640-736x1280-fp16_openvino_model LIGHTBAR_MODE=wycinki ./start-app.sh
```

Sprawdzenie nowego modelu na laptopie Intel (katalog `/home/intel/projekty/pomiar-kuba1280` ma już silnik, skrypty, dowiązania do filmów i wyniki wariantów z tabeli):

```bash
cd /home/intel/projekty/pomiar-kuba1280
PY=/home/intel/projekty/pomiar-min40/.venv/bin/python
VEHICLE_MODEL=models/<nowy_model>_openvino_model $PY scripts/pomiar_filmow.py \
  --filmy filmy --wyjscie wyniki/<nazwa>-NPU --urzadzenie NPU --etykieta <nazwa>-NPU --bez-syreny
$PY scripts/zestawienie_wariantow.py wyniki --segmenty segmenty-zespol.csv --filmy \
  --kolejnosc n640-zoom-NPU,<nazwa>-NPU
```

Jedno przejście po 24 filmach trwa na NPU około 2,5 minuty.

Ustawienia domyślne na NPU i iGPU (24 filmy, 5903 klatki). Pomiar iGPU szedł, gdy inna osoba z zespołu przetwarzała na laptopie wideo (obciążenie systemu około 6), więc FPS iGPU jest niemiarodajny (dolne oszacowanie). Pełnego pomiaru na CPU laptopa nie ma: został przerwany, żeby zwolnić laptop. Suma klatek z alarmem obejmuje wszystkie filmy, także `18s` i segmenty `negatyw`, i pokazuje, czy wynik zależy od urządzenia.

| Wariant | Urządzenie | FPS łącznie | FPS najwolniejszego filmu | Średnio ms na klatkę z detekcją | Największe p95 ms | Klatki z alarmem (wszystkie filmy) |
|---|---|---|---|---|---|---|
| `n640-zoom` | NPU | 36.6 | 29.3 | 42.6 | 54.8 | 3368 |
| `n640-zoom` | GPU | 8.8 | 5.3 | 174.1 | 363.4 | 3380 |

Arkusze stykowe filmów zespołu (6 klatek z każdego filmu; wycinek wokół pojazdu tam, gdzie ustawienia domyślne dały alarm, napis `ALARM` to wynik tego wariantu):

![Filmy 1, 2, 3s, 4s, 5s, 6s](docs/pomiar-intel/filmy_zespolu_arkusz_1.jpg)

![Filmy 7s–12s](docs/pomiar-intel/filmy_zespolu_arkusz_2.jpg)

![Filmy 13s–18s](docs/pomiar-intel/filmy_zespolu_arkusz_3.jpg)

![Filmy 19s, 20s, 21s, 23s, 24s, najszybsza_w_historii](docs/pomiar-intel/filmy_zespolu_arkusz_4.jpg)

## Fine-tuning modelu 1280 px

Wniosek z pomiarów:

- Douczanie na zbiorze, z którego powstał model 1280 px, dało model, który na filmach nie rozpoznaje służb. Każdy nowy model trzeba sprawdzić `scripts/diagnostyka_klatek.py` i `scripts/pomiar_filmow.py` na filmach, zanim trafi do potoku, bo mAP na własnym zbiorze walidacyjnym tego nie wykrywa.
- Kolejne douczanie robić na zbiorze Legiona (`C:\miniony\pojazdy\data.yaml`), z którego pochodzi model działający na filmach.
- Wariant bez treningu, te same wagi Legiona w 736x1280 (`models/pojazdy-legion-n640-736x1280-fp16_openvino_model`), dał na NPU 3114 wobec 3263 klatek z alarmem (−4,6%). Zysk jest na pojazdach dalekich (`19s`, `4s`, `8s`, `9s`), strata na bliskich (`24s`: alarm 2,5 s później). Prawdopodobna przyczyna: wagi widziały w treningu (640 px) pojazdy o połowę mniejsze w pikselach. Wniosek dla treningu: douczać w `imgsz=1280` z augmentacją skali (`scale=0.9` w komendzie niżej), żeby model widział w tym wejściu pojazdy i małe, i duże.
- Kryterium przyjęcia nowego modelu (24 filmy zespołu, NPU, wynik wariantu `n640-zoom-NPU`): co najmniej 3263 klatki z alarmem w segmentach `sluzby`, nie więcej niż 37 klatek alarmu w segmentach `negatyw`, alarm we wszystkich 21 filmach z segmentem `sluzby`.

Dotychczasowe treningi szły na ustawieniach domyślnych Ultralytics: `optimizer=auto` (AdamW, lr0 0,00111), 60 epok, batch 16–32, `scale` 0,5–0,7. `optimizer=auto` ignoruje podane `lr0`, więc optymalizator musi być jawny. Hipoteza (nie była mierzona): zbiór to zdjęcia z dużymi pojazdami, a problemem są pojazdy dalekie, dlatego ogólny mAP nie rośnie.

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
| `start-dlstreamer.sh` | potok Intel DL Streamer (z systemu albo w Dockerze): `gvadetect` dla pojazdów i opcjonalnie dla belki, zapis JSON Lines |
| `requirements.txt` | pakiety z PyPI |
| `models/` | modele OpenVINO i wagi (tabela wyżej), `siren_reference.npz`, `plots/` |
| `models/README.md` | opis modelu YOLO26n 512 px: metryki, trening, wykresy |
| `models/pojazdy-1280px/` | wagi, eksport, wyniki walidacji i README modelu 1280 px |
| `models/pojazdy-1280px-736x1280-fp16_openvino_model/`, `models/pojazdy-legion-n640-736x1280-fp16_openvino_model/` | eksporty prostokątne 736x1280 FP16 |
| `.cache/openvino` | pamięć podręczna skompilowanych modeli (generowana) |
| `scripts/` | `pomiar_filmow.py` (pomiar silnika na filmach), `diagnostyka_klatek.py` (diagnostyka modeli na klatkach), `zestawienie_wariantow.py` (tabele wariantów z wyników pomiaru), `sprawdz_json.py` (kontrola formatu JSON z zadania), `diagnostyka_klas.py` (klasy na ścieżkach i źródło alarmu), `wykresy_polaczenia.py` (wykresy do sekcji o połączeniu z `wersja-z-rana-v2`) |
| `docs/dysk-sieciowy.md` | dostęp do wspólnego dysku z danymi |
| `docs/app-siec-wynik.jpg` | zrzut aplikacji otwartej z innego komputera w sieci |
| `docs/app-polaczone-live.jpg` | zrzut aplikacji po połączeniu z `wersja-z-rana-v2`, w trakcie analizy |
| `docs/rysowanie-przed-po-film2.jpg`, `docs/rysowanie-przed-po-film21s.jpg` | ta sama klatka wynikowego MP4 przed zmianą rysowania i po niej |
| `docs/wykres-warianty-wersja-z-rana.png`, `docs/wykres-zmiany-klasy.png`, `docs/wykres-macierz-pomylek.png` | wykresy z `scripts/wykresy_polaczenia.py` |
| `docs/belka-5s-przed-po.jpg`, `docs/belka-21s-ignoruj-model.jpg` | te same klatki wynikowego MP4 dla różnych wartości `LIGHTBAR_STATE` |
| `docs/diagnostyka/` | `podsumowanie.md` (wyniki diagnostyki na klatkach) i 6 obrazów porównawczych |
| `docs/pomiar-intel/` | pomiar na 24 filmach zespołu (NPU): `segmenty-zespol.csv`, `zestawienie.md`, podkatalogi wariantów z `wyniki.csv` i `alarmy.csv`, obrazy porównawcze i 4 arkusze stykowe filmów |
| `dane/` | zdjęcia i filmy (poza git, `.gitignore`) |
| `.streamlit/config.toml` | motyw interfejsu (reszta katalogu jest w `.gitignore`) |
| `.venv/` | środowisko tworzone przez `start-app.sh` (poza git) |
| `ei-dzwiek_syren-classifier-tensorflow-lite-float32-model.3.lite` | klasyfikator syren w formacie TensorFlow Lite z gałęzi `main` (commit `233af71`); potok go nie używa |

## Stan etapów

| Etap | Stan |
|---|---|
| Silnik OpenVINO z modelami z `models/` (n640, KLT, HSV) | gotowe |
| Analiza syreny w audio | gotowe |
| Refaktor `intel_pipeline.py` (zmienne środowiskowe, wejście z modelu, kontrola klas, `LAST_RUN`, `CACHE_DIR`), commit `0b186d6` | gotowe |
| Eksporty prostokątne 736x1280 FP16 (1280 px wagi douczone, Legion 736x1280) | gotowe |
| `scripts/pomiar_filmow.py`, `scripts/diagnostyka_klatek.py` | gotowe |
| Diagnostyka na klatkach, zestaw `dane-wideo-sluzby` | gotowe |
| Diagnostyka na klatkach z filmów zespołu | gotowe |
| Pełny pomiar wariantów na 24 filmach zespołu (NPU) i wybór modelu domyślnego | gotowe, domyślny bez zmian |
| NPU z wejściem 736x1280 | zweryfikowane pełnym pomiarem (38,9 kl./s całego potoku) |
| iGPU | działa: 24 z 24 filmów, wynik zbliżony do NPU (3278 wobec 3263 klatek z alarmem w `sluzby`); FPS niemiarodajny (8,8 kl./s przy obciążonym laptopie), tabela urządzeń w sekcji „Pomiar na filmach zespołu” |
| CPU laptopa Intel | pełny pomiar przerwany, niezmierzone; na CPU działała diagnostyka klatek (laptop) i testy poprawności (MacBook) |
| `LIGHTBAR_MODE=wycinki` | zmierzone, opcja: usuwa alarmy w filmach `1` i `2`, z Legion n640 dodaje 72 klatki alarmu w `5s` po zgaszeniu belki |
| Tryb Intel DL Streamer (`INTEL_PIPELINE_BACKEND=dlstreamer`) | działa na NPU i CPU: 24 z 24 filmów, 3035 klatek z alarmem wobec 3294 w trybie domyślnym (przed `LIGHTBAR_STATE`: 2739 wobec 3263); GPU niezmierzone; uruchamiany w Dockerze, natywna instalacja DL Streamera niesprawdzona |
| Kontrola formatu JSON z zadania (`scripts/sprawdz_json.py`) | gotowe, 0 odstępstw w 24 filmach |
| Połączenie z `wersja-z-rana-v2`: głosowanie klasy, rysowanie pojazdów z belką, `ROOF_ROI`, `DLS_MODE`, interfejs `app.py` | gotowe; w commicie `349750d` JSON na 24 filmach identyczny jak przed połączeniem, na obu silnikach |
| `LIGHTBAR_STATE`: klasa z modelu belki w decyzji o alarmie, domyślnie `nigdy` | gotowe; 6 wartości zmierzonych na 24 filmach (NPU), oba silniki przetestowane z ustawieniem domyślnym; strata 84 klatek alarmu w filmie `19s` niewyjaśniona |
| Detekcja i potok DL Streamer z `wersja-z-rana-v2` | zmierzone, nieprzeniesione: mniej klatek z alarmem w `sluzby` (2182 i 2455 wobec 3263 i 2739) |
| `app.py` na laptopie Intel, oba silniki na NPU (przebieg przez `streamlit.testing`, film `15s`, z analizą syreny) | działa bez wyjątków: OpenVINO 260 z 269 klatek z alarmem przy 26,2 kl./s, Intel DL Streamer 257 z 269 przy 23,8 kl./s; kliknięcia w przeglądarce sprawdzone tylko dla silnika OpenVINO (wiersz niżej) |
| `app.py` otwarta z innego komputera w sieci (`APP_ADDRESS=0.0.0.0`) | działa: film `15s`, `AUTO`, OpenVINO, 260 z 269 klatek z alarmem, 18,0 kl./s; silnik DL Streamer i wgranie pliku przez przeglądarkę z innego komputera niesprawdzone |
| Fine-tuning według procedury wyżej | niewykonane |

Rozwój i testy poprawności: MacBook Air M1, tylko CPU. Docelowy sprzęt: laptop Intel Core Ultra 7 165U (CPU, iGPU, NPU), OpenVINO 2026.5.

Znane ograniczenia:

- Domyślny ROI dachu (górne 25% ramki pojazdu) sprawia, że `lightbar_box_2d` w JSON bywa oszacowaniem, a nie detekcją. Alarm nie wymaga wtedy detekcji belki.
- Pojazd, u którego model belki podaje tylko `swiatla_wylaczone`, nie dostaje alarmu, nawet gdy analiza HSV widzi miganie (`LIGHTBAR_STATE=nigdy`). W filmie `19s` zabiera to 84 klatki alarmu i przesuwa pierwszy alarm z klatki 58 na 109.
- Trzy detekcje `swiatla_wlaczone` w ciągu sekundy dają alarm bez migania w HSV, więc błąd klasy modelu belki przenosi się na alarm.
- Nieaktywny pojazd służb bez belki wykrytej modelem nie jest rysowany; daleki pojazd pojawia się na obrazie dopiero z alarmem albo po wykryciu belki.
- Wizualizacja sygnalizacji świetlnej w `app.py` pokazuje stan `emergency_active`; nie steruje żadnym urządzeniem.
- FPS na ekranie zawiera kompilację modelu, analizę audio i kodowanie x264, więc nie jest czasem samej inferencji; czas inferencji podaje `infer_ms` i `LAST_RUN`.
- Panel „Telemetria sprzętu (pomiar)” w `app.py` mierzy NPU dla całego systemu (licznik `npu_busy_time_us` sterownika `intel_vpu`), a iGPU tylko dla procesu aplikacji (czas pracy silników GPU z `/proc/self/fdinfo`, sterownik i915). W trybie DL Streamer inferencja idzie w kontenerze, więc iGPU pokaże 0%. Poza Linuksem albo bez tych liczników panel pokazuje „brak pomiaru”.
- Klasy `inne_sluzby` i `zwykly` są odrzucane przy detekcji; pojazd z inną służbą nie wywoła alarmu.
- Alarm przy radiowozie ze zgaszonymi światłami (ustawienia domyślne): 10 klatek w `5s` po zgaszeniu belki (klatki 141–150); przed `LIGHTBAR_STATE` było to 13 klatek w filmie `1` i 18 klatek w `5s`.
- Daleka karetka w `najszybsza_w_historii`: alarm około 5 s po wjeździe w kadr, w każdym wariancie.
- JSON zawiera w `vehicles` tylko pojazdy z aktywnym alarmem (`intel_pipeline.py`, `vehicles=active`). Tak wymaga zadanie (lista pusta, gdy `emergency_active` jest fałszem), więc wykryty pojazd służb bez migania nie trafia do JSON.
- Etykiety filmów zespołu są na poziomie segmentów, nie klatek.
- Katalog `venv/` i pliki `output_annotated.mp4`, `output_metadata.json` zostały usunięte z gałęzi, ale są w historii git, więc klon repo nie jest przez to mniejszy.
- `start-dlstreamer.sh` uruchomiony ręcznie bez argumentów wskazuje domyślnie na film `/srv/filmy/filmy_flat/3s.mp4` i katalog `model-demo_openvino_model/`, którego nie ma w repo; silnik zawsze podaje film i modele argumentami.
- Tryb DL Streamer kończy analizę wyjątkiem, gdy liczba klatek z GStreamera różni się od liczby z OpenCV; na filmach zespołu to nie wystąpiło, filmy ze zmiennym FPS niesprawdzone.
- Tryb DL Streamer pokazuje pierwszą klatkę dopiero po detekcji całego filmu: około 2,3 s i połowa długości filmu 30 kl./s (film `15s`: 6,6 s, `5s`: 10,6 s).
- Filmy inne niż 1280x720 przy 30 kl./s nie były mierzone (1080p, 1440p, 4K, 60 kl./s).
- `app.py`: przycisk „Zatrzymaj odtwarzanie” nie wyłącza trybu auto-odtwarzania; wynikowy MP4 jest wczytywany w całości do pamięci przy każdym odświeżeniu strony; zmiana ustawień w trakcie analizy przerywa ją; metryka „Detekcje Lightbar” jest zawsze równa liczbie klatek z alarmem.
- `start-app.sh` sprawdza tylko import `cv2`, `openvino`, `streamlit`; brak `imageio_ffmpeg`, `psutil` albo `pandas` nie uruchomi doinstalowania zależności.

## Odstępstwa od `test-jakub-pipeline-v2`

| Zmiana | Powód |
|---|---|
| Modele i ścieżki ze zmiennych `VEHICLE_MODEL`, `LIGHTBAR_MODEL` zamiast stałych w kodzie | podmiana modelu bez edycji kodu |
| Rozmiar wejścia z `compiled.input(0).shape`, osobny letterbox dla każdego modelu | wersja v2 miała 640 wpisane na sztywno i jeden tensor dla obu modeli; pojazdy 1280 i belka 640 by się wywróciły |
| Progi `VEHICLE_CONF`, `VEHICLE_CONF_ZOOM`, `LIGHTBAR_CONF` ze zmiennych | progi 0,44 / 0,34 / 0,20 były dobrane pod model n640 |
| Przejście „zoom” sterowane `PIPELINE_ZOOM` (`auto`: wyłączone dla wejścia 1024 px i szerszego) | zoom to drugi pełny przebieg modeli (około 2x koszt); większe wejście widzi dalekie pojazdy w jednym przebiegu, ale wagi trenowane w 640 px gubią w nim pojazdy bliskie (film `24s`), dlatego domyślnie zostaje model 640 z zoomem |
| Czas inferencji (`infer_ms`, `LAST_RUN`) i `CACHE_DIR` w `.cache/openvino` | FPS na ekranie zawiera kompilację, audio i x264; bez pamięci podręcznej NPU i iGPU kompilują modele przy każdym uruchomieniu |
| Kontrola kolejności klas z `metadata.yaml` | inna kolejność dałaby błędne klasy bez komunikatu |
| Eksporty prostokątne 736x1280 FP16 (1280 px wagi douczone i Legion 736x1280) | 44% wejścia kwadratu 1280x1280 to szare pasy dla wideo 16:9 |
| `LIGHTBAR_MODE=wycinki` jako opcja | belka dalekiego auta ma kilka pikseli na pełnym kadrze 640; wcześniejszy pomiar zespołu na filmie 15 s (dokument `docs/jeden-czy-dwa-modele.md` z innej gałęzi, nie ma go w tej) pokazał światła w 137 klatkach zamiast 53. Pomiar na 24 filmach (NPU): wycinki usuwają alarmy w filmach `1` i `2`, z Legion n640 dodają 72 klatki alarmu w `5s` po zgaszeniu belki (wobec 18), więc zostaje opcją |
| `requirements.txt`: dopisane `imageio-ffmpeg`, `psutil`, `pandas`, `matplotlib` | importy w `intel_pipeline.py`, `siren_audio.py`, `app.py` i `scripts/wykresy_polaczenia.py`; świeża instalacja przez `start-app.sh` kończyła się błędem importu |
| README przepisany | poprzedni opisywał model YOLO26n 512 px, którego silnik OpenVINO już nie używa |
| Panel „Telemetria Hardware” w `app.py`: pomiar NPU i iGPU zamiast stałych 78% i 64% | wartości były wpisane w kodzie i nie zależały od pracy sprzętu. Sprawdzone na laptopie Intel (film `11s`, 3 s próbki): spoczynek NPU 0% / iGPU 0%; inferencja na NPU 41% / 0%; na iGPU 0% / 25%; na CPU 0% / 0% |
| Backend DL Streamer przepisany na modele z `VEHICLE_MODEL` i `LIGHTBAR_MODEL` (dwa `gvadetect`, klasy po nazwie etykiety, progi w Pythonie, próg `gvadetect` 0,25 → 0,1) | poprzednia wersja kończyła się wyjątkiem `JSONDecodeError` na pustej ostatniej linii pliku JSON Lines, a jej model YOLO26n 512 px dał 0 detekcji w 269 klatkach filmu `15s`. Tryb domyślny bez zmian: JSON dla `15s` i `7s` na NPU identyczny przed zmianą i po niej (`cmp`) |
| Wybór silnika (OpenVINO albo Intel DL Streamer) w panelu bocznym `app.py`, przekazywany do `process_video` nowym parametrem `backend` | tryb DL Streamer da się pokazać z interfejsu bez restartu aplikacji. Parametr zamiast zmiennej środowiskowej, bo zmienna jest wspólna dla całego procesu: przy dwóch osobach korzystających z aplikacji wybór jednej zmieniał silnik drugiej |
| `start-dlstreamer.sh`: urządzenie `AUTO` zamieniane na NPU (gdy jest w systemie) albo CPU | `gvadetect` z `device=AUTO` liczył w kontenerze na CPU, a `AUTO` jest domyślną pozycją w `app.py` |
| `start-app.sh`: adres i port ze zmiennych `APP_ADDRESS` i `APP_PORT` | uruchomienie aplikacji dla innych komputerów w sieci bez edycji skryptu; domyślnie nadal `127.0.0.1` |
| Klasa ścieżki z głosowania ważonego pewnością zamiast klasy z ostatniej detekcji (z `wersja-z-rana-v2`) | etykieta na obrazie zmieniała się 128 razy na 24 filmach; po zmianie 12 razy |
| Nieaktywny pojazd służb rysowany tylko z belką z modelu albo do 0,8 s po alarmie (z `wersja-z-rana-v2`), `DRAW_UNCONFIRMED=1` przywraca rysowanie wszystkich | model pojazdów daje klasę służb także zwykłym samochodom i obiektom przy drodze (film `2`: 38 detekcji służb bez pojazdu służb w kadrze) |
| `ROOF_ROI` (`luzny`, `ostry`, `brak`) i `DLS_MODE` | opcje z `wersja-z-rana-v2`; pomiar nie pokazał zysku z `ostry` ani `brak`, więc domyślne zachowanie się nie zmieniło |
| `LIGHTBAR_STATE`, domyślnie `nigdy`: alarm także z klasy `swiatla_wlaczone`, bez alarmu dla pojazdu z samą klasą `swiatla_wylaczone` | w filmie `5s` radiowóz z włączonymi światłami miał miganie w HSV tylko w klatkach 20–71 i 131–136, a białe auto obok dostawało alarm w klatkach 18–138; pomiar: 3294 i 10 klatek wobec 3263 i 37, mediana opóźnienia alarmu 14 wobec 17 klatek. `LIGHTBAR_STATE=ignoruj` przywraca poprzednie zachowanie |
| Z gałęzi usunięte `venv/` (8023 pliki, 620 MB, środowisko z Windows), `output_annotated.mp4` (51 MB) i `output_metadata.json`; dopisane do `.gitignore` | pliki generowane; środowisko tworzy `start-app.sh` w `.venv/`, a wynik zapisuje każde uruchomienie potoku |
| `start-app.sh` bez sprawdzania systemowego `ffmpeg`; `.streamlit/config.toml` z `maxUploadSize = 4000` | kod używa wyłącznie binarki z `imageio-ffmpeg`, a skrypt kończył się błędem na maszynie bez `ffmpeg`; domyślny limit wgrywania Streamlit to 200 MB |
| Podgląd na żywo w `app.py` zmniejszany do 960 px szerokości; FPS z pliku poza zakresem 1–240 zastępowany przez 30 (z komunikatem na stderr) | pełna klatka 1440p albo 4K wysyłana do przeglądarki co 3. klatkę spowalnia potok; błędny FPS w kontenerze psuje okna czasowe śledzenia i migania. Obie zmiany nie zmieniają JSON dla filmów zespołu |
| `app.py` z `wersja-z-rana-v2` (commit `9494422`) z dodaną listą „Silnik potoku” i zmierzoną telemetrią | jeden interfejs dla zespołu; wybór silnika jest potrzebny do pokazania trybu DL Streamer, a telemetria w poprzedniej wersji interfejsu była stałymi liczbami |

## Dane

Zdjęcia i filmy leżą na wspólnym dysku zespołu: [docs/dysk-sieciowy.md](docs/dysk-sieciowy.md). Dane nie są w repo.
