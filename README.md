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
