"""Interfejs Streamlit: analiza nagrania MP4 pod kątem pojazdów uprzywilejowanych."""
import io
import os
import tempfile
import traceback
import wave
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil
import streamlit as st

st.set_page_config(
    page_title="Pojazdy uprzywilejowane",
    layout="wide",
)

DEVICES = ["AUTO", "CPU", "GPU", "NPU"]
ALARM_COLOR = "#FF6B6B"
ACCENT_COLOR = "#4DB3FF"
NEUTRAL_COLOR = "#B8C2CF"


@st.cache_resource
def _load_engine():
    """Zwraca (nazwa, process_video). Silnik wybiera POJAZDY_SILNIK: intel (domyślnie) albo pipeline."""
    name = os.environ.get("POJAZDY_SILNIK", "intel").strip().lower()
    if name == "pipeline":
        from pipeline import process_video
        return "pipeline", process_video
    from intel_pipeline import process_video
    return "intel_pipeline", process_video


@st.cache_data
def _beep_wav() -> bytes:
    rate, duration = 22050, 0.22
    t = np.linspace(0, duration, int(rate * duration), False)
    tone = 0.35 * np.sin(2 * np.pi * 880 * t) + 0.25 * np.sin(2 * np.pi * 1175 * t)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(np.int16(tone * 32767).tobytes())
    return buf.getvalue()


def _video_fps(path: str) -> float:
    cap = cv2.VideoCapture(path)
    try:
        return float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()


def _has_lightbar(rec: dict) -> bool:
    return any("lightbar_box_2d" in v for v in rec.get("vehicles", []))


def _run_analysis(source: str, device: str, upload) -> None:
    """Uruchamia silnik i zapisuje wynik w session_state. Błędy pokazuje jako st.error."""
    for key in ("result", "alarm_pending"):
        st.session_state.pop(key, None)
    if upload is None:
        if not source or not Path(source).is_file():
            st.error("Nie znaleziono pliku pod podaną ścieżką.")
            return
        if Path(source).suffix.lower() != ".mp4":
            st.error("Plik musi mieć rozszerzenie .mp4.")
            return

    # Katalog roboczy znika zaraz po odczycie wyników; odtwarzacz, pobieranie
    # i podgląd klatek korzystają z bajtów w session_state.
    with tempfile.TemporaryDirectory(prefix="pojazdy_") as tmp:
        workdir = Path(tmp)
        if upload is not None:
            source = str(workdir / "wejscie.mp4")
            Path(source).write_bytes(upload.getbuffer())
        out_video = str(workdir / "wynik.mp4")
        out_json = str(workdir / "wynik.json")
        progress = st.progress(0.0, text="Uruchamianie modelu")
        try:
            engine_name, process_video = _load_engine()
            records, fps = process_video(
                source,
                out_video,
                out_json,
                device,
                lambda p: progress.progress(min(max(float(p), 0.0), 1.0),
                                            text=f"Analiza: {int(float(p) * 100)}%"),
            )
            video_bytes = Path(out_video).read_bytes()
            json_bytes = Path(out_json).read_bytes()
            video_fps = _video_fps(out_video)
        except Exception as exc:
            progress.empty()
            st.error(f"Analiza nie powiodła się: {type(exc).__name__}: {str(exc)[:200]}")
            with st.expander("Szczegóły"):
                st.code(traceback.format_exc())
            return
        progress.empty()
    st.session_state["result"] = {
        "records": records,
        "fps": float(fps),
        "video": video_bytes,
        "json": json_bytes,
        "video_fps": video_fps,
        "engine": engine_name,
        "device": device,
        "source_name": Path(source).name if upload is None else upload.name,
    }
    st.session_state["alarm_pending"] = True


# --- Panel boczny ---
with st.sidebar:
    st.header("Ustawienia")
    device = st.selectbox(
        "Urządzenie inferencji",
        DEVICES,
        index=1,
        help="CPU działa wszędzie. GPU i NPU wymagają sprzętu Intela ze sterownikami OpenVINO.",
    )
    st.divider()
    st.caption("Obciążenie od poprzedniego odświeżenia strony")
    cpu_col, ram_col = st.columns(2)
    cpu_col.metric("CPU", f"{psutil.cpu_percent(interval=None):.0f}%")
    ram_col.metric("RAM", f"{psutil.virtual_memory().percent:.0f}%")

# --- Nagłówek ---
st.title("Wykrywanie pojazdów uprzywilejowanych z włączonymi światłami")
st.write(
    "Analiza przebiega lokalnie, bez wysyłania nagrania do internetu (OpenVINO). "
    "Wejście: plik MP4. Wyjście: MP4 z ramkami wokół pojazdów i belek świetlnych "
    "oraz plik JSON z wynikiem dla każdej klatki."
)

# --- Wybór pliku ---
source_mode = st.radio("Źródło nagrania", ["Wgraj plik", "Ścieżka lokalna"], horizontal=True)
upload = None
local_path = ""
if source_mode == "Wgraj plik":
    upload = st.file_uploader(
        "Plik MP4",
        type=["mp4"],
        help="Domyślny limit Streamlit to 200 MB na plik (server.maxUploadSize).",
    )
else:
    local_path = st.text_input(
        "Ścieżka do pliku MP4",
        placeholder="/Users/nazwa/film.mp4",
    ).strip()

sound_enabled = st.toggle("Sygnał dźwiękowy po zakończeniu analizy z alarmem", value=False)

can_run = upload is not None or bool(local_path)
if st.button("Uruchom analizę", type="primary", width="stretch", disabled=not can_run):
    _run_analysis(local_path, device, upload)

result = st.session_state.get("result")

# --- Stan pusty ---
if result is None:
    st.subheader("Jak zacząć")
    st.markdown(
        "1. Wgraj plik MP4 albo podaj ścieżkę do pliku na tym komputerze.\n"
        "2. Wybierz urządzenie w panelu bocznym (CPU działa zawsze).\n"
        "3. Kliknij „Uruchom analizę”. Czas zależy od długości nagrania i urządzenia.\n\n"
        "Wgrywany plik może mieć najwyżej 200 MB (domyślny limit Streamlit). "
        "Dłuższe nagrania podaj jako ścieżkę lokalną. Nagranie nie opuszcza komputera."
    )
    st.stop()

# --- Wynik ---
records = result["records"]
total = len(records)
if total == 0:
    st.warning("Silnik nie zwrócił żadnej klatki. Sprawdź, czy plik zawiera obraz.")
    st.stop()

alarm_idx = [i for i, r in enumerate(records) if r.get("emergency_active")]
active = len(alarm_idx)
lightbar_frames = sum(1 for r in records if _has_lightbar(r))
max_conf = max((v.get("confidence", 0.0) for r in records for v in r.get("vehicles", [])), default=0.0)
fps = result["fps"]
frame_ms = 1000.0 / fps if fps > 0 else 0.0
vfps = result["video_fps"]

if active:
    first = f"pierwszy w {alarm_idx[0] / vfps:.1f} s" if vfps > 0 else f"pierwszy w klatce {alarm_idx[0]}"
    st.error(
        f"Alarm: pojazd uprzywilejowany z włączonymi światłami w {active} z {total} klatek, {first}."
    )
    if st.session_state.get("alarm_pending") and sound_enabled:
        st.audio(_beep_wav(), format="audio/wav", autoplay=True)
else:
    st.success(f"Brak alarmu: w {total} klatkach nie wykryto pojazdu uprzywilejowanego z włączonymi światłami.")
st.session_state["alarm_pending"] = False

backend = records[0].get("backend")
details = f"Plik: {result['source_name']}. Silnik: {result['engine']}. Urządzenie: {result['device']}."
if backend:
    details += f" Backend: {backend}."
st.caption(details)

row1 = st.columns(3)
row1[0].metric("Średni FPS potoku", f"{fps:.1f}")
row1[1].metric("Czas na klatkę (z FPS)", f"{frame_ms:.0f} ms")
row1[2].metric("Klatki z alarmem", f"{active} / {total}")
row2 = st.columns(3)
row2[0].metric("Klatki z ramką belki", f"{lightbar_frames}")
row2[1].metric("Maks. pewność detekcji", f"{max_conf * 100:.0f}%")

col_vid, col_json = st.columns([3, 2])
with col_vid:
    st.subheader("Wideo z ramkami")
    st.video(result["video"])
    st.download_button("Pobierz wideo (MP4)", result["video"],
                       file_name="wynik.mp4", mime="video/mp4", width="stretch")

with col_json:
    st.subheader("Wynik dla wybranej klatki")
    start = alarm_idx[0] if alarm_idx else 0
    if total > 1:
        number = st.slider("Numer klatki", 0, total - 1, start)
    else:
        number = 0
    cur = records[number]
    if cur.get("emergency_active"):
        st.error(f"Klatka {number}: alarm, pojazd uprzywilejowany z włączonymi światłami.")
        if _has_lightbar(cur):
            st.write("W klatce jest współrzędna belki świetlnej (`lightbar_box_2d`).")
    else:
        st.info(f"Klatka {number}: brak alarmu.")
    st.json({"emergency_active": cur.get("emergency_active", False),
             "vehicles": cur.get("vehicles", [])})
    st.download_button("Pobierz JSON dla wszystkich klatek", result["json"],
                       file_name="wynik.json", mime="application/json", width="stretch")

# --- Wykresy ---
st.subheader("Przebieg po klatkach")
frames = list(range(total))
c1, c2 = st.columns(2)
with c1:
    st.caption(
        f"Alarm w kolejnych klatkach (1 = alarm, 0 = brak). Alarm w {active} z {total} klatek."
    )
    df_alarm = pd.DataFrame({"Klatka": frames,
                             "Alarm": [1 if r.get("emergency_active") else 0 for r in records]}
                            ).set_index("Klatka")
    st.area_chart(df_alarm, color=ALARM_COLOR, height=200)
with c2:
    has_strobe = any("strobe_energy" in r for r in records)
    cols = {"Maks. pewność detekcji (0–1)": [
        max((v.get("confidence", 0.0) for v in r.get("vehicles", [])), default=0.0)
        for r in records]}
    colors = [ACCENT_COLOR]
    if has_strobe:
        cols["Energia błysków (0–1)"] = [r.get("strobe_energy", 0.0) for r in records]
        colors.append(NEUTRAL_COLOR)
        st.caption("Pewność detekcji i energia błysków w kolejnych klatkach.")
    else:
        st.caption("Pewność detekcji w kolejnych klatkach (silnik nie zwraca energii błysków).")
    df_conf = pd.DataFrame({"Klatka": frames, **cols}).set_index("Klatka")
    st.line_chart(df_conf, color=colors, height=200)
