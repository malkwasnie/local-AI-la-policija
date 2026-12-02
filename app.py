import streamlit as st
from pathlib import Path
import glob
import shutil
import subprocess
import tempfile
import os
import time
import cv2
import imageio_ffmpeg
import psutil

ffmpeg_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")

import base64
import io
import wave
import pandas as pd
import numpy as np
import openvino as ov
from intel_pipeline import process_video

st.set_page_config(
    page_title="Intel Edge AI | Detekcja Pojazdów Uprzywilejowanych",
    layout="wide"
)

st.markdown("""
<style>
    .stMetric {
        background-color: #131A2A;
        border: 1px solid #1E293B;
        padding: 12px 16px;
        border-radius: 8px;
    }
    div[data-testid="stSidebar"] {
        background-color: #0E1320;
        border-right: 1px solid #1E293B;
    }
    @keyframes pulse-glow-green {
        0%, 100% { box-shadow: 0 0 12px #22c55e, 0 0 24px rgba(34, 197, 94, 0.5); }
        50% { box-shadow: 0 0 20px #4ade80, 0 0 36px rgba(74, 222, 128, 0.85); }
    }
    @keyframes pulse-glow-red {
        0%, 100% { box-shadow: 0 0 12px #ef4444, 0 0 24px rgba(239, 68, 68, 0.5); }
        50% { box-shadow: 0 0 20px #f87171, 0 0 36px rgba(248, 113, 113, 0.85); }
    }
    @keyframes lane-dash {
        0% { background-position: 0 0; }
        100% { background-position: 40px 0; }
    }
    .traffic-box {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 18px 22px;
        margin-top: 8px;
    }
    .traffic-grid {
        display: flex;
        justify-content: space-around;
        align-items: center;
        gap: 24px;
        flex-wrap: wrap;
    }
    .signal-card {
        display: flex;
        align-items: center;
        gap: 18px;
        background: #131C31;
        border: 1px solid #26334D;
        border-radius: 10px;
        padding: 14px 20px;
        min-width: 290px;
    }
    .semaphore {
        background: #090D16;
        border: 2px solid #334155;
        border-radius: 12px;
        padding: 8px;
        display: flex;
        flex-direction: column;
        gap: 8px;
    }
    .lamp {
        width: 24px;
        height: 24px;
        border-radius: 50%;
        background: #1E293B;
        transition: all 0.25s ease;
    }
    .lamp.red-on {
        background: #EF4444;
        animation: pulse-glow-red 1.2s infinite ease-in-out;
    }
    .lamp.green-on {
        background: #22C55E;
        animation: pulse-glow-green 1.2s infinite ease-in-out;
    }
    .road-strip {
        height: 6px;
        border-radius: 3px;
        margin-top: 8px;
        background: repeating-linear-gradient(
            90deg,
            #475569 0px,
            #475569 16px,
            transparent 16px,
            transparent 32px
        );
    }
    .road-strip.active-flow {
        background: repeating-linear-gradient(
            90deg,
            #22C55E 0px,
            #22C55E 16px,
            transparent 16px,
            transparent 32px
        );
        animation: lane-dash 0.7s linear infinite;
    }
</style>
""", unsafe_allow_html=True)


def get_beep_base64():
    sample_rate = 22050
    duration = 0.22
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = 0.35 * np.sin(2 * np.pi * 880 * t) + 0.25 * np.sin(2 * np.pi * 1175 * t)
    audio = np.int16(tone * 32767)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    return base64.b64encode(buf.getvalue()).decode()


def render_traffic_controller(emergency_active: bool, vehicle_count: int = 0):
    if emergency_active:
        main_red, main_green = "", "green-on"
        cross_red, cross_green = "red-on", ""
        main_status = "ZIELONE — PRIORYTET PRZEJAZDU"
        main_color = "#22C55E"
        cross_status = "CZERWONE — RUCH WSTRZYMANY"
        cross_color = "#EF4444"
        banner_text = f"AKTYWNY KORYTARZ RATUNKOWY (wykryte pojazdy: {vehicle_count})"
        banner_bg = "rgba(239, 68, 68, 0.14)"
        banner_border = "#EF4444"
        main_flow = "active-flow"
        cross_flow = ""
    else:
        main_red, main_green = "red-on", ""
        cross_red, cross_green = "", "green-on"
        main_status = "CZERWONE — OCZEKIWANIE"
        main_color = "#EF4444"
        cross_status = "ZIELONE — RUCH STANDARDOWY"
        cross_color = "#22C55E"
        banner_text = "TRYB NORMALNY SKRZYŻOWANIA — BRAK POJAZDÓW UPRZYWILEJOWANYCH"
        banner_bg = "rgba(30, 41, 59, 0.55)"
        banner_border = "#334155"
        main_flow = ""
        cross_flow = "active-flow"

    html = f"""
    <div class="traffic-box">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; flex-wrap:wrap; gap:8px;">
            <span style="font-weight:600; font-size:0.95rem; color:#E2E8F0; letter-spacing:0.03em;">
                STEROWNIK SYGNALIZACJI ŚWIETLNEJ (V2X / PRIORYTET)
            </span>
            <span style="font-size:0.8rem; font-weight:600; padding:4px 10px; border-radius:6px; background:{banner_bg}; border:1px solid {banner_border}; color:#F8FAFC;">
                {banner_text}
            </span>
        </div>
        <div class="traffic-grid">
            <div class="signal-card">
                <div class="semaphore">
                    <div class="lamp {main_red}"></div>
                    <div class="lamp"></div>
                    <div class="lamp {main_green}"></div>
                </div>
                <div style="flex:1;">
                    <div style="font-size:0.78rem; color:#94A3B8; text-transform:uppercase;">Pas A — Kierunek pojazdu</div>
                    <div style="font-size:1.0rem; font-weight:700; color:{main_color}; margin-top:2px;">{main_status}</div>
                    <div class="road-strip {main_flow}"></div>
                </div>
            </div>
            <div class="signal-card">
                <div class="semaphore">
                    <div class="lamp {cross_red}"></div>
                    <div class="lamp"></div>
                    <div class="lamp {cross_green}"></div>
                </div>
                <div style="flex:1;">
                    <div style="font-size:0.78rem; color:#94A3B8; text-transform:uppercase;">Pas B — Kierunek kolizyjny</div>
                    <div style="font-size:1.0rem; font-weight:700; color:{cross_color}; margin-top:2px;">{cross_status}</div>
                    <div class="road-strip {cross_flow}"></div>
                </div>
            </div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


BEEP_B64 = get_beep_base64()

# Liczniki sterowników Intela (Linux). Gdy licznika nie ma, panel pokazuje „brak pomiaru”.
NPU_BUSY_US = "/sys/devices/pci*/*/npu_busy_time_us"  # czas pracy NPU w mikrosekundach (intel_vpu), cały system


def _npu_busy_us():
    for path in sorted(glob.glob(NPU_BUSY_US)):
        try:
            return int(Path(path).read_text())
        except (OSError, ValueError):
            continue
    return None


def _gpu_busy_ns():
    """Czas pracy silników iGPU zużyty przez ten proces (i915, /proc/self/fdinfo), najbardziej zajęty silnik."""
    if not os.path.isdir("/proc/self/fdinfo"):
        return None
    engines, seen = {}, set()
    for path in glob.glob("/proc/self/fdinfo/*"):
        try:
            fields = dict(line.split(":", 1) for line in Path(path).read_text().splitlines() if ":" in line)
        except OSError:
            continue
        client = fields.get("drm-client-id", "").strip()
        if not client or client in seen:
            continue
        seen.add(client)
        for key, value in fields.items():
            if key.startswith("drm-engine-") and not key.startswith("drm-engine-capacity-"):
                engines[key] = engines.get(key, 0) + int(value.split()[0])
    return max(engines.values(), default=0)


def accelerator_sample():
    return time.monotonic(), _npu_busy_us(), _gpu_busy_ns()


def accelerator_load(previous, current):
    """Zmierzone obciążenie NPU i iGPU w % między dwiema próbkami; None, gdy brak licznika."""
    elapsed = current[0] - previous[0]
    npu = gpu = None
    if elapsed > 0 and previous[1] is not None and current[1] is not None:
        npu = min(100.0, max(0.0, (current[1] - previous[1]) / (elapsed * 1e6) * 100))
    if elapsed > 0 and previous[2] is not None and current[2] is not None:
        gpu = min(100.0, max(0.0, (current[2] - previous[2]) / (elapsed * 1e9) * 100))
    return npu, gpu
psutil.cpu_percent(interval=None)


@st.cache_resource
def get_available_ov_devices():
    try:
        return ov.Core().available_devices
    except Exception:
        return ["CPU"]

avail_devices = get_available_ov_devices()

# --- NAGŁÓWEK ---
st.title("Intel Edge AI: Detekcja Pojazdów Uprzywilejowanych")
st.caption(
    "Lokalny potok analityczny Intel DL Streamer / OpenVINO | "
    "Modele detekcji pojazdów i belek świetlnych + analiza pulsowania HSV"
)

# --- SIDEBAR ---
with st.sidebar:
    st.header("Konfiguracja")
    device = st.selectbox(
        "Urządzenie inferencji OpenVINO:",
        ["AUTO", "NPU", "GPU", "CPU"]
    )
    st.caption(f"Wykryte jednostki w systemie: {', '.join(avail_devices)}")
    engine = st.selectbox(
        "Silnik potoku:",
        ["OpenVINO", "Intel DL Streamer"],
        index=1 if os.getenv("INTEL_PIPELINE_BACKEND") == "dlstreamer" else 0,
        help="Intel DL Streamer: detekcja w potoku GStreamer (gvadetect) na wybranym urządzeniu, "
             "bez drugiego przejścia na wycinku kadru. Wymaga DL Streamera w systemie albo Dockera.",
    )
    detect_siren = st.toggle("Analizuj ścieżkę audio (syrena)", value=True)
    sound_enabled = st.toggle("Sygnał dźwiękowy po wykryciu", value=True)
    hsv_sens = st.slider("Czułość detektora błysków HSV:", 0.0, 1.0, 0.5, 0.05)

    st.divider()
    st.subheader("Telemetria sprzętu (pomiar)")
    probe = accelerator_sample()
    cpu_now = psutil.cpu_percent(interval=0.2)
    ram_now = psutil.virtual_memory().percent
    npu_now, gpu_now = accelerator_load(probe, accelerator_sample())

    c1, c2 = st.columns(2)
    cpu_box, ram_box = c1.empty(), c2.empty()
    c3, c4 = st.columns(2)
    npu_box, gpu_box = c3.empty(), c4.empty()

    def show_telemetry(cpu, ram, npu, gpu):
        # krótkie etykiety i wartości bez ułamków: kolumny panelu bocznego ucinają dłuższy tekst
        cpu_box.metric("CPU", f"{cpu:.0f}%")
        ram_box.metric("RAM", f"{ram:.0f}%")
        npu_box.metric("NPU", "brak" if npu is None else f"{npu:.0f}%")
        gpu_box.metric("iGPU (proces)", "brak" if gpu is None else f"{gpu:.0f}%")

    show_telemetry(cpu_now, ram_now, npu_now, gpu_now)
    st.caption("Pomiar: CPU i RAM z psutil, NPU z licznika npu_busy_time_us (cały system), "
               "iGPU z czasu pracy silników GPU tego procesu. Podczas analizy odświeżane co sekundę. "
               "„brak”: system nie udostępnia licznika.")
    st.progress(min(ram_now / 100.0, 1.0), text=f"Pamięć operacyjna: {ram_now:.1f}%")

    st.divider()
    st.subheader("Plik lokalny")
    local_path = st.text_input("Ścieżka do pliku MP4:", placeholder="~/Downloads/film.mp4").strip().strip("\"'")
    downloads = sorted((Path.home() / "Downloads").glob("*.mp4"))
    selected = st.selectbox("Film z folderu Downloads", [None, *downloads], format_func=lambda p: p.name if p else "Wybierz film")

# --- WYBÓR PLIKU WEJŚCIOWEGO ---
mode = st.radio("Źródło filmu", ["Plik na tym komputerze", "Upload przez przeglądarkę"], horizontal=True)
picked = None
uploaded_file = None
if mode == "Plik na tym komputerze":
    if st.button("Wybierz MP4 z komputera"):
        try:
            dialog = subprocess.run(
                ["zenity", "--file-selection", "--title=Wybierz film MP4",
                 "--file-filter=Filmy MP4 | *.[mM][pP]4", "--file-filter=Wszystkie pliki | *"],
                capture_output=True, text=True, check=False,
            )
            if dialog.returncode == 0:
                st.session_state.picked_mp4 = dialog.stdout.rstrip("\n")
            elif dialog.returncode != 1 or dialog.stderr.strip():
                st.warning("Wybór systemowy jest niedostępny. Wklej ścieżkę filmu w panelu bocznym.")
        except OSError:
            st.warning("Wklej ścieżkę filmu w panelu bocznym.")
    picked = st.session_state.get("picked_mp4")
else:
    uploaded_file = st.file_uploader("Przeciągnij i upuść plik wideo (MP4)", type=["mp4"])

video_path = None
if uploaded_file is not None:
    if "upload_dir" not in st.session_state:
        st.session_state.upload_dir = tempfile.TemporaryDirectory()
    target = Path(st.session_state.upload_dir.name) / "input.mp4"
    if st.session_state.get("upload_id") != uploaded_file.file_id or not target.exists():
        uploaded_file.seek(0)
        partial = target.with_suffix(".part")
        with partial.open("wb") as stream:
            shutil.copyfileobj(uploaded_file, stream, length=1024 * 1024)
        partial.replace(target)
        st.session_state.upload_id = uploaded_file.file_id
    video_path = str(target)
elif picked and Path(picked).is_file():
    video_path = picked
elif mode == "Upload przez przeglądarkę":
    pass
elif selected:
    video_path = str(selected)
elif local_path:
    candidate = Path(local_path).expanduser()
    if candidate.is_file():
        video_path = str(candidate)
    else:
        st.error(f"Nie znaleziono pliku: {candidate}")

# --- URUCHOMIENIE POTOKU ---
if video_path:
    st.info(f"Wybrany plik: `{uploaded_file.name if uploaded_file is not None else os.path.basename(video_path)}` | Urządzenie: **{device}** | Silnik: **{engine}**")

    if st.button("Uruchom analizę wideo", type="primary", use_container_width=True):
        progress_bar = st.progress(0.0, text=(
            "Detekcja w Intel DL Streamer na całym filmie, podgląd ruszy po jej zakończeniu..."
            if engine == "Intel DL Streamer" else "Inicjalizacja modelu OpenVINO..."))
        status_box = st.info("Przetwarzanie strumienia wideo...")

        live_col_vid, live_col_json = st.columns([3, 2])
        with live_col_vid:
            st.subheader("Podgląd na żywo")
            live_video_box = st.empty()
        with live_col_json:
            st.subheader("Metadane klatki (Live)")
            live_status_box = st.empty()
            live_json_box = st.empty()

        live_signal_box = st.empty()
        telemetry = {"probe": accelerator_sample()}

        def on_live_frame(frame_bgr, frame_meta, cur_fps, idx, total):
            # Podglad do 960 px szerokosci: pelna klatka 1440p/4K co 3. klatke spowalnia caly potok.
            scale = 960 / frame_bgr.shape[1]
            if scale < 1:
                frame_bgr = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            live_video_box.image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            sample = accelerator_sample()
            if sample[0] - telemetry["probe"][0] >= 1.0:
                show_telemetry(psutil.cpu_percent(interval=None), psutil.virtual_memory().percent,
                               *accelerator_load(telemetry["probe"], sample))
                telemetry["probe"] = sample
            is_emerg = bool(frame_meta.get("emergency_active"))
            vehs = frame_meta.get("vehicles", [])
            if is_emerg:
                live_status_box.error(f"Klatka #{idx}: Wykryto pojazd uprzywilejowany ({cur_fps:.1f} FPS)")
            else:
                live_status_box.info(f"Klatka #{idx}/{total}: Skanowanie ({cur_fps:.1f} FPS)")
            live_json_box.json({
                "emergency_active": is_emerg,
                "vehicles": vehs
            })
            with live_signal_box.container():
                render_traffic_controller(is_emerg, len(vehs))

        result_dir = tempfile.TemporaryDirectory()
        out_video = os.path.join(result_dir.name, "output_annotated.mp4")
        out_json = os.path.join(result_dir.name, "output_metadata.json")
        try:
            metadata, avg_fps = process_video(
                input_mp4_path=video_path,
                output_mp4_path=out_video,
                output_json_path=out_json,
                device=device,
                progress_callback=lambda p: progress_bar.progress(float(p), text=f"Postęp analizy: {int(p*100)}%"),
                detect_siren=detect_siren,
                hsv_sensitivity=hsv_sens,
                frame_callback=on_live_frame,
                backend="dlstreamer" if engine == "Intel DL Streamer" else "openvino",
            )
        except Exception as exc:
            result_dir.cleanup()
            progress_bar.empty()
            status_box.empty()
            st.error(f"Analiza przerwana ({type(exc).__name__}): {exc}")
            with st.expander("Szczegóły błędu"):
                st.exception(exc)
            st.stop()
        st.session_state["result_dir"] = result_dir

        progress_bar.empty()
        status_box.empty()

        st.session_state["metadata"] = metadata
        st.session_state["avg_fps"] = avg_fps
        st.session_state["out_video"] = out_video
        st.session_state["out_json"] = out_json
        st.session_state.pop("current_frame", None)
        st.rerun()

# --- WIDOK RAPORTU KOŃCOWEGO ---
if "metadata" in st.session_state:
    metadata = st.session_state["metadata"]
    avg_fps = st.session_state["avg_fps"]
    out_video = st.session_state["out_video"]
    out_json = st.session_state["out_json"]

    if any(frame.get("siren_active") for frame in metadata):
        st.info("Wykryto sygnał dźwiękowy syreny w ścieżce audio.")
    total_frames = len(metadata)
    active_frames = sum(1 for f in metadata if f.get("emergency_active"))
    lightbar_frames = sum(
        1 for f in metadata if any("lightbar_box_2d" in v for v in f.get("vehicles", []))
    )
    max_conf = max((v["confidence"] for f in metadata for v in f.get("vehicles", [])), default=0.0)
    avg_latency_ms = (1000.0 / avg_fps) if avg_fps > 0 else 0.0

    if active_frames > 0:
        st.error(
            f"Wykryto aktywne pojazdy uprzywilejowane w {active_frames} z {total_frames} klatek "
            f"(belka lightbar zlokalizowana w {lightbar_frames} klatkach)."
        )
        if sound_enabled:
            st.markdown(
                f'<audio autoplay="true"><source src="data:audio/wav;base64,{BEEP_B64}" type="audio/wav"></audio>',
                unsafe_allow_html=True
            )
    else:
        st.success("Analiza zakończona — nie wykryto aktywnych pojazdów uprzywilejowanych.")

    st.divider()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Przepustowość", f"{avg_fps:.1f} FPS")
    m2.metric("Śr. czas klatki", f"{avg_latency_ms:.1f} ms")
    m3.metric("Klatki z alarmem", f"{active_frames} / {total_frames}")
    m4.metric("Detekcje Lightbar", f"{lightbar_frames} kl.")
    m5.metric("Maks. pewność", f"{max_conf*100:.0f}%")

    cap_tmp = cv2.VideoCapture(out_video)
    video_fps = cap_tmp.get(cv2.CAP_PROP_FPS) or 30.0
    cap_tmp.release()

    col_vid, col_json = st.columns([3, 2])

    with col_json:
        st.subheader("Inspektor klatek JSON")
        sync_mode = st.radio(
            "Tryb podglądu:",
            ["Ręczny suwak", "Auto-odtwarzanie z JSON"],
            horizontal=True
        )

        if "current_frame" not in st.session_state:
            st.session_state["current_frame"] = next(
                (i for i, f in enumerate(metadata) if f.get("emergency_active")), 0
            )

        if sync_mode == "Auto-odtwarzanie z JSON":
            if st.button("Zatrzymaj odtwarzanie", use_container_width=True):
                st.rerun()
            frame_slider = st.session_state["current_frame"]
        else:
            frame_slider = (
                st.slider("Numer klatki:", 0, total_frames - 1, st.session_state["current_frame"])
                if total_frames > 1 else 0
            )
            st.session_state["current_frame"] = frame_slider

        cur_sec = frame_slider / video_fps
        cur = metadata[frame_slider]
        cur_active = bool(cur.get("emergency_active"))
        cur_vehicles = cur.get("vehicles", [])

        if cur_active:
            st.error(f"Klatka #{frame_slider} ({cur_sec:.1f}s): Aktywny pojazd uprzywilejowany")
        else:
            st.info(f"Klatka #{frame_slider} ({cur_sec:.1f}s): Brak aktywnego pojazdu uprzywilejowanego")

        clean_frame_json = {
            "emergency_active": cur_active,
            "vehicles": cur_vehicles
        }
        st.json(clean_frame_json)

        if os.path.exists(out_json):
            with open(out_json, "rb") as jf:
                st.download_button(
                    "Pobierz plik JSON",
                    jf,
                    file_name="metadata.json",
                    use_container_width=True
                )

    with col_vid:
        st.subheader(f"Wideo wynikowe ({int(cur_sec//60):02d}:{cur_sec%60:04.1f})")
        if sync_mode == "Auto-odtwarzanie z JSON":
            cap_play = cv2.VideoCapture(out_video)
            cap_play.set(cv2.CAP_PROP_POS_FRAMES, frame_slider)
            ok_f, bgr_f = cap_play.read()
            cap_play.release()
            if ok_f:
                st.image(cv2.cvtColor(bgr_f, cv2.COLOR_BGR2RGB), use_container_width=True)
            time.sleep(0.12)
            st.session_state["current_frame"] = (frame_slider + max(1, int(video_fps * 0.25))) % max(total_frames, 1)
            st.rerun()
        else:
            if os.path.exists(out_video):
                with open(out_video, "rb") as vf:
                    video_bytes = vf.read()
                    st.video(video_bytes, start_time=int(cur_sec))
                    st.download_button(
                        "Pobierz plik MP4",
                        video_bytes,
                        file_name="emergency_detected.mp4",
                        use_container_width=True
                    )

    # --- SYGNALIZATOR ŚWIETLNY NA DOLE (ZSYNCHRONIZOWANY Z AKTUALNĄ KLATKĄ) ---
    render_traffic_controller(cur_active, len(cur_vehicles))

    st.divider()

    # --- WYKRESY ANALITYCZNE ---
    st.subheader("Wykresy analityczne")
    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.caption("Oś czasu aktywacji sygnału (1 = aktywny, 0 = nieaktywny)")
        df_alert = pd.DataFrame({
            "Klatka": range(total_frames),
            "Alert": [1 if f.get("emergency_active") else 0 for f in metadata]
        }).set_index("Klatka")
        st.area_chart(df_alert, color="#FF3B30", height=200)

    with c_chart2:
        st.caption("Energia pulsowania HSV w Lightbar ROI oraz pewność detekcji (%)")
        df_strobe = pd.DataFrame({
            "Klatka": range(total_frames),
            "Energia pulsowania HSV": [f.get("strobe_energy", 0) for f in metadata],
            "Pewność modelu (%)": [
                max((v["confidence"] * 100 for v in f.get("vehicles", [])), default=0.0)
                for f in metadata
            ]
        }).set_index("Klatka")
        st.line_chart(df_strobe, height=200)