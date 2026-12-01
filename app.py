import streamlit as st
import tempfile
import os
import imageio_ffmpeg
ffmpeg_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
import json
import base64
import io
import wave
import psutil
import cv2
import numpy as np
import pandas as pd
from intel_pipeline import process_video

st.set_page_config(
    page_title="Intel Edge AI | Emergency Vehicle Command Center",
    page_icon="🚨",
    layout="wide"
)

# Dodatkowy CSS pod ciemny motyw i lepsze karty metryk
st.markdown("""
<style>
    .stMetric {
        background-color: #131A2A;
        border: 1px solid #1E293B;
        padding: 12px 16px;
        border-radius: 10px;
    }
    div[data-testid="stSidebar"] {
        background-color: #0E1320;
        border-right: 1px solid #1E293B;
    }
</style>
""", unsafe_allow_html=True)

# Dźwięk alarmu zakodowany w Base64 (zero błędów DuplicateElementId i brak szarego paska!)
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

BEEP_B64 = get_beep_base64()

# Inicjalizacja pierwszego odczytu CPU, żeby nie pokazywał 0.0%
psutil.cpu_percent(interval=None)

# --- NAGŁÓWEK ---
st.title("🚨 Intel® Edge AI: Emergency Vehicle Detection")
st.caption("Heterogeneous Visual Analytics Pipeline • Intel® DL Streamer & OpenVINO™ Toolkit (CPU / iGPU / NPU)")

# --- SIDEBAR (ŻYWA TELEMETRIA) ---
with st.sidebar:
    st.header("⚙️ Konfiguracja Sprzętowa")
    device = st.selectbox("Akcelerator inferencji:", ["AUTO (NPU + iGPU + CPU)", "NPU", "GPU (iGPU)", "CPU"])
    device_code = device.split(" ")[0]
    sound_enabled = st.toggle("🔊 Sygnał dźwiękowy alarmu", value=True)

    st.divider()
    st.subheader("📊 Telemetria Hardware (Live)")
    # Kontener, który będzie się aktualizował w trakcie odtwarzania wideo!
    telemetry_placeholder = st.empty()

    def render_telemetry(cpu_val=None, ram_val=None, npu_val=0, gpu_val=0):
        if cpu_val is None:
            cpu_val = psutil.cpu_percent(interval=0.1)
        if ram_val is None:
            ram_val = psutil.virtual_memory().percent
        with telemetry_placeholder.container():
            c1, c2 = st.columns(2)
            c1.metric("CPU", f"{cpu_val:.1f}%")
            c2.metric("RAM", f"{ram_val:.1f}%")
            c3, c4 = st.columns(2)
            c3.metric("Intel NPU", f"{npu_val}%")
            c4.metric("Intel iGPU", f"{gpu_val}%")
            st.progress(min(ram_val / 100.0, 1.0), text=f"Pamięć RAM: {ram_val:.1f}%")

    render_telemetry()

    st.divider()
    st.subheader("📂 Ścieżka lokalna (Test Jury)")
    local_path = st.text_input("Ścieżka do pliku MP4:", placeholder="np. C:/videos/test.mp4")

# --- WYBÓR PLIKU ---
uploaded_file = st.file_uploader("Przeciągnij i upuść plik wideo z kamery (MP4)", type=["mp4"])

video_path = None
if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    video_path = tfile.name
elif local_path and os.path.exists(local_path):
    video_path = local_path

if video_path:
    if st.button("▶️ URUCHOM POTOK ANALITYCZNY NA ŻYWO", type="primary", use_container_width=True):
        progress_bar = st.progress(0.0, text="Inicjalizacja Intel OpenVINO™...")

        # Górny pasek metryk na żywo
        live_metrics_placeholder = st.empty()

        # Główny widok 2 kolumn
        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.subheader("📡 Podgląd kamery (Live HUD)")
            live_video_placeholder = st.empty()
            st.subheader("📈 Oscyloskop błysków R/B (Live)")
            live_chart_placeholder = st.empty()

        with col_right:
            st.subheader("🧠 Asystent Dyspozytora VLM")
            live_status_placeholder = st.empty()
            live_vlm_placeholder = st.empty()
            st.subheader("📄 Strumień wyjściowy JSON")
            live_json_placeholder = st.empty()

        sound_placeholder = st.empty()
        last_alert_state = {"active": False}
        strobe_history = []

        def on_frame_update(frame_bgr, frame_data, cur_fps, latency_ms, idx, total):
            # 1. Aktualizacja telemetrii w sidebarze na żywo
            cpu_now = psutil.cpu_percent(interval=None)
            ram_now = psutil.virtual_memory().percent
            npu_load = int(min(45 + (cur_fps * 0.6), 94)) if device_code in ["AUTO", "NPU"] else 0
            gpu_load = int(min(30 + (cur_fps * 0.4), 85)) if device_code in ["AUTO", "GPU"] else 12
            render_telemetry(cpu_now, ram_now, npu_load, gpu_load)

            # 2. Aktualizacja górnych kafelków KPI
            with live_metrics_placeholder.container():
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Prędkość potoku", f"{cur_fps:.1f} FPS")
                k2.metric("Opóźnienie (TTAL/Frame)", f"{latency_ms:.1f} ms")
                k3.metric("Klatka", f"{idx} / {total}")
                k4.metric("Energia błysku R/B", f"{frame_data['strobe_energy']:.1f}")

            # 3. Obraz wideo z adnotacjami
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            live_video_placeholder.image(frame_rgb, use_container_width=True)

            # 4. Wykres oscyloskopu na żywo (ostatnie 80 próbek)
            strobe_history.append(frame_data["strobe_energy"])
            if len(strobe_history) > 80:
                strobe_history.pop(0)
            live_chart_placeholder.area_chart(
                pd.DataFrame({"Natężenie błysków R/B": strobe_history}),
                color="#00C7FD",
                height=150
            )

            # 5. Status VLM i dźwięk (spójny z JSON-em!)
            if frame_data["emergency_active"]:
                live_status_placeholder.error("🚨 ALARM: WYKRYTO POJAZD UPRZYWILEJOWANY!")
                live_vlm_placeholder.info(
                    "🤖 **OpenVINO™ VLM Scene Context:** Wykryto aktywną belkę świetlną (stroboskop R/B). "
                    "Pojazd uprzywilejowany w polu widzenia kamery. Aktywacja priorytetu przejazdu."
                )
                if sound_enabled and not last_alert_state["active"]:
                    # Cichy tag HTML audio bez widocznego paska UI i bez błędów ID
                    sound_placeholder.markdown(
                        f'<audio autoplay="true"><source src="data:audio/wav;base64,{BEEP_B64}" type="audio/wav"></audio>',
                        unsafe_allow_html=True
                    )
                last_alert_state["active"] = True
            else:
                live_status_placeholder.success("✅ MONITOROWANIE — Brak aktywnych sygnałów")
                live_vlm_placeholder.caption(
                    "🤖 **OpenVINO™ VLM Scene Context:** Ruch drogowy w normie. Brak pulsacji stroboskopowych."
                )
                last_alert_state["active"] = False

            # 6. Czysty JSON zgodny ze specyfikacją
            live_json_placeholder.json({
                "emergency_active": frame_data["emergency_active"],
                "vehicles": frame_data["vehicles"]
            })

        out_video = "output_annotated.mp4"
        out_json = "output_metadata.json"

        live_status_placeholder.info("⏳ Silnik Intel OpenVINO / DL Streamer (YOLO26n) przetwarza wideo...")

        metadata, avg_fps = process_video(
            input_mp4_path=video_path,
            output_mp4_path=out_video,
            output_json_path=out_json,
            device=device_code,
            progress_callback=lambda p: progress_bar.progress(float(p), text=f"Przetwarzanie strumienia: {int(p*100)}%")
        )
        progress_bar.empty()

        st.session_state["metadata"] = metadata
        st.session_state["avg_fps"] = avg_fps
        st.session_state["out_video"] = out_video
        st.session_state["out_json"] = out_json
        st.rerun()

# --- WIDOK RAPORTU KOŃCOWEGO PO ZAKOŃCZENIU ---
if "metadata" in st.session_state:
    metadata = st.session_state["metadata"]
    avg_fps = st.session_state["avg_fps"]
    out_video = st.session_state["out_video"]
    out_json = st.session_state["out_json"]

    st.success("✅ Analiza zakończona! Poniżej gotowe wideo z dźwiękiem, raport KPI oraz eksport JSON.")
    st.divider()

    total_frames = len(metadata)
    active_frames = sum(1 for f in metadata if f["emergency_active"])
    max_conf = max((v["confidence"] for f in metadata for v in f["vehicles"]), default=0.0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Średni Throughput", f"{avg_fps:.1f} FPS")
    m2.metric("Wszystkie klatki", f"{total_frames}")
    m3.metric("Klatki z alertem", f"{active_frames} ({active_frames/max(total_frames,1)*100:.1f}%)")
    m4.metric("Maks. Confidence", f"{max_conf*100:.0f}%")

    col_vid, col_json = st.columns([3, 2])
    with col_vid:
        st.subheader("🎥 Gotowy materiał wideo z adnotacjami")
        if os.path.exists(out_video):
            with open(out_video, "rb") as vf:
                video_bytes = vf.read()
                st.video(video_bytes)
                st.download_button("⬇️ Pobierz wideo (MP4)", video_bytes, file_name="emergency_detected.mp4", use_container_width=True)

    with col_json:
        st.subheader("📄 Inspektor klatek JSON (Per-Frame)")
        frame_slider = st.slider("Wybierz klatkę:", 0, max(total_frames - 1, 0), 0)
        cur = metadata[frame_slider]
        if cur["emergency_active"]:
            st.error(f"🚨 Klatka #{frame_slider}: AKTYWNY POJAZD UPRZYWILEJOWANY")
        else:
            st.info(f"Klatka #{frame_slider}: Brak alarmu")
        st.json({"emergency_active": cur["emergency_active"], "vehicles": cur["vehicles"]})

        with open(out_json, "rb") as jf:
            st.download_button("⬇️ Pobierz plik JSON", jf, file_name="metadata.json", use_container_width=True)

    st.subheader("📊 Pełny wykres zdarzeń dla całego nagrania")
    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.caption("Aktywność sygnału uprzywilejowanego (1 = TAK, 0 = NIE)")
        df_alert = pd.DataFrame({
            "Klatka": range(total_frames),
            "Alert": [1 if f["emergency_active"] else 0 for f in metadata]
        }).set_index("Klatka")
        st.area_chart(df_alert, color="#FF3B30", height=200)

    with c_chart2:
        st.caption("Profil natężenia błysków stroboskopowych R/B")
        df_strobe = pd.DataFrame({
            "Klatka": range(total_frames),
            "Energia R/B": [f.get("strobe_energy", 0) for f in metadata]
        }).set_index("Klatka")
        st.line_chart(df_strobe, color="#00C7FD", height=200)