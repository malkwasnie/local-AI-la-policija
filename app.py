"""Lokalny interfejs do analizy nagrań MP4."""
import json
import shutil
import tempfile
from pathlib import Path

import openvino as ov
import streamlit as st

from intel_pipeline import MODEL, process_video


st.set_page_config(page_title="Pojazdy uprzywilejowane", page_icon="🚨", layout="wide")
st.title("Wykrywanie pojazdów i migających lamp")
st.caption("Analiza odbywa się lokalnie na tym komputerze. Wybierz film MP4, urządzenie i kliknij Analizuj.")

core = ov.Core()
available = {device.upper() for device in core.available_devices}
devices = ["AUTO", "CPU"]
if any(name.startswith("GPU") for name in available):
    devices.append("GPU")
if any(name.startswith("NPU") for name in available):
    devices.append("NPU")

left, right = st.columns([3, 1])
with left:
    uploaded = st.file_uploader("Wybierz nagranie", type=["mp4"])
with right:
    device = st.selectbox("Urządzenie", devices, help="AUTO wybiera urządzenie dostępne w OpenVINO.")

if not MODEL.is_file():
    st.error(f"Brakuje modelu OpenVINO: {MODEL}")
    st.stop()

if uploaded is not None:
    if st.button("Analizuj film", type="primary", use_container_width=True):
        run_dir = Path(tempfile.mkdtemp(prefix="pojazdy-"))
        source = run_dir / Path(uploaded.name).name
        output = run_dir / "wynik.mp4"
        result_json = run_dir / "wynik.json"
        source.write_bytes(uploaded.getvalue())
        progress = st.progress(0, text="Przygotowanie modelu…")

        def update_progress(value):
            progress.progress(min(100, int(value * 100)), text=f"Analiza filmu… {value:.0%}")

        try:
            with st.spinner("Przetwarzanie lokalne…"):
                records, average_fps = process_video(
                    str(source), str(output), str(result_json), device, update_progress
                )
            st.session_state["analysis"] = {
                "directory": str(run_dir),
                "video": str(output),
                "json": str(result_json),
                "frames": len(records),
                "active": sum(record["emergency_active"] for record in records),
                "fps": average_fps,
                "records": records,
                "filename": uploaded.name,
            }
            progress.progress(100, text="Gotowe")
        except Exception as error:
            shutil.rmtree(run_dir, ignore_errors=True)
            st.exception(error)

analysis = st.session_state.get("analysis")
if analysis:
    st.subheader(f"Wynik dla {analysis['filename']}")
    a, b, c = st.columns(3)
    a.metric("Klatek", analysis["frames"])
    b.metric("Aktywne klatki", analysis["active"])
    c.metric("Średni FPS", f"{analysis['fps']:.1f}")
    video_bytes = Path(analysis["video"]).read_bytes()
    st.video(video_bytes)
    st.download_button(
        "Pobierz film z ramkami",
        video_bytes,
        file_name=f"{Path(analysis['filename']).stem}-wynik.mp4",
        mime="video/mp4",
    )
    json_bytes = Path(analysis["json"]).read_bytes()
    st.download_button(
        "Pobierz JSON",
        json_bytes,
        file_name=f"{Path(analysis['filename']).stem}-wynik.json",
        mime="application/json",
    )
    with st.expander("Dane JSON"):
        st.json(analysis["records"])
