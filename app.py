"""Interfejs Streamlit: analiza nagrania MP4 pod kątem pojazdów uprzywilejowanych."""
import base64
import html
import inspect
import io
import json
import os
import re
import tempfile
import threading
import traceback
import unicodedata
import wave
from datetime import datetime
from pathlib import Path

import altair as alt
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
ROOT = Path(__file__).resolve().parent
# Domyślny model pojazdów (klucz z VEHICLE_MODELS); do zmiany po pomiarze.
DOMYSLNY_MODEL_POJAZDOW = "Legion"  # pomiar 24 filmow (MIN-39): Szymon 4070 bez alarmu na 3s, 4s, 5s, 6s

# Modele pojazdów: etykieta -> silnik, tryb, katalog modelu (None = bez własnego pliku).
VEHICLE_MODELS = {
    "Szymon 4070 (nowy)": {"engine": "pipeline", "tryb": "pojazdy",
                           "path": "models/pojazdy-szymon-n640-20261201_openvino_model"},
    "Legion": {"engine": "pipeline", "tryb": "pojazdy",
               "path": "models/pojazdy-legion-n640-20261201_openvino_model"},
    "YOLO26n 512, 4 klasy (silnik Kuby)": {"engine": "intel_pipeline", "tryb": "intel",
                                           "path": "models/yolo26n-512px-40ep_openvino_model"},
    "COCO yolo11n (dawny tryb)": {"engine": "pipeline", "tryb": "coco", "path": None},
    "EVdet (internet, 640)": {"engine": "pipeline", "tryb": "pojazdy",
                              "path": "models/evdet-640_openvino_model"},
    "EVdet (internet, 1024)": {"engine": "pipeline", "tryb": "pojazdy",
                               "path": "models/evdet-1024_openvino_model"},
}
LIGHTBAR_MODELS = {
    "Legion": "models/lightbar-legion-n640-20261201_openvino_model",
    "Szymon 4070 (nowy)": "models/lightbar-szymon-n640-20261201_openvino_model",
    "Brak": "brak",
}
_ENV_LOCK = threading.Lock()
# Oczekiwania dla testu zbiorczego. Film spoza listy = służba na sygnale od początku.
OCZEKIWANIA = {"1.mp4": "brak_sluzb", "2.mp4": "brak_sluzb", "18s.mp4": "nieznane"}
DOMYSLNE_OCZEKIWANIE = "sluzba_od_poczatku"
OCZEKIWANIA_ETYKIETY = {"brak_sluzb": "brak służb", "nieznane": "nieznane",
                        "sluzba_od_poczatku": "służba od początku"}
PROG_TTAL_S = 0.5  # pierwszy alarm w tym czasie od początku filmu = OK


def _exists(rel) -> bool:
    return rel is None or rel == "brak" or (ROOT / rel).exists()


def _label(name: str, rel) -> str:
    return name if _exists(rel) else f"{name} (brak pliku)"


@st.cache_resource
def _default_device() -> str:
    """NPU, jeśli OpenVINO go widzi, inaczej CPU. Sprawdzane raz na proces."""
    try:
        import openvino
        if "NPU" in openvino.Core().available_devices:
            return "NPU"
    except Exception:
        pass
    return "CPU"


@st.cache_resource
def _load_engine(name: str = "intel_pipeline"):
    """Zwraca (nazwa, process_video) dla silnika `pipeline` albo `intel_pipeline`."""
    if name == "pipeline":
        from pipeline import process_video
        return "pipeline", process_video
    from intel_pipeline import process_video
    return "intel_pipeline", process_video


def _slug(text: str) -> str:
    text = text.replace("ł", "l").replace("Ł", "L")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower() or "x"


def _call_engine(process_video, args: tuple, opts: dict):
    """Woła silnik z opcjami modeli. Gdy silnik ich nie przyjmuje, ustawia zmienne
    środowiskowe na czas wywołania. Zwraca (wynik, ostrzeżenie albo None)."""
    params = inspect.signature(process_video).parameters
    accepts_kwargs = any(p.kind is p.VAR_KEYWORD for p in params.values())
    if not opts:
        return process_video(*args), None
    if accepts_kwargs or all(k in params for k in opts):
        return process_video(*args, **opts), None
    env = {
        "VEHICLE_MODEL": opts["vehicle_model"], "LIGHTBAR_MODEL": opts["lightbar_model"],
        "POJAZDY_TRYB": opts["tryb"], "VEHICLE_CONF": str(opts["vehicle_conf"]),
        "LIGHTBAR_CONF": str(opts["lightbar_conf"]),
        "POJAZDY_ALARM_Z_BELKI": "1" if opts["alarm_z_belki"] else "0",
    }
    supported = {k: v for k, v in opts.items() if k in params}
    with _ENV_LOCK:
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            result = process_video(*args, **supported)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return result, ("Silnik nie przyjmuje argumentów modeli i progów, więc przekazano je zmiennymi "
                    "środowiskowymi. Progi mogą nie zadziałać bez nowszego silnika.")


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


@st.cache_resource
def _video_file(result_id: str, _video: bytes) -> str:
    """Zapisuje wynikowe MP4 do pliku tymczasowego raz na wynik (cv2 nie czyta z pamięci)."""
    fd, path = tempfile.mkstemp(prefix="pojazdy_podglad_", suffix=".mp4")
    with os.fdopen(fd, "wb") as f:
        f.write(_video)
    return path


@st.cache_data(max_entries=64)
def _frame_preview(result_id: str, number: int, _video: bytes, _rec: dict) -> bytes | None:
    """Klatka `number` z wynikowego MP4 z ramkami z rekordu: box_2d (czerwony przy alarmie,
    inaczej niebieski) i lightbar_box_2d (żółty). Zwraca JPEG albo None."""
    cap = cv2.VideoCapture(_video_file(result_id, _video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, number)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        return None
    vehicle_bgr = (107, 107, 255) if _rec.get("emergency_active") else (255, 179, 77)
    for v in _rec.get("vehicles", []):
        for key, color in (("box_2d", vehicle_bgr), ("lightbar_box_2d", (0, 215, 255))):
            box = v.get(key)
            if box:
                x1, y1, x2, y2 = (int(round(c)) for c in box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    h, w = frame.shape[:2]
    if w > 960:
        frame = cv2.resize(frame, (960, max(1, int(h * 960 / w))))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None


def _has_lightbar(rec: dict) -> bool:
    return any("lightbar_box_2d" in v for v in rec.get("vehicles", []))


def _invoke_engine(cfg: dict, source: str, out_video: str, out_json: str, device: str, on_progress):
    """Woła wybrany silnik. Zwraca (rekordy, fps, ostrzeżenie, nazwa silnika, last_run)."""
    engine_name, process_video = _load_engine(cfg["engine"])
    opts = {}
    if engine_name == "pipeline":
        opts = {"vehicle_model": cfg["vehicle_path"], "lightbar_model": cfg["lightbar_path"],
                "vehicle_conf": cfg["vehicle_conf"], "lightbar_conf": cfg["lightbar_conf"],
                "tryb": cfg["tryb"], "alarm_z_belki": cfg["alarm_z_belki"]}
    if hasattr(process_video, "last_run"):
        process_video.last_run = {}
    (records, fps), warning = _call_engine(
        process_video, (source, out_video, out_json, device, on_progress), opts)
    return records, float(fps), warning, engine_name, dict(getattr(process_video, "last_run", None) or {})


def _run_analysis(source: str, device: str, upload, cfg: dict) -> None:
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
            records, fps, warning, engine_name, last_run = _invoke_engine(
                cfg, source, out_video, out_json, device,
                lambda p: progress.progress(min(max(float(p), 0.0), 1.0),
                                            text=f"Analiza: {int(float(p) * 100)}%"))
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
    source_name = Path(source).name if upload is None else upload.name
    alarm_idx = [i for i, r in enumerate(records) if r.get("emergency_active")]
    settings = {
        "film": source_name,
        "model_pojazdow": cfg["vehicle_label"], "model_pojazdow_sciezka": cfg["vehicle_path"],
        "model_belki": cfg["lightbar_label"], "model_belki_sciezka": cfg["lightbar_path"],
        "prog_pojazdow": cfg["vehicle_conf"], "prog_belki": cfg["lightbar_conf"],
        "alarm_z_belki": cfg["alarm_z_belki"],
        "urzadzenie": device, "silnik": engine_name, "tryb": cfg["tryb"],
        "fps": round(float(fps), 2), "klatki": len(records),
        "klatki_z_alarmem": len(alarm_idx),
        "pierwsza_klatka_alarmu": alarm_idx[0] if alarm_idx else None,
        "klatki_z_belka": sum(1 for r in records if _has_lightbar(r)),
        "data": datetime.now().isoformat(timespec="seconds"),
    }
    stem = "__".join([_slug(Path(source_name).stem), _slug(cfg["vehicle_label"]),
                      _slug(cfg["lightbar_label"]), _slug(device),
                      f"p{cfg['vehicle_conf']:.2f}".replace(".", "")])
    st.session_state.setdefault("history", []).append(settings)
    st.session_state["result"] = {
        "warning": warning,
        "settings": settings,
        "stem": stem,
        "settings_json": json.dumps(settings, ensure_ascii=False, indent=2).encode(),
        "records": records,
        "fps": float(fps),
        "video": video_bytes,
        "json": json_bytes,
        "video_fps": video_fps,
        "engine": engine_name,
        "device": device,
        "source_name": source_name,
        "last_run": last_run,
        "id": f"{datetime.now().timestamp():.6f}",
        "alarm_z_belki": cfg["alarm_z_belki"],
    }
    st.session_state["alarm_pending"] = True


# --- Panel boczny ---
with st.sidebar:
    st.header("Ustawienia")
    v_names = list(VEHICLE_MODELS)
    v_name = st.selectbox(
        "Model pojazdów", v_names,
        index=v_names.index(DOMYSLNY_MODEL_POJAZDOW),
        format_func=lambda n: _label(n, VEHICLE_MODELS[n]["path"]),
        help="Model wykrywający pojazdy. Wariant Kuby ma własny silnik i wykrywa belkę tym samym modelem.",
    )
    vm = VEHICLE_MODELS[v_name]
    kuba = vm["engine"] == "intel_pipeline"
    coco = vm["tryb"] == "coco"
    l_names = list(LIGHTBAR_MODELS)
    l_name = st.selectbox(
        "Model belki", l_names,
        format_func=lambda n: _label(n, LIGHTBAR_MODELS[n]),
        disabled=kuba or coco,
        help="Wyłączone: silnik Kuby wykrywa belkę tym samym modelem co pojazdy, "
             "a tryb COCO nie używa modelu belki." if (kuba or coco) else
             "Osobny model wykrywający belkę świetlną. „Brak” wyłącza ten etap.",
    )
    default_dev = _default_device()
    device = st.selectbox(
        "Urządzenie inferencji",
        DEVICES,
        index=DEVICES.index(default_dev),
        help="CPU działa wszędzie. GPU i NPU wymagają sprzętu Intela ze sterownikami OpenVINO. "
             f"Domyślnie: {default_dev} (zależnie od urządzeń widzianych przez OpenVINO).",
    )
    # number_input zamiast suwaka: wartosc suwaka jest rysowana kolorem akcentu (3,4:1 na tle panelu)
    v_conf = st.number_input("Próg pewności pojazdów", 0.05, 0.95, 0.20, 0.05, format="%.2f",
                       disabled=kuba, help="Wyłączone: silnik Kuby ma próg wpisany na stałe."
                       if kuba else None)
    l_conf = st.number_input("Próg belki", 0.05, 0.95, 0.25, 0.05, format="%.2f",
                       disabled=kuba or coco or l_name == "Brak",
                       help="Wyłączone: silnik Kuby ma próg wpisany na stałe, a tryb COCO i wybór "
                            "„Brak” nie używają modelu belki." if (kuba or coco or l_name == "Brak") else None)
    alarm_belka = st.toggle(
        "Alarm z detekcji belki (bez potwierdzenia migania)", value=True,
        disabled=kuba, help="Wyłączone: silnik Kuby ma własną regułę alarmu." if kuba else
        "Włączone (domyślnie): sama wykryta belka świetlna daje alarm. Wyłączone: alarm tylko z migania "
        "(definicja z kartki zadania), czyli wymaga potwierdzenia migania.")
    l_path = None if (kuba or coco) else LIGHTBAR_MODELS[l_name]
    missing = [n for n, rel in (("modelu pojazdów", vm["path"]), ("modelu belki", l_path))
               if not _exists(rel)]
    cfg = {
        "engine": vm["engine"], "tryb": vm["tryb"],
        "vehicle_label": v_name, "vehicle_path": vm["path"],
        "lightbar_label": "z-modelu-pojazdow" if kuba else ("brak" if coco else l_name),
        "lightbar_path": l_path,
        "vehicle_conf": v_conf, "lightbar_conf": l_conf, "alarm_z_belki": None if kuba else alarm_belka,
    }
    if missing:
        st.warning("Brak pliku " + " i ".join(missing) + " w katalogu models/. Uruchomienie zablokowane.")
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
FILMS_DIR = Path(os.environ.get("POJAZDY_FILMY_DIR", "/srv/filmy/filmy_flat")).expanduser()


def _natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


@st.cache_data(ttl=30)
def _list_films(directory: str) -> list[str]:
    d = Path(directory)
    if not d.is_dir():
        return []
    return [p.name for p in sorted(d.glob("*.mp4"), key=_natural_key)]


@st.cache_data
def _thumbnail(path: str) -> bytes | None:
    cap = cv2.VideoCapture(path)
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (320, max(1, int(h * 320 / w))))
    ok, buf = cv2.imencode(".jpg", frame)
    return buf.tobytes() if ok else None


films = _list_films(str(FILMS_DIR))
modes = ["Film testowy", "Wgraj plik", "Ścieżka lokalna"]
source_mode = st.radio("Źródło nagrania", modes, horizontal=True)
upload = None
local_path = ""
if source_mode == "Film testowy":
    if films:
        film = st.selectbox("Film testowy", films, help=f"Pliki *.mp4 z katalogu {FILMS_DIR}.")
        local_path = str(FILMS_DIR / film)
        thumb = _thumbnail(local_path)
        if thumb:
            # st.image nie ma atrybutu alt; obraz jako <img alt> (WCAG 1.1.1)
            alt_txt = html.escape(f"Pierwsza klatka filmu {film}")
            b64 = base64.b64encode(thumb).decode()
            st.html(f'<figure style="margin:0"><img src="data:image/jpeg;base64,{b64}" '
                    f'alt="{alt_txt}" width="320" style="max-width:100%;height:auto">'
                    f'<figcaption style="font-size:0.875rem">Pierwsza klatka: {html.escape(film)}</figcaption>'
                    f'</figure>')
    else:
        st.info(f"Brak filmów testowych: katalog {FILMS_DIR} nie istnieje albo nie ma plików MP4. "
                "Katalog zmienisz zmienną POJAZDY_FILMY_DIR. Wybierz inne źródło.")
elif source_mode == "Wgraj plik":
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

can_run = (upload is not None or bool(local_path)) and not missing
if st.button("Uruchom analizę", type="primary", width="stretch", disabled=not can_run):
    _run_analysis(local_path, device, upload, cfg)

result = st.session_state.get("result")


def _history_table() -> None:
    history = st.session_state.get("history", [])
    if not history:
        return
    st.subheader("Porównanie przebiegów")
    df = pd.DataFrame(history).rename(columns={
        "film": "Film", "model_pojazdow": "Model pojazdów", "model_belki": "Model belki",
        "prog_pojazdow": "Próg pojazdów", "prog_belki": "Próg belki", "alarm_z_belki": "Alarm z belki", "urzadzenie": "Urządzenie",
        "fps": "FPS", "klatki": "Klatki", "klatki_z_alarmem": "Klatki z alarmem",
        "pierwsza_klatka_alarmu": "Pierwszy alarm (klatka)", "klatki_z_belka": "Klatki z belką",
    })
    cols = ["Film", "Model pojazdów", "Model belki", "Próg pojazdów", "Próg belki", "Alarm z belki", "Urządzenie",
            "FPS", "Klatki z alarmem", "Klatki", "Pierwszy alarm (klatka)", "Klatki z belką"]
    st.dataframe(df[cols], hide_index=True, width="stretch")
    if st.button("Wyczyść porównanie"):
        st.session_state["history"] = []
        st.rerun()


# --- Test zbiorczy ---
def _ocena(oczekiwane: str, alarmy: int, ttal_s: float | None) -> str:
    if oczekiwane == "nieznane":
        return "bez oceny"
    if oczekiwane == "brak_sluzb":
        return "fałszywy alarm" if alarmy else "OK"
    if ttal_s is None:
        return "brak"
    return "OK" if ttal_s <= PROG_TTAL_S else "późno"


def _mean_box_width(records: list[dict], frame_w: int) -> float | None:
    widths = [(v["box_2d"][2] - v["box_2d"][0]) / frame_w for r in records
              for v in r.get("vehicles", []) if v.get("box_2d") and frame_w > 0]
    return float(np.mean(widths)) if widths else None


def _batch_row(film: str, records: list[dict], fps: float, src_path: str, kuba: bool) -> dict:
    alarm_idx = [i for i, r in enumerate(records) if r.get("emergency_active")]
    cap = cv2.VideoCapture(src_path)
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    finally:
        cap.release()
    ttal = alarm_idx[0] / src_fps if alarm_idx and src_fps > 0 else None
    exp_key = OCZEKIWANIA.get(film, DOMYSLNE_OCZEKIWANIE)
    n = len(records)
    row = {
        "Film": film, "Klatki": n, "Klatki z alarmem": len(alarm_idx),
        "% alarmu": round(100.0 * len(alarm_idx) / n, 1) if n else 0.0,
        "Pierwszy alarm (klatka)": alarm_idx[0] if alarm_idx else None,
        "Pierwszy alarm (s, TTAL)": round(ttal, 2) if ttal is not None else None,
        "Klatki z belką": sum(1 for r in records if _has_lightbar(r)),
        "FPS": round(fps, 2), "Oczekiwane": OCZEKIWANIA_ETYKIETY[exp_key],
        "Ocena": _ocena(exp_key, len(alarm_idx), ttal),
    }
    if kuba:
        w = _mean_box_width(records, frame_w)
        row["Śr. szerokość box_2d / kadr"] = round(w, 3) if w is not None else None
    return row


def _run_batch(batch_films: list[str], device: str, cfg: dict) -> None:
    """Uruchamia bieżące ustawienia na wszystkich filmach po kolei. Wideo ląduje w katalogu
    tymczasowym (silnik zawsze zapisuje MP4) i jest usuwane po każdym filmie."""
    rows, warning, last_run = [], None, {}
    kuba = cfg["engine"] == "intel_pipeline"
    n = len(batch_films)
    bar = st.progress(0.0, text=f"Film 1 z {n}")
    for k, film in enumerate(batch_films, start=1):
        label = f"Film {k} z {n}: {film}"
        bar.progress((k - 1) / n, text=label)
        src = str(FILMS_DIR / film)
        try:
            with tempfile.TemporaryDirectory(prefix="pojazdy_zb_") as tmp:
                records, fps, warning, _, last_run = _invoke_engine(
                    cfg, src, str(Path(tmp) / "wynik.mp4"), str(Path(tmp) / "wynik.json"), device,
                    lambda p, k=k, label=label: bar.progress(
                        min(((k - 1) + min(max(float(p), 0.0), 1.0)) / n, 1.0),
                        text=f"{label} ({int(float(p) * 100)}%)"))
            rows.append(_batch_row(film, records, fps, src, kuba))
        except Exception as exc:
            st.error(f"{film}: analiza nie powiodła się: {type(exc).__name__}: {str(exc)[:200]}")
            rows.append({"Film": film, "Ocena": "błąd"})
    bar.empty()
    ok_rows = [r for r in rows if r.get("Klatki")]
    ttals = [r["Pierwszy alarm (s, TTAL)"] for r in ok_rows if r.get("Pierwszy alarm (s, TTAL)") is not None
             and r["Oczekiwane"] != "brak służb"]
    summary = {
        "OK": sum(r["Ocena"] == "OK" for r in rows), "późno": sum(r["Ocena"] == "późno" for r in rows),
        "brak": sum(r["Ocena"] == "brak" for r in rows),
        "fałszywy alarm": sum(r["Ocena"] == "fałszywy alarm" for r in rows),
        "mediana TTAL": float(np.median(ttals)) if ttals else None,
        "średni FPS": float(np.mean([r["FPS"] for r in ok_rows])) if ok_rows else None,
    }
    st.session_state["batch"] = {
        "rows": rows, "summary": summary, "warning": warning, "last_run": last_run, "device": device,
        "alarm_z_belki": cfg["alarm_z_belki"],
        "stem": "__".join(["wszystkie-filmy", _slug(cfg["vehicle_label"]), _slug(cfg["lightbar_label"]),
                           _slug(device), f"p{cfg['vehicle_conf']:.2f}".replace(".", "")]),
        "opis": f"{cfg['vehicle_label']}, belka: {cfg['lightbar_label']}, {device}, "
                f"próg pojazdów {cfg['vehicle_conf']:.2f}, alarm z belki: {_alarm_belki_txt(cfg['alarm_z_belki'])}",
    }
    st.session_state.setdefault("history", []).append({
        "film": "wszystkie filmy", "model_pojazdow": cfg["vehicle_label"], "model_belki": cfg["lightbar_label"],
        "prog_pojazdow": cfg["vehicle_conf"], "prog_belki": cfg["lightbar_conf"],
        "alarm_z_belki": cfg["alarm_z_belki"], "urzadzenie": device,
        "fps": round(summary["średni FPS"] or 0.0, 2), "klatki": int(sum(r.get("Klatki", 0) for r in rows)),
        "klatki_z_alarmem": int(sum(r.get("Klatki z alarmem", 0) for r in rows)),
        "pierwsza_klatka_alarmu": None,
        "klatki_z_belka": int(sum(r.get("Klatki z belką", 0) for r in rows)),
    })


def _alarm_belki_txt(value) -> str:
    return "nie dotyczy" if value is None else ("włączony" if value else "wyłączony (alarm tylko z migania)")


def _batch_section() -> None:
    st.subheader("Test zbiorczy: wszystkie filmy")
    batch_films = _list_films(str(FILMS_DIR))
    st.write(f"Bieżące ustawienia z panelu bocznego, po kolei na wszystkich filmach z katalogu "
             f"{FILMS_DIR} ({len(batch_films)} plików). Wideo wynikowe nie jest zachowywane. "
             "Oczekiwania: 1.mp4 i 2.mp4 bez służb (alarm = fałszywy alarm), reszta ze służbą na sygnale "
             f"od początku (pierwszy alarm do {PROG_TTAL_S} s = OK).")
    if st.button("Uruchom test na wszystkich filmach", disabled=not batch_films or bool(missing)):
        _run_batch(batch_films, device, cfg)
    b = st.session_state.get("batch")
    if not b:
        return
    st.caption(f"Ostatni test zbiorczy: {b['opis']}.")
    if b.get("warning"):
        st.warning(b["warning"])
    sm = b["summary"]
    cols = st.columns(6)
    cols[0].metric("OK", sm["OK"])
    cols[1].metric("Późno", sm["późno"])
    cols[2].metric("Brak alarmu", sm["brak"])
    cols[3].metric("Fałszywy alarm", sm["fałszywy alarm"])
    cols[4].metric("Mediana TTAL", f"{sm['mediana TTAL']:.2f} s" if sm["mediana TTAL"] is not None else "brak")
    cols[5].metric("Średni FPS", f"{sm['średni FPS']:.1f}" if sm["średni FPS"] is not None else "brak")
    df = pd.DataFrame(b["rows"])
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("TTAL: czas od początku filmu do pierwszego alarmu. Mediana liczona dla filmów ze służbą. "
               "FPS: cały potok (wczytanie, detekcja, zapis wideo), nie napis na wideo.")
    st.download_button("Pobierz tabelę (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{b['stem']}.csv", mime="text/csv")


# --- Stan pusty ---
if result is None:
    st.subheader("Jak zacząć")
    st.markdown(
        "1. Wybierz film testowy z listy, wgraj plik MP4 albo podaj ścieżkę do pliku na tym komputerze.\n"
        "2. Wybierz urządzenie w panelu bocznym (CPU działa zawsze).\n"
        "3. Kliknij „Uruchom analizę”. Czas zależy od długości nagrania i urządzenia.\n\n"
        "Wgrywany plik może mieć najwyżej 200 MB (domyślny limit Streamlit). "
        "Dłuższe nagrania podaj jako ścieżkę lokalną. Nagranie nie opuszcza komputera."
    )
    _batch_section()
    _history_table()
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
if result.get("warning"):
    st.warning(result["warning"])

backend = records[0].get("backend")
st_ = result["settings"]
last_run = result.get("last_run") or {}
pipeline_fps = last_run.get("avg_fps", fps)
used_device = last_run.get("device")
dev_txt = result["device"]
if used_device and str(used_device).upper() != str(result["device"]).upper():
    dev_txt = f"{result['device']} (wybrane), użyte: {used_device}"
elif used_device:
    dev_txt = f"{result['device']} (użyte: {used_device})"
details = (f"Plik: {result['source_name']}. Silnik: {result['engine']}. Urządzenie: {dev_txt}. "
           f"Alarm z detekcji belki: {_alarm_belki_txt(result.get('alarm_z_belki'))}. "
           f"Model pojazdów: {st_['model_pojazdow']} (próg {st_['prog_pojazdow']:.2f}). "
           f"Model belki: {st_['model_belki']} (próg {st_['prog_belki']:.2f}).")
if backend:
    details += f" Backend: {backend}."
st.caption(details)

row1 = st.columns(3)
row1[0].metric("Średni FPS potoku", f"{float(pipeline_fps):.1f}",
               help="Klatki podzielone przez czas całego przetwarzania: start modelu, detekcja, "
                    "rysowanie i zapis wideo. Napis FPS na wideo to średnia krocząca samej pętli "
                    "klatek, więc zwykle jest wyższy.")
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
                       file_name=f"{result['stem']}.mp4", mime="video/mp4", width="stretch")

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
    preview = _frame_preview(result["id"], number, result["video"], cur)
    if preview:
        n_veh = len(cur.get("vehicles", []))
        alt_txt = html.escape(
            f"Klatka {number} z wyniku analizy: {n_veh} wykrytych pojazdów z ramkami, "
            f"{'alarm' if cur.get('emergency_active') else 'brak alarmu'}"
            f"{', z ramką belki świetlnej' if _has_lightbar(cur) else ''}")
        b64 = base64.b64encode(preview).decode()
        st.html(f'<figure style="margin:0"><img src="data:image/jpeg;base64,{b64}" alt="{alt_txt}" '
                f'style="max-width:100%;height:auto">'
                f'<figcaption style="font-size:0.875rem">Klatka {number}. Ramka pojazdu: czerwona przy '
                f'alarmie, niebieska bez alarmu; ramka belki: żółta.</figcaption></figure>')
    else:
        st.caption("Nie udało się odczytać tej klatki z wideo wynikowego.")
    st.json({"emergency_active": cur.get("emergency_active", False),
             "vehicles": cur.get("vehicles", [])})
    st.download_button("Pobierz JSON dla wszystkich klatek", result["json"],
                       file_name=f"{result['stem']}.json", mime="application/json", width="stretch")
    st.download_button("Pobierz przebieg.json (ustawienia i podsumowanie)", result["settings_json"],
                       file_name="przebieg.json", mime="application/json", width="stretch")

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
    alarm_chart = (alt.Chart(df_alarm.reset_index())
                   .mark_area(color=ALARM_COLOR, interpolate="step-after")
                   .encode(x=alt.X("Klatka:Q"), y=alt.Y("Alarm:Q", scale=alt.Scale(domain=[0, 1])))
                   .properties(height=200, description=(
                       f"Wykres alarmu w kolejnych klatkach: alarm w {active} z {total} klatek, "
                       f"pierwszy w klatce {alarm_idx[0] if alarm_idx else 'brak'}.")))
    st.altair_chart(alarm_chart, width="stretch")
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
    long = df_conf.reset_index().melt("Klatka", var_name="Seria", value_name="Wartość")
    conf_chart = (alt.Chart(long).mark_line()
                  .encode(x="Klatka:Q", y=alt.Y("Wartość:Q", scale=alt.Scale(domain=[0, 1])),
                          color=alt.Color("Seria:N", scale=alt.Scale(range=colors),
                                          legend=alt.Legend(orient="bottom", title=None)))
                  .properties(height=200, description=(
                      "Wykres pewności detekcji w kolejnych klatkach, skala 0–1; "
                      f"maksimum {max(cols['Maks. pewność detekcji (0–1)'], default=0):.2f}.")))
    st.altair_chart(conf_chart, width="stretch")

_batch_section()
_history_table()
