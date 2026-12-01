"""Zgodnosc dla `app.py` i `run_cli.py` (`from pipeline import process_video`).

Silnik jest w `app/pipeline.py` (YOLO + ByteTrack, detektor migania `app/flash.py`,
decyzja `app/decision.py`, backend DL Streamer `app/dlstreamer.py`).
"""

from app.pipeline import process_video

__all__ = ["process_video"]
