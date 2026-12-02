"""One scene-level decision per second of decoded mono audio."""
from pathlib import Path
import subprocess
import imageio_ffmpeg

import cv2
import numpy as np

RATE = 8000
MODEL = Path(__file__).parent / "models" / "siren_reference.npz"


def features(samples):
    frames = np.lib.stride_tricks.sliding_window_view(samples, 256)[::128]
    power = abs(np.fft.rfft(frames * np.hanning(256))) ** 2
    bands = power[:, 1:].reshape(len(frames), 32, 4).sum(axis=2)
    bands = np.log1p(100 * bands / np.maximum(bands.sum(axis=1, keepdims=True), 1e-8))
    return np.concatenate([bands.mean(0), bands.std(0), abs(np.diff(bands, axis=0)).mean(0)]).astype('float32')


def score(vector, model):
    distance = np.mean(((model["examples"] - vector) / model["scale"]) ** 2, axis=1)
    nearest = np.argpartition(distance, 7)[:7]
    return np.mean(model["labels"][nearest])


def siren_seconds(source):
    with np.load(MODEL) as archive:
        model = dict(archive)
    flags = []
    with subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(source), "-map", "0:a:0?",
                           "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as decoder:
        while chunk := decoder.stdout.read(RATE * 2):
            samples = np.frombuffer(chunk, dtype="<i2").astype("float32") / 32768
            detected = False
            if len(samples) >= RATE // 2 and np.max(abs(samples)) > .003:
                detected = score(features(samples), model) >= 6/7
            flags.append(bool(detected))
    return flags
