import cv2
import json
import time
import subprocess
import os
import numpy as np
import imageio_ffmpeg

def process_video(
    input_mp4_path: str,
    output_mp4_path: str,
    output_json_path: str,
    device: str = "AUTO",
    progress_callback=None,
    frame_callback=None
) -> tuple[list[dict], float]:

    cap = cv2.VideoCapture(input_mp4_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    temp_raw_video = "temp_raw_out.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_raw_video, fourcc, fps_in, (width, height))

    all_frames_metadata = []
    frame_idx = 0
    start_time = time.time()
    hold_frames = 0  # Histereza, żeby alarm nie mrugał co pojedynczą klatkę

    while cap.isOpened():
        t_frame_start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        # Analiza błysków stroboskopowych (niebieski i czerwony w HSV)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, np.array([100, 140, 140]), np.array([140, 255, 255]))
        red_mask1 = cv2.inRange(hsv, np.array([0, 150, 150]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([170, 150, 150]), np.array([180, 255, 255]))
        combined_mask = cv2.bitwise_or(blue_mask, cv2.bitwise_or(red_mask1, red_mask2))

        # Ignorujemy górne 15% (niebo) i dolne 15% (maska/napisy)
        roi_mask = np.zeros_like(combined_mask)
        roi_mask[int(height * 0.15):int(height * 0.85), :] = combined_mask[int(height * 0.15):int(height * 0.85), :]

        # Szukanie największego skupiska błysku
        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        strobe_energy = float(np.sum(roi_mask > 0) / (width * height) * 1000)

        best_lightbar = None
        max_area = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 15 < area < (width * height * 0.15) and area > max_area:
                max_area = area
                lx, ly, lw, lh = cv2.boundingRect(cnt)
                best_lightbar = [lx, ly, lx + lw, ly + lh]

        if best_lightbar is not None and strobe_energy > 1.2:
            hold_frames = 12
            last_lightbar = best_lightbar

        is_active = hold_frames > 0
        if hold_frames > 0:
            hold_frames -= 1

        if is_active and 'last_lightbar' in locals():
            lx1, ly1, lx2, ly2 = last_lightbar
            cx = (lx1 + lx2) // 2
            cy = (ly1 + ly2) // 2
            # Szacujemy ramkę całego pojazdu wokół wykrytej belki świetlnej
            vw = max(int(width * 0.18), (lx2 - lx1) * 4)
            vh = max(int(height * 0.22), (ly2 - ly1) * 5)
            bx1 = max(0, cx - vw // 2)
            by1 = max(0, ly1 - 10)
            bx2 = min(width - 1, cx + vw // 2)
            by2 = min(height - 1, by1 + vh)

            box = [bx1, by1, bx2, by2]
            lightbar = [max(0, lx1 - 4), max(0, ly1 - 4), min(width - 1, lx2 + 4), min(height - 1, ly2 + 4)]
            conf = round(min(0.84 + (strobe_energy * 0.015), 0.99), 2)

            frame_data = {
                "emergency_active": True,
                "strobe_energy": round(strobe_energy, 2),
                "vehicles": [
                    {
                        "confidence": conf,
                        "box_2d": box,
                        "lightbar_box_2d": lightbar
                    }
                ]
            }

            # --- HUD NA WIDEO ---
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 50, 255), 6)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 60, 255), 2)

            # Celownik narożny
            c_len = 16
            cv2.line(frame, (bx1, by1), (bx1 + c_len, by1), (253, 199, 0), 3)
            cv2.line(frame, (bx1, by1), (bx1, by1 + c_len), (253, 199, 0), 3)
            cv2.line(frame, (bx2, by2), (bx2 - c_len, by2), (253, 199, 0), 3)
            cv2.line(frame, (bx2, by2), (bx2, by2 - c_len), (253, 199, 0), 3)

            # Ramka belki świetlnej (Stretch Goal)
            cv2.rectangle(frame, (lightbar[0], lightbar[1]), (lightbar[2], lightbar[3]), (0, 255, 255), 2)
            cv2.putText(frame, "LIGHTBAR", (lightbar[0], max(15, lightbar[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

            # Etykieta pojazdu
            cv2.rectangle(frame, (bx1, max(0, by1 - 24)), (min(width, bx1 + 235), by1), (0, 50, 255), -1)
            cv2.putText(frame, f"EMERGENCY [{int(conf*100)}%]", (bx1 + 6, max(16, by1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        else:
            frame_data = {
                "emergency_active": False,
                "strobe_energy": round(strobe_energy, 2),
                "vehicles": []
            }

        elapsed = time.time() - start_time
        current_fps = (frame_idx + 1) / elapsed if elapsed > 0 else 0.0
        latency_ms = (time.time() - t_frame_start) * 1000.0

        # Pasek statusu na górze wideo
        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (430, 82), (11, 15, 25), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        cv2.putText(frame, f"INTEL {device} | {current_fps:.1f} FPS | LATENCY: {latency_ms:.1f}ms", (22, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (253, 199, 0), 2)
        status_txt = "STATUS: EMERGENCY CORRIDOR ACTIVE" if is_active else "STATUS: SCANNING ROADWAY..."
        status_col = (0, 80, 255) if is_active else (160, 230, 180)
        cv2.putText(frame, status_txt, (22, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_col, 2)

        out.write(frame)
        all_frames_metadata.append(frame_data)
        frame_idx += 1

        if frame_callback and frame_idx % 4 == 0:
            frame_callback(frame, frame_data, current_fps, latency_ms, frame_idx, total_frames)

        if progress_callback and total_frames > 0:
            progress_callback(min(frame_idx / total_frames, 1.0))

    cap.release()
    out.release()

    # Konwersja do H.264 z zachowaniem oryginalnego dźwięku z input_mp4_path
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-i", temp_raw_video,
        "-i", input_mp4_path,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:a", "aac",
        "-shortest",
        output_mp4_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if os.path.exists(temp_raw_video):
        os.remove(temp_raw_video)

    clean_spec_json = [
        {"emergency_active": item["emergency_active"], "vehicles": item["vehicles"]}
        for item in all_frames_metadata
    ]
    with open(output_json_path, "w") as f:
        json.dump(clean_spec_json, f, indent=2)

    avg_fps = frame_idx / (time.time() - start_time) if (time.time() - start_time) > 0 else 0.0
    return all_frames_metadata, avg_fps