import argparse
from pipeline import process_video

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Edge AI Emergency Vehicle Detection CLI")
    parser.add_argument("--input", required=True, help="Ścieżka do wejściowego pliku MP4")
    parser.add_argument("--output", default="output.mp4", help="Ścieżka do wyjściowego MP4")
    parser.add_argument("--json", default="output.json", help="Ścieżka do wyjściowego JSON")
    parser.add_argument("--device", default="AUTO", help="Urządzenie Intel: AUTO, NPU, GPU, CPU")
    args = parser.parse_args()

    print(f"Uruchamianie potoku na pliku: {args.input} (Device: {args.device})...")
    meta, fps = process_video(args.input, args.output, args.json, device=args.device)
    print(f"Zakończono! Średnie FPS: {fps:.2f} | Zapisano: {args.output} oraz {args.json}")