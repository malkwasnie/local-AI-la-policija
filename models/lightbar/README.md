# Model YOLO11n — lightbar (2 klasy)

Klasy: `0 swiatla_wlaczone, 1 swiatla_wylaczone`.

## Wyniki (walidacja)

- mAP50: **0.535** (baseline Legion: 0.607 → **−0.072**)
- mAP50-95: 0.225

| klasa | mAP50 |
|-------|-------|
| swiatla_wlaczone | 0.540 |
| swiatla_wylaczone | 0.531 |

> Uwaga: regresja względem baseline z Legiona. Nie zmieniano danych/klas/podziału — do weryfikacji.

## Pliki

- `yolo11-lightbar.pt` — wagi PyTorch
- `best_openvino_model/` — eksport OpenVINO (best.xml + best.bin)
- `results.png`, `wyniki-testu.json`
