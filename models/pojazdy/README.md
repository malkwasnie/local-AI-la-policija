# Model YOLO11n — pojazdy (5 klas)

Douczanie z wag z Legiona. Klasy: `0 policja, 1 straz_pozarna, 2 pogotowie, 3 inne_sluzby, 4 zwykly`.

## Wyniki (walidacja)

- mAP50: **0.922** (baseline Legion: 0.762 → **+0.160**)
- mAP50-95: 0.748

| klasa | mAP50 |
|-------|-------|
| policja | 0.904 |
| straz_pozarna | 0.950 |
| pogotowie | 0.939 |
| zwykly | 0.895 |

> Uwaga: klasa `inne_sluzby` nie występuje w zbiorze walidacyjnym, więc nie została oceniona.

## Pliki

- `yolo11-pojazdy.pt` — wagi PyTorch
- `best_openvino_model/` — eksport OpenVINO (best.xml + best.bin)
- `results.png`, `wyniki-testu.json`
