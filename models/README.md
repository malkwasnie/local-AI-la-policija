# Model YOLO26n, 512 px, 40 epok

Model detekcji pojazdów uprzywilejowanych z hackathonu BCM 2026. Pliki: `yolo26n-512px-40ep.pt`, `yolo26n-512px-40ep_openvino_model/`. Wykresy w `plots/` pochodzą z tego treningu. Silnik `intel_pipeline.py` go nie używa; modele silnika (YOLO11n, 5 klas pojazdów i 2 klasy belki) opisuje sekcja „Modele w `models/`” w głównym `README.md`.

## Klasy

| ID | Klasa |
|----|-------|
| 0  | policja |
| 1  | straz_pozarna |
| 2  | pogotowie |
| 3  | lightbar |

## Wyniki na zbiorze testowym

| Metryka | Wartość |
|---------|---------|
| mAP50 | 0.886 |
| mAP50-95 | 0.668 |
| Precyzja | 0.900 |
| Recall | 0.860 |

| Klasa | mAP50 | mAP50-95 |
|-------|-------|----------|
| policja | 0.954 | 0.833 |
| straz_pozarna | 0.965 | 0.757 |
| pogotowie | 0.957 | 0.845 |
| lightbar | 0.668 | 0.238 |

## Konfiguracja treningu

- Architektura: YOLO26n (2.5M parametrów)
- Rozmiar obrazu: 512×512
- Epoki: 40
- Batch: 16
- Wagi startowe: czteroklasowe (plik startowy nie jest w repo)
- Nadzór częściowy (pełne / pojazdy / lampy ABL)

## Porównanie z modelem 320px / 20 epok

| Metryka | 320px / 20ep | 512px / 40ep | Zmiana |
|---------|--------------|--------------|--------|
| mAP50 | 0.869 | 0.886 | +0.017 |
| mAP50-95 | 0.661 | 0.668 | +0.008 |
| Precyzja | 0.878 | 0.900 | +0.021 |
| Recall | 0.850 | 0.860 | +0.010 |

| Klasa | 320px mAP50 | 512px mAP50 | 320px mAP50-95 | 512px mAP50-95 |
|-------|-------------|-------------|----------------|----------------|
| policja | 0.954 | 0.954 | 0.825 | 0.833 |
| straz_pozarna | 0.970 | 0.965 | 0.761 | 0.757 |
| pogotowie | 0.955 | 0.957 | 0.842 | 0.845 |
| lightbar | 0.596 | 0.668 | 0.215 | 0.238 |

Największa poprawa dotyczy klasy `lightbar` (mAP50 +0.072).

## Wykresy

### Krzywe treningu
![results](plots/results.png)

### Macierz pomyłek (znormalizowana)
![confusion_matrix_normalized](plots/confusion_matrix_normalized.png)

### Macierz pomyłek
![confusion_matrix](plots/confusion_matrix.png)

### Krzywa precision–recall
![PR](plots/BoxPR_curve.png)

### Krzywa F1
![F1](plots/BoxF1_curve.png)

### Rozkład etykiet
![labels](plots/labels.jpg)
