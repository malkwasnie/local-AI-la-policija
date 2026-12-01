# Model YOLO26n — 320px / 20 epok

Pierwszy wytrenowany model detekcji pojazdów uprzywilejowanych (hackathon BCM 2026).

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
| mAP50 | 0.869 |
| mAP50-95 | 0.661 |
| Precyzja | 0.878 |
| Recall | 0.850 |

| Klasa | mAP50 | mAP50-95 |
|-------|-------|----------|
| policja | 0.954 | 0.825 |
| straz_pozarna | 0.970 | 0.761 |
| pogotowie | 0.955 | 0.842 |
| lightbar | 0.596 | 0.215 |

## Konfiguracja treningu

- Architektura: YOLO26n (2.5M parametrów)
- Rozmiar obrazu: 320×320
- Epoki: 20
- Batch: 32
- Wagi startowe: `startowe.pt` (czteroklasowe)
- Nadzór częściowy (pełne / pojazdy / lampy ABL)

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
