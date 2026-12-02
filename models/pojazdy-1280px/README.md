# Model YOLO11n — pojazdy 1280px (wysoka rozdzielczość)

Douczanie z wag z Legiona w rozdzielczości **1280px** (batch 8, cache dysk). Klasy: `0 policja, 1 straz_pozarna, 2 pogotowie, 3 inne_sluzby, 4 zwykly`.

## Wyniki (walidacja)

- mAP50: **0.920**
- mAP50-95: 0.668

| klasa | mAP50 |
|-------|-------|
| policja | 0.910 |
| straz_pozarna | 0.941 |
| pogotowie | 0.928 |
| zwykly | 0.903 |

> Uwaga: `inne_sluzby` nie występuje w zbiorze walidacyjnym.

## Porównanie z modelem 640px

| Metryka | 640px | 1280px | Zmiana |
|---------|-------|--------|--------|
| mAP50 | 0.922 | 0.920 | −0.002 |
| mAP50-95 | 0.748 | 0.668 | **−0.080** |

**Wniosek:** wyższa rozdzielczość **nie poprawiła** ogólnego mAP (mAP50-95 spadł o 0,08). Ewentualna przewaga na małych/odległych obiektach wymaga osobnej ewaluacji (filtrowanie po rozmiarze obiektu), bo ogólny mAP tego nie mierzy.

## Pliki

- `yolo11-pojazdy-1280px.pt` — wagi PyTorch
- `best_openvino_model/` — eksport OpenVINO (best.xml + best.bin)
- `results.png`, `wyniki-testu.json`
