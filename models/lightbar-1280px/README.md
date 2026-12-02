# Model YOLO11n — lightbar 1280px (wysoka rozdzielczość)

Douczanie z wag z Legiona w rozdzielczości **1280px** (batch 8, cache dysk). Klasy: `0 swiatla_wlaczone, 1 swiatla_wylaczone`.

## Wyniki (walidacja)

- mAP50: **0.534**
- mAP50-95: 0.213

| klasa | mAP50 |
|-------|-------|
| swiatla_wlaczone | 0.534 |
| swiatla_wylaczone | 0.534 |

## Porównanie z modelem 640px

| Metryka | 640px | 1280px |
|---------|-------|--------|
| mAP50 | 0.535 | 0.534 |
| mAP50-95 | 0.225 | 0.213 |

**Wniosek:** 1280px nie poprawia wyniku (jak przy pojazdach) — mAP50 identyczny, mAP50-95 minimalnie niższy. Obie rozdzielczości są też poniżej baseline z Legiona (mAP50 0.607), co dotyczy trudności klasyfikacji „światła włączone/wyłączone" z pojedynczej klatki.

## Pliki

- `yolo11-lightbar-1280px.pt` — wagi PyTorch
- `best_openvino_model/` — eksport OpenVINO (best.xml + best.bin)
- `results.png`, `wyniki-testu.json`
- `PROGRESS.md` — log postępu treningu
