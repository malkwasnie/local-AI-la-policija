# Postęp treningu — lightbar 1280px (na żywo)

Model YOLO11n lightbar (2 klasy: `swiatla_wlaczone` / `swiatla_wylaczone`), rozdzielczość 1280px, batch 8, do 60 epok, cache na dysku.

Zbiór: 3483 train / 1391 val. Start z wag z Legiona.

> Uwaga: mAP50 lightbar jest niski, bo rozróżnienie „światła włączone/wyłączone" z pojedynczej klatki to trudne zadanie.

| Czas | Epoka | mAP50 | mAP50-95 |
|------|-------|-------|----------|
| 03:34 | 1/60 | 0.328 | 0.111 |
| 03:35 | 2/60 | 0.272 | 0.098 |
| 03:41 | 8/60 | 0.270 | 0.092 |
| 03:46 | 13/60 | 0.369 | 0.131 |
| 03:51 | 19/60 | 0.413 | 0.146 |
| 03:56 | 24/60 | 0.405 | 0.160 |
| 04:01 | 30/60 | 0.467 | 0.175 |
| 04:06 | 35/60 | 0.470 | 0.184 |
| 04:11 | 41/60 | 0.483 | 0.190 |
| 04:16 | 46/60 | 0.514 | 0.200 |
| 04:21 | 52/60 | 0.516 | 0.204 |
| 04:26 | 57/60 | 0.533 | 0.210 |
| 04:30 | 60/60 | 0.534 | 0.213 |

✅ Trening zakończony. Wyniki testowe: mAP50 0.534, mAP50-95 0.213.
