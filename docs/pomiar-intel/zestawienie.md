# Zestawienie wariantów na 24 filmach zespołu

Laptop Intel Core Ultra 7 165U, OpenVINO 2026.5, 2026-12-02. Urządzenie w nazwie wariantu (NPU, GPU, CPU).
Tabele wygenerowane przez `scripts/zestawienie_wariantow.py docs/pomiar-intel --segmenty docs/pomiar-intel/segmenty-zespol.csv --filmy`.
Opis wariantów i etykiet: README, sekcja „Pomiar na filmach zespołu”.

| Wariant | Klatki z alarmem w segmentach `sluzby` | Filmy z alarmem | Mediana opóźnienia alarmu (klatki) | Alarm w ciągu 15 klatek (0,5 s) | Klatki z alarmem w segmentach `negatyw` | Filmy `negatyw` z alarmem | FPS łącznie / najwolniejszy film | ms na klatkę z detekcją |
|---|---|---|---|---|---|---|---|---|
| `n640-zoom-NPU` | 3263 / 4312 | 21/21 | 17 | 9 | 37 / 1273 | 3/3 | 36.6 / 29.3 | 42.6 |
| `n640-zoom-wycinki-NPU` | 3257 / 4312 | 21/21 | 14 | 11 | 72 / 1273 | 1/3 | 38.9 / 30.4 | 38.6 |
| `legion-736x1280-NPU` | 3114 / 4312 | 21/21 | 15 | 11 | 54 / 1273 | 1/3 | 38.9 / 31.7 | 38.8 |
| `legion-736x1280-conf34-NPU` | 3113 / 4312 | 21/21 | 15 | 11 | 25 / 1273 | 1/3 | 37.7 / 31.5 | 39.1 |
| `legion-736x1280-wycinki-NPU` | 3141 / 4312 | 21/21 | 18 | 10 | 7 / 1273 | 1/3 | 37.5 / 28.7 | 40.9 |
| `legion-736x1280-conf34-wycinki-NPU` | 3204 / 4312 | 21/21 | 18 | 10 | 30 / 1273 | 2/3 | 31.4 / 23.2 | 47.3 |
| `legion-736x1280-zoom-wycinki-NPU` | 3280 / 4312 | 21/21 | 15 | 11 | 97 / 1273 | 3/3 | 21.9 / 11.0 | 75.7 |
| `1280px-736x1280-NPU` | 1360 / 4312 | 15/21 | 35 | 7 | 17 / 1273 | 1/3 | 45.6 / 35.9 | 33.1 |

Komórka: klatki z alarmem w `sluzby` / opóźnienie alarmu w klatkach; po średniku klatki z alarmem w `negatyw`.

| Film | `n640-zoom-NPU` | `n640-zoom-wycinki-NPU` | `legion-736x1280-NPU` | `legion-736x1280-conf34-NPU` | `legion-736x1280-wycinki-NPU` | `legion-736x1280-conf34-wycinki-NPU` | `legion-736x1280-zoom-wycinki-NPU` | `1280px-736x1280-NPU` |
|---|---|---|---|---|---|---|---|---|
| 1 | neg. 13 | neg. 0 | neg. 54 | neg. 25 | neg. 0 | neg. 23 | neg. 39 | neg. 17 |
| 10s | 79 / 14 | 79 / 14 | 79 / 14 | 79 / 14 | 79 / 14 | 79 / 14 | 79 / 14 | 0 / brak |
| 11s | 199 / 9 | 195 / 10 | 179 / 12 | 179 / 12 | 178 / 10 | 178 / 10 | 192 / 12 | 97 / 39 |
| 12s | 183 / 8 | 190 / 8 | 187 / 8 | 187 / 8 | 192 / 6 | 192 / 6 | 190 / 8 | 128 / 8 |
| 13s | 124 / 6 | 126 / 6 | 127 / 6 | 127 / 6 | 127 / 6 | 127 / 6 | 127 / 6 | 107 / 6 |
| 14s | 177 / 8 | 177 / 8 | 150 / 13 | 153 / 10 | 155 / 8 | 163 / 8 | 185 / 8 | 35 / 158 |
| 15s | 260 / 9 | 260 / 9 | 260 / 9 | 260 / 9 | 260 / 9 | 260 / 9 | 260 / 9 | 260 / 9 |
| 16s | 137 / 18 | 137 / 18 | 137 / 18 | 137 / 18 | 135 / 20 | 135 / 20 | 135 / 20 | 5 / 76 |
| 17s | 149 / 10 | 149 / 10 | 149 / 10 | 149 / 10 | 141 / 18 | 141 / 18 | 135 / 24 | 101 / 10 |
| 19s | 139 / 58 | 154 / 58 | 177 / 94 | 166 / 101 | 161 / 95 | 162 / 102 | 182 / 84 | 12 / 147 |
| 2 | neg. 6 | neg. 0 | neg. 0 | neg. 0 | neg. 0 | neg. 0 | neg. 19 | neg. 0 |
| 20s | 193 / 14 | 196 / 12 | 201 / 14 | 196 / 14 | 201 / 14 | 201 / 14 | 201 / 14 | 56 / 14 |
| 21s | 272 / 18 | 252 / 18 | 204 / 39 | 204 / 39 | 249 / 39 | 249 / 39 | 274 / 14 | 70 / 74 |
| 23s | 95 / 16 | 97 / 14 | 95 / 16 | 95 / 16 | 97 / 14 | 97 / 14 | 97 / 14 | 44 / 45 |
| 24s | 96 / 17 | 96 / 17 | 25 / 92 | 26 / 92 | 25 / 92 | 26 / 92 | 31 / 47 | 36 / 35 |
| 3s | 231 / 18 | 231 / 18 | 232 / 18 | 232 / 18 | 203 / 47 | 203 / 47 | 226 / 18 | 0 / brak |
| 4s | 42 / 21 | 54 / 21 | 71 / 61 | 78 / 54 | 77 / 59 | 119 / 40 | 103 / 34 | 0 / brak |
| 5s | 102 / 18; neg. 18 | 100 / 20; neg. 72 | 52 / 20; neg. 0 | 56 / 20; neg. 0 | 64 / 20; neg. 7 | 64 / 20; neg. 7 | 53 / 20; neg. 39 | 0 / brak; neg. 0 |
| 6s | 238 / 41 | 238 / 41 | 238 / 37 | 238 / 37 | 227 / 46 | 235 / 38 | 242 / 37 | 0 / brak |
| 7s | 105 / 7 | 105 / 7 | 105 / 7 | 105 / 7 | 105 / 7 | 105 / 7 | 105 / 7 | 105 / 7 |
| 8s | 194 / 24 | 189 / 29 | 208 / 10 | 208 / 10 | 208 / 10 | 208 / 10 | 203 / 15 | 207 / 10 |
| 9s | 135 / 34 | 176 / 10 | 135 / 15 | 135 / 15 | 158 / 19 | 161 / 19 | 144 / 21 | 0 / brak |
| najszybsza_w_historii | 113 / 152 | 56 / 135 | 103 / 149 | 103 / 149 | 99 / 145 | 99 / 145 | 116 / 145 | 97 / 153 |
