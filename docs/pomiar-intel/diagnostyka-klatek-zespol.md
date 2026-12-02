# Diagnostyka klatek, 24 filmy zespołu

Laptop Intel Core Ultra 7 165U, CPU, OpenVINO 2026.5, 2026-12-02, co 10. klatka surowych filmów z `/srv/filmy/filmy_flat`.
Modele: A = Legion n640 (640x640), C = 1280 px, wagi douczone (736x1280), D = Legion 736x1280 (wagi Legiona bez treningu).
Etykiety mówią o obecności pojazdu służb w filmie, nie o stanie świateł: filmy `1` i `2` to `negatyw`, `18s` pominięty, pozostałe w całości `sluzby`.
W filmie `1` w części klatek stoi radiowóz, więc ramki służb w tym filmie są częściowo poprawnymi detekcjami.
Poniżej wynik `scripts/diagnostyka_klatek.py` bez zmian.

Progi: detekcja 0.25, NMS IoU 0.55. Klatki: co N-ta z kazdego filmu; typ segmentu z `segmenty.csv` (granice +-1-3 s).
Ramka sluzb = klasa top 0-2 (policja, straz_pozarna, pogotowie) z pewnoscia >= prog. Sluzba przegrywa = ramka z klasa top `zwykly`, ale wynik_sluzb (max z kolumn 0-2) >= 0,25.

## Model A

### (a) segmenty `sluzby`

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 85.4% (428/501) |
| 0.34 | 83.0% (416/501) |
| 0.44 | 79.0% (396/501) |

Sluzba przegrywa ze zwykłym (klatki): 0.0% (0/501)
Klatki z ramka klasy top `zwykly` o pewnosci >= 0,44 (w segmencie sluzby): 7.8% (39/501)
Klatki bez zadnej ramki >= 0,25: 7.8% (39/501)
Wysokosc ramek sluzb (% kadru, 517 ramek): mediana 46.1, 10. percentyl 16.8

### (b) segmenty `negatyw` (falszywe sluzby)

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 14.1% (13/92) |
| 0.34 | 10.9% (10/92) |
| 0.44 | 9.8% (9/92) |

Klatki z ramka klasy top `zwykly` >= 0,44 (negatyw): 31.5% (29/92)

### (c) rozbicie na filmy

| film | sluzby 0,25 | sluzby 0,34 | sluzby 0,44 | przegrywa | zwykly>=0,44 w sluzby | negatyw 0,25 | negatyw 0,34 | negatyw 0,44 |
|---|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | - | 9/49 | 7/49 | 6/49 |
| 10s | 9/10 | 9/10 | 8/10 | 0/10 | 1/10 | - | - | - |
| 11s | 21/28 | 21/28 | 21/28 | 0/28 | 0/28 | - | - | - |
| 12s | 20/20 | 20/20 | 20/20 | 0/20 | 1/20 | - | - | - |
| 13s | 14/14 | 14/14 | 14/14 | 0/14 | 0/14 | - | - | - |
| 14s | 19/20 | 18/20 | 17/20 | 0/20 | 0/20 | - | - | - |
| 15s | 27/27 | 27/27 | 27/27 | 0/27 | 0/27 | - | - | - |
| 16s | 16/16 | 16/16 | 16/16 | 0/16 | 0/16 | - | - | - |
| 17s | 16/16 | 16/16 | 15/16 | 0/16 | 1/16 | - | - | - |
| 18s | - | - | - | - | - | - | - | - |
| 19s | 24/40 | 23/40 | 23/40 | 0/40 | 0/40 | - | - | - |
| 2 | - | - | - | - | - | 4/43 | 3/43 | 3/43 |
| 20s | 22/22 | 22/22 | 22/22 | 0/22 | 0/22 | - | - | - |
| 21s | 29/31 | 29/31 | 28/31 | 0/31 | 0/31 | - | - | - |
| 23s | 12/12 | 12/12 | 12/12 | 0/12 | 0/12 | - | - | - |
| 24s | 12/14 | 12/14 | 11/14 | 0/14 | 0/14 | - | - | - |
| 3s | 14/25 | 11/25 | 9/25 | 0/25 | 3/25 | - | - | - |
| 4s | 12/19 | 9/19 | 7/19 | 0/19 | 1/19 | - | - | - |
| 5s | 50/50 | 50/50 | 50/50 | 0/50 | 0/50 | - | - | - |
| 6s | 23/28 | 23/28 | 21/28 | 0/28 | 11/28 | - | - | - |
| 7s | 10/12 | 8/12 | 7/12 | 0/12 | 0/12 | - | - | - |
| 8s | 22/22 | 22/22 | 22/22 | 0/22 | 0/22 | - | - | - |
| 9s | 19/19 | 19/19 | 19/19 | 0/19 | 0/19 | - | - | - |
| najszybsza_w_historii | 37/56 | 35/56 | 27/56 | 0/56 | 21/56 | - | - | - |

### (d) czas inferencji

srednia 58.8 ms, mediana 51.0 ms (599 klatek)

## Model C

### (a) segmenty `sluzby`

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 36.3% (182/501) |
| 0.34 | 34.3% (172/501) |
| 0.44 | 31.9% (160/501) |

Sluzba przegrywa ze zwykłym (klatki): 0.0% (0/501)
Klatki z ramka klasy top `zwykly` o pewnosci >= 0,44 (w segmencie sluzby): 70.5% (353/501)
Klatki bez zadnej ramki >= 0,25: 4.6% (23/501)
Wysokosc ramek sluzb (% kadru, 202 ramek): mediana 54.7, 10. percentyl 19.1

### (b) segmenty `negatyw` (falszywe sluzby)

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 5.4% (5/92) |
| 0.34 | 5.4% (5/92) |
| 0.44 | 5.4% (5/92) |

Klatki z ramka klasy top `zwykly` >= 0,44 (negatyw): 30.4% (28/92)

### (c) rozbicie na filmy

| film | sluzby 0,25 | sluzby 0,34 | sluzby 0,44 | przegrywa | zwykly>=0,44 w sluzby | negatyw 0,25 | negatyw 0,34 | negatyw 0,44 |
|---|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | - | 5/49 | 5/49 | 5/49 |
| 10s | 1/10 | 1/10 | 1/10 | 0/10 | 9/10 | - | - | - |
| 11s | 13/28 | 12/28 | 11/28 | 0/28 | 11/28 | - | - | - |
| 12s | 9/20 | 9/20 | 8/20 | 0/20 | 15/20 | - | - | - |
| 13s | 11/14 | 11/14 | 11/14 | 0/14 | 8/14 | - | - | - |
| 14s | 6/20 | 5/20 | 4/20 | 0/20 | 18/20 | - | - | - |
| 15s | 27/27 | 27/27 | 27/27 | 0/27 | 8/27 | - | - | - |
| 16s | 3/16 | 3/16 | 1/16 | 0/16 | 14/16 | - | - | - |
| 17s | 12/16 | 12/16 | 11/16 | 0/16 | 13/16 | - | - | - |
| 18s | - | - | - | - | - | - | - | - |
| 19s | 8/40 | 6/40 | 6/40 | 0/40 | 23/40 | - | - | - |
| 2 | - | - | - | - | - | 0/43 | 0/43 | 0/43 |
| 20s | 10/22 | 10/22 | 8/22 | 0/22 | 14/22 | - | - | - |
| 21s | 17/31 | 16/31 | 13/31 | 0/31 | 19/31 | - | - | - |
| 23s | 4/12 | 4/12 | 4/12 | 0/12 | 9/12 | - | - | - |
| 24s | 6/14 | 2/14 | 2/14 | 0/14 | 4/14 | - | - | - |
| 3s | 0/25 | 0/25 | 0/25 | 0/25 | 24/25 | - | - | - |
| 4s | 0/19 | 0/19 | 0/19 | 0/19 | 17/19 | - | - | - |
| 5s | 0/50 | 0/50 | 0/50 | 0/50 | 50/50 | - | - | - |
| 6s | 0/28 | 0/28 | 0/28 | 0/28 | 28/28 | - | - | - |
| 7s | 9/12 | 8/12 | 8/12 | 0/12 | 12/12 | - | - | - |
| 8s | 20/22 | 20/22 | 20/22 | 0/22 | 4/22 | - | - | - |
| 9s | 4/19 | 4/19 | 3/19 | 0/19 | 15/19 | - | - | - |
| najszybsza_w_historii | 22/56 | 22/56 | 22/56 | 0/56 | 38/56 | - | - | - |

### (d) czas inferencji

srednia 120.7 ms, mediana 107.1 ms (599 klatek)

## Model D

### (a) segmenty `sluzby`

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 90.0% (451/501) |
| 0.34 | 86.8% (435/501) |
| 0.44 | 83.6% (419/501) |

Sluzba przegrywa ze zwykłym (klatki): 0.0% (0/501)
Klatki z ramka klasy top `zwykly` o pewnosci >= 0,44 (w segmencie sluzby): 16.2% (81/501)
Klatki bez zadnej ramki >= 0,25: 7.6% (38/501)
Wysokosc ramek sluzb (% kadru, 643 ramek): mediana 42.8, 10. percentyl 12.3

### (b) segmenty `negatyw` (falszywe sluzby)

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 26.1% (24/92) |
| 0.34 | 23.9% (22/92) |
| 0.44 | 18.5% (17/92) |

Klatki z ramka klasy top `zwykly` >= 0,44 (negatyw): 7.6% (7/92)

### (c) rozbicie na filmy

| film | sluzby 0,25 | sluzby 0,34 | sluzby 0,44 | przegrywa | zwykly>=0,44 w sluzby | negatyw 0,25 | negatyw 0,34 | negatyw 0,44 |
|---|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | - | 15/49 | 14/49 | 12/49 |
| 10s | 10/10 | 10/10 | 10/10 | 0/10 | 0/10 | - | - | - |
| 11s | 20/28 | 20/28 | 20/28 | 0/28 | 0/28 | - | - | - |
| 12s | 20/20 | 20/20 | 20/20 | 0/20 | 1/20 | - | - | - |
| 13s | 14/14 | 14/14 | 14/14 | 0/14 | 1/14 | - | - | - |
| 14s | 19/20 | 19/20 | 16/20 | 0/20 | 0/20 | - | - | - |
| 15s | 27/27 | 27/27 | 27/27 | 0/27 | 0/27 | - | - | - |
| 16s | 16/16 | 14/16 | 13/16 | 0/16 | 0/16 | - | - | - |
| 17s | 16/16 | 16/16 | 15/16 | 0/16 | 0/16 | - | - | - |
| 18s | - | - | - | - | - | - | - | - |
| 19s | 26/40 | 25/40 | 25/40 | 0/40 | 0/40 | - | - | - |
| 2 | - | - | - | - | - | 9/43 | 8/43 | 5/43 |
| 20s | 22/22 | 22/22 | 22/22 | 0/22 | 1/22 | - | - | - |
| 21s | 30/31 | 29/31 | 29/31 | 0/31 | 0/31 | - | - | - |
| 23s | 12/12 | 12/12 | 12/12 | 0/12 | 0/12 | - | - | - |
| 24s | 6/14 | 3/14 | 2/14 | 0/14 | 0/14 | - | - | - |
| 3s | 24/25 | 24/25 | 24/25 | 0/25 | 0/25 | - | - | - |
| 4s | 15/19 | 13/19 | 12/19 | 0/19 | 0/19 | - | - | - |
| 5s | 50/50 | 49/50 | 42/50 | 0/50 | 42/50 | - | - | - |
| 6s | 28/28 | 28/28 | 28/28 | 0/28 | 8/28 | - | - | - |
| 7s | 12/12 | 12/12 | 12/12 | 0/12 | 0/12 | - | - | - |
| 8s | 22/22 | 22/22 | 22/22 | 0/22 | 0/22 | - | - | - |
| 9s | 19/19 | 19/19 | 19/19 | 0/19 | 0/19 | - | - | - |
| najszybsza_w_historii | 43/56 | 37/56 | 35/56 | 0/56 | 28/56 | - | - | - |

### (d) czas inferencji

srednia 121.0 ms, mediana 107.7 ms (599 klatek)
