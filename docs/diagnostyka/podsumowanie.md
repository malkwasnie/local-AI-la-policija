# Diagnostyka klatek

Progi: detekcja 0.25, NMS IoU 0.55. Klatki: co N-ta z kazdego filmu; typ segmentu z `segmenty.csv` (granice +-1-3 s).
Ramka sluzb = klasa top 0-2 (policja, straz_pozarna, pogotowie) z pewnoscia >= prog. Sluzba przegrywa = ramka z klasa top `zwykly`, ale wynik_sluzb (max z kolumn 0-2) >= 0,25.

## Model A

### (a) segmenty `sluzby`

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 38.2% (96/251) |
| 0.34 | 34.3% (86/251) |
| 0.44 | 30.3% (76/251) |

Sluzba przegrywa ze zwykłym (klatki): 0.0% (0/251)
Klatki z ramka klasy top `zwykly` o pewnosci >= 0,44 (w segmencie sluzby): 2.4% (6/251)
Klatki bez zadnej ramki >= 0,25: 59.0% (148/251)
Wysokosc ramek sluzb (% kadru, 193 ramek): mediana 30.9, 10. percentyl 19.3

### (b) segmenty `negatyw` (falszywe sluzby)

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 14.0% (63/451) |
| 0.34 | 10.4% (47/451) |
| 0.44 | 8.2% (37/451) |

Klatki z ramka klasy top `zwykly` >= 0,44 (negatyw): 15.1% (68/451)

### (c) rozbicie na filmy

| film | sluzby 0,25 | sluzby 0,34 | sluzby 0,44 | przegrywa | zwykly>=0,44 w sluzby | negatyw 0,25 | negatyw 0,34 | negatyw 0,44 |
|---|---|---|---|---|---|---|---|---|
| neg_dashcam_no_signal | - | - | - | - | - | 8/60 | 6/60 | 3/60 |
| neg_night_ring_road_traffic | - | - | - | - | - | 4/59 | 3/59 | 2/59 |
| real_ambulance_approaching_behind_red | 8/21 | 8/21 | 7/21 | 0/21 | 0/21 | 9/48 | 7/48 | 7/48 |
| real_ambulance_backup_traffic | - | - | - | - | - | 0/36 | 0/36 | 0/36 |
| real_ambulance_passes_washington | 8/54 | 7/54 | 5/54 | 0/54 | 0/54 | 7/24 | 4/24 | 3/24 |
| real_amr_ambulance_intersection | 1/24 | 1/24 | 1/24 | 0/24 | 0/24 | 0/9 | 0/9 | 0/9 |
| real_escalade_ambulance_redlight | 8/12 | 8/12 | 8/12 | 0/12 | 3/12 | 4/27 | 2/27 | 1/27 |
| real_fdny_ems_cross_bronx | 7/39 | 3/39 | 0/39 | 0/39 | 0/39 | 2/9 | 1/9 | 0/9 |
| real_fdny_ems_gridlock_manhattan | 33/33 | 33/33 | 33/33 | 0/33 | 1/33 | - | - | - |
| real_lasvegas_amr_code3 | - | - | - | - | - | 1/39 | 0/39 | 0/39 |
| real_minneapolis_code3_traffic | 30/46 | 25/46 | 21/46 | 0/46 | 0/46 | 28/58 | 24/58 | 21/58 |
| real_oncoming_ambulance_transport | 1/22 | 1/22 | 1/22 | 0/22 | 2/22 | 0/82 | 0/82 | 0/82 |

### (d) czas inferencji

srednia 90.3 ms, mediana 92.9 ms (815 klatek)

## Model B

### (a) segmenty `sluzby`

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 1.2% (3/251) |
| 0.34 | 1.2% (3/251) |
| 0.44 | 0.8% (2/251) |

Sluzba przegrywa ze zwykłym (klatki): 0.0% (0/251)
Klatki z ramka klasy top `zwykly` o pewnosci >= 0,44 (w segmencie sluzby): 72.1% (181/251)
Klatki bez zadnej ramki >= 0,25: 23.5% (59/251)
Wysokosc ramek sluzb (% kadru, 3 ramek): mediana 36.0, 10. percentyl 29.2

### (b) segmenty `negatyw` (falszywe sluzby)

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 0.4% (2/451) |
| 0.34 | 0.4% (2/451) |
| 0.44 | 0.4% (2/451) |

Klatki z ramka klasy top `zwykly` >= 0,44 (negatyw): 63.4% (286/451)

### (c) rozbicie na filmy

| film | sluzby 0,25 | sluzby 0,34 | sluzby 0,44 | przegrywa | zwykly>=0,44 w sluzby | negatyw 0,25 | negatyw 0,34 | negatyw 0,44 |
|---|---|---|---|---|---|---|---|---|
| neg_dashcam_no_signal | - | - | - | - | - | 0/60 | 0/60 | 0/60 |
| neg_night_ring_road_traffic | - | - | - | - | - | 0/59 | 0/59 | 0/59 |
| real_ambulance_approaching_behind_red | 0/21 | 0/21 | 0/21 | 0/21 | 21/21 | 2/48 | 2/48 | 2/48 |
| real_ambulance_backup_traffic | - | - | - | - | - | 0/36 | 0/36 | 0/36 |
| real_ambulance_passes_washington | 3/54 | 3/54 | 2/54 | 0/54 | 9/54 | 0/24 | 0/24 | 0/24 |
| real_amr_ambulance_intersection | 0/24 | 0/24 | 0/24 | 0/24 | 21/24 | 0/9 | 0/9 | 0/9 |
| real_escalade_ambulance_redlight | 0/12 | 0/12 | 0/12 | 0/12 | 12/12 | 0/27 | 0/27 | 0/27 |
| real_fdny_ems_cross_bronx | 0/39 | 0/39 | 0/39 | 0/39 | 32/39 | 0/9 | 0/9 | 0/9 |
| real_fdny_ems_gridlock_manhattan | 0/33 | 0/33 | 0/33 | 0/33 | 33/33 | - | - | - |
| real_lasvegas_amr_code3 | - | - | - | - | - | 0/39 | 0/39 | 0/39 |
| real_minneapolis_code3_traffic | 0/46 | 0/46 | 0/46 | 0/46 | 46/46 | 0/58 | 0/58 | 0/58 |
| real_oncoming_ambulance_transport | 0/22 | 0/22 | 0/22 | 0/22 | 7/22 | 0/82 | 0/82 | 0/82 |

### (d) czas inferencji

srednia 287.2 ms, mediana 302.1 ms (815 klatek)

## Model C

### (a) segmenty `sluzby`

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 1.2% (3/251) |
| 0.34 | 0.4% (1/251) |
| 0.44 | 0.0% (0/251) |

Sluzba przegrywa ze zwykłym (klatki): 0.0% (0/251)
Klatki z ramka klasy top `zwykly` o pewnosci >= 0,44 (w segmencie sluzby): 72.5% (182/251)
Klatki bez zadnej ramki >= 0,25: 20.7% (52/251)
Wysokosc ramek sluzb (% kadru, 3 ramek): mediana 34.6, 10. percentyl 28.6

### (b) segmenty `negatyw` (falszywe sluzby)

| prog | klatki z ramka sluzb |
|---|---|
| 0.25 | 0.4% (2/451) |
| 0.34 | 0.4% (2/451) |
| 0.44 | 0.4% (2/451) |

Klatki z ramka klasy top `zwykly` >= 0,44 (negatyw): 63.4% (286/451)

### (c) rozbicie na filmy

| film | sluzby 0,25 | sluzby 0,34 | sluzby 0,44 | przegrywa | zwykly>=0,44 w sluzby | negatyw 0,25 | negatyw 0,34 | negatyw 0,44 |
|---|---|---|---|---|---|---|---|---|
| neg_dashcam_no_signal | - | - | - | - | - | 0/60 | 0/60 | 0/60 |
| neg_night_ring_road_traffic | - | - | - | - | - | 0/59 | 0/59 | 0/59 |
| real_ambulance_approaching_behind_red | 0/21 | 0/21 | 0/21 | 0/21 | 20/21 | 2/48 | 2/48 | 2/48 |
| real_ambulance_backup_traffic | - | - | - | - | - | 0/36 | 0/36 | 0/36 |
| real_ambulance_passes_washington | 3/54 | 1/54 | 0/54 | 0/54 | 8/54 | 0/24 | 0/24 | 0/24 |
| real_amr_ambulance_intersection | 0/24 | 0/24 | 0/24 | 0/24 | 21/24 | 0/9 | 0/9 | 0/9 |
| real_escalade_ambulance_redlight | 0/12 | 0/12 | 0/12 | 0/12 | 12/12 | 0/27 | 0/27 | 0/27 |
| real_fdny_ems_cross_bronx | 0/39 | 0/39 | 0/39 | 0/39 | 33/39 | 0/9 | 0/9 | 0/9 |
| real_fdny_ems_gridlock_manhattan | 0/33 | 0/33 | 0/33 | 0/33 | 33/33 | - | - | - |
| real_lasvegas_amr_code3 | - | - | - | - | - | 0/39 | 0/39 | 0/39 |
| real_minneapolis_code3_traffic | 0/46 | 0/46 | 0/46 | 0/46 | 46/46 | 0/58 | 0/58 | 0/58 |
| real_oncoming_ambulance_transport | 0/22 | 0/22 | 0/22 | 0/22 | 9/22 | 0/82 | 0/82 | 0/82 |

### (d) czas inferencji

srednia 176.0 ms, mediana 181.2 ms (815 klatek)
