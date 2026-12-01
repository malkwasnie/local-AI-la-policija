# Porównanie modeli (1.12, 18:40)

Cztery modele sprawdzone tym samym skryptem `scripts/porownaj_modele.py` na tych samych danych:

- **Test:** 233 zdjęcia `pelne-` z `images/test` paczki `YOLO26-trening-5535-zdjec`, 510 ramek. Wszystkie leżą w `/srv/dane/*/testowanie`, więc żaden model nie widział ich przy treningu.
- **Zwykłe auta:** 200 zdjęć z kamer samochodowych bez pojazdów służb (`/srv/dane-zewnetrzne/zwykly_200_zdjec.zip`). Liczy się zdjęcia z co najmniej jedną ramką „służby” przy progu 0,5.
- **Filmy:** 24 filmy z `/srv/filmy/filmy_flat`, co 6. klatka, próg 0,5. Filmy nie mają oznaczeń, więc to tylko odsetek klatek z wykryciem, nie trafność.
- „Służby” to suma klas policja, straż, pogotowie (i inne służby), bez rozróżniania typu. AP50 liczone przy IoU 0,5, P i R przy progu pewności 0,5. Czas: MacBook Air M1, CPU, PyTorch.

| Model | Rozdz. | Służby AP50 / P / R | Lightbar AP50 / P / R | Fałszywe „służby” na zwykłych autach | Filmy: klatki ze służbami / z lightbarem | ms na klatkę |
|---|---|---|---|---|---|---|
| `yolo26n-512px-40ep` (Szymon, 4 klasy) | 512 | 0,994 / 0,97 / 0,99 | **0,675** / 0,91 / **0,42** | 27/200 (14%) | 60% / 20% | 62 |
| `yolo26n-320px-20ep` (Szymon, gałąź `model-320px-20ep`) | 320 | 0,999 / 0,96 / 0,99 | 0,610 / 0,90 / 0,27 | 35/200 (18%) | 61% / 9% | **30** |
| `pojazdy-legion-n640-20261201` (5 klas, z klasą `zwykly`) | 640 | 0,998 / 0,95 / 1,00 | nie dotyczy | **20/200 (10%)** | 65% / nie dotyczy | 77 |
| `lightbar-legion-n640-20261201` (świeci / nie świeci) | 640 | nie dotyczy | **0,737** / 0,97 / 0,22 | nie dotyczy | nie dotyczy / 13% | 86 |

## Wnioski

- Wszystkie modele prawie bezbłędnie znajdują pojazd służb na zdjęciach testowych. Różnią się na zwykłych autach: model z Legiona, uczony z klasą `zwykly`, myli się najrzadziej (10%).
- Lightbar jest najsłabszy we wszystkich modelach. Najlepsze AP50 ma model z Legiona, najwięcej belek przy progu 0,5 łapie 512px/40ep (42%).
- 512px/40ep jest najlepszym pojedynczym modelem: jedno przejście na klatkę zamiast dwóch modeli z Legiona.
- Typowe fałszywe alarmy: zwykłe auta jako „policja” (pewność 0,6–0,7), żółta taksówka jako „pogotowie”, ramka „straż” na pół kadru pustej drogi. Przykłady dla 320px: `porownanie/falszywe-zwykle-szymon-320.jpg`.
- Paczka treningowa modeli Szymona nie miała zdjęć bez pojazdu służb (każda etykieta ma ramkę). Dodanie zdjęć `zwykly` jako tła powinno zmniejszyć fałszywe alarmy.
- Modele Szymona mają klasę 3 = `lightbar`, a `app/decision.py` w gałęzi `min-31` traktuje klasy 0–3 jako służby i 4 jako zwykły. Model z Legiona `pojazdy` ma dokładnie ten układ.

![Najpewniejsza klatka z każdego filmu, model 320px](porownanie/filmy-szymon-320.jpg)

![Fałszywe wykrycia na zwykłych autach, model 320px, próg 0,5](porownanie/falszywe-zwykle-szymon-320.jpg)

## Pliki

| Plik | Skąd |
|---|---|
| `pojazdy-legion-n640-20261201.pt` + `_openvino_model/` | trening na Legionie (RTX 2060), `/srv/filmy/modele/` |
| `lightbar-legion-n640-20261201.pt` + `_openvino_model/` | jw. |

Uruchomienie porównania:

```
uv run python scripts/porownaj_modele.py <dataset z images/test> <katalog zwykłych zdjęć> <katalog z .mp4>
```
