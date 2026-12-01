# Wspólny dysk zespołu (laptop „intel”)

Zdjęcia i filmy do projektu trzymamy na laptopie z Ubuntu w sieci hackathonu, nie w repo.

| Co | Wartość |
|---|---|
| Adres | `miniony-dane.local` (zapasowo IP `10.224.205.40`) |
| Użytkownik | `miniony` |
| Hasło | `i5QDWEWu54YXCs` (to samo do Samby i SSH) |
| Udział `dane` | zdjęcia, układ jak niżej |
| Udział `filmy` | oryginały filmów |

Trzeba być w tej samej sieci Wi-Fi co laptop. Adres IP może się zmienić (DHCP), nazwa
`miniony-dane.local` zostaje. Jeśli nazwa nie działa, sprawdź aktualne IP w Linear MIN-23.

## Mac

1. Finder → menu **Idź** → **Połącz z serwerem…** (albo ⌘K).
2. Wpisz `smb://miniony-dane.local/dane` i kliknij **Połącz**.
3. Wybierz **Zarejestrowany użytkownik**: nazwa `miniony`, hasło `i5QDWEWu54YXCs`.
   Zaznacz „Zapamiętaj hasło w pęku kluczy”, żeby nie wpisywać go ponownie.
4. Dysk pojawi się w Finderze w sekcji **Lokalizacje** i w `/Volumes/dane`.

Filmy: to samo z `smb://miniony-dane.local/filmy`.

## Windows

1. Eksplorator plików → pasek adresu → wpisz `\\10.224.205.40\dane` i Enter.
   (`\\miniony-dane.local\dane` też może działać, IP działa zawsze.)
2. Nazwa użytkownika `miniony`, hasło `i5QDWEWu54YXCs`, zaznacz „Zapamiętaj moje poświadczenia”.
   Jeśli Windows dopisuje domenę i odrzuca logowanie, wpisz `MINIONY-DANE\miniony`.
3. Na stałe: prawy przycisk na **Ten komputer** → **Mapuj dysk sieciowy…** →
   folder `\\10.224.205.40\dane`, zaznacz „Połącz ponownie przy logowaniu”.

## Linux

- Menedżer plików (Pliki/Nautilus): **Inne położenia** → „Połącz z serwerem”:
  `smb://miniony-dane.local/dane`, użytkownik `miniony`.
- Albo z terminala:
  ```bash
  sudo mkdir -p /mnt/dane
  sudo mount -t cifs //miniony-dane.local/dane /mnt/dane \
    -o username=miniony,uid=$(id -u),gid=$(id -g)
  ```

## Kopia lokalna do testów (wszystkie systemy z `ssh`)

```bash
rsync -av miniony@miniony-dane.local:/srv/dane/ dane/
uv run python -m app.pojazdy ucz dane/_trening/            # uczenie tylko na części treningowej
uv run python -m app.pojazdy testuj dane/_test/            # pomiar tylko na części testowej
uv run python -m app.pojazdy testuj-swiatla dane/_swiatla/
```

Nie uruchamiaj `testuj dane/`: program wziąłby wtedy `polskie/`, `wlaczone/` i `_test/`
za osobne klasy i pomieszał zdjęcia treningowe z testowymi.

Bez `rsync` (np. Windows): `scp -r miniony@10.224.205.40:/srv/dane .`

## Układ folderów na dysku

```
dane/
  policja/  straz_pozarna/  pogotowie/  inne_sluzby/  zwykly/   # klasa pojazdu
    trenowanie(70)/      # ok. 70% zdjęć danej klasy: do uczenia
    testowanie(30)/      # ok. 30%: tylko do pomiaru, nigdy do uczenia
  wlaczone/  wylaczone/  # kopie zdjęć pojazdów służb wg sygnałów świetlnych
  polskie/pa_project-2-yolov8/   # dataset YOLO od Szymona (Roboflow, CC BY 4.0)
  zrodla.csv             # plik, źródło (link), licencja
  _trening/  _test/  _swiatla/   # widoki (linki) do poleceń programu, nie wrzucaj tam plików
filmy/
  filmy_flat/            # nagrania mp4
```

- Zdjęcia wrzucaj do `<klasa>/trenowanie(70)/` albo `<klasa>/testowanie(30)/`, nie bezpośrednio do `<klasa>/`.
- Zdjęcia z jednego filmu albo jednej sesji zdjęciowej trzymaj w tej samej części. Inaczej test jest zawyżony.
- Każde zdjęcie pojazdu służb trafia też jako kopia do `wlaczone/` albo `wylaczone/`.
- Nazwy plików: `policja_001.jpg`, `straz_001.jpg`, `pogotowie_001.jpg`, `inne_001.jpg`, `zwykly_001.jpg`.
- Źródło każdego zdjęcia zapisz w `dane/zrodla.csv`.
- `_trening/<klasa>` prowadzi do `<klasa>/trenowanie(70)`, `_test/<klasa>` do `<klasa>/testowanie(30)`,
  `_swiatla/` do `wlaczone/` i `wylaczone/`. Linki są względne, więc działają też po `rsync -a`.
- Folder `dane/` jest w `.gitignore`: zdjęć nie commitujemy.

## Gdy nie działa

- **Nie widać serwera:** sprawdź, czy jesteś w tej samej sieci Wi-Fi, i spróbuj adresu IP zamiast nazwy.
- **Złe hasło:** użytkownik to `miniony` (nie `intel`), hasło `i5QDWEWu54YXCs`.
- **Brak zapisu:** zaloguj się jako `miniony`, nie jako gość.
- Dalej nie działa: napisz w MIN-23.
