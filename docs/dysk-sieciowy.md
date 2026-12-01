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
uv run python -m app.pojazdy testuj dane/
uv run python -m app.pojazdy testuj-swiatla dane/
```

Bez `rsync` (np. Windows): `scp -r miniony@10.224.205.40:/srv/dane .`

## Układ folderów na dysku

```
dane/
  policja/  straz_pozarna/  pogotowie/  inne_sluzby/  zwykly/   # klasa pojazdu
  wlaczone/  wylaczone/                                          # kopie: sygnały świetlne
  zrodla.csv                                                     # plik, źródło (link), licencja
```

- Nazwy plików: `policja_001.jpg`, `straz_001.jpg`, `pogotowie_001.jpg`, `inne_001.jpg`, `zwykly_001.jpg`.
- Każde zdjęcie pojazdu służb trafia do folderu klasy **i** jako kopia do `wlaczone/` albo `wylaczone/`.
- Źródło każdego zdjęcia zapisz w `dane/zrodla.csv`.
- Folder `dane/` jest w `.gitignore`: zdjęć nie commitujemy.

## Gdy nie działa

- **Nie widać serwera:** sprawdź, czy jesteś w tej samej sieci Wi-Fi, i spróbuj adresu IP zamiast nazwy.
- **Złe hasło:** użytkownik to `miniony` (nie `intel`), hasło `i5QDWEWu54YXCs`.
- **Brak zapisu:** zaloguj się jako `miniony`, nie jako gość.
- Dalej nie działa: napisz w MIN-23.
