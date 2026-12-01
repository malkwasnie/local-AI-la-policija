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

Polecenia programu dostają katalogi z `/srv/widoki`. To dowiązania do `/srv/dane`, więc
kopiuj z `-L`, żeby `rsync` skopiował zdjęcia, a nie same linki.

```bash
rsync -avL miniony@miniony-dane.local:/srv/widoki/ widoki/
uv run python -m app.pojazdy ucz widoki/klasy/trenowanie/               # uczenie tylko na 70%
uv run python -m app.pojazdy testuj widoki/klasy/testowanie/            # pomiar tylko na 30%
uv run python -m app.pojazdy testuj-swiatla widoki/swiatla/testowanie/
```

Nie uruchamiaj `testuj` na całym `/srv/dane`: program wziąłby `wlaczone/` i `wylaczone/`
za osobne klasy i pomieszał zdjęcia treningowe z testowymi.

Bez `rsync` (np. Windows): `scp -r miniony@10.224.205.40:/srv/widoki .`

## Układ folderów na dysku

```
/srv/dane/
  policja/  straz_pozarna/  pogotowie/  inne_sluzby/  zwykly/   # klasa pojazdu
    trenowanie(70)/      # ok. 70% zdjęć danej klasy: do uczenia
    testowanie(30)/      # ok. 30%: tylko do pomiaru, nigdy do uczenia
  wlaczone/  wylaczone/  # te same zdjęcia pojazdów służb wg sygnałów świetlnych (twarde dowiązania)
  classes.txt            # klasy ramek YOLO
  katalog.csv            # wiersz na zdjęcie: plik, klasa, światła, podział, zbiór, grupa, oryginał, licencja
/srv/widoki/             # dowiązania do poleceń programu, nie wrzucaj tam plików
  klasy/{trenowanie,testowanie}/<klasa>
  swiatla/{trenowanie,testowanie}/{wlaczone,wylaczone}
/srv/dane-zewnetrzne/    # oryginalne pobrania i skrypt ujednolic.py
/srv/filmy/filmy_flat/   # nagrania mp4
```

Obok każdego zdjęcia leży plik `.txt` z ramkami YOLO. Klasy w `classes.txt`:

| Nr | Klasa |
|---|---|
| 0 | policja |
| 1 | straz_pozarna |
| 2 | pogotowie |
| 3 | inne_sluzby |
| 4 | zwykly |
| 5 | swiatla_wlaczone (ramka lightbara) |
| 6 | swiatla_wylaczone (ramka lightbara) |

- Plików `pa_*` i `rf_*` nie zmieniaj ręcznie: odtwarza je `/srv/dane-zewnetrzne/ujednolic.py`.
  Poprawki zgłaszaj w wizualizatorze albo w Linear MIN-12.
- Nowe zdjęcia wrzucaj do `<klasa>/trenowanie(70)/` albo `<klasa>/testowanie(30)/`, nie bezpośrednio do `<klasa>/`.
- Zdjęcia z jednego filmu albo jednej sesji zdjęciowej trzymaj w tej samej części. Inaczej test jest zawyżony.
- Nowy zbiór trafia na dysk dopiero po przeglądzie próbek z ramkami (Jędrzej).
- Zdjęć nie commitujemy: `dane/` i `widoki/` są w `.gitignore`.

## Wizualizator

Przeglądarka zdjęć z ramkami i poprawkami: http://miniony-dane.local:8769
(klawisz B: rysowanie ramki lightbara).

## Gdy nie działa

- **Nie widać serwera:** sprawdź, czy jesteś w tej samej sieci Wi-Fi, i spróbuj adresu IP zamiast nazwy.
- **Złe hasło:** użytkownik to `miniony` (nie `intel`), hasło `i5QDWEWu54YXCs`.
- **Brak zapisu:** zaloguj się jako `miniony`, nie jako gość.
- Dalej nie działa: napisz w MIN-23.
