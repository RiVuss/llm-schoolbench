# Basal 3.0 mini: pilot dwukierunkowego INT8

Test techniczny z 3 grudnia 2026. Wynik nie jest pełnym benchmarkiem ani oceną oficjalnego BF16.

## Konfiguracja

- Oryginalny `Remek/basal-3.0-mini`, rewizja `a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d`; model 4.5B z metadanymi `two_way`.
- `basal-engine==3.0.3`, `torch==2.11.0+cu128`, `transformers==5.17.0`, `triton-windows==3.6.0.post26`.
- RTX 3070 8 GB, Windows; `--mode int8 --llama-graph on --quant-load cpu --template-prefix off --orders 1 --no-calibration --graph-memory-gb 0.5`.
- Kalibracja wyłączona: nie raportujemy skalibrowanej pewności dla INT8. Brak generowania tekstu; odpowiedzi przez API decyzji.
- Środowisko, wagi i cache są na H:. Dotychczasowego środowiska `.venv` nie zmieniono.

## Zmniejszona siatka rozgrzewania

Domyślny serwer przygotowywał wiele zbędnych dla pojedynczych pytań grafów. Pierwszą próbę przerwano w czasie inicjalizacji. Skrypt `scripts/basal3_pilot_server.py` ogranicza `GraphBackend.COMPACT_LENS` do pięciu oryginalnych rozmiarów 128/256/512/1024/2048 i `LLAMA_FLAT_READS` do 8. Powstało pięć grafów CUDA; start tej próby trwał 118 s, bez pobierania i instalacji.

To zmiana profilu uruchomienia, nie wag ani mechanizmu uwagi. Nie sprawdzono zgodności odpowiedzi bit po bicie z domyślną siatką ani z BF16. Ograniczony profil jest przeznaczony do pojedynczych krótkich pytań, nie do ogólnego serwowania długich dokumentów i wielu pytań naraz. W sprawdzonych przypadkach najdłuższy prompt miał 537 tokenów.

## Wyniki techniczne

- Próbka 30 pytań, seed 42: 23/30 poprawnych, wszystkie odpowiedzi prawidłowe formatowo. Ponowienie tej samej próbki: identyczne odpowiedzi 30/30.
- Dodatkowe 9 przypadków obejmowało najdłuższe pytania oraz wszystkie zadania z pięcioma i sześcioma opcjami; API odpowiedziało na każde.
- Niezależna próbka 100 pytań, seed 2026: 58/100 poprawnych, średni czas 0,158 s, mediana 0,133 s.
- Proste przeskalowanie ostatniej średniej na 18 821 zadań daje około 50 minut, bez pierwszego ładowania i rozgrzewania. To prognoza, nie zmierzony pełny czas.
- Starszy basal 2.0 4.5B na tych samych 100 pozycjach miał 60 poprawnych odpowiedzi. Pilot nie potwierdza przewagi jakościowej trójki; potrzebny pełny przebieg.
- Końcowy pomiar Windows dla procesu: około 6,645 GiB pamięci dedykowanej i 0,635 GiB współdzielonej GPU. Nie należy z tych liczników wyprowadzać procentowego podziału obliczeń GPU/CPU. Podczas próby całkowita zajętość karty, wraz z pulpitem i innymi procesami, sięgała około 7,8 GiB.

Szczegóły lokalne: `results/basal-3.0-mini-int8-two-way-pilot-n30-seed42/` zawiera odpowiedzi, powtórzenie, walidację 100 pytań, przypadki brzegowe, capabilities, ustawienia i liczniki pamięci. Wyniki nie zostały dodane do pełnego rankingu.

## Odtworzenie startu na stanowisku autora

Ustaw `HF_HOME`, `TRITON_CACHE_DIR` i `TORCHINDUCTOR_CACHE_DIR` na dysk H:, a `CC` na `H:\VizIdeas-tools\basal-3.0.3-env\Lib\site-packages\triton\runtime\tcc\tcc.exe`. Następnie:

```powershell
& H:\VizIdeas-tools\basal-3.0.3-env\Scripts\python.exe -u scripts/basal3_pilot_server.py --model H:\HuggingFace\hub\models--Remek--basal-3.0-mini\snapshots\a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d --mode int8 --llama-graph on --quant-load cpu --template-prefix off --orders 1 --no-calibration --graph-memory-gb 0.5 --port 18082
```

Serwer działa do zatrzymania. Do pilota wysyłano sekwencyjne pytania `choice`, ukrywając klucze opcji, z instrukcją wyboru jednej poprawnej odpowiedzi. Samo uruchomienie powyższej komendy nie wykonuje pełnego benchmarku.

## Które starsze wyniki warto powtórzyć

Priorytetem jest basal-omni 2.0 mini preview, testowany wcześniej przez jednokierunkowy GGUF mimo dwukierunkowego treningu. Ma inną architekturę i większe wymagania pamięciowe, więc działanie Basala 3.0 mini nie dowodzi jeszcze, że preview zmieści się w tym samym trybie. Pozostałe historyczne modele nie wymagają zmiany kierunku odczytu tylko dlatego, że nowszy Basal obsługuje dwukierunkowość.

Źródła: [model](https://huggingface.co/Remek/basal-3.0-mini), [silnik 3.0.3](https://github.com/rkinas/basal/releases/tag/v3.0.3).
