# Metoda i interpretacja

## Dane i zadanie

Używamy całego splitu `test` zbioru [LLMzSzŁ](https://huggingface.co/datasets/amu-cai/llmzszl-dataset): 18 821 zadań, w oryginalnej kolejności, bez filtrowania. Jeden przykład zawiera pytanie, 4–6 opcji i indeks poprawnej odpowiedzi. Każde pytanie wysyłamy osobno. Miarą jest liczba odpowiedzi zgodnych z kluczem podzielona przez liczbę wszystkich zadań; błędna lub brakująca odpowiedź nie jest poprawna.

Wersja pliku użyta w eksperymencie ma SHA-256 `d4d77f93cbee2c4022ccc2e1f04c248793e779d814d38ac77f00516a86ffd232`. Wszystkie kompletne przebiegi w tabeli mają zapisany ten sam skrót, a skrypt podsumowujący sprawdza wszystkie indeksy i klucze z lokalnym plikiem danych. Zbiór jest publiczny; nie wykluczamy, że część jego pytań występowała w danych treningowych modeli.

## Konfiguracje

- **Basal:** modele decyzyjne, odpowiedź wybierana spośród opcji przez `basal-serve` i Ollamę. W głównym porównaniu klucze opcji są ukryte. Pierwszy historyczny przebieg basal 4.5B z widocznymi kluczami zachowano oddzielnie.
- **Gemma i Bielik Instruct:** generowana odpowiedź ograniczona schematem JSON. Gemmy bez myślenia i Bieliki używają Ollamy; Gemma E4B z limitem myślenia używa llama.cpp b12894, z budżetem 512 tokenów i limitem 768 tokenów całego wyjścia. Limit nie oznacza, że model zawsze wykorzysta wszystkie 512 tokenów.
- **Bielik-One:** społecznościowy GGUF Q4_K_M, llama.cpp i odczyt specjalnych tokenów decyzji. Ograniczenia i testy zgodności opisano w [osobnym dokumencie](BIELIK_ONE_VALIDATION.md).
- **basal-omni 2.0 mini preview:** eksperymentalny jednokierunkowy GGUF Q6_K. Według [karty portu](https://huggingface.co/Remek/basal-omni-2.0-mini-preview-GGUF) wynik może różnić się od oryginalnego modelu z dwukierunkowym odczytem; nie należy przypisywać mu wyników oryginału.

## Pomiar czasu

Pytania są przetwarzane sekwencyjnie, a model jest rozgrzewany przed pomiarem. `seconds` to czas po stronie klienta obejmujący obsługę zapytania. Nie obejmuje pierwszego ładowania ani rozgrzewania. Czas łączny to suma wartości `seconds`, a średni czas to ta suma podzielona przez liczbę pytań. Nie jest to pomiar energii ani całkowitego czasu uruchomienia skryptu.

Stanowisko: Windows, NVIDIA RTX 3070 8 GB VRAM i około 32 GB RAM. Przydział GPU/RAM i obciążenie komputera różniły się pomiędzy przebiegami. Różne silniki, formaty odpowiedzi, poziomy kwantyzacji i sprzętowe proporcje GPU/CPU ograniczają porównywalność opóźnień. Wyniki opisują konkretne konfiguracje, a nie sam model w oderwaniu od środowiska.

Pełne wyniki w filmie obejmują 30 konfiguracji, które wybierają odpowiedź z jednego odczytu. Próby pilotażowe służyły przygotowaniu pomiarów. Trzy pełne przebiegi z głosowaniem są widoczne w danych technicznych. [Zestawienie i dane źródłowe filmu](../reports/README.md)

## Kaskada ze stałym progiem

Flash przekazuje pytanie do Basala, gdy różnica między dwoma najwyższymi przewidywanymi prawdopodobieństwami jest mniejsza niż ustalony próg. Przy progach 20 i 50 punktów procentowych Basal odpowiada na odpowiednio 26,2% oraz 46,8% pytań pełnego zbioru. Progi wybrano po przeglądzie wyników. Pokazana trafność pochodzi z odtworzenia zapisanych odpowiedzi, a czas to suma czasów żądań Flasha i czasów dekodowania Basala dla przekazanych pytań. Osobny przebieg GPT-6 Luna przez Batch API z wyłączonym myśleniem służy jako odniesienie dla trafności. [Raport kaskady](../reports/cascade-fixed-thresholds.json)

## Głosowanie Flasha i wcześniejszy wariant kaskady

Wariant d3-flash Q4 odczytuje pytanie w trzech kolejnościach. Zaczyna od oryginalnej, a dwie kolejne są różnymi rotacjami ustalonymi przez indeks pytania. Każdy odczyt zapisuje wybór i pełny rozkład prawdopodobieństw po przeliczeniu liter na oryginalne identyfikatory opcji. Wygrywa co najmniej dwa razy wybrana opcja. Przy braku większości zostaje odpowiedź z pierwszego odczytu.

Kaskada korzysta z pierwszego odczytu Flasha. Margines pewności to różnica między dwoma najwyższymi prawdopodobieństwami. Pytania o najmniejszym marginesie trafiają do Basala zgodnie z ustalonymi budżetami 10% i 25%. Remisy marginesu rozstrzyga indeks pytania. Reguła wyboru opiera się wyłącznie na predykcjach Flasha. W odtworzeniu offline dla wybranych pytań używamy zapisanych odpowiedzi Basal 3.0 Max Q5 z pełnego przebiegu na 39/51 warstwach GPU. Podany czas kaskady sumuje czas HTTP pierwszego odczytu Flasha i zmierzony czas dekodowania Basala dla wybranych pytań. Rzeczywiste przeładowanie modeli na jednej karcie stanowiłoby dodatkowy koszt.

`./scripts/queues/start-decision-experiments.ps1 -Plan` pokazuje kolejkę. `-Smoke` uruchamia sprawdzenie na 12 pytaniach. Pełny przebieg zapisuje nowe konfiguracje `d3-flash-q4-vote3-full`, `pplx-decider-flash-v13-q4-full` oraz `liquid-d1-2b-q4-full` w `results/`. Kaskada zapisuje zbiorcze metryki i wybór ścieżki dla każdego pytania w `results/flash-basal-cascade-full/`.

## Wariant Basala z trzema głosami i kontrole Flasha

Basal 3.0 Max Q5 wykorzystuje zapisany odczyt oryginalnego pytania oraz dwa nowe odczyty z tymi samymi rotacjami, których użył d3-flash. Backend, checkpoint i 39/51 warstw na GPU odpowiadają przebiegowi bazowemu. Głosy mapujemy na oryginalne litery i zachowujemy pierwszy wybór przy remisie. Plik wyników zapisuje czas wszystkich trzech odczytów oraz osobno czas dwóch nowych.

W kontroli d3-flash widzi wyłącznie oryginalne teksty opcji z pustą treścią pytania. Mierzymy też osobno przepustowość tego samego GGUF na 768 pytaniach przy 1, 2 i 4 równoległych zapytaniach. Dla każdej konfiguracji zapisujemy rzeczywisty przydział warstw, pytania na sekundę, medianę i p95 opóźnienia oraz zgodność wyborów z przebiegiem sekwencyjnym.

`./scripts/queues/start-schoolbench-followups.ps1 -Plan` pokazuje kolejkę, a `-Smoke` sprawdza etapy na próbkach.
