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

Próby pilotażowe z mniejszą liczbą pytań służyły przygotowaniu eksperymentów; nie są traktowane jako pełne wyniki. Tabela w README prezentuje jedną wybraną konfigurację na wiersz; CSV uwzględnia dodatkowo historyczne powtórzenie basal 4.5B.
