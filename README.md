# LLM za szkolną ławą

Lokalny eksperyment porównujący modele językowe i decyzyjne na polskich pytaniach egzaminacyjnych ze zbioru [LLMzSzŁ](https://huggingface.co/datasets/amu-cai/llmzszl-dataset), przygotowanego przez Centrum Sztucznej Inteligencji UAM. Każdy model odpowiada na te same **18 821 pytań**; mierzymy zgodność z kluczem oraz czas odpowiedzi na jednym komputerze.

To zapis rzeczywistych eksperymentów na PC, a nie ranking oficjalnych wyników producentów. Modele korzystają z różnych silników, kwantyzacji i sposobów odpowiedzi. Wynik może zależeć od obciążenia komputera i szczegółów konfiguracji.

## Wyniki

| Konfiguracja | Poprawnych | Średni czas / pytanie | Czas łącznie |
|---|---:|---:|---:|
| basal 2.0 max 11B | 66,3% | 0,38 s | 2 godz. |
| basal-omni 1.0 max | 66,1% | 1,08 s | 5 godz. 39 min |
| Gemma 4 E4B, myślenie do 512 tokenów | 65,0% | 5,89 s | 30 godz. 49 min |
| Bielik 11B v3.2 | 64,0% | 1,56 s | 8 godz. 9 min |
| Gemma 4 12B, bez myślenia | 63,8% | 1,58 s | 8 godz. 16 min |
| basal 2.0 4.5B | 57,8% | 0,11 s | 36 min |
| basal-omni 2.0 mini preview, jednokierunkowy GGUF | 56,7% | 0,34 s | 1 godz. 47 min |
| Gemma 4 E4B, bez myślenia | 56,1% | 0,43 s | 2 godz. 16 min |
| Bielik-One 4B, społecznościowy GGUF | 55,7% | 0,17 s | 53 min |
| Bielik 4.5B v3.0 | 54,3% | 0,43 s | 2 godz. 15 min |

Tabela wykorzystuje pełne przebiegi. [Plik CSV](reports/model-summary.csv) zawiera dokładne wartości i dodatkowo pierwszy, historyczny przebieg basal 4.5B z innym sposobem prezentacji opcji. Czas łącznie to suma czasów żądań po rozgrzaniu, bez ładowania modeli.

**Ważne dla interpretacji:** wersja GGUF basal-omni 2.0 mini preview działa jednokierunkowo; [autor zaznacza](https://huggingface.co/Remek/basal-omni-2.0-mini-preview-GGUF), że jej wyniki różnią się od oryginalnego trybu dwukierunkowego. Bielik-One używa społecznościowej konwersji GGUF i odczytu tokenów decyzyjnych; nie porównaliśmy jej odpowiedzi z oficjalnym BF16/vLLM. Szczegóły: [metoda](docs/METHODOLOGY.md) i [weryfikacja Bielika-One](docs/BIELIK_ONE_VALIDATION.md).

## Struktura

Pierwsze dwa animowane kierunki prezentacji wyników są w [visualizations/](visualizations/README.md). [Wspólny podgląd](visualizations/preview.html) pozwala odtworzyć oba filmy obok siebie; dostępne są też MP4, GIF i plansze PNG.

```text
README.md                    opis projektu i wyniki
reports/model-summary.csv    wyniki zagregowane, bez pytań
docs/                        metoda, odtwarzanie i notatki techniczne
scripts/                     benchmarki, pilotaże i skrypty analityczne
visualizations/              animacje MP4, podglądy GIF i źródło renderowania
start-four-new.ps1           dotychczasowe wejście do kolejki pięciu modeli
data/                        lokalny zbiór, poza repozytorium
results/                     lokalne wyniki szczegółowe, poza repozytorium
local/configs/               lokalne konfiguracje modeli, poza repozytorium
```

## Odtwarzanie i ponowne uruchomienie

Pełny opis danych, środowiska, konfiguracji modeli i ograniczeń jest w [instrukcji odtwarzania](docs/REPRODUCIBILITY.md). Przygotowanie wymaga m.in. Windows, Python 3.12, Ollamy, lokalnych wag i konfiguracji; część skryptów zawiera ścieżki specyficzne dla stanowiska autora.

Na oryginalnym komputerze kontrola przygotowanej kolejki działa bez rozpoczynania obliczeń:

```powershell
.\start-four-new.ps1 -DryRun
```

Pełną kolejkę można uruchomić przez `.\start-four-new.ps1`; skrypty pomijają zapisane odpowiedzi i sprawdzają metadane. Przebiegi uruchamiaj kolejno. Wznowienie korzysta z istniejących danych w `results/` i wymaga tej samej konfiguracji.

Po umieszczeniu lokalnych danych i kompletnych wyników w odpowiednich katalogach tabelę można odtworzyć:

```powershell
python scripts/summarize_results.py
```

Skrypt kontroluje sumę SHA-256 zbioru, kompletność i unikalność indeksów oraz poprawność zapisanego klucza przed zapisaniem CSV. Nie wymaga bibliotek zewnętrznych. Pilotaże i archiwalne przebiegi są opisane w [katalogu skryptów](scripts/README.md).

## Dane i udostępnianie

Repozytorium zawiera kod, dokumentację i zagregowane wyniki. Zbiór, lokalne wagi, konfiguracje, logi i odpowiedzi pojedynczych modeli nie są przeznaczone do commitowania. [Karta LLMzSzŁ](https://huggingface.co/datasets/amu-cai/llmzszl-dataset) nie wskazuje jednoznacznie licencji; warunki dalszego rozpowszechniania danych należy ustalić ze źródłem. Dla kodu projektu nie wybrano jeszcze licencji.
