# Odtwarzanie eksperymentu

Repozytorium zawiera kod i [zagregowane raporty](../reports/README.md). Oryginalny zbiór, konfiguracje pobrane od twórców modeli, wagi i szczegółowe wyniki są potrzebne do ponownego uruchomienia benchmarku. Raporty wystarczają do ponownego renderowania filmu.

## Dane

Pobierz plik `llmzszl-test.jsonl` ze [zbioru LLMzSzŁ](https://huggingface.co/datasets/amu-cai/llmzszl-dataset/tree/main) do `data/llmzszl-test.jsonl`. Oczekiwany skrót SHA-256 to:

```text
d4d77f93cbee2c4022ccc2e1f04c248793e779d814d38ac77f00516a86ffd232
```

W PowerShellu sprawdzisz go poleceniem `Get-FileHash data/llmzszl-test.jsonl -Algorithm SHA256`. Karta zbioru nie wskazuje jednoznacznie licencji; pozyskanie i dalsze wykorzystanie danych podlega warunkom ich autorów.

## Środowisko oryginalnego eksperymentu

- Windows, Python 3.12; środowisko `.venv` zawiera `basal` 2.8.1 i jego zależności.
- Ollama: domyślna instancja na porcie 11434 dla oryginalnych Basali; druga na porcie 11435 z katalogiem modeli `H:\OllamaModels` dla Gemm i nowszych eksperymentów.
- llama.cpp b12894 z CUDA 12.4: `H:\VizIdeas-tools\llama-b12894\llama-server.exe` dla Gemmy z myśleniem i Bielika-One. Skrypty wskazują konkretne pliki wag w `H:\OllamaModels\blobs`.
- Lokalne konfiguracje: `local/configs/basal-config`, `basal-max-config`, `omni-preview-config` i `omni-max-config`. Zawierają konfigurację, tokenizer i kalibrację odpowiednich modeli pobrane z repozytoriów autorów. Nie są częścią tego repozytorium.

To zapis konkretnej konfiguracji, nie automatyczny instalator. Na innym komputerze trzeba dostosować lokalizacje plików oraz porty w skryptach i pobrać odpowiednie warianty modeli. Informacje o użytych wariantach zawiera [CSV](../reports/model-summary.csv), a identyfikatory modeli są w skryptach. Nie zmieniaj zapisanej konfiguracji w trakcie wznawiania: część skryptów odmówi połączenia wyników przy różnicy metadanych.

## Uruchamianie

Z katalogu głównego projektu:

```powershell
# Kontrola zależności i kolejności, bez uruchamiania modeli
./scripts/queues/start-four-new.ps1 -DryRun

# Kolejka pięciu modeli, tylko po przygotowaniu zależności
./scripts/queues/start-four-new.ps1

# Kontrole kodu podsumowania bez modelu ani GPU
python -m unittest discover -s tests
```

Kolejka pomija już zapisane odpowiedzi i zatrzymuje się przy błędzie; pełne wyniki trafiają do `results/`. Porty 18080 i 18081 muszą być dostępne w momencie uruchamiania odpowiednich modeli. Inne skrypty i ich argumenty opisuje [scripts/README.md](../scripts/README.md).

## Odtwarzanie raportów

Mając oryginalny zbiór i kompletne pliki `results/`, zweryfikuj opublikowane agregaty z katalogu głównego repozytorium.

```powershell
python remotion-video/tools/snapshot_benchmark.py --check
python remotion-video/tools/snapshot_clock.py --check
```

Pierwszy skrypt weryfikuje sumę SHA-256 zbioru, zgodność kluczy, kompletność i unikalność indeksów oraz zapisane czasy. Porównuje dane pomiarowe z `reports/benchmark.json` i zestawienie z `reports/model-summary.csv`. CSV wykorzystuje również gotowy [raport stałych progów](../reports/cascade-fixed-thresholds.json). Drugi skrypt sprawdza zagregowany przebieg po osi czasu. Uruchom skrypty w tej kolejności bez `--check`, aby zapisać zaktualizowane agregaty.
