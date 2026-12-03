# Odtwarzanie eksperymentu

Repozytorium udostępnia kod, opis oraz zagregowany plik wyników. Oryginalny zbiór, konfiguracje pobrane od twórców modeli, wagi i szczegółowe wyniki pozostają lokalne. Dlatego nowa kopia repozytorium nie odtworzy wyników bez pozyskania tych plików lub ponownego wykonania przebiegów.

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
.\start-four-new.ps1 -DryRun

# Kolejka pięciu modeli, tylko po przygotowaniu zależności
.\start-four-new.ps1

# Samo wygenerowanie zestawienia z lokalnych pełnych wyników
python scripts/summarize_results.py

# Kontrole kodu podsumowania bez modelu ani GPU
python -m unittest discover -s tests
```

Kolejka pomija już zapisane odpowiedzi i zatrzymuje się przy błędzie; pełne wyniki trafiają do `results/`. Porty 18080 i 18081 muszą być dostępne w momencie uruchamiania odpowiednich modeli. Inne skrypty i ich argumenty opisuje [scripts/README.md](../scripts/README.md).

## Wyniki do weryfikacji

[model-summary.csv](../reports/model-summary.csv) jest agregatem wygenerowanym z lokalnych wyników, bez treści zadań. `scripts/summarize_results.py` wymaga danych oraz wszystkich 11 katalogów pełnych przebiegów wskazanych w kodzie; sprawdza integralność i nie generuje raportu na podstawie niepełnych wyników. Szczegółowe odpowiedzi i logi nie są rozprowadzane w repozytorium.
