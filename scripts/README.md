# Skrypty

Polecenia uruchamiaj z katalogu głównego repozytorium. Część skryptów wymaga lokalnych plików, portów i modeli opisanych w [instrukcji odtwarzania](../docs/REPRODUCIBILITY.md).

| Skrypt | Przeznaczenie |
|---|---|
| `summarize_results.py` | Walidacja wszystkich pełnych przebiegów i eksport agregatu CSV. |
| `benchmark.py` | Basal 2.0 4.5B i 11B; zapis ze wznowieniem. |
| `gemma_benchmark.py` | Gemma przez Ollamę; zapis ze wznowieniem. |
| `thinking_benchmark.py` | Gemma przez llama.cpp z osobnym limitem myślenia. |
| `four_model_pilot.py` | Cztery Basale i Bieliki; losowa próbka lub pełny zbiór (`--sample 0`). |
| `bielik_one_run.py` | Pełny przebieg Bielika-One przez llama.cpp; `--smoke` sprawdza niewielką próbkę. |
| `start-night.ps1`, `start-gemma-512.ps1`, `start-gemma-budget-pilot.ps1` | Historyczne kolejki dla oryginalnego stanowiska. |
| `pilot.py`, `bielik_reasoning_pilot.py`, `bielik_one_pilot.py` | Wczesne próby techniczne, nie pełny benchmark. |
| `summarize_budget_pilot.py`, `summarize_four_model_pilot.py` | Podsumowania wcześniejszych prób. |
| `verify_bielik_one.py` | Historyczna weryfikacja; zależy od plików pomocniczych w lokalnym `results/`. |

Główne skrypty obsługują `--help`. Nie wszystkie stare próby są przenośne; niektóre korzystają z lokalnych ścieżek do dysku H: lub wymagają uruchomionego serwera.
