# Skrypty benchmarku

Polecenia uruchamiaj z katalogu głównego repozytorium. Ścieżki modeli, narzędzi i porty odzwierciedlają oryginalne stanowisko. [Przygotowanie środowiska](../docs/REPRODUCIBILITY.md)

| Zadanie | Skrypty |
| --- | --- |
| Basal i Bielik przez Ollamę | `benchmark.py`, `four_model_benchmark.py` |
| Gemma, Qwen i pomiary z limitem myślenia | `gemma_benchmark.py`, `thinking_benchmark.py`, `qwen_benchmark.py`, `qwen_thinking_benchmark.py` |
| Lokalne modele decyzyjne | `decision_gguf_full.py`, `bielik_one_run.py`, `jevk5_benchmark.py`, `onejev_benchmark.py` |
| Basal i Omni w natywnym Q5 | `local_q5_queue.py`, `q5_prepare_full.py`, `q5_full_native.py` |
| Kontrole konfiguracji i działania | `ollama_gpu_retest.py`, `verify_basal_max_tokens.py`, `verify_bielik_one.py`, `flash_throughput.py` |
| Metody referencyjne INT8 i BF16 | `december_benchmark.py`, `basal3_pilot_server.py`, `bidirectional_reference.py` |
| Chmurowy punkt odniesienia | `luna_batch.py` |

Skrypty w [queues/](queues/) zapisują kolejność i parametry przebiegów. Przy uruchomieniu `./scripts/queues/start-decision-experiments.ps1 -Plan` lub `./scripts/queues/start-gpu-retests.ps1 -Plan` można sprawdzić kolejność bez ładowania modeli. [Audyt GPU](../docs/GPU_PLACEMENT_AUDIT.md) · [Kolejka Q5](../docs/LOCAL_Q5_QUEUE.md)

`flash_basal_cascade.py` odtwarza wcześniejsze eksperymenty ze stałym odsetkiem przekazywanych pytań. Film korzysta z raportu [stałych progów marginesu](../reports/cascade-fixed-thresholds.json). `summarize_results.py` zachowuje możliwość odtworzenia pierwotnego zestawienia 11 konfiguracji w lokalnym `results/historical-model-summary.csv`.
