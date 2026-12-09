# Bielik-One: kontrola przed pełnym przebiegiem

Model: społecznościowy `jglowa/Bielik-One-4B-r1-GGUF:Q4_K_M`, blob SHA-256 `c3e008096b7451b4f45f51e0736cf90e9aeac449a50c4c45ed9394de17b62ac6`. Lokalny backend: llama.cpp b12894; jeden wątek żądań, kontekst 4096, read_twice. Wyniki nie są weryfikacją bitową całego modelu względem oficjalnego BF16/vLLM.

Sprawdzenia wykonane 2026-12-02:

- Oficjalny kod `bielik_one/prompting/letter.py` i `inference.py`: format opcji, tekst systemowy, sposób powtórzenia i tokeny A–F są zgodne z przygotowanym wywołaniem. Oficjalna `conversion.json` mapuje 32–37 na 248320–248325. Logity są porównywane przez dodanie identycznego biasu do każdego z dozwolonych tokenów i zachłanny wybór; kalibracja temperaturą nie zmienia zwycięzcy.
- Oficjalny szablon i szablon llama.cpp wygenerowały identyczny tekst dla dwóch prób. Tokeny wygenerowane oficjalnym tokenizerem i llama.cpp były identyczne dla trzech pełnych pytań, w tym długiego.
- Wiersze wag tokenów A–F z oryginalnego BF16 porównano z odpowiadającymi im zdekwantyzowanymi wierszami GGUF: podobieństwo cosinusowe 0,99982–0,99984, względny RMSE 1,78–1,89%. Sprawdzenie dotyczy głowicy, nie wszystkich wag.
- Oficjalny tokenizer użyty na wszystkich 18 821 promptach: maksimum 1434 tokeny, brak specjalnych ciągów znaków w treści pytań i odpowiedzi. Wszystkie mieszczą się w limicie 4096 tokenów.
- Próbny przebieg z pytaniami o 4, 5 i 6 odpowiedzi: 8/8 odpowiedzi poprawnie zapisanych jako dozwolone litery; powtórne uruchomienie poprawnie pominęło wykonane pozycje.
- Niezależna próbka 100 pytań, seed 2026: 64 poprawne, średnia 0,309 s/zapytanie, projekcja 1,62 godz. na cały zbiór bez czasu uruchomienia. Wyniki: `results/bielik-one-validation-n100.json`.
- `./scripts/queues/start-four-new.ps1 -DryRun` pokazuje wszystkie pięć przebiegów, bez rozpoczynania obliczeń.

Ograniczenia: nie uruchomiono oficjalnego modelu BF16 przez vLLM i nie porównano odpowiedzi na identycznych pytaniach; kwantyzacja, wersja llama.cpp i wybór ustawień mogą zmieniać odpowiedzi, zwłaszcza blisko granicy decyzji. Próba 100 pytań nie jest oceną końcową. Czas zależy od obciążenia komputera. Źródła: https://github.com/speakleash/bielik-one ; https://huggingface.co/speakleash/Bielik-One-4B-r1 ; https://huggingface.co/jglowa/Bielik-One-4B-r1-GGUF
