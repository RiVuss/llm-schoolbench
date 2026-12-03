# Plan przebiegów lokalnych

> Dokument historyczny: opisuje plan sprzed wykonania przebiegów. Aktualne wyniki, strukturę i polecenia znajdziesz w [README](../README.md) oraz [instrukcji odtwarzania](REPRODUCIBILITY.md). Ścieżki do skryptów poniżej po reorganizacji nie są już aktualne.

Wszystkie przebiegi korzystają z tych samych pytań LLMzSzŁ i oryginalnego klucza. Modele działają kolejno, nie równolegle. Wyniki zapisujemy osobno dla każdego modelu i trybu; czas obejmuje lokalną obsługę zapytania, a nie pierwsze ładowanie modelu. Metadane muszą określać model, kwantyzację, runtime, ustawienia generacji, sprzęt i podział CPU/GPU.

| Kolejność | Przebieg | Zakres | Status |
|---|---|---|---|
| 1 | basal 11B Q5, poprawione oznaczenia | 18 821 pytań | gotowy do uruchomienia |
| 2 | basal 4.5B Q5, poprawione oznaczenia | 18 821 pytań | gotowy do uruchomienia |
| 3 | Gemma 4 E4B Q4, bez myślenia | 18 821 pytań | gotowy; próba techniczna wykonana |
| 4 | Gemma 4 12B Q4, bez myślenia | 18 821 pytań | gotowy; próba techniczna wykonana |
| 5 | Gemma 4 E4B, z budżetem myślenia | najpierw próbka | wymaga llama.cpp i próby budżetu |
| 6 | Gemma 4 12B, z budżetem myślenia | ta sama próbka | wymaga llama.cpp i próby budżetu |

Nie zakładamy, że całość zmieści się w dostępnym czasie. Po próbce trybu myślenia oszacujemy czas pełnego przebiegu. Limit generacji Ollamy `num_predict` obejmuje także odpowiedź i nie jest osobnym budżetem myślenia; przypadki bez prawidłowej odpowiedzi zapisujemy i raportujemy osobno. `llama.cpp --reasoning-budget` jest kandydatem do wymuszenia osobnego limitu, ale wymaga sprawdzenia na obu modelach przed pełnym testem. Nie porównujemy bez zastrzeżeń opóźnień z różnych runtime'ów.

## Uruchomienie gotowych przebiegów basal

```powershell
python benchmark.py --variant basal-11b --hide-keys --output results/basal-11b-choice-v2
python benchmark.py --variant basal-4.5b --hide-keys --output results/basal-4.5b-choice-v2
```

Polecenia wznawiają wcześniej zapisane wyniki. Nie uruchamiaj ich jednocześnie. `--hide-keys` usuwa powtórzenie nazw opcji przy generowaniu promptu basal-serve, zachowując możliwość mapowania odpowiedzi na A/B/C/D. Pierwszy przebieg 4.5B pozostaje w osobnym katalogu.

## Sekwencja czterech przebiegów bez myślenia

`powershell -ExecutionPolicy Bypass -File .\start-night.ps1` uruchamia cztery powyższe przebiegi kolejno i zatrzymuje się przy błędzie. Wymaga działającej Ollamy na porcie 11434 z modelami basal oraz osobnej instancji na 11435 z modelami Gemma z katalogu `H:\OllamaModels`. Restart komputera nie uruchamia tej osobnej instancji automatycznie. Przed nocnym przebiegiem trzeba zapewnić, by komputer nie przeszedł w stan uśpienia. Wersje z budżetem myślenia nie są częścią tego skryptu.

Gemma dostaje instrukcję odpowiedzi jedną literą i wymuszony schemat JSON `{"answer": "A"}`; temperatura wynosi 0, limit całej odpowiedzi 64 tokeny, myślenie wyłączone. Zapisujemy ucięte i niepoprawne odpowiedzi jako osobny status. Bez schematu Gemma 12B zaczynała długie wyjaśnienia mimo instrukcji, a ze schematem odpowiedziała poprawnie pod względem formatu w 3 z 3 prób. Krótka próba E4B z myśleniem i limitem 256 tokenów ogółem nie zwróciła odpowiedzi w 2 z 2 pytań, co pokazuje potrzebę osobnego budżetu.
