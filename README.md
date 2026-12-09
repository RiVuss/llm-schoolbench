# LLM za szkolną ławą

Jakie modele mogę uruchomić na własnym komputerze i kiedy warto sięgnąć po większy model? Porównałem **30 lokalnych konfiguracji** na **18 821 polskich pytaniach egzaminacyjnych** ze zbioru LLMzSzŁ, przygotowanego przez Centrum Sztucznej Inteligencji UAM. Wszystkie lokalne przebiegi wykonałem na jednym komputerze z **RTX 3070 i 8 GB VRAM**. [Zbiór LLMzSzŁ](https://huggingface.co/datasets/amu-cai/llmzszl-dataset)

[Obejrzyj film (40 s)](remotion-video/deliverables/fast-first-cutoff-labels.mp4) · [Pobierz plansze](remotion-video/README.md#keyframes) · [Pobierz pełne wyniki CSV](reports/model-summary.csv)

## Najważniejsze wyniki

| Konfiguracja | Poprawne odpowiedzi | Średni czas na pytanie | Pytania przekazane do Basala |
| --- | ---: | ---: | ---: |
| d3-flash · 33/33 warstw na GPU | 69,0% | 69 ms | — |
| Basal 3.0 Max · 39/51 warstw na GPU | 69,9% | 272 ms | — |
| Flash → Basal · próg 20 pkt proc. | 71,6% | ≈140 ms | 26,2% |
| Flash → Basal · próg 50 pkt proc. | 72,3% | ≈196 ms | 46,8% |
| GPT-6 Luna · Batch API, bez myślenia | 79,9% | — | — |

- **Wybór modelu zmienia koszt odpowiedzi.** d3-flash uzyskał wynik o 0,9 pkt proc. niższy od najlepszego samodzielnego przebiegu, Basala 3.0 Max, przy około czterokrotnie krótszym średnim czasie odpowiedzi.
- **Większy model może rozstrzygać trudniejsze przypadki.** Gdy dwie najlepsze odpowiedzi Flasha dzieliło mniej niż 20 pkt proc., kaskada wybierała odpowiedź Basala. W odtworzeniu zapisanych odpowiedzi poprawiło to wynik Basala o 1,7 pkt proc. przy około połowie jego średniego czasu odpowiedzi.
- **Próg pozwala regulować koszt kaskady.** Podniesienie go do 50 pkt proc. zwiększyło trafność do 72,3% i średni czas do około 196 ms.

Czasy lokalne obejmują odpowiedzi po rozgrzaniu modelu. Czasy kaskady są szacunkami z odtworzenia zapisanych odpowiedzi i pomijają ładowanie oraz przełączanie modeli. Progi wybrano po analizie wyników. Luna jest chmurowym punktem odniesienia dla trafności. [Metoda i ograniczenia](docs/METHODOLOGY.md)

## Dane i odtwarzanie

- [Wyniki i formaty danych](reports/README.md) zawierają zestawienie, wyniki kaskad i zagregowaną oś czasu filmu.
- [Instrukcja odtwarzania](docs/REPRODUCIBILITY.md) opisuje zależności, dane wejściowe i polecenia weryfikacji.
- [Skrypty benchmarku](scripts/README.md) opisują uruchamianie modeli i kolejki dla oryginalnego stanowiska.
- [Źródło i render filmu](remotion-video/README.md) korzystają z gotowych raportów. Do renderowania nie potrzeba wag, danych egzaminacyjnych ani GPU do inferencji.

Repozytorium udostępnia agregaty wyników oraz kod. Lokalne dane wejściowe, wagi, konfiguracje, logi i odpowiedzi na poszczególne pytania są przechowywane oddzielnie. Warunki wykorzystania zbioru należy sprawdzić u jego autorów. [Karta zbioru](https://huggingface.co/datasets/amu-cai/llmzszl-dataset)
