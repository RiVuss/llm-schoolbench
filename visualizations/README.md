# Dwa kierunki animacji

**Aktualny kierunek po kolejnych poprawkach:** [04 · pełny wyścig dziesięciu konfiguracji i champion](04-full-race/README.md). [Podgląd wideo](preview.html). Poniższe dwa projekty zachowano jako wcześniejsze, odrzucone propozycje.

Pierwsze wersje do oceny wizualnej, przed publikacją. Białe tło, format 4:5, 1080 × 1350, 24 kl./s, 16 sekund. Każdy kierunek ma pełny MP4, lżejszy GIF i końcową planszę PNG. MP4 jest plikiem docelowym; GIF służy do szybkiego podglądu.

## 01 · Dobry wynik. W jakim czasie?

[Film MP4](01-ranking/video.mp4) · [Podgląd GIF](01-ranking/preview.gif) · [Plansza PNG](01-ranking/poster.png)

Pełny ranking dziesięciu konfiguracji. Najpierw odsłania skuteczność, później czas. Długości pasków skuteczności odnoszą się do 100%; paski czasu mają wspólną, liniową skalę od zera do najdłuższego przebiegu. Kolory oznaczają rodziny: fiolet — basal, niebieski — Gemma, zieleń — Bielik. Kolejność to ranking skuteczności, nie prędkości.

## 02 · Czy warto poczekać?

[Film MP4](02-thinking/video.mp4) · [Podgląd GIF](02-thinking/preview.gif) · [Plansza PNG](02-thinking/poster.png)

Porównanie Gemmy E4B bez myślenia i z budżetem 512 tokenów. Pokazuje oba wyniki końcowe, oba czasy oraz różnicę w punktach procentowych i stosunek średnich opóźnień. Tryby pracowały w różnych silnikach; film sygnalizuje, że nie jest to izolowany pomiar wpływu samego myślenia.

## Dane i odtwarzanie

Źródło: [`reports/model-summary.csv`](../reports/model-summary.csv), wygenerowany z kompletnych przebiegów na 18 821 pytaniach zbioru [LLMzSzŁ / UAM](https://huggingface.co/datasets/amu-cai/llmzszl-dataset). Odrzucony jest wyłącznie historyczny powtórny wariant basal 4.5B z widocznymi kluczami; pełny ranking obejmuje pozostałe dziesięć konfiguracji. Procenty obliczane są z dokładnych wartości, a nie z wcześniej zaokrąglonych etykiet. Animacja odsłania wyniki końcowe; nie odtwarza rzeczywistego postępu egzaminu.

```powershell
python visualizations/render.py --stills-only
python visualizations/render.py
```

Wymagane: Pillow, ffmpeg w PATH i fonty Segoe UI z Windows. Czcionki nie są dołączone do repozytorium. Renderowanie nie uruchamia modeli i nie modyfikuje wyników eksperymentów. [Metoda pomiaru](../docs/METHODOLOGY.md).

## Przegląd i iteracje

- Pierwsza kompozycja: sprawdzenie pełnych plansz i hierarchii liczb. Kopie podglądów w `review/`.
- Druga kompozycja: dodanie wspólnej skali czasu oraz etapowe odsłanianie opóźnień. Sprawdzenie sześciu klatek scenariusza dla każdego filmu.
- Kontrola eksportu: format, czas trwania, liczba klatek i klatki pobrane z rzeczywistego MP4.

Najważniejsze ograniczenia są widoczne na planszach: eksperymentalny jednokierunkowy GGUF basal-omni preview, społecznościowy GGUF Bielika-One oraz różne silniki i obciążenie komputera. To porównanie lokalnych konfiguracji.
