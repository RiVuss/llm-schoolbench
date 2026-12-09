# Fast first. Rethink the close calls.

[Download the final video](deliverables/fast-first-cutoff-labels.mp4) · 40 seconds · 1080 × 1350 · 60 fps

## Keyframes

Full-resolution PNGs from the final video, ready to share individually.

| Frame | Video time |
| --- | ---: |
| [Opening title](deliverables/keyframes/01-fast-first.png) | 0:02.67 |
| [Completed race](deliverables/keyframes/02-race-finish.png) | 0:15.42 |
| [Accuracy vs. speed and GPU layers](deliverables/keyframes/03-accuracy-vs-speed.png) | 0:20.83 |
| [Flash → Basal routing at both cutoffs](deliverables/keyframes/04-route-close-calls.png) | 0:28.92 |
| [Full local rankings and cloud reference](deliverables/keyframes/05-full-results.png) | 0:36.33 |

Run `python tools/export_keyframes.py` from this directory to extract the same frames from the final MP4.

## Edit and render

Use Node.js 22.12 or newer and FFmpeg on the path. Remotion downloads its managed browser on the first render. The [published reports](../reports/README.md) supply the data for the film.

```powershell
npm ci
npm run check
npm run studio
npm run preview
npm run render
```

In Studio, select **TheClockChangesTheWinner**. [ClockFilm.tsx](src/ClockFilm.tsx) defines the visual layout, [clock.ts](src/clock.ts) defines pacing and data transforms, and `public/fonts` includes the bundled fonts and their licenses. The preview renders to `.tmp/preview.mp4` at 432 × 540. The final render writes to the delivery path above.

With the original local inputs available, use `npm run refresh:data` to regenerate the run summary and response-clock reports. See the [benchmark verification steps](../docs/REPRODUCIBILITY.md#odtwarzanie-raportów).
