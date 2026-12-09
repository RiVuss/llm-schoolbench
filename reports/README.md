# Benchmark results

These aggregates cover the full LLMzSzŁ test split of 18,821 questions. They contain counts, timings, and configuration descriptions.

| File | Contents |
| --- | --- |
| [model-summary.csv](model-summary.csv) | The film's 30 standalone runs and two direct routing replays, in accuracy order, followed by the Luna cloud reference. |
| [benchmark.json](benchmark.json) | Exact counts and summed response times for the local configurations, including three separate majority-vote diagnostics, plus the cloud reference. |
| [response-clock.json](response-clock.json) | Cumulative correct and completed answers at 336 shared elapsed-time checkpoints. The arrays for each run follow the order of `times`, in seconds. |
| [cascade-fixed-thresholds.json](cascade-fixed-thresholds.json) | Fixed 20- and 50-percentage-point routing checks for the full split and the 2019–2024 subset. Includes the exploratory Omni variant. The film uses the full-split `flash-basal` entries. |

In the CSV, `result_type` distinguishes measured local configurations, routing replays, and the cloud reference. A blank latency means no comparable time is available. The routing replay adds recorded Flash first-pass request time to Basal decode time for escalated questions. Its Flash baseline comes from the original-order pass of the three-order run. The standalone CSV row uses the separately timed one-order run. Both produce the same number correct.

See the [methodology](../docs/METHODOLOGY.md) and [verification commands](../docs/REPRODUCIBILITY.md#odtwarzanie-raportów).
