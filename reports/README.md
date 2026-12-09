# Benchmark results

These results cover the full LLMzSzŁ test split of 18,821 questions.

| File | Contents |
| --- | --- |
| [model-summary.csv](model-summary.csv) | The film's 30 standalone runs and two direct routing replays, in accuracy order, followed by the Luna cloud reference. |
| [benchmark.json](benchmark.json) | Exact counts and summed response times for the local configurations, including three separate majority-vote diagnostics, plus the cloud reference. |
| [response-clock.json](response-clock.json) | Cumulative correct and completed answers at 336 shared elapsed-time checkpoints. The arrays for each run follow the order of `times`, in seconds. |
| [cascade-fixed-thresholds.json](cascade-fixed-thresholds.json) | Fixed 20- and 50-percentage-point routing checks for the full split and the 2019–2024 subset. Includes the exploratory Omni variant. The film uses the full-split `flash-basal` entries. |
| [per-question-results.zip](per-question-results.zip) | Original answer records for the film's 30 local runs and the Luna reference, plus the Flash–Basal routing records. |

In the CSV, `result_type` distinguishes measured local configurations, routing replays, and the cloud reference. A blank latency means no comparable time is available. The routing replay adds recorded Flash first-pass request time to Basal decode time for escalated questions. Its Flash baseline comes from the original-order pass of the three-order run. The standalone CSV row uses the separately timed one-order run. Both produce the same number correct.

Each JSONL file in the ZIP contains one row per question. `index` is the zero-based position in the original test split. To reproduce the film's 20- and 50-point routing selections, use the Basal answer when `flash_margin` is below `0.20` or `0.50`, respectively. The stored `routes_to_basal` flags come from the earlier fixed-budget experiment. Use the fixed-threshold report for the replay timing estimates.

See the [methodology](../docs/METHODOLOGY.md) and [verification commands](../docs/REPRODUCIBILITY.md#odtwarzanie-raportów).
