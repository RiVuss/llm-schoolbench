# Local Q5 queue

Run `./scripts/queues/start-local-q5.ps1` in PowerShell from the repository root. `-Check` checks files without inference; `-Smoke` uses three questions per model in separate output directories.

Order: Basal 3.0 mini Q5, Basal 3.0 max Q5, Omni 2.0 nano Q5, Omni 2.0 mini Q5, d3-mini Q4, Laya Multilingual Q8. Each answer is written immediately. Rerun the same command to resume. Technical errors stop the queue. Do not start another benchmark simultaneously.

Basal and Omni use an experimental patch of llama.cpp b12894 (`ba16f3f8c9ba560657c211d507039c3856d38d05`). In `src/models/gemma4.cpp`, `non_causal_type` is changed from `SWA_ONLY` to `DENSE_ONLY`. With causal attention disabled this makes Omni's dense layers bidirectional while leaving sliding attention causal. Llama/Basal full attention remains bidirectional. The library lives separately on H:; the original llama.cpp installation is unchanged. Record the patched runtime when publishing results.

Validation: Omni nano and mini matched 10/10 BF16 reference decisions each after the patch (before: 3/10 and 5/10). Basal mini matched 9/10; max 28/30. These small samples are not proof of bitwise equivalence; quantization and backend changes can change choices. Full results must be labeled by quantization and runtime. Probabilities are not calibrated for this custom runtime.

The queue pretokenizes with the official tokenizers and prompt renderer in a separate process, avoiding a conflict between PyTorch and llama.cpp OpenMP runtimes. Inputs exceeding one 1024-token physical batch are rejected, not truncated. Model revisions are pinned in the queue. Full Q5 metadata records dataset, token input and patched library SHA256 hashes.

Output: `results/q5-two-way-*-full/`, `results/d3-mini-q4-full/`, `results/laya-q8-full/`. Native logs are in `results/queue-*-native.log`. Laya is a community Q8 conversion at revision a4d5c812458a214db8af75e416505200a38f8306.
