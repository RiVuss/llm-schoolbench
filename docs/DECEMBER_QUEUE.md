# December bidirectional queue

Run from the repository root in PowerShell:

```powershell
./scripts/queues/start-december-night.ps1
```

Use `-DryRun` to check prerequisites without loading models. The launcher queues Basal 3.0 Mini INT8 and Omni 2.0 Nano BF16. Every answer is saved. The same command resumes interrupted profiles and skips completed ones. Technical errors stop the affected profile and let the next model start.

| Profile | Pilot-based full-run estimate |
| --- | ---: |
| Basal 3.0 mini INT8 | ~1 h |
| Omni 2.0 nano BF16 | ~1.3 h |
| Basal 3.0 mini BF16 | ~6 h |
| Omni 2.0 mini BF16 | ~6.3 h |
| Basal 3.0 max BF16 | ~19 h |
| Omni 2.0 max BF16 | ~21 h |

The two queued profiles take an estimated 2.3 hours, plus loading and interruptions. The remaining profiles can be run with `python scripts/december_benchmark.py <profile> --sample 0` in the same environment. Max estimates use only five measured questions and are provisional.

Weights and the isolated basal-engine 3.0.3 environment are on H:. Outputs are separate under `results/night-v3-*-full/`; metadata pins revisions, dataset hash, runtime versions and settings.

INT8 uses native Basal with a reduced CUDA graph compilation grid. BF16 uses an experimental Transformers/Accelerate reference backend: weights can reside in RAM and stream onto the GPU. Basal uses bidirectional full attention. Omni uses bidirectional full attention and causal sliding attention. Label the reference runtime separately in comparisons. RAM/GPU parameter storage does not represent a CPU/GPU compute percentage. Calibration is disabled.

Validation: Basal mini INT8 repeated pilot was deterministic; BF16 Llama attention was checked against native two-way attention on a synthetic model. Omni nano reference and official native BF16 matched all 30 pilot decisions (maximum option-probability difference 0.0154). Mini and max BF16 profiles each completed real-model pilots. These checks do not prove bit-for-bit equivalence or certify every question in a full run.
