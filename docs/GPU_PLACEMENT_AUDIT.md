# GPU placement audit

The original timings are measurements of the configurations actually used. For the Max comparison, the new runs use the same patched llama.cpp build, 39 of 51 GPU layers, context of 4,096 tokens, batch and microbatch of 1,024, eight CPU threads, and identical prompt and option token IDs. Basal 2.0 uses causal attention and Basal 3.0 uses its two-way attention. Both runs select the strongest choice logit and use native decode wall time. The preflight checks the shared token arrays against the Basal 2.0 tokenizer for all 18,821 questions. The runner warms up on the first prompt and the six longest prompts. It checks the runtime's actual GPU layer count and records global VRAM before loading, after warmup and at progress checkpoints.

Run the matched pair with `./scripts/queues/start-basal-max-retest.ps1`. Add `-IncludeOmniMini` to rerun Omni 2.0 Mini with all 43 layers. Add `-Audit` for a short diagnostic. Use the same command to resume. Results live in new directories under `results/`.

## Candidates to rerun or verify

| Configuration | Evidence | Action |
|---|---|---|
| Basal 3.0 Max and 2.0 Max Q5 | 28/51 in the original native run vs 36/51 in Ollama. Both ran at 39/51 in a short matched retest. | Rerun together at 39/51. |
| Basal Omni 2.0 Mini Q5 | Original native log records 28/43. The new pilot confirmed 43/43 with about 1,900 MiB free after warmup. Mean on the same 12 random questions fell from 303 ms to 27 ms. All 18 decisions agreed, including six long prompts. | Rerun at 43/43. About 9 min projected from the small random sample. |
| Bielik 11B v3.2 Q4 | Original Ollama snapshot records 5.83 GiB in VRAM for 7.21 GiB of model and runtime memory. Local weight file is 6.26 GiB. | Prioritize a pilot with the same GGUF, prompt and answer schema. Check the headroom for KV cache and work buffers. |
| Gemma 4 12B Q4 | Local weight file is 6.87 GiB. The full run metadata records Ollama settings and lacks a saved GPU allocation. | Recover the allocation if possible or measure it under the same runtime before testing a higher offload. |
| Basal Omni 1.0 Max Q6 | Original Ollama snapshot records 5.87 GiB in VRAM for 10.53 GiB of model and runtime memory. Local weight file is 9.11 GiB. | Test a modest increase in partial offload. Preserve Q6 and the original decision mode. |

The old native logs confirm Basal 3.0 Mini at 61/61 and Basal Omni 2.0 Nano at 36/36. Ollama recorded fully GPU-resident runtime memory for Bielik 4.5B and Omni 2.0 Mini Preview in their full runs. JevK5 4B logged 33/33. Those runs have no evident opportunity to add GPU layers. Other runs that only logged layers requested should be labeled accordingly until their actual allocation is verified.

Ollama memory figures include runtime buffers. They are evidence of partial or full residency in those snapshots, rather than a count of layers. Do not assign 39 GPU layers to a different architecture by analogy.


## Ollama follow-up

Replayed the original model and answer protocol on 18 random and four long questions, with context 4,096. Times in this table average the 18 random questions. The hardware log records primary model layers separately from any draft model. More layers sometimes made the long prompts slower, especially when the system had little room left in dedicated VRAM.

| Model | Auto GPU | Measured options, mean time | Selected |
|---|---:|---|---|
| Bielik 11B v3.2 Q4 | 42/51, 1.283 s | 45 at 1.013 s, 46 at 0.872 s, 48 at 1.239 s | 46/51 |
| Basal Omni 1.0 Max Q6 | 28/49, 0.941 s | 31 at 0.815 s, 32 at 0.793 s, 34 at 1.850 s | 31/49, more VRAM room and same decisions as auto |
| Gemma 4 12B Q4 | 36/49 plus 5/5 draft, 1.409 s | 37 at 1.329 s, 38 at 1.241 s | 38/49 if run separately, about 6.5 hours |

The original Bielik and Omni experiments used Ollama's automatic fit. Their hardware snapshots have the same reported VRAM allocation as the new automatic runs. The Gemma 12B original run lacks such a snapshot. The new comparison pins GPU layers as a performance optimization.

Run `./scripts/queues/start-gpu-retests.ps1` to start or resume the seven default configurations. Use `-Plan` to see the order without loading models. The queue runs the three native Basals first, then Bielik in a dedicated local Ollama process, then Flash, Nano, and the d3-mini majority-vote variant. Add `-IncludeOmniMax` to repeat Omni 1.0 Max. The Ollama profiles need at least 7,050 MiB free before loading. The default queue is estimated at about 11.3 hours, or about 15.6 hours with Omni Max. Gemma would add about 6.5 hours. Original results remain available. New Ollama answers and placement logs are under `results/ollama-gpu-retest/`.

## d3 additions

Both pilots sent the same 30 seeded exam questions to System One with one option order after warmup. Four long prompts were run separately to check GPU memory and were excluded from the time estimate.

| Model | GPU placement | Mean per question | Projected full run |
|---|---|---|---|
| d3-flash Q4_K_M | llama.cpp b12894, 33/33 layers, 653 MiB free after warmup | 72 ms | 22 min |
| d3.1-nano BF16 | Official PyTorch runtime, all weights and readout on CUDA, 2,309 MiB free after warmup | 246 ms | 77 min |

Nano uses its original prefix-bidirectional attention and the PyTorch reference kernels available in the local environment. Its result directory records this backend and dtype. Per-model outputs include the answers, runtime log and GPU placement.

### d3-mini option-order vote

Each question uses the original option order and two distinct cyclic rotations drawn with the dataset row index as the seed. Displayed letters map back to the original option IDs before aggregation. Two matching votes win. When no option receives two votes, the answer from the original order is used. Each row records all three orders and votes. The measured latency includes all three requests.

On 300 paired questions, the original order scored 189/300 and majority vote scored 190/300. Eight responses improved, seven worsened, and two had no majority. The mean of 146 ms per question with 33/33 GPU layers projects 46 min for the full run. The single-order score and the three-pass score are separate configurations.
