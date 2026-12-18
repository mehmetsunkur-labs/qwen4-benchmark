# Qwen4-35B-A3B inference on the Dell host

18 December 2026 · Ubuntu 24.04 · i7-12700H · 62 GiB RAM · RTX 3090 24 GiB · RTX 3060 Laptop 6 GiB

## Recommendation

Use **Unsloth UD-IQ4_XS on the RTX 3090 with MTP depth 4** for throughput. Keep Ollama for existing integrations until you have checked representative output quality. Use the 4,096-token profile for short tasks. The 262,144-token profile is useful for large prompts and leaves little free VRAM.

In the short-context suite, Unsloth took **38.83 seconds** to produce 8,320 tokens across 20 calls. Ollama took **80.52 seconds** for the same output count. The same-file comparison took **51.71 seconds** with Unsloth using Ollama’s Q4_K_M. These are sums of warm request times including prompt processing.

## Generation speed at 4,096 context capacity

Median client-observed tokens per second across five trials. The score is the geometric mean of the four medians. The latency column is median time to first text across all 20 calls. The last column uses ten additional short exact-answer checks.

| Run and configuration | Short | Code | Math | Prose | Score | Latency | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| AA · Ollama Q4_K_M, MTP 4 | 96.0 | 116.4 | 116.6 | 100.8 | 107.1 | 241 ms | 8/10 |
| B · Unsloth same Q4_K_M, MTP 4 | 168.2 | 199.8 | 184.7 | 161.9 | 178.0 | 237 ms | 7/10 |
| C · UD-Q4_K_M, auto MTP 3 | 210.0 | 263.5 | 230.4 | 190.7 | 222.1 | 185 ms | 7/10 |
| D · UD-IQ4_XS, MTP off | 165.2 | 166.3 | 164.8 | 165.7 | 165.5 | 199 ms | 8/10 |
| E · UD-IQ4_XS, MTP 2 | 215.3 | 263.4 | 247.0 | 206.5 | 231.9 | 196 ms | 8/10 |
| F · UD-IQ4_XS, MTP 4 | 258.1 | 289.7 | 245.7 | 184.8 | 241.4 | 172 ms | 8/10 |
| G · UD-IQ4_XS, MTP 4, auto fit | 231.8 | 269.4 | 222.6 | 169.8 | 220.4 | 241 ms | 8/10 |
| G2 · UD-IQ4_XS, MTP 4, split | 134.6 | 184.7 | 150.7 | 119.4 | 145.4 | 268 ms | 8/10 |
| H · UD-Q4_K_XL, MTP 4 | 129.4 | 167.0 | 160.1 | 112.4 | 140.4 | 333 ms | 7/10 |

The fastest profile scored 2.25× Ollama overall. The short-prompt ratio was 2.69×. With identical weights, the short-prompt ratio was 1.75×. The lighter file, backend optimizations, batch sizes, cache precision, projector and device placement can all affect the broader comparison.

Turning on MTP at depth 4 raised the IQ4_XS score by 46% over MTP off. Depth 2 was faster on prose and narrowly ahead on the math tutorial. The depth 4 advantage over depth 2 was about 4% overall, small relative to prompt variability. The five short samples with the winner spanned 179.5–285.2 tokens/s.

Both GPUs were visible in G, but automatic fitting kept the model layers on the 3090. G2 used the same Unsloth engine and F settings with a forced 23:3 layer split. The model buffers were 17,340 MiB on the 3090 and 1,882 MiB on the 3060. The split reduced the score by 40%. H used a GPU expert cache with host offload. The larger model increased RAM usage and reduced throughput.

## Populated context, 262,144-token capacity

Ollama used its existing Q4_K_M across both cards. Unsloth used F on the 3090. Both used depth 4 and Q4_0 for the main KV cache. Each entry below is a median over five matched archives. In each pair Ollama comes first.

| Input tokens | Generation, tok/s | Prefill, tok/s | First text, s | Wall time, s | Code found, out of 5 |
|---:|---:|---:|---:|---:|---:|
| 512 | 61.96 / 200.06 | 725.66 / 1,366.69 | 2.99 / 2.32 | 10.82 / 4.89 | 5 / 5 |
| 4,096 | 59.18 / 173.22 | 1,053.02 / 3,445.49 | 3.99 / 1.27 | 12.55 / 4.20 | 5 / 5 |
| 16,384 | 51.79 / 162.97 | 1,053.40 / 3,632.52 | 15.72 / 4.60 | 25.62 / 7.76 | 5 / 5 |
| 32,768 | 52.53 / 165.98 | 1,008.38 / 3,555.80 | 32.93 / 9.47 | 42.70 / 12.10 | 5 / 5 |
| 65,536 | 47.34 / 144.64 | 1,008.26 / 3,394.44 | 65.56 / 19.71 | 76.31 / 23.31 | 5 / 5 |
| 131,072 | 41.48 / 124.95 | 973.64 / 3,037.57 | 135.66 / 43.24 | 147.99 / 47.34 | 5 / 5 |
| 261,543 | 32.55 / 100.93 | 902.07 / 2,545.49 | 291.58 / 104.04 | 307.15 / 108.54 | 5 / 5 |

The 46-token short task also ran with the large context allocated. Median generation was 62.0 tokens/s for Ollama and 216.5 for Unsloth. The archive tests cycled from shortest to longest, so the 512-token request often followed a near-full context. Resetting the previous request can inflate first-text latency.

The output cap was 512 tokens. Early stops were retained, with rates calculated from actual token counts. The affected runs were AL-262144-archive131072-4 (198 tokens).

The retrieval task checked for a six-digit code placed near the midpoint of each synthetic field survey archive. A match anywhere in the response counts here. The CSV also records matches in the first 140 characters. Both short-task finalists passed 8 of 10 exact-answer checks and missed the same two Python questions. These small tests cannot establish general quality equivalence. No generated code was executed.

## Hardware and efficiency

| Profile | 3090 peak GiB | 3060 peak GiB | System peak GiB | 3090 peak °C | 3060 peak °C | GPU tokens/J |
|---|---:|---:|---:|---:|---:|---:|
| AA | 22.53 | 0.46 | 26.3 | 75 | 67 | 0.319 |
| B | 22.95 | 0.34 | 40.3 | 74 | 65 | 0.468 |
| C | 23.37 | 0.34 | 37.4 | 73 | 65 | 0.596 |
| D | 19.84 | 0.34 | 37.5 | 74 | 64 | 0.445 |
| E | 21.23 | 0.34 | 38.1 | 73 | 65 | 0.627 |
| F | 21.30 | 0.34 | 37.0 | 73 | 65 | 0.630 |
| G | 21.29 | 0.46 | 27.1 | 74 | 64 | 0.568 |
| G2 | 18.90 | 4.12 | 40.7 | 68 | 73 | 0.469 |
| H | 23.30 | 0.34 | 58.8 | 72 | 64 | 0.422 |
| AL | 23.39 | 2.72 | 34.9 | 70 | 72 | 0.024 |
| FL | 23.43 | 0.34 | 46.1 | 74 | 65 | 0.054 |

Memory numbers are system-wide sampled peaks during timed requests. The winning 4K profile used about 1.2 GiB less 3090 memory and 10.8 GiB more system RAM at peak than Ollama. Unsloth kept the lookup table in host memory when it fit. Energy is an estimate from time-integrating both cards’ sampled power at roughly 200 ms intervals. The laptop GPU cumulative energy counter disagreed with its reported power, so both cards use the same sampled method. CPU and whole-machine energy are excluded. AL and FL include long-prefill costs.

## Method and limitations

• Ollama 0.40.21 used its isolated local generation API. Unsloth 2026.12.11 used Studio’s LlamaCppBackend and the bundled accelerator build b13171, commit d77cbe872. Requests streamed directly from its local completion endpoint. Both use llama.cpp derivatives. The tests exclude UI and application overhead, model loading, warm-ups and time between requests.

• GGUF template text was rendered once with a closed thinking block. Identical raw prompts were sent to both engines. The 46-token task used temperature 1.0, top-p 0.95, top-k 20, min-p 0 and a 128-token limit. Longer tasks used greedy decoding and a 512-token limit. One request ran at a time. The seed and prompt were paired across configurations. Speculation and sampling implementations may generate different text.

• Streaming throughput uses (output tokens − 1) divided by the interval from first to last non-empty text chunk. This estimates perceived generation speed and can vary with chunking. The native count divided by native decode time is recorded separately. Native short-task medians were 96.8 and 260.3 tokens/s. No measured prompt tokens were reported cached.

• The user’s original 92.4 tokens/s prompt was unavailable. The replacement matches the token counts and 4K setting observed locally. Pilot A ran during downloads and kernel compilation and is retained separately. AA repeated the suite after downloads finished. Some early Ollama long-context trials overlapped downloads. Other system activity was possible.

• The first manual split startup lacked the CUDA library path. The placement check rejected it before timing. G2 used the corrected CUDA path. During the Unsloth long run the client encountered a server-sent event keepalive after 30 seconds. The reader now ignores these comments and resumed from completed trials. No partial response was scored.

• The benchmark uses the 3090 over a PCIe 3.0 ×4 link. The same-file comparison matched the main KV type, MTP depth, vision projector and 512-token batch settings. Runtime-specific kernels, speculative sampling, memory placement and front ends still differ. The winner used text only and FP16 main KV at 4K. Ollama automatically retained its projector.

## Files

The PDF presents the main comparisons. The CSVs include full trial metrics, medians, ranges and sample standard deviations. The results directory holds per-request JSON with generated text, runtime timings and telemetry. Configuration JSON files capture the actual launch flags. Read README.md for startup and replay instructions.
