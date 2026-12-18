# Qwen4-35B-A3B local inference benchmark

Ollama vs. Unsloth's llama-server for [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) on one workstation with an RTX 3090 (24 GiB) and an RTX 3060 Laptop GPU (6 GiB). It covers several 4-bit quantizations, MTP (multi-token prediction) depth, GPU placement and contexts up to 262,144 tokens.

- **Results:** the [two-page PDF](report/Qwen4-benchmark.pdf).
- **Analysis:** [report/analysis.md](report/analysis.md) covers methodology, caveats, resource use and performance at each prompt length.

## Headline results

| Configuration | Short-context score (tok/s) | vs. Ollama |
|---|---:|---:|
| Ollama, Q4_K_M, MTP 4 | 107.1 | 1.00× |
| Unsloth, same Q4_K_M file, MTP 4 | 178.0 | 1.66× |
| **Unsloth, UD-IQ4_XS, MTP 4, RTX 3090 only** | **241.4** | **2.25×** |
| Unsloth, UD-IQ4_XS, MTP 4, split across both GPUs | 145.4 | 1.36× |

The score is the geometric mean of the median generation speeds on four short tasks (short, code, math and prose). With a near-full 261,543-token prompt, Unsloth generated 100.9 tok/s against Ollama's 32.6. It also processed the prompt about 2.8× faster. Both found the hidden code in a long synthetic document in all 5 trials at every length. Quality checks were limited to 10 exact-answer questions per configuration. See the analysis for caveats.

## Repository layout

| Path | Contents |
|---|---|
| `report/` | PDF, analysis, charts and CSVs. `runs.csv` has every trial, `summary.csv` groups by configuration and task, `matrix.csv` has short-context scores, `long-context.csv` compares Ollama (AL) and Unsloth (FL), and `sanity.csv` has the exact-answer checks. Profile A is the pilot and AA the measured Ollama baseline. |
| `results/` | One JSON per request: response, timings, prompt hash, settings and sampled telemetry. The samples are [Unix time, system CPU %, available GiB, RTX 3060 readings, RTX 3090 readings]. Each GPU array holds [used MiB, board W, temperature in °C, utilization %, SM MHz, raw energy counter J]. Use the integrated energy estimates in the CSVs. |
| `inputs/` | The synthetic prompts. |
| `logs/` | Server and run logs. `*-config.json` records each Unsloth launch, including the exact flags. GPU UUIDs are replaced by `G3090`/`G3060`. Logs include earlier failed setup attempts. A streaming keepalive interrupted the long test, so its successful continuation is in `run-FL-2.log`. The first split startup was rejected for missing GPU placement, and the successful rerun is in `split-server.log`. |
| `scripts/` | Harness: `install.sh`, `download.py`, `verify.py`, `bench.py`, `matrix.py`, `ollama_long.py`, `summarize.py`, `charts.py` and `serve.py`. |

All 394 recorded requests are included: 280 throughput trials (including pilot A), 90 short exact-answer checks and 24 warm-ups.

## Reproducing

Model weights, the Python environment and the isolated home directory are not in the repository. Everything runs from the checkout directory: `env.sh` sets `HOME`, caches and `PATH` to subdirectories of it, so nothing is installed system-wide.

Requirements: Linux, Python 3.12 at `/usr/bin/python3`, an NVIDIA RTX 3090 or another 24 GiB card, [uv](https://docs.astral.sh/uv/), `curl`, and Ollama installed at `/usr/local/bin/ollama`. Ollama is needed for the baseline, and its bundled CUDA 13 libraries in `/usr/local/lib/ollama/cuda_v13` are used at runtime. The dual-GPU profiles also need a second card.

```bash
bash scripts/install.sh       # venv with Unsloth 2026.12.11 and llama-server release b13171-mix-8dc11a8
source env.sh && python scripts/download.py   # ~80 GB of GGUF weights pinned to revision 3260a77d
python scripts/verify.py      # check SHA-256 of the downloaded files
```

For the Ollama baseline, `ollama pull qwen4`, then link `qwen4-35b-a3b-q4_K_M.gguf`, the `mmproj-qwen4-35b-a3b-bf16.gguf` projector and the `ollama/` model store under `models/` to that model's blobs. Check them with `python scripts/verify.py ollama`.

`env.sh` finds the GPUs by name with `nvidia-smi`. To choose them yourself, create `env.local.sh` with `G3090=GPU-…` and `G3060=GPU-…`. That file is gitignored.

- `./rerun.sh --check` checks local paths and Python syntax.
- `./rerun.sh` repeats the whole experiment under `repeats/<timestamp>/`. The run is long and uses both GPUs, so stop anything else on ports 11435 and 18081 and on the GPUs first.
- `python scripts/summarize.py --validate` checks run pairing and regenerates the CSVs. `python scripts/charts.py` rebuilds the PDF.

## Serving the recommended configuration

```bash
./start.sh                     # 4,096-token context
./start.sh --context 262144    # 262,144-token context with a Q4_0 KV cache
./start.sh --dry-run           # print the resolved command without starting
```

This starts an OpenAI-compatible server at `http://127.0.0.1:18081/v1` with model name `qwen4-local`. Change the port with `--port`. On first use it creates an API token at `home/benchmark-api.key` with owner-only permissions.

```bash
curl -fsS http://127.0.0.1:18081/v1/chat/completions \
  -H "Authorization: Bearer $(cat home/benchmark-api.key)" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-local","messages":[{"role":"user","content":"Return just the number equal to 19+23."}],"temperature":0,"max_tokens":48,"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"off"}}'
```

## License

The code and results are released under the [MIT License](LICENSE). The model weights are not included. Qwen4-35B-A3B is distributed under its own license (Apache-2.0).
