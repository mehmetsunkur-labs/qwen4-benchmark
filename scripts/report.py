from pathlib import Path as P
import json,csv,statistics as st,hashlib
D=[json.loads(p.read_text())for p in sorted(P('results').glob('*.json'))]
def take(c,t):return [d for d in D if d['cfg']==c and d['task']==t]
def med(c,t,k):return st.median(d[k] for d in take(c,t))
def peak(c,k):return max(d[k] for d in D if d['cfg']==c and d['task'] not in ['warm','check'])
def matrix():
 with open('report/matrix.csv') as f:return {r['config']:r for r in csv.DictReader(f)}
def report():
 m=matrix()
 lines=[]
 a=lines.append
 a('# Qwen4-35B-A3B inference on the Dell host')
 a('18 December 2026 · Ubuntu 24.04 · i7-12700H · 62 GiB RAM · RTX 3090 24 GiB · RTX 3060 Laptop 6 GiB')
 a('## Recommendation')
 a('Use **Unsloth UD-IQ4_XS on the RTX 3090 with MTP depth 4** for throughput. Keep Ollama for existing integrations until you have checked representative output quality. Use the 4,096-token profile for short tasks. The 262,144-token profile is useful for large prompts and leaves little free VRAM.')
 a('In the short-context suite, Unsloth took **38.83 seconds** to produce 8,320 tokens across 20 calls. Ollama took **80.52 seconds** for the same output count. The same-file comparison took **51.71 seconds** with Unsloth using Ollama’s Q4_K_M. These are sums of warm request times including prompt processing.')
 a('## Generation speed at 4,096 context capacity')
 a('Median client-observed tokens per second across five trials. The score is the geometric mean of the four medians. The latency column is median time to first text across all 20 calls. The last column uses ten additional short exact-answer checks.')
 a('| Run and configuration | Short | Code | Math | Prose | Score | Latency | Checks |\n|---|---:|---:|---:|---:|---:|---:|---:|')
 for c,label in [('AA','Ollama Q4_K_M, MTP 4'),('B','Unsloth same Q4_K_M, MTP 4'),('C','UD-Q4_K_M, auto MTP 3'),('D','UD-IQ4_XS, MTP off'),('E','UD-IQ4_XS, MTP 2'),('F','UD-IQ4_XS, MTP 4'),('G','UD-IQ4_XS, MTP 4, auto fit'),('G2','UD-IQ4_XS, MTP 4, split'),('H','UD-Q4_K_XL, MTP 4')]:
  r=m[c]
  a('| '+c+' · '+label+' | '+' | '.join(f'{float(r[k]):.1f}' for k in ['short','code','reason','prose','score'])+f" | {float(r['median_ttft_ms']):.0f} ms | {r['checks']}/10 |")
 lines[-10:]=['\n'.join(lines[-10:])]
 a('The fastest profile scored 2.25× Ollama overall. The short-prompt ratio was 2.69×. With identical weights, the short-prompt ratio was 1.75×. The lighter file, backend optimizations, batch sizes, cache precision, projector and device placement can all affect the broader comparison.')
 a('Turning on MTP at depth 4 raised the IQ4_XS score by 46% over MTP off. Depth 2 was faster on prose and narrowly ahead on the math tutorial. The depth 4 advantage over depth 2 was about 4% overall, small relative to prompt variability. The five short samples with the winner spanned 179.5–285.2 tokens/s.')
 a('Both GPUs were visible in G, but automatic fitting kept the model layers on the 3090. G2 used the same Unsloth engine and F settings with a forced 23:3 layer split. The model buffers were 17,340 MiB on the 3090 and 1,882 MiB on the 3060. The split reduced the score by 40%. H used a GPU expert cache with host offload. The larger model increased RAM usage and reduced throughput.')
 a('## Populated context, 262,144-token capacity')
 a('Ollama used its existing Q4_K_M across both cards. Unsloth used F on the 3090. Both used depth 4 and Q4_0 for the main KV cache. Each entry below is a median over five matched archives. In each pair Ollama comes first.')
 rows=['| Input tokens | Generation, tok/s | Prefill, tok/s | First text, s | Wall time, s | Code found, out of 5 |','|---:|---:|---:|---:|---:|---:|']
 for length in [512,4096,16384,32768,65536,131072,261543]:
  t='archive'+str(length)
  def pair(k,scale=1):return ' / '.join(f'{med(c,t,k)*scale:,.2f}' for c in ('AL','FL'))
  counts=[sum(str(173452+123*d['rep']+length) in d['text'] for d in take(c,t)) for c in ('AL','FL')]
  rows.append(f"| {length:,} | {pair('stream_tps')} | {pair('prefill_tps')} | {pair('ttft_ms',.001)} | {pair('wall_s')} | {counts[0]} / {counts[1]} |")
 a('\n'.join(rows))
 a('The 46-token short task also ran with the large context allocated. Median generation was %.1f tokens/s for Ollama and %.1f for Unsloth. The archive tests cycled from shortest to longest, so the 512-token request often followed a near-full context. Resetting the previous request can inflate first-text latency.'%(med('AL','short','stream_tps'),med('FL','short','stream_tps')))
 early=[d['id']+' ('+str(d['n'])+' tokens)' for d in D if d['task'].startswith('archive') and d['n']!=d['cap']]
 if early:a('The output cap was 512 tokens. Early stops were retained, with rates calculated from actual token counts. The affected runs were '+', '.join(early)+'.')
 a('The retrieval task checked for a six-digit code placed near the midpoint of each synthetic field survey archive. A match anywhere in the response counts here. The CSV also records matches in the first 140 characters. Both short-task finalists passed 8 of 10 exact-answer checks and missed the same two Python questions. These small tests cannot establish general quality equivalence. No generated code was executed.')
 a('## Hardware and efficiency')
 body=['| Profile | 3090 peak GiB | 3060 peak GiB | System peak GiB | 3090 peak °C | 3060 peak °C | GPU tokens/J |','|---|---:|---:|---:|---:|---:|---:|']
 for c in ['AA','B','C','D','E','F','G','G2','H','AL','FL']:
  with open('report/runs.csv') as f: rs=[d for d in csv.DictReader(f) if d['cfg']==c and d['task'] not in ('warm','check')]
  eff=sum(int(d['n']) for d in rs)/sum(float(d['gpu_J']) for d in rs)
  body.append(f"| {c} | {peak(c,'3090_peak_MiB')/1024:.2f} | {peak(c,'3060_peak_MiB')/1024:.2f} | {peak(c,'peak_sys_gib'):.1f} | {peak(c,'3090_max_C')} | {peak(c,'3060_max_C')} | {eff:.3f} |")
 a('\n'.join(body))
 a('Memory numbers are system-wide sampled peaks during timed requests. The winning 4K profile used about 1.2 GiB less 3090 memory and 10.8 GiB more system RAM at peak than Ollama. Unsloth kept the lookup table in host memory when it fit. Energy is an estimate from time-integrating both cards’ sampled power at roughly 200 ms intervals. The laptop GPU cumulative energy counter disagreed with its reported power, so both cards use the same sampled method. CPU and whole-machine energy are excluded. AL and FL include long-prefill costs.')
 a('## Method and limitations')
 a('• Ollama 0.40.21 used its isolated local generation API. Unsloth 2026.12.11 used Studio’s LlamaCppBackend and the bundled accelerator build b13171, commit d77cbe872. Requests streamed directly from its local completion endpoint. Both use llama.cpp derivatives. The tests exclude UI and application overhead, model loading, warm-ups and time between requests.')
 a('• GGUF template text was rendered once with a closed thinking block. Identical raw prompts were sent to both engines. The 46-token task used temperature 1.0, top-p 0.95, top-k 20, min-p 0 and a 128-token limit. Longer tasks used greedy decoding and a 512-token limit. One request ran at a time. The seed and prompt were paired across configurations. Speculation and sampling implementations may generate different text.')
 a('• Streaming throughput uses (output tokens − 1) divided by the interval from first to last non-empty text chunk. This estimates perceived generation speed and can vary with chunking. The native count divided by native decode time is recorded separately. Native short-task medians were %.1f and %.1f tokens/s. No measured prompt tokens were reported cached.'%(med('AA','short','decode_tps'),med('F','short','decode_tps')))
 a('• The user’s original 92.4 tokens/s prompt was unavailable. The replacement matches the token counts and 4K setting observed locally. Pilot A ran during downloads and kernel compilation and is retained separately. AA repeated the suite after downloads finished. Some early Ollama long-context trials overlapped downloads. Other system activity was possible.')
 a('• The first manual split startup lacked the CUDA library path. The placement check rejected it before timing. G2 used the corrected CUDA path. During the Unsloth long run the client encountered a server-sent event keepalive after 30 seconds. The reader now ignores these comments and resumed from completed trials. No partial response was scored.')
 a('• The benchmark uses the 3090 over a PCIe 3.0 ×4 link. The same-file comparison matched the main KV type, MTP depth, vision projector and 512-token batch settings. Runtime-specific kernels, speculative sampling, memory placement and front ends still differ. The winner used text only and FP16 main KV at 4K. Ollama automatically retained its projector.')
 a('## Files')
 a('The PDF presents the main comparisons. The CSVs include full trial metrics, medians, ranges and sample standard deviations. The results directory holds per-request JSON with generated text, runtime timings and telemetry. Configuration JSON files capture the actual launch flags. Read README.md for startup and replay instructions.')
 P('report/analysis.md').write_text('\n\n'.join(lines)+'\n')
report()
