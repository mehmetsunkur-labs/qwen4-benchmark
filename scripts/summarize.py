import json,csv,statistics as st,math,hashlib,sys,re
from pathlib import Path as P
from collections import defaultdict
out=P('report');out.mkdir(exist_ok=True)
def dump(path,a):
 with (out/path).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in a for k in row)));w.writeheader();w.writerows(a)
def documents():
 for file in sorted(P('results').glob('*.json')):
  d=json.loads(file.read_text())
  if d['task'].startswith('archive'):
   length=int(d['task'][7:]); code=str(173452+123*d['rep']+length)
   d['code_in_output']=code in d['text'];d['target_input']=length
  d['cached']=d['details'].get('prompt_eval_cached_count',d['details'].get('cache_n',0))
  # The laptop's cumulative counter can imply >150 W at a reported 11 W.
  # Integrate sampled board power the same way on both devices.
  a=d['samples']
  for i,n in [(3,'3060'),(4,'3090')]:
   k=n+'_J';d[k+'_counter']=d[k]
   d[k]=sum((y[0]-x[0])*(x[i][1]+y[i][1])/2 for x,y in zip(a,a[1:]))*d['wall_s']/(a[-1][0]-a[0][0])
  d['gpu_J']=d['3060_J']+d['3090_J']
  d['gpu_tpj']=d['n']/d['gpu_J']
  d['avg_both_W']=d['gpu_J']/d['wall_s']
  yield d
docs=list(documents())
dump('runs.csv',[{k:v for k,v in d.items() if k not in ['details','samples','prompt','text']} for d in docs])
group=defaultdict(list)
for d in docs:group[(d['cfg'],d['task'])].append(d)
def med(a,k):
 vals=[r[k] for r in a if r.get(k)!=None]
 return st.median(vals) if vals else None
def summary(c,t):
 a=group[(c,t)]
 if not a:return None
 row={'configuration':c,'context':a[0]['context'],'workload':t,'runs':len(a)}
 for k in ['n','prompt_n','decode_tps','stream_tps','prefill_tps','ttft_ms','wall_s','e2e_tps','gpu_tpj','gpu_J','avg_both_W','avg_cpu','3060_avg_util','3090_avg_util']:row[k]=med(a,k)
 for k in ['3060_peak_MiB','3090_peak_MiB','peak_sys_gib','3060_peak_W','3090_peak_W','3060_max_C','3090_max_C']:row[k]=max(r[k] for r in a)
 v=[r['stream_tps'] for r in a if r['stream_tps']]
 if v:row.update(min_stream=min(v),max_stream=max(v),sd_stream=st.stdev(v) if len(v)>1 else 0)
 if t.startswith('archive'):row.update(code_in_first_140_chars=sum(r['retrieved'] for r in a),code_in_output=sum(r['code_in_output'] for r in a))
 if t=='check':row.update(passed=sum(r.get('passed',False) for r in a))
 return row
sums=[summary(*pair) for pair in sorted(group)]
dump('summary.csv',sums)
short=['short','code','reason','prose']
configs=['AA','B','C','D','E','F','G','G2','H']
rows=[]
for c in ['A']+configs:
 a=[r for r in docs if r['cfg']==c and r['task'] in short]
 if len(a)!=20:continue
 speeds=[med(group[c,t],'stream_tps') for t in short]
 r=dict(config=c,**dict(zip(short,speeds)),score=math.prod(speeds)**.25,median_ttft_ms=med(a,'ttft_ms'),total_wall_s=sum(x['wall_s'] for x in a),total_tokens=sum(x['n'] for x in a),total_gpu_J=sum(x['gpu_J'] for x in a),gpu_tpj=sum(x['n'] for x in a)/sum(x['gpu_J'] for x in a),peak_3090_MiB=max(x['3090_peak_MiB'] for x in a),peak_3060_MiB=max(x['3060_peak_MiB'] for x in a),peak_sys_GiB=max(x['peak_sys_gib'] for x in a),checks=sum(x.get('passed',False) for x in group[c,'check']),tested=len(group[c,'check']))
 rows.append(r)
 print(c,' '.join('%s %.2f'%(k,r[k]) for k in short+['score','median_ttft_ms','total_wall_s','gpu_tpj']),r['checks'],'/',r['tested'])
dump('matrix.csv',rows)
dump('sanity.csv',[{k:r[k] for k in ('cfg','rep','prompt','expected','text','passed')} for r in docs if r['task']=='check' and 'passed' in r])
longs=sorted(set(r['cfg'] for r in docs if r['context']==262144))
longrows=sorted([r for r in sums if r['workload'].startswith('archive')],key=lambda r:(int(r['workload'][7:]),r['configuration']))
dump('long-context.csv',longrows)
for r in longrows:print(r['configuration'],r['workload'],r['runs'],'%.2f tok/s, %.2f s, %.2f TTFT, %s codes'%(r['stream_tps'],r['wall_s'],r['ttft_ms']/1000,r['code_in_output']))
if '--validate' in sys.argv:
 assert len(rows)==10 and len(longs)==2
 for c in configs:
  assert len(group[c,'check'])==10,(c,'checks')
  for t in short:
   assert len(group[c,t])==5
   for x,y in zip(group[c,t],group['AA',t]):
    assert x['prompt_hash']==y['prompt_hash'] and x['rep']==y['rep'] and x['seed']==y['seed'],x['id']
 for c in longs:
  for length in [512,4096,16384,32768,65536,131072,261543]:
   t='archive'+str(length)
   assert len(group[c,t])==5
   for x,y in zip(group[c,t],group['AL',t]):
    assert x['prompt_hash']==y['prompt_hash'] and x['rep']==y['rep'] and x['prompt_n']==length,(x['id'],x['prompt_n'])
 issues=[(r['id'],r['n'],r['cap']) for r in docs if r['task'] not in ('warm','check') and r['n']!=r['cap']]
 print('output length mismatches',issues)
 print('cached',[(r['id'],r['cached']) for r in docs if r['cached'] and r['task'] not in ('warm','check')])
 print('validated matched prompts')
