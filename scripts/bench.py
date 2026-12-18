import os,time,sys,subprocess,signal,threading,json,hashlib,urllib.request as u,urllib.error,math,re,traceback,random,glob
from pathlib import Path as P
import psutil,pynvml as nv
nv.nvmlInit()
GPUS=[nv.nvmlDeviceGetHandleByIndex(i) for i in range(2)]
clock=time.perf_counter
def get(url,body=None,timeout=10):
 try:
  with u.urlopen(u.Request('http://127.0.0.1:'+url,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=timeout) as r:return json.load(r)
 except urllib.error.HTTPError as ex:raise RuntimeError(ex.code,ex.read()[:450])
def gpu():
 out=[]
 for h in GPUS:
  out.append([nv.nvmlDeviceGetMemoryInfo(h).used/2**20,nv.nvmlDeviceGetPowerUsage(h)/1000,nv.nvmlDeviceGetTemperature(h,0),nv.nvmlDeviceGetUtilizationRates(h).gpu,nv.nvmlDeviceGetClockInfo(h,0),nv.nvmlDeviceGetTotalEnergyConsumption(h)/1000])
 return out
class Sample:
 def __init__(self):
  self.events=[];self.stop=threading.Event();self.t=threading.Thread(target=self.loop,daemon=True)
 def tick(self):self.events.append([time.time(),psutil.cpu_percent(),psutil.virtual_memory().available/2**30,*gpu()])
 def loop(self):
  while not self.stop.wait(.2):self.tick()
 def __enter__(self):
  self.tick();self.t.start();return self
 def __exit__(self,*a):
  self.stop.set();self.t.join();self.tick()
 def metrics(self):
  a=self.events
  m={'peak_sys_gib':psutil.virtual_memory().total/2**30-min(r[2] for r in a),'avg_cpu':sum(r[1] for r in a[1:])/(len(a)-1)}
  for j,n in [(3,'3060'),(4,'3090')]:
   m.update({n+'_'+k:max(r[j][i] for r in a) for i,k in enumerate(['peak_MiB','peak_W','max_C','peak_pct','max_MHz'])})
   m[n+'_J']=a[-1][j][5]-a[0][j][5]
   m[n+'_avg_util']=sum(r[j][3] for r in a)/len(a)
  m['gpu_J']=m['3060_J']+m['3090_J']
  return m
def make(s):return '<|im_start|>user\n'+s+'<|im_end|>\n<|im_start|>assistant\n<think></think>'
tasks={
 'short':'Write a practical Python tutorial on sorting a list of dictionaries by multiple keys, with complete worked examples, tests, and explanations. Include at least ten examples.',
 'code':'Implement a complete Python 3 command line tool for summarizing a CSV of dated sales by region and product. Use only the standard library. Include argument parsing, data validation, monthly totals, error reporting, example input and output, type hints and twelve unit tests. Write all code in full.',
 'reason':'Explain how to count the lattice paths from (0,0) to (12,12) that never go above the diagonal, moving right or up one unit per step. Derive the answer in two independent ways and include a full proof, pseudocode, a worked example for a 4 by 4 grid and several sanity checks. Write a detailed tutorial of 1000 words.',
 'prose':'Write a detailed 1200 word field guide for new volunteers restoring a small community orchard. Cover site survey, soil testing, drainage, wildlife, hand tools, tree care through the four seasons and how to track progress. Include a practical monthly schedule and a checklist of common mistakes.',
 'long':'Read the archive above. Begin your answer with the exact value of the verification code in the archive. Then write a detailed 1200 word summary discussing trends and practical uses of these observations, including limitations and examples.',
}
def req(engine,prompt,cap,ctx,seed,temperature=0.0):
 oa=engine=='ollama'
 opt=dict(temperature=temperature,top_p=.95,top_k=20,min_p=0.0,repeat_penalty=1.0,seed=seed)
 if oa:
  body=dict(model='qwen4:latest',prompt=prompt,raw=True,stream=True,keep_alive='30m',options=dict(**opt,num_predict=cap,num_ctx=ctx))
  endpoint='11435/api/generate'
 else:
  endpoint=os.environ.get('BENCH_PORT','18081')+'/completion'
  body=dict(prompt=prompt,stream=True,n_predict=cap,cache_prompt=False,return_tokens=True,**opt)
 content=[];first=None;last=None;stats={}; count=0
 request=u.Request('http://127.0.0.1:'+endpoint,data=json.dumps(body).encode(),headers={'Content-Type':'application/json',**({} if oa else BACKEND_HEADERS)})
 start=clock()
 try:
  with u.urlopen(request,timeout=2400) as r:
   for line in r:
    line=line.strip()
    if not line:continue
    if not oa and line.startswith((b':',b'event:',b'id:',b'retry:')):continue
    if line.startswith(b'data:'):line=line[5:].strip()
    if line==b'[DONE]':break
    obj=json.loads(line)
    if 'error' in obj:raise RuntimeError(str(obj['error'])[:300])
    token=obj.get('response' if oa else 'content','')
    if token:
     last=clock();first=first or last;content.append(token);count+=1
    if obj.get('done') or obj.get('stop'):
     stats=obj;break
 except urllib.error.HTTPError as ex:raise RuntimeError(ex.code,ex.read()[:450])
 elapsed=clock()-start
 if not first or not stats:raise ValueError(str(stats)[:250])
 if oa:
  n=stats['eval_count'];pt=stats['prompt_eval_count'];p=stats['prompt_eval_duration']/1e9;dec=stats['eval_duration']/1e9
  detail={k:v for k,v in stats.items() if k not in ('context','response')}
 else:
  detail=stats['timings'];n=detail['predicted_n'];pt=detail['prompt_n'];p=detail['prompt_ms']/1e3;dec=detail['predicted_ms']/1e3
 return dict(prompt_n=pt,n=n,prefill_s=p,decode_s=dec,decode_tps=n/dec if dec else None,prefill_tps=pt/p if p else None,wall_s=elapsed,ttft_ms=1000*(first-start),stream_tps=(n-1)/(last-first) if last>first else None,e2e_tps=n/elapsed,text=''.join(content),details=detail,chunks=count)
def record(cfg,engine,ctx,task,rep,prompt,cap,temperature=0,expect=None):
 name=f'{cfg}-{ctx}-{task}-{rep}'
 fn=P('results')/(name+'.json')
 if fn.exists():return json.loads(fn.read_text())
 # Keep the primary service separate. Wait out external demand between tests.
 for i in range(60):
  try:busy=get('11434/api/ps',timeout=2)['models']
  except Exception:busy=[]
  if not busy:break
  print('external load, waiting',flush=True);time.sleep(10)
 else:raise RuntimeError('GPU contention')
 now=time.strftime('%F %T')
 with Sample() as s:result=req(engine,prompt,cap,ctx,527+rep,temperature)
 out=dict(id=name,cfg=cfg,engine=engine,context=ctx,task=task,rep=rep,cap=cap,temperature=temperature,seed=527+rep,start=now,prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),**result,**s.metrics())
 if expect:out['retrieved']=expect in result['text'][:140]
 out['gpu_tpj']=out['n']/out['gpu_J'] if out['gpu_J']>0 else 0
 out['samples']=s.events
 if len(prompt)<4096:out['prompt']=prompt
 tmp=fn.with_suffix('.tmp');tmp.write_text(json.dumps(out));tmp.rename(fn)
 print(now,name,'in',out['prompt_n'],'out',out['n'],'server %.1f stream %.1f prompt %.1f TTFT %.1f ms wall %.2f s'%(out['decode_tps'] or 0,out['stream_tps'] or 0,out['prefill_tps'] or 0,out['ttft_ms'],out['wall_s']),out.get('retrieved',''),flush=True)
 return out
def tokens(port,prompt):
 return get(str(port)+'/tokenize',dict(content=prompt,parse_special=True,add_special=False),timeout=60)['tokens']
def fixture(port):
 P('inputs').mkdir(exist_ok=True)
 for t in tasks:
  if t=='long':continue
  for i in range(5):
   base=f'{chr(65+i)}. '+tasks[t]
   p=make(base)
   if t=='short':
    diff=46-len(tokens(port,p))
    if diff>=0:p=make(base+(' Explain clearly.' if diff==3 else ' Please'*diff))
   print(t,i,len(tokens(port,p)),p if t=='short' and i==0 else '')
   P(f'inputs/{t}-{i}').write_text(p)
def batch(cfg,engine='unsloth',ctx=4096,work=('short','code','reason','prose'),warm=True):
 if warm:
  for j in range(2):record(cfg,engine,ctx,'warm',j,make(f'Warmup {j}: '+tasks['code']),128)
 for i in range(5):
  for t in work:
   record(cfg,engine,ctx,t,i,P(f'inputs/{t}-{i}').read_text(),128 if t=='short' else 512,1.0 if t=='short' else 0.0)
def archive(port,length,i):
 path=P(f'inputs/long-{length}-{i}')
 code=str(173452+123*i+length)
 if not path.exists():
  rnd=random.Random(length*100+i)
  def line(j):
   return f"Field notebook {j}: At {rnd.choice(['Oak Hill','West Ford','Brook Lake','North Port','Wolf Creek','Ash Field'])} station, the observer counted {rnd.randrange(10,400)} birds, recorded {rnd.randrange(10,30)} degrees Celsius and measured {rnd.randrange(1,40)} mm of rain.\n"
  rows=[line(j) for j in range(length//24+1)]
  mid=f'\nThe verification code for this entire archive is {code}.\n'
  def body(k):
   m=k//2
   return f'{chr(65+i)}. Archive of local field surveys.\n'+''.join(rows[:m])+mid+''.join(rows[m:k])
  k=max(1,(length-120)//32)
  for _ in range(8):
   b=body(k);p=make(b+tasks['long']);diff=length-len(tokens(port,p))
   if 0<=diff<=60:break
   k=max(1,k+int((diff-27)/(max(1,length-diff-95)/k)) if diff>60 else k-max(1,math.ceil(-diff/32)))
  b=body(k);p=make(b+tasks['long']);diff=length-len(tokens(port,p))
  while diff<0:
   k-=1;b=body(k);diff=length-len(tokens(port,make(b+tasks['long'])))
  p=make(b+' -'*diff+'\n'+tasks['long'])
  delta=length-len(tokens(port,p))
  if delta:p=make(b+' -'*(diff+delta)+'\n'+tasks['long'])
  assert len(tokens(port,p))==length
  path.write_text(p)
 return path.read_text(),code
def longrun(cfg,engine,port,lengths,reps=5):
 for i in range(reps):
  for length in lengths:
   p,code=archive(port,length,i)
   record(cfg,engine,262144,'archive'+str(length),i,p,512,expect=code)
BACKEND_HEADERS={}
def checks(cfg,engine):
 cases=[
 ("What does Python print for print([i*i for i in range(6) if i % 2])?",'[1, 9, 25]'),
 ("What is the least common multiple of 24 and 36?",'72'),
 ("What does Python print for print('northwest'[::-2])?",'northwest'[::-2]),
 ("An invoice is 240 dollars before a 15 percent discount and 10 percent sales tax applied after the discount. Give the final amount in dollars as a number to two decimal places without currency sign.",'224.40'),
 ("Which is the only prime number among 119, 121, 127, 133?",'127'),
 ("A car moves at 72 km per hour for 15 minutes. How far did it travel, in metres? Give just the digits.",'18000'),
 ("All kelps are plants in this fictional world. Some plants are red. Does it logically follow that some kelps are red? Answer yes or no.",'no'),
 ("Sort iris, elm, willow, ash by length then alphabetically. Give a comma-separated list.",'ash, elm, iris, willow'),
 ("What is the hexadecimal representation of decimal 255? Give two uppercase digits only.",'FF'),
 ("In Python, what will print(sum(range(2, 20, 3))) output?",str(sum(range(2,20,3))))]
 for i,(question,answer) in enumerate(cases):
  raw=record(cfg,engine,4096,'check',i,make(question+' Give only the answer without explanation or formatting.'),48)
  norm=lambda s: re.sub(r'[\s,*`$]','',s.strip().rstrip('.').lower())
  fn=P('results')/(raw['id']+'.json')
  raw.update(expected=answer,passed=norm(raw['text'])==norm(answer));fn.write_text(json.dumps(raw))
