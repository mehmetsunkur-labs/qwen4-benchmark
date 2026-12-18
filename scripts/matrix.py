import os,sys,json,statistics,time,subprocess,glob,math
from pathlib import Path as P
def stats(c):
 rows=[json.load(open(f)) for f in glob.glob(f'results/{c}-4096-*.json')]
 keys=['short','code','reason','prose']
 rates=[statistics.median([r['stream_tps'] for r in rows if r['task']==k]) for k in keys] if all(sum(r['task']==k for r in rows)==5 for k in keys) else []
 return math.prod(rates)**.25 if rates else 0
def run(c,depth,dual=False,quant='',ctx=4096):
 print(time.ctime(),'config',c,depth,dual,quant,ctx,flush=True)
 if ctx==4096 and stats(c)>0:return
 e=dict(os.environ,CUDA_VISIBLE_DEVICES=os.environ['G3090']+(','+os.environ['G3060'] if dual else ''),HF_HUB_OFFLINE='1',UNSLOTH_LLAMA_CPP_PATH=os.environ['UNSLOTH_HOME']+'/llama.cpp')
 if quant:e['Q4_QUANT']=quant
 if ctx==262144:e['Q4_KV']='q4_0'
 for attempt in range(2):
  fn=f'logs/run-{c}-{attempt}.log'
  with open(fn,'a') as f:
   cmd=[sys.executable,'-u','scripts/run_unsloth.py',c,str(ctx),str(depth)]
   ret=subprocess.call(cmd,env=e,stdout=f,stderr=subprocess.STDOUT)
  print(time.ctime(),c,'exit',ret,'score',stats(c),flush=True)
  if ret==0:return
  print(P(fn).read_text()[-850:],flush=True)
  if dual:e['Q4_AUTO_SPLIT']='1'
  time.sleep(6)
 raise RuntimeError(c+' failed')
def best(keys):
 scores={k:stats(k) for k in keys};print('scores',scores,flush=True)
 assert max(scores.values())>0
 return max(scores,key=scores.get)
if __name__=='__main__':
 run('B',4)
 run('C',-1,True)
 for c,d in [('D',0),('E',2),('F',4)]:run(c,d)
 d={'D':0,'E':2,'F':4}[best('DEF')]
 run('G',d,True)
 use_dual=best('DEFG')=='G'
 run('H',d,use_dual)
 win=best('BCDEFGH')
 sel={'B':(4,False,'existing'),'C':(-1,True,'UD-Q4_K_M'),'H':(d,use_dual,'UD-Q4_K_XL'),'G':(d,True,'UD-IQ4_XS'),'D':(0,False,'UD-IQ4_XS'),'E':(2,False,'UD-IQ4_XS'),'F':(4,False,'UD-IQ4_XS')}[win]
 print('selected',win,sel,flush=True)
 P('results/selection.txt').write_text(json.dumps(dict(winner=win,settings=sel,scores={k:stats(k) for k in 'BCDEFGH'})))
 run(win+'L',*sel,ctx=262144)
