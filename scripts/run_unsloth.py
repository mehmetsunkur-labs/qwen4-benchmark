from bench import *
import bench,dataclasses
backend=glob.glob("venv/lib/python*/site-packages/studio/backend")[0]
sys.path.insert(0,os.path.abspath(backend))
from core.inference.llama_cpp import LlamaCppBackend,GgufLoadIntent
def setup(cfg,ctx,depth=None,dual=None,quant=None):
 match=cfg in ('B','BL')
 if quant is None:quant={'B':'existing','C':'UD-Q4_K_M','H':'UD-Q4_K_XL'}.get(cfg,'UD-IQ4_XS')
 path=P('models/qwen4-35b-a3b-q4_K_M.gguf') if quant=='existing' else next(P('models',quant).glob('*00001-of-00002.gguf'))
 assert path.exists()
 if depth==None:depth={'B':4,'C':-1,'D':0,'E':2,'F':4}.get(cfg,2)
 if dual==None:dual=cfg in ['C','G']
 opt=dict(gguf_path=str(path.absolute()),model_identifier=path.stem,n_ctx=ctx,disable_vision=not match,n_parallel=1,speculative_type='auto' if depth<0 else ('mtp' if depth else 'off'),spec_draft_n_max=depth if depth>0 else None)
 if match:opt.update(cache_type_kv='q4_0',n_batch=512,n_ubatch=512,is_vision=True,mmproj_path=str(P('models/mmproj-qwen4-35b-a3b-bf16.gguf').absolute()))
 if dual and cfg not in ('C','CL'):
  opt.update(gpu_memory_mode='manual',tensor_split=(23.,3.),preserve_multi_gpu_on_layer=True)
 if os.getenv('Q4_KV'):opt.update(cache_type_kv=os.environ['Q4_KV'])
 if os.getenv('Q4_AUTO_SPLIT'):opt.update(gpu_memory_mode='auto',tensor_split=None)
 return opt
def run(cfg,ctx,opt,long=False,probe=False):
 print('starting',cfg,ctx,opt,time.ctime(),os.environ.get('CUDA_VISIBLE_DEVICES'))
 start=clock()
 b=LlamaCppBackend()
 try:
  okay=b.load_model(GgufLoadIntent(**opt))
  print('load',okay,clock()-start)
  if not okay:raise RuntimeError('load failed')
  os.environ['BENCH_PORT']=str(b._port);bench.BACKEND_HEADERS=b._auth_headers or {}
  procs=psutil.Process().children(recursive=True)
  cmd=[p.cmdline() for p in procs if 'llama-server' in p.name()]
  for c in cmd:
   for i,a in enumerate(c):
    if a=='--api-key':c[i+1]='REDACTED'
    elif a.startswith('--api-key='):c[i]='--api-key=REDACTED'
  print('effective',cmd)
  info=dict(options=opt,launch=cmd,load_seconds=clock()-start,visible=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=gpu())
  P(f'logs/{cfg}-{ctx}-config.json').write_text(json.dumps(info,indent=2))
  if probe:
   print(req('unsloth',make('What is two plus two?'),12,ctx,42));return
  if long:
   batch(cfg,'unsloth',ctx,work=('short',))
   longrun(cfg,'unsloth',0,[512,4096,16384,32768,65536,131072,261543])
  else:batch(cfg,'unsloth',ctx);checks(cfg,'unsloth')
 finally:
  print('unload',b.unload_model(),time.ctime())
if __name__=='__main__':
 cfg=sys.argv[1];ctx=int(sys.argv[2]);depth=int(sys.argv[3]) if len(sys.argv)>3 else None
 if ctx==262144 and not P('results/G2-4096-check-9.json').exists():
  with open('logs/split','a') as f:
   ret=subprocess.call([sys.executable,'-u','scripts/split.py'],stdout=f,stderr=subprocess.STDOUT)
  print('verified split test exit',ret)
 dual=len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))>1
 opt=setup(cfg,ctx,depth,dual,os.getenv('Q4_QUANT'))
 run(cfg,ctx,opt,ctx>4096,bool(os.getenv('Q4_PROBE')))
