"""Force a real dual-GPU split on the Unsloth build using the F launch parameters."""
from bench import *
config=json.loads(P('logs/F-4096-config.json').read_text())
cmd=config['launch'][0][:]
cmd[cmd.index('--port')+1]='18081'
j=cmd.index('--api-key-file');del cmd[j:j+2]
cmd+=['--host','127.0.0.1','--split-mode','layer','--tensor-split','23,3','--no-webui']
config['launch']=[cmd]
env=dict(os.environ,LD_LIBRARY_PATH=os.environ['UNSLOTH_HOME']+'/llama.cpp/build/bin:/usr/local/lib/ollama/cuda_v13',CUDA_VISIBLE_DEVICES=os.environ['G3090']+','+os.environ['G3060'],GGML_CUDA_HC_PROMPT_FUSE='1',GGML_CUDA_MMQ_FIXUP_FAST='1')
config['visible']=env['CUDA_VISIBLE_DEVICES']
with open('logs/split-server.log','w') as log:
 t=clock();p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
 try:
  for _ in range(480):
   if p.poll()!=None:raise Exception('check logs/split-server.log')
   try:
    if get('18081/health',timeout=1)['status']=='ok':break
   except Exception:pass
   time.sleep(1)
  else:raise TimeoutError
  config.update(load_seconds=clock()-t,gpu=gpu())
  print(config)
  assert 'CUDA1 model buffer size' in P('logs/split-server.log').read_text()
  P('logs/G2-4096-config.json').write_text(json.dumps(config,indent=2))
  batch('G2');checks('G2','unsloth')
 finally:
  if p.poll()==None:p.terminate()
  p.wait(75)
