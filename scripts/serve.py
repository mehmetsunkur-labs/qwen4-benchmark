"""Launch Unsloth's prebuilt server with the effective options from this host."""
import argparse,os,json,secrets,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--context',type=int,choices=(4096,262144),default=4096)
p.add_argument('--port',type=int,default=18081)
p.add_argument('--dry-run',action='store_true',help='Print the resolved command and exit')
a=p.parse_args()
if not 1024 <= a.port <=65535: p.error('Choose a port in 1024..65535')
cfg='F' if a.context==4096 else 'FL'
root=Path.cwd()
data=json.loads((root/'logs'/f'{cfg}-{a.context}-config.json').read_text())
# The recorded launch used the original install path; map it to this checkout.
recorded=str(Path(data['launch'][0][0]).parents[3])
data['launch'][0]=[x.replace(recorded,str(root)) for x in data['launch'][0]]
# Configs name GPUs as G3090/G3060; env.sh resolves those to UUIDs.
data['visible']=','.join(os.environ.get(g) or g for g in data['visible'].split(','))
cmd=data['launch'][0][:]
os.environ.update(CUDA_VISIBLE_DEVICES=data['visible'],GGML_CUDA_HC_PROMPT_FUSE='1',GGML_CUDA_MMQ_FIXUP_FAST='1',LD_LIBRARY_PATH=str(root/'home/.unsloth/llama.cpp/build/bin')+':/usr/local/lib/ollama/cuda_v13')
if a.dry_run:
 print('CUDA_VISIBLE_DEVICES='+data['visible'],*cmd);raise SystemExit
available=int(subprocess.check_output(['nvidia-smi','-i',data['visible'],'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
if available<21800+(1550 if cfg=='FL' else 0):raise SystemExit('The RTX 3090 is busy. Retry when its memory is free.')
key=root/'home'/'benchmark-api.key'
if not key.exists():
 with open(os.open(key,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'w') as f:f.write(secrets.token_urlsafe(32)+'\n')
cmd[cmd.index('--api-key-file')+1]=str(key)
cmd[cmd.index('--port')+1]=str(a.port)
cmd[cmd.index('--alias')+1]='qwen4-local'
cmd+=['--host','127.0.0.1','--no-webui']
print(f'Local API on http://127.0.0.1:{a.port}/v1, model qwen4-local. Read the bearer token from {key}.')
os.execv(cmd[0],cmd)
