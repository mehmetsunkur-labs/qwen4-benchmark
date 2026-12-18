import json,os,hashlib,subprocess,time,concurrent.futures as ft,pathlib as pl,sys,random,threading
P=pl.Path
repo="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF"
rev="3260a77d6f04ad2a5b227b1915b6a1d148140fad"
if not P('models/manifest.json').exists():
 subprocess.run(['curl','--retry','5','-fsSL',repo.replace('co/','co/api/models/')+'/revision/'+rev+'?blobs=true','-o','models/manifest.json'],check=True)
d=json.load(open('models/manifest.json'))
assert d['sha']==rev
variants=['UD-IQ4_XS','UD-Q4_K_M','UD-Q4_K_XL']
files=[x for v in variants for x in d['siblings'] if x['rfilename'].startswith(v+'/')]
assert len(files)==6
S=64*1024**2
def download(x):
 path=P('models')/x['rfilename'];path.parent.mkdir(exist_ok=True)
 sha=x['lfs']['sha256']; n=x['size']
 target=P('models')/(sha+'.part')
 done=P('models')/(sha+'.ok')
 if done.exists() and done.stat().st_size==n:
  if not path.exists():os.link(done,path)
  return
 url=repo+'/resolve/'+rev+'/'+x['rfilename']
 idx=target.with_suffix('.chunks')
 have=set(map(int,idx.read_text().split())) if idx.exists() and target.exists() else set()
 f=os.open(target,os.O_CREAT|os.O_RDWR,0o600)
 os.ftruncate(f,n)
 start=time.time(); total=0
 def piece(i):
  low=i*S;hi=min(low+S,n)-1
  tmp=str(target)+'.'+str(i);hdr=tmp+'.hdr'
  for tries in range(14):
   while P('logs/pause-download').exists(): time.sleep(2)
   res=subprocess.run(['curl','-fsSL','--connect-timeout','20','--max-time','450','--speed-limit','30000','--speed-time','60','--range',f'{low}-{hi}','--max-filesize',str(hi-low+1),'-D',hdr,'-o',tmp,url],capture_output=True)
   if res.returncode==0 and os.stat(tmp).st_size==hi-low+1 and f'content-range: bytes {low}-{hi}/{n}' in P(hdr).read_text().lower():
    with open(tmp,'rb') as fp:
     pos=low
     while b:=fp.read(1024**2):
      assert os.pwrite(f,b,pos)==len(b);pos+=len(b)
    os.remove(tmp);os.remove(hdr)
    return i
   print('retry',i,tries,res.returncode,res.stderr[:100],flush=True);time.sleep(min(60,2**tries)+random.random())
  raise Exception('failed '+str(i))
 print(time.ctime(),path,n,len(have),flush=True)
 with ft.ThreadPoolExecutor(int(os.getenv('WORKERS','12'))) as pool:
  jobs=[pool.submit(piece,i) for i in range((n+S-1)//S) if i not in have]
  for future in ft.as_completed(jobs):
   i=future.result();total+=min(S,n-i*S)
   with idx.open('a') as fh:print(i,file=fh)
   print(time.strftime('%T'),path.parent.name,'chunk',i,'%.1f%% %.2f MB/s'%((total+len(have)*S)/n*100,total/(time.time()-start)/1e6),flush=True)
 os.fsync(f);os.close(f)
 with target.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==sha
 target.rename(done);os.link(done,path);print(time.ctime(),'verified',path,flush=True)
for x in files: download(x)
