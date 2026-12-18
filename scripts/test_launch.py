import json,os,signal,subprocess,time,urllib.request as u
from pathlib import Path
for ctx in (4096,262144):
 with open('logs/serve-'+str(ctx)+'.log','w') as out:
  p=subprocess.Popen(['./start.sh','--context',str(ctx)],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   for _ in range(200):
    if p.poll()!=None: raise Exception('server failed')
    try:
     if json.load(u.urlopen('http://127.0.0.1:18081/health',timeout=2))['status']=='ok':break
    except OSError:pass
    time.sleep(1)
   else:raise TimeoutError
   token=Path('home/benchmark-api.key').read_text().strip()
   def ask(url,body=None):
    request=u.Request('http://127.0.0.1:18081/'+url,data=json.dumps(body).encode() if body else None,headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
    return json.load(u.urlopen(request,timeout=180))
   props=ask('props')
   print(ctx,props.get('default_generation_settings',{}).get('n_ctx'))
   result=ask('v1/chat/completions',dict(model='qwen4-local',messages=[dict(role='user',content='Return just the number equal to 19+23.')],max_tokens=48,temperature=0,chat_template_kwargs=dict(enable_thinking=False,reasoning_effort='off')))
   print(ctx,result['choices'][0]['message']['content'][:70])
   assert '42' in result['choices'][0]['message']['content']
  finally:
   if p.poll()==None:p.terminate()
   try:p.wait(15)
   except subprocess.TimeoutExpired:p.kill();p.wait(10)
   time.sleep(3)
