from bench import *
port=int(re.findall(' --port (\\d+)',P('logs/oa-smoke').read_text())[-1])
for _ in range(300):
 try:
  if get(f'{port}/health')['status']=='ok':break
 except Exception:pass
 time.sleep(2)
fixture(port)
batch('A','ollama')
