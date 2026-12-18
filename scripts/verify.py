from pathlib import Path as P
from hashlib import file_digest
import json,sys
if 'ollama' in sys.argv:
 m=json.load(open('models/ollama/manifests/registry.ollama.ai/library/qwen4/latest'))
 files=[(P('models')/x['from'],x['digest'].split(':')[1]) for x in m['layers'] if 'from' in x]
else:
 m=json.load(open('models/manifest.json'))
 files=[(P('models')/x['rfilename'],x['lfs']['sha256']) for x in m['siblings'] if x['rfilename'].split('/')[0] in ('UD-IQ4_XS','UD-Q4_K_M','UD-Q4_K_XL')]
done=set()
for p,sha in files:
 st=p.stat()
 if (st.st_ino,sha) not in done:
  with open(p,'rb') as f:assert file_digest(f,'sha256').hexdigest()==sha
  done.add((st.st_ino,sha))
 print(sha,p,flush=True)
