import sys,glob
backend=glob.glob("venv/lib/python*/site-packages/studio/backend")[0]
sys.path[:0]=[backend,backend+'/utils/models']
import gguf_metadata as m
for p in glob.glob('models/*.gguf')+glob.glob('models/*/*00001*.gguf'):
 print(p,m.read_gguf_general_metadata(p),m.read_gguf_context_length(p),m.read_gguf_nextn_predict_layers(p))
 if t:=m.read_gguf_chat_template(p):open('logs/'+p.split('/')[-1]+'.template','w').write(t)
