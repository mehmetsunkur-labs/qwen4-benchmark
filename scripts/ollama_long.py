from bench import *
print('starting Ollama large context')
batch('AL','ollama',262144,work=('short',))
longrun('AL','ollama',0,[512,4096,16384,32768,65536,131072,261543],reps=int(os.getenv('LONG_REPS','5')))
