from bench import *
port=int(sys.argv[1])
for length in [512,4096,16384,32768,65536,131072,261543]:
 for rep in range(5):
  start=clock();p,code=archive(port,length,rep)
  print(length,rep,len(p),code,round(clock()-start,2))
