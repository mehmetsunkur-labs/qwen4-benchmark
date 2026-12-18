import csv,math
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
root=Path('report')
def rows(f):
 with (root/f).open() as h:return list(csv.DictReader(h))
m={d['config']:d for d in rows('matrix.csv')}
l={(d['configuration'],int(d['workload'][7:])):d for d in rows('long-context.csv')}
def n(k,f):return float(m[k][f])
def long(c,i,f):return float(l[c,i][f])
AA='AA';F='F';O='AL';U='FL'
ink='#142D3B';muted='#486271';teal='#007D72';blue='#4662AC';grid='#DEEAED';paper='#F7FAFB';dim='#9DB0B9'
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.axisbelow':True,'xtick.color':muted,'ytick.color':ink,'font.size':9,'pdf.fonttype':42})
def page(index,title,sub):
 fig=plt.figure(figsize=(10.5,11.7),facecolor='white')
 def txt(x,y,s,col=ink,size=10,weight='normal',**kw):
  fig.text(x,y,s,color=col,fontsize=size,weight=weight,va='center',**kw)
 txt(.066,.955,'LOCAL INFERENCE     /     QWEN4-35B-A3B',teal,10,'bold')
 txt(.933,.955,'18 DEC 2026      /      %02d'%index,muted,9,ha='right')
 txt(.065,.902,title,ink,23,'bold')
 txt(.066,.863,sub,muted,10.7)
 txt(.066,.036,'Ubuntu 24.04    •    RTX 3090 24 GiB    •    RTX 3060 Laptop 6 GiB    •    Core i7-12700H    •    62 GiB RAM',muted,8)
 return fig,txt
def table(fig,txt,top,heads,xs,data,highlight=-1,step=.032):
 for i,(h,x) in enumerate(zip(heads,xs)):txt(x,top,h,muted,8,'bold',ha='right' if i else 'left')
 for j,row in enumerate(data):
  y=top-step*(j+1)
  if j%2==0 or j==highlight:
   fig.add_artist(plt.Rectangle((.062,y-step*.49),.876,step*.98,transform=fig.transFigure,zorder=-1,color='#DDF4ED' if j==highlight else paper,lw=0))
  for i,(s,x) in enumerate(zip(row,xs)):txt(x,y,s,teal if j==highlight else ink,9.2,'bold' if j==highlight else 'normal',ha='right' if i else 'left')
def legend(ax):
 ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,handlelength=1.5,borderaxespad=0,fontsize=9)
def page1(pdf):
 ratio=n(F,'score')/n(AA,'score');secs=n(AA,'total_wall_s')-n(F,'total_wall_s')
 fig,t=page(1,'One RTX 3090 gave the fastest overall result',f'Unsloth UD-IQ4_XS with four draft tokens ran at {ratio:.2f}× the Ollama score and saved {secs:.1f} s over 20 requests.')
 t(.066,.804,'Generation speed with a 4,096-token context',ink,13,'bold')
 t(.932,.804,'MEDIAN TOKENS / SECOND',muted,8,'bold',ha='right')
 ax=fig.add_axes([.185,.578,.72,.171]);y=np.arange(4)
 for c,dy,color,label in [(AA,-.17,blue,'Ollama Q4_K_M'),(F,.17,teal,'Unsloth UD-IQ4_XS')]:
  a=[n(c,k) for k in ['short','code','reason','prose']]
  ax.barh(y+dy,a,height=.28,color=color,label=label)
  for j,v in enumerate(a):ax.text(v+4,j+dy,f'{v:.1f}',color=color,va='center',fontsize=9,weight='bold')
 ax.set_yticks(y,['Short','Code','Math tutorial','Prose']);ax.set_xlim(0,335);ax.invert_yaxis();ax.xaxis.grid(color=grid)
 ax.tick_params(length=0,pad=6);legend(ax)
 t(.066,.514,'Which configuration to use',ink,13,'bold')
 t(.066,.483,'The score gives equal weight to the four workloads. Latency is the median time to the first visible text.',muted,9.3)
 labels=[('AA','Ollama  ·  Q4_K_M'),('B','Unsloth  ·  same Ollama file'),('C','UD-Q4_K_M  ·  auto'),('D','UD-IQ4_XS'),('E','UD-IQ4_XS'),('F','UD-IQ4_XS'),('G','UD-IQ4_XS  ·  auto fit'),('G2','UD-IQ4_XS  ·  forced split'),('H','UD-Q4_K_XL')]
 data=[]
 for (c,label),depth in zip(labels,['4','4','3','Off','2','4','4','4','4']):
  data.append([label,'Both' if c=='G2' else '3090',depth,f"{n(c,'score'):.1f}",f"{n(c,'median_ttft_ms'):.0f} ms",f"{n(c,'total_wall_s'):.1f} s",f"{n(c,'gpu_tpj'):.2f}"])
 table(fig,t,.445,['Runtime or weights','GPU¹','MTP','Score','Latency','20 calls','Tokens/J²'],[.073,.425,.51,.60,.705,.808,.925],data,5,.0319)
 t(.067,.116,'¹ GPU carrying model layers. Auto fit saw both cards and placed the model layers on the 3090.',muted,8.7)
 t(.067,.094,'² Estimated from sampled power on both GPU boards. CPU and other system power are excluded.',muted,8.7)
 t(.067,.072,'Five trials per workload. Short runs used 128 output tokens. The other three used 512. Model loading is excluded.',muted,8.7)
 pdf.savefig(fig);fig.savefig(root/'short.png',dpi=130);plt.close(fig)
def page2(pdf):
 lengths=[512,4096,16384,32768,65536,131072,261543]
 i=lengths[-1]
 fig,t=page(2,'Both setups handled a near-full context',f"At {i:,} input tokens, median time to first text fell from {long(O,i,'ttft_ms')/1000:.1f} to {long(U,i,'ttft_ms')/1000:.1f} seconds with Unsloth.")
 t(.066,.806,'Generation speed after processing the prompt',ink,13,'bold')
 t(.932,.806,'MEDIAN TOKENS / SECOND',muted,8,'bold',ha='right')
 ax=fig.add_axes([.11,.574,.797,.179])
 for c,color,label in [(O,blue,'Ollama Q4_K_M'),(U,teal,'Unsloth UD-IQ4_XS')]:
  a=[long(c,x,'stream_tps') for x in lengths]
  ax.plot(range(7),a,marker='o',ms=6,color=color,lw=2.5,label=label)
  for j,v in enumerate(a):ax.text(j,v+11,f'{v:.1f}',color=color,ha='center',va='center',weight='bold',fontsize=9)
 ax.set_ylim(0,245);ax.set_xlim(-.22,6.22);ax.set_xticks(range(7),[f'{v:,}' for v in lengths]);ax.yaxis.grid(color=grid);ax.tick_params(length=0,pad=7);legend(ax)
 t(.066,.508,'Prompt processing and total request time',ink,13,'bold')
 t(.066,.476,'Each pair shows Ollama first and Unsloth second. The context capacity stayed at 262,144 tokens.',muted,9.3)
 data=[]
 for length in lengths:
  def pair(k,d=1,scale=1):return '   /   '.join(f'{long(c,length,k)*scale:,.{d}f}' for c in (O,U))
  data.append([f'{length:,}',pair('prefill_tps',0),pair('ttft_ms',2,.001),pair('wall_s',2),pair('code_in_output',0)])
 table(fig,t,.434,['Input tokens','Prefill tok/s','First text (s)','Total (s)','Code found / 5'],[.073,.37,.575,.776,.925],data,6,.034)
 t(.066,.147,'How to read the results',ink,11,'bold')
 t(.066,.119,'Each of five synthetic archives contained a six-digit code near its midpoint. The table counts responses containing it.',muted,8.8)
 t(.066,.097,'The two runtimes received identical raw prompts, one request at a time, with a 512-token limit and Q4_0 KV cache.',muted,8.8)
 t(.066,.075,'The retrieval check measures a narrow skill. Use your own tasks to judge code correctness and writing quality.',muted,8.8)
 pdf.savefig(fig);fig.savefig(root/'long.png',dpi=130);plt.close(fig)
with PdfPages(root/'Qwen4-benchmark.pdf',metadata={'Title':'Qwen4 inference on the RTX 3090','Author':'Local benchmark'}) as pdf:
 page1(pdf);page2(pdf)
