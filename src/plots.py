"""Redraw all eight vector figures. Inputs are the publication tables only."""
import csv, io, sys, zipfile, math, collections
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

base=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
g=out/'figures'
g.mkdir()
z=zipfile.ZipFile(base/'data/Supplementary_tables.zip')
def table(name):
    data=z.read('tables/'+name+'.csv').decode('utf-8-sig')
    return list(csv.DictReader(io.StringIO(data)))
names={'1':'1','2':'2','3':'3','4':'S1','5b':'S2','5':'S3','6':'S4','7':'S5'}
models=['M1','M2','M3','M4']
cases=['S1','S2','S3','S4']
data=collections.defaultdict(list)
cache={}
links=[]
for link in table('chart_rows'):
    f=names[link['id'][1:]]
    name=link['table']
    if name not in cache: cache[name]=table(name)
    index=int(link['row_after_header'])
    d=cache[name][index-1]
    if f=='2' and d['phase'] not in ('train','validation','test'): continue
    if f in ['3','S2','S3','S5'] and d['model'] not in models: continue
    if f=='3' and d['mask'] not in ('ALL','C4'):continue
    if f=='S1' and d['contrast'] not in {
            s+'_change_'+v+'_F_I2_one_'+k for s in cases[:2]
            for v in 'NWCL' for k in ('M2_M1','M3_M2')}:continue
    data[f].append(d)
    links.append(('Supplement' if f.startswith('S') else 'Main',f,name,index))
assert len(links)==len(set(links))==522
with (out/'review/figure_map.csv').open('w',newline='',encoding='utf-8') as stream:
    w=csv.writer(stream)
    w.writerow(('document','figure','evidence_table','row_after_header'))
    w.writerows(links)

used=set()
def row(f,**kwargs):
    a,=[r for r in data[f] if all(r[k]==v for k,v in kwargs.items())]
    used.add(id(a))
    return a

blue,orange,green='#005C89','#B04408','#087364'
grey,ink='#526577','#152F45'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.0,'axes.labelsize':9.2,
 'axes.edgecolor':'#ABBAC5','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,
 'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
 'axes.linewidth':.6,'axes.axisbelow':True,'grid.linewidth':.5,'grid.color':'#D8E2EB'})
# Capture the data coordinates sent to the vector backend, before PDF rounding.
import json
def points(a):
    return [None if not math.isfinite(x) else float(x) for x in a]
def trace(fig,n):
    logs=[]
    for ax in fig.axes:
        logs.append(dict(
          xlim=points(ax.get_xlim()),ylim=points(ax.get_ylim()),
          xlabel=ax.get_xlabel(),ylabel=ax.get_ylabel(),title=ax.get_title(),
          lines=[(points(line.get_xdata()),points(line.get_ydata())) for line in ax.lines],
          segments=[[list(map(points,segment)) for segment in col.get_segments()] for col in ax.collections],
          bars=[points((p.get_x(),p.get_y(),p.get_width(),p.get_height())) for p in ax.patches],
          notes=[obj.get_text() for obj in ax.texts]))
    (out/'review'/('Figure'+n+'.json')).write_text(json.dumps(logs,allow_nan=False,ensure_ascii=True,separators=(',',':'))+'\n')
def save(fig,n):
    trace(fig,n)
    fig.savefig(g/('Figure'+n+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def v(d,*keys):return tuple(float(d[k]) for k in keys)
def mark(ax,y,triplet,j=0):
    x,l,h=triplet
    c=(blue,orange,green)[j]
    assert l<=x<=h
    ax.plot([l,h],[y,y],lw=1.55,color=c)
    ax.plot(x,y,('o','D','^')[j],ms=6,color=c,mec='white',mew=.6)
def legend(fig,labels,loc=.0,lines=False):
    handles=[Line2D([],[],color=c,marker=m,ms=5,lw=1.05 if lines else 0)
             for c,m in zip((blue,orange,green),'oD^')]
    fig.legend(handles[:len(labels)],labels,loc='lower center',bbox_to_anchor=(.5,loc),
               ncol=len(labels),handletextpad=.25,columnspacing=1.25,fontsize=9)
def backdrop(ax):
    ax.grid(axis='x')
    ax.spines['left'].set_visible(False)
    ax.axvline(0,color=grey,ls='--',lw=.85)

fig,ax=plt.subplots(figsize=(6.6,2.36))
fig.subplots_adjust(left=.19,right=.97,top=.96,bottom=.28)
backdrop(ax)
labs=[]
for i,d in enumerate(data['1']):
    used.add(id(d))
    x,l,h,ll,hh=v(d,'difference_h','lower95_h','upper95_h','lower98_75_h','upper98_75_h')
    y=3-i
    c=(blue,orange)[i%2]
    ax.hlines(y,ll,hh,color=c,lw=1.2)
    ax.hlines(y,l,h,color=c,lw=4.5)
    ax.plot(x,y,'o' if i%2==0 else 'D',color='white',mec=c,ms=4)
    ax.text(hh+1,y,f'{x:+.2f}'.replace('-','−'),va='center',size=8.5,color=c)
    labs.append(d['scenario']+'   '+d['comparison'].replace('minus','−'))
ax.set(yticks=range(3,-1,-1),yticklabels=labs,xlim=(-37,18),ylim=(-.5,3.5),
       xlabel='Difference in mean CRPS (labour h)')
save(fig,'1')

fig,ax=plt.subplots(figsize=(6.6,2.5))
fig.subplots_adjust(left=.12,right=.99,top=.97,bottom=.23)
ax.grid(axis='y')
for i,ph in enumerate(('train','validation','test')):
    d=row('2',phase=ph,variable='prevalence')
    b=row('2',phase=ph,variable='count')
    assert d['n_rows']==b['n_rows'] and math.isclose(100*float(b['estimate']),float(d['n_rows']))
    x,l,h=v(d,'estimate','lo95','hi95')
    col=(blue,blue,orange)[i]
    ax.bar(i,x,color=col,width=.51)
    ax.errorbar(i,x,yerr=[[x-l],[h-x]],capsize=4,color=ink,lw=1.1)
    ax.text(i,h+.018,format(x,'.2%'),ha='center',color=col,weight='bold')
    ax.text(i,-.145,f"{int(d['n_rows']):,} rows",ha='center',transform=ax.get_xaxis_transform(),size=8)
ax.set(xticks=range(3),xticklabels=['Training','Validation','Test'],ylabel='C4 fraction',ylim=(0,.615))
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
save(fig,'2')

fig,axes=plt.subplots(1,3,figsize=(6.6,2.8),sharey=True)
fig.subplots_adjust(left=.07,right=.978,top=.94,bottom=.3,wspace=.21)
for i,(ax,key,suffix,label) in enumerate(zip(axes,['coverage','width_h','interval_score_h'],
                ['cov','width','score'],['Coverage','Width (labour h)','Interval score (labour h)'])):
    ax.grid(axis='x')
    ax.set_xlabel(label)
    ax.set(yticks=range(3,-1,-1),yticklabels=models,ylim=(-.48,3.48))
    if not i:
        ax.axvline(.80,ls='--',color=grey,lw=1)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    for j,m in enumerate(models):
        for k,mask in enumerate(('ALL','C4')):
            mark(ax,3-j+.14-k*.28,v(row('3',model=m,mask=mask),key,'lo95_'+suffix,'hi95_'+suffix),k)
    ax.margins(x=.115)
legend(fig,['All rows','C4 rows'])
save(fig,'3')

fig,axes=plt.subplots(1,2,figsize=(6.6,2.9),sharey=True)
fig.subplots_adjust(left=.20,right=.974,top=.88,bottom=.30,wspace=.14)
for ax,pair in zip(axes,['M2_M1','M3_M2']):
    backdrop(ax)
    ax.set_title(pair.replace('_',' − '),size=10,weight='bold')
    ax.set(yticks=range(3,-1,-1),yticklabels=['Direct terms off','Quarter strength','Count noise','Severity noise'],
           ylim=(-.45,3.45),xlabel='Change in gap (labour h)')
    for j,k in enumerate('NWCL'):
        for i,s in enumerate(cases[:2]):
            d=row('S1',contrast=f'{s}_change_{k}_F_I2_one_{pair}')
            assert int(d['n_families'])==40
            mark(ax,3-j+.135-i*.27,v(d,'estimate','lo95','hi95'),i)
    if pair=="M3_M2": ax.set_xticks([-12,-9,-6,-3,0])
    ax.margins(x=.09)
legend(fig,['S1 (40 families)','S2 (40 families)'])
save(fig,'S1')

def panels(pit=False):
    fig,axes=plt.subplots(4,4,figsize=(7.2,6.5 if pit else 7.82))
    fig.subplots_adjust(left=.11,right=.985,top=.94,bottom=.10 if pit else .178,
                        hspace=.31 if pit else .69,wspace=.18)
    for i,axs in enumerate(axes):
        for j,ax in enumerate(axs):
            ax.grid(axis='y')
            ax.set(xticks=[0,.5,1],xlim=(0,1),yticks=[0,.2,.4] if pit else [0,.5,1],
                   ylim=(0,.4) if pit else (-.023,1.023))
            ax.tick_params(labelsize=7.7,pad=2,labelleft=j==0,labelbottom=i==3)
            if i==0:ax.set_title(models[j],weight='bold',size=10)
            if j==0:ax.set_ylabel(cases[i],rotation=0,weight='bold',labelpad=11,va='center')
            if pit: ax.axhline(.10,color=ink,ls='--',lw=.8,zorder=3)
            else:ax.plot([0,1],[0,1],color=grey,lw=.9,ls='--')
    fig.text(.013,.53,'Bin mass' if pit else 'Observed event fraction',va='center',rotation=90,size=10)
    return fig,axes

for f,methods,labels in [('S2',['raw'],['Raw']),('S3',['raw','train_iso','val_iso'],
                                                   ['Raw','Training map','Validation map'])]:
    fig,axes=panels()
    for i,s in enumerate(cases):
        for j,m in enumerate(models):
            ax=axes[i,j]
            for h,method in enumerate(methods):
                ds=[row(f,scenario=s,model=m,method=method,bin=str(k)) for k in range(1,6)]
                counts=[int(d['n_rows']) for d in ds]
                assert sum(counts)==7200
                col=(blue,orange,green)[h]
                x=[];y=[]
                for n,d in zip(counts,ds):
                    if not n:
                        x.append(np.nan);y.append(np.nan)
                        continue
                    a,b,l,r,u,w=v(d,'mean_p','observed_rate','lo95_p','hi95_p','lo95_observed','hi95_observed')
                    x.append(a);y.append(b)
                    ax.hlines(b,l,r,color=col,lw=.9,clip_on=False)
                    ax.vlines(a,u,w,color=col,lw=.9)
                ax.plot(x,y,marker='oD^'[h],ms=3.35,lw=1,color=col,mec='white',mew=.25,clip_on=False)
                ax.text(.5,-.06-.114*h-(.128 if i==3 else 0),' '.join(map(str,counts)),
                        fontsize=6.75,ha='center',va='top',transform=ax.transAxes,color=col)
    fig.text(.55,.058 if f=='S3' else .078,'Mean forecast probability',ha='center',size=10)
    if f=='S3':legend(fig,labels,.001,True)
    save(fig,f)

fig,ax=plt.subplots(figsize=(6.6,2.7))
fig.subplots_adjust(left=.08,right=.98,top=.98,bottom=.31)
ax.grid(axis='x')
ax.set(yticks=range(3,-1,-1),yticklabels=cases,xlabel='Adjusted Rand index',ylim=(-.51,3.51),xlim=(.22,1.02))
for i,s in enumerate(cases):
    for j,k in enumerate(('I2_recovery_ari','I2_stability_ari_mean')):
        d=row('S4',scenario=s,variable=k)
        y=3-i+.125-j*.25
        if i==3 and j==0:
            assert d['estimate']=='' and d['reason']=='no discrete truth'
            ax.text(.26,y,'NA   No discrete state',size=9,va='center',color=blue)
        else:mark(ax,y,v(d,'estimate','lo95','hi95'),j)
legend(fig,['Recovery on test rows','Stability under block deletion'])
save(fig,'S4')

fig,axes=panels(True)
for i,s in enumerate(cases):
    for j,m in enumerate(models):
        ax=axes[i,j]
        ds=[row('S5',scenario=s,model=m,bin=str(k)) for k in range(1,11)]
        assert sum(int(d['n_rows']) for d in ds)==7200
        for d in ds:
            a,b,y,l,h=v(d,'left','right','observed_rate','lo95_observed','hi95_observed')
            assert 0<=l<=y<=h<=.4
            x=(a+b)/2
            ax.bar(x,y,width=.91*(b-a),color=blue)
            ax.vlines(x,l,h,color=ink,lw=.95)
fig.text(.55,.026,'Randomised probability integral transform',ha='center',size=10)
save(fig,'S5')
assert len(used)==len(links)
print(len(links),'source rows for eight figures, including the explicit S4 NA')

