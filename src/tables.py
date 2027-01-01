"""Typeset the empirical table bodies from the frozen electronic annex."""
import csv, io, hashlib, sys, zipfile
from pathlib import Path
R=Path(sys.argv[1])
T=R/'numbers'
T.mkdir()
(R/'review').mkdir()
Z=zipfile.ZipFile(Path(__file__).resolve().parents[1]/'data/Supplementary_tables.zip')
def source(name): return Z.read(name)
def csvout(name,heads,rows):
    with (R/'review'/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(heads);w.writerows(rows)
cache={}
def data(key):
    if key not in cache:
        rows=csv.DictReader(io.StringIO(source(key+'.csv').decode('utf-8-sig')))
        cache[key]=[dict(d,_key=key,_i=i) for i,d in enumerate(rows,1)]
    return cache[key]
def get(key,**f):
    hits=[d for d in data(key) if all(d[k]==v for k,v in f.items())]
    if len(hits)!=1:raise ValueError((key,f,len(hits)))
    return hits[0]
effects=data('claim_register')
assert len(effects)==482 and sum(d['tier']=='primary' for d in effects)==4
assert sum(d['classification']=='unresolved' for d in effects)==86
C={d['contrast']:d for d in effects}
for k,d in C.items():
    g=get('tables/effects',contrast=k,scale='absolute')
    for a,b in [('estimate','estimate'),('lo95','pointwise_low'),('hi95','pointwise_high')]:
        assert abs(float(g[a])-float(d[b]))<1e-10
# One line per displayed data cell, preserving source order and exact values.
cells=[]; rows=[]; row=0; col=0
def start(key):
    global title,rows,row,col
    title=key;rows=[];row=0;col=0
def fmt(d,k,p=2,factor=1,signed=False):
    global col
    x=d[k]
    if not x:
        assert d.get('reason')=='no discrete truth'
        y='NA'
    else:
        val=float(x)*factor
        y=format(val,('+' if signed else '')+'.'+str(p)+'f')
        if float(y)==0 and '-' in y:y=y.lstrip('-')
    col+=1
    cells.append([title,row+1,col,d['_key']+'.csv',d['_i'],d.get('claim_id',''),k,x,factor,y])
    return '$'+y+'$' if y!='NA' else 'NA'
def pct(d,k,p=1):return fmt(d,k,p,100)
def ci(d,a,b,p=2):return '['+fmt(d,a,p)+', '+fmt(d,b,p)+']'
def new(*vals,rule=False):
    global row,col
    rows.append(' & '.join(vals)+r' \\' + (r'\addlinespace[3pt]' if rule else ''))
    row+=1;col=0
def save():
    (T/(title+'.tex')).write_text('\n'.join(rows)+'\n')
def raw(s,m='M2',ph='test',mask='ALL',policy='I2'):
    return get('analysis/raw_forecasts',scenario=s,policy='shared' if m=='C0' else policy,model=m,phase=ph,mask=mask)
def desc(s,v,ph='test',level='element',mask='ALL'):
    return get('tables/descriptives',scenario=s,setting='B',split='F',phase=ph,mask=mask,level=level,variable=v)
ss=['S1','S2','S3','S4']
start('primary')
for s in ss[:2]:
    for a,b in [('M2','M1'),('M3','M2')]:
        d=C[f'{s}_I2_{a}_{b}_ALL']
        new(s,a+' $-$ '+b,fmt(d,'estimate',3,1,True),fmt(d,'mcse',3),ci(d,'directional_low','directional_high',3),fmt(d,'relative',2,1,True),fmt(d,'wins',0),rule=a=='M3' and s=='S1')
save()
start('primaryDetail')
for s in ss[:2]:
    for k in ['M2_M1','M3_M2']:
        d=C[s+'_I2_'+k+'_ALL']
        e=get('tables/effects',contrast=d['contrast'],scale='absolute')
        new(s,k.replace('_',' $-$ '),fmt(e,'sd'),fmt(e,'median'),ci(e,'q25','q75'),ci(e,'lo95','hi95'),ci(e,'wilson_low','wilson_high',3))
save()
start('absolute')
for s in ss[:2]:
    for m in ['C0','M1','M2','M3']:
        d=raw(s,m)
        new(s,m,fmt(d,'mean_y_h'),fmt(d,'crps_h'),fmt(d,'crps_skill',3),fmt(d,'bias_h'),fmt(d,'mae_h'),fmt(d,'wape_pct',1),fmt(d,'brier',4),fmt(d,'brier_skill',3),rule=m=='M3' and s=='S1')
save()
start('support')
for ph in ['train','validation','test','early','late']:
    d=get('analysis/c4_support',split='F',phase=ph)
    new(ph.capitalize(),fmt(d,'C4',0)+' / '+fmt(d,'all_rows',0),pct(d,'share',2),fmt(d,'nonempty',0),fmt(d,'empty',0),fmt(d,'sparse',0),fmt(d,'events',0),pct(d,'family_event_rate',2),pct(d,'pooled_event_rate',2))
save()
start('coverage')
for ph in ['validation','test','early','late']:
    for mask in ['ALL','C4']:
        d=raw('S2','M2',ph,mask)
        new(ph.capitalize(),mask,fmt(d,'n_families',0),fmt(d,'crps_h'),pct(d,'coverage80',2),fmt(d,'width80_h'),fmt(d,'interval_score80_h'),pct(d,'low_miss',2),pct(d,'high_miss',2),rule=mask=='C4' and ph!='late')
save()
start('controls')
for key,lab in [('B','Matched base'),('N','Direct terms off'),('W','Quarter strength'),('C','Count noise'),('L','Severity noise'),('A','Earlier fit'),('two','Two spreads')]:
    vals=[]
    for s in ss[:2]:
        for pair in ['M2_M1','M3_M2']:
            mid={'B':'N_F_I2_one','A':'B_A_I2_one','two':'B_F_I2_two'}.get(key,key+'_F_I2_one')
            d=get('analysis/changes',contrast=s+'_change_'+mid+'_'+pair,scale='absolute')
            vals.append(fmt(d,'matched_CD' if key=='B' else 'matched_AB',3,1,True))
    new(lab,*vals)
save()
for typ in ['variant','extra','context']:
    start(typ)
    if typ=='variant':
        keys=[(v+'_'+pair,v.split('_')[0]+(' (A)' if '_A_' in v else ' (two)' if 'two' in v else '')+' '+pair.replace('_',' $-$ ')) for v in ['N_F_I2_one','W_F_I2_one','C_F_I2_one','L_F_I2_one','B_A_I2_one','B_F_I2_two'] for pair in ('M2_M1','M3_M2')]
    if typ=='extra':
        keys=[('I2_'+k+'_ALL',k.replace('_',' $-$ ')) for k in ['M1_M0','M1R_M1','M2_M1R','M3_M1R','M4_M2','M6_M5']]+[('information_M2','I1 $-$ I2 (M2)')]+[('I1_'+k+'_ALL','I1 '+k.replace('_',' $-$ ')) for k in ['M2_M1','M3_M2','M2S_M2','M4S_M4']]
    if typ=='context':
        keys=[('I2_'+k+'_ALL',k.replace('_',' $-$ ')) for k in ['M2_M1','M3_M2','M4_M2','M6_M5']]
    for key,lab in keys:
        vals=[]
        for s in (ss[2:] if typ=='context' else ss[:2]):
            d=C[s+'_'+key]
            vals.extend([fmt(d,'estimate',3,1,True),ci(d,'pointwise_low','pointwise_high',5 if key=='I2_M4_M2_ALL' and s=='S1' else 3)])
        new(lab,*vals)
    save()
start('matched')
for key,label in [('change_B_A_I2_one','Early fit'),('change_B_F_I2_two','Two spreads'),('N_F_I1_one','I1 null')]:
    for pair in ['M2_M1','M3_M2']:
        vals=[]
        for s in ss[:2]:
            d=C[s+'_'+key+'_'+pair]
            vals.extend([fmt(d,'estimate',3,1,True),ci(d,'pointwise_low','pointwise_high',3)])
        new(label,pair.replace('_',' $-$ '),*vals)
save()
start('signal')
for s in ss[:2]:
    for v in ['B','N','W','C','L']:
        d=get('analysis/matched_generators',scenario=s,setting=v)
        new(s,v,*[fmt(d,k,3) for k in ['log_direct_sd','ratio_90_10','cv_median','all_signal_fraction']],rule=s=='S1' and v=='L')
save()
start('risk')
for s in ss:
    for mask in (['ALL','C4'] if s=='S2' else ['ALL']):
        d=raw(s,'M2','test',mask)
        maps=[get('analysis/common_risk',scenario=s,mask=mask,model='M2',method=m) for m in ('raw','train_iso','val_iso')]
        assert abs(float(d['brier'])-float(maps[0]['brier']))<1e-12
        new(s,mask,pct(d,'event_rate',2),pct(d,'p_mean',2),fmt(d,'brier',5),fmt(d,'brier_skill',3),*[fmt(v,'brier',5) for v in maps[1:]])
save()
start('threshold')
for k in ['Q80','A100','T0','A120','Q95']:
    vals=[]
    for s in ss[:2]:
        d=get('tables/risk',scenario=s,setting='B',split='F',policy='I2',dispersion='one',model='M2',phase='test',mask='ALL',threshold=k,method='raw',cohort='unconditional')
        if s=='S1':vals.extend([fmt(d,'q'),fmt(d,'multiplier'),fmt(d,'tau_h',4)])
        vals.extend([pct(d,'event_rate',2),fmt(d,'brier',5),fmt(d,'brier_skill',3)])
    new(k,*vals)
save()
start('calibration')
for s in ss:
    for m in ['M1','M2','M3','M4']:
        vals=[]
        for method in ['train_iso','val_iso']:
            d=C[f'{s}_{m}_{method}_raw_ALL']
            vals.extend([fmt(d,'estimate',5,1,True),ci(d,'pointwise_low','pointwise_high',5)])
        new(s,m,*vals,rule=m=='M4' and s!='S4')
save()
start('clusters')
for s in ss:
    vals=[fmt(get('tables/cluster_counts',scenario=s,split='F',policy='I2',fit='final',k=str(k)),'count',0) for k in range(1,7)]
    for ph in ['train','test']:vals.append(fmt(desc(s,'I2_recovery_ari',ph,'cluster'),'estimate',3))
    vals.append(fmt(desc(s,'I2_stability_ari_mean','train','stability'),'estimate',3))
    new(s,*vals)
save()
start('purity')
for ph in ['train','validation','test','early','late']:
    d=desc('S2','I2_c4_purity',ph,'cluster')
    new(ph.capitalize(),fmt(d,'n_families',0),*[fmt(desc('S2','I2_'+k,ph,'cluster'),'estimate',3) for k in ['c4_concentration','c4_purity','nearest_mean','outside_rate','recovery_ari']])
save()
start('profile')
for s in ss:
    for ph in ['train','validation','test']:
        fields=['avg_age','frac_B','H','N','mean_y','median_y','q75_y','zero_rate']
        new(s,ph.capitalize(),*[fmt(desc(s,k,ph),'estimate',3 if k=='zero_rate' else 2) for k in fields],fmt(desc(s,'zero_rate',ph,'aircraft'),'estimate',3),rule=ph=='test' and s!='S4')
save()
start('plan')
for ph in ['validation','month61','test','early','late']:
    for mask in ['ALL','C4']:
        vals=[]
        for f in ['h-H','E_lag-E','nominal-actual']:
            d=get('tables/plan_error',scenario='S2',split='F',phase=ph,mask=mask,field=f)
            vals.extend(fmt(d,k,3) for k in ['mean_error','mae'])
        new('Month 61' if ph=='month61' else ph.capitalize(),mask,*vals,rule=mask=='C4' and ph!='late')
save()
for group in ['shift','forecast']:
    start(group)
    for s,ph,mask in ([('S2',p,'C4') for p in ('validation','test')] if group=='shift' else [(n,'test','ALL') for n in ss]):
        for m in ['C0','M0','M1','M1R','M2','M3','M4','M5','M6']:
            d=raw(s,m,ph,mask)
            new(s if group=='forecast' else ph.capitalize(),m,fmt(d,'crps_h'),fmt(d,'bias_h'),fmt(d,'mae_h'),pct(d,'coverage80',1),fmt(d,'width80_h',1),fmt(d,'interval_score80_h',1),fmt(d,'brier',4),fmt(d,'brier_skill',3),rule=m=='M6')
    save()
csvout('table_cells.csv',['tex_fragment','display_row','numeric_position','evidence_csv','row_after_header','claim_id','field','original','multiplier','printed'],cells)
assert len(cells)==1324
print(len(cells),'cells in',len(list(T.glob('*.tex'))),'empirical tables')
