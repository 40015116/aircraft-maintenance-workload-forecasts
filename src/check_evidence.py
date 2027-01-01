"""Check the archived independent rechecks against the compact annex. No sampling."""
import csv,io,math,zipfile
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parents[1]
if not __debug__:raise SystemExit('Run without -O')
z=zipfile.ZipFile(root/'data/Supplementary_tables.zip')
def get(name):
    return list(csv.DictReader(io.StringIO(z.read(name+'.csv').decode())))
def audit(name):
    with (root/'checks'/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
error=[]
def eq(x,y):
    err=abs(float(x)-float(y));error.append(err)
    assert math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-10),(x,y)
reg={r['contrast']:r for r in get('claim_register')}
tests=audit('paired_recheck')
assert len(tests)==len(set(d['contrast'] for d in tests))==482
for d in tests:
    r=reg[d['contrast']]
    assert d['direction']==r['classification']
    assert all(d[k]==r[k] for k in ('n','rows','tier','scenario','mask'))
    for a,b in [('mean','estimate'),('mcse','mcse'),('lo95','pointwise_low'),('hi95','pointwise_high'),
                ('screened_lower','screened_low'),('screened_upper','screened_high')]:eq(d[a],r[b])
    if d['tier']=='primary':
        eq(d['lo98_75'],r['directional_low']);eq(d['hi98_75'],r['directional_high'])
    if d['relative']:eq(d['relative'],r['relative'])
def extract(name):
    return [r for r in get('tables/'+name) if all(r[k]==v for k,v in
            dict(scenario='S2',setting='B',split='F',policy='I2',dispersion='one',threshold='T0',model='M2').items())]
def one(data,**kw):
    r,=[r for r in data if all(r[k]==v for k,v in kw.items())]
    return r
forecast,risk,bins=map(extract,('forecast_summary','risk','bins'))
des=get('tables/descriptives')
seen=Counter()
for d in audit('selected_rechecks'):
    m=d['metric'];ph=d['phase'];mask=d['mask'];method=d['method']
    keys='estimate','lo95','hi95'
    if m=='I2_stability_ari_mean':
        r=one(des,scenario=d['scenario'],variable=m,phase='train',setting='B',split='F',mask='ALL')
        seen['stability']+=1
    elif d['diagnostic']:
        cohort='unconditional' if d['diagnostic']=='PIT' else 'common_models'
        r=one(bins,phase=ph,mask=mask,method=method,diagnostic=d['diagnostic'],bin=d['bin'],cohort=cohort)
        tail='p' if m=='mean_p' else 'observed'
        keys=m,'lo95_'+tail,'hi95_'+tail
        seen['bins']+=1
    elif m=='brier' and ph=='test' and (method!='raw' or seen[mask]):
        r=one(risk,phase=ph,mask=mask,method=method,cohort='common_models')
        keys='brier','lo95_brier','hi95_brier';seen['common']+=1
    else:
        r=one(forecast,phase=ph,mask=mask,method=method,metric=m)
        seen['raw']+=1
        if m=='brier' and ph=='test':seen[mask]+=1
    assert d['valid_draws']=='10000' and d['planned']==r['n_planned']
    for k,v in zip(keys,('estimate','low','high')):eq(r[k],d[v])
    eq(r[keys[0]],d['source_value'])
assert seen==dict(stability=4,bins=40,common=6,raw=64,ALL=1,C4=1)
for phase,eligible,n,expected in [('validation',72,281,'40.96'),('test',100,3540,'41.01')]:
    r=one(forecast,phase=phase,mask='C4',method='raw',metric='wape_pct')
    assert (int(r['n_families']),int(r['n_rows']))==(eligible,n)
    assert format(float(r['estimate']),'.2f')==expected
print('PASS  482 paired records, 114 archived diagnostic intervals and two S2 C4 WAPE values')
print('Largest absolute difference against archived summary checks:',max(error))
