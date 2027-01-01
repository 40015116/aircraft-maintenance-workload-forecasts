"""Family pipeline. Fitting, calibration and evaluation use separate interfaces."""
from collections import defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path
import numpy as np
from .core import (digest,check,immutable,by_phase,jobs,T0,registered)
from .generate import generate,scoped,MONTH,ELEM
from .store import Store
from . import laws

def arrays(cols):
    return {k:immutable(v) for k,v in cols.items()}

def thaw(d):
    return dict(d,x=arrays(d['x']),worlds={s:arrays(w) for s,w in d['worlds'].items()},
                pit=immutable(d['pit']),truth=immutable(d['truth']) if d['truth'] is not None else None)

def _earlier_child(channel,args):
    """A fresh A-split process receives no F labels, disk paths or outcome stores."""
    from . import models
    from .dispatch import pools
    from threadpoolctl import threadpool_limits
    with channel, threadpool_limits(1):
        pools()
        view,hh,train,sub,prefix,stab=args
        check(all(j['split']=='A' and j['policy']=='I2' for j in sub))
        check(len(hh)==252 and all(len(v)==252 for v in train.values()))
        result=models.fit(arrays(view),immutable(hh),arrays(train),sub,prefix,stab)
        pools()
        channel.send(result)

def _earlier(*args):
    # The owning family worker waits, so the number of concurrently fitting
    # families is unchanged. The monitor includes this process in its RSS sum.
    import multiprocessing as mp
    ctx=mp.get_context('spawn')
    rx,tx=ctx.Pipe(duplex=False)
    proc=ctx.Process(target=_earlier_child,args=(tx,args))
    proc.start()
    tx.close()
    try:
        check(rx.poll(300),'earlier fit timeout')
        result=rx.recv()
        proc.join(30)
        check(proc.exitcode==0,'earlier fit failed')
        return result
    finally:
        rx.close()
        if proc.is_alive():
            proc.terminate()
            proc.join(5)

def forecast(f,x,labels,taus):
    from . import models
    js=jobs(f)
    out=dict(laws={},fits={},unavailable={},training={},identity=digest(f),tau=taus)
    key=itemgetter('split','policy')
    for (split,policy),it in groupby(sorted(js,key=key),key=key):
        sub=list(it)
        slices=by_phase(split)
        tr=slices['train']
        train={s:immutable(labels[s][:tr.stop]) for s in sorted({j['setting'] for j in sub})}
        if policy!='shared':
            view=scoped(x,policy)
            hh=immutable(x['H'][tr]) if policy=='I2' else None
            stab=split=='F' and policy=='I2' and f['route'] in 'HK'
            fit=_earlier if split=='A' else models.fit
            pred,diag=fit(view,hh,train,sub,int(f['prefix'],16),stab)
            check(set(pred)=={j['job'] for j in sub},'prediction keys')
            diag.update(view_digest=digest([view,hh]),fit_digest=digest([train,sub,diag]))
            out['fits'][split+policy]=diag
        for j in sub:
            name=j['job']
            if policy!='shared':
                d=pred[name]
                if d.get('reason'):
                    check(j['dispersion']=='two','unexpected missing law')
                    out['unavailable'][name]='stratum'
                    continue
                if j['dispersion']=='two':
                    for k in ('h','rate'):
                        check(np.array_equal(d[k],pred[j['mean_pair']][k]),'mean not inherited')
                par=[np.broadcast_to(d[k],(432,)) for k in ('h','rate','phi')]
                if j['isotonic_pair']=='1':
                    out['training'][name]=laws.training_law(*(v[tr] for v in par),T0)
            out['laws'][name]={}
            for phase in ('validation','test'):
                t=slices[phase]
                ts=taus if j['setting']=='B' and phase=='test' else dict(T0=T0)
                if policy=='shared':
                    law=laws.empirical(train[j['setting']],t.stop-t.start,ts)
                else:
                    law=laws.issue(*(v[t] for v in par),ts)
                law.update(month=MONTH[t],element=ELEM[t],issued_through=MONTH[t]-(policy!='I1'))
                out['laws'][name][phase]=law
    return out

def validate_raw(f,r):
    check(digest(f)==r['identity'])
    js=jobs(f)
    check(set(r['laws']).isdisjoint(r['unavailable']) and
          set(r['laws'])|set(r['unavailable'])=={j['job'] for j in js},'missing/extra job')
    check(set(r['training'])=={j['job'] for j in js if j['isotonic_pair']=='1'})
    for tr in r['training'].values():
        laws.validate_batch(arrays(tr),{'T0':T0},288,training=True)
    for j in js:
        name=j['job']
        if name in r['unavailable']:
            check(j['dispersion']=='two' and r['unavailable'][name]=='stratum')
            continue
        check(set(r['laws'][name])=={'validation','test'})
        for phase,d in r['laws'][name].items():
            t=by_phase(j['split'])[phase]
            check(np.array_equal(d['month'],MONTH[t]) and np.array_equal(d['element'],ELEM[t])
                  and np.array_equal(d['issued_through'],MONTH[t]-(j['policy']!='I1')),'issue keys')
            check(all(len(v)==(by_phase(j['split'])['train'].stop if k=='train' else t.stop-t.start)
                      and np.isfinite(v).all() for k,v in d.items()),'law length')
            a=arrays(d)
            laws.validate_batch({k:v for k,v in a.items() if k not in ('month','element','issued_through')},
                r['tau'] if j['setting']=='B' and phase=='test' else {'T0':T0},t.stop-t.start)
            check(((0<=a['q10'])&(a['q10']<=a['q50'])&(a['q50']<=a['q90'])&
                  (a['mu']>=0)&(a['T0']>=0)&(a['T0']<=1)).all(),'invalid forecast')

def isotonic(p,z,q):
    p,z,q=map(np.asarray,(p,z,q))
    check(p.ndim==z.ndim==q.ndim==1 and len(p)==len(z) and np.isin(z,[0,1]).all())
    check(((p>=0)&(p<=1)).all() and ((q>=0)&(q<=1)).all())
    x,ix,n=np.unique(p,return_inverse=True,return_counts=True)
    s=np.bincount(ix,weights=z).astype(int)
    a=int(s.sum())
    why=[r for r,b in [('iso_event',a<10),('iso_nonevent',len(p)-a<10),('iso_unique',len(x)<5)] if b]
    r=dict(n_training=len(p),n_events=a,n_nonevents=len(p)-a,n_unique=len(x),
           eligible=not why,reason='|'.join(why))
    if why: return r,None,None
    blocks=[]
    for events,c in zip(s,n):
        blocks.append([int(events),int(c),1])
        while len(blocks)>1 and blocks[-2][0]*blocks[-1][1]>blocks[-1][0]*blocks[-2][1]:
            b=blocks.pop()
            blocks[-1]=[v+w for v,w in zip(blocks[-1],b)]
    fit=np.array([e/w for e,w,m in blocks for _ in range(m)])
    check((np.diff(fit)>=0).all())
    return r,np.interp(q,x,fit),dict(knots=x,fitted=fit)

def refined_probs(d,tau,ordering=False):
    p=np.array(d['T0'],copy=True)
    idx=np.flatnonzero(np.min(abs(p[:,None]-np.arange(1,5)/5),axis=1)<=1e-8)
    if ordering:
        order=np.argsort(p)
        near=np.flatnonzero(np.diff(p[order])<=2e-8)
        idx=np.unique(np.r_[idx,order[near],order[near+1]])
    if len(idx):
        pp=laws.refine_tail(d,tau,idx)
        check(np.max(abs(pp-p[idx]))<=1e-8)
        p[idx]=pp
    return p

def calibration_inputs(raw):
    # Re-evaluate all probabilities that can affect isotonic knots, order,
    # interpolation or bin membership, before exposing any event labels.
    def precise(d):
        law=arrays(d)
        p=laws.refine_tail(law,T0,range(len(law['T0'])))
        check(np.all(abs(law['T0']-p)<=1e-8),'calibration tail accuracy')
        return immutable(p)
    return {name:dict(train=precise(tr),validation=precise(raw['laws'][name]['validation']),
                      test=precise(raw['laws'][name]['test'])) for name,tr in raw['training'].items()}

def calibrate(f,inputs,events):
    check(set(events)=={'train','validation'} and len(events['train'])==288 and len(events['validation'])==72)
    data={}
    for name,d in inputs.items():
        m={}
        check(set(d)=={'train','validation','test'} and d['test'].shape==(72,))
        q=d['test']
        for part,method in [('train','train_iso'),('validation','val_iso')]:
            p=d[part]
            row,prob,knots=isotonic(p,events[part],q)
            row.update(scenario=f['scenario'],id=f['id'],model=name.split('/')[-1],fit_source=part)
            m[method]=dict(row=row,prob=prob,knots=knots)
        for v in m.values():
            v['row']['common_eligible']=all(a['row']['eligible'] for a in m.values())
        data[name]=m
    return data

def location(base,f,identity,taus):
    registered(f)
    return Store(Path(base)/(f['scenario'].lower()+f['id']),digest([identity,f,taus]))

def issue_family(base,f,identity,taus):
    store=location(base,f,identity,taus)
    data,dh=store.cached('data',lambda:generate(f))
    def build():
        d=thaw(data)
        return forecast(f,d['x'],{s:w['Y'][:288] for s,w in d['worlds'].items()},taus)
    r,rh=store.cached('raw',build,[dh])
    validate_raw(f,r)
    def calibration():
        y=np.array(data['worlds']['B']['Y'][:360])
        return calibrate(f,calibration_inputs(r),dict(train=y[:288]>T0,validation=y[288:]>T0))
    _,ch=store.cached('maps',calibration,[dh,rh])
    return [dh,rh,ch]

def reopen(base,f,identity,taus,h):
    st=location(base,f,identity,taus)
    r,rh=st.get('raw',h[:1])
    maps,ch=st.get('maps',h[:2])
    check(h[1:]==[rh,ch])
    validate_raw(f,r)
    return r,maps

def barrier(base,fs,identity,taus,hashes,name):
    check(len(fs)==len(hashes) and len(set(digest(f) for f in fs))==len(fs))
    st=Store(base,identity)
    def choose():
        records=[]
        for f,h in zip(fs,hashes):
            r,_=reopen(base,f,identity,taus,h)
            for j in jobs(f):
                key=j['job']
                if key in r["unavailable"]: records.extend((j,p,None) for p in ("validation","test"))
                for phase,d in r['laws'].get(key,{}).items():
                    records.append((j,phase,arrays(d)))
        empty=[]
        picks=laws.select(records,empty=empty)
        return dict(picks=picks,empty=empty,cohort={digest(f):h for f,h in zip(fs,hashes)})
    return st.cached(name,choose,[fs,hashes,taus])[1]

def score_family(base,f,identity,taus,h,wave):
    from .metrics import evaluate
    name,fs,hashes,bh=wave
    selection,actual=Store(base,identity).get(name,[fs,hashes,taus])
    check(actual==bh and selection['cohort'][digest(f)]==h,'unsealed cohort')
    st=location(base,f,identity,taus)
    r,maps=reopen(base,f,identity,taus,h)
    data,dh=st.get('data')
    check(dh==h[0],'data identity')
    picks=defaultdict(list)
    for job,phase,offset in selection['picks']:
        if job in r['laws']: picks[job,phase].append(offset)
    def build():
        return evaluate(f,thaw(data),r,maps,picks)
    return st.cached('score',build,[h,bh])[1]

