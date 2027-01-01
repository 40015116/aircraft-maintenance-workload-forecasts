"""Evaluator. Test labels, truth and post-month masks stay on this side."""
from collections import defaultdict
import numpy as np
from . import laws, models
from .core import check,by_phase,jobs,T0,digest,rows,DES
from .pipeline import arrays,refined_probs
from .inference import classify
from .report import schedules,reconcile

def masks(x,truth,sc,train):
    cov=np.stack([x['E'],x['D'],np.maximum(x['P']-1,0)],axis=1)
    mu=cov[train].mean(0)
    sd=cov[train].std(0)
    active=np.ptp(cov[train],axis=0)>0
    z=np.divide(cov-mu,sd,out=np.zeros_like(cov),where=active).mean(1)
    m=dict(ALL=np.ones(len(z),bool),OBS=(z>=np.quantile(z[train],.75))&active.any())
    if sc=='S2':
        check(np.shape(truth)==(432,) and np.isin(truth,['C1','C2','C3','C4']).all())
        m['C4']=truth=='C4'
    return m,~active

def bins(v,events=None):
    n=10 if events is None else 5
    check(((v>=0)&(v<=1)).all())
    i=np.searchsorted(np.arange(1,n)/n,v,side='right')
    cnt=np.bincount(i,minlength=n)
    sums=np.bincount(i,weights=v,minlength=n)
    ev=np.bincount(i,weights=events,minlength=n) if events is not None else None
    for j in range(n):
        yield dict(diagnostic='PIT' if ev is None else 'reliability',bin=j+1,
                   left=j/n,right=(j+1)/n,n_rows=int(cnt[j]),
                   sum_p=None if ev is None else sums[j],n_events=None if ev is None else int(ev[j]))

def summaries(y,p,z,law=None,score=None,ix=None):
    check(len(y)>0 and len(y)==len(p)==len(z))
    r=dict(n_events=int(z.sum()),p_mean=p.mean(),event_rate=z.mean(),
           brier=np.mean((p-z)**2),calibration_error=np.mean(p-z))
    if law is not None:
        def avg(k): return np.mean(score[k][ix])
        diff=abs(law['q50'][ix]-y)
        r.update(n_zero=int((y==0).sum()),sum_y_h=y.sum(),sum_abs_median_error_h=diff.sum(),
                 mean_y_h=y.mean(),bias_h=np.mean(law['mu'][ix]-y),mae_h=diff.mean(),
                 wape_pct=100*diff.sum()/y.sum() if y.sum()>0 else None,
                 p_zero=law['p0'][ix].mean(),zero_rate=np.mean(y==0),crps_h=avg('crps'),
                 coverage80=avg('coverage'),width80_h=avg('width'),interval_score80_h=avg('interval_score'),
                 low_miss=avg('low_miss'),high_miss=avg('high_miss'))
    return r

def diagnostics(f,d,r,table,sets):
    x=d['x']
    ident=dict(scenario=f['scenario'],id=f['id'])
    for diag in r['fits'].values():
        models.recover(diag,d['truth'])
        for k in ('cluster_fit','cluster_state','cluster_phase','medoids','stability'):
            table[k].extend(diag[k])
    for setting,w in d['worlds'].items():
        M,V,L=(w[k][:288] for k in ('M','V','log_direct'))
        a,b=np.quantile(L,[.1,.9])
        q,m,h=np.quantile(np.sqrt(V)/M,[.25,.5,.75])
        table['generator_checks'].append(dict(**ident,setting=setting,rows=len(M),
            log_direct_sd=L.std(),log_direct_q10=a,log_direct_q90=b,ratio_90_10=np.exp(b-a),
            cv_q25=q,cv_median=m,cv_q75=h,mean_variance_ratio=M.var()/V.mean(),
            all_signal_fraction=M.var()/(M.var()+V.mean())))
        for split,(mm,constant) in sets.items():
            if split=='A' and setting!='B': continue
            for phase,sl in by_phase(split).items():
                for mask,take in mm.items():
                    ix=np.arange(432)[sl][take[sl]]
                    n=len(ix)
                    head=dict(**ident,split=split,phase=phase,mask=mask)
                    if setting=='B' and phase!='train':
                        src=phase if phase=='validation' else 'test'
                        hkey=next(j['job'] for j in jobs(f) if j['split']==split and j['policy']=='I2'
                                  and j['model']=='M1' and j['setting']=='B' and j['dispersion']=='one')
                        h=np.array(r['laws'][hkey][src]['h'])[ix-by_phase(split)[src].start]
                        clip=np.asarray(r['fits'][split+'I2']['clip'])[ix]
                        for key,unit,err in [('h-H','flight h',h-x['H'][ix]),
                            ('E_lag-E','dimensionless',x['E_lag'][ix]-x['E'][ix]),
                            ('nominal-actual','days',x['nominal_days'][ix]-x['actual_days'][ix])]:
                            table['family_plan_error'].append(dict(**head,field=key,unit=unit,n_rows=n,
                                mean_error=err.mean() if n else None,mae=abs(err).mean() if n else None,
                                clip_rate=clip.mean() if n and key=='h-H' else None))
                    if phase=='month61': continue
                    def add(key,unit,v,level='element'):
                        table['family_descriptives'].append(dict(**head,setting=setting,variable=key,
                            level=level,unit=unit,n_rows=n*(8 if level=='aircraft' else 1),estimate=v))
                    add('count','rows',n)
                    for key,u in [('P','index'),('D','fraction'),('E','fraction'),('duration','h'),
                            ('H','flight h'),('S','sorties'),('avg_age','month'),('frac_B','fraction'),
                            ('nominal_days','days'),('actual_days','days')]:
                        add(key,u,x[key][ix].mean() if n else None)
                    for key in ('routine','distributed','constrained'):
                        add(key,'fraction',(x['R'][ix]==key).mean() if n else None)
                    y=w['Y'][ix]
                    add('N','events',w['N'][ix].mean() if n else None)
                    add('zero_rate','fraction',(y==0).mean() if n else None)
                    add('zero_rate','fraction',(w['ay'][ix]==0).mean() if n else None,'aircraft')
                    add('event_rate','fraction',(y>T0).mean() if n else None)
                    for k,v in zip(('mean_y','sd_y','q25_y','median_y','q75_y'),
                                   [y.mean(),y.std(),*np.quantile(y,[.25,.5,.75])] if n else [None]*5):
                        add(k,'h',v)

def evaluate(f,d,r,maps,picks):
    ts=r['tau']
    check(d['receipt']['prefix']==f['prefix'] and digest(d['x'])==d['receipt']['upstream'] and digest(f)==r['identity'],'join identity')
    js=jobs(f)
    sets={s:masks(d['x'],d['truth'],f['scenario'],by_phase(s)['train']) for s in sorted({j['split'] for j in js})}
    tab=defaultdict(list)
    diagnostics(f,d,r,tab,sets)
    tab['stress_constant']={k:b for k,(m,b) in sets.items()}
    tab['calibration']=[a['row'] for pair in maps.values() for a in pair.values()]
    idx={}
    cache={}
    for j in js:
        name=j['job']
        split=j['split']
        slices=by_phase(split)
        y=d['worlds'][j['setting']]['Y']
        mm,constant=sets[split]
        for phase,raw in r['laws'].get(name,{}).items():
            law=arrays(raw)
            sl=slices[phase]
            scores=laws.score(law,y[sl],d['pit'][sl])
            audit=laws.audit(law,y[sl],picks.get((name,phase),[]),{k:v for k,v in ts.items() if k in law})
            tab['audit'].append(dict(job=name,phase=phase,**audit))
            for key,u,limit,bound in [('probability_max','probability',1e-8,'reference_bound_p'),
                    ('crps_max_h','h',1e-6,'reference_bound_h')]:
                if audit['checked']:
                    tab['numerics'].append(dict(domain=f['domain'],rule=key,scope=name+'/'+phase,
                        checked=audit['checked'],passed=audit['checked'],failed=0,unresolved=0,
                        max_discrepancy=audit[key],unit=u,tolerance=limit,reference_bound=audit[bound],
                        status='valid',reason=''))
            cache[name,phase]=(law,scores,y[sl],refined_probs(law,T0))
        for k in schedules(j):
            _,ph,mask,th,method=k
            src='validation' if ph=='validation' else 'test'
            sl=slices[ph]
            ix=np.arange(sl.start,sl.stop)[mm[mask][sl]]-slices[src].start
            base=dict(job=name,id=f['id'],phase=ph,mask=mask,threshold=th,method=method)
            row=dict(base,n_rows=len(ix),c0_key=j['c0'],status='valid',reason='',
                     **{c:j[c] for c in ('scenario','setting','split','policy','dispersion','model')})
            idx[k]=row
            why=r['unavailable'].get(name,'')
            if method!='raw' and not maps[name][method]['row']['common_eligible']:
                why=maps[name][method]['row']['reason'] or 'no_joint'
            if not len(ix) and not why: why='stress_constant' if mask=='OBS' and constant.all() else 'empty'
            if why:
                row.update(reason=why,status='unavailable')
                continue
            law,scores,yy,p0=cache[name,src]
            p=(np.array(maps[name][method]['prob']) if method!='raw' else
               p0 if th=='T0' else law[th])[ix]
            z=yy[ix]>ts[th]
            full=th=='T0' and method=='raw'
            row.update(summaries(yy[ix],p,z,law if full else None,scores,ix))
            if ph in ('validation','test') and th=='T0':
                tab['family_bins'].extend(dict(base,**v) for v in bins(p,z))
                if full: tab['family_bins'].extend(dict(base,**v) for v in bins(scores['pit'][ix]))
    refine_pairs(f,idx,cache,sets,ts)
    for (job,ph,mask,th,method),row in idx.items():
        if row['status']=='unavailable': continue
        ref=idx[row['c0_key'],ph,mask,th,'raw']
        for field,prefix in [('crps_h','crps'),('brier','brier')]:
            if field not in row: continue
            den=ref[field]
            row['c0_'+field]=den
            row[prefix+'_skill']=1-row[field]/den if den else None
        for field in ('crps_skill','brier_skill','wape_pct'):
            if field in row and row[field] is None:
                tab['metric_reasons'].append(dict(job=job,phase=ph,mask=mask,threshold=th,method=method,
                    metric=field,status='unavailable',reason='zero_y' if field=='wape_pct' else 'zero_reference',n_affected=1))
    tab['family_metrics']=list(idx.values())
    reconcile(tab,js)
    return dict(tab)

def refine_pairs(f,idx,cache,sets,ts):
    """Rerun boundary-sensitive test means using independent row evaluations."""
    prefix=f['scenario']+'-'+f['id']+'/'
    done={}
    for c in rows(DES/'contrasts.csv'):
        if c['scenario']!=f['scenario']: continue
        cols=[c[k].rsplit('/',2) for k in 'ABCD' if c[k]]
        keys=[(prefix+x,'test',c['mask'],t,m) for x,t,m in cols]
        if any(k not in idx or idx[k]['status']=='unavailable' for k in keys): continue
        is_crps=c['loss']=='CRPS_h'
        field,rkey,rad=('crps_h','crps_radius',1e-6) if is_crps else ('brier','brier_radius',2.00000001e-8)
        need=set()
        for i in range(0,len(keys),2):
            a,b=[idx[k][field] for k in keys[i:i+2]]
            if classify(a,b,rad,rad) is None or b<=rad: need.update(keys[i:i+2])
        for k in sorted(need):
            job,_,mask,th,method=k
            if method!='raw' or rkey in idx[k]: continue
            law,scores,y,p=cache[job,'test']
            ii=np.flatnonzero(sets[idx[k]['split']][0][mask][360:])
            if is_crps:
                for off in ii:
                    if (job,off) not in done: done[job,off]=laws.refine_score(law,y,[off])[0]
                val=np.mean([done[job,i] for i in ii])
            else:
                v=laws.refine_tail(law,ts[th],ii)
                val=np.mean((v-(y[ii]>ts[th]))**2)
            check(abs(val-idx[k][field])<=rad)
            idx[k].update({field:val,rkey:1e-8 if is_crps else 2.00000001e-10})

