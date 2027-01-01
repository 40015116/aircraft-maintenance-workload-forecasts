"""Registered evidence pipeline. No code here constructs a fleet or fits a model.

dry(path) uses deterministic manufactured sufficient statistics on the entire
design grid. compile_report(path, families, tau, domain) accepts an iterable
of per-family dictionaries keyed by protocol table name. All rows are keyed
before aggregation. The native study is gated separately.
"""
import csv
import gzip
import io
import math
import zipfile
from contextlib import ExitStack
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np

from .core import DEV_TAU, preflight
from .inference import (NAN, BRIER_ERR, CRPS_ERR, Bootstrap, SPEC, check,
                        comparison, registry)

SCENARIOS=('S1','S2','S3','S4')
MODELS=('M1','M2','M3','M4')
ISOS=('train_iso','val_iso')
ALTS=('Q80','Q95','A100','A120')
LAW=('scenario','setting','split','policy','dispersion','model')
GROUP=LAW+('phase','mask','threshold','method')
RATES={'bias_h':'h','mae_h':'h','wape_pct':'%','p_zero':'fraction',
       'zero_rate':'fraction','crps_h':'h','coverage80':'fraction','width80_h':'h',
       'interval_score80_h':'h','low_miss':'fraction','high_miss':'fraction',
       'crps_skill':'fraction','mean_y_h':'h','mean_forecast_h':'h'}
RISKS={'p_mean':'fraction','event_rate':'fraction','calibration_error':'fraction',
       'brier':'Brier','brier_skill':'fraction'}
BOUNDS=('n_planned','n_eligible','n_families','n_rows','n_empty','n_sparse',
        'n_undefined','n_unresolved','status','reason')
EXTENDED={
    'family_plan_error':'scenario id split phase mask field unit n_rows mean_error mae clip_rate',
    'family_descriptives':'scenario id setting split phase mask level variable unit n_rows estimate',
    'index_hashes':'domain scenario n_plan resamples sha256',
    'effect_bounds':('contrast scale mean_low mean_high lower95_min lower95_max '
        'upper95_min upper95_max lower98_75_min lower98_75_max upper98_75_min upper98_75_max direction'),
    'family_precision':'job phase mask threshold method crps_radius brier_radius',
    'audit_counts':'scenario planned completed unavailable failed unresolved',
    'bin_data':'figure_id panel source_table row_number',
}
STREAMS=('family_metrics','family_bins','family_descriptives','family_plan_error',
         'metric_reasons','calibration','cluster_fit','cluster_phase','cluster_state',
         'stability','generator_checks','medoids','numerics')
PACKED=('family_bins','family_metrics','family_descriptives','family_precision')
SCALARS=('n_rows','n_events','n_zero','sum_y_h','sum_abs_median_error_h','c0_crps_h',
         'c0_brier',*RATES,*RISKS)


def number(x):
    if x is None or x=='':
        return NAN
    v=float(x)
    check(not math.isinf(v),'infinite summary')
    return v


def clean(v):
    return '' if v is None or isinstance(v,(float,np.floating)) and math.isnan(v) else v


def truth(v):
    check(v in (True,False,'1','0','True','False'),'indicator')
    return v in (True,'1','True')


def masks(s):
    return ('ALL','OBS','C4') if s=='S2' else ('ALL','OBS')


def phases(split):
    a=split=='A'
    return dict(train=252 if a else 288,validation=108 if a else 72,
                test=72,early=36,late=36,month61=6)


def planned():
    jobs=defaultdict(list)
    for item in registry('climatology'):
        d=dict(item,job=item['c0'],model='C0',policy='shared',dispersion='one',
               isotonic_pair='0')
        jobs[d['scenario'],d['id']].append(d)
    for d in registry('jobs'):
        jobs[d['scenario'],d['id']].append(d)
    check(len(jobs)==400 and sum(map(len,jobs.values()))==7080,'job universe')
    return jobs


def schedules(d):
    for phase in ('validation','test','early','late'):
        for mask in masks(d['scenario']):
            yield d['job'],phase,mask,'T0','raw'
            if phase=='test' and d['setting']=='B':
                for t in ALTS:
                    yield d['job'],phase,mask,t,'raw'
            if phase=='test' and d['isotonic_pair']=='1':
                for m in ISOS:
                    yield d['job'],phase,mask,'T0',m


def key(row,cols):
    return tuple(row[c] for c in cols)


@lru_cache(None)
def fields(name):
    if name in EXTENDED:
        return EXTENDED[name].split()
    with (SPEC/'templates'/f'{name}.csv').open(encoding='utf8',newline='') as f:
        return next(csv.reader(f))


class Store:
    """Stream large tables, retaining only aggregate rows for plotting."""
    def __init__(self,path,stack):
        self.path=Path(path)
        self.path.mkdir(exist_ok=True,parents=True)
        check(not any(self.path.iterdir()),'requires empty report directory')
        self.stack=stack
        self.writers={}
        self.counts=defaultdict(int)
        self.tables=defaultdict(list)
        for name in STREAMS:
            self.open(name)

    def open(self,name):
        if name not in self.writers:
            path=self.path/f'{name}.csv'
            if name in PACKED:
                fn=self.stack.enter_context(path.with_suffix('.csv.gz').open('xb'))
                gz=self.stack.enter_context(gzip.GzipFile(fileobj=fn,mode='wb',mtime=0,compresslevel=3))
                f=self.stack.enter_context(io.TextIOWrapper(gz,encoding='utf8',newline=''))
            else:
                f=self.stack.enter_context(path.open('x',encoding='utf8',newline=''))
            wr=csv.writer(f,lineterminator='\n')
            wr.writerow(fields(name))
            self.writers[name]=wr

    def write(self,name,row,keep=False):
        self.open(name)
        self.writers[name].writerow([clean(row.get(k)) for k in fields(name)])
        self.counts[name]+=1
        if keep:
            self.tables[name].append(row)


def check_cluster(r):
    v=number(r.get('recovery_ari'))
    if r['scenario']=='S4':
        check(math.isnan(v) and r['recovery_reason']=='no discrete truth','S4 recovery')
    elif math.isnan(v):
        check(r['recovery_reason'] in ('truth_support','fewer than two rows or true states'),
              'missing structured truth')
    else:
        check(-1<=v<=1,'ARI range')


def reconcile(family,jobs):
    """Reconcile a full family's forecast summaries to the frozen register."""
    expected={a:d for d in jobs for a in schedules(d)}
    calibration=defaultdict(list)
    for r in family['calibration']:
        calibration[r['model']].append(r)
    check(set(calibration)==set(MODELS),'calibration roster')
    common={}
    for m,rr in calibration.items():
        check(len(rr)==2 and len({r['fit_source'] for r in rr})==2,'calibration fits')
        common[m]=all(truth(r['eligible']) for r in rr)
        check(all(truth(r['common_eligible'])==common[m] for r in rr),'common calibration')
    idx={}
    support={}
    for r0 in family['family_metrics']:
        k=key(r0,('job','phase','mask','threshold','method'))
        check(k in expected,'duplicate or extra prediction')
        d=expected.pop(k)
        check(key(r0,LAW+('id',))==key(d,LAW+('id',)), 'forecast identity')
        r=r0.copy()
        job,ph,mask,th,met=k
        check(r['status'] in ('valid','unavailable','unresolved'),'failed prediction')
        n=int(r['n_rows'])
        full=phases(d['split'])[ph]
        check(0<=n<=full and (mask!='ALL' or n==full),'mask size')
        check(n==support.setdefault((ph,mask,d['split']),n),'mask mismatch')
        joint=common.get(d['model'],False)
        is_map=met!='raw'
        reason=r.get('reason','')
        strata=d['dispersion']=='two' and reason in ('stratum','fewer than 15 in either inner group')
        r['eligible']=not strata and (not is_map or joint)
        r['both']=joint
        r['all_maps']=all(common.values())
        if not n or strata or (is_map and not joint):
            if not n or strata:
                check(r['status']=='unavailable' and bool(reason),'missing reason')
        elif r['status']=='unavailable':
            raise ValueError('missing eligible model')
        if n and r['eligible']:
            for col in ('brier','p_mean','event_rate','calibration_error','n_events','c0_brier'):
                check(np.isfinite(number(r.get(col))),'missing event metric')
            check(0<=r['brier']<=1 and 0<=r['p_mean']<=1 and 0<=r['n_events']<=n,
                  'risk bounds')
            if th=='T0' and met=='raw':
                for col in set(RATES)-{'mean_forecast_h','crps_skill','wape_pct'}:
                    check(math.isfinite(number(r.get(col))),'missing forecast metric')
                check(r['crps_h']>=0 and r['interval_score80_h']>=0,'negative loss')
                r['mean_forecast_h']=r['mean_y_h']+r['bias_h']
            elif clean(r.get('crps_h'))!='':
                raise ValueError('event-only CRPS')
        idx[k]=r
    check(not expected,'missing scheduled forecast')
    for d in jobs:
        for mask in masks(d['scenario']):
            check(sum(idx[d['job'],p,mask,'T0','raw']['n_rows'] for p in ('early','late'))==
                  idx[d['job'],'test',mask,'T0','raw']['n_rows'],'test halves')
    for (_,ph,mask,th,met),r in idx.items():
        if r['n_rows'] and r['eligible']:
            ref=idx[r['c0_key'],ph,mask,th,'raw']
            check(ref['n_rows']==r['n_rows'] and ref['brier']==r['c0_brier'],'C0 risk')
            if th=='T0' and met=='raw':
                check(r['c0_crps_h']==ref['crps_h'],'C0 forecast')
    return idx


class Evidence:
    def __init__(self,store,domain,tau):
        self.out=store
        self.domain=domain
        self.tau=tau
        self.boots={}
        self.groups=defaultdict(dict)
        self.bins={}
        self.descr=defaultdict(dict)
        self.plan=defaultdict(dict)
        self.kcounts=defaultdict(dict)
        self.j=planned()
        self.stats=defaultdict(lambda:dict(planned=0,completed=0,unavailable=0,
                                          failed=0,unresolved=0))

    def boot(self,s,n):
        if (s,n) not in self.boots:
            b=self.boots[s,n]=Bootstrap(self.domain,s,n)
            self.out.write('index_hashes',dict(domain=self.domain,scenario=s,n_plan=n,
                                               resamples=10000,sha256=b.digest))
        return self.boots[s,n]

    def add_desc(self,r):
        k=key(r,('scenario','setting','split','phase','mask','level','variable','unit'))
        fid=r['id']
        check(fid not in self.descr[k],'duplicate descriptive key')
        self.descr[k][fid]=(int(r['n_rows']),number(r['estimate']))

    def cluster(self,f,s,fid):
        def add(r,col,level='cluster',count='n_rows',phase=None,unit='fraction'):
            self.add_desc(dict(scenario=s,id=fid,setting='B',split=r.get('split','F'),
                phase=phase or r['phase'],mask='ALL',level=level,variable=r['policy']+'_'+col,
                unit=unit,n_rows=r[count],estimate=r[col]))
        for r in f['cluster_phase']:
            check_cluster(r)
            for col in ('recovery_ari','nearest_mean','nearest_p90','outside_rate',
                        'constant_departures','k'):
                add(r,col,unit={'recovery_ari':'ARI','k':'count','constant_departures':'rows',
                               'nearest_mean':'distance','nearest_p90':'distance'}.get(col,'fraction'))
        st=f['stability']
        if int(fid)<=20:
            check(sorted(int(r['omitted_block']) for r in st)==list(range(1,13)),'deletions')
            v=[float(r['ari']) for r in st]
            check(all(-1<=x<=1 for x in v),'stability range')
            row=dict(phase='train',policy='I2',n_rows=288,
                     stability_ari_mean=np.mean(v),stability_ari_min=min(v),stability_ari_max=max(v),
                     k_reselected_rate=np.mean([r['k_deleted']==r['k_original'] for r in st]))
            for c in ('stability_ari_mean','stability_ari_min','stability_ari_max','k_reselected_rate'):
                add(row,c,'stability',unit='fraction' if c.startswith('k') else 'ARI')
        else:
            check(not st,'unscheduled deletion')
        for r in f['cluster_fit']:
            if not int(r['omitted_block']) and truth(r['chosen']):
                k=key(r,('scenario','split','policy','fit'))
                check(fid not in self.kcounts[k],'multiple chosen partitions')
                self.kcounts[k][fid]=int(r['k'])
                for c in ('candidate_cost','silhouette','min_size'):
                    add(dict(r,n_rows=(phases(r['split'])['train']-
                        (72 if r['fit']=='provisional' else 0))),c,'partition',
                        phase=r['fit'],unit={'candidate_cost':'distance','min_size':'rows'}.get(c,'silhouette'))
        if s=='S2':
            by=defaultdict(list)
            for r in f['cluster_state']:
                if r['state']=='C4':
                    by[key(r,('policy','split','phase'))].append(r)
            for rr in by.values():
                best=min(rr,key=lambda r:(-int(r['count']),r['medoid_key']))
                tot=int(best['state_total'])
                check(sum(int(r['count']) for r in rr)==tot,'C4 cross-tab')
                row=dict(best,n_rows=tot,c4_concentration=int(best['count'])/tot if tot else NAN,
                         c4_purity=int(best['count'])/int(best['assigned_total']) if tot and int(best['assigned_total']) else NAN)
                for c in ('c4_concentration','c4_purity'):
                    add(row,c,'cluster',unit='fraction')
        for r in f['generator_checks']:
            for col in fields('generator_checks')[4:]:
                self.add_desc(dict(scenario=s,id=fid,setting=r['setting'],split='F',phase='train',
                    mask='ALL',level='generator',variable=col,unit='dimensionless',
                    n_rows=r['rows'],estimate=r[col]))

    def ingest(self,f):
        first=f['family_metrics'][0]
        s,fid=first['scenario'],first['id']
        check((s,fid) in self.j,'duplicate or unregistered family')
        jobs=self.j.pop((s,fid))
        idx=reconcile(f,jobs)
        stat=self.stats[s]
        stat['planned']+=len(idx)
        for name in STREAMS:
            for row in f.get(name,()):
                check(row.get('id',fid)==fid and row.get('scenario',s)==s,'foreign family')
                self.out.write(name,row)
        for k,r in idx.items():
            g=key(r,GROUP)
            self.groups[g][fid]=r
            stat['completed']+=int(r['status']!='unavailable')
            stat['unavailable']+=int(r['status']=='unavailable')
            stat['unresolved']+=int(r['status']=='unresolved')
            self.out.write('family_precision',dict(r,crps_radius=r.get('crps_radius',CRPS_ERR)
                if r['method']=='raw' and r['threshold']=='T0' else '',
                brier_radius=r.get('brier_radius',BRIER_ERR)))
        i=int(fid)-1
        expected={}
        for k,r in idx.items():
            if r['phase'] in ('validation','test') and r['threshold']=='T0' and r['eligible'] and r['n_rows']:
                for diag in (('PIT','reliability') if r['method']=='raw' else ('reliability',)):
                    expected[k,diag]=np.zeros(10 if diag=='PIT' else 5,dtype=bool)
        for b in f['family_bins']:
            k=key(b,('job','phase','mask','threshold','method'))
            diag=b['diagnostic']
            check(k in idx and diag in ('PIT','reliability'),'unknown bin key')
            r=idx[k]
            if not r['eligible'] or not r['n_rows']:
                continue
            check((k,diag) in expected,'unexpected bin')
            flags=expected[k,diag]
            j=int(b['bin'])-1
            check(0<=j<len(flags) and not flags[j],'duplicate bin')
            flags[j]=True
            name=key(r,GROUP)+(diag,)
            if name not in self.bins:
                self.bins[name]=np.zeros((100,len(flags),3))
            self.bins[name][i,j]=(b['n_rows'],number(b.get('sum_p')),number(b.get('n_events')))
        for (k,diag),flags in expected.items():
            r=idx[k]
            totals=self.bins[key(r,GROUP)+(diag,)][i]
            check(flags.all() and totals[:,0].sum()==r['n_rows'],'bin coverage')
            if diag!='PIT':
                check(totals[:,2].sum()==r['n_events'] and
                      abs(totals[:,1].sum()/r['n_rows']-r['p_mean'])<1e-10,'bin values')
        for r in f['family_descriptives']:
            self.add_desc(r)
            if r['mask']=='C4' and r['variable']=='count' and r['level']=='element':
                self.add_desc(dict(r,variable='prevalence',unit='fraction',
                                  estimate=r['estimate']/phases(r['split'])[r['phase']]))
        for r in f['family_plan_error']:
            k=key(r,('scenario','split','phase','mask','field','unit'))
            check(fid not in self.plan[k],'duplicate plan error')
            self.plan[k][fid]=r
        self.cluster(f,s,fid)

    def effects(self):
        primary=[]
        checks=0
        for c in registry('contrasts'):
            s,n=c['scenario'],int(c['through_id'])
            keys=[]
            for letter in 'ABCD':
                if not c[letter]:
                    continue
                setting,split,policy,disp,model,threshold,method=c[letter].split('/')
                keys.append((s,setting,split,policy,disp,model,c['phase'],c['mask'],threshold,method))
            rows=[[self.groups[g][f'{i:03d}'] for g in keys] for i in range(1,n+1)]
            entries,agg,ranges=comparison(c,rows,self.boot(s,n))
            checks+=1
            for r in entries:
                self.out.write('family_effects',r)
            for r in agg:
                self.out.write('effects',r,True)
            for r in ranges:
                self.out.write('effect_bounds',r)
            if c['tier']=='primary':
                a,p=agg[:2]
                desc=f'{keys[0][5]} minus {keys[1][5]}'
                r=dict(contrast=c['contrast'],scenario=s,comparison=desc,n_planned=n,
                    n_contributing=a['n_families'],test_rows=a['n_rows'],difference_h=a['estimate'],
                    mcse_h=a['mcse'],lower95_h=a['lo95'],upper95_h=a['hi95'],
                    lower98_75_h=a['lo98_75'],upper98_75_h=a['hi98_75'],
                    relative_pct=p['estimate'],strict_wins=a['wins'],losses=a['losses'],
                    ties=a['ties'],unresolved=a['n_unresolved'],wilson_low=a['wilson_low'],
                    wilson_high=a['wilson_high'],status=a['status'])
                check(a['n_families']==n and a['n_rows']==72*n,'primary coverage')
                self.out.write('primary',r,True)
                primary.append(r)
                self.out.write('claims',dict(claim_id=self.domain.lower()+'_'+c['contrast'],
                    draft_location='Primary comparison',source_table='primary',row_key=c['contrast'],
                    metric='CRPS',sign='A minus B',unit='h',population=s+' test ALL',
                    limitation='Synthetic planning experiment only' if self.domain=='STUDY' else 'manufactured layout only',status='pending_review'))
        check(checks==482 and len(primary)==4,'contrast count')

    def summaries(self):
        for k,m in sorted(self.descr.items()):
            s,setting,split,phase,mask,level,var,unit=k
            n=20 if level=='stability' else 40 if setting!='B' or split=='A' else 100
            sizes,x=np.array([m[f'{j:03d}'] for j in range(1,n+1)]).T
            check(len(m)==n,'descriptive roster')
            if var.endswith('recovery_ari'):
                why='no discrete truth' if s=='S4' else 'truth_support'
            else:
                why='empty'
            if s=='S4' and var.endswith('recovery_ari'):
                check(np.isnan(x).all(),'S4 sentinel')
            agg=self.boot(s,n).describe(x,sizes,reason=why)
            self.out.write('descriptives',dict(agg,scenario=s,setting=setting,split=split,
                phase=phase,mask=mask,level=level,variable=var,unit=unit),True)
        for k,m in sorted(self.kcounts.items()):
            s,split,policy,fit=k
            n=40 if split=='A' else 100
            check(len(m)==n and set(m.values())<=set(range(1,7)),'partition roster')
            for j in range(1,7):
                count=sum(x==j for x in m.values())
                self.out.write('cluster_counts',dict(scenario=s,split=split,policy=policy,
                    fit=fit,k=j,count=count,fraction=count/n,n_families=n),True)
        for k,m in sorted(self.plan.items()):
            s,split,phase,mask,field,unit=k
            n=40 if split=='A' else 100
            b=self.boot(s,n)
            rr=[m[f'{j:03d}'] for j in range(1,n+1)]
            sizes=np.array([r['n_rows'] for r in rr],dtype=int)
            def vals(col):
                return np.array([number(r[col]) for r in rr])
            a=b.describe(vals('mean_error'),sizes)
            u=b.describe(vals('mae'),sizes)
            clip=vals('clip_rate')
            self.out.write('plan_error',dict(a,scenario=s,split=split,phase=phase,mask=mask,
                    field=field,unit=unit,mean_error=a['estimate'],mae=u['estimate'],
                    clip_rate=np.nanmean(clip) if np.isfinite(clip).any() else NAN,
                    lo95_error=a['lo95'],hi95_error=a['hi95'],lo95_mae=u['lo95'],hi95_mae=u['hi95']),True)

    def forecasts(self):
        for g,m in sorted(self.groups.items()):
            d=dict(zip(GROUP,g))
            s,setting,split,policy,disp,model,phase,mask,th,method=g
            n=40 if setting!='B' or split=='A' or disp=='two' else 100
            check(len(m)==n,'forecast cohort')
            rr=[m[f'{j:03d}'] for j in range(1,n+1)]
            b=self.boot(s,n)
            sizes=np.array([r['n_rows'] for r in rr],dtype=int)
            e=np.array([r['eligible'] for r in rr])
            u=np.array([r['status']=='unresolved' for r in rr])
            def vec(name):
                return np.array([number(r.get(name)) if z and ok else NAN
                                 for r,z,ok in zip(rr,sizes,e)])
            is_raw=method=='raw'
            pts=is_raw and th=='T0'
            stats={}
            for metric,unit in {**(RATES if pts else {}),**RISKS}.items():
                why='zero_y' if metric=='wape_pct' else 'zero_reference' if metric.endswith('skill') else 'empty'
                a=stats[metric]=b.describe(vec(metric),sizes,e,u,reason=why)
                self.out.write('forecast_summary',dict(a,**d,metric=metric,unit=unit))
            if pts:
                a,w,z=[stats[v] for v in ('coverage80','width80_h','interval_score80_h')]
                self.out.write('intervals',dict(a,**d,coverage=a['estimate'],
                    lo95_cov=a['lo95'],hi95_cov=a['hi95'],width_h=w['estimate'],
                    lo95_width=w['lo95'],hi95_width=w['hi95'],interval_score_h=z['estimate'],
                    lo95_score=z['lo95'],hi95_score=z['hi95'],low_miss=stats['low_miss']['estimate'],
                    high_miss=stats['high_miss']['estimate']),True)
            cohorts={'unconditional':e} if is_raw else {}
            if (setting,split,policy,disp,phase,th)==('B','F','I2','one','test','T0') and model in MODELS:
                cohorts.update(both=e & [r['both'] for r in rr],
                               common_models=e & [r['all_maps'] for r in rr])
            for cohort,elig in cohorts.items():
                if np.array_equal(elig,e):
                    rs=stats
                else:
                    rs={v:b.describe(vec(v),sizes,elig,u) for v in RISKS}
                a=rs['brier']
                sk=rs['brier_skill']
                q={'Q80':.8,'Q95':.95}.get(th,.9)
                factor={'A100':1.,'A120':1.2}.get(th,1.1)
                self.out.write('risk',dict(a,**d,tau_h=self.tau[th],q=q,multiplier=factor,
                    cohort=cohort,n_events=int(np.nansum(vec('n_events')[elig])),
                    event_rate=rs['event_rate']['estimate'],mean_probability=rs['p_mean']['estimate'],
                    calibration_error=rs['calibration_error']['estimate'],brier=a['estimate'],
                    brier_skill=sk['estimate'],lo95_brier=a['lo95'],hi95_brier=a['hi95'],
                    lo95_skill=sk['lo95'],hi95_skill=sk['hi95']),True)
                if th!='T0' or phase not in ('test','validation'):
                    continue
                diag=['reliability']+(['PIT'] if is_raw and cohort=='unconditional' else [])
                for name in diag:
                    nb=10 if name=='PIT' else 5
                    cube=self.bins.get(g+(name,))
                    if cube is None:
                        check(not (elig & (sizes>0)).any(),'missing bins')
                        cube=np.zeros((n,nb,3))
                    for j in range(nb):
                        freq,ps,obs=cube[:n,j,:].T
                        keep=elig & (sizes>0)
                        den=sizes if name=='PIT' else freq
                        weights=np.where(keep,den,0.)
                        ok=weights>0
                        count=int(ok.sum())
                        def ratio(total):
                            x=np.divide(total,den,out=np.zeros(n),where=ok)
                            nd,l,h,_,_=b.interval(x,weights)
                            return nd, x@weights/weights.sum() if count else NAN,l,h
                        nd,y,l,h=ratio(freq if name=='PIT' else obs)
                        _,p,ll,hh=ratio(ps) if name!='PIT' else (0,NAN,NAN,NAN)
                        status,reason='valid',''
                        if not count:
                            status,reason='unavailable','empty_bin'
                        elif count<2 or nd<9500:
                            status,reason='unavailable','insufficient_bootstrap'
                        elif (ok & u).any():
                            status,reason='unresolved','boundary_ambiguous'
                        self.out.write('bins',dict(**d,cohort=cohort,diagnostic=name,
                            bin=j+1,left=j/nb,right=(j+1)/nb,n_planned=n,
                            n_eligible=int(elig.sum()),n_families=count,n_rows=int(freq[keep].sum()),
                            n_empty=int((elig & ~ok).sum()),n_sparse=int(((den<10)&ok).sum()),
                            n_undefined=int((elig & ~ok).sum()),n_unresolved=int((u & ok).sum()),
                            status=status,reason=reason,mean_p=p,observed_rate=y,
                            lo95_p=ll,hi95_p=hh,lo95_observed=l,hi95_observed=h,boot_defined=nd),True)

    def close(self):
        check(not self.j,'missing families')
        for s,x in sorted(self.stats.items()):
            self.out.write('audit_counts',dict(x,scenario=s))
        self.effects()
        self.summaries()
        self.forecasts()


def seal(path,domain):
    """Reopen all dry files, write and check an archive. This stays local."""
    import hashlib
    members=sorted(f for f in path.rglob('*') if f.is_file())
    check(all(0<f.stat().st_size<=64*1024**2 for f in members),'report file size')
    lines=[]
    for f in members:
        if f.suffix=='.gz':
            with gzip.open(f,'rb') as fh:
                while fh.read(1<<20):
                    pass
        lines.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(path).as_posix())
    sums=path/'SHA256SUMS'
    sums.write_text('\n'.join(lines)+'\n',encoding='ascii')
    output=path/('report.zip' if domain=='STUDY' else 'dry.zip')
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for f in members+[sums]:
            ident=zipfile.ZipInfo(f.relative_to(path).as_posix(),date_time=(2026,12,31,0,0,0))
            z.writestr(ident,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    check(output.stat().st_size<=64*1024**2,'dry archive too large')
    with zipfile.ZipFile(output) as z:
        check(z.testzip() is None and len(z.namelist())==len(members)+1,'archive verification')


def compile_report(path,families,tau,domain='DEV'):
    from .plots import render
    from threadpoolctl import threadpool_limits
    preflight(domain)
    with threadpool_limits(limits=1), ExitStack() as stack:
        store=Store(path,stack)
        evidence=Evidence(store,domain,tau)
        for f in families:
            evidence.ingest(f)
        evidence.close()
    render(store.path,store.tables,domain)
    seal(store.path,domain)
    return dict(families=400,jobs=6280,climatologies=800,contrasts=482,
                resamples=10000,figures=len(list((store.path/'figures').glob('*.pdf'))),
                tables=len(store.counts))


def dry(path,domain='DEV'):
    check(domain=='DEV','fixtures must be DEV')
    from .manufactured import grid
    return compile_report(path,grid(),DEV_TAU,domain)
