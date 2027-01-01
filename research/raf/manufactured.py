"""Deterministic stress data for layout and throughput. Never call a fleet RNG.

These are independently constructed *summary fields*, not microsimulations.
They encode examples like empty masks, exact strata limits, grouped risk bins,
zero reference, sparse subsets, zero-count PIT bins and numerical uncertainty.
"""
from .report import (LAW, MODELS, STREAMS, ISOS, masks, phases, planned, schedules)


def size(s,i,split,ph,mask):
    full=phases(split)[ph]
    if mask=='ALL':
        return full
    if ph=='test':
        return sum(size(s,i,split,p,mask) for p in ('early','late'))
    if mask=='OBS':
        return max(1,full//4+i%3-1)
    if i%17==1:
        return 0
    return {'early':i%14,'late':i%16,'month61':min(i%14,2),'train':i%10,
            'validation':i%6}[ph]


def fit(s,fid,jobs):
    i=int(fid)
    f={k:[] for k in STREAMS}
    base=dict(scenario=s,id=fid)
    common={}
    for j,m in enumerate(MODELS):
        e=(i+j)%13!=0
        common[m]=e
        for src,n in [('train',288),('validation',72)]:
            ok=e or src=='train'
            events=n//4 if ok else 9
            f['calibration'].append(dict(**base,model=m,fit_source=src,n_training=n,
                n_events=events,n_nonevents=n-events,n_unique=n,eligible=ok,
                reason='' if ok else 'iso_event',common_eligible=e))
    sc=int(s[1])
    for d in jobs:
        m=d['model']
        j=0 if m=='C0' else 1+int(m[1])
        split,setting=d['split'],d['setting']
        no_spread=d['dispersion']=='two' and (i+j)%31==0
        for job,ph,mask,t,method in schedules(d):
            n=size(s,i,split,ph,mask)
            iso=method!='raw'
            row=dict(**{k:d[k] for k in LAW},id=fid,job=job,phase=ph,mask=mask,threshold=t,
                     method=method,n_rows=n,c0_key=d['c0'],status='valid',reason='')
            f['family_metrics'].append(row)
            if not n or no_spread or iso and not common[m]:
                row.update(status='unavailable',reason='stratum' if no_spread else
                           'empty' if not n else 'no_joint')
                f['metric_reasons'].append(dict(row,metric='all',n_affected=n))
                continue
            ref=0 if i==6 and mask=='C4' else .172+i%5*.002
            brier=ref if not j else .11+((i+j*3)%19)*.001+.002*j+.001*len(t)
            if iso:
                brier+=.0001*(i%9-4)+(.001 if method==ISOS[0] else -.001)
            freq=[n//5+(k<n%5) for k in range(5)]
            if sc==4:
                freq[3]+=freq[4]
                freq[4]=0
            pp=[(k+.3+.02*((i+j+(2 if iso else 0))%17))/5 for k in range(5)]
            events=[round(freq[k]*(k+.1+.03*(i%10))/5) for k in range(5)]
            p=sum(x*y for x,y in zip(pp,freq))/n
            z=sum(events)/n
            row.update(brier=brier,n_events=sum(events),p_mean=p,event_rate=z,calibration_error=p-z,
                c0_brier=ref,brier_skill=1-brier/ref if ref else None)
            if not ref:
                f['metric_reasons'].append(dict(row,metric='brier_skill',n_affected=n,
                                                status='unavailable',reason='zero_reference'))
            if t!='T0':
                continue
            if not iso:
                c0=24+i%13*.1
                shift={'B':0,'C':.01,'L':.02,'W':-.013,'N':-.017}[setting]
                value=c0 if not j else 14+.08*((j*i+sc)%17)+.3*sc+.13*j+j*shift
                if j and d['policy']=='I1':
                    value+=.02*j
                a=.68+.01*((i+j*2)%17)
                row.update(n_zero=n//10,sum_y_h=n*58.,sum_abs_median_error_h=n*16.,
                    mean_y_h=58.,bias_h=(i%10-4)*.2,mae_h=16.,wape_pct=1600/58,p_zero=.07,
                    zero_rate=(n//10)/n,crps_h=value,c0_crps_h=c0,crps_skill=1-value/c0,
                    coverage80=a,width80_h=68+j+i%4,interval_score80_h=85+j+i%9,
                    low_miss=(1-a)/2,high_miss=(1-a)/2)
            if ph in ('validation','test'):
                k0=dict(job=job,id=fid,phase=ph,mask=mask,threshold='T0',method=method)
                for k,h in enumerate(freq):
                    f['family_bins'].append(dict(**k0,diagnostic='reliability',bin=k+1,left=k/5,
                        right=(k+1)/5,n_rows=h,sum_p=h*pp[k],n_events=events[k]))
                if not iso:
                    for k in range(10):
                        f['family_bins'].append(dict(**k0,diagnostic='PIT',bin=k+1,left=k/10,
                            right=(k+1)/10,n_rows=n//10+((k+i+j)%10<n%10)))
    for d in jobs:
        if d['model']!='C0':
            continue
        split,setting=d['split'],d['setting']
        if split=='F':
            f['generator_checks'].append(dict(**base,setting=setting,rows=288,log_direct_sd=.3,
                log_direct_q10=-.6,log_direct_q90=.4,ratio_90_10=2.718,cv_q25=.5,cv_median=.6,
                cv_q75=.8,mean_variance_ratio=.41,all_signal_fraction=.29))
        for ph,full in phases(split).items():
            for mask in masks(s):
                n=size(s,i,split,ph,mask)
                if setting=='B' and ph!='train':
                    for name,unit in [('hours','flight h'),('lag','fraction'),('days','days')]:
                        f['family_plan_error'].append(dict(**base,split=split,phase=ph,
                            mask=mask,field=name,unit=unit,n_rows=n,
                            mean_error=.01*(i%7-3) if n else None,mae=.1*(i%11) if n else None,
                            clip_rate=.01 if n and name=='hours' else None))
                if ph=='month61':
                    continue
                for name in ('count','P','E','D','duration','R_routine','R_distributed','R_constrained',
                             'H','S','age','B','actual_days','nominal_days','corrective_count','Y',
                             'Y_sd','Y_q25','Y_q50','Y_q75','zero_rate','aircraft_zero','event_rate'):
                    count=name=='count'
                    u='rows' if count else 'h' if name in ('H','Y') or name.startswith('Y_') else 'value'
                    f['family_descriptives'].append(dict(**base,setting=setting,split=split,phase=ph,
                        mask=mask,level='aircraft' if name=='aircraft_zero' else 'element',variable=name,
                        unit=u,n_rows=n*(8 if name=='aircraft_zero' else 1),
                        estimate=n if count else .2+.01*(i%11) if n else None))
    for split,policy in sorted({(d['split'],d['policy']) for d in jobs if d['policy']!='shared'}):
        ds=dict(**base,split=split,policy=policy)
        k=2+i%4
        stability=i<=20 and split=='F' and policy=='I2'
        for window in ('provisional','final'):
            for block in range(13 if stability and window=='final' else 1):
                rec=dict(**ds,fit=window,omitted_block=block)
                for j in range(2,7):
                    f['cluster_fit'].append(dict(**rec,k=j,candidate_cost=11-j/2,
                        min_size=10+j,eligible=True,silhouette=.7 if j==k else .45,
                        converged_starts=20,chosen=j==k,fallback=False,
                        medoid_keys='|'.join(f'01-E{a:02d}' for a in range(1,j+1)),status='valid'))
                for a in range(1,k+1):
                    f['medoids'].append(dict(**rec,local_label=a,month=1,element=a,P=1.,E_available=.2,
                        D=.3,duration=1.7,R_profile_count_routine=16,R_profile_count_distributed=24,
                        R_profile_count_constrained=12))
                if block:
                    f['stability'].append(dict(**base,omitted_block=block,first_month=4*block-3,
                        last_month=4*block,n_retained=264,n_assigned=288,k_original=k,k_deleted=k,
                        ari=.57+.02*((block+i)%11),status='valid'))
        for ph,full in phases(split).items():
            if ph=='month61':
                continue
            f['cluster_phase'].append(dict(**ds,phase=ph,k=k,n_rows=full,nearest_mean=.23,
                nearest_p90=.43,outside_rate=.1,constant_departures=0,
                recovery_ari=None if s=='S4' else .31+.01*(i%11),
                recovery_reason='no discrete truth' if s=='S4' else '',
                stability_ari_mean=.67 if stability and ph=='train' else None,
                stability_ari_min=.57 if stability and ph=='train' else None,
                stability_ari_max=.77 if stability and ph=='train' else None,
                k_reselected_count=12 if stability and ph=='train' else None))
            if s=='S4':
                continue
            c4=size(s,i,split,ph,'C4')
            total=[(full-c4)//3+(a<(full-c4)%3) for a in range(3)]+[c4]
            for a in range(k):
                freq=[v//k+(a<v%k) for v in total]
                for j,h in enumerate(freq):
                    f['cluster_state'].append(dict(**ds,phase=ph,local_label=a+1,medoid_key=f'01-E{a+1:02d}',
                        state=f'C{j+1}',count=h,assigned_total=sum(freq),state_total=total[j],
                        state_fraction_in_label=h/total[j] if total[j] else None,
                        label_purity=h/sum(freq) if sum(freq) else None))
    f['numerics'].append(dict(domain='DEV_FIXTURE',rule='manufactured',scope='shape',
        checked=1,passed=1,failed=0,unresolved=0,max_discrepancy=0,unit='rows',tolerance=0,
        reference_bound=0,status='valid'))
    return f


def grid():
    for (s,fid),jobs in sorted(planned().items()):
        yield fit(s,fid,jobs)
