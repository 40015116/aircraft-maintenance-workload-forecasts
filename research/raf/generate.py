"""Data owner. Never pass the upstream frame or a World into model fitting."""
import numpy as np
import yaml
from scipy.special import ndtri, betainc, betaincc
from scipy.stats import nbinom
from original import aircraft_generator as ac, context_generator as cg
from .core import (ROOT,GEN,VIEWS,digest,check,registered,preflight,immutable,sha)

CFG=yaml.safe_load((ROOT/'original/benchmark_config.yaml').read_text())
MONTH=np.repeat(np.arange(1,73),6)
ELEM=np.tile(np.arange(1,7),72)
FIELDS=dict(P='planned_tempo_index',D='support_dispersion',duration='nominal_sortie_duration',
            R='support_regime',E='environment_severity')

def uniform(words):
    return ((np.asarray(words,dtype='uint64')>>12).astype(float)+.5)*2**-52

def rng(f,role):
    registered(f)
    preflight(f['domain'])
    return np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(int(f[role],16))))

def group(a):
    return np.asarray(a).reshape(6,8,72).transpose(2,0,1).reshape(432,8)

def reduce8(a):
    # Explicit aircraft order, including for floating-point sums.
    return np.add.accumulate(group(a),axis=1)[:,-1]

def validate(df,f,ctx):
    check(len(df)==3456 and df.columns.is_unique and not df.isna().any().any(),'missing aircraft')
    check(np.array_equal(df.aircraft_id,np.repeat(['A%03d'%i for i in range(1,49)],72)) and
          np.array_equal(df.month,np.tile(np.arange(1,73),48)) and
          np.array_equal(df.element_id,np.repeat(['E%02d'%i for i in range(1,7)],576)),'roster')
    check((df.scenario_id==f['scenario']).all() and (df.simulation_id==int(f['id'])).all(),'family')
    for col in FIELDS.values():
        check((group(df[col])==ctx[col].to_numpy()[:,None]).all(),'conflicting descriptor')

def upstream(f):
    sc,i=f['scenario'],int(f['id'])
    roster=ac.generate_aircraft_table(CFG,sc,i,rng(f,'roster'))
    ctx=cg.generate_contexts(CFG,sc,i,rng(f,'context')).sort_values(['month','element_id']).reset_index(drop=True)
    check(np.array_equal(ctx.month,MONTH) and np.array_equal(ctx.element_id,['E%02d'%e for e in ELEM]))
    t=np.tile(np.arange(1,73),48)
    def fixed(col): return np.repeat(roster[col].to_numpy(),72)
    due=(t-fixed('maintenance_phase_month'))%12==0
    upgrade=fixed('S3_upgrade_month')
    B=((upgrade>0)&(t>=upgrade)) if sc=='S3' else fixed('static_configuration_block')=='B'
    age=fixed('initial_aircraft_age_months')+(t-1)
    check((due.reshape(48,72).sum(1)==6).all())
    check((B.reshape(48,72).sum(0)==24).all() if sc!='S3' else
          (not B[t<37].any() and B[t==52].sum()==36 and B[t==72].sum()==36))
    # Plans and calendar committed before actual days, hours or outcomes.
    plan={k:immutable(ctx[v].to_numpy()) for k,v in FIELDS.items() if k!='E'}
    plan.update(avg_age=reduce8(age)/8,frac_B=reduce8(B.astype(int))/8,
                nominal_days=reduce8(7*due)/8)
    record=dict(month=MONTH,element=ELEM,issued_through=MONTH-1,source_E_month=MONTH-1,
                roster_known_through=np.zeros(432,int),**plan)
    plan_hash=digest(record)
    df=ac.expand_aircraft_months(CFG,roster,ctx,sc,i,rng(f,'utilisation'))
    validate(df,f,ctx)
    check(np.array_equal(df.aircraft_age_months,age) and np.array_equal(df.configuration_block=='B',B)
          and np.array_equal(df.scheduled_maintenance_days>0,due),'calendar')
    E=ctx.environment_severity.to_numpy()
    # Explicit (month,element) lookup. No trailing fill or cross-element shift.
    measured=dict(zip(zip(MONTH,ELEM),E))
    lag=np.array([.5 if m==1 else measured[m-1,g] for m,g in zip(MONTH,ELEM)])
    tab={**record,'E':E,'E_lag':lag,'H':reduce8(df.flying_hours),
         'actual_days':reduce8(df.scheduled_maintenance_days)/8,'S':reduce8(df.sorties)}
    c=ctx.true_context_state.to_numpy()
    if sc=='S4':
        check((c=='continuous_no_discrete_state').all())
        c=None
    else: check(np.isin(c,['C1','C2','C3','C4']).all(),'missing truth')
    return df,{k:immutable(v) for k,v in tab.items()},c,plan_hash

def scoped(tab,policy):
    for key,expect in [('month',MONTH),('element',ELEM),('issued_through',MONTH-1),
                       ('roster_known_through',MONTH*0),('source_E_month',MONTH-1)]:
        check(np.array_equal(tab[key],expect),'key or timestamp')
    if policy=='I2':
        check(np.array_equal(tab['E_lag'],np.r_[np.full(6,.5),tab['E'][:-6]]),'lag')
    cols=['month','element']+VIEWS['views'][policy]['payload']+(['S'] if policy=='I1' else [])
    view={k:immutable(tab[k]) for k in cols}
    for k,x in view.items():
        check(x.shape==(432,),'missing key')
        if k=='R': check(np.isin(x,VIEWS['bounds']['R']).all())
        else:
            check(np.isfinite(x).all())
            if k in VIEWS['bounds']:
                low,high=VIEWS['bounds'][k]
                check(x.min()>=low and x.max()<=high)
            if k in ('P','duration','avg_age'): check(x.min()>0)
            if k=='S': check(x.min()>=8 and x.dtype.kind in 'iu')
            if k=='actual_days': check(x.min()>=0)
    return view

def parameters(setting,E,D,P,R,H,A,t,B,un=0,vg=0,ul=0):
    s=GEN['settings'][setting]
    lam,k,sig=s['lambda_direct'],s['kappa'],s['sigma']
    e,d=E-.30,D-.30
    I=R=='constrained'
    cn=.55*e+.50*d+.30*e*d+.20*np.maximum(P-1,0)+.18*I
    cl=.45*e+.60*d+.30*I
    a=(A-120)/60
    m=np.exp(np.log(H/20)+np.log(.5)+un+vg+.18*a-.20*B-.06*(t-36.5)/36+lam*cn)
    eta=np.log(8.)+ul+.10*a-.08*B+lam*cl+(.60**2-sig**2)/2
    z=np.exp(eta+sig**2/2)
    return dict(c_N=cn,c_L=cl,mean_count=m,var_count=m+m**2/k,eta=eta,mean_event_h=z,
                mean_aircraft_h=m*z,var_aircraft_h2=z*z*(m*np.exp(sig*sig)+m*m/k),
                p_no_event=np.exp(-k*np.log1p(m/k)))

def inverse(m,k,u):
    p=k/(k+m)
    check(((u>0)&(u<1)&(p>0)&(p<1)).all())
    n=nbinom.ppf(u,k,p)
    n=np.where(np.isfinite(n),n,0).astype(np.int64)
    def margin(j):
        # F(j)-u, using the direct upper tail near 1.
        d=np.maximum(1,j+1)
        return np.where(j<0,-u,np.where(u>.5,(1-u)-betaincc(k,d,p),betainc(k,d,p)-u))
    tol=np.minimum(u,1-u)*1e-12
    suspect=(margin(n-1)>=-tol)|(margin(n)<=tol)
    if suspect.any():
        import mpmath as mp
        with mp.workdps(85):
            for i in np.flatnonzero(suspect):
                pp=mp.mpf(k)/(mp.mpf(k)+float(m[i]))
                def cdf(j):
                    return mp.betainc(k,j+1,0,pp,regularized=True) if j>=0 else mp.mpf(0)
                v=mp.mpf(float(u[i]))
                j=max(0,int(n[i]))
                while cdf(j)<v: j+=1
                while cdf(j-1)>=v: j-=1
                check(cdf(j-1)<v<=cdf(j))
                n[i]=j
    check((n>=0).all())
    return n

def generate(f,settings=None):
    registered(f)
    df,x,truth,plan_hash=upstream(f)
    settings=settings or ('BNWCL' if f['route'] in 'HV' else 'B')
    check(set(settings)<=set('BNWCL' if f['route'] in 'HV' else 'B') and len(set(settings))==len(settings))
    count=rng(f,'count').bit_generator.random_raw(3456)
    pit=rng(f,'pit').bit_generator.random_raw(432)
    u=uniform(count)
    a=[df[col].to_numpy() for col in ['environment_severity','support_dispersion','planned_tempo_index',
       'support_regime','flying_hours','aircraft_age_months','month','configuration_block',
       'aircraft_random_effect_count','element_random_effect_count','aircraft_random_effect_labour']]
    a[7]=a[7]=='B'
    worlds={}
    for s in settings:
        par=parameters(s,*a)
        n=inverse(par['mean_count'],GEN['settings'][s]['kappa'],u)
        sig=GEN['settings'][s]['sigma']
        g=rng(f,'severity').bit_generator
        y=np.zeros(3456)
        words=[]
        for j in range(1,int(n.max())+1):
            raw=g.random_raw(3456)
            words.append(sha(raw.tobytes()))
            active=n>=j
            y[active]+=np.exp(par['eta'][active]+sig*ndtri(uniform(raw[active])))
        check(np.isfinite(y).all() and ((n==0)==(y==0)).all())
        M=reduce8(par['mean_aircraft_h'])
        V=reduce8(par['var_aircraft_h2'])
        lm=GEN['settings'][s]['lambda_direct']*group(par['c_N']+par['c_L'])[:,0]
        worlds[s]=dict(Y=reduce8(y),N=reduce8(n),ay=group(y),an=group(n),M=M,V=V,
                       zero=group(par['p_no_event']).prod(1),log_direct=lm,
                       words=words,severity_end=3456*len(words)-1)
    if 'B' in worlds:
        for s,w in worlds.items():
            b=worlds['B']
            if s in 'CL': np.testing.assert_allclose(w['M'],b['M'],atol=1e-12,rtol=1e-11)
            if s=='L': check(np.array_equal(w['an'],b['an']))
            r=min(len(b['words']),len(w['words']))
            check(w['words'][:r]==b['words'][:r])
    receipt=dict(plan=plan_hash,upstream=digest(x),aircraft=sha(df.to_csv(index=False).encode()),
                 count=sha(count.tobytes()),pit=sha(pit.tobytes()),prefix=f['prefix'],
                 rule='RIE27-P1-v1',count_span=[0,3455],pit_span=[0,431],severity_start=0)
    return dict(x=x,truth=truth,worlds=worlds,pit=uniform(pit).reshape(6,72).T.ravel(),receipt=receipt)

