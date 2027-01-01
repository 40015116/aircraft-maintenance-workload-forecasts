"""Equal-family estimates. Ratios of sums are used only for binned diagnostics."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import csv
import math
import numpy as np

SPEC = Path(__file__).resolve().parents[1] / 'protocol'
B = 10_000
CRPS_ERR = 1e-6
BRIER_ERR = 2e-8 + 1e-16
NAN = float('nan')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def registry(name):
    with (SPEC/'design'/f'{name}.csv').open(encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def wilson(w, n):
    if not n:
        return NAN, NAN
    check(0 <= w <= n, 'Wilson counts')
    z = 1.959963984540054
    p = w/n
    ctr = p + z*z/(2*n)
    d = z*math.sqrt((p*(1-p) + z*z/(4*n))/n)
    return (ctr-d)/(1+z*z/n), (ctr+d)/(1+z*z/n)


def classify(a,b,ra,rb):
    """1 strict win, -1 loss, 0 tie, None numerical ambiguity.

    Include variation of the prescribed relative tolerance itself.
    """
    if not all(math.isfinite(f) and f >= 0 for f in (a,b,ra,rb)):
        raise ValueError('loss boundaries')
    l1, u1, l2, u2 = max(0.,a-ra), a+ra, max(0.,b-rb), b+rb
    etalo = 1e-8*max(1.,l1,l2)
    etahi = 1e-8*max(1.,u1,u2)
    if u1-l2 < -etahi:
        return 1
    if l1-u2 > etahi:
        return -1
    if l1-u2 >= -etalo and u1-l2 <= etalo:
        return 0
    return None


def paired(losses, radii, relative=True):
    """Signed gap or change of signed gap, with interval arithmetic."""
    check(len(losses) in (2,4) and len(losses)==len(radii), 'term count')
    x=np.asarray(losses,dtype=float)
    r=np.asarray(radii,dtype=float)
    check(np.all(np.isfinite(x+r) & (x>=0) & (r>=0)),'non-finite loss or uncertainty')
    lo=np.maximum(0.,x-r)
    hi=x+r
    d=x[0]-x[1]
    dl, du=lo[0]-hi[1], hi[0]-lo[1]
    if len(x)==4:
        d-=x[2]-x[3]
        dl-=hi[2]-lo[3]
        du-=lo[2]-hi[3]
    p=pl=pu=NAN
    if relative and np.all(x[1::2]>0):
        p=100*(x[0]-x[1])/x[1]
        if len(x)==4:
            p-=100*(x[2]-x[3])/x[3]
        if np.all(lo[1::2]>0):
            pl,pu=100*(lo[0]/hi[1]-1),100*(hi[0]/lo[1]-1)
            if len(x)==4:
                pl-=100*(hi[2]/lo[3]-1)
                pu-=100*(lo[2]/hi[3]-1)
    return d, dl, du, p, pl, pu


def matrix(domain,scenario,n):
    """Use only the registered resampling key for the authorised domain."""
    check(domain in ('DEV','STUDY'), 'domain not released')
    from .core import domain_check
    domain_check(domain)
    rows=[d for d in registry('resampling') if
          (d['domain'],d['scenario'],int(d['n_plan']))==(domain,scenario,n)]
    check(len(rows)==1, 'unregistered or duplicated bootstrap key')
    seed=int(rows[0]['seed'],16)
    expected=(int.from_bytes(b'RIE27P1V1','big')<<128) + int.from_bytes(bytes(
        [1 if domain=='DEV' else 3,int(scenario[1:]),0,9,0,0,0,n,0,0]),'big')
    check(seed==expected,'bootstrap address')
    gen=np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(seed)))
    return gen.integers(0,n,size=(B,n),dtype=np.int64,endpoint=False)


class Bootstrap:
    """One count matrix per registered prefix, computed once and reused.

    Each bootstrap roster is reduced to multiplicities. A masked family keeps
    its column in every statistic and contributes zero to both sums. Rows of
    zero total weight are excluded only from the percentile calculation.
    """
    def __init__(self,domain,scenario,n):
        self.n=n
        ids=matrix(domain,scenario,n)
        self.digest=sha256(ids.astype('<i8',copy=False).tobytes()).hexdigest()
        flat=ids+np.arange(B,dtype=np.int64)[:,None]*n
        self.counts=np.bincount(flat.ravel(),minlength=B*n).reshape(B,n).astype(float)
        check((self.counts.sum(axis=1)==n).all(), 'bootstrap size')
        self.counts.flags.writeable=False
        self.cache=lru_cache(maxsize=128)(self._weights)

    def _weights(self,b):
        denom=np.frombuffer(b,dtype='d')
        return self.counts@denom

    def draws(self,x,weights=None):
        x=np.asarray(x,dtype=float)
        check(x.shape==(self.n,) and not np.isinf(x).any(), 'cohort vector')
        ok=np.isfinite(x)
        w=ok.astype(float) if weights is None else np.where(ok,weights,0.)
        check(w.shape==x.shape and np.all(np.isfinite(w) & (w>=0)), 'invalid weights')
        den=self.cache(w.astype(float,copy=False).tobytes())
        num=self.counts@np.where(ok,x*w,0.)
        return np.divide(num,den,out=np.full(B,np.nan),where=den>0)

    def interval(self,x,weights=None,family=False):
        x=np.asarray(x,dtype=float)
        ok=np.isfinite(x)
        if weights is not None:
            ok &= (np.asarray(weights)>0)
        if not ok.any():
            return 0,NAN,NAN,NAN,NAN
        vals=self.draws(x,weights)
        clean=vals[np.isfinite(vals)]
        if len(clean)<9500 or ok.sum()<2:
            return len(clean),NAN,NAN,NAN,NAN
        levels=[.025,.975,.00625,.99375] if family else [.025,.975]
        bounds=np.quantile(clean,levels,method='linear',overwrite_input=True)
        return (len(clean),*bounds) if family else (len(clean),*bounds,NAN,NAN)

    def describe(self,x,sizes,eligible=None,unresolved=None,family=False,reason='empty'):
        x=np.asarray(x,dtype=float)
        sizes=np.asarray(sizes)
        if eligible is None:
            eligible=np.ones(self.n,dtype=bool)
        if unresolved is None:
            unresolved=np.zeros(self.n,dtype=bool)
        check(x.shape==sizes.shape==eligible.shape==unresolved.shape==(self.n,),
              'planned ID grid')
        check(np.all((sizes>=0) & np.isfinite(sizes)) and not np.isinf(x).any(),
              'invalid support')
        x=np.where(eligible,x,NAN)
        ok=np.isfinite(x)
        y=x[ok]
        m=len(y)
        nb,l,h,lb,hb=self.interval(x,family=family)
        sd=np.std(y,ddof=1) if m>1 else NAN
        qs=np.quantile(y,[.10,.25,.50,.75,.9]) if m else [NAN]*5
        a=int((unresolved & ok).sum())
        status,code='valid',''
        if not m:
            status,code='unavailable',reason if eligible.any() else 'no_joint'
        elif a:
            status,code='unresolved','boundary_ambiguous'
        elif m<2 or nb<9500:
            status,code='unavailable','insufficient_bootstrap'
        return dict(n_planned=self.n,n_eligible=int(eligible.sum()),n_families=m,
                    n_rows=int(sizes[ok].sum()),n_empty=int(((sizes==0)&eligible).sum()),
                    n_sparse=int(((sizes>0)&(sizes<10)&eligible).sum()),
                    n_undefined=int((~ok & eligible).sum()),n_unresolved=a,
                    status=status,reason=code,estimate=y.mean() if m else NAN,
                    sd=sd,mcse=sd/math.sqrt(m) if m>1 else NAN,
                    median=qs[2],q25=qs[1],q75=qs[3],lo95=l,hi95=h,boot_defined=nb,
                    p10=qs[0],p90=qs[4],min=y.min() if m else NAN,max=y.max() if m else NAN,
                    lo98_75=lb,hi98_75=hb)


def comparison(c, rows, boot):
    """rows are in increasing family ID order with a row per term and ID."""
    n=boot.n
    has_gap=bool(c['C'])
    event=c['direction']=='event_definition_change'
    primary=c['tier']=='primary'
    win=not (has_gap or event)
    metric='crps_h' if c['loss']=='CRPS_h' else 'brier'
    radius='crps_radius' if metric=='crps_h' else 'brier_radius'
    err=CRPS_ERR if metric=='crps_h' else BRIER_ERR
    check(len(rows)==n==int(c['through_id']), 'contrast roster')
    out=[]
    sizes=np.zeros(n,dtype=int)
    numeric=np.full((n,6),np.nan)
    eligible=np.zeros(n,dtype=bool)
    decisions=np.full(n,np.nan)
    ambiguous=np.zeros(n,dtype=bool)
    base=np.full((n,2),np.nan)
    for i,terms in enumerate(rows):
        check(len(terms)==(4 if has_gap else 2),'incomplete contrast')
        fid=f'{i+1:03d}'
        check(all(r['id']==fid and r['scenario']==c['scenario'] and
                  r['phase']==c['phase'] and r['mask']==c['mask'] for r in terms),
              'mismatched pairs')
        m=int(terms[0]['n_rows'])
        check(all(int(r['n_rows'])==m for r in terms),'different row support')
        sizes[i]=m
        rec=dict(contrast=c['contrast'],id=fid,n_rows=m,status='unavailable',
                 reason='',unresolved=0)
        out.append(rec)
        eligible[i]=all(r['eligible'] for r in terms)
        if not eligible[i]:
            rec['reason']='no_joint'
            continue
        if m==0:
            rec['reason']='empty'
            continue
        losses=[r[metric] for r in terms]
        rad=[r.get(radius,err) for r in terms]
        numeric[i]=paired(losses,rad,not event)
        rec.update({'loss_'+s:v for s,v in zip('ABCD',losses)})
        rec.update(status='valid',difference=numeric[i,0],gap_AB=losses[0]-losses[1],
                   relative_pct_or_pp=numeric[i,3])
        base[i,0]=rec['gap_AB']
        if has_gap:
            rec['gap_CD']=base[i,1]=losses[2]-losses[3]
        if not event and not np.isfinite(numeric[i,3]):
            rec['reason']='zero_reference'
        if win:
            cls=classify(*losses,*rad)
            if cls is not None:
                decisions[i]=cls
                rec.update(strict_win=int(cls==1),tie=int(cls==0))
            else:
                ambiguous[i]=True
        if any(r['status']=='unresolved' for r in terms):
            ambiguous[i]=True
        if ambiguous[i]:
            rec.update(unresolved=1,status='unresolved',reason='boundary_ambiguous')
    summaries=[]
    envelopes=[]
    def add(scale,x,lo,hi,unit,screen):
        flag=ambiguous | (np.isfinite(x) & ~np.isfinite(lo))
        stats=boot.describe(x,sizes,eligible,flag,family=primary and scale=='absolute',
                            reason='zero_reference' if scale=='relative' else 'empty')
        stats.update(contrast=c['contrast'],tier=c['tier'],scenario=c['scenario'],
                     mask=c['mask'],loss=c['loss'],unit=unit,scale=scale)
        summaries.append(stats)
        if screen:
            # Undefined/near-zero denominators invalidate the full relative envelope.
            regular=np.array_equal(np.isfinite(x),np.isfinite(lo))
            joint=primary and scale=='absolute'
            l=boot.interval(lo,family=joint) if regular else [NAN]*5
            h=boot.interval(hi,family=joint) if regular else [NAN]*5
            lower,upper=(l[3],h[4]) if joint else (l[1],h[2])
            direction='unresolved'
            if regular and not stats['n_unresolved'] and np.isfinite(lower+upper):
                direction='negative' if upper<0 else 'positive' if lower>0 else 'unresolved'
            if direction=='unresolved' and stats['status']=='valid':
                stats.update(status='unresolved',reason='insufficient_directional_precision')
            envelopes.append(dict(contrast=c['contrast'],scale=scale,
                mean_low=np.nanmean(lo) if regular and np.isfinite(lo).any() else NAN,
                mean_high=np.nanmean(hi) if regular and np.isfinite(hi).any() else NAN,
                lower95_min=l[1],lower95_max=h[1],upper95_min=l[2],upper95_max=h[2],
                lower98_75_min=l[3],lower98_75_max=h[3],upper98_75_min=l[4],upper98_75_max=h[4],
                direction=direction))
        return stats
    unit='h' if metric=='crps_h' else 'Brier'
    absrow=add('absolute',*numeric[:,:3].T,unit,True)
    if win:
        n_valid=absrow['n_families']
        w,l,t=[int((decisions==j).sum()) for j in (1,-1,0)]
        a=n_valid-w-l-t
        absrow.update(wins=w,losses=l,ties=t,ambiguous=a,
            win_fraction=w/n_valid if n_valid and not a else NAN,
            win_min=w/n_valid if n_valid else NAN,win_max=(w+a)/n_valid if n_valid else NAN,
            wilson_low=wilson(w,n_valid)[0],wilson_high=wilson(w+a,n_valid)[1])
    if not event:
        add('relative',*numeric[:,3:].T,'pp' if has_gap else '%',True)
        keep=np.isfinite(numeric[:,3])
        if (np.isfinite(numeric[:,0]) & ~keep).any():
            add('matched_absolute',*np.where(keep[:,None],numeric[:,:3],NAN).T,unit,True)
    if has_gap:
        for col,scale in enumerate(('matched_AB','matched_CD')):
            add(scale,base[:,col],base[:,col],base[:,col],unit,False)
    return out,summaries,envelopes
