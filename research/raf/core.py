"""Frozen design, typed, disposable routes and scientific identities."""
from pathlib import Path
import csv, json, hashlib, sys, platform, os, functools
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SPEC=ROOT/'protocol'
DES=SPEC/'design'
EX=json.loads((DES/'experiment.json').read_text())
GEN=json.loads((DES/'generator.json').read_text())
VIEWS=json.loads((DES/'views.json').read_text())
T0=GEN['capacity_threshold']['capacity_threshold']
# These four dummy boundaries exist only to exercise DEV report paths.
DEV_TAU=dict(T0=T0,Q80=47.,Q95=88.,A100=59.,A120=71.)

def check(ok,code='integrity'):
    if not ok: raise ValueError(code)

def encode(obj):
    return json.dumps(obj,default=lambda x:x.tolist(),sort_keys=True,
                      ensure_ascii=True,separators=(',',':'),allow_nan=False).encode()

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def digest(obj):
    return sha(encode(obj))

def rows(path):
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))

def domain_check(domain):
    if domain=='DEV' and 'RIE_RELEASE' not in os.environ: return
    check(domain=='STUDY' and sys.platform=='darwin' and platform.machine()=='arm64'
          and sys.flags.isolated and not sys.flags.optimize and sys.version_info[:2]==(3,12)
          and os.getenv('RIE_RELEASE')=='RIE27-P1-study01' and os.getenv('RIE_KEY')
          and len(os.environ['RIE_KEY'])==64,'domain disabled')

@functools.cache
def registry(domain):
    domain_check(domain)
    return tuple(r for r in rows(DES/'families.csv') if r['domain']==domain)

def registered(f):
    domain_check(f['domain'])
    check(any(f==r for r in registry(f['domain'])),'unregistered family')

def seeds(domain):
    domain_check(domain)
    tag=int.from_bytes(b'RIE27P1V1','big')<<128
    code={'DEV':1,'STUDY':3}[domain]
    def make(*args):
        return tag+int.from_bytes(bytes((code,*args)).ljust(10,b'\0'),'big')
    for f in registry(domain):
        sc=int(f['scenario'][1])
        pref=make(sc,int(f['id']))
        check(pref==int(f['prefix'],16))
        for i,role in enumerate(['context','roster','utilisation','count','severity','pit'],1):
            seed=pref+(i<<48)
            check(seed==int(f[role],16))
            yield seed,False
        for fit in (1,2):
            yield make(sc,int(f['id']),8,2,1,fit),True
            for policy,split in [(2,1)]+([(1,1)] if sc<3 else [])+([(2,2)] if f['route'] in 'HV' else []):
                blocks=13 if (policy,split,fit)==(2,1,2) and f['route'] in 'HK' else 1
                for block in range(blocks):
                    for k in range(2,7):
                        for start in range(1,21):
                            yield make(sc,int(f['id']),7,policy,split,fit,block,k,start),False
    for r in rows(DES/'resampling.csv'):
        if r['domain']==domain:
            seed=make(int(r['scenario'][1]),0,9,0,0,0,int(r['n_plan']))
            check(seed==int(r['seed'],16))
            yield seed,False

@functools.cache
def preflight(domain):
    domain_check(domain)
    for line in (SPEC/'SHA256SUMS').read_text().splitlines():
        h,path=line.split(maxsplit=1)
        check(sha((SPEC/path).read_bytes())==h,'protocol identity')
    for r in rows(SPEC/'audit/inputs.csv'):
        p=ROOT/'original'/Path(r['file']).name
        if p.is_file(): check(sha(p.read_bytes())==r['sha256'],'original identity')
    seen=set()
    states=set()
    for seed,tree in seeds(domain):
        check(seed not in seen,'seed collision')
        seen.add(seed)
        gen=np.random.MT19937 if tree else np.random.PCG64DXSM
        state=digest(gen(np.random.SeedSequence(seed)).state)
        check(state not in states,'initial state collision')
        states.add(state)
    check(len(registry(domain))=={'DEV':10,'STUDY':400}[domain])
    check(len(seen)=={'DEV':8892,'STUDY':235212}[domain],'seed scope')
    return len(seen)

@functools.cache
def templates():
    # Each registered family has the exact model set for its route.
    result={}
    for r in rows(DES/'jobs.csv'):
        code=r['scenario'],r['route']
        if code not in result or r['id']==result[code][0]['id']:
            result.setdefault(code,[]).append(r)
    return result

def jobs(f):
    registered(f)
    sc,ident=f['scenario'],f['id']
    js=[]
    c0={}
    for row in templates()[sc,f['route']]:
        j=dict(row,id=ident)
        for col in ('job','mean_pair','c0'):
            j[col]=j[col].replace(sc+'-'+row['id'],sc+'-'+ident)
        js.append(j)
        c0[j['c0']]=dict(j,job=j['c0'],model='C0',policy='shared',dispersion='one',
                         arm='C0',isotonic_pair='0',mean_pair=j['c0'])
    if f['domain']=='STUDY':
        check(sorted(js,key=lambda j:j['job'])==sorted(study_jobs()[sc,ident],key=lambda j:j['job']),'job identity')
    return list(c0.values())+js

@functools.cache
def study_jobs():
    from collections import defaultdict
    table=defaultdict(list)
    for j in rows(DES/'jobs.csv'): table[j['scenario'],j['id']].append(j)
    return table

def immutable(x):
    a=np.ascontiguousarray(x).copy()
    a.flags.writeable=False
    return a

def by_phase(split):
    end={'F':288,'A':252}[split]
    return {'train':slice(0,end),'validation':slice(end,360),'test':slice(360,432),
            'early':slice(360,396),'late':slice(396,432),'month61':slice(360,366)}

