"""Generate the six design tables from prespecified settings and row counts."""
import json, csv, sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'data'
dest=Path(sys.argv[1])/'numbers'
def load(n):return json.loads((base/(n+'.json')).read_text())
def read(n):
    with (base/(n+'.csv')).open(newline='') as stream: return list(csv.DictReader(stream))
def write(name,lines):
    (dest/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
g=load('generator')
e=load('experiment')
v=load('views')['views']
assert e['protocol']=='RIE27-P1-v1'
assert e['models']==dict(C0=[],M0=['intercept'],M1=['Z'],M1R=['Z','R'],M2=['Z','R','X'],
    M3=['Z','R','K'],M4=['Z','R','X','K'],M5=['Z'],M6=['Z','R','X'],
    M2S=['Z','R','X','S'],M4S=['Z','R','X','K','S'])
assert set(v['I2']['payload'])==set('P D duration R avg_age frac_B nominal_days E_lag'.split())
assert set(v['I1']['payload'])==set('P D duration R avg_age frac_B actual_days E H'.split())
assert v['I1_addition']['payload']==['S']
assert g['scenario_markov']['S2']['test']['starts_at_month']==61
assert g['scenario_markov']['S3']['late']['starts_at_month']==g['configuration']['S3_upgrade_start_month']==37
assert g['configuration']['S3_upgrade_end_month']==52
assert set(g['scenario_markov'])=={'S1','S2','S3'}
assert set(g['settings'])==set('BNWCL')
# Fixed verbal descriptions from the design, with the underlying settings checked above.

write('scenarios',[
    'S1 & Fixed transitions between overlapping states & Primary, persistent operating mix\\\\',
    'S2 & C4 infrequent before a transition change at month 61 & Primary, shift at test onset\\\\',
    'S3 & Transitions change at month 37 and aircraft upgrade over months 37--52 & Secondary, coincident changes\\\\',
    'S4 & Two continuous Gaussian drivers with persistence and no discrete state & Secondary, control for structure\\\\',
])
write('timing',[
    'Flying-hours scale $h$ & Predicted typical hours & Realised total $H$\\\\',
    'Scheduled days & Nominal per aircraft & Realised per aircraft\\\\',
    'Severity in $X$ & Previous month & Current month\\\\',
    '$P,D,\\Delta,R$ & Announced plan & Same values under adherence\\\\',
    'Sorties & Excluded & Realised total in M2S and M4S only\\\\',
    'Roster and calendar & Known before month & Same information\\\\',
])
write('models',[
    'C0 & No rate model & Historical reference for skill\\\\',
    'M0 & None & Common labour rate per flying hour\\\\',
    'M1 & $Z$ & Adjusted baseline\\\\',
    'M1R & $Z,R$ & Increment from posture alone\\\\',
    'M2 & $Z,R,X$ & Full explicit context\\\\',
    'M3 & $Z,R,K(X)$ & Replace four descriptors with one label\\\\',
    'M4 & $Z,R,X,K(X)$ & Add a label to the same information\\\\',
    'M5, M6 & $Z$ and $Z,R,X$ & Matched shallow boosted trees\\\\',
    'M2S, M4S & M2, M4 plus sorties & Isolate the extra sortie field within I1\\\\',
])
rows=[]
for k,d in g['context_states']['descriptors'].items():
    xs=[d[p] for p in ('planned_tempo_median','environment_mean','support_dispersion_mean','nominal_sortie_duration_median')]
    xs.extend(d['support_regime_probs'][p] for p in ('routine','distributed','constrained'))
    rows.append(' & '.join([k]+[f'{x:.2f}' for x in xs])+r'\\')
write('state',rows)
rows=[]
for k in ('F','A'):
    d=e['splits'][k]
    rows.append(' & '.join([k]+['--'.join(map(str,d[p])) for p in ('provisional','inner','final','validation','test')])+r'\\')
write('splits',rows)
jobs=read('jobs')
refs=read('climatology')
assert len({r['job'] for r in jobs})==len(jobs)==6280
assert {r['c0'] for r in jobs}=={r['c0'] for r in refs}
assert len(refs)==len({r['c0'] for r in refs})==800
assert len({(r['scenario'],r['id']) for r in jobs})==400
assert len({(r['scenario'],r['id'],r['setting']) for r in jobs if r['setting']!='B'})==320
spec=[('main','B, I2, F, eight models','S1--S4, all'),
      ('conditional','B, I1, F, seven models','S1--S2, all'),
      ('variant','N, W, C, L, I2, F','S1--S2, first 40'),
      ('null_conditional','N, I1, F','S1--S2, first 40'),
      ('earlier','B, I2, A','S1--S2, first 40'),
      ('dispersion','B, I2, F, two spreads','S1--S2, first 40')]
def counts(rows):
    return [len(rows)]+[sum(int(x[k+'_rows']) for x in rows) for k in ('validation','test')]
assert sum(counts(jobs)[1:]+counts(refs)[1:])==1031040
lines=[]
for arm,label,cohort in spec:
    a=[r for r in jobs if r['arm']==arm]
    assert len({(r['scenario'],r['id']) for r in a})=={'main':400,'conditional':200}.get(arm,80)
    lines.append(' & '.join([label,cohort]+[f'{x:,}' for x in counts(a)])+r'\\')
lines[-1]+=r'\midrule'
f=sum(x['split']=='F' for x in refs)
lines.extend([label+'&'.join(f'{x:,}' for x in counts(a))+r'\\'
        for a,label in [(jobs,'Model total & &'),(refs,f'Shared C0 & {f} F and {len(refs)-f} A &')]])
write('jobs',lines)
print('Six design tables from the protocol, including 6,280 model jobs and 800 references')
