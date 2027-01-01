"""Independent arithmetic and display checks, using only the Python standard library."""
import csv, io, hashlib, lzma, math, statistics as st, collections, re, sys, zipfile
from pathlib import Path
if not __debug__:raise SystemExit('Run without -O')
root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
z=zipfile.ZipFile(root/'data/Supplementary_tables.zip')
assert z.testzip() is None
def csvrows(path):
    with path.open(encoding='utf8',newline='') as s: return list(csv.DictReader(s))
manifest=csvrows(root/'checks/electronic_tables.csv')
assert len(z.namelist())==len(set(z.namelist()))==len(manifest)==34
for d in manifest:
    b=z.read(d['evidence_and_supplement_member'])
    assert len(b)==int(d['bytes']) and hashlib.sha256(b).hexdigest()==d['sha256']
cache={}
def table(path):
    if path not in cache:
        b=z.read(path)
        if path.endswith('.xz'): b=lzma.decompress(b)
        cache[path]=list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
    return cache[path]
def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-10),(x,y)
def t(k):return table('tables/'+k+'.csv')
def keyed(rows,keys):
    ans={tuple(d[k] for k in keys):d for d in rows}
    assert len(ans)==len(rows)
    return ans
register=table('claim_register.csv')
plan=csvrows(root/'data/contrasts.csv')
assert len(register)==len(plan)==482
assert keyed(plan,['contrast'])==keyed([{k:d[k] for k in plan[0]} for d in register],['contrast'])
assert sum(d['tier']=='primary' for d in register)==4
assert sum(d['classification']=='unresolved' for d in register)==86
assert sum(d['classification']=='positive' and re.fullmatch(
    r'S[1-4]_M[1-4]_(train|val)_iso_raw_ALL',d['contrast']) is not None for d in register)==26
assert sum(d['classification']=='unresolved' and re.fullmatch(
    r'S[1-4]_M[1-4]_(train|val)_iso_raw_ALL',d['contrast']) is not None for d in register)==6
families=collections.defaultdict(list)
ambig=[]
for d in table('tables/family_effects.csv.xz'):
    families[d['contrast']].append(d)
    ab=float(d['loss_A'])-float(d['loss_B'])
    close(ab,d['gap_AB'])
    if d['loss_C']:
        cd=float(d['loss_C'])-float(d['loss_D'])
        close(cd,d['gap_CD'])
    else:cd=0.
    close(ab-cd,d['difference'])
    if d['relative_pct_or_pp']:
        ratio=ab/float(d['loss_B'])
        if d['loss_C']:ratio-=cd/float(d['loss_D'])
        close(100*ratio,d['relative_pct_or_pp'])
    if d['unresolved']=='1':ambig.append((d['id'],d['contrast']))
assert len(families)==482 and sum(map(len,families.values()))==44600
assert sorted(ambig)==[('023','S4_M'+m+'_val_iso_train_iso_OBS') for m in '124']
scales={'absolute':'difference','relative':'relative_pct_or_pp','matched_AB':'gap_AB','matched_CD':'gap_CD'}
effects=keyed(t('effects'),['contrast','scale'])
assert collections.Counter(k[1] for k in effects)==dict(absolute=482,relative=298,matched_AB=36,matched_CD=36)
for (name,scale),e in effects.items():
    xs=[float(d[scales[scale]]) for d in families[name] if d[scales[scale]]]
    assert len(xs)==int(e['n_families'])
    close(st.fmean(xs),e['estimate'])
    close(st.stdev(xs),e['sd'])
    close(st.stdev(xs)/math.sqrt(len(xs)),e['mcse'])
    close(st.median(xs),e['median'])
    q=st.quantiles(xs,n=4,method='inclusive')
    close(q[0],e['q25']);close(q[2],e['q75'])
bounds=keyed(t('effect_bounds'),['contrast','scale'])
for d in register:
    k=d['contrast']
    fam=families[k]
    assert len(fam)==len({x['id'] for x in fam})==int(d['n'])
    assert all(1<=int(x['id'])<=int(d['through_id']) for x in fam)
    assert sum(int(x['n_rows']) for x in fam)==int(d['rows'])
    e=effects[k,'absolute']
    b=bounds[k,'absolute']
    assert d['phase']=='test' and d['classification']==b['direction']
    primary=d['tier']=='primary'
    if primary: assert d['mask']=='ALL' and d['n']=='100' and d['rows']=='7200'
    if d['wins']:
        assert int(d['wins'])==sum(x['strict_win']=='1' for x in fam)
        assert sum(int(d[a]) for a in ('wins','losses','ties','ambiguous'))==len(fam)
    assert d['directional_CI']==('98.75' if primary else '95')
    ci='98_75' if primary else '95'
    for a,c in [('estimate','estimate'),('mcse','mcse'),('pointwise_low','lo95'),
                ('pointwise_high','hi95'),('directional_low','lo'+ci),('directional_high','hi'+ci)]:
        close(d[a],e[c])
    close(d['screened_low'],b['lower'+ci+'_min'])
    close(d['screened_high'],b['upper'+ci+'_max'])
    if d['relative']:close(effects[k,'relative']['estimate'],d['relative'])
print('PASS  44,600 family differences and all 852 effect summaries across 482 planned contrasts')
for phase,goal in [('train',(100,1244,1159,37)),('validation',(72,281,267,69)),('test',(100,3540,3370,0))]:
    pop=[d for d in table('analysis/c4_by_family.csv') if d['split']=='F' and d['phase']==phase]
    assert len(pop)==100
    sub=[d for d in pop if float(d['count'])]
    assert (len(sub),sum(float(d['count']) for d in sub),sum(float(d['events']) for d in sub),
            sum(float(d['count'])<10 for d in sub))==goal
    c,=[d for d in table('analysis/c4_support.csv') if d['phase']==phase and d['split']=='F']
    close(st.fmean(float(d['events'])/float(d['count']) for d in sub),c['family_event_rate'])
    close(goal[2]/goal[1],c['pooled_event_rate'])
s4=[d for d in t('cluster_phase') if d['scenario']=='S4']
assert len(s4)==500 and all(not d['recovery_ari'] and d['recovery_reason']=='no discrete truth' for d in s4)
assert len(t('calibration'))==3200 and all(d['eligible']=='True' for d in t('calibration'))
assert [sum(int(d[k]) for d in t('audit_counts')) for k in ['planned','completed','unavailable','failed','unresolved']]==[126400,125628,772,0,0]
for d in table('verification/numeric_limits.csv'):
    rec=[r for r in t('numerics') if r['rule']==d['rule']]
    assert len(rec)==342 and sum(int(r['checked']) for r in rec)==411
    assert len({r['scope'].split('/')[0] for r in rec})==76
    assert all(r['checked']==r['passed'] and float(r['max_discrepancy'])<=float(r['tolerance'])
               and float(r['reference_bound'])<=float(d['reference_limit']) for r in rec)
    for a,b in [('max_discrepancy','max_difference'),('reference_bound','max_reference_bound')]:
        assert max(float(r[a]) for r in rec)==float(d[b])
print('PASS  validation and test support, empties, sparse families, calibration, S4 NA and recorded numerical limits')
values=collections.defaultdict(list)
cells=csvrows(out/'review/table_cells.csv')
assert len(cells)==1324
for c in cells:
    x=table(c['evidence_csv'])[int(c['row_after_header'])-1][c['field']]
    assert x==c['original']
    y=c['printed']
    if y=='NA':assert not x and c['tex_fragment']=='clusters'
    else:assert abs(float(x)*float(c['multiplier'])-float(y))<=.500001*10**(-len(y.partition('.')[2]))
    values[c['tex_fragment']].append(y)
for k,vals in values.items():
    s=(out/'numbers'/(k+'.tex')).read_text()
    assert vals==[v or 'NA' for v in re.findall(r'\$([-+]?\d+\.?\d*)\$|(?<![A-Za-z])NA(?![A-Za-z])',s)]
assert len(values)==20 and len(list((out/'numbers').glob('*.tex')))==26
links=csvrows(out/'review/figure_map.csv')
assert collections.Counter(d['figure'] for d in links)=={'1':4,'2':6,'3':8,'S1':16,'S2':80,'S3':240,'S4':8,'S5':160}
for d in links:
    r=t(d['evidence_table'])[int(d['row_after_header'])-1]
    f=d['figure']
    if f in ('3','S2','S3','S5'):
        assert [r[k] for k in ('setting','split','policy','dispersion','phase')]==['B','F','I2','one','test']
    if f in ('S2','S3','S5'):
        assert (r['mask'],r['threshold'])==('ALL','T0')
        assert r['cohort']==('common_models' if f=='S3' else 'unconditional')
        assert r['diagnostic']==('PIT' if f=='S5' else 'reliability')
        if f!='S3':assert r['method']=='raw'
        if f=='S5':assert float(r['hi95_observed'])<.40
    if f=='2':assert (r['mask'],r['scenario'])==('C4','S2')
    if f=='S1':assert r['scale']=='absolute'
    if f=='3':assert r['scenario']=='S2'
print('PASS  26 TeX table bodies, 1,324 empirical cells and 522 inputs for eight plots')
