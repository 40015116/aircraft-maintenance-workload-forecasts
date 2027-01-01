"""Check the frozen scientific modules. Deliberately limited to disposable DEV inputs."""
import os,sys,csv,hashlib,json,unittest
from pathlib import Path
root=Path(__file__).resolve().parent/'research'
if not __debug__ or any(name in os.environ for name in ('RIE_RELEASE','RIE_KEY','RIE_PARENT')):
    raise SystemExit('Use a clean environment without native study variables or optimisation')
sys.path.insert(0,str(root))
for name in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS'.split():
    os.environ[name]='1'
def check():
    if len(sys.argv)>1:raise SystemExit('No arguments accepted')
    with (root/'origins.csv').open() as s:
        for d in csv.DictReader(s):
            f=root/d['module_or_input']
            if hashlib.sha256(f.read_bytes()).hexdigest()!=d['sha256']:raise ValueError(f.name)
    from raf.core import rows,DES,registry,preflight
    families=rows(DES/'families.csv')
    keys=['prefix','context','roster','utilisation','count','severity','pit']
    dev=[d for d in families if d['domain']=='DEV']
    assert len(dev)==10 and tuple(dev)==registry('DEV')
    assert {d[k] for d in dev for k in keys}.isdisjoint({d[k] for d in families if d['domain']!='DEV' for k in keys})
    assert preflight('DEV')==8892
    suite=unittest.defaultTestLoader.discover(str(root/'tests'),top_level_dir=str(root))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:raise SystemExit(1)
    from dev_replay import replay
    record=replay()
    a,b=record['paired_replays']
    assert a['digest']==b['digest'] and a['checked']==b['checked'] and a['checked']>0
    print(json.dumps(dict(tests=result.testsRun,dev_families=len(dev),states=record['states'],
            schedules=record['paired_replays'],restart=record['restart'],
            largest_crps_error=max(x['max_crps_discrepancy_h'] for x in record['routes']),
            largest_probability_error=max(x['max_prob_discrepancy'] for x in record['routes'])),indent=2))
if __name__=='__main__':check()
