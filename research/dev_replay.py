"""Cloud entry point. DEV only, no timing extrapolation."""
import os
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS'.split():
    os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
import sys, tempfile, json, unittest
from pathlib import Path

def replay():
    from raf.core import registry, DEV_TAU, check, jobs, digest, preflight
    from raf.dispatch import exercise,start,verify,restart_test
    from raf.pipeline import location
    from raf.store import Store
    ident='dev-only'
    fs=registry('DEV')
    result=dict(states=preflight('DEV'),domain='DEV',routes=[],paired_replays=[])
    with tempfile.TemporaryDirectory() as t:
        base=Path(t)
        restart_test(base/'interrupt',ident)
        for i,(families,n,reverse) in enumerate([(fs,3,False),(fs,1,True)]):
            work=base/str(i)
            work.mkdir()
            with start('DEV',n) as pool:
                run=exercise(work,families,ident,DEV_TAU,pool,reverse=reverse)
            checked=verify(work,families,ident,DEV_TAU,'wave',run)
            if not i:
                # Reopen a committed family from disk, without regenerating it.
                from raf.pipeline import issue_family
                check(issue_family(work,fs[0],ident,DEV_TAU)==run['u'][0]['value'])
                for f,u,v in zip(fs,run['u'],run['v']):
                    table,h=location(work,f,ident,DEV_TAU).get('score',[u['value'],run['barrier']])
                    if f['scenario']=='S4':
                        check(all(c['recovery_ari'] is None and c['recovery_reason']=='no discrete truth'
                                  for c in table['cluster_phase']))
                    result['routes'].append(dict(scenario=f['scenario'],route=f['route'],id=f['id'],
                        jobs=len(jobs(f)),rows=len(table['family_metrics']),bins=len(table['family_bins']),
                        refs=sum(a['checked'] for a in table['audit']),
                        max_crps_discrepancy_h=max(a['crps_max_h'] for a in table['audit']),
                        max_prob_discrepancy=max(a['probability_max'] for a in table['audit']),
                        seals=u['value'],scores=h))
            val=digest([[r['value'] for r in run[k]] for k in ('u','v')]+[run['barrier']])
            result['paired_replays'].append(dict(workers=n,reverse=reverse,checked=checked,digest=val))
            print('Verified DEV replay',i+1,flush=True)
        check(result['paired_replays'][0]['digest']==result['paired_replays'][1]['digest'],'order')
        result['restart']='partial refused, seal reused, changed dependency refused'
        return result

