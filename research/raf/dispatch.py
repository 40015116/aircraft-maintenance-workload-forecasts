"""Spawn-only worker pool and two distinct passes per cohort."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import os, time, sys, resource
from pathlib import Path
from .core import check, preflight, digest
from .store import Store
from .pipeline import issue_family, score_family, barrier, location

THREADS='OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS'.split()
clock=time.monotonic

def pools():
    import threadpoolctl
    entries=threadpoolctl.threadpool_info()
    check(all(os.getenv(k)=='1' for k in THREADS),'thread environment')
    check(all(t['num_threads']==1 for t in entries),'thread limit')
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    check(_openmp_effective_n_threads()==1,'OpenMP not verified')
    if not any(t['user_api']=='blas' for t in entries):
        # arm64 NumPy can use Accelerate, which threadpoolctl cannot enumerate.
        import numpy as np
        cfg=str(np.__config__.show(mode='dicts')).lower()
        check(sys.platform=='darwin' and 'accelerate' in cfg and os.getenv('VECLIB_MAXIMUM_THREADS')=='1',
              'unverified BLAS')
        entries.append(dict(internal_api='Accelerate',num_threads=1,source='VECLIB_MAXIMUM_THREADS'))
    return entries

def init(domain,ready):
    global THREAD_LIMIT
    from . import models,metrics
    from threadpoolctl import threadpool_limits
    THREAD_LIMIT=threadpool_limits(1)
    preflight(domain)
    pools()
    ready.wait(timeout=180)

def ping():
    return os.getpid()

def start(domain,n):
    spawn=mp.get_context('spawn')
    pool=ProcessPoolExecutor(n,mp_context=spawn,initializer=init,initargs=(domain,spawn.Barrier(n)))
    # Submitting n tasks triggers all n initializers. None may serve work until all report ready.
    try:
        for fu in [pool.submit(ping) for _ in range(n)]: fu.result(timeout=210)
    except BaseException:
        pool.shutdown(wait=False,cancel_futures=True)
        raise
    return pool

def size(path):
    files=[x.stat().st_size for x in path.rglob('*') if x.is_file()]
    check(max(files,default=0)<=64*1024**2,'chunk')
    return sum(files)

def service(phase,base,f,identity,taus,h,wave):
    from . import store
    read,written=store.READ,store.WRITE
    begin=clock()
    path=location(base,f,identity,taus).path
    before=size(path)
    value=issue_family(base,f,identity,taus) if phase=='issue' else score_family(base,f,identity,taus,h,wave)
    cert=pools()
    after=size(path)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    return dict(value=value,begin=begin,end=clock(),rss=rss,pid=os.getpid(),pools=cert,
                read_bytes=store.READ-read,write_bytes=store.WRITE-written,work_bytes=after)

def dispatch(pool,phase,base,fs,identity,taus,hs=None,wave=None,reverse=False,progress=None):
    futures={}
    start=clock()
    for i in (reversed(range(len(fs))) if reverse else range(len(fs))):
        if progress: progress()
        future=pool.submit(service,phase,base,fs[i],identity,taus,hs[i] if hs else None,wave)
        futures[i]=future
    records=[None]*len(fs)
    for i,fu in futures.items():
        records[i]=fu.result()
        if progress: progress()
    elapsed=clock()-start
    return records,elapsed

def exercise(base,fs,identity,taus,pool,name='wave',reverse=False,progress=None):
    u,t1=dispatch(pool,'issue',base,fs,identity,taus,reverse=reverse,progress=progress)
    hashes=[r['value'] for r in u]
    mid=clock()
    bh=barrier(base,fs,identity,taus,hashes,name)
    select_s=clock()-mid
    wave=(name,fs,hashes,bh)
    v,t2=dispatch(pool,'score',base,fs,identity,taus,hashes,wave,reverse,progress)
    return dict(u=u,v=v,t1=t1,t2=t2,selection=select_s,barrier=bh)

def verify(base,fs,identity,taus,name,run):
    hh=[row['value'] for row in run['u']]
    bh=run['barrier']
    sel,h=Store(base,identity).get(name,[fs,hh,taus])
    check(h==bh)
    n=0
    for f,h,v in zip(fs,hh,run['v']):
        st=location(base,f,identity,taus)
        for i,k in enumerate(('data','raw','maps')):
            check(st.get(k,h[:i])[1]==h[i])
        tables,z=st.get('score',[h,bh])
        check(z==v['value'])
        n+=sum(r['checked'] for r in tables['audit'])
    check(n==len(sel['picks']),'unreconciled sample')
    return n

def interrupt(base,identity):
    st=Store(base,identity)
    try: st.save('partial',{'abc':list(range(100))},interrupt=True)
    except InterruptedError: os._exit(83)
    raise RuntimeError('interruption failed')

def restart_test(path,identity):
    # Stop an actual child before a receipt, then reopen on the same volume.
    p=mp.get_context('spawn').Process(target=interrupt,args=(path,identity))
    p.start()
    p.join(60)
    check(p.exitcode==83)
    st=Store(path,identity)
    check(not st.has('partial') and any(st.path.glob('*.tmp')))
    try: st.get('partial')
    except ValueError: pass
    else: raise ValueError('partial reused')
    _,h=st.save('partial',{'abc':list(range(100))})
    st.save('child',{'payload':1},[h])
    try: st.get('child',['0'*64])
    except ValueError: pass
    else: raise ValueError('bad dependency reused')
    check(st.get('partial')[1]==h and st.get('child',[h])[0]['payload']==1)

