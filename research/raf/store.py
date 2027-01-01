"""Small immutable objects. The .ok receipt is written last. No pickle."""
from pathlib import Path
import gzip, json, os, uuid, re
from .core import check, sha, encode, digest
READ=WRITE=0
MAX=64*1024**2

def put(p,b):
    global READ,WRITE
    check(len(b)<=MAX and not p.exists() and not p.is_symlink(),'unsafe chunk')
    with p.open('xb') as h:
        h.write(b)
        h.flush()
        os.fsync(h.fileno())
    check(p.read_bytes()==b,'readback')
    WRITE+=len(b)
    READ+=len(b)

def rename(tmp,dst):
    check(not dst.exists() and not dst.is_symlink())
    tmp.rename(dst)
    # Directory fsync is supported on some, but not all, portable volumes.
    try:
        fd=os.open(dst.parent,os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    except OSError:
        if not dst.is_file(): raise

class Store:
    def __init__(self,path,identity):
        self.path=Path(path)
        check(not self.path.is_symlink())
        self.path.mkdir(exist_ok=True)
        self.identity=identity

    def marker(self,name):
        check(re.fullmatch('[a-z0-9-]{1,32}',name))
        return self.path/(name+'.ok')

    def has(self,name):
        return self.marker(name).exists()

    def get(self,name,deps=()):
        global READ
        marker=self.marker(name)
        check(not marker.is_symlink() and marker.is_file(),'incomplete')
        m=json.loads(marker.read_bytes())
        check(m['dependency']==digest([self.identity,name,deps]),'dependency mismatch')
        check(re.fullmatch('[0-9a-f]{24}[.]gz',m['file']) and m['file'].endswith('.gz'))
        p=self.path/m['file']
        check(not p.is_symlink() and p.stat().st_size<=MAX)
        b=p.read_bytes()
        READ+=len(b)+marker.stat().st_size
        check(sha(b)==m['bytes'],'damaged data')
        raw=gzip.decompress(b)
        check(sha(raw)==m['digest'],'damaged content')
        return json.loads(raw),m['digest']

    def save(self,name,obj,deps=(),interrupt=False):
        marker=self.marker(name)
        check(not self.has(name),'immutable checkpoint')
        global READ
        uid=uuid.uuid4().hex[:24]
        raw=encode(obj)
        b=gzip.compress(raw,compresslevel=3,mtime=0)
        tmp=self.path/(uid+'.tmp')
        if interrupt:
            put(tmp,b[:len(b)//2])
            raise InterruptedError('intentional partial write')
        put(tmp,b)
        dst=self.path/(uid+'.gz')
        rename(tmp,dst)
        check(dst.read_bytes()==b)
        READ+=len(b)
        receipt=dict(file=dst.name,dependency=digest([self.identity,name,deps]),
                     bytes=sha(b),digest=sha(raw))
        temp=self.path/(uid+'.part')
        put(temp,encode(receipt))
        rename(temp,marker)
        return self.get(name,deps)

    def cached(self,name,make,deps=()):
        return self.get(name,deps) if self.has(name) else self.save(name,make(),deps)

