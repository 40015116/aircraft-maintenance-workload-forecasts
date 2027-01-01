"""Rebuild the publication displays in a new directory, without a network connection."""
import argparse,hashlib,json,math,os,subprocess,sys,tempfile
from pathlib import Path

root=Path(__file__).resolve().parent

def compare(x,y):
    """Labels and shapes must match. Allow 1e-12 absolute drift in plotted coordinates."""
    if type(x) in (int,float) and type(y) in (int,float):
        return math.isclose(x,y,rel_tol=0.,abs_tol=1e-12)
    if isinstance(x,list) and isinstance(y,list):
        return len(x)==len(y) and all(compare(a,b) for a,b in zip(x,y))
    if isinstance(x,dict) and isinstance(y,dict):
        return x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x)
    return type(x)==type(y) and x==y

def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def hashes(path):
    for line in path.read_text(encoding='utf8').splitlines():
        sha,name=line.split('  ',1)
        yield sha,name
def verify_inputs():
    for sha,name in hashes(root/'SHA256SUMS'):
        f=root/name
        if f.is_symlink() or not f.is_file() or digest(f)!=sha:
            raise ValueError('Input mismatch in '+name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path,help='New directory, preferably beside the extracted code')
    p.add_argument('--strict-pdf',action='store_true',help='Require the reference PDF byte stream as well as numerical equality')
    args=p.parse_args()
    verify_inputs()
    out=args.destination.resolve()
    if out.exists():p.error('Destination already exists. Choose a new directory.')
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as temp:
        env=dict(os.environ,MPLCONFIGDIR=temp,MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1',
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',SOURCE_DATE_EPOCH='1798761600',TZ='UTC')
        for script in ['tables','design','plots','check','check_evidence']:
            subprocess.run([sys.executable,'-I','-B',str(root/'src'/(script+'.py')),str(out)],
                           cwd=temp,env=env,check=True)
    diffs=[]
    for sha,name in hashes(root/'checks/display.sha256'):
        f=out/name
        if digest(f)!=sha:
            if f.suffix=='.pdf' and not args.strict_pdf:diffs.append(name)
            else:raise ValueError('Display mismatch in '+name)
    for template in sorted((root/'checks').glob('Figure*.json')):
        actual=out/'review'/template.name
        if not compare(json.loads(template.read_text()),json.loads(actual.read_text())):
            raise ValueError('Artist data mismatch in '+template.name)
    fs=sorted(f for f in out.rglob('*') if f.is_file())
    if len(fs)!=44:raise ValueError('Unexpected output file count')
    (out/'SHA256SUMS').write_text(''.join(digest(f)+'  '+f.relative_to(out).as_posix()+'\n' for f in fs))
    print('PASS  all table bodies, cell and figure maps and plot coordinates')
    if diffs:print('REVIEW  PDF bytes differ for',', '.join(diffs),'Inspect font rendering before use.')
    else:print('PASS  eight vector PDFs match the reference bytes')
if __name__=='__main__': main()
