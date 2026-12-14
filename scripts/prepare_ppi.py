"""Install the standard PPI raw dataset without changing other project data."""
import argparse
from pathlib import Path
import tempfile
import zipfile
import shutil
import urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URLS = ['https://data.dgl.ai/dataset/ppi.zip', 'https://s3.us-east-2.amazonaws.com/dgl.ai/dataset/ppi.zip']
NAMES = [f'{s}_{f}' for s in ('train','valid','test') for f in ('feats.npy','graph_id.npy','graph.json','labels.npy')]

def install(archive, raw):
    with zipfile.ZipFile(archive) as z:
        members = {Path(n.replace('\\','/')).name:n for n in z.namelist() if not n.endswith('/')}
        if not set(NAMES) <= members.keys():
            raise ValueError('Archive does not contain all 12 standard PPI files')
        with tempfile.TemporaryDirectory() as d:
            stage = Path(d)
            for n in NAMES:
                with z.open(members[n]) as src, (stage/n).open('wb') as dst:
                    shutil.copyfileobj(src,dst)
            for s,count in [('train',20),('valid',2),('test',2)]:
                x=np.load(stage/f'{s}_feats.npy',allow_pickle=False)
                y=np.load(stage/f'{s}_labels.npy',allow_pickle=False)
                ids=np.load(stage/f'{s}_graph_id.npy',allow_pickle=False)
                assert x.ndim==2 and x.shape[1]==50 and y.shape==(len(x),121) and len(ids)==len(x) and len(np.unique(ids))==count, f'Unexpected PPI split {s}'
            raw.mkdir(parents=True,exist_ok=True)
            for n in NAMES:
                if (raw/n).exists() and (raw/n).read_bytes()!=(stage/n).read_bytes():
                    raise RuntimeError(f'Existing different file: {raw/n}; inspect before replacing')
            for n in NAMES:
                if not (raw/n).exists(): shutil.copy2(stage/n,raw/n)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--archive',type=Path); p.add_argument('--root',type=Path,default=ROOT/'data'/'PPI'); p.add_argument('--verify',action='store_true'); a=p.parse_args()
    raw=a.root/'raw'
    if a.archive: install(a.archive,raw)
    elif not all((raw/n).is_file() for n in NAMES):
        with tempfile.TemporaryDirectory() as d:
            for url in URLS:
                try:
                    print('Downloading',url,flush=True)
                    archive=Path(d)/'ppi.zip'
                    with urllib.request.urlopen(url,timeout=45) as src, archive.open('wb') as dst: shutil.copyfileobj(src,dst)
                    install(archive,raw); break
                except Exception as e: print(type(e).__name__,e,flush=True)
            else: raise SystemExit('Download failed. Obtain the original ppi.zip or teammate raw folder; use --archive.')
    print('Raw files:',raw,flush=True)
    if a.verify:
        from torch_geometric.datasets import PPI
        for s,n in [('train',20),('val',2),('test',2)]:
            ds=PPI(str(a.root),split=s); assert len(ds)==n and ds.num_features==50 and ds.num_classes==121
            print(s,len(ds),'graphs',flush=True)
if __name__=='__main__': main()
