"""Convert the P-GNN GraphSAGE PPI archive to PyG raw format.
Graph membership is reconstructed from contiguous node-ID blocks, not supplied
as original graph IDs. Keep this provenance distinction in the report.
"""
import argparse, io, json, zipfile, tempfile, shutil
from pathlib import Path
import numpy as np
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {'train': (44906,20), 'valid': (6514,2), 'test': (5524,2)}

def convert(archive, dest):
    with zipfile.ZipFile(archive) as z:
        names = {Path(n).name:n for n in z.namelist()}
        def read(n): return z.read(names[n])
        g = json.loads(read('ppi-G.json'))
        mapping = json.loads(read('ppi-id_map.json'))
        labels = json.loads(read('ppi-class_map.json'))
        features = np.load(io.BytesIO(read('ppi-feats.npy')), allow_pickle=False)
    assert not g['directed'] and not g['multigraph']
    nodes = {n['id']:n for n in g['nodes']}
    assert set(nodes)==set(range(56944)) and len(g['nodes'])==56944
    assert features.shape==(56944,50) and np.isfinite(features).all()
    assert set(mapping)==set(labels)=={str(i) for i in nodes}
    assert set(mapping.values())==set(nodes)
    y = np.asarray([labels[str(i)] for i in range(len(nodes))])
    assert y.shape==(56944,121) and np.isin(y,[0,1]).all()
    x = features[[mapping[str(i)] for i in range(len(nodes))]]
    G = nx.Graph(); G.add_nodes_from(nodes)
    G.add_edges_from((e['source'],e['target']) for e in g['links'])
    assert set(G)==set(nodes) and G.number_of_edges()==len(g['links'])
    split = {i: 'test' if n['test'] else 'valid' if n['val'] else 'train' for i,n in nodes.items()}
    assert not any(n['test'] and n['val'] for n in nodes.values())
    assert all(split[u]==split[v] for u,v in G.edges)
    if dest.exists() and any(dest.iterdir()): raise RuntimeError(f'Refusing to overwrite {dest}')
    with tempfile.TemporaryDirectory() as tmp:
        stage=Path(tmp)
        for s,(n,k) in EXPECTED.items():
            ids=sorted(i for i in nodes if split[i]==s)
            assert len(ids)==n and ids==list(range(ids[0],ids[0]+n))
            H=G.subgraph(ids)
            # The archive lacks graph IDs. Large component spans identify the
            # contiguous tissue blocks; smaller components stay in their block.
            spans=sorted((min(c),max(c)) for c in nx.connected_components(H) if len(c)>100)
            assert len(spans)==k and spans[0][0]==ids[0] and spans[-1][1]==ids[-1]
            assert all(a[1]+1==b[0] for a,b in zip(spans,spans[1:]))
            graph_ids=np.empty(n,dtype=np.int64)
            for j,(lo,hi) in enumerate(spans): graph_ids[lo-ids[0]:hi-ids[0]+1]=j
            assert all(graph_ids[u-ids[0]]==graph_ids[v-ids[0]] for u,v in H.edges)
            # PyG subtracts the minimum edge endpoint per graph. Require that
            # the first node has an edge, avoiding a silent indexing shift.
            assert all(H.degree(lo)>0 for lo,hi in spans)
            np.save(stage/f'{s}_feats.npy',x[ids]); np.save(stage/f'{s}_labels.npy',y[ids])
            np.save(stage/f'{s}_graph_id.npy',graph_ids)
            payload={'directed':False,'multigraph':False,'graph':{},'nodes':[{'id':i} for i in range(n)],'links':[{'source':u-ids[0],'target':v-ids[0]} for u,v in H.edges]}
            (stage/f'{s}_graph.json').write_text(json.dumps(payload,separators=(',',':')),encoding='utf-8')
            print(f'{s}: {n} nodes, {k} inferred graphs, {2*(H.number_of_edges()-nx.number_of_selfloops(H))} directed non-loop edges; sizes: {np.bincount(graph_ids).tolist()}',flush=True)
        dest.mkdir(parents=True,exist_ok=True)
        for p in stage.iterdir(): shutil.copy2(p,dest/p.name)
    print('Converted raw files:',dest)

def verify(root):
    from torch_geometric.datasets import PPI
    for s,(n,k) in EXPECTED.items():
        ds=PPI(str(root),split='val' if s=='valid' else s,force_reload=True)
        assert len(ds)==k and sum(d.num_nodes for d in ds)==n
        assert ds.num_features==50 and ds.num_classes==121
        for d in ds: d.validate(raise_on_error=True)
        print(s, len(ds), 'graphs; edges:',sum(d.num_edges for d in ds))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path,default=ROOT/'ppi.zip'); p.add_argument('--root',type=Path,default=ROOT/'data'/'PPI'); p.add_argument('--verify',action='store_true'); a=p.parse_args()
    convert(a.archive,a.root/'raw')
    if a.verify: verify(a.root)
