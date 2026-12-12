"""Consolidate full B5/B6 results without training or changing source CSVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ['cora','citeseer','pubmed','amazon_photo','amazon_computers','coauthor_cs','coauthor_physics','ppi']
MODELS = ['gcn','gat','gatv2','constgat']
PENALTY = ['cora','citeseer','pubmed','amazon_photo']
LAMBDAS = [-.05,-.01,0.,.01,.05]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, dataset):
    df = pd.read_csv(path)
    if 'dataset' in df:
        check(set(df.dataset) == {dataset}, f'{path}: wrong dataset')
    else:
        df.insert(0, 'dataset', dataset)
    return df


def pairs(df, columns, expected, label):
    actual = list(df[columns].itertuples(index=False, name=None))
    check(len(actual) == len(expected) and set(actual) == expected,
          f'{label}: incomplete or duplicate groups')


def bounded(df, columns, label):
    a = df[columns].to_numpy(dtype=float)
    check(np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all(),
          f'{label}: invalid metric values')


def compare(a, b, label):
    check(np.allclose(a, b, atol=1e-10, rtol=1e-7, equal_nan=True),
          f'{label}: saved summary disagrees with raw runs')


def main(root):
    outputs = {k: [] for k in ['evaluation_runs','performance_summary','paired_tests','entropy_summary','entropy_heads','entropy_correlations','penalty_runs','penalty_summary','penalty_tests','tuning_inventory']}
    for d in DATASETS:
        p = root/'extension_results'/d
        runs = read(p/'results.csv', d)
        pairs(runs, ['model','seed'], {(m,s) for m in MODELS for s in range(10)}, d)
        bounded(runs, ['val_metric','test_metric'], d)
        summary = read(p/'variants_summary.csv', d)
        pairs(summary,['model'],{(m,) for m in MODELS},d+' summary')
        actual = runs.groupby('model').test_metric.agg(['mean','std','count']).sort_index()
        saved = summary.set_index('model').sort_index()
        compare(actual[['mean','std','count']],saved[['mean','std','n']],d)
        metric = 'micro-F1' if d == 'ppi' else 'accuracy'
        for frame in (runs,summary):
            frame['metric'] = metric
            frame['exploratory_ppi'] = d == 'ppi'
        outputs['evaluation_runs'].append(runs)
        outputs['performance_summary'].append(summary)
        tests = read(p/'variants_tests.csv', d)
        pairs(tests,['comparison'],{('gat vs '+m,) for m in MODELS if m!='gat'},d+' tests')
        wide = runs.pivot(index='seed',columns='model',values='test_metric')
        for row in tests.itertuples():
            other = row.comparison.split(' vs ')[1]
            diff = wide.gat-wide[other]
            pv = 1. if np.allclose(diff,0) else ttest_rel(wide.gat,wide[other]).pvalue
            compare([diff.mean(),pv,min(1.,3*pv),10],[row.mean_difference,row.p_value,row.adjusted_p,row.n],d+' paired test')
        tests['metric'] = metric
        tests['exploratory_ppi'] = d=='ppi'
        outputs['paired_tests'].append(tests)
        for m in MODELS:
            f=p/f'tuning_{d}_{m}.csv'
            if not f.exists():
                check(d in DATASETS[:3] and m in ['gcn','gat'],f'Missing {f}')
                outputs['tuning_inventory'].append(pd.DataFrame([dict(dataset=d,model=m,trials=0,status='reused configuration (no new tuning file)')]))
                continue
            t=pd.read_csv(f)
            ids=set(t.config_id)
            check(len(ids)==20,f'{f}: expected 20 configurations')
            pairs(t,['config_id','seed'],{(i,s) for i in ids for s in range(3)},str(f))
            outputs['tuning_inventory'].append(pd.DataFrame([dict(dataset=d,model=m,trials=len(t),status='new tuning')]))
        if d!='ppi':
            es=read(p/'entropy_summary.csv',d)
            pairs(es,['model','layer'],{(m,l) for m in MODELS[1:] for l in [1,2]},d+' entropy')
            check((es['count']==5).all(),d+' entropy seed counts')
            eh=read(p/'entropy_heads.csv',d)
            check((eh['count']==5).all(),d+' head seed counts')
            ec=read(p/'entropy_correlations.csv',d)
            pairs(ec,['model','layer','seed'],{(m,l,s) for m in MODELS[1:] for l in [1,2] for s in range(5)},d+' correlations')
            check(ec.loc[ec.model=='constgat',['degree_rho','correctness_rho']].isna().all().all(),d+': stale Const-GAT correlations; run regeneration first')
            for name,frame in [('entropy_summary',es),('entropy_heads',eh),('entropy_correlations',ec)]: outputs[name].append(frame)
        print(f'[OK] {d}: 40 evaluations')
    for d in PENALTY:
        p=root/'penalty_results'/d
        r=read(p/'penalty_runs.csv',d)
        pairs(r,['lam','seed'],{(l,s) for l in LAMBDAS for s in range(5)},d+' penalty')
        bounded(r,['test_metric','val_metric','mean_entropy'],d+' penalty')
        s=read(p/'penalty_summary.csv',d)
        pairs(s,['lam'],{(l,) for l in LAMBDAS},d+' penalty summary')
        a=r.groupby('lam').agg(accuracy_mean=('test_metric','mean'),accuracy_std=('test_metric','std'),val_mean=('val_metric','mean'),entropy_mean=('mean_entropy','mean'),entropy_std=('mean_entropy','std'),n=('seed','count')).sort_index()
        compare(a,s.set_index('lam').sort_index()[a.columns],d+' penalty summary')
        outputs['penalty_runs'].append(r); outputs['penalty_summary'].append(s)
        w=r.pivot(index='seed',columns='lam',values='test_metric')
        rows=[]
        for l in LAMBDAS:
            if l==0: continue
            diff=w[l]-w[0.]
            if np.all(diff==0): stat,pv=np.nan,np.nan
            else: stat,pv=ttest_rel(w[l],w[0.])
            rows.append(dict(dataset=d,lam=l,n=len(diff),mean_difference=diff.mean(),t_statistic=stat,p_value=pv,adjusted_p=min(1.,4*pv) if np.isfinite(pv) else np.nan))
        outputs['penalty_tests'].append(pd.DataFrame(rows))
        print(f'[OK] {d}: 25 regularisation runs')
    tables={k:pd.concat(v,ignore_index=True) for k,v in outputs.items()}
    perf=tables['performance_summary'].copy()
    perf['mean_std_percent']=perf.apply(lambda r:f'{100*r["mean"]:.2f} ± {100*r["std"]:.2f}',axis=1)
    wide=perf.pivot(index='dataset',columns='model',values='mean_std_percent').reindex(index=DATASETS,columns=MODELS)
    tables['accuracy_table']=wide.drop(index='ppi').reset_index()
    tables['ppi_micro_f1_table']=wide.loc[['ppi']].reset_index()
    c=tables['entropy_correlations']
    tables['correlation_summary']=c.groupby(['dataset','model','layer'],sort=False).agg(degree_mean=('degree_rho','mean'),degree_defined_seeds=('degree_rho','count'),correctness_mean=('correctness_rho','mean'),correctness_defined_seeds=('correctness_rho','count')).reset_index()
    out=root/'extension_summary'; out.mkdir(exist_ok=True)
    for name,df in tables.items(): df.to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(f'\n320 evaluations, {tables["tuning_inventory"].trials.sum()} new tuning trials, 100 regularisation runs.')
    print(f'Created {len(tables)} CSV files in {out}')
    print('Source results unchanged. Runtime values are mixed CPU/GPU; do not compare directly.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    main(parser.parse_args().root.resolve())
