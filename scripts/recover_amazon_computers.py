"""Resume the interrupted full Amazon Computers run without tuning again."""
import shutil
import numpy as np
import pandas as pd
from src.utils import ROOT, load_json
from src.train import run
from src.data import get_dataset
from scripts.run_extension import (collect_entropy, summarize_results, paired_tests,
                                   summarize_entropy, entropy_correlations, make_plots)

DATASET = 'amazon_computers'
MODELS = ['gcn', 'gat', 'gatv2', 'constgat']


def atomic_csv(df, path):
    tmp = path.with_name(path.name + '.tmp')
    df.to_csv(tmp, index=False, compression='gzip' if path.suffix == '.gz' else None)
    tmp.replace(path)


def main():
    output = ROOT / 'extension_results' / DATASET
    source = output / 'results.csv'
    backup = ROOT / 'extension_results' / 'amazon_computers_incomplete_backup'
    if not backup.exists():
        shutil.copytree(output, backup)
    rows = pd.read_csv(source)
    if rows.duplicated(['model', 'seed']).any() or set(rows.dataset) != {DATASET}:
        raise ValueError('Unexpected existing results; inspect before recovery.')
    expected = {(m, s) for m in MODELS for s in range(10)}
    if not set(zip(rows.model, rows.seed)) <= expected:
        raise ValueError('Unexpected model or seed.')
    configs = {m: load_json(output / 'configs' / f'best_{DATASET}_{m}.json') for m in MODELS}
    cache = output / 'recovery_entropy'
    cache.mkdir(exist_ok=True)
    for model in MODELS:
        for seed in range(10):
            mask = (rows.model == model) & (rows.seed == seed)
            exists = bool(mask.any())
            extract = model != 'gcn' and seed < 5
            saved = cache / f'{model}_{seed}.csv.gz'
            if exists and (not extract or saved.exists()):
                continue
            print(f'Recovering {model}, seed {seed}, entropy={extract}', flush=True)
            cfg = dict(configs[model], dataset=DATASET, model=model, seed=seed,
                       log=False, return_model=extract)
            result = run(cfg)
            trained = result.pop('model_obj', None)
            if exists:
                old = rows.loc[mask].iloc[0]
                if str(old.config_id) != str(result['config_id']):
                    raise ValueError('Configuration mismatch; original data preserved.')
                if any(not np.isclose(old[k], result[k], rtol=0, atol=1e-8)
                       for k in ('val_metric', 'test_metric')):
                    print('WARNING: replay metrics differ; using replay row and its matching entropy. Original row is in backup.', flush=True)
            if extract:
                if trained is None:
                    raise ValueError('Training did not return a model.')
                device = next(trained.parameters()).device
                data = get_dataset(DATASET, ROOT / 'data', seed=seed)['data'].to(device)
                frames = collect_entropy(trained, data, DATASET, model, seed)
                if not frames:
                    raise ValueError('No entropy observations.')
                # Save row first; if interrupted before entropy is saved, replay again.
            rows = pd.concat([rows.loc[~mask], pd.DataFrame([result])], ignore_index=True)
            atomic_csv(rows, source)
            if extract:
                atomic_csv(pd.concat(frames, ignore_index=True), saved)
                del data, frames
            del trained
    if set(zip(rows.model, rows.seed)) != expected:
        raise ValueError('Incomplete performance results.')
    paths = [cache / f'{m}_{s}.csv.gz' for m in MODELS[1:] for s in range(5)]
    entropy = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    atomic_csv(entropy, output / 'entropy_nodes.csv.gz')
    summarize_results(rows, output)
    paired_tests(rows, output)
    summarize_entropy(entropy, output)
    entropy_correlations(entropy, output)
    make_plots(entropy, output / 'figures')
    print('Recovery completed: 40 evaluation rows and 15 entropy runs.', flush=True)


if __name__ == '__main__':
    main()
