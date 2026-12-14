"""Resume full Coauthor experiments, including interrupted tuning."""
import argparse
from datetime import datetime
import shutil
import numpy as np
import pandas as pd
from src.utils import ROOT, load_json, get_default_config, config_id, family, CONFIG_DIR, RESULT_COLUMNS
from src.tune import run_search, sample_configs
from src.train import run
from src.data import get_dataset
from scripts.run_extension import (collect_entropy, summarize_results, paired_tests,
                                   summarize_entropy, entropy_correlations, make_plots)

MODELS = ['gcn', 'gat', 'gatv2', 'constgat']


def atomic_csv(df, path):
    tmp = path.with_name(path.name + '.tmp')
    df.to_csv(tmp, index=False, compression='gzip' if path.suffix == '.gz' else None)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['coauthor_cs', 'coauthor_physics'])
    DATASET = parser.parse_args().dataset
    output = ROOT / 'extension_results' / DATASET
    source = output / 'results.csv'
    output.mkdir(parents=True, exist_ok=True)
    backup = ROOT.parent / 'GAT_recovery_backups' / (DATASET + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(output, backup)
    print(f'Backup: {backup}', flush=True)
    rows = pd.read_csv(source, dtype={'config_id': str}) if source.exists() else pd.DataFrame(columns=RESULT_COLUMNS)
    expected = {(m, s) for m in MODELS for s in range(10)}
    if (rows.duplicated(['model', 'seed']).any() or
        not set(rows.dataset) <= {DATASET} or
        not set(zip(rows.model, rows.seed)) <= expected or
        rows[['config_id', 'val_metric', 'test_metric', 'train_time_s']].isna().any().any()):
        raise ValueError('Unexpected existing results; inspect backup before recovery.')
    configs_dir = output / 'configs'
    configs_dir.mkdir(exist_ok=True)
    cache = output / 'recovery_entropy'
    cache.mkdir(exist_ok=True)
    for model in MODELS:
        path = configs_dir / f'best_{DATASET}_{model}.json'
        base = get_default_config(DATASET, model)
        if path.exists():
            best = dict(base, **load_json(path))
            print(f'Reusing {path.name}', flush=True)
        else:
            if (rows.model == model).any():
                raise ValueError(f'{model}: evaluation rows exist but best config is missing.')
            # The original run_search resumes using (config_id, seed).
            # Reject damaged or incompatible tuning data before calling it.
            tune = output / f'tuning_{DATASET}_{model}.csv'
            space = load_json(CONFIG_DIR / 'search_space.json')[family(model)]
            candidates = {config_id(DATASET, model, dict(base, **hp)) for hp in sample_configs(space, 20)}
            if tune.exists():
                t = pd.read_csv(tune, dtype={'config_id': str})
                if (t.isna().any().any() or t.duplicated(['config_id', 'seed']).any() or
                    not set(t.config_id) <= candidates or not set(t.seed) <= {0, 1, 2}):
                    raise ValueError(f'Invalid or incompatible tuning CSV: {tune}')
                print(f'Resuming {model} tuning: {len(t)}/{len(candidates)*3} saved trials', flush=True)
            best = run_search(dataset=DATASET, model=model, n_configs=20, seeds=[0,1,2],
                              final_seeds=[], root=ROOT / 'data', results_dir=output,
                              configs_dir=configs_dir)
        cid = config_id(DATASET, model, best)
        existing = rows.loc[rows.model == model, 'config_id']
        if not existing.empty and not (existing.astype(str) == cid).all():
            raise ValueError(f'{model}: saved evaluation configuration mismatch.')
        for seed in range(10):
            mask = (rows.model == model) & (rows.seed == seed)
            exists = bool(mask.any())
            extract = model != 'gcn' and seed < 5
            saved = cache / f'{model}_{seed}.csv.gz'
            if exists and (not extract or saved.exists()):
                continue
            print(f'Recovering {model}, seed {seed}, entropy={extract}', flush=True)
            cfg = dict(best, dataset=DATASET, model=model, seed=seed,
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
