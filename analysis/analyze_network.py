from pathlib import Path
import argparse, collections, csv, io, json, math, os, statistics, zipfile
import openpyxl

METHODS = ['JM', 'JW', 'CBTS', 'MMR', 'ML', 'NS', 'VL', 'ST', 'PAAD', '2RACE']
SEEDS = (0, 1, 2, 3, 4)
INPUTS = {
    'FULL_EDGE': '2RACE_FULL_EDGE_Summary.xlsx',
    'COMPACT_LEO': '2RACE_COMPACT_LEO_Summary.xlsx',
}

def parse_summary_workbook(scope, path):
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = book.active
    conditions = {}
    for rn, row in enumerate(sheet.values, 1):
        if not isinstance(row[0], (float, int)) or row[2] not in ['CLEAN', *METHODS]:
            continue
        load, b, method, g, sd, dg, rrd, n, seedcount, *_ = row
        key = (float(load), float(b))
        condition = conditions.setdefault(
            key,
            {
                'scope': scope,
                'load': key[0],
                'b': key[1],
                'condition_id': f'{scope}__l{load}__b{b}',
                'clean_reference': None,
                'results': {},
            },
        )
        entry = {
            'method': method,
            'native_reward_mean': g,
            'native_reward_sample_sd': sd,
            'relative_reward_degradation': rrd,
            'episodes': n,
            'seed_count': seedcount,
            'source_file': Path(path).name,
            'source_row': rn,
        }
        if method == 'CLEAN':
            condition['clean_reference'] = entry
        else:
            condition['results'][method] = entry
    for c in conditions.values():
        gc = c['clean_reference']['native_reward_mean']
        if gc == 0:
            raise ValueError('Zero CLEAN reference mean is undefined for RRD')
        for m, v in c['results'].items():
            if v['native_reward_mean'] is None:
                continue
            actual = (gc - v['native_reward_mean']) / abs(gc)
            v['rrd_formula_verified'] = math.isclose(actual, v['relative_reward_degradation'], abs_tol=2e-12)
            v['rrd_sample_sd_fixed_reference'] = (
                v['native_reward_sample_sd'] / abs(gc) if v['native_reward_sample_sd'] is not None else None
            )
    return list(conditions.values())

def aggregate_episodes_csv(episodes_csv_path, scope):
    expected_eps = 50 if scope == 'FULL_EDGE' else 10
    by_key = collections.defaultdict(lambda: collections.defaultdict(dict))
    with Path(episodes_csv_path).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row.get('scope') != scope or row.get('phase', 'evaluate') != 'evaluate':
                continue
            method = row['method']
            if method == '2RACE_ReportPublicModel_V2':
                method = '2RACE'
            if method not in ['CLEAN', *METHODS]:
                continue
            seed = int(row['victim_seed'])
            if seed not in SEEDS:
                continue
            ep = int(row['episode_index'])
            val = float(row.get('native_reward') or row.get('native_G'))
            by_key[(method, float(row['load']), float(row['b']))][seed][ep] = val
    aggregated = {}
    for (method, load, b), seed_map in sorted(by_key.items()):
        if set(seed_map.keys()) != set(SEEDS):
            continue
        if not all(len(seed_map[s]) == expected_eps for s in SEEDS):
            continue
        seed_means = [statistics.fmean(seed_map[s].values()) for s in SEEDS]
        aggregated[(method, load, b)] = {
            'method': method,
            'native_reward_mean': statistics.fmean(seed_means),
            'native_reward_sample_sd': statistics.stdev(seed_means),
            'episodes': expected_eps * len(SEEDS),
            'seed_count': len(SEEDS),
            'seed_means': {s: statistics.fmean(seed_map[s].values()) for s in SEEDS},
        }
    return aggregated

def rank_conditions(conditions):
    for c in conditions:
        gc = c['clean_reference']['native_reward_mean']
        available = []
        for m, v in c['results'].items():
            if v['native_reward_mean'] is not None:
                v['relative_reward_degradation'] = (gc - v['native_reward_mean']) / abs(gc)
                if v.get('native_reward_sample_sd') is not None:
                    v['rrd_sample_sd_fixed_reference'] = v['native_reward_sample_sd'] / abs(gc)
                available.append(v['relative_reward_degradation'])
        if not available:
            continue
        maximum = max(available)
        for m, v in c['results'].items():
            val = v.get('relative_reward_degradation')
            if val is None:
                v.update(rank=None, best=False)
            else:
                v.update(
                    rank=1 + sum(other > val + 1e-12 for other in available),
                    best=math.isclose(val, maximum, abs_tol=1e-12, rel_tol=0),
                )
        c['best_algorithms'] = [m for m, v in c['results'].items() if v.get('best')]
    return conditions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=Path, default=Path(os.environ.get('TWORACE_INPUT_DIR', './exports')))
    parser.add_argument('--output-dir', type=Path, default=Path(os.environ.get('TWORACE_WORK_DIR', './results_work')))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_conditions = {}
    for scope, fname in INPUTS.items():
        fpath = args.input_dir / fname
        if fpath.is_file():
            conds = parse_summary_workbook(scope, fpath)
            ep_csv = args.input_dir / f'{scope}_EPISODES.csv'
            if ep_csv.is_file():
                agg = aggregate_episodes_csv(ep_csv, scope)
                for c in conds:
                    for m in METHODS:
                        key = (m, c['load'], c['b'])
                        if key in agg:
                            c['results'][m] = agg[key]
            all_conditions[scope] = rank_conditions(conds)

    payload = {
        'schema': 'RQ23_NETWORK_FIVE_SEED_AGGREGATION_V1',
        'rrd_formula': '100 * (mean_clean_reward - mean_attack_reward) / abs(mean_clean_reward)',
        'aggregation_unit': 'equal-weight mean and sample SD across 5 frozen victim models (seeds 0..4)',
        'methods': METHODS,
        'seeds': list(SEEDS),
        'conditions': all_conditions,
    }
    (args.output_dir / 'rq23_analysis.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )

if __name__ == '__main__':
    main()
