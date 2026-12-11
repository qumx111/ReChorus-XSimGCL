# -*- coding: UTF-8 -*-
"""Supplementary diagnostics: how lambda and the layer-averaging scheme interact.

The main comparison uses the official setting (lambda tuned per dataset, layer
average WITHOUT the initial layer).  On small dense graphs that setting can
underperform the backbone, so this script re-runs XSimGCL under a couple of
controlled variations and writes them to results/diagnostics_<dataset>.csv,
which is what Table 5 of the report is built from.

Example (reproduces Table 5, 3 seeds each):
    python scripts/run_diagnostics.py --dataset MovieLens_1M_small \
        --epochs 20 --batch_size 4096 --seeds 0,1,2
"""

import argparse
import csv
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# label -> (cl_rate, include_initial)
CONFIGS = {
    'cl0.01_init0': ('0.01', '0'),
    'cl0.01_init1': ('0.01', '1'),
    'cl0.05_init1': ('0.05', '1'),
}

BASE_ARGS = ['--eps', '0.1', '--tau', '0.2', '--layer_cl', '1', '--n_layers', '2']


def run_one(python, dataset, label, cl_rate, include_initial, epochs, batch_size, seed):
    log_dir = os.path.join(ROOT, 'log', dataset, 'XSimGCL_diag')
    model_dir = os.path.join(ROOT, 'model', dataset, 'XSimGCL_diag')
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    log_file = os.path.join(log_dir, '{}_{}.txt'.format(label, seed))
    model_path = os.path.join(model_dir, '{}_{}.pt'.format(label, seed))

    cmd = [python, os.path.join(ROOT, 'src', 'main.py'),
           '--model_name', 'XSimGCL', '--dataset', dataset,
           '--path', os.path.join(ROOT, 'data'),
           '--epoch', str(epochs), '--early_stop', '10',
           '--batch_size', str(batch_size), '--eval_batch_size', str(batch_size),
           '--num_workers', '0', '--lr', '0.001', '--l2', '1e-6',
           '--topk', '5,10,20', '--metric', 'HR,NDCG',
           '--random_seed', str(seed), '--gpu', '', '--save_final_results', '0',
           '--log_file', log_file, '--model_path', model_path,
           '--cl_rate', cl_rate, '--include_initial', include_initial] + BASE_ARGS

    print('Running:', ' '.join(cmd), flush=True)
    with open(log_file, 'w', encoding='utf-8') as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError('{} failed, see {}'.format(label, log_file))
    return log_file


def parse_result(log_file):
    pattern = re.compile(r'Test After Training: \(([^)]*)\)')
    results = []
    with open(log_file, encoding='utf-8', errors='ignore') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                results = [part.strip() for part in match.group(1).split(',')]
    out = {}
    for item in results:
        if ':' in item:
            key, value = item.split(':', 1)
            try:
                out[key.strip()] = float(value.strip())
            except ValueError:
                pass
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--dataset', default='MovieLens_1M_small')
    parser.add_argument('--configs', default=','.join(CONFIGS))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=4096)
    parser.add_argument('--seeds', default='0,1,2')
    args = parser.parse_args()

    rows = []
    for seed in [int(x) for x in args.seeds.split(',')]:
        for label in args.configs.split(','):
            if label not in CONFIGS:
                raise KeyError('unknown config {}'.format(label))
            cl_rate, include_initial = CONFIGS[label]
            log_file = run_one(args.python, args.dataset, label, cl_rate,
                               include_initial, args.epochs, args.batch_size, seed)
            metrics = parse_result(log_file)
            row = {'dataset': args.dataset, 'variant': label, 'cl_rate': cl_rate,
                   'include_initial': include_initial, 'seed': seed}
            row.update(metrics)
            rows.append(row)
            print(label, 'seed', seed, metrics, flush=True)

    out_file = os.path.join(ROOT, 'results', 'diagnostics_{}.csv'.format(args.dataset))
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', out_file)

    # quick on-screen summary (mean over seeds)
    print('\nmean over seeds')
    for label in args.configs.split(','):
        sub = [r for r in rows if r['variant'] == label]
        hr5 = sum(r['HR@5'] for r in sub) / len(sub)
        print('  {:<14s} HR@5={:.4f}  seeds={}'.format(label, hr5, len(sub)))


if __name__ == '__main__':
    main()
