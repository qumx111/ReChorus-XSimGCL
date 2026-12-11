# -*- coding: UTF-8 -*-
"""Run ReChorus baselines and XSimGCL, then collect final test metrics.

Example:
    python scripts/run_experiments.py --dataset Grocery_and_Gourmet_Food \
        --models BPRMF,LightGCN,XSimGCL --epochs 30 --batch_size 4096
"""

import argparse
import csv
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_ARGS = {
    'XSimGCL': ['--cl_rate', '0.05', '--eps', '0.1', '--tau', '0.2',
                '--layer_cl', '1', '--n_layers', '2'],
    'LightGCN': ['--n_layers', '2'],
    'BPRMF': [],
    'NeuMF': ['--layers', '[64]'],
}

# Regularization recommended by ReChorus demo scripts / official XSimGCL code.
MODEL_L2 = {
    'XSimGCL': '1e-6',
    'LightGCN': '1e-8',
    'BPRMF': '1e-6',
    'NeuMF': '1e-7',
}


def run_one(python, dataset, model, epochs, batch_size, seed, extra_args):
    log_dir = os.path.join(ROOT, 'log', dataset, model)
    model_dir = os.path.join(ROOT, 'model', dataset, model)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    tag = 'seed{}'.format(seed)
    log_file = os.path.join(log_dir, tag + '.txt')
    model_path = os.path.join(model_dir, tag + '.pt')

    cmd = [python, os.path.join(ROOT, 'src', 'main.py'),
           '--model_name', model, '--dataset', dataset,
           '--path', os.path.join(ROOT, 'data'),
           '--epoch', str(epochs), '--early_stop', '10',
           '--batch_size', str(batch_size), '--eval_batch_size', str(batch_size),
           '--num_workers', '0', '--lr', '0.001', '--l2', MODEL_L2.get(model, '1e-6'),
           '--topk', '5,10,20', '--metric', 'HR,NDCG',
           '--random_seed', str(seed), '--gpu', '', '--save_final_results', '0',
           '--log_file', log_file, '--model_path', model_path] + MODEL_ARGS.get(model, []) + extra_args

    print('Running:', ' '.join(cmd), flush=True)
    with open(log_file, 'w', encoding='utf-8') as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError('{} failed, see {}'.format(model, log_file))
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
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--models', default='BPRMF,LightGCN,XSimGCL')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=4096)
    parser.add_argument('--seeds', default='0')
    parser.add_argument('--extra_args', default='')
    args = parser.parse_args()

    rows = []
    for seed in [int(x) for x in args.seeds.split(',')]:
        for model in args.models.split(','):
            log_file = run_one(args.python, args.dataset, model, args.epochs,
                               args.batch_size, seed, args.extra_args.split() if args.extra_args else [])
            metrics = parse_result(log_file)
            rows.append({'dataset': args.dataset, 'model': model, 'seed': seed, **metrics})
            print(model, 'seed', seed, metrics, flush=True)

    out_file = os.path.join(ROOT, 'results', 'results_{}.csv'.format(args.dataset))
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    merged = {}
    if os.path.exists(out_file):
        with open(out_file, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                merged[(row['dataset'], row['model'], row['seed'])] = row
    for row in rows:
        key = (row['dataset'], row['model'], str(row['seed']))
        merged[key] = row
    with open(out_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(merged.values())
    print('Saved:', out_file)


if __name__ == '__main__':
    main()
