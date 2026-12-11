# -*- coding: UTF-8 -*-
"""Ablation study for XSimGCL on a single dataset.

Variants
    full        : cl_rate=0.05, eps=0.1, layer_cl=1, no initial layer (paper default)
    no_cl       : drops the InfoNCE term (cl_rate=0), degenerates to LightGCN
    layer_cl_2  : contrastive view taken from the last layer instead of layer 1
    with_init   : averages the initial embeddings too, matching ReChorus LightGCN

Example:
    python scripts/run_ablation.py --dataset Grocery_and_Gourmet_Food \
        --epochs 30 --batch_size 4096 --seed 0
"""

import argparse
import csv
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_ARGS = ['--n_layers', '2', '--eps', '0.1', '--tau', '0.2', '--layer_cl', '1']

VARIANTS = {
    'full': ['--cl_rate', '0.05'],
    'no_cl': ['--cl_rate', '0'],
    'layer_cl_2': ['--cl_rate', '0.05', '--layer_cl', '2'],
    'with_init': ['--cl_rate', '0.05', '--include_initial', '1'],
}


def run_variant(python, dataset, variant, epochs, batch_size, seed):
    log_dir = os.path.join(ROOT, 'log', dataset, 'XSimGCL_ablation')
    model_dir = os.path.join(ROOT, 'model', dataset, 'XSimGCL_ablation')
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    log_file = os.path.join(log_dir, '{}_seed{}.txt'.format(variant, seed))
    model_path = os.path.join(model_dir, '{}_seed{}.pt'.format(variant, seed))

    cmd = [python, os.path.join(ROOT, 'src', 'main.py'),
           '--model_name', 'XSimGCL', '--dataset', dataset,
           '--path', os.path.join(ROOT, 'data'),
           '--epoch', str(epochs), '--early_stop', '10',
           '--batch_size', str(batch_size), '--eval_batch_size', str(batch_size),
           '--num_workers', '0', '--lr', '0.001', '--l2', '1e-6',
           '--topk', '5,10,20', '--metric', 'HR,NDCG',
           '--random_seed', str(seed), '--gpu', '', '--save_final_results', '0',
           '--log_file', log_file, '--model_path', model_path]
    cmd += BASE_ARGS + VARIANTS[variant]

    print('Running:', ' '.join(cmd), flush=True)
    with open(log_file, 'w', encoding='utf-8') as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError('{} failed, see {}'.format(variant, log_file))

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
    parser.add_argument('--variants', default='full,no_cl,layer_cl_2,with_init')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    rows = []
    for variant in args.variants.split(','):
        metrics = run_variant(args.python, args.dataset, variant,
                              args.epochs, args.batch_size, args.seed)
        rows.append({'dataset': args.dataset, 'variant': variant,
                     'seed': args.seed, **metrics})
        print(variant, metrics, flush=True)

    out_file = os.path.join(ROOT, 'results', 'ablation_{}.csv'.format(args.dataset))
    with open(out_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', out_file)


if __name__ == '__main__':
    main()
