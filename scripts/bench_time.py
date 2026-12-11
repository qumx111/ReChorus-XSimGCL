# -*- coding: UTF-8 -*-
"""Isolated per-epoch timing benchmark (one model at a time, no parallel jobs).

The main experiment logs were collected while several runs shared the CPU, so
their wall-clock numbers are only rough.  This script reruns a few epochs of
each model back-to-back on an otherwise idle machine and reports the median
per-epoch cost, which is the quantity worth comparing across models.

Example:
    python scripts/bench_time.py --datasets Grocery_and_Gourmet_Food MovieLens_1M_small \
        --epochs_grocery 3 --epochs_ml 10
"""

import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_ARGS = {
    'BPRMF': [],
    'LightGCN': ['--n_layers', '2'],
    'XSimGCL': ['--cl_rate', '0.05', '--eps', '0.1', '--tau', '0.2',
                '--layer_cl', '1', '--n_layers', '2'],
}
MODEL_L2 = {'BPRMF': '1e-6', 'LightGCN': '1e-8', 'XSimGCL': '1e-6'}
CL_RATE = {'Grocery_and_Gourmet_Food': '0.05', 'MovieLens_1M_small': '0.01'}


def bench_one(python, dataset, model, epochs, batch_size, seed=0):
    log_dir = os.path.join(ROOT, 'log', dataset, 'timing')
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, '{}.txt'.format(model))
    args = list(MODEL_ARGS[model])
    if model == 'XSimGCL' and dataset in CL_RATE:
        args = ['--cl_rate', CL_RATE[dataset]] + args[2:]
    cmd = [python, os.path.join(ROOT, 'src', 'main.py'),
           '--model_name', model, '--dataset', dataset,
           '--path', os.path.join(ROOT, 'data'),
           '--epoch', str(epochs), '--early_stop', str(epochs + 1),
           '--batch_size', str(batch_size), '--eval_batch_size', str(batch_size),
           '--num_workers', '0', '--lr', '0.001', '--l2', MODEL_L2[model],
           '--topk', '5,10,20', '--metric', 'HR,NDCG',
           '--random_seed', str(seed), '--gpu', '', '--save_final_results', '0',
           '--log_file', log_file] + args
    t0 = time.perf_counter()
    with open(log_file, 'w', encoding='utf-8') as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError('{} failed, see {}'.format(model, log_file))

    text = open(log_file, encoding='utf-8', errors='ignore').read()
    per_epoch = [float(x) for x in re.findall(r'loss=[\d.]+ \[([\d.]+) s\]', text)]
    # first epoch includes data loading / graph construction, drop it
    steady = per_epoch[1:] if len(per_epoch) > 1 else per_epoch
    med = statistics.median(steady) if steady else float('nan')
    return {'dataset': dataset, 'model': model, 'epochs': epochs,
            'wall_seconds': round(wall, 1), 'per_epoch': round(med, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--datasets', nargs='+',
                        default=['Grocery_and_Gourmet_Food', 'MovieLens_1M_small'])
    parser.add_argument('--epochs_grocery', type=int, default=3)
    parser.add_argument('--epochs_ml', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=4096)
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        epochs = args.epochs_grocery if dataset == 'Grocery_and_Gourmet_Food' else args.epochs_ml
        for model in ['BPRMF', 'LightGCN', 'XSimGCL']:
            row = bench_one(args.python, dataset, model, epochs, args.batch_size)
            rows.append(row)
            print(row, flush=True)

    out_dir = os.path.join(ROOT, 'results')
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, 'timing_isolated.csv')
    with open(out_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', out_file)


if __name__ == '__main__':
    main()
