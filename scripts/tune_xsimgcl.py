# -*- coding: UTF-8 -*-
"""Small grid search for XSimGCL on one dataset (development use)."""

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(python, dataset, epochs, batch_size, cl_rate, eps, layer_cl, include_initial):
    tag = 'cl{}_eps{}_l{}_init{}'.format(cl_rate, eps, layer_cl, include_initial)
    log_file = os.path.join(ROOT, 'log', dataset, 'XSimGCL', 'tune_' + tag + '.txt')
    model_path = os.path.join(ROOT, 'model', dataset, 'XSimGCL', 'tune_' + tag + '.pt')
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    cmd = [python, os.path.join(ROOT, 'src', 'main.py'),
           '--model_name', 'XSimGCL', '--dataset', dataset,
           '--path', os.path.join(ROOT, 'data'),
           '--epoch', str(epochs), '--early_stop', '0',
           '--batch_size', str(batch_size), '--eval_batch_size', str(batch_size),
           '--num_workers', '0', '--lr', '0.001', '--l2', '1e-6',
           '--topk', '5,10', '--metric', 'HR,NDCG', '--gpu', '',
           '--save_final_results', '0', '--log_file', log_file, '--model_path', model_path,
           '--cl_rate', str(cl_rate), '--eps', str(eps), '--tau', '0.2',
           '--layer_cl', str(layer_cl), '--n_layers', '2',
           '--include_initial', str(include_initial)]
    with open(log_file, 'w', encoding='utf-8') as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        return None
    text = open(log_file, encoding='utf-8', errors='ignore').read()
    match = re.findall(r'Best Iter\(dev\)=\s*\d+\s*dev=\(([^)]*)\)', text)
    return match[-1] if match else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--dataset', default='Grocery_and_Gourmet_Food')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch_size', type=int, default=4096)
    args = parser.parse_args()

    configs = [
        (0.01, 0.05, 1, 0),
        (0.01, 0.10, 1, 0),
        (0.02, 0.05, 1, 0),
        (0.02, 0.10, 1, 0),
        (0.05, 0.05, 1, 0),
        (0.05, 0.10, 1, 0),
        (0.02, 0.05, 1, 1),
        (0.05, 0.05, 1, 1),
    ]
    for cl_rate, eps, layer_cl, init in configs:
        result = run(args.python, args.dataset, args.epochs, args.batch_size,
                     cl_rate, eps, layer_cl, init)
        print('cl={} eps={} l*={} init={} -> {}'.format(cl_rate, eps, layer_cl, init, result), flush=True)


if __name__ == '__main__':
    main()
