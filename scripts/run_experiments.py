# -*- coding: UTF-8 -*-
"""Run ReChorus baselines and XSimGCL, then collect final test metrics.

XSimGCL's contrastive weight lambda is chosen per dataset by default
(0.05 on sparse Amazon Grocery, 0.01 on the dense MovieLens subset),
so the two commands below reproduce the tables in the report as-is.

Example:
    python scripts/run_experiments.py --dataset Grocery_and_Gourmet_Food \
        --models BPRMF,LightGCN,XSimGCL --epochs 30 --batch_size 4096 --seeds 0,1,2

    python scripts/run_experiments.py --dataset MovieLens_1M_small \
        --models BPRMF,LightGCN,XSimGCL --epochs 20 --batch_size 4096 --seeds 0,1,2,3,4
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_ARGS = {
    'LightGCN': ['--n_layers', '2'],
    'BPRMF': [],
    'NeuMF': ['--layers', '[64]'],
}

# XSimGCL 的对比权重 lambda 与数据稠密度强相关（见报告第五节诊断实验）：
# 稀疏大图（Amazon Grocery，人均约 8 条交互）用 0.05 效果最好；
# 小规模稠密图（MovieLens 1000 用户子集，人均约 86 条）必须降到 0.01，
# 否则 InfoNCE 项压过 BPR 主损失，HR@5 会崩到 0.15 以下。
# 这里把结论固化为默认值，保证 README 给出的命令能直接复现报告中的表格；
# 需要用其他取值时可用 --cl_rate 显式覆盖。
XSIMGCL_CL_RATE = {
    'Grocery_and_Gourmet_Food': '0.05',
    'MovieLens_1M_small': '0.01',
    'MovieLens_1M': '0.01',
}
DEFAULT_CL_RATE = '0.05'

# eps / tau / l* / 层数对所有数据集取同一组值（论文与官方实现默认）。
XSIMGCL_BASE_ARGS = ['--eps', '0.1', '--tau', '0.2', '--layer_cl', '1', '--n_layers', '2']


def model_args(model, dataset, cl_rate=None):
    """Model-specific CLI args; XSimGCL's lambda is resolved per dataset."""
    if model == 'XSimGCL':
        rate = cl_rate or XSIMGCL_CL_RATE.get(dataset, DEFAULT_CL_RATE)
        return ['--cl_rate', rate] + list(XSIMGCL_BASE_ARGS)
    return list(MODEL_ARGS.get(model, []))

# Regularization recommended by ReChorus demo scripts / official XSimGCL code.
MODEL_L2 = {
    'XSimGCL': '1e-6',
    'LightGCN': '1e-8',
    'BPRMF': '1e-6',
    'NeuMF': '1e-7',
}


def run_one(python, dataset, model, epochs, batch_size, seed, extra_args, cl_rate=None):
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
           '--log_file', log_file, '--model_path', model_path] \
        + model_args(model, dataset, cl_rate) + extra_args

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
    parser.add_argument('--cl_rate', default=None,
                        help='XSimGCL contrastive weight lambda; '
                             'defaults to a per-dataset value (see XSIMGCL_CL_RATE).')
    parser.add_argument('--extra_args', default='')
    args = parser.parse_args()

    seeds = [int(x) for x in args.seeds.split(',')]
    models = args.models.split(',')
    extra = args.extra_args.split() if args.extra_args else []
    rows = []
    for seed in seeds:
        for model in models:
            log_file = run_one(args.python, args.dataset, model, args.epochs,
                               args.batch_size, seed, extra, args.cl_rate)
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

    # 结果 CSV 只存指标，这里额外落一份运行配置，便于日后核对/复现。
    cfg_file = os.path.join(ROOT, 'results', 'run_config_{}.json'.format(args.dataset))
    config = {
        'dataset': args.dataset,
        'models': models,
        'seeds': seeds,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': '0.001',
        'l2': {m: MODEL_L2.get(m, '1e-6') for m in models},
        'xsimgcl': {m: model_args(m, args.dataset, args.cl_rate) for m in models if m == 'XSimGCL'},
        'extra_args': extra,
    }
    with open(cfg_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print('Saved:', cfg_file)


if __name__ == '__main__':
    main()
