# -*- coding: UTF-8 -*-
"""Generate result tables and bar charts from experiment CSV files."""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10', 'HR@20', 'NDCG@20']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', required=True)
    args = parser.parse_args()

    frames = []
    for dataset in args.datasets:
        path = os.path.join(ROOT, 'results', 'results_{}.csv'.format(dataset))
        df = pd.read_csv(path)
        df['dataset'] = dataset
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    table_lines = ['| 数据集 | 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |',
                   '|---|---|---:|---:|---:|---:|']
    for _, row in all_df.iterrows():
        table_lines.append('| {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |'.format(
            row['dataset'], row['model'], row['HR@5'], row['NDCG@5'], row['HR@10'], row['NDCG@10']))
    table_path = os.path.join(ROOT, 'results', 'summary_table.md')
    with open(table_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(table_lines))
    print('Saved', table_path)

    fig_dir = os.path.join(ROOT, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    for dataset in args.datasets:
        df = all_df[all_df.dataset == dataset]
        for metric in ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10']:
            plt.figure(figsize=(6, 4))
            plt.bar(df['model'], df[metric], color=['#888888', '#4C78A8', '#E45756'][:len(df)])
            plt.title('{} - {}'.format(dataset, metric))
            plt.ylabel(metric)
            plt.tight_layout()
            out = os.path.join(fig_dir, '{}_{}.png'.format(dataset, metric.replace('@', '_')))
            plt.savefig(out, dpi=160)
            plt.close()
            print('Saved', out)


if __name__ == '__main__':
    main()
