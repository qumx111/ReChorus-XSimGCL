# -*- coding: UTF-8 -*-
"""Aggregate experiment CSVs (multi-seed) into tables and bar charts.

Outputs
    results/summary_table.md      mean +/- std over seeds for every model
    results/ablation_table.md     ablation variants (if ablation CSV exists)
    results/diagnostics_table.md  lambda x layer-averaging diagnostics (optional)
    figures/<dataset>_<metric>.png
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10', 'HR@20', 'NDCG@20']
DISPLAY_NAME = {
    'Grocery_and_Gourmet_Food': 'Amazon Grocery',
    'MovieLens_1M_small': 'MovieLens-1M (1k users)',
}
MODEL_ORDER = ['BPRMF', 'LightGCN', 'XSimGCL']
COLORS = ['#9E9E9E', '#4C78A8', '#E45756', '#72B7B2']
VARIANT_NAME = {
    'full': 'XSimGCL (full)',
    'no_cl': 'w/o contrastive loss',
    'layer_cl_2': 'contrastive view = last layer',
    'with_init': 'average initial layer (LightGCN-style)',
}


def agg(df, keys):
    grouped = df.groupby(keys, sort=False)[METRICS].agg(['mean', 'std']).reset_index()
    return grouped


def fmt(mean, std):
    if pd.isna(std):
        return '{:.4f}'.format(mean)
    return '{:.4f} ± {:.4f}'.format(mean, std)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--ablation_dataset', default='')
    parser.add_argument('--diagnostics_dataset', default='')
    args = parser.parse_args()

    frames = []
    for dataset in args.datasets:
        path = os.path.join(ROOT, 'results', 'results_{}.csv'.format(dataset))
        df = pd.read_csv(path)
        df['dataset'] = dataset
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    # ---- main table (mean +/- std) ----
    lines = ['| 数据集 | 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | 种子数 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for dataset in args.datasets:
        sub = all_df[all_df.dataset == dataset]
        for model in MODEL_ORDER:
            rows = sub[sub.model == model]
            if rows.empty:
                continue
            best = rows[METRICS].mean().max()
            cells = []
            for metric in ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10']:
                mean = rows[metric].mean()
                std = rows[metric].std(ddof=1) if len(rows) > 1 else float('nan')
                text = fmt(mean, std)
                cells.append('**{}**'.format(text) if mean == best and metric in ('HR@5',) else text)
            lines.append('| {} | {} | {} | {} | {} | {} | {} |'.format(
                DISPLAY_NAME.get(dataset, dataset), model,
                cells[0], cells[1], cells[2], cells[3], len(rows)))
    table_path = os.path.join(ROOT, 'results', 'summary_table.md')
    with open(table_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('Saved', table_path)

    # ---- ablation table ----
    if args.ablation_dataset:
        ab_path = os.path.join(ROOT, 'results', 'ablation_{}.csv'.format(args.ablation_dataset))
        if os.path.exists(ab_path):
            ab = pd.read_csv(ab_path)
            ab_lines = ['| 变体 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |',
                        '|---|---:|---:|---:|---:|']
            for variant, rows in ab.groupby('variant', sort=False):
                cells = []
                for metric in ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10']:
                    mean = rows[metric].mean()
                    std = rows[metric].std(ddof=1) if len(rows) > 1 else float('nan')
                    cells.append(fmt(mean, std))
                ab_lines.append('| {} | {} | {} | {} | {} |'.format(
                    VARIANT_NAME.get(variant, variant), cells[0], cells[1], cells[2], cells[3]))
            out = os.path.join(ROOT, 'results', 'ablation_table.md')
            with open(out, 'w', encoding='utf-8') as f:
                f.write('\n'.join(ab_lines) + '\n')
            print('Saved', out)
        else:
            print('No ablation file at', ab_path)

    # ---- diagnostics table (lambda x layer averaging) ----
    if args.diagnostics_dataset:
        dg_path = os.path.join(ROOT, 'results', 'diagnostics_{}.csv'.format(args.diagnostics_dataset))
        if os.path.exists(dg_path):
            dg = pd.read_csv(dg_path)
            dg_lines = ['| 配置 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | 种子数 |',
                        '|---|---:|---:|---:|---:|---:|']
            for variant, rows in dg.groupby('variant', sort=False):
                cells = []
                for metric in ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10']:
                    mean = rows[metric].mean()
                    std = rows[metric].std(ddof=1) if len(rows) > 1 else float('nan')
                    cells.append(fmt(mean, std))
                dg_lines.append('| {} | {} | {} | {} | {} | {} |'.format(
                    variant, cells[0], cells[1], cells[2], cells[3], len(rows)))
            out = os.path.join(ROOT, 'results', 'diagnostics_table.md')
            with open(out, 'w', encoding='utf-8') as f:
                f.write('\n'.join(dg_lines) + '\n')
            print('Saved', out)
        else:
            print('No diagnostics file at', dg_path)

    # ---- bar charts with error bars ----
    fig_dir = os.path.join(ROOT, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    for dataset in args.datasets:
        sub = all_df[all_df.dataset == dataset]
        for metric in ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10']:
            means, stds, labels = [], [], []
            for model in MODEL_ORDER:
                rows = sub[sub.model == model]
                if rows.empty:
                    continue
                means.append(rows[metric].mean())
                stds.append(rows[metric].std(ddof=1) if len(rows) > 1 else 0.0)
                labels.append(model)
            fig, ax = plt.subplots(figsize=(6, 4))
            bars = ax.bar(labels, means, yerr=stds, capsize=4,
                          color=COLORS[:len(labels)], width=0.55)
            ax.set_title('{}: {}'.format(DISPLAY_NAME.get(dataset, dataset), metric))
            ax.set_ylabel(metric)
            lo = min(m - s for m, s in zip(means, stds))
            hi = max(m + s for m, s in zip(means, stds))
            ax.set_ylim(max(0, lo - 0.05), hi + 0.05)
            for bar, m in zip(bars, means):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        '{:.4f}'.format(m), ha='center', va='bottom', fontsize=9)
            ax.grid(axis='y', linestyle=':', alpha=0.4)
            fig.tight_layout()
            out = os.path.join(fig_dir, '{}_{}.png'.format(dataset, metric.replace('@', '_')))
            fig.savefig(out, dpi=160)
            plt.close(fig)
            print('Saved', out)

    # ---- ablation chart ----
    if args.ablation_dataset:
        ab_path = os.path.join(ROOT, 'results', 'ablation_{}.csv'.format(args.ablation_dataset))
        if os.path.exists(ab_path):
            ab = pd.read_csv(ab_path)
            for metric in ['HR@5', 'NDCG@5']:
                labels = [VARIANT_NAME.get(v, v) for v in ab['variant']]
                fig, ax = plt.subplots(figsize=(7, 4))
                bars = ax.bar(range(len(labels)), ab[metric].values,
                              color=COLORS[:len(labels)], width=0.55)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=12, ha='right', fontsize=8)
                ax.set_title('Ablation on {}: {}'.format(
                    DISPLAY_NAME.get(args.ablation_dataset, args.ablation_dataset), metric))
                ax.set_ylabel(metric)
                for bar, m in zip(bars, ab[metric].values):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                            '{:.4f}'.format(m), ha='center', va='bottom', fontsize=9)
                ax.grid(axis='y', linestyle=':', alpha=0.4)
                fig.tight_layout()
                out = os.path.join(fig_dir, 'ablation_{}_{}.png'.format(
                    args.ablation_dataset, metric.replace('@', '_')))
                fig.savefig(out, dpi=160)
                plt.close(fig)
                print('Saved', out)


if __name__ == '__main__':
    main()
