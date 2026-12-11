# -*- coding: UTF-8 -*-
"""Prepare MovieLens-1M in the ReChorus Top-K file format.

Usage:
    python scripts/prepare_ml1m.py --zip /path/to/ml-1m.zip --out data/MovieLens_1M

Only ratings >= 4 are kept as positive implicit feedback, 5-core filtering is
applied, and a leave-one-out split is used: the latest interaction of each
user is used for testing, the second latest for validation, and the rest for
training.  99 unseen negative items are sampled for every dev/test instance.
"""

import argparse
import os
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd


def five_core_filter(df, min_count=5):
    while True:
        u_cnt = df.groupby('user_id').size()
        i_cnt = df.groupby('item_id').size()
        keep_u = set(u_cnt[u_cnt >= min_count].index)
        keep_i = set(i_cnt[i_cnt >= min_count].index)
        filtered = df[df.user_id.isin(keep_u) & df.item_id.isin(keep_i)].copy()
        if len(filtered) == len(df):
            return filtered
        df = filtered


def sample_negatives(df, all_items, clicked_set, seed, n_neg=99):
    rng = np.random.default_rng(seed)
    negs = []
    for uid in df.user_id:
        forbidden = clicked_set[uid]
        sampled = []
        while len(sampled) < n_neg:
            candidates = rng.choice(all_items, size=n_neg * 2, replace=True)
            for item in candidates:
                if item not in forbidden and item not in sampled:
                    sampled.append(int(item))
                    if len(sampled) == n_neg:
                        break
        negs.append(sampled)
    return negs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', required=True, help='Path to ml-1m.zip')
    parser.add_argument('--out', required=True, help='Output ReChorus dataset directory')
    parser.add_argument('--n_neg', type=int, default=99)
    parser.add_argument('--max_users', type=int, default=0,
                        help='If > 0, keep only the first N users (for a smaller CPU-friendly subset).')
    args = parser.parse_args()

    with zipfile.ZipFile(args.zip) as zf:
        if 'ml-1m/ratings.dat' not in zf.namelist():
            raise RuntimeError('ml-1m/ratings.dat not found in the zip archive')
        with zf.open('ml-1m/ratings.dat') as f:
            raw = pd.read_csv(f, sep='::', engine='python', header=None,
                              names=['user_id', 'item_id', 'rating', 'timestamp'],
                              encoding='latin-1')

    raw = raw[raw.rating >= 4].copy()
    if args.max_users > 0:
        selected_users = sorted(raw.user_id.unique())[:args.max_users]
        raw = raw[raw.user_id.isin(selected_users)].copy()
    raw = five_core_filter(raw)
    raw = raw.sort_values(['user_id', 'timestamp']).reset_index(drop=True)

    # Re-map ids to contiguous integers starting from 1.
    users = {u: i + 1 for i, u in enumerate(sorted(raw.user_id.unique()))}
    items = {i: j + 1 for j, i in enumerate(sorted(raw.item_id.unique()))}
    raw['user_id'] = raw.user_id.map(users)
    raw['item_id'] = raw.item_id.map(items)

    train_rows, dev_rows, test_rows = [], [], []
    for uid, group in raw.groupby('user_id', sort=True):
        records = group[['user_id', 'item_id', 'timestamp']].values.tolist()
        if len(records) < 3:
            train_rows.extend(records)
        else:
            train_rows.extend(records[:-2])
            dev_rows.append(records[-2])
            test_rows.append(records[-1])

    train = pd.DataFrame(train_rows, columns=['user_id', 'item_id', 'time'])
    dev = pd.DataFrame(dev_rows, columns=['user_id', 'item_id', 'time'])
    test = pd.DataFrame(test_rows, columns=['user_id', 'item_id', 'time'])

    clicked_set = defaultdict(set)
    for df in (train, dev, test):
        for uid, iid in zip(df.user_id, df.item_id):
            clicked_set[int(uid)].add(int(iid))
    all_items = np.array(sorted(train.item_id.unique()))

    dev['neg_items'] = sample_negatives(dev, all_items, clicked_set, seed=1, n_neg=args.n_neg)
    test['neg_items'] = sample_negatives(test, all_items, clicked_set, seed=2, n_neg=args.n_neg)

    os.makedirs(args.out, exist_ok=True)
    train.to_csv(os.path.join(args.out, 'train.csv'), sep='\t', index=False)
    dev.to_csv(os.path.join(args.out, 'dev.csv'), sep='\t', index=False)
    test.to_csv(os.path.join(args.out, 'test.csv'), sep='\t', index=False)

    print('MovieLens-1M prepared:')
    print('  users/items/interactions:', raw.user_id.nunique(), raw.item_id.nunique(), len(raw))
    print('  train/dev/test:', len(train), len(dev), len(test))
    print('  output:', args.out)


if __name__ == '__main__':
    main()
