# XSimGCL 在 ReChorus 上的复现与对比实验

本仓库基于清华大学 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架，复现了 TKDE 2023 论文 **XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation**（arXiv:2209.02544）。在完成模型实现的基础上，使用框架内两个数据集（Amazon Grocery、MovieLens-1M）与同类别基线模型（BPRMF、LightGCN）进行了统一设定下的对比实验。

## 1. 环境依赖

- Python 3.10+（本次实验使用 Python 3.14）
- PyTorch 2.x（CPU 也可运行，本次实验环境无 GPU）
- numpy、pandas、scipy、tqdm、PyYAML

```bash
pip install torch numpy pandas scipy tqdm pyyaml
```

## 2. 目录结构

```text
src/
  models/general/XSimGCL.py        # 新增：XSimGCL 模型实现
  models/general/LightGCN.py       # 修改：邻接矩阵改为 device-agnostic，以支持 CPU
scripts/
  prepare_ml1m.py                  # MovieLens-1M 预处理为 ReChorus Top-K 格式
  run_experiments.py               # 批量运行模型并汇总指标
data/
  Grocery_and_Gourmet_Food/        # ReChorus 自带数据集
  MovieLens_1M/                    # 由 ml-1m.zip 预处理得到
results/                           # 实验结果 CSV
figures/                           # 结果图表
report/                            # 课程报告
```

## 3. 数据集

### Amazon Grocery and Gourmet Food
使用 ReChorus 仓库中已预处理好的数据，包含 14,681 个用户、8,713 个商品、151,254 条交互，验证集与测试集各含 99 个采样负例。

### MovieLens-1M（1000 用户子集）
从 [GroupLens 官网](https://grouplens.org/datasets/movielens/1m/) 下载 `ml-1m.zip` 后运行：

```bash
python scripts/prepare_ml1m.py --zip /path/to/ml-1m.zip --out data/MovieLens_1M_small --max_users 1000
```

完整 MovieLens-1M 也可通过去掉 `--max_users` 生成，但在无 GPU 环境下训练时间过长，因此本次实验使用该 1000 用户子集（约 8.8 万条交互）。预处理规则：保留评分 ≥ 4 的正反馈，执行 5-core 过滤，按时间对每个用户采用 leave-one-out 划分（最后一次交互为测试集、倒数第二次为验证集、其余为训练集），并为验证/测试样本各采样 99 个未交互负例。

## 4. 模型实现要点

XSimGCL 使用 LightGCN 作为推荐主干，其第 l 层聚合为：

```
e^(l) = D^-1/2 A D^-1/2 e^(l-1)
```

最终表示取各层（不含初始层）的平均：

```
e = mean(e^(1), ..., e^(L))
```

与 LightGCN 不同，XSimGCL 在每一层聚合后注入符号感知的均匀噪声：

```
delta = sign(e) * normalize(U(0, 1)) * eps
e' = e + delta
```

并使用「最终层表示」与「第 l* 层扰动表示」构成跨层对比视图，采用 InfoNCE 损失：

```
L = L_BPR + lambda * L_InfoNCE
```

关键超参数：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--n_layers` | 2 | LightGCN 层数 |
| `--cl_rate` | 0.05 / 0.01 | 对比损失权重 lambda（Grocery 取 0.05，MovieLens 子集取 0.01） |
| `--eps` | 0.1 | 噪声强度 |
| `--tau` | 0.2 | InfoNCE 温度 |
| `--layer_cl` | 1 | 对比视图所在层 l* |

## 5. 运行实验

单个模型示例：

```bash
python src/main.py --model_name XSimGCL \
  --dataset Grocery_and_Gourmet_Food --path data/ \
  --epoch 30 --batch_size 4096 --eval_batch_size 4096 \
  --num_workers 0 --lr 0.001 --l2 0.0001 \
  --cl_rate 0.05 --eps 0.1 --tau 0.2 --layer_cl 1 --n_layers 2 \
  --topk 5,10,20 --metric HR,NDCG --gpu ''
```

批量运行并汇总结果：

```bash
python scripts/run_experiments.py \
  --dataset Grocery_and_Gourmet_Food \
  --models BPRMF,LightGCN,XSimGCL \
  --epochs 30 --batch_size 4096 --seeds 0
```

## 6. 实验结果

| 数据集 | 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---|---:|---:|---:|---:|
| Grocery | BPRMF | 0.3009 | 0.2057 | 0.4156 | 0.2429 |
| Grocery | LightGCN | 0.3504 | 0.2392 | 0.4756 | 0.2799 |
| Grocery | XSimGCL | **0.3773** | **0.2631** | **0.5005** | **0.3031** |
| ML-1M 子集 | BPRMF | 0.3000 | 0.1942 | 0.4210 | 0.2334 |
| ML-1M 子集 | LightGCN | 0.2840 | 0.1815 | 0.3970 | 0.2176 |
| ML-1M 子集 | XSimGCL | **0.3420** | **0.2339** | **0.4920** | **0.2824** |

完整表格、图表与实验分析见 `results/`、`figures/` 与 `report/` 目录。

> 说明：由于本次实验环境为 CPU，批量大小设置为 4096，训练轮数为 30，低于论文原始设置（batch size 256、最多 200 轮）。因此数值与论文不一致是预期现象，本报告重点分析在统一实验设定下的相对表现。

## 7. 参考文献

1. Wang C., Ren Y., Ma W., et al. ReChorus: 综合高效易扩展的轻量级推荐算法框架. 软件学报, 2022, 33(4): 1430-1438.
2. Yu J., Xia X., Chen T., et al. XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation. IEEE TKDE, 2023.
3. Yu J., et al. Are Graph Augmentations Necessary? Simple Graph Contrastive Learning for Recommendation. SIGIR 2022.
