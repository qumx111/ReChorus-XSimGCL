# XSimGCL 在 ReChorus 上的复现与对比实验

本仓库基于 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架，复现了 TKDE 2023 论文 **XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation**（arXiv:2209.02544）。在完成模型实现的基础上，使用两个数据集与两个同类基线（BPRMF、LightGCN）做了统一设定下的对比，并补充了组件消融与随机种子重复实验。

## 1. 结论摘要

- **在 Amazon Grocery 上复现成功**：XSimGCL 相对主干 LightGCN 的 HR@5 由 0.3517 提升到 0.3775（+7.3%），NDCG@5 由 0.2401 提升到 0.2628（+9.5%），3 个随机种子上排序完全一致，标准差仅 0.0003。
- **在 MovieLens-1M（1000 用户子集）上，按官方默认配置未能复现**：XSimGCL 的 HR@5 均值为 0.2584，低于 BPRMF 的 0.2802 与 LightGCN 的 0.2792，标准差达 0.0478。诊断实验给出两点原因：其一，该子集人均交互约 86 条，属**小规模稠密图**，2 层传播后已明显过平滑，而官方实现默认的层平均不含初始层；把初始层纳入层平均后 HR@5 升至 0.3113，相对主干提升约 11%，即对齐主干后同样可以复现优势。其二，对比权重 λ 极为敏感——同一主干下把 λ 从 0.01 提到 0.05，HR@5 会降到 0.147 以下。
- **消融显示**：去掉对比损失后 HR@5 下降 4.8%；把初始层纳入层平均（与 ReChorus 原版 LightGCN 对齐）后下降 6.4%，几乎回落到 LightGCN 水平，说明增益依赖「较浅平滑表示 + 有明显差异的跨层视图」这一特定组合。

## 2. 环境依赖

- Python 3.10+（本次实验使用 Python 3.14）
- PyTorch 2.x（CPU 可运行，本次实验环境无 GPU）
- numpy、pandas、scipy、tqdm、PyYAML、matplotlib

```bash
pip install torch numpy pandas scipy tqdm pyyaml matplotlib
```

## 3. 目录结构

```text
src/
  models/general/XSimGCL.py        # 新增：XSimGCL 模型实现
  models/general/LightGCN.py       # 修改：邻接矩阵改为 device-agnostic，替换弃用 API
scripts/
  prepare_ml1m.py                  # MovieLens-1M 预处理为 ReChorus Top-K 格式
  run_experiments.py               # 批量运行多模型多随机种子并汇总
  run_ablation.py                  # XSimGCL 组件消融
  make_report_assets.py            # 聚合多随机种子，生成表格与误差棒图
data/                              # 数据集（体积大，未随仓库上传，按下文生成）
results/                           # 结果 CSV、汇总表、消融表
figures/                           # 结果图表
log/                               # 训练日志（各模型各随机种子）
report/                            # 课程报告（Word）
```

> `data/` 未包含在远程仓库中，请按第 4 节准备；`model/`（权重）与 `*.pt` 同样被忽略。

## 4. 数据集

### Amazon Grocery and Gourmet Food
使用 ReChorus 仓库中已预处理好的数据：14,681 个用户、8,687 个商品、121,892 条训练交互，验证集与测试集各 14,681 条（每用户一条），各配 99 个采样负例。直接放在 `data/Grocery_and_Gourmet_Food/` 即可。

### MovieLens-1M
从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 下载 `ml-1m.zip` 后运行：

```bash
# 1000 用户子集（本次实验使用）
python scripts/prepare_ml1m.py --zip /path/to/ml-1m.zip \
    --out data/MovieLens_1M_small --max_users 1000

# 完整 MovieLens-1M（6034 用户 / 562,308 条训练交互，CPU 下训练较慢）
python scripts/prepare_ml1m.py --zip /path/to/ml-1m.zip --out data/MovieLens_1M
```

预处理规则：保留评分 ≥ 4 的正反馈，执行 5-core 过滤，按时间对每个用户采用 leave-one-out 划分（最后一次交互为测试集、倒数第二次为验证集、其余为训练集），并为验证/测试样本各采样 99 个未交互负例。子集统计：1,000 用户、2,105 商品、85,813 条训练交互。

## 5. 模型实现要点

XSimGCL 使用 LightGCN 作为主干，第 l 层传播与最终表示为：

```
e^(l) = D^-1/2 A D^-1/2 e^(l-1)
e     = mean(e^(1), ..., e^(L))          # 不含初始层，与官方 SELFRec 一致
```

每层聚合后注入符号感知的均匀噪声（仅训练时）：

```
delta = sign(e) * normalize(U(0,1)) * eps
e'    = e + delta
```

最终层表示与第 l* 层扰动表示构成跨层对比视图，损失为：

```
L = L_BPR + lambda * L_InfoNCE
```

实现上有四点值得说明：

1. 邻接矩阵用 `register_buffer` 注册为稀疏张量，可随 `.to(device)` 迁移。原框架 LightGCN 硬编码 `.cuda()`，在无 GPU 机器上无法运行，本仓库已改为 device-agnostic。
2. InfoNCE 只用批次内出现的用户与物品（`torch.unique`）构造相似度矩阵，避免全量 O(N²) 计算。
3. ReChorus 的 `GeneralModel.loss` 是多负例 softmax 加权 BPR，而非原始 BPR，梯度尺度不同，因此 λ 取值低于论文默认的 0.2。
4. 对比损失在 `forward` 中写入 `out_dict`，由重写的 `loss` 按 λ 叠加；`--include_initial` 可切换到与 ReChorus LightGCN 完全对齐的层平均方式（消融用）。

## 6. 运行实验

单模型：

```bash
python src/main.py --model_name XSimGCL \
  --dataset Grocery_and_Gourmet_Food --path data/ \
  --epoch 30 --batch_size 4096 --eval_batch_size 4096 \
  --num_workers 0 --lr 0.001 --l2 1e-6 \
  --cl_rate 0.05 --eps 0.1 --tau 0.2 --layer_cl 1 --n_layers 2 \
  --topk 5,10,20 --metric HR,NDCG --gpu ''
```

批量对比（多模型 × 多随机种子）：

```bash
python scripts/run_experiments.py \
  --dataset Grocery_and_Gourmet_Food \
  --models BPRMF,LightGCN,XSimGCL \
  --epochs 30 --batch_size 4096 --seeds 0,1,2
```

消融：

```bash
python scripts/run_ablation.py \
  --dataset Grocery_and_Gourmet_Food \
  --variants full,no_cl,layer_cl_2,with_init \
  --epochs 30 --batch_size 4096 --seed 0
```

生成表格与图表：

```bash
python scripts/make_report_assets.py \
  --datasets Grocery_and_Gourmet_Food MovieLens_1M_small \
  --ablation_dataset Grocery_and_Gourmet_Food
```

### 关键超参数

| 参数 | 取值 | 含义 |
|---|---|---|
| `--n_layers` | 2 | LightGCN 层数 |
| `--cl_rate` | 0.05（Grocery）/ 0.01（ML 子集） | 对比损失权重 λ |
| `--eps` | 0.1 | 噪声强度 |
| `--tau` | 0.2 | InfoNCE 温度 |
| `--layer_cl` | 1 | 对比视图所在层 l* |
| `--include_initial` | 0 | 是否把初始层纳入层平均（消融用） |

## 7. 实验结果

Amazon Grocery（3 个随机种子）：

| 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| BPRMF | 0.3034 ± 0.0036 | 0.2079 ± 0.0026 | 0.4190 ± 0.0042 | 0.2454 ± 0.0028 |
| LightGCN | 0.3517 ± 0.0013 | 0.2401 ± 0.0008 | 0.4776 ± 0.0018 | 0.2810 ± 0.0010 |
| **XSimGCL** | **0.3775 ± 0.0003** | **0.2628 ± 0.0010** | **0.4993 ± 0.0022** | **0.3024 ± 0.0016** |

MovieLens-1M 子集（5 个随机种子）：

| 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| **BPRMF** | **0.2802 ± 0.0182** | **0.1818 ± 0.0119** | 0.4020 ± 0.0180 | **0.2212 ± 0.0120** |
| LightGCN | 0.2792 ± 0.0078 | 0.1807 ± 0.0032 | **0.4028 ± 0.0045** | 0.2205 ± 0.0027 |
| XSimGCL | 0.2584 ± 0.0478 | 0.1686 ± 0.0371 | 0.3810 ± 0.0651 | 0.2081 ± 0.0426 |

Amazon Grocery 消融（单种子，λ=0.05）：

| 配置 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| XSimGCL 完整模型 | 0.3772 | 0.2631 | 0.5006 | 0.3032 |
| 去掉对比损失（λ=0） | 0.3591 | 0.2457 | 0.4863 | 0.2870 |
| 对比视图取最后一层 | 0.3729 | 0.2605 | 0.4912 | 0.2990 |
| 层平均含初始层（对齐 LightGCN） | 0.3531 | 0.2444 | 0.4645 | 0.2806 |

关于 MovieLens 子集上的负结果，补充诊断实验表明「层平均方式」与「对比权重」是两个关键因素：

| 配置（MovieLens 子集） | HR@5 | NDCG@5 | 种子数 |
|---|---:|---:|---:|
| λ=0.01，层平均不含初始层（主实验配置） | 0.2584 ± 0.0478 | 0.1686 ± 0.0371 | 5 |
| λ=0.01，层平均含初始层 | 0.3113 ± 0.0208 | 0.2118 ± 0.0128 | 3 |
| λ=0.05，层平均含初始层 | 0.1470 ± 0.0036 | 0.0930 ± 0.0050 | 3 |

也就是说，该子集并非「XSimGCL 无效」，而是**主干层平均方式与数据稠密度不匹配**：小规模稠密图上 2 层传播已足够平滑，纳入初始层相当于引入残差通路，可挽回原始特征；而 Amazon Grocery 人均交互仅约 8 条，属稀疏图，需要更充分的平滑，去掉初始层反而有利（消融中 with_init 变差正与此互为印证）。因此 XSimGCL 的效果依赖数据分布，「极简」指的是模型结构而非调参成本，跨数据集迁移时需要重新确定层平均方式与 λ。

完整表格、图表与实验分析见 `results/`、`figures/` 与 `report/` 目录。

> 说明：实验环境为 CPU，批大小为 4096，Grocery 训练 30 轮、ML 子集 20 轮，低于论文设置（batch 256、最多 200 轮）。绝对数值与论文不可直接比较，本仓库关注统一设定下的相对表现与结论稳健性。

## 8. 已知局限

- 无 GPU，未能在完整 MovieLens-1M 与更大规模数据集上验证。
- 超参数只做了小范围搜索，λ、eps、l* 的组合可能并非最优。
- MovieLens 子集仅 1,000 用户，验证集抽样误差导致早停不稳定，种子方差大。
- 尚未验证论文关于表示均匀性、流行度偏差的机制性论断，也未加入 Alignment / Uniformity 指标。

## 9. 参考文献

1. Wang C., Ren Y., Ma W., et al. ReChorus: 综合高效易扩展的轻量级推荐算法框架. 软件学报, 2022, 33(4): 1430-1438.
2. Yu J., Xia X., Chen T., et al. XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation. IEEE TKDE, 2023.
3. Yu J., Yin H., Xia X., et al. Are Graph Augmentations Necessary? Simple Graph Contrastive Learning for Recommendation. SIGIR 2022.
4. Wu J., Wang X., Feng F., et al. Self-supervised Graph Learning for Recommendation. SIGIR 2021.
5. He X., Deng K., Wang X., et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR 2020.
6. Rendle S., Freudenthaler C., Gantner Z., et al. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI 2009.
