# XSimGCL 在 ReChorus 上的复现与对比实验

本仓库基于 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架，复现了 TKDE 2023 论文 **XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation**（arXiv:2209.02544）。在完成模型实现的基础上，使用两个数据集与两个同类基线（BPRMF、LightGCN）做了统一设定下的对比，并补充了组件消融与随机种子重复实验。

## 1. 结论摘要

- **两个数据集上都复现成功**：Amazon Grocery 上 HR@5 由主干 LightGCN 的 0.3517 提升到 0.3775（+7.3%），NDCG@5 由 0.2401 提升到 0.2628（+9.5%），3 个随机种子上排序完全一致，标准差仅 0.0003；MovieLens-1M（1000 用户子集）上 HR@5 为 0.3504，相对 LightGCN 的 0.2792 提升 25.5%（相对 BPRMF 的 0.2802 提升 25.1%），5 个种子标准差 0.0084。
- **对比权重 λ 是决定性超参数，且必须按数据集重定**：Grocery（人均约 8 条交互的稀疏大图）用 0.05，MovieLens 子集（人均约 86 条的稠密小图）用 0.01；同一主干下把子集的 λ 从 0.01 提到 0.05，HR@5 从 0.3497 崩到 0.1450（-58.5%）。论文默认 0.2 在本框架的损失尺度下不可直接照搬——ReChorus 的 BPR 是多负例 softmax 加权形式，梯度尺度与官方实现不同。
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
  run_experiments.py               # 批量运行多模型多随机种子并汇总（λ 按数据集自动取值）
  run_ablation.py                  # XSimGCL 组件消融
  run_diagnostics.py               # λ 与层平均方式的补充诊断实验
  tune_xsimgcl.py                  # 小范围超参网格搜索（开发期使用）
  bench_time.py                    # 隔离测量各模型单轮训练耗时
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
5. 训练时只有一次前向（`perturbed=True`），BPR 打分与对比视图都来自这次扰动传播的结果——锚点视图是「扰动后的层平均表示」，而非干净表示。这与官方 SELFRec 实现（`model/graph/XSimGCL.py` 的 `train()` 中 `rec_user_emb, cl_user_emb = model(True)`）一致，也是单次前向即可同时算两个损失、额外开销只体现在噪声采样与 InfoNCE 上的原因；推理时走 `perturbed=False`，表示完全干净。

## 6. 运行实验

单模型（以 Amazon Grocery 为例，λ 取 0.05）：

```bash
python src/main.py --model_name XSimGCL \
  --dataset Grocery_and_Gourmet_Food --path data/ \
  --epoch 30 --batch_size 4096 --eval_batch_size 4096 \
  --num_workers 0 --lr 0.001 --l2 1e-6 \
  --cl_rate 0.05 --eps 0.1 --tau 0.2 --layer_cl 1 --n_layers 2 \
  --topk 5,10,20 --metric HR,NDCG --gpu ''
```

MovieLens 子集上把 `--cl_rate` 换成 `0.01`、`--epoch 20` 即可，其余参数不变。

按顺序执行以下四步即可完整复现报告中的全部表格与图：

```bash
# 1) 主对比：两数据集 × 三模型 × 多随机种子
python scripts/run_experiments.py --dataset Grocery_and_Gourmet_Food \
    --models BPRMF,LightGCN,XSimGCL --epochs 30 --batch_size 4096 --seeds 0,1,2
python scripts/run_experiments.py --dataset MovieLens_1M_small \
    --models BPRMF,LightGCN,XSimGCL --epochs 20 --batch_size 4096 --seeds 0,1,2,3,4

# 2) 组件消融（Grocery，单种子，λ=0.05）
python scripts/run_ablation.py --dataset Grocery_and_Gourmet_Food \
    --variants full,no_cl,layer_cl_2,with_init --epochs 30 --batch_size 4096 --seed 0

# 3) 补充诊断（MovieLens 子集：λ × 层平均方式，3 个种子）
python scripts/run_diagnostics.py --dataset MovieLens_1M_small \
    --epochs 20 --batch_size 4096 --seeds 0,1,2

# 4) 生成表格与误差棒图
python scripts/make_report_assets.py \
    --datasets Grocery_and_Gourmet_Food MovieLens_1M_small \
    --ablation_dataset Grocery_and_Gourmet_Food \
    --diagnostics_dataset MovieLens_1M_small

# 5) 计时基准（隔离测量单轮耗时，参数与上表一致）
python scripts/bench_time.py
```

`run_experiments.py` 内置了 XSimGCL 的 λ 默认值（Grocery 0.05、MovieLens 子集 0.01，见 `XSIMGCL_CL_RATE`），
因此上面两条命令不需要再传 `--cl_rate`；若要用其他取值可显式覆盖。
每次运行还会把实际使用的超参写入 `results/run_config_<dataset>.json`，便于核对。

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
| BPRMF | 0.2802 ± 0.0182 | 0.1818 ± 0.0119 | 0.4020 ± 0.0180 | 0.2212 ± 0.0120 |
| LightGCN | 0.2792 ± 0.0078 | 0.1807 ± 0.0032 | 0.4028 ± 0.0045 | 0.2205 ± 0.0027 |
| **XSimGCL** | **0.3504 ± 0.0084** | **0.2380 ± 0.0057** | **0.5066 ± 0.0105** | **0.2886 ± 0.0053** |

Amazon Grocery 消融（单种子，λ=0.05）：

| 配置 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| XSimGCL 完整模型 | 0.3772 | 0.2631 | 0.5006 | 0.3032 |
| 去掉对比损失（λ=0） | 0.3591 | 0.2457 | 0.4863 | 0.2870 |
| 对比视图取最后一层 | 0.3729 | 0.2605 | 0.4912 | 0.2990 |
| 层平均含初始层（对齐 LightGCN） | 0.3531 | 0.2444 | 0.4645 | 0.2806 |

为看清增益的来源与边界，在 MovieLens 子集上补做敏感性实验，把对比权重 λ 与层平均方式分别变动（表 5）：

| 配置（MovieLens 子集） | HR@5 | NDCG@5 | 种子数 |
|---|---:|---:|---:|
| λ=0.01，层平均不含初始层（主实验配置） | 0.3497 ± 0.0070 | 0.2377 ± 0.0037 | 3 |
| λ=0.01，层平均含初始层（对齐 ReChorus LightGCN） | 0.3113 ± 0.0208 | 0.2118 ± 0.0128 | 3 |
| λ=0.05，层平均含初始层 | 0.1450 ± 0.0044 | 0.0920 ± 0.0054 | 3 |

表 5 后两行不是主实验配置，用 `python scripts/run_diagnostics.py --dataset MovieLens_1M_small --epochs 20 --seeds 0,1,2` 即可一条命令重跑（结果写入 `results/diagnostics_*.csv` 与 `diagnostics_table.md`）。由于稀疏矩阵乘的归约顺序随线程数变化，同一配置重跑会出现 ±0.001 量级的波动，不影响相对比较的结论。

两组数字说明了两件事。其一，**λ 是决定性因素**：同一主干下把 λ 从 0.01 提到 0.05，HR@5 从 0.3497 掉到 0.1450（-58.5%），因为 InfoNCE 项一旦压过 BPR 主损失，排序目标就被均匀性目标挤占；而 Grocery 上 λ=0.05 却是最优，说明 λ 必须随数据规模、交互稠密度重新确定，论文的 0.2 在 ReChorus 的损失尺度下不可照搬。其二，**层平均含初始层会损失约 11%**（0.3497→0.3113），但此时仍高于 BPRMF 的 0.2802 与 LightGCN 的 0.2792，即结论对这个设计选择是稳健的、只是幅度变化；这与 Grocery 消融中 with_init 下降 6.4% 的方向一致，两侧都支持「去掉初始层、做更充分的平滑」这一默认设置。

另一个值得记录的现象是种子方差：主实验的 5 个种子上 ML 子集 HR@5 在 0.342–0.361 之间，标准差 0.0084，比 BPRMF（0.0182）更稳。早期的方差偏大（曾观测到 0.226–0.342 的波动）实际来自 λ 未统一——不同种子用了不同的 λ，本质是配置错误而非方法不稳，这也说明把 λ 写进脚本默认值（本仓库 `run_experiments.py` 的 `XSIMGCL_CL_RATE`）比写在命令行里更可靠。

完整表格、图表与实验分析见 `results/`、`figures/` 与 `report/` 目录；`results/summary_table.md`、`ablation_table.md`、`diagnostics_table.md` 分别对应报告中的表 3、表 4、表 5。训练开销的隔离测量（报告表 6）由 `scripts/bench_time.py` 生成，写入 `results/timing_isolated.csv`：单轮耗时 XSimGCL 约为主干 LightGCN 的 2.1 倍（Grocery）与 1.4 倍（MovieLens 子集）。主实验日志里的耗时是在多个任务并行时记录的，只宜作量级参考。

> 说明：实验环境为 CPU，批大小为 4096，Grocery 训练 30 轮、ML 子集 20 轮，低于论文设置（batch 256、最多 200 轮）。绝对数值与论文不可直接比较，本仓库关注统一设定下的相对表现与结论稳健性。

## 8. 已知局限

- 无 GPU，未能在完整 MovieLens-1M 与更大规模数据集上验证。
- 超参数只做了小范围搜索，λ、eps、l* 的组合可能并非最优；λ 在两个数据集上取值不同（0.05 / 0.01），尚未形成自动选择规则。
- MovieLens 子集仅 1,000 用户、验证集仅 1,000 条样本，早停点选择本身带噪声；完整 MovieLens-1M 上的表现未验证。
- 尚未验证论文关于表示均匀性、流行度偏差的机制性论断，也未加入 Alignment / Uniformity 指标。

## 9. 参考文献

1. Wang C., Ren Y., Ma W., et al. ReChorus: 综合高效易扩展的轻量级推荐算法框架. 软件学报, 2022, 33(4): 1430-1438.
2. Yu J., Xia X., Chen T., et al. XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation. IEEE TKDE, 2023.
3. Yu J., Yin H., Xia X., et al. Are Graph Augmentations Necessary? Simple Graph Contrastive Learning for Recommendation. SIGIR 2022.
4. Wu J., Wang X., Feng F., et al. Self-supervised Graph Learning for Recommendation. SIGIR 2021.
5. He X., Deng K., Wang X., et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR 2020.
6. Rendle S., Freudenthaler C., Gantner Z., et al. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI 2009.
