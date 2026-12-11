# XSimGCL 在 ReChorus 框架上的复现与对比分析

## 一、背景与问题

推荐系统是信息检索与机器学习的重要应用方向，其核心任务是从用户历史交互中建模用户偏好，并对候选商品进行排序。随着深度学习的发展，基于图神经网络和自监督学习的推荐模型不断涌现。然而，不同论文在数据集切分、负采样策略、优化器和评价指标等细节上存在差异，导致模型之间难以公平比较，可复现性问题日益突出。ReChorus 通过 Reader、Model、Runner 三个核心模块将数据处理、模型定义与训练评测解耦，使不同算法可以在统一设定下运行，从而为算法对比提供了便利。

本次复现的目标论文是 Yu 等人发表于 IEEE TKDE 2023 的《XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation》。该文指出，图对比学习中常用的节点丢弃、边丢弃等图增强并非性能提升的关键；真正起作用的是 InfoNCE 损失带来的表示均匀化。基于这一发现，XSimGCL 放弃显式图增广，直接在嵌入空间注入轻量噪声，并利用不同 GNN 层表示天然存在的频率差异进行跨层对比，以极低的额外开销获得优于图增强方法的效果。

## 二、方法原理

### 2.1 LightGCN 主干

XSimGCL 以 LightGCN 为推荐主干。设用户—物品交互矩阵为二部图，其邻接矩阵为 A，对称归一化后的矩阵为 D^(-1/2) A D^(-1/2)。第 l 层嵌入传播为：

E^(l) = A_hat E^(l-1)

最终表示取各层嵌入的平均值。LightGCN 去除了传统图卷积中的线性变换和非线性激活，仅保留邻域聚合，因而结构简单、计算高效。

### 2.2 噪声式嵌入增强

XSimGCL 不对图结构做扰动，而是在每一层聚合后对嵌入加入方向感知的均匀噪声：

delta = sign(e) ⊙ normalize(U(0, 1)) · eps

e' = e + delta

其中 eps 控制噪声强度。sign(e) 保证噪声与原始嵌入位于同一超象限，相当于在原向量方向上做小角度扰动，既保留原始信息，又增加表示差异。多次扰动产生两个视图，为对比学习提供输入。

### 2.3 跨层对比与联合损失

不同于 SimGCL 需要多次前向传播构造两个视图，XSimGCL 在同一次传播中同时获得最终层表示和第 l* 层扰动表示，并将二者作为对比视图。InfoNCE 损失为：

L_cl = -log exp(z_i' · z_i'' / tau) / Σ_j exp(z_i' · z_j'' / tau)

模型联合优化推荐损失与对比损失：

L = L_BPR + lambda L_cl

其中 L_BPR 使用 ReChorus 中 GeneralModel 提供的多负例 BPR 损失。实验表明，该设计在提升表示均匀性、缓解流行度偏差的同时，训练开销接近 LightGCN。

## 三、在 ReChorus 中的实现

本次实现新增 `src/models/general/XSimGCL.py`，继承 `GeneralModel`，复用框架的 BaseReader 与 BaseRunner。实现包含三个关键点：

第一，复用 LightGCN 中的邻接矩阵构造逻辑，将用户—物品二部图转换为 CSR 稀疏矩阵，再转为 PyTorch 稀疏张量并注册为 buffer，使模型可在 CPU 与 GPU 间透明迁移。原框架中 LightGCN 的邻接矩阵硬编码调用 `.cuda()`，本仓库将其改为 device-agnostic 形式，以便在无 GPU 环境下完成实验。

第二，在 `XSimGCL_Encoder.forward()` 中按层传播嵌入；训练阶段在每层聚合后注入符号感知噪声，记录第 l* 层表示，最终对第 1 至第 L 层表示取平均作为推荐表示。该做法与官方 SELFRec 实现一致。

第三，在 `forward()` 中同时使用批次内的用户与物品表示计算 InfoNCE，并将对比损失写入 `out_dict`；在重写的 `loss()` 中将其按权重 lambda 加到 BPR 损失上。由于 ReChorus 的 Runner 会在训练时打乱候选商品顺序，对比损失使用批次内全部物品而非仅正例，从而避免顺序假设带来的偏差。

## 四、实验设置

实验使用两个数据集：（1）Amazon Grocery and Gourmet Food，由 ReChorus 仓库直接提供；（2）MovieLens-1M 的 1000 用户子集，由官方 ml-1m.zip 预处理得到，保留评分不低于 4 的交互并执行 5-core 过滤。由于实验机无 GPU，完整 MovieLens-1M 在该环境下训练时间过长，因此取前 1000 个用户构成子集（约 8.8 万条交互），以保证实验可在合理时间内完成。两个数据集均采用留一法划分：每个用户最后一次交互为测试集，倒数第二次为验证集，其余为训练集；验证集和测试集各采样 99 个未交互商品作为负例。

对比模型选择 BPRMF 与 LightGCN。BPRMF 代表传统基于 ID 的协同过滤，LightGCN 是 XSimGCL 的直接主干，也是最重要的对照。所有模型使用 Adam 优化器，学习率 0.001，嵌入维度 64，层数 2，评价指标为 HR@5、HR@10、NDCG@5、NDCG@10。L2 正则采用 ReChorus 官方示例及论文常用设置：BPRMF 为 1e-6，LightGCN 为 1e-8，XSimGCL 为 1e-6。受 CPU 环境限制，批量大小设为 4096，早停耐心为 10；Grocery 训练 30 轮，MovieLens 子集训练 20 轮。XSimGCL 使用 eps=0.1、tau=0.2、layer_cl=1，cl_rate 经小范围验证集调优：Grocery 取 0.05，MovieLens 子集取 0.01，均低于论文默认 0.2，主要原因是本次批量大小远大于论文设置，InfoNCE 的负例规模随之增大。

## 五、实验结果与分析

实验结果如下表所示。

| 数据集 | 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---:|---:|---:|---:|---:|---:|
| Amazon Grocery | BPRMF | 0.3009 | 0.2057 | 0.4156 | 0.2429 | 0.5254 | 0.2706 |
| Amazon Grocery | LightGCN | 0.3504 | 0.2392 | 0.4756 | 0.2799 | 0.5954 | 0.3102 |
| Amazon Grocery | XSimGCL | **0.3773** | **0.2631** | **0.5005** | **0.3031** | **0.6060** | **0.3297** |
| MovieLens-1M 子集 | BPRMF | 0.3000 | 0.1942 | 0.4210 | 0.2334 | 0.5930 | 0.2768 |
| MovieLens-1M 子集 | LightGCN | 0.2840 | 0.1815 | 0.3970 | 0.2176 | 0.5560 | 0.2576 |
| MovieLens-1M 子集 | XSimGCL | **0.3420** | **0.2339** | **0.4920** | **0.2824** | **0.6570** | **0.3243** |

从整体结果看，XSimGCL 在两个数据集的所有指标上均取得最优。在 Amazon Grocery 上，相较于主干 LightGCN，XSimGCL 的 HR@5 与 NDCG@5 分别提升约 7.7% 和 10.0%；相较于传统 BPRMF，HR@5 提升约 25.4%。这说明即使不显式修改图结构，仅通过嵌入空间噪声和跨层对比，也能为主干模型带来稳定的排序收益。

在 MovieLens-1M 子集上，XSimGCL 相对 LightGCN 的 HR@5 与 NDCG@5 分别提升约 20.4% 和 28.8%，提升幅度更大。需要指出的是，该子集上 LightGCN 的验证集表现较早进入平台期，而 XSimGCL 通过对比损失维持了更长时间的性能增长，因此此处差异既包含对比学习的收益，也可能受到早停时机的影响。论文原文在更大规模、更长训练的设置下报告，XSimGCL 在稀疏数据集上的相对优势更为突出；本次受 CPU 条件限制，趋势只能部分验证。

从训练效率看，XSimGCL 不需要构造增广图，也不需要像 SimGCL 那样进行三次前向传播，单轮训练时间接近 LightGCN。本次 CPU 实验也观察到，XSimGCL 每轮耗时仅略高于 LightGCN，符合论文关于“极简”与“高效”的设计目标。

## 六、创新点、局限与改进方向

本次复现的创新主要体现在工程适配：将 XSimGCL 集成进 ReChorus 的统一实验流程，使其可以与框架内其他模型在同一数据划分和评测协议下比较；同时修复了 LightGCN 在 CPU 环境下的设备兼容问题，并提供了 MovieLens-1M 预处理与批量实验脚本。

局限主要有三点。第一，实验环境无 GPU，为保证可运行性采用了更大的批量、更少的训练轮数，并将 MovieLens-1M 缩减为 1000 用户子集，因此绝对指标与论文原始设置不可直接比较。第二，噪声强度、对比层号等超参数只采用论文推荐值与小范围验证集调优，未做完整网格搜索。第三，本次主要完成算法复现与横向对比，尚未对表示均匀性、流行度偏差和长尾推荐进行可视化验证。后续可在 GPU 环境下扩展到完整数据集与完整参数搜索，并增加表示分布可视化与消融实验。

## 七、结论

本文基于 ReChorus 框架复现了 XSimGCL，并在 Amazon Grocery 与 MovieLens-1M 两个数据集上与 BPRMF、LightGCN 进行了统一设定下的对比。实验结果表明，XSimGCL 在保持接近 LightGCN 训练开销的同时，能够稳定提升 Top-K 推荐指标，验证了“无需图增强、仅靠嵌入噪声与跨层对比即可有效提升推荐性能”的核心观点。本次工作也说明，一个轻量级、模块化的推荐框架能够显著降低论文复现与算法对比的成本。

## 八、小组分工

【待填：成员姓名与分工，例如：同学 A 负责论文阅读、方法实现与实验；同学 B 负责数据预处理、结果整理与报告撰写。】

## 参考文献

[1] 王晨阳, 任一, 马为之, 等. ReChorus: 综合高效易扩展的轻量级推荐算法框架. 软件学报, 2022, 33(4): 1430-1438.

[2] Yu J, Xia X, Chen T, et al. XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation. IEEE TKDE, 2023.

[3] Yu J, Xia X, Chen T, et al. Are Graph Augmentations Necessary? Simple Graph Contrastive Learning for Recommendation. SIGIR, 2022.

[4] He X, Liao L, Zhang H, et al. Neural Collaborative Filtering. WWW, 2017.
