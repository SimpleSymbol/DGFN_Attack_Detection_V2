# 考虑拓扑攻击的配电网拓扑识别与参数辨识系统

## 一、系统概述

本系统融合了宋学文论文（拓扑攻击建模与检测）与 Wang et al. DGFN 论文（动态图融合网络），
构建了一套完整的 **"攻击数据生成 → 联合检测 → DGFN 拓扑辨识 → 精确定位"** 流水线。

### 核心模块

| 模块 | 功能 | 对应论文 |
|------|------|--------|
| 模块1: `attack_generator.py` | 基于 LODF 的攻击数据生成 | 宋学文 §3.1 |
| 模块2: `attack_detector.py` | 归一化残差 + 区间状态估计联合检测 | 宋学文 §3.2 |
| 模块3: `model.py` | DGFN 动态图融合网络（拓扑+参数联合辨识） | Wang et al. |
| 模块4: `topology_locator.py` | 基于图论的攻击支路精确定位 | 本项目原创 |
| 模块5: `visualization.py` | IEEE33 单线图绘制与对比可视化 | — |

### 技术栈

- **电力引擎**: Pandapower（IEEE33 标准模型、潮流计算、状态估计）
- **深度学习**: PyTorch（DGFN 图神经网络）
- **图论分析**: NetworkX（拓扑对比、边界搜索）
- **可视化**: Matplotlib

## 二、环境依赖

```
Python >= 3.8
pandapower >= 2.13
torch >= 1.12
numpy >= 1.21
scipy >= 1.7
matplotlib >= 3.5
networkx >= 2.8
scikit-learn >= 1.0
```

安装：
```bash
pip install -r requirements.txt
```

## 三、IEEE33 节点数据

系统通过 `pandapower.networks.case33bw()` 自动获取标准 IEEE 33 节点配电网模型，
**无需额外下载任何数据文件**。该模型包含：
- 33 个节点（Bus 0 为松弛节点）
- 32 条支路（标准辐射状拓扑）
- 完整的线路参数（R, X, B）

## 四、完整运行流程

### 步骤 1：生成攻击训练数据集

```bash
python generate_attack_dataset.py --n_attacks 500 --output_dir dataset_attack
```

该脚本将：
1. 创建 IEEE33 Pandapower 模型
2. 遍历所有合法攻击支路，通过 LODF 筛选高影响攻击
3. 对每种攻击生成篡改量测数据作为 DGFN 特征
4. 输出 `branch_features.npy`, `topo_labels.npy`, `branch_adjacency.npy` 等

### 步骤 2：训练 DGFN 模型

```bash
python train.py --dataset dataset_attack --epochs 300
```

训练完成后模型保存到 `checkpoints/best_model.pth`。

### 步骤 3：运行完整检测与定位流水线

```bash
python main.py
```

该脚本依次执行：
1. **模块1**: 生成一次具体的拓扑攻击（自动选择攻击支路 $l_A$ 与伪造支路 $l_m$）
2. **模块2**: 利用 WLS 状态估计 + 归一化残差进行攻击告警
3. **模块3**: 将篡改量测送入 DGFN，输出"表观拓扑"
4. **模块4**: 对比标准拓扑与 DGFN 识别拓扑，精确定位攻击支路
5. **模块5**: 输出可视化对比图

## 五、项目结构

```
DGFN_Attack_Detection/
├── README.md                      # 本文件
├── requirements.txt               # Python 依赖
├── config.py                      # 全局超参数配置
├── ieee33_model.py                # Pandapower IEEE33 模型封装
├── attack_generator.py            # 模块1: 攻击数据生成（LODF + FDI）
├── attack_detector.py             # 模块2: 归一化残差 + 区间状态估计
├── model.py                       # 模块3: DGFN 网络架构
├── topology_locator.py            # 模块4: 攻击支路精确定位
├── visualization.py               # 模块5: 可视化
├── generate_attack_dataset.py     # 批量生成攻击训练数据
├── train.py                       # DGFN 训练脚本
├── utils.py                       # 数据加载与评估工具
├── main.py                        # 主推理入口（完整流水线）
├── checkpoints/                   # 模型权重目录
├── dataset_attack/                # 生成的攻击数据集
└── figures/                       # 可视化输出
```

## 六、算法设计要点

### 模块4：攻击支路精确定位算法

DGFN 在面对被篡改的量测数据时，会输出一个"畸变拓扑"——通常表现为一大片区域的支路
被错误判定为断开。本模块通过以下策略逆推真实攻击支路：

1. **差异集提取**: 对比标准拓扑与 DGFN 输出拓扑，提取所有差异支路
2. **连通区域分析**: 在标准拓扑图上，用 BFS 从参考节点出发，找到第一条"断裂边"
3. **边界评分**: 对差异区域的边界支路进行打分——距离松弛节点最近的断裂支路
   得分最高（因为拓扑攻击的连锁效应沿辐射方向扩散）
4. **LODF 交叉验证**: 用候选支路的 LODF 影响因子做二次排序

该算法利用了辐射状配电网的关键物理特性：**攻击一条支路会导致其下游所有节点
的量测数据全部畸变**，因此 DGFN 输出的错误区域是一个连通的子树，
而子树的"根边"就是真正被攻击的支路。
