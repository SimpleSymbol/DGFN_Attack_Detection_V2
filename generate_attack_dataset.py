"""
=============================================================================
generate_attack_dataset.py — 批量生成攻击训练数据集
=============================================================================
训练与推理彻底分离的关键文件。

本脚本批量生成包含各种拓扑攻击篡改的数据集：
  - 特征 X: 篡改后的支路量测 (n_line, 6)
  - 标签 Y_topo: 攻击后的真实拓扑 (n_line,) —— 攻击支路标记为 0
  - 标签 Y_param: 支路导纳参数 (n_line, 2)

数据生成流程:
  1. 创建 IEEE33 Pandapower 模型
  2. 遍历所有合法的可攻击支路（排除松弛节点相连的支路等）
  3. 对每条可攻击支路，在不同负荷工况下生成篡改量测
  4. 保存为 .npy 文件供 train.py 使用

用法:
    python generate_attack_dataset.py --n_per_attack 50 --output_dir dataset_attack
=============================================================================
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ieee33_model import IEEE33Model
from attack_generator import TopologyAttackGenerator
from config import Config

import logging
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_valid_attack_lines(ieee33: IEEE33Model) -> list:
    """
    获取所有合法的可攻击支路

    排除条件:
    - 连接松弛节点 (Bus 0) 的支路
    - 断开后导致系统不连通的支路
    """
    import networkx as nx
    valid = []
    for idx in range(ieee33.n_line):
        fb, tb = ieee33.line_endpoints[idx]
        # 排除松弛节点
        if fb == 0 or tb == 0:
            continue
        # 检查连通性
        G = nx.Graph()
        for j in range(ieee33.n_line):
            if j != idx:
                f, t = ieee33.line_endpoints[j]
                G.add_edge(f, t)
        if nx.is_connected(G):
            valid.append(idx)
    return valid


def generate_dataset(n_per_attack: int = 50,
                     output_dir: str = "dataset_attack",
                     seed: int = 42):
    """
    生成攻击训练数据集

    Args:
        n_per_attack: 每条攻击支路的样本数
        output_dir: 输出目录
        seed: 随机种子
    """
    logger.info("=" * 60)
    logger.info("  攻击训练数据集生成器")
    logger.info("=" * 60)

    rng = np.random.RandomState(seed)

    # 初始化 IEEE33 模型
    ieee33 = IEEE33Model()
    attacker = TopologyAttackGenerator(ieee33)

    # 获取合法攻击支路
    valid_lines = get_valid_attack_lines(ieee33)
    logger.info(f"  合法攻击支路数: {len(valid_lines)}/{ieee33.n_line}")

    # 计算支路参数
    line_params = ieee33.compute_line_params()

    # 负荷乘数序列
    load_mults = np.linspace(0.75, 1.25, n_per_attack)

    # 数据容器
    all_features = []
    all_topo_labels = []
    all_branch_adj = []
    all_attack_info = []

    # 同时生成正常数据（无攻击，拓扑全1）作为对照
    logger.info("  [阶段1] 生成正常数据（无攻击）...")
    normal_adj = ieee33.build_branch_adjacency()
    normal_topo = ieee33.build_topo_vector()

    for lm_idx, lm in enumerate(load_mults):
        net = ieee33.get_fresh_net()
        if not ieee33.run_powerflow(net, load_mult=lm):
            continue
        feat = ieee33.extract_branch_features(net)
        all_features.append(feat)
        all_topo_labels.append(normal_topo.copy())
        all_branch_adj.append(normal_adj.copy())
        all_attack_info.append({'type': 'normal', 'l_A': -1, 'load_mult': float(lm)})

    logger.info(f"    正常数据: {len(all_features)} 样本")

    # 为每条可攻击支路生成攻击数据
    logger.info("  [阶段2] 生成攻击数据...")
    start_time = time.time()

    for atk_idx, l_A in enumerate(valid_lines):
        fb, tb = ieee33.line_endpoints[l_A]
        logger.info(f"    攻击支路 {l_A} (节点{fb}-{tb}) [{atk_idx+1}/{len(valid_lines)}]")

        # 为每条攻击支路选择一个伪造支路
        # 简化处理: 选择一个不相邻的支路
        endpoints_A = set(ieee33.line_endpoints[l_A])
        l_m = None
        for candidate in valid_lines:
            if candidate == l_A:
                continue
            ep_c = set(ieee33.line_endpoints[candidate])
            if endpoints_A.isdisjoint(ep_c):
                l_m = candidate
                break
        if l_m is None:
            l_m = (l_A + ieee33.n_line // 2) % ieee33.n_line

        # 攻击后的拓扑
        attack_topo = ieee33.build_topo_vector(disconnected_lines=[l_A])
        active_lines = [i for i in range(ieee33.n_line) if i != l_A]
        attack_adj = ieee33.build_branch_adjacency(active_lines)

        for lm in load_mults:
            net = ieee33.get_fresh_net()
            if not ieee33.run_powerflow(net, load_mult=lm):
                continue

            # 生成篡改量测
            tampered = attacker.generate_tampered_measurements(
                net, l_A, l_m, rng=rng
            )

            all_features.append(tampered)
            all_topo_labels.append(attack_topo.copy())
            all_branch_adj.append(attack_adj.copy())  # 使用攻击后邻接矩阵
            all_attack_info.append({
                'type': 'attack', 'l_A': int(l_A), 'l_m': int(l_m),
                'load_mult': float(lm)
            })

    elapsed = time.time() - start_time
    n_total = len(all_features)
    logger.info(f"  数据生成完成: {n_total} 样本, 耗时 {elapsed:.1f}s")

    # 转换为 numpy 数组
    features_arr = np.array(all_features, dtype=np.float32)
    topo_arr = np.array(all_topo_labels, dtype=np.float32)
    adj_arr = np.array(all_branch_adj, dtype=np.float32)

    # 数据集划分
    indices = np.arange(n_total)
    rng.shuffle(indices)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.15)
    train_idx = np.sort(indices[:n_train])
    val_idx = np.sort(indices[n_train:n_train + n_val])
    test_idx = np.sort(indices[n_train + n_val:])

    # 保存
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    np.save(output_path / "branch_features.npy", features_arr)
    np.save(output_path / "branch_params.npy", line_params)
    np.save(output_path / "topo_labels.npy", topo_arr)
    np.save(output_path / "branch_adjacency.npy", adj_arr)

    splits_dir = output_path / "splits"
    splits_dir.mkdir(exist_ok=True)
    np.save(splits_dir / "train_idx.npy", train_idx)
    np.save(splits_dir / "val_idx.npy", val_idx)
    np.save(splits_dir / "test_idx.npy", test_idx)

    # 元信息
    metadata = {
        "system": "IEEE 33-Bus (Pandapower case33bw)",
        "n_buses": ieee33.n_bus,
        "n_lines": ieee33.n_line,
        "n_total_samples": n_total,
        "n_normal_samples": n_per_attack,
        "n_attack_lines": len(valid_lines),
        "n_per_attack": n_per_attack,
        "valid_attack_lines": valid_lines,
        "splits": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "seed": seed,
    }
    with open(output_path / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # 攻击详情
    with open(output_path / "attack_info.json", "w", encoding="utf-8") as f:
        json.dump(all_attack_info, f, indent=2, ensure_ascii=False)

    logger.info(f"  数据集已保存: {output_path}")
    logger.info(f"  训练/验证/测试: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成攻击训练数据集")
    parser.add_argument("--n_per_attack", type=int, default=50,
                        help="每条攻击支路的样本数")
    parser.add_argument("--output_dir", type=str, default="dataset_attack")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_dataset(
        n_per_attack=args.n_per_attack,
        output_dir=args.output_dir,
        seed=args.seed,
    )
