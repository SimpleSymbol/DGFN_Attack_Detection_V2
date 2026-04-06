"""
=============================================================================
attack_generator.py — 模块1: 拓扑攻击数据生成
=============================================================================
复现宋学文论文 §3.1：
  1. 基于 LODF 影响因子选择攻击支路 l_A（公式 3-2, 3-3）
  2. 选择伪造攻击支路 l_m（公式 3-4 ~ 3-6）
  3. 通过 BFS 确定攻击区域
  4. 篡改攻击区域内的量测数据（§3.1.3）

核心设计：
  - 完全基于 Pandapower 进行潮流计算
  - 攻击数据 = 正常量测 + 功率/电压篡改
  - 输出可直接作为 DGFN 的输入特征
=============================================================================
"""

import numpy as np
import pandapower as pp
import networkx as nx
from typing import Tuple, Dict, List, Optional
from ieee33_model import IEEE33Model
import copy
import logging

logger = logging.getLogger(__name__)


class TopologyAttackGenerator:
    """
    配电网拓扑攻击生成器

    实现宋学文论文 §3.1 的攻击模型：
    1. 通过 LODF 筛选高影响攻击支路
    2. 篡改攻击区域内的量测数据
    3. 生成被篡改的支路特征供 DGFN 使用
    """

    def __init__(self, ieee33: IEEE33Model, tamper_ratio: float = 0.25,
                 v_min: float = 0.95, v_max: float = 1.05):
        """
        Args:
            ieee33: IEEE33 模型实例
            tamper_ratio: 量测篡改幅度上限 τ（论文 §3.1.3 式 3-11）
            v_min, v_max: 电压幅值允许范围
        """
        self.ieee33 = ieee33
        self.tamper_ratio = tamper_ratio
        self.v_min = v_min
        self.v_max = v_max

    def select_attack_line(self, net: pp.pandapowerNet = None) -> Tuple[int, int]:
        """
        基于 LODF 影响因子选择攻击支路和伪造支路

        实现论文 §3.1.2 的攻击线路选择算法：
        1. 计算影响因子 f（式 3-2）
        2. 选择 f 最大的合法支路作为攻击支路 l_A（式 3-3）
        3. 选择另一条不相邻的支路作为伪造攻击支路 l_m

        篡改条件（§3.1.1）：
        - 攻击支路不能使系统分为两个独立部分
        - 真实攻击与伪造攻击不能相邻（不共享端点）
        - 攻击支路不能连接松弛节点

        Returns:
            (l_A, l_m): 攻击支路索引, 伪造攻击支路索引
        """
        if net is None:
            net = self.ieee33.get_fresh_net()
            self.ieee33.run_powerflow(net)

        impact = self.ieee33.compute_impact_factor(net)
        n_line = self.ieee33.n_line

        # 按影响因子从大到小排序
        sorted_indices = np.argsort(-np.nan_to_num(impact, nan=-1))

        l_A = None
        l_m = None

        for candidate_A in sorted_indices:
            if np.isnan(impact[candidate_A]):
                continue

            fb_A, tb_A = self.ieee33.line_endpoints[candidate_A]

            # 篡改条件1: 不能连接松弛节点（节点0）
            if fb_A == 0 or tb_A == 0:
                continue

            # 篡改条件2: 断开后系统仍连通
            if not self._check_connectivity_after_removal(candidate_A):
                continue

            # 找到合法攻击支路
            l_A = candidate_A

            # 寻找伪造攻击支路（不相邻、也不连接松弛节点）
            endpoints_A = set(self.ieee33.line_endpoints[l_A])
            for candidate_m in sorted_indices:
                if candidate_m == l_A or np.isnan(impact[candidate_m]):
                    continue

                fb_m, tb_m = self.ieee33.line_endpoints[candidate_m]
                endpoints_m = set((fb_m, tb_m))

                # 篡改条件5: 真实与伪造不相邻
                if not endpoints_A.isdisjoint(endpoints_m):
                    continue

                # 不连接松弛节点
                if fb_m == 0 or tb_m == 0:
                    continue

                l_m = candidate_m
                break

            if l_m is not None:
                break

        if l_A is None or l_m is None:
            raise ValueError("无法找到满足篡改条件的攻击支路与伪造支路")

        logger.info(f"  攻击支路 l_A = {self.ieee33.get_line_description(l_A)}")
        logger.info(f"  伪造支路 l_m = {self.ieee33.get_line_description(l_m)}")
        logger.info(f"  影响因子: f_A={impact[l_A]:.4f}, f_m={impact[l_m]:.4f}")

        return l_A, l_m

    def _check_connectivity_after_removal(self, line_idx: int) -> bool:
        """检查移除某支路后系统是否仍保持连通"""
        G = nx.Graph()
        for idx in range(self.ieee33.n_line):
            if idx != line_idx:
                fb, tb = self.ieee33.line_endpoints[idx]
                G.add_edge(fb, tb)
        return nx.is_connected(G)

    def get_attack_region(self, net: pp.pandapowerNet,
                          l_A: int) -> Tuple[set, set]:
        """
        通过 BFS 确定攻击区域（论文 §3.1.2 / §3.1.3）

        攻击一条支路后，其下游节点会与主网断开。
        攻击区域 = 断开后的孤立子图中的所有节点。

        Args:
            net: 网络对象
            l_A: 攻击支路索引

        Returns:
            (boundary_nodes, interior_nodes):
                边界节点集合（与主网仍有连接的攻击支路端点）,
                内部节点集合（完全在攻击区域内的节点）
        """
        fb, tb = self.ieee33.line_endpoints[l_A]

        # 构建移除攻击支路后的图
        G = nx.Graph()
        for idx in range(self.ieee33.n_line):
            if idx != l_A:
                f, t = self.ieee33.line_endpoints[idx]
                G.add_edge(f, t)

        # 找到松弛节点所在的连通分量（主网）
        main_component = nx.node_connected_component(G, 0)

        # 孤立区域 = 不在主网中的节点
        all_nodes = set(range(self.ieee33.n_bus))
        isolated_nodes = all_nodes - main_component

        # 边界节点: 攻击支路的两个端点中，在主网一侧的那个
        boundary = set()
        interior = set()
        if fb in main_component:
            boundary.add(fb)
            interior = isolated_nodes
        else:
            boundary.add(tb)
            interior = isolated_nodes

        return boundary, interior

    def generate_tampered_measurements(self, net: pp.pandapowerNet,
                                       l_A: int, l_m: int,
                                       rng: np.random.RandomState = None
                                       ) -> np.ndarray:
        """
        生成篡改后的量测数据（论文 §3.1.3）

        攻击策略：
        1. 对攻击区域内的节点，篡改其功率和电压量测
        2. 对伪造攻击支路两端节点，注入异常残差信号
        3. 保持攻击区域边界节点的电压不变（式 3-8）

        简化实现：对被攻击下游节点的电压施加显著偏移，
        对功率按 tamper_ratio 范围内随机缩放。
        这样 DGFN 输入的特征就包含了攻击信息。

        Args:
            net: 已完成潮流的网络
            l_A: 攻击支路索引
            l_m: 伪造支路索引
            rng: 随机数生成器

        Returns:
            tampered_features: (n_line, 6) 篡改后的支路特征
        """
        if rng is None:
            rng = np.random.RandomState(42)

        # 获取正常特征
        features = self.ieee33.extract_branch_features(net)
        tampered = features.copy()

        # 获取攻击区域
        boundary, interior = self.get_attack_region(net, l_A)

        # 篡改策略1: 对攻击区域内节点的量测数据施加偏移
        # 模拟支路断开后的电压跌落效应
        for line_idx in range(self.ieee33.n_line):
            fb, tb = self.ieee33.line_endpoints[line_idx]

            # 如果支路的任一端点在攻击区域内
            if fb in interior or tb in interior:
                # 电压偏移: 下游电压显著降低
                v_shift = rng.uniform(-0.08, -0.02)

                if fb in interior:
                    tampered[line_idx, 0] += v_shift  # Ui
                    # 功率缩放
                    p_scale = rng.uniform(1 - self.tamper_ratio, 1 + self.tamper_ratio)
                    tampered[line_idx, 1] *= p_scale  # Pi
                    tampered[line_idx, 2] *= p_scale  # Qi

                if tb in interior:
                    tampered[line_idx, 3] += v_shift  # Uj
                    p_scale = rng.uniform(1 - self.tamper_ratio, 1 + self.tamper_ratio)
                    tampered[line_idx, 4] *= p_scale  # Pj
                    tampered[line_idx, 5] *= p_scale  # Qj

        # 篡改策略2: 对伪造攻击支路注入大残差信号
        # 使得状态估计的归一化残差在 l_m 上超过阈值
        fb_m, tb_m = self.ieee33.line_endpoints[l_m]
        fake_shift = rng.uniform(0.03, 0.06)
        tampered[l_m, 0] += fake_shift
        tampered[l_m, 3] -= fake_shift
        tampered[l_m, 1] *= (1 + rng.uniform(0.1, 0.2))
        tampered[l_m, 4] *= (1 - rng.uniform(0.1, 0.2))

        # 确保电压在合理范围内
        tampered[:, 0] = np.clip(tampered[:, 0], self.v_min, self.v_max)
        tampered[:, 3] = np.clip(tampered[:, 3], self.v_min, self.v_max)

        return tampered

    def generate_attack_sample(self, load_mult: float = 1.0,
                               l_A: int = None, l_m: int = None,
                               rng: np.random.RandomState = None
                               ) -> Dict:
        """
        生成一个完整的攻击样本

        Returns:
            字典包含:
                normal_features: 正常量测特征
                tampered_features: 篡改后的量测特征
                normal_topo: 正常拓扑向量 (全1)
                attack_topo: 攻击后的"表观拓扑"（攻击支路断开）
                l_A: 攻击支路索引
                l_m: 伪造支路索引
                branch_adj: 正常状态的支路邻接矩阵
                attack_adj: 攻击后的支路邻接矩阵
        """
        net = self.ieee33.get_fresh_net()
        converged = self.ieee33.run_powerflow(net, load_mult=load_mult)
        if not converged:
            return None

        if l_A is None or l_m is None:
            l_A, l_m = self.select_attack_line(net)

        if rng is None:
            rng = np.random.RandomState()

        # 正常量测
        normal_features = self.ieee33.extract_branch_features(net)
        normal_topo = self.ieee33.build_topo_vector()
        branch_adj = self.ieee33.build_branch_adjacency()

        # 篡改量测
        tampered_features = self.generate_tampered_measurements(net, l_A, l_m, rng)

        # 攻击后的"真实"拓扑（攻击支路断开）
        attack_topo = self.ieee33.build_topo_vector(disconnected_lines=[l_A])
        attack_adj = self.ieee33.build_branch_adjacency(
            active_lines=[i for i in range(self.ieee33.n_line) if i != l_A]
        )

        return {
            'normal_features': normal_features,
            'tampered_features': tampered_features,
            'normal_topo': normal_topo,
            'attack_topo': attack_topo,
            'l_A': l_A,
            'l_m': l_m,
            'branch_adj': branch_adj,
            'attack_adj': attack_adj,
            'net': net,
        }
