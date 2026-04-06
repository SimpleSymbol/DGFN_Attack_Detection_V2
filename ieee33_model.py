"""
=============================================================================
ieee33_model.py — 基于 Pandapower 的 IEEE 33 节点配电网模型封装
=============================================================================
本模块是整个系统的底层电力引擎，完全替代 MATPOWER/OpenDSS。

功能包括：
1. 创建标准 IEEE 33 节点网络
2. 潮流计算
3. 直流潮流 LODF（Line Outage Distribution Factor）计算
4. 状态估计（WLS）
5. 支路特征提取（[Ui, Pi, Qi, Uj, Pj, Qj]）
6. 节点/支路邻接矩阵构建
=============================================================================
"""

import numpy as np
import pandapower as pp
import pandapower.networks as pn
from typing import Tuple, Dict, Optional, List
import copy
import warnings
warnings.filterwarnings("ignore")


# IEEE33 节点系统的标准节点坐标（用于可视化）
# 手动布局，参照标准单线图
IEEE33_NODE_POS = {
    0: (0, 0),
    1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (4, 0), 5: (5, 0),
    6: (6, 0), 7: (7, 0), 8: (8, 0), 9: (9, 0), 10: (10, 0),
    11: (11, 0), 12: (12, 0), 13: (13, 0), 14: (14, 0), 15: (15, 0),
    16: (16, 0), 17: (17, 0),
    # 分支 1: 节点 1 → 18 → 19 → 20 → 21
    18: (2, 1.5), 19: (3, 1.5), 20: (4, 1.5), 21: (5, 1.5),
    # 分支 2: 节点 2 → 22 → 23 → 24
    22: (3, -1.5), 23: (4, -1.5), 24: (5, -1.5),
    # 分支 3: 节点 5 → 25 → 26 → 27 → 28 → 29 → 30 → 31 → 32
    25: (6, -1.5), 26: (7, -1.5), 27: (8, -1.5), 28: (9, -1.5),
    29: (10, -1.5), 30: (11, -1.5), 31: (12, -1.5), 32: (13, -1.5),
}


class IEEE33Model:
    """
    IEEE 33 节点配电网模型封装

    基于 pandapower.networks.case33bw() 构建。
    该函数返回包含 33 个 bus、32 条 line 的标准辐射状配电网。
    """

    def __init__(self):
        """初始化 IEEE33 网络模型"""
        self.net = pn.case33bw()
        self.n_bus = len(self.net.bus)
        self.n_line = len(self.net.line)

        # 支路端点映射: line_idx -> (from_bus, to_bus)
        self.line_endpoints = {}
        for idx in self.net.line.index:
            fb = self.net.line.at[idx, 'from_bus']
            tb = self.net.line.at[idx, 'to_bus']
            self.line_endpoints[idx] = (fb, tb)

        # 支路阻抗参数
        self.line_impedance = {}
        for idx in self.net.line.index:
            r = self.net.line.at[idx, 'r_ohm_per_km'] * self.net.line.at[idx, 'length_km']
            x = self.net.line.at[idx, 'x_ohm_per_km'] * self.net.line.at[idx, 'length_km']
            self.line_impedance[idx] = (r, x)

    def get_fresh_net(self) -> pp.pandapowerNet:
        """返回一个全新的网络副本（避免状态污染）"""
        return copy.deepcopy(self.net)

    def run_powerflow(self, net: pp.pandapowerNet = None,
                      load_mult: float = 1.0) -> bool:
        """
        执行交流潮流计算

        Args:
            net: Pandapower 网络对象（None 则使用内部副本）
            load_mult: 负荷乘数

        Returns:
            是否收敛
        """
        if net is None:
            net = self.get_fresh_net()

        # 应用负荷乘数
        if load_mult != 1.0:
            net.load.p_mw *= load_mult
            net.load.q_mvar *= load_mult

        try:
            pp.runpp(net, algorithm='nr', init='flat', max_iteration=50)
            return True
        except pp.powerflow.LoadflowNotConverged:
            return False

    def extract_branch_features(self, net: pp.pandapowerNet) -> np.ndarray:
        """
        从潮流结果中提取支路特征 [Ui, Pi, Qi, Uj, Pj, Qj]

        对应 DGFN 论文公式(6)中的节点特征定义。

        Args:
            net: 已完成潮流计算的网络

        Returns:
            features: (n_line, 6) 支路特征矩阵
        """
        features = np.zeros((self.n_line, 6), dtype=np.float32)

        for idx in net.line.index:
            fb = net.line.at[idx, 'from_bus']
            tb = net.line.at[idx, 'to_bus']

            # 节点 i (from) 的电压幅值
            Ui = net.res_bus.at[fb, 'vm_pu']
            # 节点 i 的注入功率
            Pi = net.res_bus.at[fb, 'p_mw']
            Qi = net.res_bus.at[fb, 'q_mvar']

            # 节点 j (to) 的电压幅值
            Uj = net.res_bus.at[tb, 'vm_pu']
            Pj = net.res_bus.at[tb, 'p_mw']
            Qj = net.res_bus.at[tb, 'q_mvar']

            features[idx] = [Ui, Pi, Qi, Uj, Pj, Qj]

        return features

    def build_branch_adjacency(self, active_lines: Optional[List[int]] = None) -> np.ndarray:
        """
        构建支路邻接矩阵 (n_line, n_line)

        两条支路相邻 ⟺ 它们共享至少一个端点

        Args:
            active_lines: 处于闭合状态的支路索引列表（None=全部）

        Returns:
            adj: (n_line, n_line) 邻接矩阵
        """
        if active_lines is None:
            active_lines = list(range(self.n_line))

        adj = np.zeros((self.n_line, self.n_line), dtype=np.float32)

        for i in active_lines:
            ep_i = set(self.line_endpoints[i])
            for j in active_lines:
                if i != j:
                    ep_j = set(self.line_endpoints[j])
                    if not ep_i.isdisjoint(ep_j):
                        adj[i, j] = 1.0

        return adj

    def build_node_adjacency(self, active_lines: Optional[List[int]] = None) -> np.ndarray:
        """
        构建节点邻接矩阵 (n_bus, n_bus)

        Args:
            active_lines: 处于闭合状态的支路索引列表

        Returns:
            adj: (n_bus, n_bus) 邻接矩阵
        """
        if active_lines is None:
            active_lines = list(range(self.n_line))

        adj = np.zeros((self.n_bus, self.n_bus), dtype=np.float32)
        for idx in active_lines:
            fb, tb = self.line_endpoints[idx]
            adj[fb, tb] = 1.0
            adj[tb, fb] = 1.0

        return adj

    def build_topo_vector(self, disconnected_lines: Optional[List[int]] = None) -> np.ndarray:
        """
        构建拓扑向量 (n_line,)

        topo[i] = 1 表示支路 i 闭合
        topo[i] = 0 表示支路 i 断开

        Args:
            disconnected_lines: 断开的支路索引列表
        """
        topo = np.ones(self.n_line, dtype=np.float32)
        if disconnected_lines:
            for idx in disconnected_lines:
                topo[idx] = 0.0
        return topo

    def compute_line_params(self) -> np.ndarray:
        """
        计算全部支路的导纳参数 [b, g]

        基于 π 型等效电路:
            Z = R + jX  →  Y = 1/Z = G + jB
            g = R / (R² + X²)
            b = -X / (R² + X²)

        Returns:
            params: (n_line, 2) 每行 [b, g]
        """
        # 计算基准阻抗: Z_base = V_base² / S_base
        vn_kv = self.net.bus.at[0, 'vn_kv']  # 12.66 kV
        sn_mva = self.net.sn_mva if hasattr(self.net, 'sn_mva') else 100.0
        z_base = (vn_kv ** 2) / sn_mva

        params = np.zeros((self.n_line, 2), dtype=np.float32)
        for idx in self.net.line.index:
            r_ohm = self.net.line.at[idx, 'r_ohm_per_km'] * self.net.line.at[idx, 'length_km']
            x_ohm = self.net.line.at[idx, 'x_ohm_per_km'] * self.net.line.at[idx, 'length_km']
            r_pu = r_ohm / z_base
            x_pu = x_ohm / z_base
            denom = r_pu ** 2 + x_pu ** 2
            if denom > 1e-12:
                g = r_pu / denom
                b = -x_pu / denom
            else:
                g, b = 100.0, 0.0
            params[idx, 0] = b
            params[idx, 1] = g

        return params

    def compute_lodf_matrix(self, net: pp.pandapowerNet = None) -> np.ndarray:
        """
        计算支路开路分布系数矩阵 LODF (Line Outage Distribution Factor)

        复现宋学文论文公式 (3-1):
            M = B_L * A * B^{-1} * A^T

        其中:
            B_L: 支路导纳对角矩阵
            B:   节点导纳矩阵虚部（去除参考节点）
            A:   节点关联矩阵（去除参考节点行）

        LODF[l, k] 表示当支路 k 断开时，支路 l 上功率的变化量占
        支路 k 原始功率的比例。

        Returns:
            lodf: (n_line, n_line) LODF 矩阵
        """
        if net is None:
            net = self.get_fresh_net()
            self.run_powerflow(net)

        n_bus = self.n_bus
        n_line = self.n_line
        ref_bus = 0  # 松弛节点

        # 支路导纳（取虚部，即 1/X）
        b_diag = np.zeros(n_line)
        for idx in range(n_line):
            x_ohm = net.line.at[idx, 'x_ohm_per_km'] * net.line.at[idx, 'length_km']
            if abs(x_ohm) > 1e-10:
                b_diag[idx] = 1.0 / x_ohm
            else:
                b_diag[idx] = 1e6

        B_L = np.diag(b_diag)

        # 节点关联矩阵 A: (n_line, n_bus)
        A_full = np.zeros((n_line, n_bus))
        for idx in range(n_line):
            fb, tb = self.line_endpoints[idx]
            A_full[idx, fb] = 1.0
            A_full[idx, tb] = -1.0

        # 去除参考节点列
        non_ref = [i for i in range(n_bus) if i != ref_bus]
        A = A_full[:, non_ref]  # (n_line, n_bus-1)

        # 节点导纳矩阵 B (去除参考节点)
        B = A.T @ B_L @ A  # (n_bus-1, n_bus-1)

        # 求逆
        try:
            B_inv = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            B_inv = np.linalg.pinv(B)

        # LODF = B_L @ A @ B_inv @ A^T
        # PTDF (Power Transfer Distribution Factor) 先
        ptdf = B_L @ A @ B_inv @ A.T  # (n_line, n_line)

        # LODF[l,k] = PTDF[l,k] / (1 - PTDF[k,k])
        lodf = np.zeros((n_line, n_line))
        for k in range(n_line):
            denom = 1.0 - ptdf[k, k]
            if abs(denom) > 1e-10:
                for l_idx in range(n_line):
                    if l_idx != k:
                        lodf[l_idx, k] = ptdf[l_idx, k] / denom
                lodf[k, k] = -1.0  # 自身断开
            else:
                lodf[:, k] = 0.0
                lodf[k, k] = -1.0

        return lodf

    def compute_impact_factor(self, net: pp.pandapowerNet = None) -> np.ndarray:
        """
        计算每条支路被攻击后的影响因子 f（宋学文论文公式 3-2）

        f_l = {[M(:, l)]^T * sign(Re[S])} * P_l

        影响因子越大，表示攻击该支路对系统的影响越大。

        Returns:
            impact: (n_line,) 影响因子向量
        """
        if net is None:
            net = self.get_fresh_net()
            self.run_powerflow(net)

        lodf = self.compute_lodf_matrix(net)
        n_line = self.n_line

        # 获取支路有功功率
        p_line = net.res_line.p_from_mw.values.copy()
        # 功率符号
        p_sign = np.sign(p_line)

        impact = np.full(n_line, np.nan)
        for l_idx in range(n_line):
            col = lodf[:, l_idx]
            # 检查是否会导致不收敛（NaN 检查）
            if np.any(np.isnan(col)) or np.any(np.isinf(col)):
                continue
            # 影响因子 = M(:,l)^T * sign(P) * P_l
            f_val = np.dot(col, p_sign) * abs(p_line[l_idx])
            impact[l_idx] = abs(f_val)

        return impact

    def get_line_description(self, line_idx: int) -> str:
        """获取支路描述字符串"""
        fb, tb = self.line_endpoints[line_idx]
        return f"支路 {line_idx} (节点{fb}-{tb})"
