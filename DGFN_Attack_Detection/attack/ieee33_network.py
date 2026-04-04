"""
=============================================================================
attack/ieee33_network.py — IEEE 33节点配电网数据与潮流计算
=============================================================================
提供:
    1. IEEE 33节点标准数据（MATPOWER格式）
    2. 导纳矩阵构建
    3. 牛顿-拉夫逊交流潮流求解
    4. 支路功率计算

数据来源: Baran & Wu 1989, IEEE 33-Bus Radial Distribution Test Feeder
=============================================================================
"""

import numpy as np
from collections import deque
from typing import Dict, Set, Tuple, Optional


class IEEE33Network:
    """
    IEEE 33节点配电网数据管理器

    属性:
        baseMVA:    基准容量 (100 MVA)
        baseKV:     基准电压 (12.66 kV)
        Zbase:      基准阻抗 (baseKV^2 / baseMVA)
        n_bus:      节点数 (33)
        n_branch:   支路数 (32)
        bus:        节点数据矩阵 (n_bus, 13)
        branch:     支路数据矩阵 (n_branch, 13)
        gen:        发电机数据矩阵 (1, 21)
    """

    def __init__(self):
        """初始化IEEE33节点标准数据"""
        self.baseMVA = 100.0
        self.baseKV = 12.66
        self.Zbase = self.baseKV ** 2 / self.baseMVA  # 1.60236 Ohm

        self._build_bus_data()
        self._build_branch_data()
        self._build_gen_data()
        self.n_bus = self.bus.shape[0]
        self.n_branch = self.branch.shape[0]

    def _build_bus_data(self):
        """
        构建节点数据矩阵
        列: bus_i, type, Pd, Qd, Gs, Bs, area, Vm, Va, baseKV, zone, Vmax, Vmin
        type: 1=PQ, 2=PV, 3=Slack
        """
        self.bus = np.array([
            [1,  3, 0.0,   0.0,   0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [2,  1, 0.100, 0.060, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [3,  1, 0.090, 0.040, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [4,  1, 0.120, 0.080, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [5,  1, 0.060, 0.030, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [6,  1, 0.060, 0.020, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [7,  1, 0.200, 0.100, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [8,  1, 0.200, 0.100, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [9,  1, 0.060, 0.020, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [10, 1, 0.060, 0.020, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [11, 1, 0.045, 0.030, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [12, 1, 0.060, 0.035, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [13, 1, 0.060, 0.035, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [14, 1, 0.120, 0.080, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [15, 1, 0.060, 0.010, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [16, 1, 0.060, 0.020, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [17, 1, 0.060, 0.020, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [18, 1, 0.090, 0.040, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [19, 1, 0.090, 0.040, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [20, 1, 0.090, 0.040, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [21, 1, 0.090, 0.040, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [22, 1, 0.090, 0.040, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [23, 1, 0.090, 0.050, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [24, 1, 0.420, 0.200, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [25, 1, 0.420, 0.200, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [26, 1, 0.060, 0.025, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [27, 1, 0.060, 0.025, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [28, 1, 0.060, 0.020, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [29, 1, 0.120, 0.070, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [30, 1, 0.200, 0.600, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [31, 1, 0.150, 0.070, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [32, 1, 0.210, 0.100, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
            [33, 1, 0.060, 0.040, 0, 0, 1, 1.0, 0.0, self.baseKV, 1, 1.05, 0.95],
        ])

    def _build_branch_data(self):
        """
        构建支路数据矩阵
        列: fbus, tbus, r(pu), x(pu), b(pu), rateA, rateB, rateC, ratio, angle, status, angmin, angmax
        """
        # 原始阻抗数据（欧姆值）
        branch_ohm = np.array([
            [1,  2,  0.0922, 0.0470], [2,  3,  0.4930, 0.2511],
            [3,  4,  0.3660, 0.1864], [4,  5,  0.3811, 0.1941],
            [5,  6,  0.8190, 0.7070], [6,  7,  0.1872, 0.6188],
            [7,  8,  0.7114, 0.2351], [8,  9,  1.0300, 0.7400],
            [9,  10, 1.0440, 0.7400], [10, 11, 0.1966, 0.0650],
            [11, 12, 0.3744, 0.1238], [12, 13, 1.4680, 1.1550],
            [13, 14, 0.5416, 0.7129], [14, 15, 0.5910, 0.5260],
            [15, 16, 0.7463, 0.5450], [16, 17, 1.2890, 1.7210],
            [17, 18, 0.7320, 0.5740], [2,  19, 0.1640, 0.1565],
            [19, 20, 1.5042, 1.3554], [20, 21, 0.4095, 0.4784],
            [21, 22, 0.7089, 0.9373], [3,  23, 0.4512, 0.3083],
            [23, 24, 0.8980, 0.7091], [24, 25, 0.8960, 0.7011],
            [6,  26, 0.2030, 0.1034], [26, 27, 0.2842, 0.1447],
            [27, 28, 1.0590, 0.9337], [28, 29, 0.8042, 0.7006],
            [29, 30, 0.5075, 0.2585], [30, 31, 0.9744, 0.9630],
            [31, 32, 0.3105, 0.3619], [32, 33, 0.3410, 0.5302],
        ])

        n_branch = branch_ohm.shape[0]
        self.branch = np.zeros((n_branch, 13))
        self.branch[:, 0] = branch_ohm[:, 0]               # fbus
        self.branch[:, 1] = branch_ohm[:, 1]               # tbus
        self.branch[:, 2] = branch_ohm[:, 2] / self.Zbase  # r (pu)
        self.branch[:, 3] = branch_ohm[:, 3] / self.Zbase  # x (pu)
        self.branch[:, 4] = 0.0                             # b (线路充电，配电网忽略)
        self.branch[:, 5] = 999.0                           # rateA
        self.branch[:, 6] = 999.0                           # rateB
        self.branch[:, 7] = 999.0                           # rateC
        self.branch[:, 8] = 0.0                             # ratio
        self.branch[:, 9] = 0.0                             # angle
        self.branch[:, 10] = 1.0                            # status (1=运行中)
        self.branch[:, 11] = -360.0                         # angmin
        self.branch[:, 12] = 360.0                          # angmax

    def _build_gen_data(self):
        """构建发电机数据（仅松弛节点）"""
        self.gen = np.zeros((1, 21))
        self.gen[0, 0] = 1        # bus
        self.gen[0, 1] = 0.0      # Pg
        self.gen[0, 2] = 0.0      # Qg
        self.gen[0, 3] = 10.0     # Qmax
        self.gen[0, 4] = -10.0    # Qmin
        self.gen[0, 5] = 1.0      # Vg
        self.gen[0, 6] = self.baseMVA  # mBase
        self.gen[0, 7] = 1        # status
        self.gen[0, 8] = 10.0     # Pmax
        self.gen[0, 9] = 0.0      # Pmin

    def to_dict(self) -> Dict:
        """转换为字典格式（兼容旧接口）"""
        return {
            'baseMVA': self.baseMVA,
            'baseKV': self.baseKV,
            'Zbase': self.Zbase,
            'bus': self.bus.copy(),
            'branch': self.branch.copy(),
            'gen': self.gen.copy(),
            'n_bus': self.n_bus,
            'n_branch': self.n_branch,
        }

    def get_branch_endpoints(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取支路端点（0索引）"""
        fbus = self.branch[:, 0].astype(int) - 1
        tbus = self.branch[:, 1].astype(int) - 1
        return fbus, tbus

    def build_admittance_matrix(self, branch_override: Optional[np.ndarray] = None) -> np.ndarray:
        """
        构建节点导纳矩阵 Y

        参数:
            branch_override: 可选的自定义支路矩阵（用于模拟支路断开）

        返回:
            Y: (n_bus, n_bus) 复数导纳矩阵
        """
        branch = branch_override if branch_override is not None else self.branch
        n_branch_local = branch.shape[0]
        Y = np.zeros((self.n_bus, self.n_bus), dtype=complex)

        for k in range(n_branch_local):
            if branch[k, 10] == 0:  # 跳过断开的支路
                continue
            i = int(branch[k, 0]) - 1
            j = int(branch[k, 1]) - 1
            r, x, b = branch[k, 2], branch[k, 3], branch[k, 4]

            y_series = 1.0 / (r + 1j * x)
            y_shunt = 1j * b / 2.0

            Y[i, i] += y_series + y_shunt
            Y[j, j] += y_series + y_shunt
            Y[i, j] -= y_series
            Y[j, i] -= y_series

        return Y

    def find_connected_buses(self, branch_override: Optional[np.ndarray] = None) -> Set[int]:
        """
        通过BFS查找从松弛节点可达的所有节点

        返回:
            connected: 与松弛节点连通的节点集合（0索引）
        """
        branch = branch_override if branch_override is not None else self.branch
        adj = {i: [] for i in range(self.n_bus)}
        for k in range(branch.shape[0]):
            if branch[k, 10] == 1:
                i = int(branch[k, 0]) - 1
                j = int(branch[k, 1]) - 1
                adj[i].append(j)
                adj[j].append(i)

        slack_bus = 0
        connected = set()
        queue = deque([slack_bus])
        connected.add(slack_bus)
        while queue:
            node = queue.popleft()
            for nb in adj[node]:
                if nb not in connected:
                    connected.add(nb)
                    queue.append(nb)
        return connected

    def run_power_flow(self, branch_override: Optional[np.ndarray] = None,
                       max_iter: int = 100, tol: float = 1e-8,
                       verbose: bool = False) -> Dict:
        """
        牛顿-拉夫逊交流潮流计算

        参数:
            branch_override: 可选的自定义支路矩阵
            max_iter: 最大迭代次数
            tol: 收敛精度
            verbose: 是否打印迭代信息

        返回:
            字典: success, V, Vm, Va, P, Q, Sf, St, Y, iterations, disconnected
        """
        branch = branch_override if branch_override is not None else self.branch
        Y = self.build_admittance_matrix(branch)
        G, B = Y.real, Y.imag

        # 查找连通节点
        connected = self.find_connected_buses(branch)
        disconnected = set(range(self.n_bus)) - connected

        # 节点类型
        bus_types = self.bus[:, 1].astype(int)
        slack_buses = np.where(bus_types == 3)[0]
        pq_buses = np.array([i for i in range(self.n_bus)
                             if bus_types[i] == 1 and i in connected])
        non_slack = np.sort(np.array([i for i in connected if i not in slack_buses]))

        # 功率注入（标幺值）
        Pd = self.bus[:, 2] / self.baseMVA
        Qd = self.bus[:, 3] / self.baseMVA
        Pg = np.zeros(self.n_bus)
        Qg = np.zeros(self.n_bus)
        for g_idx in range(self.gen.shape[0]):
            gbus = int(self.gen[g_idx, 0]) - 1
            Pg[gbus] += self.gen[g_idx, 1] / self.baseMVA
            Qg[gbus] += self.gen[g_idx, 2] / self.baseMVA

        Pspec = Pg - Pd
        Qspec = Qg - Qd
        for d in disconnected:
            Pspec[d] = 0.0
            Qspec[d] = 0.0

        # 初始电压
        Vm = self.bus[:, 7].copy()
        Va = np.deg2rad(self.bus[:, 8].copy())
        for g_idx in range(self.gen.shape[0]):
            gbus = int(self.gen[g_idx, 0]) - 1
            Vm[gbus] = self.gen[g_idx, 5]
        for d in disconnected:
            Vm[d] = 0.0
            Va[d] = 0.0

        # 牛顿-拉夫逊迭代
        converged = False
        iteration = 0
        for iteration in range(max_iter):
            V = Vm * np.exp(1j * Va)
            S_calc = V * np.conj(Y @ V)
            P_calc = S_calc.real
            Q_calc = S_calc.imag

            dP = Pspec[non_slack] - P_calc[non_slack]
            dQ = Qspec[pq_buses] - Q_calc[pq_buses]
            mismatch = np.concatenate([dP, dQ])

            if verbose:
                print(f"  迭代 {iteration}: max|失配| = {np.max(np.abs(mismatch)):.2e}")

            if np.max(np.abs(mismatch)) < tol:
                converged = True
                break

            J = self._build_jacobian(Y, V, Vm, Va, non_slack, pq_buses, G, B)
            try:
                dx = np.linalg.solve(J, mismatch)
            except np.linalg.LinAlgError:
                break

            n_ns = len(non_slack)
            Va[non_slack] += dx[:n_ns]
            Vm[pq_buses] += dx[n_ns:] * Vm[pq_buses]

            if np.any(np.isnan(dx)) or np.any(np.abs(dx) > 1e6):
                break

        # 计算最终状态
        V = Vm * np.exp(1j * Va)
        S_calc = V * np.conj(Y @ V)

        # 计算支路功率
        Sf, St = self._compute_branch_power(branch, V)

        return {
            'success': converged,
            'V': V,
            'Vm': Vm,
            'Va': Va,
            'P': S_calc.real,
            'Q': S_calc.imag,
            'Sf': Sf,
            'St': St,
            'Y': Y,
            'iterations': iteration + 1,
            'disconnected': disconnected,
        }

    def _build_jacobian(self, Y, V, Vm, Va, non_slack, pq_buses, G, B):
        """构建牛顿法雅可比矩阵"""
        n_ns = len(non_slack)
        n_pq = len(pq_buses)
        n_bus = self.n_bus
        J = np.zeros((n_ns + n_pq, n_ns + n_pq))

        for ii, i in enumerate(non_slack):
            for jj, j in enumerate(non_slack):
                if i == j:
                    # dP_i/dθ_i = -Q_i - B_ii * Vm_i²
                    Q_i = sum(Vm[i] * Vm[k] * (G[i, k] * np.sin(Va[i] - Va[k])
                              - B[i, k] * np.cos(Va[i] - Va[k])) for k in range(n_bus))
                    J[ii, jj] = -Q_i - B[i, i] * Vm[i] ** 2
                else:
                    J[ii, jj] = Vm[i] * Vm[j] * (G[i, j] * np.sin(Va[i] - Va[j])
                                                   - B[i, j] * np.cos(Va[i] - Va[j]))

        for ii, i in enumerate(non_slack):
            for jj, j in enumerate(pq_buses):
                if i == j:
                    P_i = sum(Vm[i] * Vm[k] * (G[i, k] * np.cos(Va[i] - Va[k])
                              + B[i, k] * np.sin(Va[i] - Va[k])) for k in range(n_bus))
                    J[ii, n_ns + jj] = P_i / Vm[i] + G[i, i] * Vm[i]
                else:
                    J[ii, n_ns + jj] = Vm[i] * (G[i, j] * np.cos(Va[i] - Va[j])
                                                  + B[i, j] * np.sin(Va[i] - Va[j]))

        for ii, i in enumerate(pq_buses):
            for jj, j in enumerate(non_slack):
                if i == j:
                    P_i = sum(Vm[i] * Vm[k] * (G[i, k] * np.cos(Va[i] - Va[k])
                              + B[i, k] * np.sin(Va[i] - Va[k])) for k in range(n_bus))
                    J[n_ns + ii, jj] = P_i - G[i, i] * Vm[i] ** 2
                else:
                    J[n_ns + ii, jj] = -Vm[i] * Vm[j] * (G[i, j] * np.cos(Va[i] - Va[j])
                                                           + B[i, j] * np.sin(Va[i] - Va[j]))

        for ii, i in enumerate(pq_buses):
            for jj, j in enumerate(pq_buses):
                if i == j:
                    Q_i = sum(Vm[i] * Vm[k] * (G[i, k] * np.sin(Va[i] - Va[k])
                              - B[i, k] * np.cos(Va[i] - Va[k])) for k in range(n_bus))
                    J[n_ns + ii, n_ns + jj] = Q_i / Vm[i] - B[i, i] * Vm[i]
                else:
                    J[n_ns + ii, n_ns + jj] = Vm[i] * (G[i, j] * np.sin(Va[i] - Va[j])
                                                         - B[i, j] * np.cos(Va[i] - Va[j]))
        return J

    def _compute_branch_power(self, branch, V):
        """计算支路功率"""
        n_branch_local = branch.shape[0]
        Sf = np.zeros(n_branch_local, dtype=complex)
        St = np.zeros(n_branch_local, dtype=complex)
        for k in range(n_branch_local):
            if branch[k, 10] == 0:
                continue
            i = int(branch[k, 0]) - 1
            j = int(branch[k, 1]) - 1
            y_series = 1.0 / (branch[k, 2] + 1j * branch[k, 3])
            b_shunt = 1j * branch[k, 4] / 2.0
            Sf[k] = V[i] * np.conj((V[i] - V[j]) * y_series + V[i] * b_shunt)
            St[k] = V[j] * np.conj((V[j] - V[i]) * y_series + V[j] * b_shunt)
        return Sf, St

    def branch_label(self, k: int) -> str:
        """获取支路标签，如 '6-7'"""
        return f"{int(self.branch[k, 0])}-{int(self.branch[k, 1])}"
