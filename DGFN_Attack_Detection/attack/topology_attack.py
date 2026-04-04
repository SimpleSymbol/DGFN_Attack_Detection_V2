"""
=============================================================================
attack/topology_attack.py — 配电网拓扑攻击模型（论文第3章3.1节）
=============================================================================
实现:
    1. LODF矩阵计算 (3.1.2节, 公式3-1)
    2. 影响因子计算与攻击线路选择 (3.1.2节, 公式3-2, 3-3)
    3. 伪造攻击线路选择 (3.1.2节, 公式3-4~3-6)
    4. 攻击区域BFS确定 (3.1.3节)
    5. 量测数据篡改 (3.1.3节, 公式3-7~3-14)

假设（简化场景）:
    - 攻击者完全掌握配电网拓扑结构和参数信息
    - 不考虑噪声
    - 单支路攻击场景
=============================================================================
"""

import numpy as np
import copy
from collections import deque
from typing import Dict, Tuple, Set, Optional

from .ieee33_network import IEEE33Network


class TopologyAttacker:
    """
    配电网拓扑攻击执行器

    基于论文第3章的攻击模型，实现完整的拓扑攻击流程：
    LODF计算 → 攻击线路选择 → 伪造线路选择 → 攻击区域确定 → 量测篡改
    """

    def __init__(self, network: IEEE33Network, tau: float = 0.25):
        """
        参数:
            network: IEEE33节点网络对象
            tau: 量测篡改幅度上限（25%）
        """
        self.net = network
        self.tau = tau
        self.data = network.to_dict()

    def execute(self, base_result: Dict, verbose: bool = True) -> Dict:
        """
        执行完整拓扑攻击流程

        参数:
            base_result: 基态潮流计算结果
            verbose: 是否打印详细信息

        返回:
            attack_info: 包含所有攻击信息的字典
        """
        Y = base_result['Y']

        # 第一步: 计算LODF矩阵
        if verbose:
            print("  [攻击] 步骤1: 计算LODF矩阵...")
        M = self._compute_lodf(Y, base_result)

        # 第二步: 计算影响因子
        if verbose:
            print("  [攻击] 步骤2: 计算影响因子...")
        f = self._compute_influence_factors(M, base_result)

        # 第三步: 选择攻击线路和伪造线路
        if verbose:
            print("  [攻击] 步骤3: 选择攻击线路与伪造线路...")
        l_A, l_m = self._select_attack_and_decoy(M, f, base_result, verbose)

        if verbose:
            print(f"    ★ 真实攻击支路: {l_A} ({self.net.branch_label(l_A)})")
            print(f"    ★ 伪造攻击支路: {l_m} ({self.net.branch_label(l_m)})")

        # 第四步: BFS确定攻击区域
        if verbose:
            print("  [攻击] 步骤4: BFS确定攻击区域...")
        region = self._find_attack_region(l_A)
        if verbose:
            print(f"    攻击区域节点数: {len(region['nodes'])}")

        # 第五步: 篡改量测数据
        if verbose:
            print("  [攻击] 步骤5: 篡改量测数据...")
        tampered, original_true = self._tamper_measurements(base_result, l_A, l_m, region)

        return {
            'l_A': l_A,                    # 真实攻击支路索引
            'l_m': l_m,                    # 伪造攻击支路索引
            'M': M,                        # LODF矩阵
            'f': f,                        # 影响因子
            'region': region,              # 攻击区域信息
            'tampered': tampered,          # 篡改后的量测数据
            'original_true': original_true, # 真实攻击后的状态
            'pre_attack_result': base_result,
        }

    def _compute_lodf(self, Y: np.ndarray, result: Dict) -> np.ndarray:
        """
        计算支路开路分布系数矩阵 (LODF)
        公式 (3-1): M = B_L * A * B^{-1} * A^T

        使用DC近似计算
        """
        n_bus = self.net.n_bus
        n_branch = self.net.n_branch
        branch = self.net.branch

        B_dc = -Y.imag.copy()

        # 节点-支路关联矩阵 A
        A = np.zeros((n_bus, n_branch))
        for k in range(n_branch):
            if branch[k, 10] == 1:
                i = int(branch[k, 0]) - 1
                j = int(branch[k, 1]) - 1
                A[i, k] = 1
                A[j, k] = -1

        # 支路电纳对角矩阵 B_L
        b_diag = np.zeros(n_branch)
        for k in range(n_branch):
            if branch[k, 10] == 1:
                b_diag[k] = 1.0 / branch[k, 3]  # DC近似: 1/x
        B_L = np.diag(b_diag)

        # 删除松弛节点行列后求逆
        slack = 0
        non_slack = [i for i in range(n_bus) if i != slack]
        B_red = B_dc[np.ix_(non_slack, non_slack)]
        A_red = A[non_slack, :]

        try:
            B_inv = np.linalg.inv(B_red)
        except np.linalg.LinAlgError:
            B_inv = np.linalg.pinv(B_red)

        # 计算PTDF矩阵
        PTDF = B_L @ A_red.T @ B_inv

        # 从PTDF计算LODF
        M = np.zeros((n_branch, n_branch))
        for k in range(n_branch):
            i = int(branch[k, 0]) - 1
            j = int(branch[k, 1]) - 1

            # 计算线路k的自PTDF
            if i == slack:
                ptdf_k = -PTDF[k, j - 1] if j > slack else -PTDF[k, j]
            elif j == slack:
                ptdf_k = PTDF[k, i - 1] if i > slack else PTDF[k, i]
            else:
                i_idx = i - 1 if i > slack else i
                j_idx = j - 1 if j > slack else j
                ptdf_k = PTDF[k, i_idx] - PTDF[k, j_idx]

            denom = 1.0 - ptdf_k
            if abs(denom) < 1e-10:
                M[:, k] = np.nan
            else:
                for l_idx in range(n_branch):
                    i_l = int(branch[l_idx, 0]) - 1
                    j_l = int(branch[l_idx, 1]) - 1

                    if i_l == slack:
                        ptdf_l = -PTDF[l_idx, j - 1] if j > slack else -PTDF[l_idx, j]
                    elif j_l == slack:
                        ptdf_l = PTDF[l_idx, i - 1] if i > slack else PTDF[l_idx, i]
                    else:
                        pi = PTDF[l_idx, i - 1] if i > slack else PTDF[l_idx, i]
                        pj = PTDF[l_idx, j - 1] if j > slack else PTDF[l_idx, j]
                        ptdf_l = pi - pj

                    M[l_idx, k] = ptdf_l / denom

        return M

    def _compute_influence_factors(self, M: np.ndarray, result: Dict) -> np.ndarray:
        """
        计算影响因子 (公式 3-2)
        f_l = {[M(:,l)]^T * sign(Re[S])} * P_l
        """
        P_branch = result['Sf'].real
        sign_P = np.sign(P_branch)
        f = np.zeros(self.net.n_branch)
        for l_idx in range(self.net.n_branch):
            if np.any(np.isnan(M[:, l_idx])):
                f[l_idx] = np.nan
            else:
                f[l_idx] = np.abs(M[:, l_idx].T @ sign_P * P_branch[l_idx])
        return f

    def _test_line_trippable(self, branch_idx: int) -> bool:
        """测试断开某条线路后潮流是否仍能收敛"""
        data_test = self.net.to_dict()
        branch_copy = data_test['branch'].copy()
        branch_copy[branch_idx, 10] = 0
        try:
            result = self.net.run_power_flow(branch_override=branch_copy, max_iter=50)
            return result['success']
        except Exception:
            return False

    def _select_attack_and_decoy(self, M: np.ndarray, f: np.ndarray,
                                  result: Dict, verbose: bool) -> Tuple[int, int]:
        """
        选择攻击线路和伪造攻击线路

        攻击线路: 影响因子最大且满足所有约束条件的线路
        伪造线路: 使攻击后系统潮流超限最大且与攻击线路不相邻的线路
        """
        branch = self.net.branch

        # 按影响因子降序排列有效支路
        valid_mask = ~np.isnan(f)
        valid_indices = np.where(valid_mask)[0]
        sorted_indices = valid_indices[np.argsort(f[valid_indices])[::-1]]

        l_A, l_m = -1, -1
        for idx in sorted_indices:
            # 检查断开后是否收敛
            if not self._test_line_trippable(idx):
                if verbose:
                    print(f"    支路 {idx} ({self.net.branch_label(idx)}) 断开后不收敛，跳过")
                continue

            # 寻找伪造线路
            l_m_cand = self._select_decoy_line(M, result, idx)
            if l_m_cand < 0:
                if verbose:
                    print(f"    支路 {idx} 无有效伪造线路，跳过")
                continue

            # 检查攻击条件
            valid, reason = self._check_conditions(idx, l_m_cand)
            if valid:
                l_A, l_m = idx, l_m_cand
                break
            elif verbose:
                print(f"    支路 {idx} 不满足条件: {reason}")

        if l_A < 0:
            raise RuntimeError("无法找到有效的攻击配置")

        return l_A, l_m

    def _select_decoy_line(self, M: np.ndarray, result: Dict, l_A: int) -> int:
        """
        选择伪造攻击线路 (公式3-4~3-6)
        目标: 最大化攻击后线路潮流占极限功率的比例
        """
        branch = self.net.branch
        P_branch = np.abs(result['Sf'].real)
        P_max = branch[:, 5]

        i_A = int(branch[l_A, 0]) - 1
        j_A = int(branch[l_A, 1]) - 1
        attack_nodes = {i_A, j_A}

        best_score = -np.inf
        l_m = -1

        for k in range(self.net.n_branch):
            if k == l_A or np.any(np.isnan(M[:, k])):
                continue
            i_k = int(branch[k, 0]) - 1
            j_k = int(branch[k, 1]) - 1
            # 伪造线路不能与攻击线路相邻
            if i_k in attack_nodes or j_k in attack_nodes:
                continue

            P_post = P_branch + M[:, k] * P_branch[k]
            score = np.sum(np.abs(P_post) / P_max)
            if score > best_score:
                best_score = score
                l_m = k

        if l_m < 0:
            # 降级: 选择任意不相邻的线路
            for k in range(self.net.n_branch):
                if k == l_A:
                    continue
                i_k = int(branch[k, 0]) - 1
                j_k = int(branch[k, 1]) - 1
                if i_k not in attack_nodes and j_k not in attack_nodes:
                    l_m = k
                    break

        return l_m

    def _check_conditions(self, l_A: int, l_m: int) -> Tuple[bool, str]:
        """检查攻击条件是否满足（3.1.1节）"""
        branch = self.net.branch
        bus = self.net.bus

        i_A = int(branch[l_A, 0]) - 1
        j_A = int(branch[l_A, 1]) - 1
        i_m = int(branch[l_m, 0]) - 1
        j_m = int(branch[l_m, 1]) - 1

        # 条件4: 攻击线路两端不能都是发电机节点
        gen_buses = set(self.net.gen[:, 0].astype(int) - 1)
        if i_A in gen_buses and j_A in gen_buses:
            return False, "攻击线路两端都是发电机节点"

        # 条件5: 攻击和伪造线路不能共享节点
        if {i_A, j_A} & {i_m, j_m}:
            return False, "攻击线路与伪造线路共享节点"

        return True, ""

    def _find_attack_region(self, l_A: int) -> Dict:
        """
        通过BFS确定攻击区域（3.1.3节）
        断开攻击支路后，找到与松弛节点断开的下游节点集合
        """
        branch = self.net.branch
        n_bus = self.net.n_bus
        n_branch = self.net.n_branch

        i_A = int(branch[l_A, 0]) - 1
        j_A = int(branch[l_A, 1]) - 1

        # 构建不包含攻击支路的邻接表
        adj = {i: [] for i in range(n_bus)}
        for k in range(n_branch):
            if k == l_A or branch[k, 10] == 0:
                continue
            i = int(branch[k, 0]) - 1
            j = int(branch[k, 1]) - 1
            adj[i].append(j)
            adj[j].append(i)

        # BFS从松弛节点出发
        slack = 0
        connected = set()
        queue = deque([slack])
        connected.add(slack)
        while queue:
            node = queue.popleft()
            for nb in adj[node]:
                if nb not in connected:
                    connected.add(nb)
                    queue.append(nb)

        disconnected_nodes = set(range(n_bus)) - connected

        # 确定攻击区域
        if j_A in disconnected_nodes:
            attack_region_nodes = disconnected_nodes
            boundary_node = i_A
        elif i_A in disconnected_nodes:
            attack_region_nodes = disconnected_nodes
            boundary_node = j_A
        else:
            attack_region_nodes = {j_A}
            boundary_node = i_A

        # 区分边界节点和内部节点
        boundary = set()
        interior = set()
        for node in attack_region_nodes:
            is_boundary = False
            for k in range(n_branch):
                if branch[k, 10] == 0:
                    continue
                i = int(branch[k, 0]) - 1
                j = int(branch[k, 1]) - 1
                if (i == node and j not in attack_region_nodes) or \
                   (j == node and i not in attack_region_nodes):
                    is_boundary = True
            if is_boundary:
                boundary.add(node)
            else:
                interior.add(node)

        boundary.add(boundary_node)

        # 攻击区域内的支路
        region_branches = set()
        for k in range(n_branch):
            i = int(branch[k, 0]) - 1
            j = int(branch[k, 1]) - 1
            if i in attack_region_nodes and j in attack_region_nodes:
                region_branches.add(k)

        return {
            'nodes': attack_region_nodes | {boundary_node},
            'boundary': boundary,
            'interior': interior,
            'branches': region_branches,
        }

    def _tamper_measurements(self, result: Dict, l_A: int, l_m: int,
                              region: Dict) -> Tuple[Dict, Dict]:
        """
        篡改量测数据（3.1.3节）
        基于LODF线性化构造攻击数据

        策略: 使用DC线性化在基态上叠加l_A断开的理论相角偏移
        """
        n_bus = self.net.n_bus
        branch = self.net.branch

        # 1. 真实攻击状态: l_A被物理切除后的潮流
        branch_attacked = branch.copy()
        branch_attacked[l_A, 10] = 0
        result_true = self.net.run_power_flow(branch_override=branch_attacked, verbose=False)
        if not result_true['success']:
            result_true = result  # 降级保护

        # 2. 构造DC线性化的相角指纹
        B_dc = np.zeros((n_bus, n_bus))
        for k in range(self.net.n_branch):
            if branch[k, 10] == 0:
                continue
            i = int(branch[k, 0]) - 1
            j = int(branch[k, 1]) - 1
            x = branch[k, 3]
            B_dc[i, j] -= 1.0 / x
            B_dc[j, i] -= 1.0 / x
            B_dc[i, i] += 1.0 / x
            B_dc[j, j] += 1.0 / x

        slack = 0
        non_slack = [i for i in range(n_bus) if i != slack]
        B_inv = np.linalg.pinv(B_dc[np.ix_(non_slack, non_slack)])
        B_inv_full = np.zeros((n_bus, n_bus))
        B_inv_full[np.ix_(non_slack, non_slack)] = B_inv

        # 构造l_A断开的理论DC相角指纹
        i_A = int(branch[l_A, 0]) - 1
        j_A = int(branch[l_A, 1]) - 1
        P_lA = result['Sf'][l_A].real
        delta_P = np.zeros(n_bus)
        delta_P[i_A] = -P_lA
        delta_P[j_A] = P_lA
        ideal_delta_Va = B_inv_full @ delta_P

        # 3. 篡改后的表观状态
        Vm_tampered = result['Vm'].copy()
        Va_tampered = result['Va'] + ideal_delta_Va
        V_tampered = Vm_tampered * np.exp(1j * Va_tampered)

        tampered = {
            'Vm': Vm_tampered,
            'Va': Va_tampered,
            'V': V_tampered,
            'P': result['P'],
            'Q': result['Q'],
            'Sf': result['Sf'],
        }

        original_true = {
            'Vm': result_true['Vm'],
            'Va': result_true['Va'],
            'V': result_true['V'],
            'P': result_true['P'],
            'Q': result_true['Q'],
            'Sf': result_true['Sf'],
        }

        return tampered, original_true
